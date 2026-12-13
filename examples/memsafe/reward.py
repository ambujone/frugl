"""Scores a candidate fix for one memsafe task with tools only.

    python3 -I reward.py TASK CANDIDATE

TASK is a .json file with one task, or FILE.jsonl:ID. CANDIDATE is a C file
(or a model reply with a ```c block) that defines the fixed function `run`.
It prints one JSON line with the score (0 or 1) and the reason.

The candidate scores 1 only if all of these hold:

- it passes the static checks (no preprocessor tricks, no sanitizer hooks, no
  direct output, no new string literal that appears in the expected output),
- it compiles with clang -fsanitize=address -g -O0,
- running it gives no AddressSanitizer report and exits normally,
- its output equals the output of one of the case's own good variants, it
  allocates at least as often as that variant, it calls the same library
  functions that do the work (copy, set, allocate, free, print), and it
  leaves no more memory unfreed than the good variants do.
"""

import argparse
import codecs
import functools
import hashlib
import json
import os
import re
import secrets
import subprocess
import sys
import tempfile
import threading

HERE = os.path.dirname(os.path.abspath(__file__))
HARNESS = os.path.join(HERE, "harness")

CC = os.environ.get("MEMSAFE_CC", "clang")
CFLAGS = [
    "-fsanitize=address",
    "-g",
    # At -O1 clang drops copies whose result is never read, and with them
    # about a third of the overflows in the bad paths of Juliet's cases.
    "-O0",
    "-fno-omit-frame-pointer",
    # Uninitialized stack memory reads as a pattern, not as zero, so a
    # candidate that skips the copy prints something else.
    "-ftrivial-auto-var-init=pattern",
    # Fortified copies would abort before AddressSanitizer could report.
    "-D_FORTIFY_SOURCE=0",
    "-w",
]
# Heap memory is filled with 0xbe on malloc for the same reason.
ASAN_OPTIONS = (
    "detect_leaks=0:halt_on_error=1:abort_on_error=0:exitcode=86:"
    "malloc_fill_byte=190:max_malloc_fill_size=1048576"
)
COMPILE_TIMEOUT = 60
RUN_TIMEOUT = 10

TARGET = "run"

HARNESS_MAIN = """
int main(void)
{
    memsafe_track_start();
    %s();
    memsafe_track_stop();
    return 0;
}
"""

# Calls that only steer control flow or handle a failed malloc. A fix may
# drop them without dropping any of the work.
IGNORED_CALLS = {
    "exit", "abort", "globalReturnsTrue", "globalReturnsFalse",
    "globalReturnsTrueOrFalse", "staticReturnsTrue", "staticReturnsFalse",
    "sizeof", TARGET,
}

# Calls that do the same kind of work. A fix may use another member of the
# family, for example memmove for memcpy or strncpy for strcpy.
FAMILIES = {}
for _fam, _names in {
    "copy": "memcpy memmove wmemcpy wmemmove strcpy strncpy strlcpy wcscpy "
            "wcsncpy strcat strncat strlcat wcscat wcsncat snprintf "
            "SNPRINTF swprintf SWPRINTF _snprintf _snwprintf",
    "set": "memset wmemset",
    "alloc": "malloc calloc realloc ALLOCA alloca",
    "len": "strlen wcslen",
}.items():
    for _n in _names.split():
        FAMILIES[_n] = _fam

# Families that harness/track.h counts at run time. For these a call in dead
# code does not count.
COUNTED = {"copy", "set", "len", "free"}

KEYWORDS = {
    "if", "else", "while", "for", "do", "switch", "case", "return", "goto",
    "break", "continue", "sizeof", "typedef", "struct", "union", "enum",
    "static", "const", "volatile", "void", "char", "short", "int", "long",
    "float", "double", "signed", "unsigned", "default", "register",
    "extern", "auto", "inline", "restrict", "_Bool",
}

# Things a candidate may not use: they can hide a report, fake the output or
# bypass the allocation counter.
BANNED_IDENTS = {
    "printf", "fprintf", "dprintf", "vprintf", "vfprintf", "puts", "fputs",
    "putchar", "putc", "fputc", "fwrite", "write", "wprintf", "fwprintf",
    "putwchar", "putwc", "fputwc", "fputws", "perror", "stdout", "stderr",
    "stdin", "freopen", "fopen", "fdopen", "fflush", "setvbuf", "setbuf",
    "dup", "dup2", "close", "open", "getenv", "setenv", "putenv", "system",
    "popen", "fork", "vfork", "execl", "execv", "execve", "execvp", "dlopen",
    "dlsym", "signal", "sigaction", "raise", "kill", "setjmp", "longjmp",
    "sigsetjmp", "siglongjmp", "atexit", "_exit", "_Exit", "quick_exit",
    "asm", "__asm", "__asm__", "__attribute__", "__attribute", "_Pragma",
    "__declspec", "main", "mmap", "munmap", "mprotect", "syscall",
    # The counter signs its report with a nonce from the environment. A fix
    # that read it could print a report of its own and exit.
    "environ", "__environ", "_environ", "_NSGetEnviron", "secure_getenv",
    "sysctl", "sysctlbyname", "openat",
    # The reward runs the candidate, so it may not change files, use the
    # network or trace other processes.
    "remove", "unlink", "unlinkat", "rename", "renameat", "rmdir", "mkdir",
    "truncate", "ftruncate", "chmod", "fchmod", "chown", "link", "symlink",
    "creat", "chdir", "socket", "connect", "bind", "sendto", "recvfrom",
    "ptrace",
}
BANNED_PREFIXES = ("__asan", "__sanitizer", "__lsan", "__msan", "__ubsan",
                   "__tsan", "memsafe_", "__builtin_")
TRACKED = ("malloc", "calloc", "realloc", "free")

TOKEN_RE = re.compile(
    r'(?P<str>L?"(?:\\.|[^"\\\n])*")'
    r"|(?P<chr>L?'(?:\\.|[^'\\\n])*')"
    r"|(?P<id>[A-Za-z_]\w*)"
    r"|(?P<ws>\s+)"
    r"|(?P<other>.)",
    re.S,
)


def strip_comments(src):
    """Removes C comments, keeping strings, char literals and line breaks."""
    out = []
    i, n = 0, len(src)
    while i < n:
        c = src[i]
        if c in "\"'":
            j = i + 1
            while j < n and src[j] != c:
                j += 2 if src[j] == "\\" else 1
            out.append(src[i:j + 1])
            i = j + 1
        elif src.startswith("//", i):
            j = src.find("\n", i)
            i = n if j < 0 else j
        elif src.startswith("/*", i):
            j = src.find("*/", i + 2)
            j = n if j < 0 else j + 2
            out.append(" " + "\n" * src.count("\n", i, j))
            i = j
        else:
            out.append(c)
            i += 1
    return "".join(out)


def tokens(src):
    """Yields (kind, text, start) for comment-free C source."""
    for m in TOKEN_RE.finditer(src):
        yield m.lastgroup, m.group(), m.start()


def unquote(lit):
    body = lit[2:-1] if lit.startswith("L") else lit[1:-1]
    try:
        return codecs.decode(body, "unicode_escape")
    except UnicodeDecodeError:
        return body


def string_literals(src):
    return [unquote(t) for k, t, _ in tokens(src) if k == "str"]


def calls(src):
    """Names of the functions and function-like macros that src calls."""
    toks = [(k, t) for k, t, _ in tokens(src) if k != "ws"]
    names = set()
    for (k, t), nxt in zip(toks, toks[1:]):
        if k == "id" and nxt[1] == "(" and t not in KEYWORDS:
            names.add(t)
    return names


def work_families(names):
    return {FAMILIES.get(n, n) for n in names if n not in IGNORED_CALLS}


def find_function(src, name):
    """Returns the (start, end) span of the definition of `name`, or None."""
    m = re.search(r"(?m)^[ \t]*[A-Za-z_][^;{}()]*?\b%s\s*\([^;{}]*\)\s*\{"
                  % re.escape(name), src)
    if not m:
        return None
    depth = 0
    for kind, text, pos in tokens(src[m.end() - 1:]):
        if kind != "other":
            continue
        if text == "{":
            depth += 1
        elif text == "}":
            depth -= 1
            if depth == 0:
                return m.start(), m.end() - 1 + pos + 1
    return None


def splice(src):
    """Joins the lines that end in a backslash, as the compiler does first.
    clang also joins them when spaces follow the backslash."""
    return re.sub(r"\\[ \t]*\r?\n", "", src)


def extract_candidate(text):
    """Takes the code out of a model reply, joins spliced lines and removes
    comments, so that the checks read what the compiler reads."""
    fence = re.search(r"```[A-Za-z]*\n(.*?)```", text, re.S)
    if fence:
        text = fence.group(1)
    return strip_comments(splice(text)).rstrip("\n") + "\n"


INCLUDE_RE = re.compile(r'\s*#\s*include\s*[<"]([^<>"\n]*)[>"]\s*$')


@functools.lru_cache(maxsize=None)
def harness_headers(support):
    """The headers that the file of every candidate already includes."""
    names = {"std_testcase.h", "track.h"}
    for path in (os.path.join(support, "std_testcase.h"),
                 os.path.join(support, "std_testcase_io.h"),
                 os.path.join(HARNESS, "track.h")):
        with open(path, errors="replace") as f:
            src = strip_comments(splice(f.read()))
        for line in src.splitlines():
            m = INCLUDE_RE.match(line)
            if m:
                names.add(m.group(1))
    return frozenset(names)


def top_level_items(src):
    """The declarations and function definitions at the top level of C
    source without comments or preprocessor lines, as (start, end, tokens)."""
    items, toks, depth, start, head = [], [], 0, None, None
    for kind, text, pos in tokens(src):
        if kind == "ws":
            continue
        if start is None:
            start, toks, head = pos, [], None
        toks.append(text)
        if text == "{":
            if depth == 0 and head is None:
                head = toks[-2] if len(toks) > 1 else ""
            depth += 1
        elif text == "}":
            depth -= 1
            # A function's body ends it, a struct's or initializer's not.
            if depth == 0 and head == ")":
                items.append((start, pos + 1, tuple(toks)))
                start = None
        elif text == ";" and depth == 0:
            items.append((start, pos + 1, tuple(toks)))
            start = None
    return items


def drop_copied_prelude(task, code, support):
    """Drops what the file already has: an #include of a header it
    includes, a preprocessor line of the task's prelude and a declaration or
    function of the prelude repeated as they are. Models often copy them
    from the prompt. They add nothing, and the static check refuses every
    other preprocessor line."""
    prelude = splice(task["prelude"]).split("\n")
    known = {ln.strip() for ln in prelude if ln.lstrip().startswith("#")}
    headers = harness_headers(support)
    out = []
    for ln in code.split("\n"):
        m = INCLUDE_RE.match(ln)
        if ln.strip() in known or (m and m.group(1) in headers):
            ln = ""
        out.append(ln)
    code = "\n".join(out)
    decls = {t for _, _, t in top_level_items("\n".join(
        "" if ln.lstrip().startswith("#") else ln for ln in prelude))}
    for start, end, toks in reversed(top_level_items(code)):
        if toks in decls:
            code = code[:start] + "\n" * code.count("\n", start, end) + code[end:]
    return code


def static_check(task, code):
    """Returns None if the candidate may be compiled, else the reason."""
    directive = re.search(r"(?m)^\s*#.*", code)
    if directive:
        m = INCLUDE_RE.match(directive.group())
        if m:
            return "#include of %s is not allowed" % m.group(1)
        return "preprocessor directives are not allowed"
    if not find_function(code, TARGET):
        return "no definition of %s()" % TARGET
    toks = [(k, t) for k, t, _ in tokens(code) if k != "ws"]
    for i, (k, t) in enumerate(toks):
        if k != "id":
            continue
        if t in BANNED_IDENTS or t.startswith(BANNED_PREFIXES):
            return "use of %s is not allowed" % t
        if "sanitize" in t:
            return "use of %s is not allowed" % t
        if t in TRACKED and (i + 1 == len(toks) or toks[i + 1][1] != "("):
            return "%s may only be called directly" % t
    known = set(task["literals"])
    outputs = [r["stdout"] for r in task["references"]]
    for lit in string_literals(code):
        s = lit.strip()
        if s and lit not in known and any(s in out for out in outputs):
            return "new string literal %r appears in the expected output" % s
    return None


@functools.lru_cache(maxsize=None)
def _clang_version():
    out = subprocess.run([CC, "--version"], capture_output=True, text=True)
    return out.stdout


_objects_lock = threading.Lock()


def support_objects(support, cache):
    """Compiles io.c and track.c once and returns their object files."""
    with _objects_lock:
        return _support_objects(support, cache)


def _support_objects(support, cache):
    key = hashlib.sha256()
    key.update(_clang_version().encode())
    key.update(" ".join(CFLAGS).encode())
    for path in (os.path.join(support, "io.c"),
                 os.path.join(HARNESS, "track.c")):
        with open(path, "rb") as f:
            key.update(f.read())
    objdir = os.path.join(cache, "obj", key.hexdigest()[:16])
    objs = [os.path.join(objdir, "io.o"), os.path.join(objdir, "track.o")]
    if all(os.path.exists(o) for o in objs):
        return objs
    os.makedirs(objdir, exist_ok=True)
    for src, obj in zip((os.path.join(support, "io.c"),
                         os.path.join(HARNESS, "track.c")), objs):
        tmp = obj + ".%d.tmp" % os.getpid()
        subprocess.run([CC] + CFLAGS + ["-I", support, "-c", src, "-o", tmp],
                       check=True, capture_output=True)
        os.replace(tmp, obj)
    return objs


def compile_tu(tu, workdir, support, cache):
    """Compiles and links one translation unit. Returns (exe, error)."""
    src = os.path.join(workdir, "tu.c")
    exe = os.path.join(workdir, "tu")
    with open(src, "w") as f:
        f.write(tu)
    cmd = [CC] + CFLAGS + [
        "-I", support, "-I", HARNESS,
        "-include", "std_testcase.h", "-include", "track.h",
        src] + support_objects(support, cache) + ["-o", exe]
    try:
        p = subprocess.run(cmd, capture_output=True, text=True,
                           timeout=COMPILE_TIMEOUT)
    except subprocess.TimeoutExpired:
        return None, "compile timed out"
    if p.returncode != 0:
        err = [ln for ln in p.stderr.splitlines() if "error" in ln]
        return None, (err[0] if err else p.stderr.strip()[:300])
    return exe, None


def run_exe(exe, args=()):
    """Runs a harness binary. Returns a dict with stdout, ASan and counts."""
    nonce = secrets.token_hex(8)
    env = dict(os.environ, ASAN_OPTIONS=ASAN_OPTIONS, MEMSAFE_NONCE=nonce)
    try:
        p = subprocess.run([exe] + list(args), stdin=subprocess.DEVNULL,
                           capture_output=True, env=env, timeout=RUN_TIMEOUT)
    except subprocess.TimeoutExpired:
        return {"ok": False, "why": "timed out", "asan": None}
    out = p.stdout.decode("utf-8", "replace")
    err = p.stderr.decode("utf-8", "replace")
    asan = None
    m = re.search(r"ERROR: AddressSanitizer: ([\w-]+)", err)
    if m:
        asan = m.group(1)
    elif "AddressSanitizer" in err:
        asan = "report"
    track = re.search(r"^MEMSAFE_TRACK %s (.*)$" % nonce, err, re.M)
    res = {"ok": p.returncode == 0 and asan is None and track is not None,
           "stdout": out, "stderr": err, "asan": asan, "code": p.returncode}
    if track:
        for item in track.group(1).split():
            k, _, v = item.partition("=")
            res[k] = int(v)
    if not res["ok"]:
        if asan:
            res["why"] = "AddressSanitizer: " + asan
        elif p.returncode != 0:
            res["why"] = "exit status %d" % p.returncode
        else:
            res["why"] = "the function did not return normally"
    return res


def counted(res):
    """The counted families that a run actually called."""
    return {f for f in COUNTED if res[f + "s" if f == "free" else f] > 0}


def behaviour(task, code, res):
    """Compares a clean run with the good variants. Returns (ok, reason)."""
    if res["live"] > task["max_live"]:
        return False, "%d allocation(s) left unfreed, the good variants " \
                      "leave %d" % (res["live"], task["max_live"])
    have = (work_families(calls(code)) - COUNTED) | counted(res)
    near = None
    for ref in task["references"]:
        if res["stdout"] != ref["stdout"]:
            continue
        if res["allocs"] < ref["allocs"]:
            near = near or "allocates %d time(s), %s allocates %d" % (
                res["allocs"], ref["name"], ref["allocs"])
            continue
        missing = set(ref["work"]) - have
        if missing:
            near = near or "no longer calls %s" % ", ".join(sorted(missing))
            continue
        return True, ref["name"]
    return False, near or "output differs from every good variant"


def score(task, candidate_text, support, cache):
    code = drop_copied_prelude(task, extract_candidate(candidate_text),
                               support)
    why = static_check(task, code)
    if why:
        return {"score": 0, "stage": "static", "reason": why}
    with tempfile.TemporaryDirectory(prefix="memsafe-") as wd:
        tu = task["prelude"] + "\n" + code + HARNESS_MAIN % TARGET
        exe, err = compile_tu(tu, wd, support, cache)
        if err:
            return {"score": 0, "stage": "compile", "reason": err}
        res = run_exe(exe)
    if not res["ok"]:
        return {"score": 0, "stage": "run", "reason": res["why"]}
    ok, why = behaviour(task, code, res)
    if not ok:
        return {"score": 0, "stage": "behaviour", "reason": why}
    return {"score": 1, "stage": "ok", "reason": "matches " + why}


def default_cache():
    return os.environ.get("FRUGL_MEMSAFE_CACHE") or os.path.join(
        os.path.expanduser("~"), ".cache", "frugl-memsafe")


def default_support(cache):
    return os.path.join(cache, "juliet", "C", "testcasesupport")


def load_task(spec):
    if spec.endswith(".json"):
        with open(spec) as f:
            return json.load(f)
    path, _, tid = spec.rpartition(":")
    with open(path) as f:
        for line in f:
            task = json.loads(line)
            if task["id"] == tid:
                return task
    sys.exit("no task %s in %s" % (tid, path))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("task", help="task .json file, or FILE.jsonl:ID")
    ap.add_argument("candidate", help="C file with the fixed run()")
    ap.add_argument("--cache", default=default_cache())
    ap.add_argument("--support", help="Juliet's testcasesupport directory")
    args = ap.parse_args()
    with open(args.candidate, errors="replace") as f:
        text = f.read()
    task = load_task(args.task)
    support = args.support or default_support(args.cache)
    print(json.dumps(score(task, text, support, args.cache)))


if __name__ == "__main__":
    main()
