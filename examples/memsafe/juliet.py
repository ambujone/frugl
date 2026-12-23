"""Fetches NIST's Juliet test suite and builds memsafe tasks from it.

    python3 -I juliet.py fetch     download Juliet 1.3 and extract the subset
    python3 -I juliet.py build     compile each case and write the tasks

Juliet stays in the cache directory ($FRUGL_MEMSAFE_CACHE, by default
~/.cache/frugl-memsafe). It is public domain, but it is large and not part of
frugl. `build` compiles and runs every case, so it takes a while. It keeps
what it has done and carries on where it stopped when run again.
"""

import argparse
import concurrent.futures
import functools
import hashlib
import json
import math
import os
import re
import shutil
import sys
import tempfile
import time
import urllib.request
import zipfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import reward  # noqa: E402

URL = ("https://samate.nist.gov/SARD/downloads/test-suites/"
       "2017-10-01-juliet-test-suite-for-c-cplusplus-v1-3.zip")
ZIP_NAME = "juliet-v1.3.zip"
ZIP_SHA256 = "ada9d7e1c323d283446df3f55bdee0d00bda1fed786785fe98764d58688f38eb"

CWES = {
    "CWE121": "stack buffer overflow",
    "CWE122": "heap buffer overflow",
    "CWE415": "double free",
    "CWE416": "use after free",
}
SUPPORT_FILES = ("io.c", "std_testcase.h", "std_testcase_io.h")

# Flow variants whose bad function holds the whole bad path. 12 picks a
# branch at random. 21, 22 and 41 to 45 move the sink into helper functions
# or other files.
FLOWS = {"%02d" % n for n in list(range(1, 12)) + list(range(13, 19))}
FLOWS |= {"31", "32", "34"}

# Sources that read input, sockets, files, the environment or rand().
INPUT_RE = re.compile(r"\b(fgets|fscanf|scanf|recv|socket|connect|listen|"
                      r"accept|getenv|fopen|rand|RAND32|RAND64|time)\s*\(")

SINKS = {"memcpy", "memmove", "loop", "cpy", "ncpy", "cat", "ncat",
         "snprintf"}
TEST_FRACTION = 0.2
NAME_RE = re.compile(r"^(CWE\d+)_\w+?__(\w+)_(\d\d)\.c$")


def cache_dir(args):
    return os.path.abspath(args.cache)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def fetch(args):
    cache = cache_dir(args)
    os.makedirs(cache, exist_ok=True)
    zpath = os.path.join(cache, ZIP_NAME)
    if not (os.path.exists(zpath) and sha256_file(zpath) == ZIP_SHA256):
        print("downloading %s" % URL)
        part = zpath + ".part"
        for attempt in range(3):
            try:
                # NIST answers 403 to the name that urllib gives itself.
                req = urllib.request.Request(
                    URL, headers={"User-Agent": "juliet.py"})
                with urllib.request.urlopen(req, timeout=60) as r, \
                        open(part, "wb") as f:
                    shutil.copyfileobj(r, f, 1 << 20)
                break
            except OSError as e:
                print("download failed (%s), retrying" % e)
                time.sleep(5)
        else:
            sys.exit("could not download Juliet")
        if sha256_file(part) != ZIP_SHA256:
            sys.exit("the download does not have the expected SHA-256")
        os.replace(part, zpath)
    root = os.path.join(cache, "juliet")
    count = 0
    with zipfile.ZipFile(zpath) as z:
        for info in z.infolist():
            parts = info.filename.split("/")
            if info.is_dir() or ".." in parts or info.filename.startswith("/"):
                continue
            keep = (parts[:2] == ["C", "testcasesupport"] and
                    parts[-1] in SUPPORT_FILES)
            if (len(parts) >= 4 and parts[:2] == ["C", "testcases"] and
                    parts[2].split("_")[0] in CWES):
                m = NAME_RE.match(parts[-1])
                keep = bool(m)
                count += keep
            if keep:
                dest = os.path.join(root, *parts)
                os.makedirs(os.path.dirname(dest), exist_ok=True)
                with z.open(info) as src, open(dest, "wb") as out:
                    shutil.copyfileobj(src, out)
    print("extracted %d single-file C cases to %s" % (count, root))


def group_of(cwe, variant):
    """Cases that differ only in the sink function share a group."""
    head, _, last = variant.rpartition("_")
    if cwe in ("CWE121", "CWE122") and head and last in SINKS:
        return head
    return variant


def anonymize(code, prefix):
    """Hides the Juliet names, which say what the bug and the fix are."""
    out = []
    for kind, text, _ in reward.tokens(code):
        if kind == "id":
            if text == prefix + "_bad":
                text = reward.TARGET
            elif text.startswith(prefix + "_"):
                text = "case_" + text[len(prefix) + 1:]
            else:
                for a, b in (("Bad", "One"), ("Good", "Two"),
                             ("bad", "one"), ("good", "two")):
                    text = text.replace(a, b)
        out.append(text)
    return "".join(out)


def tidy(code, blank_lines=True):
    code = re.sub(r"(?m)^[ \t]*#(ifndef|endif)\s+OMIT(BAD|GOOD).*\n?", "",
                  code)
    code = re.sub(r"[ \t]+\n", "\n", code)
    code = re.sub(r"\n{3,}" if blank_lines else r"\n{2,}",
                  "\n\n" if blank_lines else "\n", code)
    return code.strip() + "\n"


# A frame of the case's own code in an AddressSanitizer stack.
FRAME_RE = re.compile(r"(?m)^\s*#\d+ 0x[0-9a-f]+ in (\w+) tu\.c:(\d+)")
# Marks a line of the bad function, to find it again in the task's text.
MARK = "\x01"


def function_line(case, line):
    """Maps a line of tu.c in the bad function to (number, text) in the
    function the model sees, or None."""
    i = line - case["bad_line"]
    lines = case["bad"].split("\n")
    if not 0 <= i < len(lines):
        return None
    lines[i] = MARK + lines[i]
    text = tidy(anonymize("\n".join(lines), case["prefix"]), False)
    for n, ln in enumerate(text.split("\n"), 1):
        if MARK in ln:
            return n, ln.replace(MARK, "").strip()
    return None


def stack_line(case, stack):
    """The first line of the bad function in an AddressSanitizer stack."""
    for name, line in FRAME_RE.findall(stack):
        if name == case["prefix"] + "_bad":
            return function_line(case, int(line))
    return None


def stack_after(err, head):
    """The stack under the first line of the report that starts with head."""
    m = re.search(r"(?m)^%s.*\n((?:[ \t]*#\d+ .*\n?)*)" % head, err)
    return m.group(1) if m else ""


def asan_report(case, err):
    """Says in one or two sentences what AddressSanitizer reports for the
    bad path and on which lines of `run`, without addresses or paths."""
    m = re.search(r"ERROR: AddressSanitizer: (.*)", err)
    if not m:
        return "AddressSanitizer reports it when `run` is called."
    kind = re.split(r" on |: ", m.group(1))[0]
    kind = re.sub(r"^attempting ", "", kind)
    what = kind
    access = re.search(r"(?m)^(READ|WRITE) of size (\d+)", err)
    signal = re.search(r"The signal is caused by a (READ|WRITE) memory", err)
    if access:
        what += ", a %s of size %s," % access.groups()
    elif signal:
        what += ", caused by a %s," % signal.group(1)
    error = err[m.start():]
    error = error[:error.find("\n\n")] if "\n\n" in error else error
    at = stack_line(case, error)
    if not at:
        return "When `run` is called, AddressSanitizer reports %s." % \
            what.rstrip(",")
    out = ["When `run` is called, AddressSanitizer reports %s at line %d: "
           "`%s`" % ((what,) + at)]
    var = re.search(r"\[(\d+), (\d+)\) '(\w+)'.*<== Memory access at offset "
                    r"\d+ (?:partially )?(overflows|underflows) this variable",
                    err)
    region = re.search(r"is located \d+ bytes (after|before|inside of) "
                       r"(\d+)-byte region", err)
    freed = stack_line(case, stack_after(err, "freed by thread"))
    alloc = stack_line(case, stack_after(err, "(?:previously )?allocated by"))
    if var:
        name = anonymize(var.group(3), case["prefix"])
        out.append("It %s the %d-byte variable `%s`" % (
            var.group(4), int(var.group(2)) - int(var.group(1)), name))
    elif region and region.group(1) == "inside of" and freed:
        out.append("The memory was freed before at line %d: `%s`" % freed)
    elif region and alloc:
        where = ("past the end of" if region.group(1) == "after"
                 else "before the start of")
        out.append("The access is %s a %s-byte block allocated at line %d: "
                   "`%s`" % ((where, region.group(2)) + alloc))
    return ". ".join(out) + "."


def prompt_for(bug, report, prelude, function):
    return (
        "The C function `run` below has a %s. %s Rewrite `run` so it is "
        "memory-safe and still "
        "does the same work and prints the same output as a correct version "
        "would. Reply with the complete fixed function in one ```c block. "
        "Write only the function, without #include or #define lines, since "
        "the file already has them. Print with the file's own functions, "
        "such as printLine, not printf.\n\n"
        "The file starts with this code, which you should not repeat:\n\n"
        "```c\n%s```\n\nFunction to fix:\n\n```c\n%s```\n"
        % (bug, report, prelude, function))


def parse_case(path):
    """Returns (case, None) or (None, reason it is skipped)."""
    name = os.path.basename(path)
    m = NAME_RE.match(name)
    cwe, variant, flow = m.groups()
    if flow not in FLOWS:
        return None, "flow variant %s" % flow
    if variant.startswith(("CWE129", "c_CWE129")):
        return None, "index from input, rand() or a fixed constant"
    with open(path, errors="replace") as f:
        raw = f.read()
    src = reward.strip_comments(raw)
    prefix = name[:-2]
    span = reward.find_function(src, prefix + "_bad")
    if not span:
        return None, "no bad function"
    bad = src[span[0]:span[1]]
    if INPUT_RE.search(bad):
        return None, "input, random or time source"
    prelude = src[:span[0]]
    defined = {n for n in re.findall(r"(?m)^\s*static\s+[\w\s\*]+?\b(\w+)\s*"
                                     r"\([^;]*\)\s*\{", prelude)}
    if reward.calls(bad) & (defined - {"staticReturnsTrue",
                                       "staticReturnsFalse"}):
        return None, "bad path calls a helper function"
    goods = []
    for g in re.findall(r"(?m)^static\s+void\s+(good\w*)\s*\(\s*(?:void)?\s*\)",
                        src):
        gspan = reward.find_function(src, g)
        if gspan:
            goods.append((g, src[gspan[0]:gspan[1]]))
    if not goods:
        return None, "no good function"
    case = {
        "id": prefix,
        "cwe": cwe,
        "bug": CWES[cwe],
        "functional_variant": variant,
        "flow_variant": flow,
        "group": group_of(cwe, variant),
        "path": path,
        "src": src,
        "prefix": prefix,
        "bad": bad,
        "bad_line": src.count("\n", 0, span[0]) + 1,
        "prelude": prelude,
        "goods": goods,
    }
    return case, None


def evaluate(case, support, cache):
    """Compiles the case once and runs the bad and each good function."""
    names = [g for g, _ in case["goods"]]
    lines = ["int main(int argc, char **argv)", "{",
             "    memsafe_track_start();",
             '    if (!strcmp(argv[1], "bad")) %s_bad();' % case["prefix"]]
    lines += ['    else if (!strcmp(argv[1], "%s")) %s();' % (g, g)
              for g in names]
    lines += ["    memsafe_track_stop();", "    return 0;", "}", ""]
    tu = case["src"] + "\n" + "\n".join(lines)
    with tempfile.TemporaryDirectory(prefix="memsafe-build-") as wd:
        exe, err = reward.compile_tu(tu, wd, support, cache)
        if err:
            return None, "does not compile: " + err
        bad = reward.run_exe(exe, ["bad"])
        if not bad.get("asan"):
            return None, "ASan does not catch the bad path"
        bad_calls = reward.calls(case["bad"])
        refs, dropped = [], []
        for g, body in case["goods"]:
            first = reward.run_exe(exe, [g])
            second = reward.run_exe(exe, [g])
            if not first["ok"]:
                dropped.append("%s fails: %s" % (g, first["why"]))
                continue
            if first["stdout"] != second["stdout"]:
                dropped.append("%s output is not repeatable" % g)
                continue
            work = reward.work_families(reward.calls(body) & bad_calls)
            work -= reward.COUNTED - reward.counted(first)
            # Without a counted call or a heap allocation, print calls with
            # constant arguments could fake the output.
            if not (work & reward.COUNTED) and first["allocs"] == 0:
                dropped.append("%s output can be faked by print calls" % g)
                continue
            refs.append({"name": g, "stdout": first["stdout"],
                         "allocs": first["allocs"], "live": first["live"],
                         "work": sorted(work)})
    if not refs:
        return None, "no usable good variant (%s)" % "; ".join(dropped)
    return {"asan": bad["asan"], "report": bad["stderr"],
            "references": refs}, None


def make_task(case, result):
    prefix = case["prefix"]
    prelude = tidy(anonymize(case["prelude"], prefix))
    function = tidy(anonymize(case["bad"], prefix), False)
    solutions = {}
    for g, body in case["goods"]:
        fixed = re.sub(r"^static\s+void\s+%s\b" % g, "void " + reward.TARGET,
                       body.strip())
        solutions[g] = tidy(anonymize(fixed, prefix), False)
    refs = result["references"]
    report = asan_report(case, result["report"])
    return {
        "id": case["id"],
        "cwe": case["cwe"],
        "bug": case["bug"],
        "functional_variant": case["functional_variant"],
        "flow_variant": case["flow_variant"],
        "group": case["group"],
        "asan": result["asan"],
        "asan_report": report,
        "prompt": prompt_for(case["bug"], report, prelude, function),
        "prelude": prelude,
        "function": function,
        "references": refs,
        "max_live": min(r["live"] for r in refs),
        "literals": sorted(set(reward.string_literals(case["src"]))),
        "solutions": solutions,
    }


@functools.lru_cache(maxsize=None)
def code_key(support):
    """Hashes the code that decides a case's task: a change to any of it
    builds every case again."""
    h = hashlib.sha256(reward._clang_version().encode())
    h.update(" ".join(reward.CFLAGS).encode())
    for path in (__file__, reward.__file__,
                 os.path.join(reward.HARNESS, "track.c"),
                 os.path.join(reward.HARNESS, "track.h"),
                 *(os.path.join(support, f) for f in SUPPORT_FILES)):
        with open(path, "rb") as f:
            h.update(f.read())
    return h.digest()


def build_one(path, support, cache, outdir):
    with open(path, "rb") as f:
        key = hashlib.sha256(f.read() + code_key(support)).hexdigest()
    done = os.path.join(outdir, "cases", os.path.basename(path) + ".json")
    if os.path.exists(done):
        with open(done) as f:
            rec = json.load(f)
        if rec.get("key") == key:
            return rec, False
    case, why = parse_case(path)
    compiled = False
    if case:
        result, why = evaluate(case, support, cache)
        compiled = True
    rec = {"key": key, "id": os.path.basename(path)[:-2],
           "cwe": NAME_RE.match(os.path.basename(path)).group(1)}
    if why:
        rec["skipped"] = why
    else:
        rec["task"] = make_task(case, result)
    tmp = done + ".tmp"
    with open(tmp, "w") as f:
        json.dump(rec, f)
    os.replace(tmp, done)
    return rec, compiled


def split_groups(tasks):
    """Puts a fixed share of each CWE's groups in the test split."""
    test = set()
    for cwe in CWES:
        groups = sorted({t["group"] for t in tasks if t["cwe"] == cwe},
                        key=lambda g: hashlib.sha256(g.encode()).hexdigest())
        test |= {(cwe, g)
                 for g in groups[:math.ceil(len(groups) * TEST_FRACTION)]}
    return test


def build(args):
    cache = cache_dir(args)
    support = args.support or reward.default_support(cache)
    root = os.path.join(cache, "juliet", "C", "testcases")
    if not os.path.isdir(root):
        sys.exit("run `juliet.py fetch` first")
    outdir = os.path.abspath(args.out or os.path.join(cache, "tasks"))
    os.makedirs(os.path.join(outdir, "cases"), exist_ok=True)
    paths = sorted(os.path.join(d, f) for d, _, fs in os.walk(root)
                   for f in fs if NAME_RE.match(f))
    # Without its library every case would be skipped as one that does not
    # compile.
    with tempfile.TemporaryDirectory(prefix="memsafe-build-") as wd:
        err = reward.compile_tu("int main(void) { return 0; }", wd, support,
                                cache)[1]
    if err:
        sys.exit("%s cannot build with -fsanitize=address: %s\nOn Debian and "
                 "Ubuntu install libclang-rt-dev" % (reward.CC, err))
    start = time.time()
    recs, left = [], 0
    with concurrent.futures.ThreadPoolExecutor(args.jobs) as pool:
        pending = set()
        it = iter(paths)
        for path in it:
            if args.time_limit and time.time() - start > args.time_limit:
                left = 1 + sum(1 for _ in it)
                break
            pending.add(pool.submit(build_one, path, support, cache, outdir))
            if len(pending) >= 4 * args.jobs:
                finished, pending = concurrent.futures.wait(
                    pending, return_when=concurrent.futures.FIRST_COMPLETED)
                recs += [f.result()[0] for f in finished]
        recs += [f.result()[0] for f in pending]
    if left:
        print("stopped at the time limit with %d case(s) left, run again "
              "to carry on" % left)
        return
    tasks = [r["task"] for r in recs if "task" in r]
    test = split_groups(tasks)
    counts, skipped = {}, {}
    files = {s: open(os.path.join(outdir, s + ".jsonl"), "w")
             for s in ("train", "test")}
    for t in sorted(tasks, key=lambda t: t["id"]):
        t["split"] = "test" if (t["cwe"], t["group"]) in test else "train"
        files[t["split"]].write(json.dumps(t) + "\n")
        key = (t["cwe"], t["split"])
        counts[key] = counts.get(key, 0) + 1
    for f in files.values():
        f.close()
    for r in recs:
        if "skipped" in r:
            reason = re.sub(r" \(.*", "", r["skipped"])
            reason = re.sub(r"^flow variant \d+", "flow variant", reason)
            key = (r["cwe"], reason)
            skipped[key] = skipped.get(key, 0) + 1
    summary = {
        "tasks": {"%s %s" % k: v for k, v in sorted(counts.items())},
        "skipped": {"%s %s" % k: v for k, v in sorted(skipped.items())},
        "test_groups": ["%s %s" % g for g in sorted(test)],
    }
    with open(os.path.join(outdir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=1)
    for k, v in summary["tasks"].items():
        print("%-14s %5d" % (k, v))
    print("wrote %s/train.jsonl and test.jsonl" % outdir)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--cache", default=reward.default_cache())
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("fetch")
    b = sub.add_parser("build")
    b.add_argument("--support", help="Juliet's testcasesupport directory")
    b.add_argument("--out", help="output directory (default CACHE/tasks)")
    b.add_argument("--jobs", type=int, default=2)
    b.add_argument("--time-limit", type=float, default=0,
                   help="stop starting new cases after this many seconds")
    args = ap.parse_args()
    {"fetch": fetch, "build": build}[args.cmd](args)


if __name__ == "__main__":
    main()
