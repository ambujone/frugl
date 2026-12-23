"""Builds the Hugging Face Space in spaces/teach from the page docs/teach.html.

    python3 scripts/teach-space.py            # writes the files and builds the two models
    python3 scripts/teach-space.py --check    # what CI runs, without the models

The files of the page are copied. The changes below let the page use the
modules that `frugl build --target web` writes, so the command needs zig or
clang 18 or newer with wasm-ld. README.md, index.html and teach/net.js of the
Space are written by hand. spaces/README.md says how to put the Space online.
"""
import pathlib
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
DOCS, SPACE = ROOT / "docs", ROOT / "spaces/teach"

COPIES = ["code.css", "code.js", "favicon.svg", "memory/shape.js", "teach/build.css", "teach/build.js", "teach/dots.js",
          "teach/talk.js"]


def program(steps):
    """The page sends the learning rate of each step. Here the program has it, the same as in talk.js."""
    return [
        ("    p = p - lr * (mh", "    p = p - rate * (mh"),
        ("  step(p, g, t) {\n",
         "  step(p, g, t) {\n"
         "    // It warms up for 50 steps and then follows a cosine.\n"
         f"    let rate = lr * min(t / 50.0, 1.0) * (0.02 + 0.49 * (1.0 + cos(3.14159265 * t / {steps}.0)));\n"),
    ]


CHANGES = {
    "teach/count.frugl": program(800),
    "teach/look.frugl": program(1600),
    "teach/talk-worker.js": [
        ('importScripts("talk.js");', 'importScripts("talk.js", "net.js");'),
        ("""  const get = async (f) => {
    const r = await fetch(f);
    if (!r.ok) throw new Error(f + ": HTTP status " + r.status);
    return r.arrayBuffer();
  };
  const program = async (name) => {
    let code = await get(name + "-fast.wasm");
    if (!WebAssembly.validate(code)) code = await get(name + ".wasm");
    return Talk.open(code);
  };
  const [count, look] = await Promise.all([program("count"), program("look")]);
  nets = { count, look };
""", "  nets = await Nets();\n"),
        ("    ai = Talk.make(nets[program], person, crypto.getRandomValues(new Uint32Array(1))[0] >>> 1);\n",
         "    const seed = crypto.getRandomValues(new Uint32Array(1))[0] >>> 1;\n"
         "    ai = Talk.make(await nets[program](seed), person, seed);\n"),
        ("function wake({", "async function wake({"),
        ("""  ai = Talk.empty(nets.look, words, 1);
  ai.numbers().set(all);
""", """  const net = await nets.look(1);
  net.put(all);
  ai = Talk.empty(net, words, 1);
"""),
        ("      wake(data.file);", "      await wake(data.file);"),
    ],
}


def changed(name, changes):
    text = (DOCS / name).read_text()
    for old, new in changes:
        if text.count(old) != 1:
            sys.exit(f"docs/{name} has this text {text.count(old)} times and not once:\n{old}\n"
                     "Change it in scripts/teach-space.py too.")
        text = text.replace(old, new)
    return text


def main():
    check = "--check" in sys.argv
    files = {name: changed(name, CHANGES.get(name, [])) for name in [*COPIES, *CHANGES]}
    for name, text in files.items():
        path = SPACE / name
        if not check:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text)
        elif not path.exists() or path.read_text() != text:
            sys.exit(f"spaces/teach/{name} is old. Run python3 scripts/teach-space.py")
    if not check:
        for name in ["count", "look"]:
            subprocess.run(["cargo", "run", "--release", "-q", "-p", "frugl-cli", "--", "build", f"spaces/teach/teach/{name}.frugl",
                            "--target", "web", "-o", "spaces/teach/teach"], cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
