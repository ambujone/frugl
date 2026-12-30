#!/usr/bin/env python3
"""Decides which tests a pull request needs before its merge.

    ci-plan.py

prints, for the files that the checked out merge changes, `windows=part` or
`windows=full`, `metal=true` or `metal=false` and `crates=all` or the crates
whose tests can reach a changed file. Main runs the other Windows tests after the
merge and the macOS suite at night. A file or crate that this script does not
know needs everything, and so does a pull request into a release branch.

A test reaches the crates that its own crate depends on and every crate and page
that a file of its crate names, such as "../../frugl-front/tests/x.json".

    ci-plan.py --args linux|windows

prints the arguments of cargo for the tests that the pull request runs. Windows
runs the unit tests, all tests of frugl-cli and frugl-web and the two others that
have failed on Windows alone.

    NEEDS=... ci-plan.py --gate EVENT

fails unless each job that EVENT needs succeeded, so that a skipped job never
looks like a pass. NEEDS is the `needs` of GitHub as JSON.

    ci-plan.py --test

checks this script.
"""
import json
import os
import pathlib
import re
import subprocess
import sys

ROOT = pathlib.Path(__file__).parent.parent

# Each crate, and whether a change of it needs the tests with Metal before the
# merge. Only the Metal code does: free Macs are scarce and a pull request should
# not wait for one. The macOS suite at night tests the rest with Metal. A crate
# that is not here needs everything.
CRATES = {
    "frugl-autodiff": False,
    "frugl-cli": False,
    "frugl-codegen-c": False,
    "frugl-codegen-cuda": False,
    "frugl-codegen-metal": True,
    "frugl-codegen-wgsl": False,
    "frugl-front": False,
    "frugl-image": False,
    "frugl-interp": False,
    "frugl-ir": False,
    "frugl-kernels": False,
    "frugl-kit": False,
    "frugl-plan": False,
    "frugl-rewrites": False,
    "frugl-sched": False,
    "frugl-train": False,  # but see METAL_FILES
    "frugl-web": False,
}
METAL_FILES = {
    "crates/frugl-train/src/generate.rs",
    "crates/frugl-train/src/kv.rs",
    "crates/frugl-train/src/native.rs",
    "crates/frugl-train/src/short.rs",
    "crates/frugl-train/tests/metal.rs",
}
# Outside the crates. The tests read some of these, and none has a part of its
# own for Windows or Metal.
OTHER = re.compile(
    r"(assets|bench|changelog|docs|editors|examples|notebooks|proofs|spaces)/|[^/]+\.md$|LICENSE$|Dockerfile$"
    r"|pyproject\.toml$|scripts/(?!ci-)|\.github/workflows/(docs|mac-speed|new-prs|numbers|numbers-page|proofs)\.yml$"
)


def read_all(folder):
    texts = [p.read_bytes() for p in sorted(folder.rglob("*")) if p.suffix in (".rs", ".toml", ".py", ".mjs")]
    return b"\n".join(texts).decode(errors="replace")


def reached_by():
    """For each crate, the crates whose tests run code or read files of it, and
    what the files of each crate hold."""
    own = {p.parent.name: p.read_text(encoding="utf-8") for p in ROOT.glob("crates/*/Cargo.toml")}
    text = {crate: read_all(ROOT / "crates" / crate) for crate in own}
    names = lambda what, s: {name for name in re.findall(what, s) if name in own}
    code, tests = {}, {}
    for crate, manifest in own.items():
        parts = manifest.partition("[dev-dependencies]")
        code[crate], tests[crate] = (names(r"(?m)^(frugl-[a-z-]+)\b", part) for part in parts[::2])
        tests[crate] |= names(r"(frugl-[a-z-]+)/", text[crate])
    reached = {}
    for changed in own:
        users, more = {changed}, {changed}
        while more:
            more = {c for c in own if code[c] & users} - users
            users |= more
        reached[changed] = users | {c for c in own if tests[c] & users}
    # tests/proofs.rs opens each file that is named there.
    text["frugl-ir"] += (ROOT / "proofs/rules.txt").read_text(encoding="utf-8")
    return reached, text


def crates_of(files):
    """The crates whose tests can see a change of `files`, or None for all."""
    reached, text = reached_by()
    crates = set()
    for f in files:
        crate = re.match(r"crates/([^/]+)/", f)
        if crate and crate[1] in CRATES and crate[1] in reached:
            crates |= reached[crate[1]] | {c for c in text if f in text[c]}
        elif f.endswith(".md") and OTHER.match(f):
            crates |= {c for c in text if f in text[c]}
        else:
            return None
    return crates or None


def plan(files, base="main"):
    windows, metal, why = "part", "false", []
    for f in files:
        crate = re.match(r"crates/([^/]+)/(.+)", f)
        if crate and crate[1] in CRATES and crate[2] not in ("Cargo.toml", "build.rs"):
            if CRATES[crate[1]] or f in METAL_FILES:
                metal = "true"
        elif not OTHER.match(f):
            windows, metal = "full", "true"
            why.append(f)
    if not files:
        windows, metal, why = "full", "true", ["no list of files"]
    if base.startswith("release"):
        windows, metal, why = "full", "true", [f"the branch {base}"]
    return windows, metal, why


def changed():
    """The files that the merge commit of GitHub changes in main."""
    git = ["git", "-C", str(ROOT), "diff", "--name-only", "--no-renames", "-z", "HEAD^1", "HEAD"]
    done = subprocess.run(git, stdout=subprocess.PIPE)
    return done.stdout.decode().split("\0")[:-1] if done.returncode == 0 else []


def args_of(system, windows, crates):
    args = ["--workspace"] if crates is None else [a for c in sorted(crates) for a in ("-p", c)]
    if system == "windows" and windows == "part":
        # cargo refuses --lib if no crate has one. frugl-web has no unit tests.
        libs = [c for c in crates or CRATES if (ROOT / "crates" / c / "src/lib.rs").exists()]
        args += ["--lib", "--bins"] if libs else ["--bins"]
        on_windows = {"frugl-train": ["reward_windows"], "frugl-codegen-c": ["c_vs_interp"], "frugl-web": ["web"]}
        on_windows["frugl-cli"] = sorted(p.stem for p in (ROOT / "crates/frugl-cli/tests").glob("*.rs"))
        for crate, names in on_windows.items():
            if crates is None or crate in crates:
                args += [a for name in names for a in ("--test", name)]
    return args


def gate(needs, event):
    """The jobs that did not do what `event` needs of them."""
    result = {job: about["result"] for job, about in needs.items()}
    out = lambda job, name: needs[job]["outputs"].get(name)
    want = dict.fromkeys(needs, "success")
    # The same condition as that of the job.
    crates = (out("build", "crates") or "all").split()
    if "all" not in crates and "frugl-train" not in crates:
        want["test-more"] = "skipped"
    if event == "pull_request":
        want["tested"] = "skipped"
        if out("plan", "windows") == "part":
            want["checks-windows"] = "skipped"
        elif out("plan", "windows") != "full":
            want["plan"] = "a plan for Windows"
        if out("build-windows", "windows") != out("plan", "windows"):
            want["build-windows"] = "a build of what the plan says"
    elif event == "push":
        want["plan"] = "skipped"
        # The pull request ran these on exactly the same files.
        if out("tested", "tested") == "true":
            want["test"] = want["test-more"] = want["checks"] = "skipped"
    else:
        return [f"unknown event {event}"]
    return [f"{job} is {result[job]}, not {want[job]}" for job in needs if result[job] != want[job]]


def test():
    everything = ("full", "true")
    for files, want in [
        (["crates/frugl-cli/src/main.rs"], ("part", "false")),
        (["crates/frugl-train/src/nvrtc.rs", "examples/tiny/tiny.frugl"], ("part", "false")),
        (["crates/frugl-train/src/kv.rs"], ("part", "true")),
        (["crates/frugl-codegen-metal/src/lib.rs"], ("part", "true")),
        (["crates/frugl-sched/src/schedule.rs", "crates/frugl-plan/src/lib.rs"], ("part", "false")),
        ([".github/workflows/numbers-page.yml"], ("part", "false")),
        (["README.md", "scripts/numbers.py"], ("part", "false")),
        (["proofs/prove.py"], ("part", "false")),
        (["crates/frugl-cli/src/main.rs", "Cargo.lock"], everything),
        (["Cargo.toml"], everything),
        (["crates/frugl-cli/Cargo.toml"], everything),
        (["rust-toolchain.toml"], everything),
        ([".github/workflows/test.yml"], everything),
        ([".github/actions/keep-ccache/action.yml"], everything),
        (["scripts/ci-split.py"], everything),
        ([".config/nextest.toml"], everything),
        (["crates/frugl-new/src/lib.rs"], everything),
        (["new/file"], everything),
        ([], everything),
    ]:
        assert plan(files)[:2] == want, files
    assert plan(["README.md"], "release-0.5.14")[:2] == everything
    crates = {p.name for p in (ROOT / "crates").iterdir() if (p / "Cargo.toml").exists()}
    if crates != set(CRATES):
        # Everything runs for a crate that is not listed, so this is no fault.
        print("::warning::ci-plan.py should list the crates", *sorted(crates ^ set(CRATES)))
    for f in METAL_FILES:
        assert (ROOT / f).exists(), f"{f} is gone"

    def tests_for(*files):
        crates = crates_of(files)
        return crates and {c.removeprefix("frugl-") for c in crates}

    assert tests_for("crates/frugl-cli/src/main.rs", "changelog/new-line.md") == {"cli"}
    assert tests_for("crates/frugl-cli/src/main.rs", "docs/language.md") == {"cli", "front"}
    assert tests_for("crates/frugl-cli/tests/chip.rs") == {"cli", "ir"}, "proofs/rules.txt names it"
    # tests/pages.rs of frugl-cli reads every file. It runs there for the crates that do not reach frugl-cli.
    pages = (ROOT / ".github/workflows/pages.yml").read_text(encoding="utf-8")
    for crate, users in reached_by()[0].items():
        assert "frugl-cli" in users or f'"crates/{crate}/**"' in pages, f"add crates/{crate}/** to pages.yml"
    train = tests_for("crates/frugl-train/src/kv.rs")
    assert {"train", "cli", "web", "rewrites", "codegen-cuda"} <= train, "they depend on it"
    assert {"front", "autodiff"} <= train, "their tests read files of its tests"
    assert "interp" not in train
    everywhere = {c.removeprefix("frugl-") for c in CRATES}
    assert tests_for("crates/frugl-ir/src/lib.rs") >= everywhere - {"image"}
    for f in ["examples/tiny/tiny.frugl", "scripts/numbers.py", "Cargo.lock", "crates/frugl-new/src/lib.rs"]:
        assert tests_for("crates/frugl-cli/src/main.rs", f) is None, f
    assert tests_for("CHANGELOG.md") is None and tests_for() is None

    # The Windows part has the tests that found faults there.
    part = args_of("windows", "part", None)
    assert args_of("windows", "part", {"frugl-web"}) == ["-p", "frugl-web", "--lib", "--bins", "--test", "web"]
    assert "--lib" not in args_of("windows", "part", {"frugl-cli"}), "it has no library"
    assert args_of("windows", "full", None) == args_of("linux", "part", None) == ["--workspace"]
    for name in ["cli", "answers", "reward_windows", "c_vs_interp"]:
        assert name in part, name
        assert list(ROOT.glob(f"crates/*/tests/{name}.rs")), f"{name}.rs is gone"
    unit = (ROOT / "crates/frugl-train/src/nvrtc.rs").read_text(encoding="utf-8")
    assert "--lib" in part and "fn a_damaged_package_is_passed_over" in unit

    jobs = ["plan", "tested", "build", "build-windows", "test", "test-more", "test-windows", "checks", "checks-windows"]

    def needs(windows="part", tested="", built="", crates="", **results):
        n = {j: {"result": "success", "outputs": {}} for j in jobs}
        n["plan"]["outputs"] = {"windows": windows}
        n["build-windows"]["outputs"] = {"windows": built or windows}
        n["build"]["outputs"] = {"crates": crates}
        n["tested"]["outputs"] = {"tested": tested}
        for job, result in results.items():
            n[job.replace("_", "-")]["result"] = result
        return n

    skip = "skipped"
    ok = dict(checks_windows=skip)
    pr = lambda windows="part", **r: gate(needs(windows, **r) | {"tested": {"result": skip, "outputs": {}}}, "pull_request")
    assert not pr(**ok)
    assert not pr("full")
    assert pr("full", checks_windows=skip), "all of Windows was needed"
    assert pr(""), "there is no plan"
    assert pr("full", built="part"), "Windows built less than the plan says"
    assert not pr(crates="frugl-cli", test_more=skip, **ok)
    assert not pr(crates="frugl-cli frugl-train", **ok)
    assert pr(crates="frugl-cli frugl-train", test_more=skip, **ok), "it reaches the tests of training"
    for job in ["plan", "build", "build_windows", "test", "test_more", "test_windows", "checks"]:
        for bad in ["failure", "cancelled", skip]:
            assert pr(**ok, **{job: bad}), (job, bad)
    push = lambda **r: gate(needs(**{"plan": skip, **r}), "push")
    assert not push()
    assert not push(tested="true", test=skip, test_more=skip, checks=skip)
    assert push(test=skip), "nothing tested these files"
    for job in ["build", "build_windows", "test_windows", "checks_windows"]:
        assert push(tested="true", test=skip, test_more=skip, checks=skip, **{job: skip}), job
    assert gate(needs(), "schedule")
    print("ci-plan.py is right")


if sys.argv[1:] == ["--test"]:
    test()
elif sys.argv[1:2] == ["--gate"]:
    needs = json.loads(os.environ["NEEDS"])
    for job, about in needs.items():
        print(job, about["result"])
    wrong = gate(needs, sys.argv[2])
    print("\n".join(wrong) or "each job that was needed succeeded")
    sys.exit(bool(wrong))
else:
    files = changed()
    windows, metal, why = plan(files, os.environ.get("GITHUB_BASE_REF", ""))
    crates = None if why else crates_of(files)
    if sys.argv[1:2] == ["--args"]:
        print(*args_of(sys.argv[2], windows, crates))
        sys.exit()
    if why:
        print("everything runs for", *why, file=sys.stderr)
    print(f"windows={windows}\nmetal={metal}\ncrates={' '.join(sorted(crates)) if crates else 'all'}")
