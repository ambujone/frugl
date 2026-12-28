#!/usr/bin/env python3
"""Decides which tests a pull request needs before its merge.

    ci-plan.py

prints, for the files that the checked out merge changes, `windows=part` or
`windows=full` and `metal=true` or `metal=false`. Linux always runs in full.
Main runs the other Windows tests after the merge and the macOS suite at night.
A file or crate that this script does not know needs everything, and so does a
pull request into a release branch.

    ci-plan.py --windows-part

prints the arguments that build the Windows part: all unit tests, all tests of
frugl-cli and the two others that have failed on Windows alone.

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
    r"(assets|bench|docs|editors|examples|notebooks|proofs|spaces)/|[^/]+\.md$|LICENSE$|Dockerfile$"
    r"|pyproject\.toml$|scripts/(?!ci-)|\.github/workflows/(docs|mac-speed|new-prs|numbers|numbers-page|proofs)\.yml$"
)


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


def windows_part():
    names = sorted(p.stem for p in (ROOT / "crates/frugl-cli/tests").glob("*.rs"))
    args = ["--lib", "--bins"]
    for name in [*names, "reward_windows", "c_vs_interp"]:
        args += ["--test", name]
    return args


def gate(needs, event):
    """The jobs that did not do what `event` needs of them."""
    result = {job: about["result"] for job, about in needs.items()}
    out = lambda job, name: needs[job]["outputs"].get(name)
    want = dict.fromkeys(needs, "success")
    if event == "pull_request":
        want["tested"] = "skipped"
        if out("plan", "windows") == "part":
            want["checks-windows"] = "skipped"
        elif out("plan", "windows") != "full":
            want["plan"] = "a plan for Windows"
        if out("plan", "metal") == "false":
            want["metal"] = "skipped"
        elif out("plan", "metal") != "true":
            want["plan"] = "a plan for Metal"
        if out("build-windows", "windows") != out("plan", "windows"):
            want["build-windows"] = "a build of what the plan says"
    elif event == "push":
        want["plan"] = want["metal"] = "skipped"
        # The pull request ran these on exactly the same files.
        if out("tested", "tested") == "true":
            want["test"] = want["checks"] = "skipped"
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

    # The Windows part has the tests that found faults there.
    part = windows_part()
    for name in ["cli", "answers", "reward_windows", "c_vs_interp"]:
        assert name in part, name
        assert list(ROOT.glob(f"crates/*/tests/{name}.rs")), f"{name}.rs is gone"
    unit = (ROOT / "crates/frugl-train/src/nvrtc.rs").read_text(encoding="utf-8")
    assert "--lib" in part and "fn a_damaged_package_is_passed_over" in unit

    jobs = ["plan", "metal", "tested", "build", "build-windows", "test", "test-windows", "checks", "checks-windows"]

    def needs(windows="part", tested="", built="", mac="false", **results):
        n = {j: {"result": "success", "outputs": {}} for j in jobs}
        n["plan"]["outputs"] = {"windows": windows, "metal": mac}
        n["build-windows"]["outputs"] = {"windows": built or windows}
        n["tested"]["outputs"] = {"tested": tested}
        for job, result in results.items():
            n[job.replace("_", "-")]["result"] = result
        return n

    skip = "skipped"
    ok = dict(checks_windows=skip, metal=skip)
    pr = lambda windows="part", **r: gate(needs(windows, **r) | {"tested": {"result": skip, "outputs": {}}}, "pull_request")
    assert not pr(**ok)
    assert not pr("full", mac="true")
    assert not pr(checks_windows=skip, mac="true")
    for bad in ["failure", "cancelled", skip]:
        assert pr(checks_windows=skip, mac="true", metal=bad), "Metal was needed"
    assert pr(**ok, mac=""), "there is no plan for Metal"
    assert pr("full", mac="true", checks_windows=skip), "all of Windows was needed"
    assert pr(""), "there is no plan"
    assert pr("full", mac="true", built="part"), "Windows built less than the plan says"
    for job in ["plan", "build", "build_windows", "test", "test_windows", "checks"]:
        for bad in ["failure", "cancelled", skip]:
            assert pr(**ok, **{job: bad}), (job, bad)
    push = lambda **r: gate(needs(**{"plan": skip, "metal": skip, **r}), "push")
    assert not push()
    assert not push(tested="true", test=skip, checks=skip)
    assert push(test=skip), "nothing tested these files"
    for job in ["build", "build_windows", "test_windows", "checks_windows"]:
        assert push(tested="true", test=skip, checks=skip, **{job: skip}), job
    assert gate(needs(), "schedule")
    print("ci-plan.py is right")


if sys.argv[1:] == ["--test"]:
    test()
elif sys.argv[1:] == ["--windows-part"]:
    print(" ".join(windows_part()))
elif sys.argv[1:2] == ["--gate"]:
    needs = json.loads(os.environ["NEEDS"])
    for job, about in needs.items():
        print(job, about["result"])
    wrong = gate(needs, sys.argv[2])
    print("\n".join(wrong) or "each job that was needed succeeded")
    sys.exit(bool(wrong))
else:
    windows, metal, why = plan(changed(), os.environ.get("GITHUB_BASE_REF", ""))
    if why:
        print("everything runs for", *why, file=sys.stderr)
    print(f"windows={windows}\nmetal={metal}")
