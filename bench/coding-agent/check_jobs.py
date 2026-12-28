"""Checks the jobs without a model: python3 bench/coding-agent/check_jobs.py

The tests of each project pass as it is given to the agent. The hidden test
fails then and passes once the files of the reference fix are in place.
"""

import pathlib
import shutil
import subprocess
import sys
import tempfile

HERE = pathlib.Path(__file__).resolve().parent


def passes(repo, what):
    cmd = [sys.executable, "-B", "-m", "unittest", *what]
    try:
        r = subprocess.run(cmd, cwd=repo, capture_output=True, text=True, timeout=120)
    except subprocess.TimeoutExpired:
        return False, "it took more than 120 s"
    return r.returncode == 0, r.stderr


def hidden(repo, name):
    """Whether the hidden test of a job passes in `repo`, and what it said.
    The test comes from here each time, so nothing in `repo` can change it."""
    with tempfile.TemporaryDirectory() as t:
        copy = pathlib.Path(t) / "repo"
        shutil.copytree(repo, copy)
        shutil.copy(HERE / "hidden" / name / "test_hidden.py", copy / "test_hidden.py")
        return passes(copy, ["test_hidden"])


def main():
    names = sorted(p.name for p in (HERE / "jobs").iterdir())
    bad = 0
    for name in names:
        with tempfile.TemporaryDirectory() as t:
            repo = pathlib.Path(t) / "repo"
            shutil.copytree(HERE / "jobs" / name, repo)
            wrong = []
            if not passes(repo, ["discover"])[0]:
                wrong.append("its own tests fail before the fix")
            if hidden(repo, name)[0]:
                wrong.append("the hidden test passes before the fix")
            shutil.copytree(HERE / "fixes" / name, repo, dirs_exist_ok=True)
            for what, (ok, said) in (("own", passes(repo, ["discover"])), ("hidden", hidden(repo, name))):
                if not ok:
                    wrong.append(f"the {what} tests fail after the fix:\n{said}")
        print(name, "ok" if not wrong else "; ".join(wrong))
        bad += bool(wrong)
    print(f"{len(names) - bad} of {len(names)} jobs are sound")
    return bad != 0


if __name__ == "__main__":
    sys.exit(main())
