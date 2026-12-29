#!/usr/bin/env python3
"""Makes docs/one-number/model from a trained model of examples/add.

  python3 examples/add/add.py
  frugl train examples/add/add.frugl --seed 20 --portable-gemm --save examples/add/add.ck
  python3 scripts/one-number.py examples/add/add.ck

Another model has its digits in other places: change docs/one-number/places.js until scripts/one-number.mjs passes.
FRUGL names the frugl to run. Without it the one on the PATH runs.
"""
import json, os, subprocess, sys, tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path[0] = str(REPO / "examples/add")  # in place of scripts/, whose numbers.py hides that of Python
import add  # noqa: E402

OUT = REPO / "docs/one-number/model"
FRUGL = os.environ.get("FRUGL", "frugl")


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    program = (REPO / "examples/add/add.frugl").read_text()
    loaded = program.replace("model     Adder;", f'model     Adder from "{Path(sys.argv[1]).resolve()}";')
    with tempfile.TemporaryDirectory() as folder:
        page = Path(folder) / "add.frugl"
        page.write_text(loaded)
        subprocess.run([FRUGL, "build", str(page), "--target", "web", "-o", str(OUT)], check=True)
    (OUT / "add.frugl").write_text(program)  # the page shows it
    sums = [list(s) for s in add.test_sums()[:100]]
    (OUT / "sums.json").write_text(json.dumps(sums, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
