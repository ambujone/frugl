#!/usr/bin/env python3
"""Makes docs/untangle/model from a trained model of examples/circuits.

  pip install numpy safetensors
  python3 scripts/untangle.py WEIGHTS [--pairs 0-1,1-2,...]

WEIGHTS is circuits.ck or a safetensors file of it. --pairs are the qubits that are joined on the chip and
default to the row of circuits.py. For another chip the model has to be trained with the gates of those pairs
in the order of circuits.py: by control, then by target.
It also solves 20 random puzzles with the search of circuits.py, for scripts/untangle.mjs to compare. The page
opens with one of them.

FRUGL names the frugl to run. Without it the one on the PATH runs.
"""
import argparse, json, os, re, subprocess, sys, tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path[0] = str(REPO / "examples/circuits")  # in place of scripts/, whose numbers.py hides that of Python
import circuits  # noqa: E402
import numpy as np  # noqa: E402

OUT = REPO / "docs/untangle"
FRUGL = os.environ.get("FRUGL", "frugl")


def use(pairs):
    """Puts the gates of a chip into circuits.py."""
    joined = {frozenset(p) for p in pairs}
    circuits.MOVES = [(c, t) for c in range(8) for t in range(8) if frozenset((c, t)) in joined]
    circuits.E = len(circuits.MOVES)
    circuits.TABLE = None


def random_puzzles(n, seed):
    rng, out = np.random.default_rng(seed), []
    while len(out) < n:
        m = rng.integers(0, 256, size=8, dtype=np.uint8)
        if circuits.invertible(m):
            out.append(m)
    return np.array(out)


def program():
    """circuits.frugl with the number of gates of the chip."""
    text = (REPO / "examples/circuits/circuits.frugl").read_text()
    return re.sub(r"const E = \d+;", f"const E = {circuits.E};", text)


def solve(problems, weights):
    """The search of circuits.py, with the gates of each circuit in the order they run."""
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "guide.frugl"
        path.write_text(program())
        solved = circuits.solve(problems, circuits.Model(str(path), str(weights)))
    if None in solved:
        raise SystemExit(f"{weights} finds no circuit for a puzzle. Is it trained for the chip of --pairs?")
    return [circuits.circuit(moves) for moves in solved]


def model(weights, pairs):
    use(pairs)
    with tempfile.TemporaryDirectory() as folder:
        page = Path(folder) / "guide.frugl"
        page.write_text(program().replace("model     Guide;", f'model     Guide from "{Path(weights).resolve()}";'))
        subprocess.run([FRUGL, "build", str(page), "--target", "web", "-o", str(OUT / "model")], check=True)
    problems = random_puzzles(20, 1)
    solved = solve(problems, weights)
    layout = {"pairs": pairs, "moves": circuits.MOVES, "bytes": (OUT / "model/guide.wasm").stat().st_size,
              "start": [int(x) for x in problems[0]], "gates": [[int(q) for q in g] for g in solved[0]]}
    (OUT / "model/layout.json").write_text(json.dumps(layout) + "\n")
    tests = [{"rows": [int(x) for x in p], "gates": len(s)} for p, s in zip(problems, solved)]
    (OUT / "model/test.json").write_text(json.dumps(tests) + "\n")
    print(f"{OUT / 'model'}: {layout['bytes']} bytes, {np.mean([t['gates'] for t in tests]):.2f} gates on average on 20 puzzles")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("weights")
    parser.add_argument("--pairs", default="0-1,1-2,2-3,3-4,4-5,5-6,6-7")
    a = parser.parse_args()
    pairs = [[int(q) for q in p.split("-")] for p in a.pairs.split(",")]
    model(a.weights, pairs)


if __name__ == "__main__":
    main()
