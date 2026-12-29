#!/usr/bin/env python3
"""Writes docs/quantum.json: real runs of 9 rounds, drawn at random from those that no training saw, with the answers.

python3 page.py     after `python3 quantum.py train 5`
"""
import json
import re

import numpy as np

import quantum as q

ROUNDS, RUNS = 9, 240
rng, runs, page = np.random.default_rng(1), [], {}
for basis in "XZ":
    board = q.Board(5, basis, "5_5")
    home = q.folder(5, basis, "5_5", ROUNDS)
    at = q.ROUNDS.index(ROUNDS)
    ours = q.load_file(q.HERE / "models" / f"5_{basis}_5_5" / "answers.safetensors")["predicted"].reshape(len(q.ROUNDS), -1)[at]
    seen = q.measured(5, basis, "5_5", ROUNDS, board.where[ROUNDS])[1::2]
    truth, matching = (q.bits(home / f"obs_flips_{f}.01")[1::2] for f in ("actual", "predicted_by_pymatching"))
    for i in rng.choice(len(truth), RUNS // 2, replace=False):
        chance = 1 / (1 + np.exp(-float(ours[i])))
        runs.append([basis, "".join(f"{v:06x}" for v in seen[i]), int(truth[i]), int(matching[i]), round(chance, 3)])
    dem = (home / "pij_from_even_for_odd.dem").read_text()
    sensors = sorted({(int(float(x)), int(float(y))) for x, y in re.findall(r"detector\(([\d.]+), ?([\d.]+),", dem)})
    qubits = {(int(x), int(y)) for x, y in re.findall(r"QUBIT_COORDS\((\d+), (\d+)\)", (home / "circuit_ideal.stim").read_text())}
    page |= {"sensors": sensors, "qubits": sorted(qubits - set(sensors)), "own" + basis: sorted(board.own)}
page |= {"rounds": ROUNDS, "runs": [runs[i] for i in rng.permutation(len(runs))]}
(q.HERE.parent.parent / "docs" / "quantum.json").write_text(json.dumps(page, separators=(",", ":")) + "\n")
print("wrong of", len(runs), "runs:", sum((r[4] > 0.5) != r[2] for r in runs), "frugl,", sum(r[3] != r[2] for r in runs), "matching")
