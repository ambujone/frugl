#!/usr/bin/env python3
"""Real measurements of Google's quantum chip for decoder.frugl.

  python3 quantum.py fetch           download the measurements (315 MB, 700 MB on the disk)
  python3 quantum.py train 3         learn the error rates of the chip (or 5: the network, for the larger code)
  python3 quantum.py score 3         count the errors on the runs that no training saw

Options after the 3 or 5 go to `frugl train`. Runs with an even number train. Runs with an odd
number are the test. The noise model that the training starts from was measured by Google on the
even runs only.
"""
import hashlib
import http.client
import os
import re
import shutil
import subprocess
import sys
import urllib.request
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file, save_file

HERE = Path(__file__).resolve().parent
DATA = Path(os.environ.get("QUANTUM_DATA", HERE / "data"))
FRUGL = shutil.which(os.environ.get("FRUGL", "frugl"))     # the trainings start in other folders
FRUGL = FRUGL and os.path.abspath(FRUGL)
URL = "https://zenodo.org/records/6804040/files/google_qec3v5_experiment_data.zip?download=1"
MD5 = "a7fd8b481c3087090093106382dc217d"
ROUNDS = range(3, 26, 2)                    # the lengths that the papers fit
LOOKS, PAD = 26, 3                          # the most looks at the sensors, and what the network reads beyond them
PLACES = {3: ["3_5", "5_3", "5_7", "7_5"], 5: ["5_5"]}
OTHERS = {"PyMatching": "pymatching", "Correlated matching": "correlated_matching",
          "Belief matching": "belief_matching", "Tensor network": "tensor_network_contraction"}


def boards(d):
    return [(basis, place) for basis in "XZ" for place in PLACES[d]]


def folder(d, basis, place, rounds):
    return DATA / f"surface_code_b{basis}_d{d}_r{rounds:02d}_center_{place}"


def md5(file):
    h = hashlib.md5()
    with open(file, "rb") as f:
        while block := f.read(1 << 20):
            h.update(block)
    return h.hexdigest()


def fetch():
    DATA.mkdir(parents=True, exist_ok=True)
    file = DATA / "measurements.zip"
    if not file.exists():
        print("downloading 315 MB from zenodo.org", flush=True)
        part = file.with_suffix(".part")
        try:
            with urllib.request.urlopen(URL, timeout=60) as r, open(part, "wb") as f:
                shutil.copyfileobj(r, f)
        except (OSError, http.client.HTTPException) as e:
            sys.exit(f"the download stopped: {e}. Run this again to start it over")
        if md5(part) != MD5:                 # a download that was cut off ends here too
            part.unlink()
            sys.exit("the download is not complete. Run this again")
        part.replace(file)
    elif md5(file) != MD5:
        sys.exit(f"{file} is not the file of the paper. Delete it and run this again")
    with zipfile.ZipFile(file) as z:
        z.extractall(DATA, [n for n in z.namelist() if n.startswith("surface_code") or n == "README.txt"])
    print(f"the measurements are in {DATA}")


# The files of the data set

def bits(file):
    a = np.fromfile(file, np.uint8)
    return (a[(a == 48) | (a == 49)] == 49).astype(np.float32)


def flipped(d, basis, place, rounds):
    return bits(folder(d, basis, place, rounds) / "obs_flips_actual.01")


def noise(file):
    """The errors of a noise model by look, as (chance, sensors now, sensors in the next look, flips the bit)."""
    where, errors = {}, []
    for line in open(file):
        chance = re.match(r"error\((.+?)\) (.*)", line)
        if chance:
            targets = defaultdict(int)
            for t in chance[2].replace("^", " ").split():
                targets[t] ^= 1
            errors.append((float(chance[1]), [t for t, odd in targets.items() if odd]))
        elif line.startswith("detector"):
            spot, name = re.match(r"detector\((.+?)\) D(\d+)", line).groups()
            *place, look = (float(v) for v in spot.split(","))
            where[int(name)] = (tuple(place), int(look))
    spots = sorted({p for p, _ in where.values()})
    where = {n: (look, spots.index(p)) for n, (p, look) in where.items()}
    looks = [[] for _ in range(1 + max(look for look, _ in where.values()))]
    for chance, targets in errors:
        seen = [where[int(t[1:])] for t in targets if t[0] == "D"]
        first = min(look for look, _ in seen)
        now, then = (sum(1 << s for look, s in seen if look == first + k) for k in (0, 1))
        looks[first].append((chance, now, then, int("L0" in targets)))
    return looks, where


def kind(look, looks):
    """1 for the first look, 3 and 4 for the last two and 2 for those between."""
    return 1 if look == 0 else 4 if look == looks - 1 else 3 if look == looks - 2 else 2


def measured(d, basis, place, rounds, where):
    """What the sensors saw: a number for each run and look with a bit for each sensor."""
    n = rounds * (d * d - 1)
    raw = np.fromfile(folder(d, basis, place, rounds) / "detection_events.b8", np.uint8).reshape(-1, (n + 7) // 8)
    raw = np.unpackbits(raw, axis=1, bitorder="little")
    out = np.zeros((len(raw), rounds + 1), np.int64)
    for i, (look, sensor) in where.items():
        out[:, look] |= raw[:, i].astype(np.int64) << sensor
    return out


# The start of a model

class Board:
    """One basis at one place on the chip: its errors and the order in which the program sums over its sensors."""

    def __init__(self, d, basis, place):
        self.d, self.basis, self.place = d, basis, place
        total, count = defaultdict(float), defaultdict(int)
        self.where = {}
        for rounds in ROUNDS:                # the mean over all lengths is steadier than each one
            looks, self.where[rounds] = noise(folder(d, basis, place, rounds) / "pij_from_even_for_odd.dem")
            for look, errors in enumerate(looks):
                k = kind(look, len(looks))
                count[k] += 1
                for chance, *error in errors:
                    total[k, tuple(error)] += chance
        self.errors = {k: [(c / count[k], *e) for (j, e), c in total.items() if j == k] for k in (1, 2, 3, 4)}
        own = sorted(s for look, s in self.where[3].values() if look == 0)      # the sensors that see a flip
        self.mask = sum(1 << s for s in own)
        after = {s: set() for s in own}
        for errors in self.errors.values():
            for _, now, then, _ in errors:
                now, then = now & self.mask, then & self.mask
                if now and then and now != then:
                    after[now.bit_length() - 1].add(then.bit_length() - 1)
        self.own = []
        while len(self.own) < len(own):
            self.own.append(next(s for s in own if s not in self.own and after[s] <= set(self.own)))
        self.rates = {k: defaultdict(float) for k in self.errors}
        for k, errors in self.errors.items():
            for chance, *error in errors:
                e, old = self.seen(*error), self.rates[k][self.seen(*error)]
                self.rates[k][e] = old * (1 - chance) + chance * (1 - old)
        self.kinds = sorted({e for r in self.rates.values() for e in r} - {(0, 0, 0)})

    def seen(self, now, then, flip):
        """An error as the sensors in self.own see it."""
        a, b = (sum(1 << i for i, s in enumerate(self.own) if m >> s & 1) for m in (now, then))
        return a, b, flip if a or b else 0

    def start(self, file):
        """Distance 5: what decoder.frugl knows before it learns."""
        n, k = len(self.own), len(self.kinds)
        odd = np.arange(1 << n)[:, None] >> np.arange(n) & 1
        stay, come = np.zeros((2, k, 2, 1 << n))
        pair = np.zeros((k, n, n))
        for i, (a, b, flip) in enumerate(self.kinds):
            if a and b:
                pair[i, a.bit_length() - 1, b.bit_length() - 1] = 1
                continue
            met = odd[:, [j for j in range(n) if (a | b) >> j & 1]].sum(1) % 2
            (stay if a else come)[i] = met, met ^ flip
        save(file, odd=odd, stay=stay.reshape(k, -1), come=come.reshape(k, -1), pair=pair.reshape(k, -1),
             base=often(self.rates, self.kinds, k))

    def start_exact(self, file, room=128):
        """Distance 3: what rates.frugl knows before it learns. Every sensor counts here."""
        kinds = sorted({tuple(e) for errors in self.errors.values() for _, *e in errors})
        rates = {k: {tuple(e): c for c, *e in errors} for k, errors in self.errors.items()}
        s = np.arange(256)
        odd = np.unpackbits((s[:, None] & s).astype(np.uint8)[..., None], axis=2).sum(2) % 2
        acts = np.zeros((2, 256 * 256, room), np.uint8)
        for i, (a, b, flip) in enumerate(kinds):
            met = (odd[:, a, None] ^ odd[:, b]).ravel()
            acts[:, :, i] = met, met ^ flip
        save(file, xor=s[:, None] ^ s, had=1 - 2.0 * odd, acts=acts.astype(np.float32),
             base=often(rates, kinds, room)[:, :, None])

    def columns(self, seen):
        """The columns of runs of one length."""
        n, had = seen.shape
        at = LOOKS - had
        if self.d == 3:
            look = np.zeros((n, LOOKS), np.int32)
            look[:, at:] = seen
            return {"look": look, "start": np.full(n, at, np.int32), "open": seen[:, 0].astype(np.int32)}
        look = np.zeros((n, LOOKS + 2 * PAD, self.d**2 - 1), np.uint8)
        look[:, PAD + at:PAD + LOOKS] = seen[:, :, None] >> np.arange(look.shape[2]) & 1
        kinds = np.zeros((n, LOOKS), np.int32)
        kinds[:, at:] = [kind(t, had) for t in range(had)]
        return {"look": look, "own": look[:, PAD:PAD + LOOKS, self.own], "kind": kinds}

    def runs(self, which):
        """The real runs of all lengths: which = 0 for the even ones and 1 for the odd ones."""
        return [self.columns(measured(self.d, self.basis, self.place, r, self.where[r])[which::2])
                | {"y": flipped(self.d, self.basis, self.place, r)[which::2]} for r in ROUNDS]

    def simulated(self, n, seed):
        """Runs that the noise model draws, with the errors that happened. Sensors that see a flip are left out."""
        rng, parts = np.random.default_rng(seed), []
        place = {e: i for i, e in enumerate(self.kinds)}
        for rounds in (3, 5, 9, 15, 25):
            seen = np.zeros((n, rounds + 2), np.int64)
            hit = np.zeros((n, LOOKS, len(self.kinds)), np.uint8)
            for look in range(rounds + 1):
                for chance, now, then, flip in self.errors[kind(look, rounds + 1)]:
                    i = np.nonzero(rng.random(n, np.float32) < chance)[0]
                    seen[i, look] ^= now
                    seen[i, look + 1] ^= then
                    if self.seen(now, then, flip) in place:
                        hit[i, LOOKS - rounds - 1 + look, place[self.seen(now, then, flip)]] ^= 1
            c = self.columns(seen[:, :-1] & ~self.mask)
            parts.append({"look": c["look"], "kind": c["kind"], "hit": hit})
        return parts


def often(rates, kinds, room):
    """The rate of each kind of error in the first look, on the way and in the last two, as a logarithm."""
    base = np.full((5, room), -30.0)
    for look, r in rates.items():
        for i, e in enumerate(kinds):
            if r.get(e):
                base[look, i] = np.log(-np.log(1 - 2 * r[e]))
    return base


def save(file, **arrays):
    small = {np.dtype("float64"): np.float32, np.dtype("int64"): np.float32}
    save_file({k: np.ascontiguousarray(v.astype(small.get(v.dtype, v.dtype))).copy() for k, v in arrays.items()}, file)


def join(file, parts):
    save(file, **{k: np.concatenate([p[k] for p in parts]) for k in parts[0]})


# Training and score

def frugl(where, *command):
    if not FRUGL:
        sys.exit("frugl is not installed: https://github.com/ambujone/frugl/blob/main/docs/install.md#install")
    print("$ frugl", *command, flush=True)
    if subprocess.run([FRUGL, *map(str, command)], cwd=where).returncode:
        sys.exit("frugl stopped. The same command goes on from the last save")


def learn(where, program, *options):
    """Trains until the last step. A run that was cut off goes on from its last save."""
    model, going = where / f"{program}.ck", where / f"{program}.part.ck"
    if model.exists():
        return
    text = (HERE / f"{program}.frugl").read_text()
    (where / f"{program}.frugl").write_text(text)
    steps, done = int(re.search(r"const STEPS = (\d+);", text)[1]), saved_step(going)
    if done < steps:
        load = ["--load", going.name] if done else []
        frugl(where, "train", f"{program}.frugl", "--save", going.name, "--steps", steps - done, *load, *options)
    if saved_step(going) < steps:
        sys.exit("stopped before the last step. The same command goes on from the last save")
    going.rename(model)


def saved_step(file):
    """The step in the first lines of a checkpoint."""
    if not file.exists():
        return 0
    with open(file, "rb") as f:
        return int(re.search(rb"\nstep (\d+)\n", f.read(200))[1])


def train(d, options):
    at = options.index("--backend") if "--backend" in options else len(options)
    backend = options[at:at + 2]                 # the only option that frugl predict needs too
    for basis, place in boards(d):
        where = HERE / "models" / f"{d}_{basis}_{place}"
        where.mkdir(parents=True, exist_ok=True)
        program = "rates" if d == 3 else "decoder"
        if not (where / f"{program}.ck").exists():
            print(f"basis {basis}, place {place}", flush=True)
            board = Board(d, basis, place)
            (board.start_exact if d == 3 else board.start)(where / "start.safetensors")
            join(where / "real.safetensors", board.runs(0))
            if d == 5:
                join(where / "simulated.safetensors", board.simulated(60_000, 1))
                learn(where, "errors", *options)
                frugl(where, "export", "errors.frugl", "--load", "errors.ck", "-o", "errors.safetensors")
                net = load_file(where / "errors.safetensors")
                net["in_w"][:, :, board.own] = 0         # weights of the sensors that this lesson left out
                net["know_w"][:, 1 + np.array(board.own)] = 0
                save(where / "errors.safetensors", **net)
            learn(where, program, *options)
        if not (where / "answers.safetensors").exists():
            join(where / "test.safetensors", [{k: v for k, v in p.items() if k != "y"} for p in Board(d, basis, place).runs(1)])
            frugl(where, "predict", f"{program}.frugl", "--load", f"{program}.ck", "test.safetensors",
                  "-o", "part.safetensors", *backend)
            (where / "part.safetensors").replace(where / "answers.safetensors")


def per_round(wrong):
    """The logical error per round of runs of all lengths, as the papers fit it: a line through log(1 - 2 E)."""
    n, e = np.array(ROUNDS, float), np.clip(wrong.mean(1), 1e-9, 0.4999)
    y, w = np.log(1 - 2 * e), (1 - 2 * e) ** 2 / (4 * e * (1 - e))
    x = n - (w * n).sum() / w.sum()
    return (1 - np.exp((w * x * y).sum() / (w * x * x).sum())) / 2


def score(d):
    wrong = {name: [] for name in ["frugl", *OTHERS]}
    for basis, place in boards(d):
        truth = np.stack([flipped(d, basis, place, r)[1::2] for r in ROUNDS])
        ours = load_file(HERE / "models" / f"{d}_{basis}_{place}" / "answers.safetensors")["predicted"]
        wrong["frugl"].append((ours.reshape(truth.shape) > 0) != truth)
        for name, file in OTHERS.items():
            theirs = [bits(folder(d, basis, place, r) / f"obs_flips_predicted_by_{file}.01")[1::2] for r in ROUNDS]
            wrong[name].append(np.stack(theirs) != truth)
    rng = np.random.default_rng(0)
    print(f"distance {d}, {sum(w.size for w in wrong['frugl']):,} runs that no training saw")
    print(f"{'':22}{'error per round':>16}{'wrong after 25':>16}   frugl is lower by (95% range)")
    ours = [per_round(w) for w in wrong["frugl"]]
    for name, w in wrong.items():
        low = ""
        if name != "frugl":                  # the same runs are drawn again for both
            draws = []
            for _ in range(300):
                gap = []
                for a, b in zip(w, wrong["frugl"]):
                    i = rng.integers(0, a.shape[1], a.shape)
                    gap.append(per_round(np.take_along_axis(a, i, 1)) - per_round(np.take_along_axis(b, i, 1)))
                draws.append(100 * np.mean(gap))
            low = "   %+.3f to %+.3f" % tuple(np.percentile(draws, [2.5, 97.5]))
        print(f"{name:22}{100 * np.mean([per_round(x) for x in w]):15.3f}%{100 * np.mean([x[-1].mean() for x in w]):15.1f}%{low}")


if __name__ == "__main__":
    command, d = sys.argv[1:2], {"3": 3, "5": 5}.get((sys.argv[2:3] or ["3"])[0])
    if command == ["fetch"]:
        fetch()
    elif command not in (["train"], ["score"]) or not d:
        sys.exit(__doc__)
    elif not all(folder(d, *board, r).exists() for board in boards(d) for r in ROUNDS):
        sys.exit(f"there are no measurements in {DATA}. Run this first: python3 {sys.argv[0]} fetch")
    elif command == ["train"]:
        train(d, sys.argv[3:])
    elif all((HERE / "models" / f"{d}_{basis}_{place}" / "answers.safetensors").exists() for basis, place in boards(d)):
        score(d)
    else:
        sys.exit(f"the training is not finished. Run this first: python3 {sys.argv[0]} train {d}")
