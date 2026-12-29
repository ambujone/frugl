"""Short CNOT circuits for a line of 8 qubits, found by a search that a trained frugl model guides.

  python3 circuits.py data                       write train.safetensors: 25.6 million rows
  python3 circuits.py solve ROW ROW ... ROW      the circuit of your matrix: 8 rows of 8 bits
  python3 circuits.py test [N]                   N random matrices, against Steiner-Gauss of PyZX
                                                 if it is installed (pip install pyzx)

A circuit of CNOT gates computes x -> A x over GF(2) for an invertible 8x8 matrix A.
On the line, a gate acts on two neighbouring qubits. The model reads the matrix and
scores the 14 gates and the distance to the identity, and a beam search takes the
best states at each depth.
"""
import os, subprocess, sys, tempfile
import numpy as np
from safetensors.numpy import load_file, save_file

HERE = os.path.dirname(os.path.abspath(__file__))
N = 8
MOVES = [(c, t) for c in range(N) for t in range(N) if abs(c - t) == 1]
E = len(MOVES)
IDENT = np.array([1 << (N - 1 - i) for i in range(N)], dtype=np.uint8)
OFFSET = (np.arange(N, dtype=np.int32) * 256)[None, :]  # row r of a matrix is token 256 * r + its bits
WIDTH, LAMBDA, TABLE_DEPTH, SCALE = 1024, 16.0, 5, 50.0


def key(rows):
    k = np.zeros(rows.shape[:-1], dtype=np.uint64)
    for i in range(N):
        k = (k << np.uint64(8)) | rows[..., i].astype(np.uint64)
    return k


def children(rows):
    out = np.repeat(rows[:, None, :], E, axis=1)
    for m, (c, t) in enumerate(MOVES):
        out[:, m, t] ^= rows[:, c]
    return out


def apply(rows, m):
    c, t = MOVES[m]
    out = rows.copy()
    out[..., t] ^= rows[..., c]
    return out


def undo(rows, moves):
    for m in moves:
        rows = apply(rows, m)
    return rows


def is_ident(rows):
    return np.all(rows == IDENT, axis=-1)


# ---------------------------------------------------------------- the data
def data(out=os.path.join(HERE, "train.safetensors"), walks=85334, length=300, seed=100):
    """Every state of random walks of 300 gates from the identity, with the gate just
    made (making it again goes one step back) and the steps so far / 50."""
    rng = np.random.default_rng(seed)
    s = np.repeat(IDENT[None, :], walks, axis=0)
    last = np.full(walks, -1)
    C = np.array([c for c, _ in MOVES])
    T = np.array([t for _, t in MOVES])
    rows = np.empty((length, walks, N), np.uint8)
    moves = np.empty((length, walks), np.int32)
    ar = np.arange(walks)
    for i in range(length):
        m = rng.integers(E, size=walks)
        same = m == last
        while same.any():
            m[same] = rng.integers(E, size=same.sum())
            same = m == last
        s[ar, T[m]] ^= s[ar, C[m]]
        rows[i], moves[i], last = s, m, m
    dist = np.repeat((np.arange(1, length + 1, dtype=np.float32) / SCALE)[:, None], walks, axis=1)
    save_file({"rows": rows.reshape(-1, N).astype(np.int32) + OFFSET, "move": moves.reshape(-1).copy(),
               "dist": dist.reshape(-1).copy()}, out)
    print(f"{out}: {walks * length} rows")


# ---------------------------------------------------------------- the search
class Model:
    """Asks the trained program for the gate scores and the distance of many states at once."""

    def __init__(self, program, load):
        self.program, self.load = program, load
        self.dir = tempfile.mkdtemp()
        self.frugl = os.environ.get("FRUGL", "frugl")

    def __call__(self, states):
        inp, out = os.path.join(self.dir, "rows.safetensors"), os.path.join(self.dir, "out.safetensors")
        save_file({"rows": (states.astype(np.int32) + OFFSET).copy()}, inp)
        subprocess.run([self.frugl, "predict", self.program, "--load", self.load, inp, "-o", out],
                       check=True, stdout=subprocess.DEVNULL)
        z = load_file(out)["predicted"].astype(np.float64)
        logits = z[:, :E] - z[:, :E].max(1, keepdims=True)
        logp = logits - np.log(np.exp(logits).sum(1, keepdims=True))
        return z[:, E] * SCALE, logp


def table():
    """All states within TABLE_DEPTH gates of the identity: sorted keys, distance, gate back."""
    frontier, keys, dist, back = IDENT[None, :].copy(), [key(IDENT[None, :])], [np.zeros(1, np.int8)], [np.full(1, -1, np.int8)]
    seen = set(keys[0].tolist())
    for d in range(1, TABLE_DEPTH + 1):
        ch = children(frontier).reshape(-1, N)
        mv = np.tile(np.arange(E, dtype=np.int8), len(frontier))
        k, idx = np.unique(key(ch), return_index=True)
        new = np.fromiter((x not in seen for x in k.tolist()), bool, len(k))
        k, ch, mv = k[new], ch[idx][new], mv[idx][new]
        seen.update(k.tolist())
        keys.append(k), dist.append(np.full(len(k), d, np.int8)), back.append(mv)
        frontier = ch
    keys = np.concatenate(keys)
    o = np.argsort(keys)
    return keys[o], np.concatenate(dist)[o], np.concatenate(back)[o]


TABLE = None


def lookup(k):
    keys, dist, _ = TABLE
    i = np.minimum(np.searchsorted(keys, k), len(keys) - 1)
    hit = keys[i] == k
    return hit, np.where(hit, dist[i], 127).astype(np.int64)


def finish(rows):
    keys, _, back = TABLE
    path, s = [], rows.copy()
    while not is_ident(s):
        m = int(back[np.searchsorted(keys, key(s))])
        path.append(m)
        s = apply(s, m)
    return path


def solve(problems, model, width=WIDTH, max_depth=250):
    """Gates that take each matrix to the identity, all matrices one depth at a time."""
    global TABLE
    TABLE = TABLE or table()
    P = len(problems)
    beams = [p[None, :].copy() for p in problems]
    hist = [[] for _ in range(P)]
    seen = [set(key(p[None, :]).tolist()) for p in problems]
    best = [None] * P
    for p in range(P):
        hit, d = lookup(key(problems[p][None, :]))
        if hit[0]:
            best[p] = (int(d[0]), 0)
    for depth in range(max_depth):
        live = [p for p in range(P) if best[p] is None or best[p][0] > depth + 1]
        if not live:
            break
        val, logp = model(np.concatenate([beams[p] for p in live]))
        off = np.cumsum([0] + [len(beams[p]) for p in live])
        for j, p in enumerate(live):
            w = len(beams[p])
            score = (val[off[j]:off[j + 1], None] - LAMBDA * logp[off[j]:off[j + 1]]).reshape(-1)
            ch = children(beams[p]).reshape(-1, N)
            par, mv, k = np.repeat(np.arange(w), E), np.tile(np.arange(E), w), key(ch)
            hit, dist = lookup(k)
            if hit.any():
                i = int(np.argmin(np.where(hit, dist, 10 ** 6)))
                if best[p] is None or depth + 1 + dist[i] < best[p][0]:
                    best[p] = (depth + 1 + int(dist[i]), depth + 1, int(par[i]), int(mv[i]), ch[i].copy())
            o = np.lexsort((score, k))
            k, score, ch, par, mv = k[o], score[o], ch[o], par[o], mv[o]
            first = np.ones(len(k), bool)
            first[1:] = k[1:] != k[:-1]
            fresh = first & np.fromiter((x not in seen[p] for x in k.tolist()), bool, len(k))
            k, score, ch, par, mv = k[fresh], score[fresh], ch[fresh], par[fresh], mv[fresh]
            top = np.argsort(score, kind="stable")[:width]
            beams[p] = ch[top]
            seen[p].update(k[top].tolist())
            hist[p].append((par[top], mv[top]))
    out = []
    for p in range(P):
        if best[p] is None:
            out.append(None)
        elif best[p][1] == 0:
            out.append(finish(problems[p]))
        else:
            _, d, idx, m, st = best[p]
            moves = [m]
            for lvl in range(d - 2, -1, -1):
                pp, mm = hist[p][lvl]
                moves.append(int(mm[idx]))
                idx = int(pp[idx])
            out.append(moves[::-1] + finish(st))
    return out


def circuit(moves):
    """The gates in the order they run: the moves that undo the matrix, read backwards."""
    return [MOVES[m] for m in reversed(moves)]


def simulate(gates):
    """The matrix of a circuit: where each basis input goes."""
    cols = []
    for j in range(N):
        x = [1 if i == j else 0 for i in range(N)]
        for c, t in gates:
            x[t] ^= x[c]
        cols.append(x)
    return np.array([sum(cols[j][i] << (N - 1 - j) for j in range(N)) for i in range(N)], np.uint8)


def invertible(rows):
    a = [int(x) for x in rows]
    for col in range(N):
        bit = 1 << (N - 1 - col)
        piv = next((i for i in range(col, N) if a[i] & bit), None)
        if piv is None:
            return False
        a[col], a[piv] = a[piv], a[col]
        for i in range(N):
            if i != col and a[i] & bit:
                a[i] ^= a[col]
    return True


def model():
    return Model(os.path.join(HERE, "circuits.frugl"), os.path.join(HERE, "circuits.ck"))


def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "data":
        data()
    elif cmd == "solve":
        rows = sys.argv[2:]
        if len(rows) != N or any(len(r) != N or set(r) - set("01") for r in rows):
            sys.exit("Write the 8 rows of your matrix as 8 words of 8 bits, such as\n"
                     "  python3 circuits.py solve 10000000 11000000 00100000 00010000 00001000 00000100 00000010 00000001")
        A = np.array([int(r, 2) for r in rows], np.uint8)
        if not invertible(A):
            sys.exit("This matrix is not invertible over GF(2), so no CNOT circuit computes it")
        moves = solve(A[None, :], model())[0]
        if moves is None:
            sys.exit("The search found no circuit for this matrix. A larger WIDTH in circuits.py can find one")
        gates = circuit(moves)
        assert np.array_equal(simulate(gates), A)
        print(f"{len(gates)} CNOT gates, in the order they run (control -> target):")
        print(" ".join(f"{c}->{t}" for c, t in gates))
    elif cmd == "test":
        n = int(sys.argv[2]) if len(sys.argv) > 2 else 20
        rng = np.random.default_rng(int(os.environ.get("SEED", "1")))
        probs = []
        while len(probs) < n:
            m = rng.integers(0, 256, size=N, dtype=np.uint8)
            if invertible(m):
                probs.append(m)
        sols = solve(np.array(probs), model())
        if None in sols:
            sys.exit(f"The search found no circuit for {sols.count(None)} of {n} matrices. A larger WIDTH in circuits.py can find them")
        ours = [len(s) for s in sols]
        for A, s in zip(probs, sols):
            assert np.array_equal(simulate(circuit(s)), A)
        print(f"{n} random matrices: {np.mean(ours):.1f} CNOT gates on average, each circuit checked")
        if MOVES != [(c, t) for c in range(N) for t in range(N) if abs(c - t) == 1]:
            return  # the comparison below is for the line
        try:
            from pyzx.routing.cnot_mapper import steiner_gauss
            from pyzx.routing.architecture import create_architecture, LINE
            from pyzx.linalg import Mat2
            from pyzx.routing.parity_maps import CNOT_tracker
        except ImportError:
            return
        arch = create_architecture(LINE, n_qubits=N)
        theirs = []
        for A in probs:
            y = CNOT_tracker(N)
            steiner_gauss(Mat2([[(int(r) >> (N - 1 - j)) & 1 for j in range(N)] for r in A]), arch, full_reduce=True, y=y)
            moves = [MOVES.index((g.control, g.target)) for g in y.gates]
            assert any(is_ident(undo(A, seq)) for seq in (moves, moves[::-1])), "PyZX gave a wrong circuit"
            theirs.append(len(moves))
        print(f"Steiner-Gauss of PyZX: {np.mean(theirs):.1f} on average, ours shorter on "
              f"{sum(a < b for a, b in zip(ours, theirs))} of {n}")
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
