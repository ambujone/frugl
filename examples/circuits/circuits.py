"""Short CNOT circuits for a chip of 8 or 9 qubits, found by a search that a trained frugl model guides.

  python3 circuits.py LAYOUT data                  write LAYOUT.frugl and its data: 25.6 million rows
  frugl train LAYOUT.frugl --save LAYOUT.ck        train the model (circuits.frugl and circuits.ck for line8)
  python3 circuits.py LAYOUT solve ROW ... ROW     the circuit of your matrix: one row of bits per qubit
  python3 circuits.py LAYOUT test [N]              N random matrices, against Steiner-Gauss of PyZX
                                                   if it is installed (pip install pyzx)

LAYOUT is line8 (the default) or one of IBM's layouts 8qJ, 8qT2, 8qF, 8qT1 and 9qL.
A circuit of CNOT gates computes x -> A x over GF(2) for an invertible matrix A. A gate
acts on two qubits that the chip connects. The model reads the matrix and scores each
gate and the distance to the identity, and a beam search takes the best states at each depth.
"""
import os, re, subprocess, sys, tempfile
import numpy as np
from safetensors.numpy import load_file, save_file

HERE = os.path.dirname(os.path.abspath(__file__))
# The qubits and the connected pairs. IBM's layouts are those of its models for linear functions
# (qiskit/ai-transpiler_linear-functions), with the numbering of FrugalCube's test matrices.
LAYOUTS = {
    "line8": (8, [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 6), (6, 7)]),
    "8qJ": (8, [(0, 2), (1, 2), (2, 3), (3, 4), (4, 5), (4, 6), (6, 7)]),
    "8qT2": (8, [(0, 1), (1, 2), (2, 3), (3, 4), (3, 6), (4, 5), (6, 7)]),
    "8qF": (8, [(0, 1), (1, 3), (2, 3), (3, 4), (4, 5), (5, 6), (6, 7)]),
    "8qT1": (8, [(0, 2), (1, 2), (2, 3), (3, 5), (4, 7), (5, 6), (6, 7)]),
    "9qL": (9, [(0, 1), (1, 4), (2, 3), (2, 5), (4, 6), (5, 8), (6, 7), (7, 8)]),
}
TABLE_DEPTH, SCALE = 5, 50.0


def use(layout):
    """Set the qubits and the gates of a layout."""
    global LAYOUT, N, MOVES, E, IDENT, OFFSET, WIDTH, LAMBDA, FORMS, TABLE
    LAYOUT, (N, pairs) = layout, LAYOUTS[layout]
    # The search: states kept at each depth, weight of the gate scores, and how many forms of the
    # matrix are searched (1: the matrix, 4: also its inverse, its transpose and their transpose).
    WIDTH, LAMBDA, FORMS = (1024, 16.0, 1) if layout == "line8" else (2048, 32.0, 4)
    TABLE = None
    MOVES = sorted([(a, b) for a, b in pairs] + [(b, a) for a, b in pairs])
    E = len(MOVES)
    IDENT = np.array([1 << (N - 1 - i) for i in range(N)], dtype=np.uint16)
    OFFSET = (np.arange(N, dtype=np.int32) << N)[None, :]  # row r of a matrix is token 2**N * r + its bits


use("line8")


def key(rows):
    """One number for a matrix: its bits, or a hash of them when they are more than 64."""
    k = np.zeros(rows.shape[:-1], dtype=np.uint64)
    for i in range(N):
        if N * N <= 64:
            k = (k << np.uint64(N)) | rows[..., i].astype(np.uint64)
        else:
            k = (k * np.uint64(0x9E3779B97F4A7C15)) ^ rows[..., i].astype(np.uint64)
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
def data(out=None, walks=85334, length=300, seed=100):
    """Every state of random walks of 300 gates from the identity, with the gate just
    made (making it again goes one step back) and the steps so far / 50."""
    out = out or os.path.join(HERE, "train.safetensors" if LAYOUT == "line8" else f"{LAYOUT}.safetensors")
    rng = np.random.default_rng(seed)
    s = np.repeat(IDENT[None, :], walks, axis=0)
    last = np.full(walks, -1)
    C = np.array([c for c, _ in MOVES])
    T = np.array([t for _, t in MOVES])
    rows = np.empty((length, walks, N), np.uint16)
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
        return np.maximum(z[:, E], 0.0) * SCALE, logp  # no state is closer than the identity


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




def lookup(k):
    keys, dist, _ = TABLE
    i = np.minimum(np.searchsorted(keys, k), len(keys) - 1)
    hit = keys[i] == k
    return hit, np.where(hit, dist[i], 127).astype(np.int64)


def finish(rows):
    keys, _, back = TABLE
    path, s = [], rows.copy()
    while not is_ident(s):
        assert len(path) <= TABLE_DEPTH, "two matrices with the same key"
        m = int(back[np.searchsorted(keys, key(s))])
        path.append(m)
        s = apply(s, m)
    return path


def search(problems, model, width, max_depth=250):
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


def transpose(rows):
    return np.array([sum(((int(rows[j]) >> (N - 1 - i)) & 1) << (N - 1 - j) for j in range(N)) for i in range(N)], np.uint16)


def inverse(rows):
    a, b = [int(x) for x in rows], [int(x) for x in IDENT]
    for col in range(N):
        bit = 1 << (N - 1 - col)
        piv = next(i for i in range(col, N) if a[i] & bit)
        a[col], a[piv], b[col], b[piv] = a[piv], a[col], b[piv], b[col]
        for i in range(N):
            if i != col and a[i] & bit:
                a[i] ^= a[col]
                b[i] ^= b[col]
    return np.array(b, np.uint16)


def solve(problems, model):
    """The shortest of the circuits found for the FORMS forms of each matrix, as moves that take it
    to the identity. A circuit of the inverse runs backwards, and one of the transpose runs backwards
    with control and target swapped."""
    forms = []
    for A in problems:
        forms += [A, inverse(A), transpose(A), transpose(inverse(A))][:FORMS]
    found = search(np.array(forms), model, WIDTH)
    flip = [MOVES.index((t, c)) for c, t in MOVES]
    out = []
    for k, A in enumerate(problems):
        best = None
        for f, s in enumerate(found[FORMS * k:FORMS * (k + 1)]):
            if s is None:
                continue
            m = [s, s[::-1], [flip[x] for x in s][::-1], [flip[x] for x in s]][f]
            assert is_ident(undo(A, m))
            if best is None or len(m) < len(best):
                best = m
        out.append(best)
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
    return np.array([sum(cols[j][i] << (N - 1 - j) for j in range(N)) for i in range(N)], np.uint16)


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


def program():
    """circuits.frugl for the line, else a copy with the rows, values and gates of the layout."""
    if LAYOUT == "line8":
        return os.path.join(HERE, "circuits.frugl")
    src = open(os.path.join(HERE, "circuits.frugl")).read()
    for name, value in (("R", N), ("V", 1 << N), ("E", E)):
        src = re.sub(rf"const {name} = \d+;", f"const {name} = {value};", src)
    src = src.replace('"train.safetensors"', f'"{LAYOUT}.safetensors"')
    path = os.path.join(HERE, f"{LAYOUT}.frugl")
    open(path, "w").write(src)
    return path


def model():
    return Model(program(), os.path.join(HERE, "circuits.ck" if LAYOUT == "line8" else f"{LAYOUT}.ck"))


def random_matrices(n, seed):
    rng = np.random.default_rng(seed)
    probs = []
    while len(probs) < n:
        m = rng.integers(0, 1 << N, size=N, dtype=np.uint8 if N <= 8 else np.uint16).astype(np.uint16)
        if invertible(m):
            probs.append(m)
    return np.array(probs)


def steiner(A):
    """Steiner-Gauss of PyZX on the layout, as gates in the order they run."""
    from pyzx.routing.cnot_mapper import steiner_gauss
    from pyzx.routing.architecture import Architecture
    from pyzx.linalg import Mat2
    from pyzx.routing.parity_maps import CNOT_tracker
    adj = np.zeros((N, N), int)
    for a, b in LAYOUTS[LAYOUT][1]:
        adj[a, b] = adj[b, a] = 1
    arch = Architecture(LAYOUT, coupling_matrix=adj)
    q = arch.qubit_map  # PyZX's qubit i is qubit q[i] of the chip
    bits = [[(int(r) >> (N - 1 - j)) & 1 for j in range(N)] for r in A]
    y = CNOT_tracker(N)
    steiner_gauss(Mat2([[bits[q[i]][q[j]] for j in range(N)] for i in range(N)]), arch, full_reduce=True, y=y)
    gates = [(q[g.control], q[g.target]) for g in y.gates]
    gates = next(g for g in (gates, gates[::-1]) if np.array_equal(simulate(g), A))
    return gates


def main():
    args = sys.argv[1:]
    use(args.pop(0) if args and args[0] in LAYOUTS else "line8")
    cmd = args[0] if args else ""
    if cmd == "data":
        program()
        data()
    elif cmd == "solve":
        rows = args[1:]
        if len(rows) != N or any(len(r) != N or set(r) - set("01") for r in rows):
            eye = " ".join(format(int(x), f"0{N}b") for x in IDENT)
            sys.exit(f"Write the {N} rows of your matrix as {N} words of {N} bits, such as\n"
                     f"  python3 circuits.py {LAYOUT} solve {eye}")
        A = np.array([int(r, 2) for r in rows], np.uint16)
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
        n = int(args[1]) if len(args) > 1 else 20
        probs = random_matrices(n, int(os.environ.get("SEED", "1")))
        sols = solve(probs, model())
        if None in sols:
            sys.exit(f"The search found no circuit for {sols.count(None)} of {n} matrices. A larger WIDTH in circuits.py can find them")
        ours = [len(s) for s in sols]
        for A, s in zip(probs, sols):
            assert np.array_equal(simulate(circuit(s)), A)
        print(f"{n} random matrices on {LAYOUT}: {np.mean(ours):.1f} CNOT gates on average, each circuit checked")
        try:
            theirs = [len(steiner(A)) for A in probs]
        except ImportError:
            return
        print(f"Steiner-Gauss of PyZX: {np.mean(theirs):.1f} on average, ours shorter on "
              f"{sum(a < b for a, b in zip(ours, theirs))} of {n}")
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
