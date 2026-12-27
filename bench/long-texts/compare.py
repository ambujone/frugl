"""Compares the plans of two builds of frugl for the programs in examples/.

    python3 bench/long-texts/compare.py OLD_FRUGL NEW_FRUGL

Each program is planned for the CPU and for CUDA at its own budget, at 14 GiB
and at 7/10 and 4/10 of what it takes without a budget. What fits with the old build
has to give the same text with the new one. Where the old one fits nothing, the
smallest plan of the new one may not be larger.
"""
import concurrent.futures, pathlib, re, subprocess, sys, time

UNITS = {"B": 1, "KiB": 1 << 10, "MiB": 1 << 20, "GiB": 1 << 30, "TiB": 1 << 40}


def plan(frugl, file, backend, budget):
    args = [frugl, "plan", str(file), "--backend", backend]
    args += ["--budget", budget] if budget else []
    start = time.time()
    r = subprocess.run(args, capture_output=True, text=True, timeout=1500)
    err = [l for l in r.stderr.splitlines() if not l.startswith(("searching", "still"))]
    return r.returncode, r.stdout, "\n".join(err), time.time() - start


def size(text, before):
    m = re.search(before + r"\s+([\d.]+) (\w+)", text)
    return float(m[1]) * UNITS[m[2]] if m else None


def compare(old, new, file, backend):
    rows = []
    free = plan(old, file, backend, "none")
    total = size(free[1], r"total planned")
    budgets = [None, "14GiB"]
    budgets += [f"{int(total * part)}" for part in (0.7, 0.4)] if total else []
    for budget in budgets:
        a, b = (plan(f, file, backend, budget) for f in (old, new))
        if a[:3] == b[:3]:
            how = "same" if a[0] == 0 else "same error"
        elif a[0] == 0:
            how = "DIFFERENT"
        else:
            was = size(a[2], "smallest plan")
            now = size(b[2], "smallest plan") if b[0] else size(b[1], "total planned")
            how = "smaller" if was and now and now <= was else "LARGER"
            how += f" ({was / 2**20:.2f} -> {now / 2**20:.2f} MiB, fits: {b[0] == 0})" if was and now else ""
        rows.append((str(file), backend, budget, how, a[3], b[3]))
    return rows


def main():
    old, new = sys.argv[1:]
    root = pathlib.Path(__file__).parents[2] / "examples"
    jobs = [(old, new, f, b) for f in sorted(root.glob("*/*.frugl")) for b in ("c", "cuda")]
    with concurrent.futures.ThreadPoolExecutor(2) as pool:
        rows = [r for some in pool.map(lambda j: compare(*j), jobs) for r in some]
    for file, backend, budget, how, was, now in rows:
        print(f"{file.split('examples/')[1]:32} {backend:5} {budget or 'its own':12} {how:60} {was:6.2f} {now:6.2f} s")
    bad = [r for r in rows if r[3].isupper() or r[3].startswith("LARGER")]
    print(len(rows), "plans,", len(bad), "larger or different")
    print("seconds:", round(sum(r[4] for r in rows), 1), "before,", round(sum(r[5] for r in rows), 1), "after")
    sys.exit(bool(bad))


main()
