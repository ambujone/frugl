#!/usr/bin/env python3
"""The simple methods for examples/grid, from the same table as the model.

    pip install numpy safetensors lightgbm
    python3 bench/specialists/grid_simple.py validation
    python3 bench/specialists/grid_simple.py test model0.safetensors ...

`validation` learns from the days before 2024-12-01 and scores the year after.
`test` learns from the days before 2025-12-01 and scores the sealed year, together
with the trained models. That was done once, see MARKS.md.
"""
import datetime as dt, pathlib, sys
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "examples" / "grid"))
import grid


def shift(x, days):
    out = np.full_like(x, np.nan)
    out[:, days:] = x[:, :-days]
    return out


def main():
    what, *models = sys.argv[1:]
    start = {"validation": dt.date(2024, 12, 1), "test": grid.SEALED}[what]
    end = dt.date(start.year + 1, 12, 1)
    folder = grid.HERE / "data"
    t = grid.table(folder)
    load, truth, wx = t.demand, t.truth, t.weather
    days = np.array(t.days)
    past, now = (days >= dt.date(2020, 7, 4)) & (days < start), (days >= start) & (days < end)
    counted = np.isfinite(t.operator) & np.isfinite(truth)
    y = np.where(counted, truth, np.nan)

    def report(name, guess):
        g = np.where(counted, guess, np.nan)
        whole = counted[:, now].all(0) & np.isfinite(g[:, now]).all(0)
        a, b = g[:, now].sum(0)[whole], y[:, now].sum(0)[whole]
        each = [grid.error(g[k:k + 1], y[k:k + 1], now) for k in range(len(g))]
        print(f"{name:34s} {grid.error(g, y, now):7.3f} {np.mean(each):12.3f} {100 * abs(a - b).sum() / b.sum():11.3f}"
              f"   rows {np.isfinite((g - y)[:, now]).sum()}", flush=True)
        return each

    print(f"{'error in percent of the demand':34s} {'all MWh':>7s} {'mean of 20':>12s} {'sum of 20':>11s}")
    operator = report("operators", t.operator)
    miss = t.operator - truth
    off = np.full_like(miss, np.nan)
    for d in range(30, len(days)):
        off[:, d] = np.nanmean(miss[:, d - 29:d - 1], 1)
    report("operators, mean of 28 days off", t.operator - off)
    report("last week", shift(load, 7))
    report("two days ago", shift(load, 2))
    report("mean of 4 same weekdays", np.mean([shift(load, 7 * k) for k in (1, 2, 3, 4)], 0))

    size = np.full(load.shape[:2], np.nan)
    for d in range(8, len(days)):
        size[:, d] = load[:, d - 8:d - 1].mean((1, 2))
    s, heat = size[..., None], wx[..., 0] * 20 + 60
    day24, day72 = wx[..., 1] * 20 + 60, wx[..., 2] * 20 + 60
    morning = shift(load, 1)[..., :5]                       # the 5 hours known of the day before
    x = {f"load {k}": shift(load, k) / s for k in (2, 3, 4, 5, 6, 7, 8, 14, 21, 28)}
    for k in (2, 7, 8, 14):
        x |= {f"heat now less {k}": heat - shift(heat, k), f"day less {k}": day24 - shift(day24, k), f"heat {k}": shift(heat, k)}
    x |= {f"morning {h}": morning[..., h:h + 1] / s for h in range(5)}
    x["morning to 2"] = (morning.mean(-1) / shift(load, 2)[..., :5].mean(-1))[..., None]
    x["morning to 8"] = (morning.mean(-1) / shift(load, 8)[..., :5].mean(-1))[..., None]
    x["trend"] = s / shift(s, 7)
    x |= {f"weather {v}": wx[..., v] for v in range(8)}
    x |= {"hottest": heat.max(-1, keepdims=True), "coldest": heat.min(-1, keepdims=True)}
    kind = np.array([grid.holiday(d) for d in days])
    week = np.array([d.weekday() for d in days])
    calendar = {"weekday": week, "holiday": kind, "after": np.r_[-1, kind[:-1]], "before": np.r_[kind[1:], -1],
                "holiday 7": np.r_[[-1] * 7, kind[:-7]], "holiday 2": np.r_[-1, -1, kind[:-2]],
                "season": [d.timetuple().tm_yday for d in days], "day": np.arange(len(days))}
    x |= {k: np.asarray(v, float)[None, :, None] for k, v in calendar.items()}
    x |= {"hour": np.arange(24.0), "place": np.arange(len(load), dtype=float)[:, None, None]}
    names = list(x)
    table = np.stack([np.broadcast_to(v, load.shape).astype("f4") for v in x.values()], -1)
    ratio = truth / s
    fit = np.isfinite(ratio) & np.isfinite(table[..., 0]) & past[None, :, None]

    cool, warm = (heat - 65).clip(0), (50 - heat).clip(0)
    more = [cool, cool ** 2 / 20, warm] + [z - shift(z, k) for z in (cool, warm) for k in (2, 7)]
    more += [np.broadcast_to((week == k)[None, :, None], load.shape) for k in range(7)]
    more += [np.broadcast_to((calendar[k] >= 0)[None, :, None], load.shape) for k in ("holiday", "before", "holiday 7")]
    linear = np.nan_to_num(np.concatenate([table[..., :-8], np.stack(more, -1)], -1).astype("f8"))
    ridge = np.full_like(load, np.nan)
    for b in range(len(load)):
        for h in range(24):
            f, a = fit[b, :, h], linear[b, :, h]
            a = (a - a[f].mean(0)) / (a[f].std(0) + 1e-9)
            mid = ratio[b, f, h].mean()
            w = np.linalg.solve(a[f].T @ a[f] + 30 * np.eye(a.shape[1]), a[f].T @ (ratio[b, f, h] - mid))
            ridge[b, :, h] = (a @ w + mid) * size[b]
    report("ridge, one for each hour", ridge)

    import lightgbm as lgb
    weight = np.sqrt(np.broadcast_to(s / np.nanmean(s), load.shape))
    data = lgb.Dataset(table[fit], ratio[fit], weight=weight[fit], feature_name=[n.replace(" ", "_") for n in names],
                       categorical_feature=["place", "weekday"])
    trees = lgb.train(dict(objective="l2", num_leaves=255, learning_rate=0.04, min_data_in_leaf=60, feature_fraction=0.3,
                           bagging_fraction=0.8, bagging_freq=1, max_bin=127, cat_smooth=20, num_threads=4, seed=0,
                           verbose=-1), data, 1200)
    guess = np.full_like(load, np.nan)
    guess[:, now] = trees.predict(table[:, now].reshape(-1, len(names))).reshape(len(load), -1, 24) * s[:, now]
    report("boosted trees", guess)
    np.savez(folder / f"simple_{what}.npz", ridge=ridge, trees=guess)

    if models:
        rows = grid.load_file(folder / "test.safetensors")
    for file in models:
        each = report(pathlib.Path(file).name, t.back(rows, grid.predict(folder, folder / "test.safetensors", file)))
        print(" " * 34, sum(a < b for a, b in zip(each, operator)), "of 20 operators beaten")


if __name__ == "__main__":
    main()
