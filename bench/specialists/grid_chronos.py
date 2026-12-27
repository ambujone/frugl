#!/usr/bin/env python3
"""Chronos 3 on the rows of examples/grid, without training on them.

    pip install numpy safetensors "chronos-forecasting>=3.0"
    python3 bench/specialists/grid_chronos.py amazon/chronos-3-synth-small 2024-12-01 7

It forecasts every 7th day of the year that starts on that date, from the demand
up to 5:00 of the day before, with the same weather forecasts and calendar as
known future values. The operators of one day are asked together and never two
days, because the series of a batch inform each other.
"""
import datetime as dt, pathlib, sys
import numpy as np
import torch
from chronos import Chronos3Pipeline

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "examples" / "grid"))
import grid

HISTORY = 2016  # hours, 12 weeks


def main():
    name, start, step = sys.argv[1], dt.date.fromisoformat(sys.argv[2]), int(sys.argv[3])
    model = Chronos3Pipeline.from_pretrained(name, device_map="cpu", dtype=torch.float32)
    t = grid.table(grid.HERE / "data")
    first, last = t.days.index(start), t.days.index(dt.date(start.year + 1, 12, 1))
    known = {k: t.weather[..., v].reshape(len(t.names), -1) for v, k in enumerate(["heat", "heat of a day", "", "damp", "cloud", "wind", "sun"]) if k}
    off = np.repeat([float(d.weekday() > 4 or grid.holiday(d) >= 0) for d in t.days], 24)
    known["day off"] = np.broadcast_to(off, known["heat"].shape)
    load, guess = t.demand.reshape(len(t.names), -1), np.full(t.truth.shape, np.nan)
    ask = 24 - grid.KNOWN + 24
    for d in range(first, last, step):
        now = 24 * (d - 1) + grid.KNOWN
        rows = [{"target": load[b, now - HISTORY:now].astype("f4"),
                 "past_covariates": {k: v[b, now - HISTORY:now].astype("f4") for k, v in known.items()},
                 "future_covariates": {k: v[b, now:now + ask].astype("f4") for k, v in known.items()}}
                for b in range(len(load))]
        middle, _ = model.predict_quantiles(rows, prediction_length=ask, quantile_levels=[0.5], batch_size=1024)
        for b, m in enumerate(middle):
            guess[b, d] = np.asarray(m).reshape(-1)[-24:]
    ok = np.isfinite(guess) & np.isfinite(t.truth) & np.isfinite(t.operator)
    truth, days = np.where(ok, t.truth, np.nan), np.arange(len(t.days))
    days = (days >= first) & (days < last)
    print(f"{name}: {grid.error(guess, truth, days):.3f}, operators on the same {ok.sum()} rows {grid.error(t.operator, truth, days):.3f}")
    np.savez(grid.HERE / "data" / f"chronos_{start}.npz", guess=guess)


if __name__ == "__main__":
    main()
