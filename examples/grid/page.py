#!/usr/bin/env python3
"""Writes docs/grid.json for the page docs/grid.html: the weights of both models in 8 bits and, for
three places of each, the seven days around the highest demand of the test year with what the model
reads for them."""
import base64, json, pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "europe"))
import europe
import grid
import numpy as np
from safetensors.numpy import load_file

US = {"ERCO": "Texas", "CISO": "California", "NYIS": "New York"}
EUROPE = {"fr": "France", "de": "Germany", "it": "Italy"}
BACK = 38                               # 35 days that a forecast looks back at and 3 for the mean heat before them


def text(x):
    return base64.b64encode(x.tobytes()).decode()


def small(x):
    """8 bits for each number and a factor for each row."""
    rows = x.reshape(-1, x.shape[-1])
    size = np.maximum(np.abs(rows).max(1, keepdims=True), 1e-12) / 127
    return {"shape": x.shape, "size": text(size.astype("<f4")), "x": text(np.round(rows / size).astype("i1"))}


def page(module, group, places, degree, step):
    """`step` is what one more degree adds to the heat and to the dew point as the model reads them."""
    t = module.table(module.HERE / "data")
    first, last = t.days.index(t.sealed), t.days.index(t.end)
    where = []
    for name, label in places.items():
        b = t.names.index(name)
        peak = first + int(np.nanargmax(np.nanmax(t.truth[b, first:last], 1)))
        days = slice(peak - 3 - BACK, peak + 4)
        wx = t.weather[b, days]         # heat, its means over 24 and 72 hours, dew point and four more
        # The operator can forecast more than the highest demand.
        big = max(np.nanmax(x[b, days]) for x in (t.demand, t.truth, t.operator)) / 65000
        mw = lambda x: text(np.round(np.nan_to_num(x) / big).astype("<u2"))
        where.append(dict(
            label=label, first=str(t.days[peak - 3 - BACK]), size=float(big),
            heat=text(np.round(wx[..., [0, 3]] * 40).clip(-127, 127).astype("i1")),
            air=text(np.round(wx[..., 4:] * 25).clip(-127, 127).astype("i1")),
            calendar=text(np.round(t.day[b, days] * 127).astype("i1")),
            demand=mw(t.demand[b, days]), truth=mw(t.truth[b, peak - 3:peak + 4]),
            operator=mw(t.operator[b, peak - 3:peak + 4])))
    shown = [t.names.index(name) for name in places]
    weights = {k: small(v[shown] if len(v) == len(t.names) else v)
               for k, v in load_file(t.program.with_suffix(".safetensors")).items()}
    return dict(group=group, degree=degree, step=step, weights=weights, grids=where)


models = [page(grid, "United States", US, "°F", [1 / 20, 1 / 20]), page(europe, "Europe", EUROPE, "°C", [1.8 / 20, 0])]
out = grid.HERE.parent.parent / "docs/grid.json"
out.write_text(json.dumps(models, ensure_ascii=False, separators=(",", ":")) + "\n")
print(out, out.stat().st_size, "bytes")
