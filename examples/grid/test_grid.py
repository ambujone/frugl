"""No later value may reach a forecast. Run it after `grid.py fetch` or
`europe.py fetch` with FRUGL set to the command, if `frugl` is not on the path:

    python3 examples/grid/test_grid.py grid
    python3 examples/grid/test_grid.py europe

It changes every demand after 5:00 of the day before a forecast and every weather
forecast that was made after that morning, builds the rows again and asks the
model again. Each number of the forecast has to stay the same to the bit.
"""
import datetime as dt
import pathlib
import subprocess
import sys
import tempfile

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "europe"))
import europe
import grid


def rows(old, where, load, weather, end):
    t = old.__class__.__new__(old.__class__)
    t.names, t.days, n = old.names, old.days, len(old.days)
    t.demand = np.stack([grid.clean(x.reshape(-1)).reshape(n, 24) for x in load])
    t.truth, t.weather, t.day = t.demand, t.hours_of(weather, where, n), t.calendar(where)[1]
    return t.windows([end], np.ones(len(where)))


def main():
    module = {"grid": grid, "europe": europe}[sys.argv[1]]
    folder = module.HERE / "data"
    t, weather, where = module.table(folder), dict(np.load(folder / "weather.npz")), module.places(folder / "places.csv")
    work = pathlib.Path(tempfile.mkdtemp())
    model = work / "model.safetensors"
    # The weights do not matter for this test, only what they read.
    subprocess.run([grid.os.environ.get("FRUGL", "frugl"), "train", str(t.program), "--steps", "30",
                    "--save", str(model)], check=True, stdout=subprocess.DEVNULL)
    random = np.random.RandomState(0)
    for day in (dt.date(2023, 7, 4), dt.date(2024, 3, 10), dt.date(2025, 11, 3)):
        d = t.days.index(day)
        load, later = t.demand.copy(), {**weather, "table": weather["table"].copy()}
        load[:, d - 1, grid.KNOWN:] *= random.uniform(0.5, 2, load[:, d - 1, grid.KNOWN:].shape)
        load[:, d:] *= random.uniform(0.5, 2, load[:, d:].shape)
        later["table"][:, d:] += random.uniform(5, 50, later["table"][:, d:].shape)  # d - 1 is the last one public
        for end in (d + 1, d + 15):     # as the last day of a window and in the middle of it
            answers = []
            for x, w in ((t.demand, weather), (load, later)):
                r = rows(t, where, x, w, end)
                while len(r["op"]) % 8:
                    r = {k: np.concatenate([v, v[-1:]]) for k, v in r.items()}
                grid.save_file(r, work / "rows.safetensors")
                answers.append(grid.predict(t.program, work, work / "rows.safetensors", model)[:, grid.NEXT - (end - d)])
            assert np.isfinite(answers[0]).all() and answers[0].std() > 0
            assert (answers[0] == answers[1]).all(), f"a later value reached the forecast of {day}"
        r = [rows(t, where, x, w, d + 2) for x, w in ((t.demand, weather), (load, later))]
        assert any((r[0][k] != r[1][k]).any() for k in r[0]), "the test changed nothing"
    print("no later value reaches a forecast")


if __name__ == "__main__":
    main()
