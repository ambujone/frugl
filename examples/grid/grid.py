#!/usr/bin/env python3
"""Tomorrow's power demand from yesterday's demand and the weather forecast.

  grid.py fetch                    get the data of the 20 largest US grid operators
  grid.py fetch mine.csv places.csv   or your own: time,name,demand and name,hours,stations
  grid.py score                    the error on the year that the model never saw
  grid.py tomorrow                 write forecast.csv, the next day of each place

Every forecast is made at 7:00 in the morning of the day before, in local
standard time. It reads the demand up to 5:00 and the weather forecast that was
public then. Needs numpy and safetensors.
"""
import csv, datetime as dt, http.client, io, json, os, pathlib, queue, re, shutil, subprocess, sys, threading, time, urllib.request
import numpy as np
from safetensors.numpy import load_file, save_file

HERE = pathlib.Path(__file__).resolve().parent
FIRST = dt.date(2020, 5, 20)            # the first day with a stored weather forecast
SEALED = dt.date(2025, 12, 1)           # the test year starts here
END = dt.date(2026, 12, 1)              # and ends before this day
DAYS, NEXT, KNOWN = 63, 28, 5           # days in a window, days to forecast in it, hours known of the day before
EIA = "https://www.eia.gov/electricity/gridmonitor/sixMonthFiles/EIA930_BALANCE_{}_{}.csv"
NEW = ("https://www.eia.gov/electricity/930-api/region_data/series_data?type[0]=D&frequency=hourly&timezone=UTC"
       "&limit=10000&offset=0")
NOAA = "noaa-nbm-grib2-pds.s3.amazonaws.com"
FIELDS = [b"TMP", b"DPT", b"SKY", b"WSP", b"SOL", b"P06"]  # heat, damp, cloud, wind, sun, chance of rain
STEPS = 23                              # a bulletin has a value for every 3 hours
HEAD = re.compile(rb"(?m)^ ?(\S+) +NBM +(?:V\S+ +)?NBS GUIDANCE")


# ---- the data ----

def check(file, columns):
    """Stops with the line to write if a table has other columns."""
    with open(file, newline="", encoding="utf-8-sig") as f:
        head = next(csv.reader(f), [])
    if not set(columns) <= set(head):
        sys.exit(f"{file}, line 1: write {','.join(columns)} and not {','.join(head)}")


def places(file, points="stations", most=20):
    check(file, ["name", "hours", points])
    rows = list(csv.DictReader(open(file, newline="", encoding="utf-8-sig")))
    if len(rows) > most:
        sys.exit(f"{file} has {len(rows)} places. Write up to {most}, or a larger N in the .frugl file and here")
    return [(r["name"], int(r["hours"]), r[points].split()) for r in rows]


def own(files, folder, usual, places):
    """Puts the table of places and, if one is given, the table of the demand into the folder."""
    (folder / "places.csv").write_text(pathlib.Path(files[1] if len(files) == 2 else usual).read_text())
    if files:
        check(files[0], ["time", "name", "demand"])
        (folder / "demand.csv").write_text(pathlib.Path(files[0]).read_text())
    return places(folder / "places.csv")


def fetch_demand(names, out):
    """The demand of each hour as the operators reported it, from the US Energy Information
    Administration, with the operator's own forecast and the value that EIA checked."""
    today, last = dt.date.today(), dict.fromkeys(names, "")
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["time", "name", "demand", "checked", "operator"])
        for year in range(FIRST.year, today.year + 1):
            for half in ("Jan_Jun", "Jul_Dec"):
                if (year, half) > (today.year, "Jan_Jun" if today.month < 7 else "Jul_Dec"):
                    continue
                print("demand", year, half, flush=True)
                text = io.TextIOWrapper(urllib.request.urlopen(EIA.format(year, half), timeout=300), "utf-8-sig")
                r = csv.reader(text)
                head = next(r)
                at = [head.index(c) for c in ("UTC Time at End of Hour", "Balancing Authority", "Demand (MW)",
                                              "Demand (MW) (Adjusted)", "Demand Forecast (MW)")]
                for row in r:
                    if row[at[1]] in names:
                        end = dt.datetime.strptime(row[at[0]], "%m/%d/%Y %I:%M:%S %p")
                        w.writerow([end.strftime("%Y-%m-%dT%H:00"), row[at[1]]] + [row[i].replace(",", "") for i in at[2:]])
                        if row[at[2]]:
                            last[row[at[1]]] = max(last[row[at[1]]], end.strftime("%Y-%m-%dT%H:00"))
        # The files are made once a day. The page of the EIA has the hours since then.
        a, b = ((today + dt.timedelta(i)).strftime("%m%d%Y%%2000:00:00") for i in (-5, 2))
        url = NEW + "".join(f"&respondent[{i}]={name}" for i, name in enumerate(sorted(names))) + f"&start={a}&end={b}"
        with urllib.request.urlopen(url, timeout=300) as r:
            for x in json.load(r)[0]["data"]:
                name = x["RESPONDENT_ID"]
                for time_, value in zip(x["VALUES"]["DATES"], x["VALUES"]["DATA"]):
                    end = dt.datetime.strptime(time_, "%m/%d/%Y %H:%M:%S").strftime("%Y-%m-%dT%H:00")
                    if value is not None and end > last[name]:
                        w.writerow([end, name, value, "", ""])


def fetch_weather(stations, out):
    """The bulletin of the National Blend of Models of 07:00 UTC for each day and station. NOAA puts
    it on a public server about 80 minutes later. Only the lines of the stations are read."""
    last = dt.date.today()
    days = [FIRST + dt.timedelta(i) for i in range((last - FIRST).days + 1)]
    table = np.full((len(stations), len(days), len(FIELDS), STEPS), np.nan, "f4")
    if os.path.exists(out):             # go on from an earlier fetch
        old = np.load(out)
        for s, name in enumerate(old["stations"]):
            if name in stations:
                n = min(old["table"].shape[1], len(days))
                table[stations.index(name), :n] = old["table"][s, :n]
    todo, broken = queue.Queue(), []
    for i in range(len(days)):
        if np.isnan(table[:, i, 0]).all(-1).any():
            todo.put(i)
    total = todo.qsize()

    def work():
        link, place = [None], {}

        def read(path, a, b):
            for wait in range(6):
                try:
                    if link[0] is None:
                        link[0] = connect()
                    link[0].request("GET", path, headers={"Range": f"bytes={a}-{b}"})
                    r = link[0].getresponse()
                    body = r.read()
                    if r.status == 206:
                        return body, int(r.getheader("Content-Range").split("/")[1])
                    if r.status in (404, 416):
                        return None, 0
                except (OSError, http.client.HTTPException):
                    link[0] = None
                time.sleep(wait)
            raise OSError(f"{NOAA}{path} does not answer. Run the same command again to go on")

        while True:
            try:
                i = todo.get_nowait()
            except queue.Empty:
                return
            path = f"/blend.{days[i]:%Y%m%d}/07/text/blend_nbstx.t07z"
            for s, name in enumerate(stations):
                try:
                    block = find(lambda a, b: read(path, a, b), name, place)
                except OSError as e:
                    return broken.append(e)
                if block:
                    table[s, i] = bulletin(block, days[i])
            if todo.qsize() % 100 == 0:
                print("weather", total - todo.qsize(), "of", total, "days", flush=True)

    threads = [threading.Thread(target=work, daemon=True) for _ in range(48)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    np.savez(out, table=table, stations=np.array(stations), first=str(FIRST))
    if broken:
        sys.exit(str(broken[0]))


def connect():
    proxy = urllib.request.getproxies().get("https")
    if not proxy:
        return http.client.HTTPSConnection(NOAA, timeout=30)
    p = urllib.request.urlparse(proxy)
    link = http.client.HTTPSConnection(p.hostname, p.port, timeout=30)
    link.set_tunnel(NOAA)
    return link


def find(read, name, place):
    """The lines of the station `name` in a file whose stations are sorted. `place` remembers where
    each one was the day before, which is right nearly always."""
    low, high, at = 0, None, place.get(name)
    for _ in range(40):
        if at is None:
            at = (low + (high or 30_000_000)) // 2
        a = max(0, at - 1500)
        text, size = read(a, a + 7000)
        if text is None:
            if high or at < 1_000_000:
                return None
            high, at = at, None         # past the end of a shorter file
            continue
        high = high or size
        heads = [(m.start(), m.group(1).decode()) for m in HEAD.finditer(text)]
        here = next((k for k, h in enumerate(heads) if h[1] == name), None)
        if here is not None:
            start = heads[here][0]
            if here + 1 < len(heads) or a + len(text) >= size:
                place[name] = a + start
                return text[start:heads[here + 1][0] if here + 1 < len(heads) else None]
            at = a + start + 1500
            continue
        if not heads:
            low, at = max(low, a), at + 5000
        elif heads[0][1] > name:
            high, at = min(high, a + heads[0][0]), None
        elif heads[-1][1] < name:
            low, at = max(low, a + heads[-1][0]), None
        else:
            return None                 # the station is not in this file
        if low >= high - 100:
            return None
    return None


def bulletin(text, day):
    t = np.full((len(FIELDS), STEPS), np.nan, "f4")
    for line in text.split(b"\n"):
        if line[1:4] in FIELDS:
            for k in range(STEPS):
                cell = line[5 + 3 * k:8 + 3 * k].strip()
                if cell.lstrip(b"-").isdigit():
                    t[FIELDS.index(line[1:4]), k] = float(cell)
    if day < dt.date(2020, 10, 1):      # sunshine had other units
        t[FIELDS.index(b"SOL")] /= 10
    return t


# ---- what the model reads ----

def clean(x):
    """A missing hour, or one that is far from the same hour of the last good day, takes that one.
    After 8 such days in a row the new level counts. It looks only back."""
    x, good, bad = x.copy(), np.full(24, np.nan), np.zeros(24, int)
    for i, v in enumerate(x):
        h = i % 24
        if not v > 0 or (np.isfinite(good[h]) and not 0.45 < v / good[h] < 2.2 and bad[h] < 8):
            x[i], bad[h] = good[h], bad[h] + 1
        else:
            good[h], bad[h] = v, 0
    return x


def holiday(d):
    """0 to 6 for the kind of a US holiday or -1."""
    monday, week = d.weekday() == 0, (d.day - 1) // 7 + 1
    if (d.month, d.day) == (1, 1):
        return 0
    if monday and week == 3 and d.month in (1, 2) or (d.month, d.day) == (6, 19):
        return 1
    if monday and (d.month == 5 and d.day > 24 or d.month == 9 and week == 1):
        return 2
    if (d.month, d.day) == (7, 4):
        return 3
    if d.month == 11 and d.weekday() == 3 and week == 4:
        return 4
    y = d - dt.timedelta(1)
    if d.month == 11 and y.weekday() == 3 and (y.day - 1) // 7 == 3 or (d.month, d.day) in ((12, 24), (12, 31)):
        return 5
    return 6 if (d.month, d.day) == (12, 25) else -1


class Table:
    """Demand, weather and calendar as [place, day, hour] on local standard days."""
    program, first, sealed, end = HERE / "grid.frugl", FIRST, SEALED, END
    start = DAYS + 5                    # the first window to learn from ends before this day

    def __init__(self, demand, weather, where):
        self.names = [p[0] for p in where]
        self.days = [self.first + dt.timedelta(i) for i in range(weather["table"].shape[1] + 1)]
        n, hours0 = len(self.days), dt.datetime.combine(self.first, dt.time())
        cols = {k: np.full((len(where), n, 24), np.nan) for k in ("demand", "checked", "operator")}
        index = {name: (b, hours) for b, (name, hours, _) in enumerate(where)}
        with open(demand, newline="", encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                if r["name"] in index:
                    b, hours = index[r["name"]]
                    h = int((dt.datetime.fromisoformat(r["time"]) - hours0).total_seconds()) // 3600 - 1 + hours
                    if 0 <= h < 24 * n:
                        for k in cols:
                            cols[k][b, h // 24, h % 24] = float(r.get(k) or "nan")
        for name, x in zip(self.names, cols["demand"]):
            if not (x > 0).any():
                sys.exit(f"{demand} has no demand for {name}. Add its rows or take {name} out of the table of places")
        if "PJM" in index:              # its forecast has the start of the hour where all others have the end
            x = cols["operator"][index["PJM"][0]].reshape(-1)
            x[1:] = x[:-1].copy()
        self.demand = np.stack([clean(x.reshape(-1)).reshape(n, 24) for x in cols["demand"]])
        self.truth = np.where(np.isfinite(cols["checked"]), cols["checked"], cols["demand"])
        self.truth[~(self.truth > 0)] = np.nan
        self.operator = np.where(cols["operator"] > 0, cols["operator"], np.nan)
        self.weather = self.hours_of(weather, where, n)
        self.kind, self.day = self.calendar(where)
        with open(self.program.with_name("places.csv"), newline="") as f:
            if self.names != [r["name"] for r in csv.DictReader(f)]:
                # A table of your own keeps its last tenth for the test, at most a year.
                last = np.flatnonzero(np.isfinite(self.truth).any((0, 2)))[-1] + 1
                have = last - np.flatnonzero(np.isfinite(self.truth).any((0, 2)))[0]
                self.sealed, self.end = self.days[last - max(NEXT, min(365, have // 10))], self.days[min(last, n - 1)]

    def hours_of(self, weather, where, n):
        all_stations, out = list(weather["stations"]), np.full((len(where), n, 24, len(FIELDS)), np.nan)
        for b, (_, hours, stations) in enumerate(where):
            t = weather["table"][[all_stations.index(s) for s in stations]]
            have = np.isfinite(t)
            t = np.where(have.any(0), np.where(have, t, 0).sum(0) / np.maximum(have.sum(0), 1), np.nan)
            at = np.arange(STEPS) * 3 + 12.0                     # hours after 00:00 UTC of the bulletin
            for d in range(1, n):
                for back in (1, 2):     # the bulletin of the day before or, if NOAA has none, the one before it
                    if d < back or not np.isfinite(t[d - back, 0]).any():
                        continue
                    want = 24 * back - hours + np.arange(24) + 0.5
                    for v in range(len(FIELDS)):
                        ok = np.isfinite(t[d - back, v])
                        if ok.any():
                            out[b, d, :, v] = np.interp(want, at[ok], t[d - back, v, ok])
                    break
        heat = out[..., 0].reshape(len(where), -1)
        total = np.cumsum(np.nan_to_num(heat, nan=60.0), 1)
        def before(h):                  # the mean of the last h hours
            m = np.full_like(total, 60.0)
            m[:, h:] = (total[:, h:] - total[:, :-h]) / h
            return m.reshape(out.shape[:3])
        scaled = [((x - mid) / wide) for x, mid, wide in (
            (out[..., 0], 60, 20), (before(24), 60, 20), (before(72), 60, 20), (out[..., 1], 50, 20),
            (out[..., 2], 50, 40), (out[..., 3], 8, 5), (out[..., 4], 25, 30), (out[..., 5], 15, 25))]
        return np.nan_to_num(np.stack(scaled, -1)).clip(-5, 5).astype("f4")

    def calendar(self, where):
        """The kind of holiday of each day or -1, and what the model reads of the day."""
        day, kind = np.zeros((len(self.days), 21), "f4"), np.array([holiday(d) for d in self.days])
        for i, d in enumerate(self.days):
            h, year = kind[i], 2 * np.pi * d.timetuple().tm_yday / 365.25
            day[i, d.weekday()] = 1
            if h >= 0:
                day[i, 7 + h] = day[i, 16] = 1
            day[i, 14] = holiday(d - dt.timedelta(1)) >= 0
            day[i, 15] = holiday(d + dt.timedelta(1)) >= 0
            day[i, 17:] = np.sin(year), np.cos(year), np.sin(2 * year), np.cos(2 * year)
        return np.tile(kind, (len(where), 1)), np.tile(day, (len(where), 1, 1))

    def sizes(self, days):
        """How much an error counts: more for a large operator, but not in full."""
        size = np.sqrt(np.nanmean(self.demand[:, days], (1, 2)))
        return size / size.mean()

    def windows(self, ends, size):
        """A row for each place and each window that ends before a day of `ends`."""
        rows, load, truth = [], np.log(self.demand), np.log(self.truth)
        for b in range(len(self.names)):
            for e in ends:
                x = load[b, e - DAYS:e]
                if not np.isfinite(x[:-1]).all():
                    continue
                zero, y = x[:33].mean(), truth[b, e - NEXT:e]
                rows.append(dict(op=b, wx=self.weather[b, e - DAYS:e], day=self.day[b, e - DAYS:e],
                                 load=np.nan_to_num(x - zero), next=np.nan_to_num(y - zero),
                                 weight=np.isfinite(y) * size[b], end=e, zero=zero))
        kind = dict(op="i4", end="i4", zero="f8")
        return {k: np.array([r[k] for r in rows], kind.get(k, "f4")) for k in rows[0]} if rows else {}

    def back(self, rows, guess):
        """Guesses of the rows as [place, day, hour] in the unit of the demand."""
        out = np.full(self.truth.shape, np.nan)
        for b, e, zero, g in zip(rows["op"], rows["end"], rows["zero"], guess):
            out[b, e - NEXT:e] = np.exp(g + zero)
        return out


def table(folder):
    where = places(folder / "places.csv")
    return Table(folder / "demand.csv", np.load(folder / "weather.npz"), where)


def write(t, folder):
    """train.safetensors has every window before the test year and test.safetensors the days after them."""
    first, last = t.days.index(t.sealed), t.days.index(t.end)
    size = t.sizes(slice(0, first))
    train = t.windows(range(t.start, first + 1, 7), size)
    test = t.windows([min(e, last) for e in range(first + NEXT, last + NEXT, NEXT)], size)
    if not train:
        sys.exit(f"the demand is too short. Give at least {t.start + 2 * NEXT} days")
    save_file(train, folder / "train.safetensors")
    save_file(test, folder / "test.safetensors")
    print(f"{len(train['op'])} windows to learn from and {len(test['op'])} to test, {t.sealed} to {t.end}, in {folder}")


# ---- the results ----

def predict(program, folder, rows, load):
    frugl, out = shutil.which(os.environ.get("FRUGL", "frugl")), folder / "predicted.safetensors"
    if not frugl:
        sys.exit("frugl is not installed or not on the path. Install it or write FRUGL=/path/to/frugl before the command")
    if not os.path.exists(load):
        sys.exit(f"{load} is missing. Train it: frugl train {program} --save {load}")
    subprocess.run([frugl, "predict", str(program), "--load", str(load), str(rows), "-o", str(out)], check=True,
                   stdout=subprocess.DEVNULL)
    return load_file(out)["predicted"]


def error(guess, truth, days):
    e, t = np.abs(guess - truth)[:, days], truth[:, days]
    ok = np.isfinite(e)
    return 100 * e[ok].sum() / t[ok].sum() if ok.any() else np.nan


def score(t, folder, load):
    days = np.array([t.sealed <= d < t.end for d in t.days])
    rows = folder / "test.safetensors"
    guess = t.back(load_file(rows), predict(t.program, folder, rows, load))
    ok = np.isfinite(guess) & np.isfinite(t.truth)
    if np.isfinite(t.operator).any():   # the same hours for both
        ok &= np.isfinite(t.operator)
    truth, last = np.where(ok, t.truth, np.nan), np.full(t.demand.shape, np.nan)
    last[:, 7:] = t.demand[:, :-7]
    print("error in percent of the demand   model  operator  last week")
    each = []
    for name, b in [(n, slice(b, b + 1)) for b, n in enumerate(t.names)] + [("all of them", slice(None))]:
        m, o, w = (error(x[b], truth[b], days) for x in (guess, t.operator, last))
        each.append((m, o, w))
        print(f"{name:30s} {m:7.2f} {o:9.2f} {w:10.2f}".replace("nan", "  -"))
    m, o, w = np.mean(each[:-1], 0)
    print(f"{'mean of the places':30s} {m:7.2f} {o:9.2f} {w:10.2f}".replace("nan", "  -"))


def tomorrow(t, folder, load):
    # the last day whose morning before is known for at least half of the places
    e = max(d for d in range(DAYS, len(t.days)) if np.isfinite(t.truth[:, d - 1, :KNOWN]).all(1).mean() >= 0.5) + 1
    rows = t.windows([e], np.ones(len(t.names)))
    while len(rows["op"]) % 8:          # fills the last batch
        rows = {k: np.concatenate([v, v[-1:]]) for k, v in rows.items()}
    save_file(rows, folder / "next.safetensors")
    guess = t.back(rows, predict(t.program, folder, folder / "next.safetensors", load))
    with open(folder / "forecast.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["day", "hour", *t.names])
        for h in range(24):
            w.writerow([t.days[e - 1], h, *(round(float(x), 1) for x in guess[:, e - 1, h])])
    print(f"{folder / 'forecast.csv'}: {t.days[e - 1]}, hour by hour in local standard time")


def main():
    what, *rest = sys.argv[1:] or ["help"]
    folder = pathlib.Path(os.environ.get("GRID_DATA", HERE / "data"))
    load = rest[0] if rest and what in ("score", "tomorrow") else HERE / "grid.safetensors"
    if what == "fetch":
        folder.mkdir(exist_ok=True)
        w = own(rest, folder, HERE / "places.csv", places)
        if not rest:
            fetch_demand({p[0] for p in w}, folder / "demand.csv")
        fetch_weather(sorted({s for p in w for s in p[2]}), folder / "weather.npz")
        write(table(folder), folder)
    elif what == "score":
        score(table(folder), folder, load)
    elif what == "tomorrow":
        tomorrow(table(folder), folder, load)
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
