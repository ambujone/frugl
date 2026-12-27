#!/usr/bin/env python3
"""Tomorrow's power demand of a country from yesterday's demand and the weather forecast.

  europe.py fetch                       get the data of 30 European countries
  europe.py fetch mine.csv places.csv   or your own, from UTC-6 to UTC+3: time,name,demand and name,hours,points
  europe.py score                       the error on the year that the model never saw
  europe.py tomorrow                    write forecast.csv, the next day of each place

Every forecast is made at 8:00 in the morning of the day before, in local standard
time. It reads the demand up to 5:00 and the GFS weather forecast of 00:00 UTC. The
demand comes from the API of Energy-Charts, which takes two requests a minute. Needs
numpy and safetensors.
"""
import csv, datetime as dt, http.client, json, os, pathlib, queue, re, struct, sys, threading, time
import urllib.error, urllib.request
import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "grid"))
import grid

FIRST = dt.date(2021, 3, 22)            # the first run of the new GFS that has all the fields
API = "https://api.energy-charts.info/"
NOAA = "noaa-gfs-bdp-pds.s3.amazonaws.com"
STEPS = list(range(21, 55, 3))          # hours after the run, which starts at 00:00 UTC
SIX = STEPS[1::2]                       # 24, 30, ..., 54: sunshine and wind are read here


# ---- the demand ----

def ask(endpoint, country, start, more=""):
    """One answer of the API, or None for a country without this data."""
    url = f"{API}{endpoint}?country={country}{more}&start={start}&end={dt.date.today()}"
    for _ in range(10):
        time.sleep(max(0, ask.next.get(endpoint, 0) - time.time()))
        ask.next[endpoint] = time.time() + 31           # two requests a minute for each endpoint
        try:
            with urllib.request.urlopen(url, timeout=300) as r:
                answer = json.load(r)
            print("demand", endpoint, country, flush=True)
            return answer if "unix_seconds" in answer else None
        except urllib.error.HTTPError as e:
            if e.code in (400, 404, 422):
                return None
            ask.next[endpoint] = time.time() + max(31, int(e.headers.get("Retry-After") or 60))
        except (OSError, http.client.HTTPException, ValueError):
            pass
    sys.exit(f"{url} does not answer. Run the same command again later")


ask.next = {}


def hourly(seconds, values):
    """Means of whole hours as {hour END: value}. The API counts seconds from the start of a period.
    A period lasts until the next one, and an hour needs values for all its 3600 seconds."""
    t, x = np.array(seconds, "i8"), np.array(values, "f8")      # null becomes NaN
    order = np.argsort(t, kind="stable")
    t, x = t[order], x[order]
    long = np.diff(t, append=2 * t[-1] - t[-2])
    good = np.isfinite(x) & (long > 0) & (long <= 3600)
    hour, at = np.unique(t[good] // 3600, return_inverse=True)
    whole = np.bincount(at, long[good])
    mean = np.bincount(at, (x * long)[good]) / whole
    return {int(h) + 1: v for h, v, w in zip(hour, mean, whole) if w == 3600}


def fetch_demand(names, out):
    """The load of each country and the day-ahead forecast of its operator. A second fetch asks only
    for the days since the first."""
    old, start = {}, dict.fromkeys(names, FIRST - dt.timedelta(2))
    if out.exists():
        with open(out, newline="") as f:
            old = {(r["name"], r["time"]): (r["demand"], r["operator"]) for r in csv.DictReader(f) if "operator" in r}
        for (name, end), (demand, _) in old.items():
            if demand and name in start:
                start[name] = max(start[name], dt.date.fromisoformat(end[:10]) - dt.timedelta(14))
    got = {}

    def work(endpoint, more):
        for name in names:
            got[endpoint, name] = ask(endpoint, name, start[name], more)

    jobs = [threading.Thread(target=work, args=a) for a in
            (("public_power", ""), ("public_power_forecast", "&production_type=load&forecast_type=day-ahead"))]
    [j.start() for j in jobs]
    [j.join() for j in jobs]
    if len(got) < 2 * len(names):
        sys.exit("the demand is not complete. Run the same command again later")
    for name in names:
        power, plan = got["public_power", name], got["public_power_forecast", name]
        load = [p["data"] for p in power["production_types"] if p["name"] == "Load"] if power else []
        load = hourly(power["unix_seconds"], load[0]) if load else {}
        plan = hourly(plan["unix_seconds"], plan["forecast_values"]) if plan else {}
        for h in load.keys() | plan.keys():
            end = dt.datetime.fromtimestamp(h * 3600, dt.timezone.utc).strftime("%Y-%m-%dT%H:00")
            before = old.get((name, end), ("", ""))
            old[name, end] = tuple(f"{x[h]:.1f}" if h in x else b for x, b in zip((load, plan), before))
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["time", "name", "demand", "operator"])
        w.writerows([end, name, *old[name, end]] for name, end in sorted(old))


# ---- the weather ----

def bits(raw, count, width):
    """`count` numbers of `width` bits each and the bytes that they take."""
    if width == 0:
        return np.zeros(count, "i8"), 0
    return pick(raw, np.arange(count) * width, np.full(count, width)), (count * width + 7) // 8


def pick(raw, at, width):
    """The numbers that start at the bits `at` and are `width` bits long, 25 at most."""
    b = np.frombuffer(raw + bytes(4), "u1").astype("u4")
    words = b[:-3] << 24 | b[1:-2] << 16 | b[2:-1] << 8 | b[3:]
    left = words[at >> 3] << (at & 7).astype("u4")
    return np.where(width > 0, left >> (32 - np.maximum(width, 1)).astype("u4"), 0).astype("i8")


def signed(raw):
    """GRIB keeps the sign in the first bit."""
    v, top = int.from_bytes(raw, "big"), 1 << 8 * len(raw) - 1
    return top - v if v & top else v


def decode(message):
    """The grid of a GRIB2 message with one field, as [latitude, longitude] in the order of the
    file. It reads complex packing (5.2) and spatial differences (5.3)."""
    if message[:4] != b"GRIB" or message[-4:] != b"7777":
        raise ValueError("not a whole GRIB message")
    part, at = {}, 16
    while message[at:at + 4] != b"7777":
        size, number = struct.unpack(">IB", message[at:at + 5])
        part[number] = message[at:at + size]
        at += size
    grid, s, raw = part[3], part[5], part[7][5:]
    nx, ny = struct.unpack(">II", grid[30:38])
    count, kind, low = struct.unpack(">IHf", s[5:15])
    two, ten, width = signed(s[15:17]), signed(s[17:19]), s[19]
    if kind in (2, 3) and s[22] == 0:
        groups, wide0, wide_bits, long0, step, last, long_bits = struct.unpack(">IBBIBIB", s[31:47])
        first = []
        if kind == 3:
            order, n = s[47], s[48]
            first = [signed(raw[i * n:i * n + n]) for i in range(order + 1)]
            raw = raw[(order + 1) * n:]
        base, used = bits(raw, groups, width)
        raw = raw[used:]
        wide, used = bits(raw, groups, wide_bits)
        raw, wide = raw[used:], wide + wide0
        long, used = bits(raw, groups, long_bits)
        raw, long = raw[used:], long * step + long0
        long[-1] = last
        each = np.repeat(wide, long)
        x = np.repeat(base, long) + pick(raw, np.cumsum(each) - each, each)
        if first:                       # the numbers are differences, of the first or second order
            x += first[-1]
            x[:order] = first[:-1]
            if order == 2:
                x[1] -= x[0]
                x[1:] = np.cumsum(x[1:])
            x = np.cumsum(x)
    else:
        raise ValueError(f"packing 5.{kind} is not known")
    x = (low + x * 2.0 ** two) / 10.0 ** ten
    if part[6][5] == 0:                 # some points have no value
        have = np.unpackbits(np.frombuffer(part[6][6:], "u1"))[:nx * ny].astype(bool)
        full = np.full(nx * ny, np.nan)
        full[have] = x
        x = full
    return x.reshape(ny, nx)


def connect():
    proxy = urllib.request.getproxies().get("https")
    if not proxy:
        return http.client.HTTPSConnection(NOAA, timeout=60)
    p = urllib.request.urlparse(proxy)
    link = http.client.HTTPSConnection(p.hostname, p.port, timeout=60)
    link.set_tunnel(NOAA)
    return link


class Reader:
    """One connection that stays open."""

    def __init__(self):
        self.link = None

    def read(self, path, span):
        for wait in range(8):
            try:
                self.link = self.link or connect()
                self.link.request("GET", path, headers={"Range": f"bytes={span}"})
                r = self.link.getresponse()
                body = r.read()
                if r.status == 206:
                    return body
                if r.status in (404, 416):
                    return None
            except (OSError, http.client.HTTPException):
                self.link = None
            time.sleep(wait)
        raise OSError(f"{NOAA}{path} does not answer")


def file_of(day, step):
    folder = "00/atmos" if day > dt.date(2021, 3, 22) else "00"     # the first day has an older layout
    return f"/gfs.{day:%Y%m%d}/{folder}/gfs.t00z.pgrb2.1p00.f{step:03d}"


def index(reader, day, step):
    """Where each field of a file starts and ends."""
    for span in ("28000-", "0-"):       # the fields at the ground are in the last third of the list
        text = reader.read(file_of(day, step) + ".idx", span)
        if text is None and span == "0-":
            return {}
        lines = [x.split(":") for x in (text or b"").decode().split("\n")[span != "0-":] if x]
        starts = [int(x[1]) for x in lines]
        spans = {(x[3], x[4], x[5]): (a, next((b for b in starts[i:] if b > a), None))
                 for i, (x, a) in enumerate(zip(lines, starts))}
        if ("TMP", "2 m above ground", f"{step} hour fcst") in spans:
            break
    return spans


def field(reader, day, step, spans, *keys):
    """The grids of fields that lie next to each other in the file. None if one is missing."""
    if any(k not in spans for k in keys):
        return None
    a, b = spans[keys[0]][0], spans[keys[-1]][1]
    body = reader.read(file_of(day, step), f"{a}-{b - 1 if b else ''}")
    if body is None:
        return None
    return [decode(body[spans[k][0] - a:spans[k][1] - a if spans[k][1] else None]) for k in keys]


def points(cities):
    """The grid point of each city, written as latitude/longitude: the nearest of the four around it
    that is land, or else the nearest of all."""
    reader, day = Reader(), dt.date(2024, 1, 1)
    land = field(reader, day, 24, index(reader, day, 24), ("LAND", "surface", "24 hour fcst"))[0]
    rows, cols = [], []
    for city in cities:
        lat, lon = map(float, city.split("/"))
        y, x = int(90 - lat), int(np.floor(lon))        # the grid goes from north to south
        around = [(y + i, x + j) for i in (0, 1) for j in (0, 1)]
        far = {(r, c): (90 - r - lat) ** 2 + ((c - lon) * np.cos(np.radians(lat))) ** 2 for r, c in around}
        r, c = min(around, key=lambda p: (land[p[0], p[1] % 360] < 0.5, far[p]))
        rows.append(r)
        cols.append(c % 360)
    return np.array(rows), np.array(cols)


def fetch_weather(cities, out):
    """The values at the grid points of the cities for every run. A second fetch asks only for what is
    missing. A run is public about four hours after its start."""
    days = [FIRST + dt.timedelta(i) for i in range((dt.date.today() - FIRST).days + 1)]
    table = np.full((len(cities), len(days), 4, len(STEPS)), np.nan, "f4")   # heat, sunshine, wind east, wind north
    done = np.zeros((len(days), len(STEPS)), bool)
    rows = cols = None
    if out.exists():
        old = np.load(out)
        if list(old["cities"]) == cities:
            n = min(old["done"].shape[0], len(days))
            table[:, :n], done[:n], rows, cols = old["table"][:, :n], old["done"][:n], old["rows"], old["cols"]
    if rows is None:
        rows, cols = points(cities)
    todo, broken = queue.Queue(), []
    for i, k in np.argwhere(~done):
        todo.put((i, k))
    total = todo.qsize()

    def work():
        reader = Reader()
        while True:
            try:
                i, k = todo.get_nowait()
            except queue.Empty:
                return
            day, step = days[i], STEPS[k]
            try:
                spans, now = index(reader, day, step), f"{step} hour fcst"
                heat = field(reader, day, step, spans, ("TMP", "2 m above ground", now))
                got = [heat[0]] if heat else [None]
                if step in SIX:
                    got += field(reader, day, step, spans,
                                 ("DSWRF", "surface", f"{step - 6}-{step} hour ave fcst")) or [None]
                    got += field(reader, day, step, spans, ("UGRD", "10 m above ground", now),
                                 ("VGRD", "10 m above ground", now)) or [None, None]
                for v, g in enumerate(got):
                    if g is not None:
                        table[:, i, v, k] = g[rows, cols]
                done[i, k] = all(g is not None for g in got)
            except ValueError as e:         # NOAA has a damaged file, and the steps around it stand in
                print("weather", day, "hour", step, e, flush=True)
            except OSError as e:
                broken.append(f"the weather of {day}, hour {step}, did not come ({e}). Run the same command again to go on")
            if todo.qsize() % 1000 == 0:
                print("weather", total - todo.qsize(), "of", total, "files", flush=True)

    threads = [threading.Thread(target=work, daemon=True) for _ in range(48)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    np.savez(out, table=table, done=done, rows=rows, cols=cols, cities=np.array(cities))
    if broken:
        sys.exit(broken[0])


# ---- the holidays ----

# A day is month and day, or E and the days after Easter, or O and the days after orthodox Easter.
# `>2024` means from the year after, `<2026` until the year before. Days that always fall on a Sunday,
# days of single regions, and eves that are free only by custom are not here.
XMAS = "0101 1225 1226 "
DAYS = {
    "de": XMAS + "E-2 E1 0501 E39 E50 1003",
    "fr": "0101 E1 0501 0508 E39 E50 0714 0815 1101 1111 1225",
    "es": "0101 0106 E-2 0501 0815 1012 1101 1206 1208 1225",
    "it": XMAS + "0106 E1 0425 0501 0602 0815 1101 1208 1004>2025",
    "pl": XMAS + "0106 E1 0501 0503 E60 0815 1101 1111 1224>2024",
    "nl": XMAS + "E-2 E1 E39 E50",
    "be": "0101 E1 0501 E39 E50 0721 0815 1101 1111 1225",
    "at": XMAS + "0106 E1 0501 E39 E50 E60 0815 1026 1101 1208",
    "ch": "0101 E39 0801 1225",
    "cz": XMAS + "E-2 E1 0501 0508 0705 0706 0928 1028 1117 1224",
    "dk": XMAS + "E-3 E-2 E1 E26<2024 E39 E50",
    "ee": XMAS + "0224 E-2 0501 0623 0624 0820 1224",
    "fi": XMAS + "0106 E-2 E1 0501 E39 1206 1224",
    "gr": XMAS + "0106 O-48 0325 O-2 O1 0501 O50 0815 1028",
    "hu": XMAS + "0315 E-2 E1 0501 E50 0820 1023 1101 1224>2025",
    "lt": XMAS + "0216 0311 E1 0501 0624 0706 0815 1101 1102 1224",
    "lv": XMAS + "E-2 E1 0501 0504 0623 0624 1118 1224 1231",
    "no": XMAS + "E-3 E-2 E1 0501 0517 E39 E50",
    "pt": "0101 E-2 0425 0501 E60 0610 0815 1005 1101 1201 1208 1225",
    "ro": XMAS + "0102 0106>2023 0107>2023 0124 O-2 O1 0501 O50 0601 0815 1130 1201",
    "se": XMAS + "0106 E-2 E1 0501 E39 0606",
    "si": XMAS + "0102 0208 E1 0427 0501 0502 0625 0815 1031 1101",
    "sk": XMAS + "0106 E-2 E1 0501 0508<2026 0705 0829 0901<2024 0915<2026 1101 1117<2025 1224",
    "bg": XMAS + "0303 O-2 O-1 O1 0501 0506 0524 0906 0922 1224",
    "hr": XMAS + "0106 E1 E60 0501 0530 0622 0805 0815 1101 1118",
    "rs": "0101 0102 0107 0215 0216 O-2 O-1 O1 0501 0502 1111",
    "ba": "0101 0102 0107 O-2 E1 0501 0502 1225",
    "me": "0101 0102 0501 0502 0521 0522 0713 0714 1113>2021",
    "mk": "0101 0107 O1 0501 0524 0802 0908 1011 1023 1208",
    "lu": XMAS + "E1 0501 0509 E39 E50 0623 0815 1101",
}
# Days that a government set for one year, and Islamic feasts. A minus takes a day away.
ONCE = {
    "gr": "2021-05-04 2022-05-02 -2024-05-01 2024-05-07",
    "hu": "2021-12-24 2022-03-14 2022-10-31 2024-08-19 2024-12-24 2024-12-27 2025-05-02 2025-10-24 "
          "2025-12-24 2026-01-02 2026-08-21",
    "lv": "2021-05-03 2021-06-25 2021-11-19 2023-05-05 2023-05-29 2023-07-10 2024-12-23 2024-12-30 "
          "2025-05-02 2025-11-17 2026-01-02 2026-06-22",
    "nl": "2025-05-05",
    "si": "2023-08-14",
    "bg": "2025-12-31 2026-01-02",
    "ba": "2021-05-13 2021-07-20 2022-05-02 2022-07-09 2023-04-21 2023-06-28 2024-04-10 2024-06-16 "
          "2025-03-30 2025-06-06 2026-03-20 2026-05-27",
    "me": "2024-11-14",
    "mk": "2021-05-13 2022-05-02 2023-04-21 2024-04-10 2024-04-24 2024-05-08 2025-03-30 2026-03-20",
}
# A fixed day on a Sunday (or on any day of the weekend) that gives the next free weekday
SHIFT = {"bg": "all", "mk": "0101 0107 0501 0524 0802 0908 1011 1023 1208 feast",
         "rs": "0101 0102 0215 0216 0501 0502", "me": "all", "lv": "0504 1118"}
WEEKEND = ("bg", "lv")            # there a Saturday counts too


def easter(year):
    """The Sunday of Easter in the west and in the orthodox churches."""
    a, b, c = year % 19, year // 100, year % 100
    moon = (19 * a + b - b // 4 - (b - (b + 8) // 25 + 1) // 3 + 15) % 30
    week = (32 + 2 * (b % 4) + 2 * (c // 4) - moon - c % 4) % 7
    west = dt.date(year, 3, 22) + dt.timedelta(moon + week - 7 * ((a + 11 * moon + 22 * week) // 451))
    moon = (19 * a + 15) % 30
    week = (2 * (year % 4) + 4 * (year % 7) - moon + 34) % 7
    return west, dt.date(year, 4, 4) + dt.timedelta(moon + week)   # the old calendar is 13 days late


def weekday(year, month, day, want):
    """The first day from this date on that is the weekday `want`, where Monday is 0."""
    d = dt.date(year, month, day)
    return d + dt.timedelta((want - d.weekday()) % 7)


def holidays(country, year):
    """The national holidays, as dates. A place that is not in DAYS has none."""
    west, east = easter(year)
    fixed, free = {}, set()
    for word in DAYS.get(country, "").split():
        day, sign, limit = re.fullmatch(r"([EO]?-?\d+)([<>]?)(\d*)", word).groups()
        if sign == "<" and year >= int(limit) or sign == ">" and year <= int(limit):
            continue
        if day[0] in "EO":
            free.add((west if day[0] == "E" else east) + dt.timedelta(int(day[1:])))
        else:
            fixed[day] = dt.date(year, int(day[:2]), int(day[2:]))
    if country == "nl":                 # the birthday of the king
        free.add(dt.date(year, 4, 26 if dt.date(year, 4, 27).weekday() == 6 else 27))
    if country in ("fi", "se"):         # midsummer and All Saints
        free |= {weekday(year, 6, 20, 5), weekday(year, 10, 31, 5)}
    if country == "fi":
        free.add(weekday(year, 6, 19, 4))
    away = set()
    for word in ONCE.get(country, "").split():
        d = dt.date.fromisoformat(word.lstrip("-"))
        if d.year == year:
            (away if word[0] == "-" else free).add(d)
            if "feast" in SHIFT.get(country, "") and word[0] != "-":
                fixed[word] = d
    free |= set(fixed.values())
    moves = SHIFT.get(country, "").split()
    for key, d in sorted(fixed.items(), key=lambda x: x[1]):
        if (moves == ["all"] or key in moves or "-" in key) and d.weekday() >= (5 if country in WEEKEND else 6):
            d += dt.timedelta(1)        # in mk the next day even if that is a feast
            while d.weekday() >= 5 or d in free and country != "mk":
                d += dt.timedelta(1)
            free.add(d)
    return free - away


# ---- what the model reads ----

class Table(grid.Table):
    program, first, sealed, end = HERE / "europe.frugl", FIRST, dt.date(2025, 10, 1), dt.date(2026, 10, 1)
    start = grid.DAYS + 9

    def hours_of(self, weather, where, n):
        """Each run gives the day after it. A mean of six hours of sunshine belongs to the middle of
        its window, so a step between two takes the mean of both. The wind is read every six hours."""
        cities, at, out = list(weather["cities"]), np.array(STEPS, float), np.full((len(where), n, 24, 3), np.nan)
        for b, (_, hours, places) in enumerate(where):
            raw = weather["table"][[cities.index(p) for p in places]]
            heat, window = raw[:, :, 0] * 1.8 - 459.67, raw[:, :, 1, 1::2]
            wind = np.hypot(raw[:, :, 2, 1::2], raw[:, :, 3, 1::2]) * 2.2369363
            sun, blow = np.empty_like(heat), np.empty_like(heat)
            sun[..., 0::2], sun[..., 1:-1:2], sun[..., -1] = window, (window[..., :-1] + window[..., 1:]) / 2, window[..., -1]
            blow[..., 1::2], blow[..., 2::2], blow[..., 0] = wind, (wind[..., :-1] + wind[..., 1:]) / 2, wind[..., 0]
            for v, x in enumerate((heat.mean(0), sun.mean(0), blow.mean(0))):
                for d in range(1, n):
                    ok = np.isfinite(x[d - 1])
                    if ok.sum() > 3:
                        out[b, d, :, v] = np.interp(24 - hours + np.arange(24) + 0.5, at[ok], x[d - 1, ok])
        heat = np.nan_to_num(out[..., 0].reshape(len(where), -1), nan=55.0)
        total = np.cumsum(heat, 1)
        def before(h):                  # the mean of the last h hours
            m = np.full_like(total, 55.0)
            m[:, h:] = (total[:, h:] - total[:, :-h]) / h
            return m.reshape(out.shape[:3])
        x = np.zeros((*out.shape[:3], 8))
        x[..., 0], x[..., 1], x[..., 2] = (out[..., 0] - 60) / 20, (before(24) - 60) / 20, (before(72) - 60) / 20
        x[..., 4], x[..., 5] = (out[..., 1] - 150) / 200, (out[..., 2] - 8) / 5
        return np.nan_to_num(x).clip(-5, 5).astype("f4")

    def calendar(self, where):
        """New Year, Christmas and the other holidays, then the eves, the days around them and the
        bridge days."""
        one, n = dt.timedelta(1), len(self.days)
        kind, day = np.full((len(where), n), -1), np.zeros((len(where), n, 21), "f4")
        for b, name in enumerate(self.names):
            free = {d for year in range(self.first.year, self.days[-1].year + 2) for d in holidays(name, year)}
            for i, d in enumerate(self.days):
                date, year = (d.month, d.day), 2 * np.pi * d.timetuple().tm_yday / 365.25
                if d in free:
                    kind[b, i] = 0 if date == (1, 1) else 1 if date in ((12, 25), (12, 26)) else 2
                elif date in ((12, 24), (12, 31)):
                    kind[b, i] = 3 if d.day == 24 else 4
                elif date in ((12, 23), (12, 27), (12, 28), (12, 29), (12, 30), (1, 2), (1, 3)):
                    kind[b, i] = 5
                elif d.weekday() == 4 and d - one in free or d.weekday() == 0 and d + one in free:
                    kind[b, i] = 6
                day[b, i, d.weekday()] = 1
                if kind[b, i] >= 0:
                    day[b, i, 7 + kind[b, i]] = 1
                day[b, i, 14:17] = d - one in free, d + one in free, d in free
                day[b, i, 17:] = np.sin(year), np.cos(year), np.sin(2 * year), np.cos(2 * year)
        return kind, day

    def sizes(self, days):
        return np.ones(len(self.names))     # countries count alike


def places(file):
    where = grid.places(file, "points", 30)
    for name, hours, _ in where:
        if not -6 <= hours <= 3:        # the run of 00:00 UTC has to be public at 8:00 and to reach the end of the day
            sys.exit(f"{file}: {name} has the hours {hours}. Write a place between -6 and 3")
    return where


def table(folder):
    weather = np.load(folder / "weather.npz")
    last = np.flatnonzero(weather["done"].all(1))[-1] + 1   # the last run that is whole
    return Table(folder / "demand.csv", {"cities": weather["cities"], "table": weather["table"][:, :last]},
                 places(folder / "places.csv"))


def main():
    what, *rest = sys.argv[1:] or ["help"]
    folder = pathlib.Path(os.environ.get("GRID_DATA", HERE / "data"))
    load = rest[0] if rest and what in ("score", "tomorrow") else HERE / "europe.safetensors"
    if what == "fetch":
        folder.mkdir(exist_ok=True)
        where = grid.own(rest, folder, HERE / "places.csv", places)
        if not rest:
            fetch_demand([p[0] for p in where], folder / "demand.csv")
        fetch_weather(sorted({c for p in where for c in p[2]}), folder / "weather.npz")
        grid.write(table(folder), folder)
    elif what == "score":
        grid.score(table(folder), folder, load)
    elif what == "tomorrow":
        grid.tomorrow(table(folder), folder, load)
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
