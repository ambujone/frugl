#!/usr/bin/env python3
"""Starts frugl as a double click does, without an argument, and tries its page.

    python3 scripts/try-app.py ./frugl-app-linux-x86_64
    python3 scripts/try-app.py frugl-app.exe
    python3 scripts/try-app.py open frugl.app

The page has to answer on 127.0.0.1. A second start has to leave the first one alone, a
request of another website is refused and after Stop nothing answers any more.
"""
import re, subprocess, sys, time, urllib.error, urllib.request

URL = "http://127.0.0.1:8090"
ask = urllib.request.build_opener(urllib.request.ProxyHandler({})).open


def page():
    try:
        return ask(URL, timeout=5).read().decode()
    except OSError:
        return None


def wait(ready, what):
    for _ in range(100):
        if ready():
            return
        time.sleep(0.2)
    sys.exit(what)


def click():
    # A window of its own, as Windows opens it for a program of the terminal.
    window = getattr(subprocess, "CREATE_NEW_CONSOLE", 0)
    return subprocess.Popen(sys.argv[1:], stdin=None if window else subprocess.DEVNULL, creationflags=window)


if page():
    sys.exit(f"something answers at {URL} already")
first = click()
wait(page, "the page did not come")
token = re.search(r'name="token" content="(\w+)"', page())[1]
if click().wait(timeout=20) != 0:
    sys.exit("the second start failed")
if token not in page():
    sys.exit("the second start took the place of the first one")
try:
    ask(urllib.request.Request(URL, headers={"Origin": "https://example.com"}), timeout=5)
    sys.exit("another website gets the page")
except urllib.error.HTTPError as e:
    assert e.code == 403, e
ask(urllib.request.Request(URL + "/api/quit", b"", {"X-Frugl-Token": token}), timeout=5).read()
wait(lambda: not page(), "it still runs after Stop")
if first.wait(timeout=20) != 0:
    sys.exit("it ended with an error")
print("The page came and went.")
