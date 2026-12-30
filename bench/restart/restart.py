#!/usr/bin/env python3
"""How long `frugl serve` takes to answer about a long text that it read before
it was stopped, against reading the text again.

    python3 bench/restart/restart.py [--frugl PROGRAM] [--tokens 8000] [MODEL ...]

It needs nothing but Python and `frugl`, runs on the processor and takes less
than ten minutes with the three models below, besides their download (4 GB). The
chats go into a folder of its own, which it deletes at the end. The text is
docs/guide.md.

The model is loaded before each time is taken. The system may still hold the
file of the chat in its memory. So on Linux the script takes it out first, and
elsewhere it measures the disk and adds the time that the bytes of the file take.
"""
import argparse
import atexit
import json
import os
import platform
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
import urllib.request

MODELS = ["Qwen/Qwen3.5-0.8B", "Qwen/Qwen3-0.6B", "unsloth/gemma-3-270m-it"]
GUIDE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "docs", "guide.md")


class Server:
    """`frugl serve` with a model, once it says that it serves."""

    def __init__(self, frugl, model, tokens, home, disk):
        self.log = tempfile.TemporaryFile("w+")
        # Some parts of a text have more tokens for each letter than others.
        context = str(tokens * 5 // 4 + 600)
        self.run = subprocess.Popen(
            [frugl, "serve", model, "--context", context, "--port", "0", "--disk", disk],
            stderr=self.log, env={**os.environ, "XDG_CACHE_HOME": home},
        )
        atexit.register(self.run.kill)
        while not (port := re.search(r"^serving .*:(\d+)/v1", self.text(), re.M)):
            if self.run.poll() is not None:
                sys.exit(f"frugl serve {model} did not start:\n{self.text()}")
            time.sleep(0.1)
        self.port = port[1]

    def text(self):
        self.log.seek(0)
        return self.log.read()

    def ask(self, messages, most=24):
        """The reply, the seconds to its first token and the tokens of the prompt."""
        body = {"messages": messages, "temperature": 0, "max_tokens": most, "stream": True,
                "stream_options": {"include_usage": True}}
        request = urllib.request.Request(f"http://127.0.0.1:{self.port}/v1/chat/completions",
                                         json.dumps(body).encode())
        start, first, said, usage = time.time(), None, "", {}
        with urllib.request.urlopen(request, timeout=3600) as reply:
            for line in reply:
                if not line.startswith(b"data: {"):
                    continue
                event = json.loads(line[6:])
                usage = event.get("usage") or usage
                for choice in event["choices"]:
                    if text := choice["delta"].get("content"):
                        first = first or time.time() - start
                        said += text
        return said, first, usage["prompt_tokens"], usage["prompt_tokens_details"]["cached_tokens"]

    def stop(self):
        self.run.terminate()
        self.run.wait()


def chats(home):
    folder = os.path.join(home, "frugl", "chats")
    return [os.path.join(folder, f) for f in os.listdir(folder)] if os.path.isdir(folder) else []


def written(home):
    """Waits until the chat is on the disk and gives its bytes."""
    before = -1
    while (now := sum(map(os.path.getsize, chats(home)))) != before:
        before = now
        time.sleep(1)
    return now


def forget(home):
    """Takes the files out of the memory of the system, if it can."""
    for path in chats(home):
        with open(path, "rb") as f:
            os.fsync(f.fileno())
            os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)


def disk_speed(folder):
    """The bytes a second that the disk reads, past the memory of the system."""
    piece, count = os.urandom(8 << 20), 64
    path = os.path.join(folder, "speed")
    flags = getattr(os, "O_BINARY", 0)
    def past_memory(f):
        if sys.platform == "darwin":
            import fcntl
            fcntl.fcntl(f, 48, 1)  # F_NOCACHE
    f = os.open(path, os.O_WRONLY | os.O_CREAT | flags)
    past_memory(f)
    for _ in range(count):
        os.write(f, piece)
    os.fsync(f)
    os.close(f)
    f = os.open(path, os.O_RDONLY | flags)
    past_memory(f)
    start = time.time()
    while os.read(f, len(piece)):
        pass
    took = time.time() - start
    os.close(f)
    os.remove(path)
    return count * len(piece) / took


def measure(frugl, model, tokens, text, starts, speed):
    cache = os.environ.get("XDG_CACHE_HOME") or os.path.expanduser("~/.cache")
    home = tempfile.mkdtemp(prefix="frugl-restart-", dir=cache if os.path.isdir(cache) else None)
    try:
        # The models that are there already.
        os.makedirs(os.path.join(home, "frugl"))
        path = subprocess.run([frugl, "download", model], stdout=subprocess.PIPE, text=True, check=True).stdout.split("\n")[-2]
        server = Server(frugl, path, tokens, home, "20GiB")
        # How many characters of this text a token has.
        sample = server.ask([{"role": "user", "content": text[:8000]}], 1)[2]
        long = int(8000 / sample * tokens * 1.06)
        part = (text * (long // len(text) + 1))[:long]
        chat = [{"role": "user", "content": part + "\n\nWhat is this text about? Answer in one sentence."}]
        said = server.ask(chat)[0]
        size = written(home)
        server.stop()
        chat += [{"role": "assistant", "content": said}, {"role": "user", "content": "Name one command from it."}]
        again = []
        keep = home + "-chats"
        shutil.copytree(os.path.join(home, "frugl", "chats"), keep)
        for _ in range(starts):
            # Each start finds the files that the first server left.
            for old in chats(home):
                os.remove(old)
            for file in os.listdir(keep):
                shutil.copy2(os.path.join(keep, file), os.path.join(home, "frugl", "chats", file))
            server = Server(frugl, path, tokens, home, "20GiB")
            if speed is None:
                forget(home)
            after, first, prompt, cached = server.ask(chat)
            again.append(first + (size / speed if speed else 0))
            server.stop()
            if cached < prompt - 200:
                sys.exit(f"{model} read {prompt - cached} tokens again:\n{server.text()}")
        server = Server(frugl, path, tokens, home, "none")
        fresh, reading, prompt, _ = server.ask(chat)
        server.stop()
        back = statistics.median(again)
        print(f"{model}: {prompt} tokens, read in {reading:.1f} s, after a restart {back:.2f} s "
              f"({reading / back:.0f} times sooner), {size / 1e6:.0f} MB on the disk, "
              f"{'the same answer' if fresh == after else 'another answer than a server that read it again'}", flush=True)
    finally:
        shutil.rmtree(home, ignore_errors=True)
        shutil.rmtree(home + "-chats", ignore_errors=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("models", nargs="*", metavar="MODEL", default=MODELS)
    p.add_argument("--frugl", default="frugl")
    p.add_argument("--tokens", type=int, default=8000)
    p.add_argument("--starts", type=int, default=3)
    p.add_argument("--text", default=GUIDE)
    a = p.parse_args()
    with open(a.text, encoding="utf-8") as f:
        text = f.read()
    version = subprocess.run([a.frugl, "--version"], stdout=subprocess.PIPE, text=True).stdout.strip()
    speed = None
    if not sys.platform.startswith("linux"):
        with tempfile.TemporaryDirectory(dir=os.path.expanduser("~")) as folder:
            speed = disk_speed(folder)
    disk = "read from the disk" if speed is None else f"with the time of a disk of {speed / 1e6:.0f} MB/s added"
    print(f"{version}, {platform.platform()}, {platform.processor() or platform.machine()}, {os.cpu_count()} cores, {disk}", flush=True)
    for model in a.models:
        measure(a.frugl, model, a.tokens, text, a.starts, speed)


main()
