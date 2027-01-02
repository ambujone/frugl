#!/usr/bin/env python3
"""Builds the page of this folder, serves it on this computer and opens it.

    python3 examples/tab/start.py          # a model with 35 billion parameters
    python3 examples/tab/start.py small    # one with 0.6 billion, which is there in minutes

The first page says if this computer is enough and has the button that starts the download. The model goes to
the folder tab-NAME here, so the next start opens the page at once. Ctrl-C ends it.
"""
import json, os, re, shutil, subprocess, sys, threading, webbrowser
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent
PAGE = ["page.js", "tokenizer.js", "style.css", "index.html"]  # The last one says that the model is built.
# The port, the model, the bytes of its files, those of its weights on the page, the bytes of its largest buffer on the
# graphics chip and the options of `frugl new` and `frugl download`. A browser keeps what it has for each port.
MODELS = {
    "big": (8035, "Qwen/Qwen3.6-35B-A3B", 71.9e9, 19.7e9, 2000 << 20, ["--context", "1024"], ["--no-weights"]),
    "small": (8006, "Qwen/Qwen3-0.6B", 1.5e9, 0.46e9, 400 << 20, ["--context", "64"], []),
}
NEWEST = "This page needs the newest frugl. Run: pip install --force-reinstall git+https://github.com/ambujone/frugl"


def browser_memory(agent):
    """The bytes that the browser with this User-Agent takes, with its graphics process, or None if the system
    does not say."""
    names = next((n for key, n in [
        ("Edg/", ("microsoft edge", "msedge")), ("Firefox/", ("firefox", "plugin-container")),
        ("Chrome/", ("google chrome", "chrome", "chromium", "headless_shell")),
        ("Safari/", ("safari", "com.apple.webkit"))] if key in agent), ())
    total = 0
    if sys.platform == "darwin":
        text = subprocess.run(["top", "-l", "1", "-stats", "pid,mem,command"], capture_output=True, text=True).stdout
        for size, unit, name in re.findall(r"^\s*\d+\*?\s+([\d.]+)([BKMGT])[+-]?\s+(.+)$", text, re.M):
            if name.strip().lower().startswith(names):
                total += float(size) * 1024 ** "BKMGT".index(unit)
    else:
        for folder in Path("/proc").glob("[0-9]*"):
            try:
                if Path(os.readlink(folder / "exe")).name.lower().startswith(names):
                    share = re.search(r"^Pss:\s+(\d+)", (folder / "smaps_rollup").read_text(), re.M)
                    total += 1024 * int(share[1]) if share else 0
            except OSError:
                pass  # It has ended or belongs to somebody else.
    return int(total) or None


class Run:
    """The model that the page gets and how far its build is."""

    def __init__(self, kind):
        self.port, self.model, self.download, self.weights, self.chip, self.new, self.get = MODELS[kind]
        self.out = Path("tab-" + self.model.split("/")[1]).resolve()
        self.start, self.line, self.failed = threading.Event(), "", ""
        self.to = None  # The folder that `frugl download` fills now.

    def built(self):
        return (self.out / PAGE[-1]).exists()

    def copy_page(self):
        for name in PAGE:
            shutil.copy(HERE / name, self.out / name)

    def frugl(self, *args):
        """Runs frugl and gives its last line. Each line is on the first page too."""
        print("$ frugl", *args, flush=True)
        run = subprocess.Popen(["frugl", *map(str, args)], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        said = []
        for line in run.stdout:
            print(line, end="", flush=True)
            if line.strip():
                said.append(line.strip())
                self.line = line.strip()
                to = re.match(r"Downloading .+? to (.+)\. If it stops", self.line)
                if to and not self.get:  # The weights of a large model come later, in the build.
                    self.to = Path(to[1])
        self.to = None
        if run.wait():
            raise RuntimeError(next((s for s in said if s.startswith("error")), self.line))
        return said[-1]

    def build(self):
        self.start.wait()
        try:
            folder = Path(self.frugl("download", self.model, *self.get))
            self.out.mkdir(exist_ok=True)
            program = folder / "model.frugl"
            self.frugl("new", self.model, "--lora", 16, "--weights", "q4", "--batch", 1, *self.new, "-o", program)
            self.frugl("build", program, "--target", "webgpu", "--budget", f"{self.chip >> 20}MiB", "-o", self.out)
            self.copy_page()
            print("The page is ready.", flush=True)
        except (OSError, RuntimeError) as e:
            self.failed = str(e)
            print(f"It stopped. Start it again after you read this: {e}", flush=True)

    def have(self):
        """The bytes of the download that are here, or 0 when none runs."""
        try:
            return sum(f.stat().st_size for f in self.to.iterdir()) if self.to else 0
        except OSError:
            return 0  # A file got its final name just now.

    def state(self):
        free = min(shutil.disk_usage(p).free for p in (Path.home(), Path.cwd()))
        # The files of a large model go again one by one. Those of a small one stay.
        needs = 2 * self.weights + (0 if self.get else self.download) + 0.5e9
        # A build that stopped left its file of the weights and the next one writes over it.
        old = self.out / "model.weights"
        if old.exists():
            at = old.stat()
            # Its room is taken at the start, before the file has its size. Windows does not say it.
            needs -= min(getattr(at, "st_blocks", 0) * 512 or at.st_size, self.weights)
        return {"model": self.model, "download": self.download, "weights": self.weights, "chip": self.chip, "free": free,
                "needs": needs, "started": self.start.is_set(), "line": self.line, "have": self.have(), "failed": self.failed, "built": self.built()}


class Handler(SimpleHTTPRequestHandler):
    run = None

    def log_message(self, *_):
        pass

    def say(self, value):
        text = json.dumps(value).encode()
        self.send_response(200)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(text)))
        self.end_headers()
        self.wfile.write(text)

    def parse_request(self):
        # A name of another site that leads here is not this page.
        if not super().parse_request():
            return False
        if self.headers.get("host", "").split(":")[0] in ("localhost", "127.0.0.1"):
            return True
        self.send_error(403)
        return False

    def do_POST(self):
        # Only the page itself may start the download.
        if self.path == "/start" and self.headers.get("origin", "") == f"http://{self.headers.get('host')}":
            self.run.start.set()
            return self.say({})
        self.send_error(404)

    def do_HEAD(self):
        self.directory = str(self.run.out if self.run.built() else HERE)
        super().do_HEAD()

    def do_GET(self):
        if self.path == "/state":
            return self.say(self.run.state())
        if self.path == "/computer":
            return self.say({"free": shutil.disk_usage(Path.home()).free, "memory": browser_memory(self.headers.get("user-agent", ""))})
        built = self.run.built()
        self.directory = str(self.run.out if built else HERE)
        if self.path == "/" and not built:
            self.path = "/start.html"
        at = re.fullmatch(r"bytes=(\d+)-", self.headers.get("range", ""))
        path = Path(self.translate_path(self.path))
        if not (at and path.is_file() and int(at[1]) < path.stat().st_size):
            return super().do_GET()
        # The rest of a file, so that a copy that broke goes on.
        at, size = int(at[1]), path.stat().st_size
        self.send_response(206)
        self.send_header("content-length", str(size - at))
        self.send_header("content-range", f"bytes {at}-{size - 1}/{size}")
        self.end_headers()
        with open(path, "rb") as file:
            file.seek(at)
            self.copyfile(file, self.wfile)

    def end_headers(self):
        self.send_header("cache-control", "no-store")
        # Nor inside a page of another site, which could put its own button over this one.
        self.send_header("x-frame-options", "DENY")
        super().end_headers()


def main():
    kind = sys.argv[1] if len(sys.argv) > 1 else "big"
    if kind not in MODELS or len(sys.argv) > 2:
        sys.exit(__doc__)
    try:
        help = subprocess.run(["frugl", "help", "build"], capture_output=True, text=True).stdout
    except OSError:
        help = ""
    if "--target web|webgpu" not in help:
        sys.exit(NEWEST)
    run = Handler.run = Run(kind)
    if run.built():
        run.copy_page()
    try:
        server = ThreadingHTTPServer(("127.0.0.1", run.port), Handler)
    except OSError as e:
        sys.exit(f"Port {run.port} is not free: {e}. End the program that has it, which may be this one in another window.")
    server.daemon_threads = True
    if sys.platform == "darwin":  # A Mac that sleeps would stop the download.
        subprocess.Popen(["caffeinate", "-i", "-w", str(os.getpid())])
    url = f"http://localhost:{run.port}"
    print(f"The page is at {url}. Leave this window open. Ctrl-C ends it.", flush=True)
    threading.Thread(target=run.build, daemon=True).start()
    webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
