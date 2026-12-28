"""Asks a `frugl serve` as MARKS.md says and compares its memory with its plan.

    python3 load.py FRUGL MODEL_DIR OUT.json MINUTES [--rows 4 ...]

It starts the server, reads the plan from what it prints and writes the
memory of the process, second by second, to OUT.json.
"""

import base64, fcntl, http.client, json, os, random, re, struct, subprocess, sys
import tempfile, threading, time, zlib

frugl, model, out, minutes, *more = sys.argv[1:]
minutes = float(minutes)
CONTEXT = 2048
UNITS = {"B": 1, "KiB": 1 << 10, "MiB": 1 << 20, "GiB": 1 << 30}
SIZE = r"([\d.]+) (B|KiB|MiB|GiB)\b"
WORDS = (
    "invoice total amount due vendor ledger report quarter ticket customer refund order "
    "status table column row function return value test build error log file server queue "
    "budget travel receipt approve manager payment account balance tax rate sum mean"
).split()


def size(m):
    return round(float(m[0]) * UNITS[m[1]])


def plan_of(log):
    """All the memory that the lines before `serving` speak of."""
    total = 0
    for line in log.splitlines():
        if line.startswith("memory plan:"):
            most = re.findall(SIZE + r" in all", line) + re.findall(r"it takes " + SIZE, line)
            total += size(most[-1])
        elif m := re.search(r"take (?:about|up to) " + SIZE + " more", line):
            total += size(m.groups())
    return total


def picture(rng, w, h):
    """A PNG of noise, so that it does not get small."""
    rows = b"".join(b"\0" + rng.randbytes(3 * w) for _ in range(h))
    part = lambda t, d: struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d))
    head = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + part(b"IHDR", head) + part(b"IDAT", zlib.compress(rows, 1)) + part(b"IEND", b"")


def text(rng, words):
    return " ".join(rng.choice(WORDS) for _ in range(words))


TOOL = {
    "type": "function",
    "function": {
        "name": "find_invoice",
        "description": "Finds an invoice.",
        "parameters": {
            "type": "object",
            "properties": {"number": {"type": "integer"}, "year": {"type": "string"}},
            "required": ["number"],
        },
    },
}



def agent_tools(flat):
    """20 tools whose schemas have a length, a pattern or a list, for the Responses API if `flat`."""
    kinds = [
        {"type": "string", "minLength": 1, "maxLength": 200},
        {"type": "string", "pattern": "^[A-Z]{2}-[0-9]{4}$"},
        {"type": "array", "items": {"type": "integer"}, "maxItems": 20},
    ]
    tools = []
    for i in range(20):
        parameters = {"type": "object", "properties": {"of": kinds[i % 3]}, "required": ["of"]}
        f = {"name": f"{WORDS[i]}_{i}", "parameters": parameters}
        tools.append({"type": "function", **f} if flat else {"type": "function", "function": f})
    return tools


def large_schema(i):
    """A schema that takes about as much memory as frugl gives one: each character of its text may
    be one of 34 that are not next to each other."""
    text = {"type": "string", "pattern": "^([02468ACEGIKMOQSUWYacegikmoqsuwy!#%]{4000}){5}$"}
    return {"type": "object", "properties": {f"n{i}": text}, "required": [f"n{i}"], "additionalProperties": False}


class Load:
    def __init__(self, port, pictures):
        self.port, self.pictures = port, pictures
        self.count, self.lock, self.odd = {}, threading.Lock(), []

    def note(self, kind, status):
        with self.lock:
            key = f"{kind} {status}"
            self.count[key] = self.count.get(key, 0) + 1

    def post(self, body, leave=None, path="/v1/chat/completions", timeout=900):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=timeout)
        try:
            c.request("POST", path, json.dumps(body), {"Content-Type": "application/json"})
            if leave is not None and not body.get("stream"):
                time.sleep(leave)
                return "left", b""
            r = c.getresponse()
            if leave is not None:
                r.read(200)
                time.sleep(leave)
                return "left", b""
            return r.status, r.read()
        finally:
            c.close()

    def ask(self, rng, until):
        """One request, or one conversation of a few turns."""
        kinds = ["short", "short", "long", "talk", "tools", "schema", "stream", "leave", "over", "agent", "agent", "held"]
        kind = rng.choice(kinds + ["picture"] * (2 if self.pictures else 0))
        if kind == "agent":
            return self.agent(rng, until)
        say = lambda t: [{"role": "user", "content": t}]
        body = {"messages": say(text(rng, rng.randint(3, 30))), "max_tokens": rng.randint(8, 64)}
        body["seed"] = rng.randint(0, 1 << 30)
        want, leave, turns, path = 200, None, 1, "/v1/chat/completions"
        if kind == "long":
            body["messages"] = say(text(rng, rng.randint(500, 1000)))
        elif kind == "talk":
            turns = 4
        elif kind == "tools":
            body["tools"] = [TOOL]
        elif kind == "schema":
            schema = {"type": "object", "properties": {"total": {"type": "integer"}}, "required": ["total"], "additionalProperties": False}
            body["response_format"] = {"type": "json_schema", "json_schema": {"name": "a", "strict": True, "schema": schema}}
        elif kind == "stream":
            body |= {"stream": True, "logprobs": True, "top_logprobs": 5}
        elif kind == "held":
            body = {"input": text(rng, rng.randint(3, 600)), "max_output_tokens": 64, "stream": True}
            path = "/v1/responses"
        elif kind == "leave":
            body |= {"stream": rng.random() < 0.5, "max_tokens": 1000}
            leave = rng.random() * 3
        elif kind == "over":
            body["messages"] = say(text(rng, rng.choice([5000, 50000])))
            want = 400
        elif kind == "picture":
            url = "data:image/png;base64," + base64.b64encode(picture(rng, *rng.choice([(200, 300), (900, 700), (1600, 1200)]))).decode()
            body["messages"] = [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": url}}, {"type": "text", "text": "What is this?"}]}]
        for _ in range(turns):
            if time.time() > until:
                return
            try:
                status, reply = self.post(body, leave, path)
            except OSError as e:
                status, reply = type(e).__name__, b""
            self.note(kind, status)
            if status not in (want, "left"):
                with self.lock:
                    self.odd.append([kind, status, reply[:300].decode("utf-8", "replace")])
            if status != 200 or turns == 1:
                return
            said = json.loads(reply)["choices"][0]["message"]["content"] or ""
            body["messages"] += [{"role": "assistant", "content": said}] + say(text(rng, rng.randint(20, 200)))

    def agent(self, rng, until):
        """A conversation of four turns with 20 tools. The model may call one, and gets a text back."""
        flat = rng.random() < 0.5
        path = "/v1/responses" if flat else "/v1/chat/completions"
        said = [{"role": "user", "content": text(rng, rng.randint(10, 100))}]
        body = {"tools": agent_tools(flat), "input" if flat else "messages": said, "stream": False}
        body["max_output_tokens" if flat else "max_tokens"] = 64
        for turn in range(4):
            if time.time() > until:
                return
            # A call is asked for once, so that a schema is used whatever the model writes.
            body["tool_choice"] = "required" if turn == 0 else "auto"
            try:
                status, reply = self.post(body, None, path)
            except OSError as e:
                status, reply = type(e).__name__, b""
            self.note("agent responses" if flat else "agent chat", status)
            if status != 200:
                with self.lock:
                    self.odd.append(["agent", status, reply[:300].decode("utf-8", "replace")])
                return
            result = text(rng, rng.randint(20, 100))
            if flat:
                calls = [x for x in json.loads(reply)["output"] if x["type"] == "function_call"]
                said += json.loads(reply)["output"]
                said += [{"type": "function_call_output", "call_id": c["call_id"], "output": result} for c in calls]
            else:
                message = json.loads(reply)["choices"][0]["message"]
                calls = message.get("tool_calls") or []
                said.append(message)
                said += [{"role": "tool", "tool_call_id": c["id"], "content": result} for c in calls]
            if not calls:
                said.append({"role": "user", "content": result})

    def schemas(self):
        """16 callers at once, each with a schema of its own that takes as much memory as it can."""
        got = {}

        def run(i):
            schema = {"name": "a", "strict": True, "schema": large_schema(i)}
            if i % 2:
                path, body = "/v1/responses", {"input": "Write a code.", "max_output_tokens": 16}
                body["text"] = {"format": {"type": "json_schema", **schema}}
            else:
                path, body = "/v1/chat/completions", {"messages": [{"role": "user", "content": "Write a code."}], "max_tokens": 16}
                body["response_format"] = {"type": "json_schema", "json_schema": schema}
            try:
                status, reply = self.post(body, None, path)
            except OSError as e:
                status, reply = type(e).__name__, b""
            if status != 200:
                status = f"{status} {reply[:200].decode('utf-8', 'replace')}"
            with self.lock:
                got[str(status)] = got.get(str(status), 0) + 1

        threads = [threading.Thread(target=run, args=(i,)) for i in range(16)]
        [t.start() for t in threads]
        [t.join() for t in threads]
        return got

    def callers(self, n, seed, seconds):
        until = time.time() + seconds

        def run(i):
            rng = random.Random(seed * 100 + i)
            while time.time() < until:
                self.ask(rng, until)

        threads = [threading.Thread(target=run, args=(i,)) for i in range(n)]
        [t.start() for t in threads]
        [t.join() for t in threads]

    def answers(self):
        try:
            return self.post({"messages": [{"role": "user", "content": "hi"}], "max_tokens": 2})[0]
        except OSError as e:
            return type(e).__name__

    def flood(self):
        """64 callers with 30 MB each, all sent before the last byte of any."""
        body = json.dumps({"messages": [{"role": "user", "content": "a " * 15_000_000}]}).encode()
        gate, got = threading.Barrier(64), {}

        def run():
            c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=900)
            status = "?"
            try:
                c.putrequest("POST", "/v1/chat/completions")
                c.putheader("Content-Length", str(len(body)))
                c.endheaders()
                try:
                    c.send(body[:-1])
                except OSError:
                    pass
                try:
                    gate.wait(120)
                except threading.BrokenBarrierError:
                    pass
                try:
                    c.send(body[-1:])
                except OSError:
                    pass
                r = c.getresponse()
                status = f"{r.status} {json.loads(r.read())['error']['message'][:90]}"
            except (OSError, http.client.HTTPException) as e:
                status = type(e).__name__
            finally:
                c.close()
            with self.lock:
                got[status] = got.get(status, 0) + 1

        threads = [threading.Thread(target=run) for _ in range(64)]
        [t.start() for t in threads]
        [t.join() for t in threads]
        return got

    def idle(self):
        import socket

        held = [socket.create_connection(("127.0.0.1", self.port)) for _ in range(256)]
        time.sleep(3)
        status = self.answers()
        [s.close() for s in held]
        return status


def memory(pid):
    """What Linux says of a process, or nothing once it has ended."""
    m = {}
    if not os.path.exists(f"/proc/{pid}/status"):
        return m
    with open(f"/proc/{pid}/status") as f:
        for line in f:
            if line.startswith(("VmHWM", "VmRSS", "RssAnon", "RssFile", "Threads")):
                name, value = line.split(":")
                m[name] = int(value.split()[0]) * (1 if name == "Threads" else 1024)
    return m


def gpu():
    """The bytes that all programs take on the first NVIDIA GPU."""
    ask = ["nvidia-smi", "-i", "0", "--query-gpu=memory.used", "--format=csv,noheader,nounits"]
    return int(subprocess.run(ask, capture_output=True, text=True, check=True).stdout) << 20


def parts(pid):
    """The memory of each kind of mapping."""
    got, kind = {}, ""
    if not os.path.exists(f"/proc/{pid}/smaps"):
        return got
    with open(f"/proc/{pid}/smaps") as f:
        for line in f:
            if m := re.match(r"([0-9a-f]+)-([0-9a-f]+) (\S+) \S+ \S+ \S+\s*(.*)", line):
                length, name = int(m[2], 16) - int(m[1], 16), m[4]
                kind = "heap" if name == "[heap]" else "stack" if "stack" in name else name.split("/")[-1] if name else ("large" if length > 48 << 20 else "small") + " mappings"
                if kind.endswith(".so") or ".so." in kind:
                    kind = "libraries"
            elif line.startswith("Rss:"):
                got[kind] = got.get(kind, 0) + int(line.split()[1]) * 1024
    return {k: v for k, v in sorted(got.items(), key=lambda x: -x[1]) if v > 1 << 16}


def main():
    log = open(out + ".log", "w+")
    cuda = "cuda" in more
    before = gpu() if cuda else 0
    cmd = [frugl, "serve", model, "--port", "0", "--stop-with-stdin", "--context", str(CONTEXT), *more]
    server = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=log, stdout=log)
    port, start = None, time.time()
    while not port:
        time.sleep(0.2)
        with open(log.name) as f:
            said = f.read()
        if server.poll() is not None or time.time() - start > 900:
            sys.exit(f"{model}: {said[-2000:]}")
        if m := re.search(r"at http://127.0.0.1:(\d+)/v1", said):
            port = int(m[1])
    r = {"model": model, "args": more, "said": said, "plan": plan_of(said), "rows": []}
    r["loaded"], r["loaded parts"] = memory(server.pid), parts(server.pid)
    load, done, began = Load(port, "--image-tokens" in more), threading.Event(), time.time()

    def watch():
        while not done.wait(1):
            try:
                now = memory(server.pid)
                if cuda:
                    now["gpu"] = gpu() - before
                r["rows"].append([round(time.time() - began), now])
            except OSError:
                return

    threading.Thread(target=watch, daemon=True).start()
    k, end = 0, began + 60 * minutes
    while (left := end - time.time()) > 1 and server.poll() is None:
        load.callers([1, 4, 16][k % 3], k, min(left, 40))
        k += 1
    r["ran"] = time.time() - began
    r["loaded peak"], r["load parts"] = memory(server.pid), parts(server.pid)
    # The floods can end a server, and this computer with it.
    r["count"], r["odd"] = load.count, load.odd[:20]
    json.dump(r, open(out, "w"))
    # One flood at a time, as several would fill this computer.
    with open(os.path.join(tempfile.gettempdir(), "frugl-serve-flood"), "w") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        for name in ["flood", "idle", "schemas"]:
            try:
                r[name] = getattr(load, name)()
                r["after " + name] = load.answers()
            except (OSError, http.client.HTTPException) as e:
                r["after " + name] = type(e).__name__
    done.set()
    r["alive"] = server.poll() is None
    if r["alive"]:
        r["end"], r["end parts"] = memory(server.pid), parts(server.pid)
    server.kill()
    r["count"], r["odd"] = load.count, load.odd[:20]
    json.dump(r, open(out + ".new", "w"))
    os.replace(out + ".new", out)


main()
