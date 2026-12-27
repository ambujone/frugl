"""Runs coding agents and SDKs through a task of ten tool calls on `frugl serve`.

    run.py CLIENTS OUT [--runs N] [--only NAME,...] [--template qwen3_5|qwen3|dory2]

CLIENTS holds the clients: `node_modules` with the packages of README.md and
`python`, a virtual environment with those for Python. The model is a script, so
a run takes seconds and what is judged is the protocol: `serves_a_script` in
crates/frugl-cli is the server of `frugl serve` with that model in it. The agents
start with the lines of docs/coding-agents.md. OUT gets each request and reply.

A run passes if the client ends without an error, each reply has its end, its
stop reason and its token counts, ten calls arrive, each fits the schema of its
tool by the package `jsonschema`, and the files of the task are right.
"""
import argparse
import glob
import http.client
import http.server
import itertools
import json
import os
import re
import signal
import socket
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import jsonschema

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
TEXT = 'Line "one"\n\tümlaut – 日本 {"a": [1, {"b": null}], \\n}\nlast'

# What follows the line of docs/coding-agents.md, so that an agent works alone.
AGENTS = {
    "claude": ("Claude Code", '-p --allowedTools "Read,Bash,Edit,Write,Glob,Grep" --'),
    "codex": ("Codex", "exec --skip-git-repo-check --dangerously-bypass-approvals-and-sandbox"),
    "opencode": ("OpenCode", "run --auto"),
    "pi": ("pi", "-p"),
    "qwen": ("Qwen Code", "--approval-mode yolo -p"),
    "crush": ("Crush", "run"),
    "cn": ("Continue", "--auto -p"),
    "mini": ("mini-swe-agent", "-y --exit-immediately -t"),
}
SDKS = (
    "openai-chat openai-chat-stream openai-responses openai-responses-stream anthropic "
    "anthropic-stream agents langgraph pydantic-ai smolagents js-openai js-anthropic js-ai js-agents"
).split()


def tools(client):
    """How `client` names its tools: read, write, edit, shell and one more."""
    sh = {"codex": ("exec_command", "cmd"), "mini": ("bash", "command")}.get(client)
    if sh:
        run = lambda c: (sh[0], {sh[1]: c})
        write = lambda p, t: run(f"cat > '{p}' <<'EOF'\n{t}\nEOF\ntruncate -s -1 '{p}'")
        more = ("goals__get_goal", {}) if client == "codex" else run("ls")
        return lambda p: run(f"cat '{p}'"), write, lambda p, a, b: run(f"sed -i 's/{a}/{b}/' '{p}'"), run, more
    todo = {"content": 'a "b"', "status": "pending"}
    names = {
        "claude": ("Read", "Write", "Edit", "Bash", "file_path", ("old_string", "new_string"), {}),
        "opencode": ("read", "write", "edit", "bash", "filePath", ("oldString", "newString"), {}),
        "qwen": ("read_file", "write_file", "edit", "run_shell_command", "file_path", ("old_string", "new_string"), {"is_background": False}),
        "crush": ("view", "write", "edit", "bash", "file_path", ("old_string", "new_string"), {"description": "x"}),
        "pi": ("read", "write", "edit", "bash", "path", ("oldText", "newText"), {}),
        "cn": ("Read", "Write", "Edit", "Bash", "filepath", ("old_string", "new_string"), {}),
    }
    more = {
        "claude": ("Grep", {"pattern": "def ", "output_mode": "content", "-n": True, "head_limit": 3}),
        "opencode": ("todowrite", {"todos": [{**todo, "priority": "high"}, {**todo, "priority": "low"}]}),
        "qwen": ("glob", {"pattern": "**/*.py"}),
        "crush": ("todos", {"todos": [{"active_form": "Doing a", **todo}]}),
        "pi": ("bash", {"command": "echo nested", "timeout": 5}),
        "cn": ("List", {"dirpath": "."}),
    }
    read, write, edit, shell, path, (old, new), rest = names[client]

    def change(p, a, b):
        if client == "pi":
            return edit, {path: p, "edits": [{old: a, new: b}]}
        args = {"file_path" if client == "cn" else path: p, old: a, new: b}
        # Arguments come in the order of the schema.
        return edit, {k: args[k] for k in ([path, new, old] if client == "crush" else args)}

    def whole(p, t):
        args = {path: p, "content": t}
        return write, dict(reversed(args.items())) if client in ("crush", "opencode") else args

    return (
        lambda p: (read, {path: p}),
        whole,
        change,
        lambda c: (shell, {"command": c, **rest}),
        more[client],
    )


def script(client, work, template):
    """The replies of the model: the nth follows the results of n calls."""

    def call(name, args, bare=False):
        if template == "qwen3":
            return "<tool_call>\n" + json.dumps({"name": name, "arguments": args}, ensure_ascii=False) + "\n</tool_call>"

        def value(v):
            if isinstance(v, str) or template == "dory2" and isinstance(v, bool):
                return str(v)
            return json.dumps(v, ensure_ascii=False)

        args = "".join(f"<parameter={k}>\n{value(v)}\n</parameter>\n" for k, v in args.items())
        # Some models leave the first tag out.
        return ("" if bare else "<tool_call>\n") + f"<function={name}>\n{args}</function>\n</tool_call>"

    gap = "\n\n" if template == "qwen3_5" else "\n"
    if client in AGENTS:
        read, write, edit, run, more = tools(client)
        file = f"{work}/a b.txt"
        replies = {
            0: "I read it first." + gap + call(*read(f"{work}/README.md")),
            1: call(*write(file, TEXT)),
            2: "\n".join([call(*read(file)), call(*read(f"{work}/till.py"))]),
            4: call(*edit(file, "last", "end")),
            5: "\n".join(call(*run(f"echo {i} >> log.txt")) for i in (1, 2, 3)),
            8: call(*more, bare=True),
            9: call(*run("wc -l < log.txt")),
            10: "All done.",
        }
        if client == "mini":
            replies[10] = call(*run("echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"))
    else:
        name = {"openai": "note-it.v2", "anthropic": "note-it-v2"}.get(client.split("-")[0], "note_it")
        add = lambda i, bare=False: call("adds" if client == "smolagents" else "add", {"a": i, "b": -1}, bare)
        note = lambda t: call(name, {"text": t, "tags": ["x", 'y "z"'], "where": {"file": "a b.txt", "line": 7}})
        replies = {
            0: "First I add." + gap + add(0),
            1: note(TEXT),
            2: "\n".join([add(2), add(3)]),
            4: "\n".join([add(4), add(5), note("n")]),
            7: add(7, bare=True),
            8: note("ü"),
            9: add(9),
            10: "All done.",
        }
        if client == "smolagents":
            replies = {i: add(i) for i in range(10)}
            replies[1] = note(TEXT)
            replies[10] = call("final_answer", {"answer": "All done."})
    return [replies.get(i, "OUT OF STEP") for i in range(11)]


def line(client, port):
    """The line of `client` in the docs, for the server at `port`."""
    page = open(f"{REPO}/docs/coding-agents.md").read()
    if client in AGENTS:
        found = re.search(rf"^## {re.escape(AGENTS[client][0])}\n\n```\n(.*)\n```$", page, re.M)[1]
    else:
        kind = "ANTHROPIC" if "anthropic" in client else "OPENAI"
        found = re.search(rf"^{kind}_BASE_URL=.* python app.py$", page, re.M)[0]
    return found.replace(":8080", f":{port}")


def record(listen, target, out):
    """Passes requests on from the port `listen` to `target` and keeps them."""
    count = itertools.count()
    os.makedirs(out)

    class Handler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args):
            pass

        def pass_on(self):
            n = next(count)
            body = self.body()
            skip = ("host", "connection", "transfer-encoding", "content-length", "accept-encoding")
            headers = {k: v for k, v in self.headers.items() if k.lower() not in skip}
            conn = http.client.HTTPConnection("127.0.0.1", target, timeout=900)
            conn.request(self.command, self.path, body, {**headers, "Host": f"127.0.0.1:{target}"})
            r = conn.getresponse()
            self.send_response(r.status)
            for k, v in r.getheaders():
                if k.lower() not in ("connection", "content-length", "transfer-encoding"):
                    self.send_header(k, v)
            self.send_header("Connection", "close")
            self.end_headers()
            reply, cut = b"", False
            while part := r.read1(65536):
                reply += part
                try:
                    self.wfile.write(part)
                    self.wfile.flush()
                except OSError:
                    cut = True
                    break
            self.close_connection = True
            conn.close()
            kept = {"method": self.command, "path": self.path, "body": body.decode(), "status": r.status, "reply": reply.decode("utf8", "replace"), "cut": cut}
            with open(f"{out}/{n:03}.json", "w") as f:
                json.dump(kept, f)

        def body(self):
            if self.headers.get("transfer-encoding", "").lower() != "chunked":
                return self.rfile.read(int(self.headers.get("content-length") or 0))
            body = b""
            while size := int(self.rfile.readline().split(b";")[0], 16):
                body += self.rfile.read(size)
                self.rfile.readline()
            self.rfile.readline()
            return body

        do_GET = do_POST = do_HEAD = do_DELETE = pass_on

    server = http.server.ThreadingHTTPServer(("127.0.0.1", listen), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


def schemas(body):
    """The schema of each tool of a request by its namespace and name."""
    found = {}
    for t in body.get("tools", []):
        inner = [(x, t["name"]) for x in t["tools"]] if t.get("type") == "namespace" else [(t, None)]
        for x, space in inner:
            f = x.get("function", x)
            if "name" in f:
                found[space, f["name"]] = f.get("parameters") or f.get("input_schema") or {}
    return found


def read_reply(r):
    """The tool calls of a recorded reply and its faults, read without an SDK."""
    body, path = json.loads(r["body"]), r["path"].split("?")[0]
    if not body.get("stream"):
        v = json.loads(r["reply"])
        if path.endswith("completions"):
            calls = v["choices"][0]["message"].get("tool_calls") or []
            return [(None, c["function"]["name"], c["function"]["arguments"]) for c in calls], []
        if path.endswith("responses"):
            return [(c.get("namespace"), c["name"], c["arguments"]) for c in v["output"] if c["type"] == "function_call"], []
        return [(None, c["name"], json.dumps(c["input"])) for c in v["content"] if c["type"] == "tool_use"], []
    data = [l[6:] for l in r["reply"].splitlines() if l.startswith("data: ")]
    events, faults = [json.loads(d) for d in data if d != "[DONE]"], []
    if path.endswith("completions"):
        choices = [c for e in events for c in e.get("choices", [])]
        calls = [(None, c["function"]["name"], c["function"]["arguments"]) for x in choices for c in x["delta"].get("tool_calls", [])]
        ends = [c["finish_reason"] for c in choices if c.get("finish_reason")]
        if data[-1] != "[DONE]" or ends != ["tool_calls" if calls else "stop"]:
            faults.append(f"it ends with {ends} and {data[-1][:80]}")
        if (body.get("stream_options") or {}).get("include_usage") and not any(e.get("usage") for e in events):
            faults.append("no usage")
        text = "".join(x["delta"].get("content") or "" for x in choices)
    elif path.endswith("responses"):
        done = [e["item"] for e in events if e["type"] == "response.output_item.done"]
        calls = [(i.get("namespace"), i["name"], i["arguments"]) for i in done if i["type"] == "function_call"]
        if events[-1]["type"] != "response.completed" or not events[-1]["response"]["usage"]["total_tokens"]:
            faults.append(f"it ends with {data[-1][:80]}")
        text = "".join(e["delta"] for e in events if e["type"] == "response.output_text.delta")
    else:
        parts = [(e["index"], e["delta"]) for e in events if e["type"] == "content_block_delta"]
        blocks = [(e["index"], e["content_block"]) for e in events if e["type"] == "content_block_start"]
        calls = [(None, b["name"], "".join(d["partial_json"] for k, d in parts if k == i)) for i, b in blocks if b["type"] == "tool_use"]
        ends = [e for e in events if e["type"] == "message_delta"]
        if events[-1]["type"] != "message_stop" or [e["delta"]["stop_reason"] for e in ends] != ["tool_use" if calls else "end_turn"]:
            faults.append(f"it ends with {data[-2:]}")
        if not ends or not ends[0]["usage"]["output_tokens"]:
            faults.append("no usage")
        text = "".join(d.get("text", "") for _, d in parts)
    if "<function=" in text or "tool_call>" in text:
        faults.append("a call came as text")
    return calls, faults


def protocol(out):
    """How many calls the replies of a run have, and their faults."""
    faults, count = [], 0
    for file in sorted(glob.glob(f"{out}/requests/*.json")):
        r = json.load(open(file))
        if r["status"] != 200 or r["cut"]:
            faults.append(f"{os.path.basename(file)}: {r['status']}, cut {r['cut']}: {r['reply'][:300]}")
            continue
        if r["method"] != "POST" or r["path"].split("?")[0].endswith("count_tokens"):
            continue
        calls, bad = read_reply(r)
        faults += bad
        known = schemas(json.loads(r["body"]))
        for space, name, args in calls:
            # Qwen Code asks for its next suggestion with this one.
            count += name != "respond_in_schema"
            try:
                jsonschema.validate(json.loads(args), known[space, name])
            except (KeyError, ValueError, jsonschema.ValidationError) as e:
                faults.append(f"{name}: {str(e)[:200]}")
    return count, faults


def judge(client, out, code):
    """The faults of a run that ended with `code`."""
    said = open(f"{out}/said.txt").read()
    count, faults = protocol(out)
    faults = ([] if code == 0 else [f"exit {code}"]) + faults
    if count != 10 + (client in ("mini", "smolagents")):
        faults.append(f"{count} calls")
    if client in AGENTS:
        read = lambda name: open(f"{out}/work/{name}").read() if os.path.exists(f"{out}/work/{name}") else ""
        if read("a b.txt") != TEXT[:-4] + "end" or sorted(read("log.txt").split()) != ["1", "2", "3"]:
            faults.append("the files are wrong")
        if client != "mini" and "All done." not in said:
            faults.append("no last words")
    elif code == 0:
        got = json.loads(said.strip().splitlines()[-1])
        notes = [x for x in got["log"] if x[0] == "note"]
        if len(got["log"]) != 10 or got["text"] != "All done." or notes[0][1] != TEXT or notes[0][3] != {"file": "a b.txt", "line": 7}:
            faults.append(f"it heard {got}")
    return faults


def cache(out):
    """The tokens of each prompt, those from the cache and those new."""
    return [tuple(map(int, m)) for m in re.findall(r"^request.*?: (\d+) prompt tokens, (\d+) in the cache, read (\d+) new", open(f"{out}/serve.txt").read(), re.M)]


def keep(client, out, folder):
    """Writes the requests of a run for the test `replays_the_agents`: the words
    that the makers of the client wrote are left out, its schemas are not. A
    field that is as in the request before is left out too."""
    home = os.path.abspath(out)

    def short(v, inside=()):
        if isinstance(v, dict):
            drop = "tools" in inside and inside[-1] != "properties"
            return {k: "" if drop and k == "description" else short(x, (*inside, k)) for k, x in v.items() if not (drop and k in ("title", "examples") and not isinstance(x, dict))}
        if isinstance(v, list):
            return [short(x, inside) for x in v]
        if not isinstance(v, str):
            return v
        v = v.replace(home, "/home/me")
        if inside[0] in ("metadata", "client_metadata", "prompt_cache_key"):
            return "id"
        mine = "tools" in inside and len(v) < 200 or "arguments" in inside or "input" in inside[1:] or len(v) < 100
        return v if mine or v.startswith("x-anthropic-billing-header") else f"({len(v)} characters)"

    asked, before = [], {}
    for file in sorted(glob.glob(f"{out}/requests/*.json")):
        r = json.load(open(file))
        if r["method"] != "POST" or r["path"].split("?")[0].endswith("count_tokens"):
            continue
        body = {k: short(v, (k,)) for k, v in json.loads(r["body"]).items()}
        said = "input" if "input" in body else "messages"
        old, new = before.get(said, []), body[said]
        held = sum(1 for _ in itertools.takewhile(lambda p: p[0] == p[1], zip(old, new)))
        change = {k: v for k, v in body.items() if k != said and before.get(k) != v}
        gone = [k for k in before if k not in body]
        asked.append({"path": r["path"], "change": change, "gone": gone, "held": held, said: new[held:]})
        before = body
    replies = json.loads(open(f"{out}/script.json").read().replace(home, "/home/me"))
    os.makedirs(folder, exist_ok=True)
    with open(f"{folder}/{client}.json", "w") as f:
        f.write(json.dumps({"replies": replies, "requests": asked}, ensure_ascii=False, separators=(",", ":")) + "\n")


def wait(port):
    for _ in range(300):
        with socket.socket() as s:
            if s.connect_ex(("127.0.0.1", port)) == 0:
                return
        time.sleep(0.1)
    raise SystemExit("the server did not start")


def clean(clients, home):
    """An environment with a home of its own and nothing of the caller's agents."""
    drop = re.compile(r"(?i).*_proxy$|(CLAUDE|ANTHROPIC|OPENAI|CODEX).*")
    os.makedirs(home, exist_ok=True)
    env = {k: v for k, v in os.environ.items() if not drop.match(k)}
    return {**env, "HOME": home, "PATH": f"{clients}/python/bin:{clients}/node_modules/.bin:{env['PATH']}"}


def run(client, out, args, port):
    out = os.path.abspath(out)
    work = f"{out}/work"
    os.makedirs(work)
    with open(f"{out}/script.json", "w") as f:
        json.dump(script(client, work, args.template), f, ensure_ascii=False)
    env = {"FRUGL_SCRIPT": f"{out}/script.json", "FRUGL_PORT": str(port), "FRUGL_TEMPLATE": args.template, "FRUGL_CONTEXT": "32768", "FRUGL_TOKENIZER": args.tokenizer}
    server = subprocess.Popen([args.server, "serves_a_script", "--ignored", "--nocapture"], env={**os.environ, **env}, stdout=open(f"{out}/serve.txt", "w"), stderr=subprocess.STDOUT)
    env = clean(args.clients, f"{out}/home")
    proxy = None
    try:
        wait(port)
        proxy = record(port + 1, port, f"{out}/requests")
        if client in AGENTS:
            with open(f"{work}/README.md", "w") as f:
                f.write("# Till\n\nTill adds up the receipts of a shop.\n")
            with open(f"{work}/till.py", "w") as f:
                f.write("def total(rows):\n    return sum(rows)\n")
            subprocess.run("git init -q && git add -A && git -c user.name=a -c user.email=a@b commit -qm one", shell=True, cwd=work, env=env, check=True)
            command = f'{line(client, port + 1)} {AGENTS[client][1]} "Do the task."'
        else:
            start = f"node '{HERE}/sdk.mjs' {client} '{args.clients}'" if client.startswith("js-") else f"python '{HERE}/sdk.py' {client}"
            command = line(client, port + 1).replace("python app.py", start)
        with open(f"{out}/said.txt", "w") as said:
            agent = subprocess.Popen(["bash", "-c", command], stdout=said, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, env=env, cwd=work, start_new_session=True)
        try:
            code = agent.wait(timeout=180)
        except subprocess.TimeoutExpired:
            code = "never"
        try:
            os.killpg(agent.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    finally:
        server.kill()
        server.wait()
        if proxy:
            proxy.shutdown()
            proxy.server_close()
    return judge(client, out, code), cache(out)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("clients")
    p.add_argument("out")
    p.add_argument("--runs", type=int, default=1)
    p.add_argument("--only", default=",".join([*AGENTS, *SDKS]))
    p.add_argument("--template", default="qwen3_5", choices=["qwen3_5", "qwen3", "dory2"])
    p.add_argument("--tokenizer", required=True, help="the tokenizer.json of a Qwen model")
    p.add_argument("--at-once", type=int, default=4)
    p.add_argument("--port", type=int, default=9100)
    p.add_argument("--keep", help="the folder for the requests of the first run of each client")
    args = p.parse_args()
    args.clients = os.path.abspath(args.clients)
    built = subprocess.run("cargo test -q -p frugl-cli --bin frugl --no-run --message-format=json".split(), cwd=REPO, capture_output=True, text=True, check=True)
    args.server = [e for e in map(json.loads, built.stdout.splitlines()) if e.get("executable") and e["target"]["name"] == "frugl"][-1]["executable"]
    names = args.only.split(",")
    jobs = [(c, f"{args.out}/{c}-{i}", args, args.port + 2 * k) for k, (i, c) in enumerate(itertools.product(range(args.runs), names))]
    with ThreadPoolExecutor(args.at_once) as pool:
        results = list(zip(jobs, pool.map(lambda job: run(*job), jobs)))
    missed = 0
    for name in names:
        faults = [f for (c, *_), (f, _) in results if c == name]
        good = sum(not f for f in faults)
        # An agent may leave out what it said before, which changes the prompt.
        prompts = next(p for (c, *_), (_, p) in results if c == name)
        print(f"{name:24} {good} of {len(faults)}   tokens of each prompt/read: {' '.join(f'{a}/{n}' for a, _, n in prompts)}", *[f for f in faults if f][:1])
        missed += len(faults) - good
        if args.keep and not faults[0]:
            keep(name, f"{args.out}/{name}-0", args.keep)
    sys.exit(missed > 0)


if __name__ == "__main__":
    main()
