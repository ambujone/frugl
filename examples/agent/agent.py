"""Answers a question about shop.db. The question comes on stdin and the
answer goes to stdout. It talks to any server with OpenAI's chat API."""
import json
import os
import sqlite3
import sys
import urllib.error
import urllib.request
from pathlib import Path

URL = os.environ.get("OPENAI_BASE_URL", "http://127.0.0.1:8080/v1")
KEY = os.environ.get("OPENAI_API_KEY", "none")
SYSTEM = """Answer questions about a shop. Its SQLite tables:
products(name, category, price, stock)
orders(customer, product, quantity, city)
Look it up with sql, then answer in one short sentence."""
TOOLS = [{"type": "function", "function": {
    "name": "sql",
    "description": "Run a SQLite query",
    "parameters": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]},
}}]


def chat(messages):
    body = {"model": "local", "messages": messages, "tools": TOOLS, "temperature": 0, "max_tokens": 96}
    request = urllib.request.Request(
        URL + "/chat/completions", json.dumps(body).encode(),
        {"Content-Type": "application/json", "Authorization": "Bearer " + KEY})
    try:
        with urllib.request.urlopen(request, timeout=3600) as r:
            return json.load(r)["choices"][0]["message"]
    except urllib.error.HTTPError as e:
        why = e.read().decode(errors="replace")
        try:
            why = json.loads(why)["error"]["message"]
        except (ValueError, KeyError, TypeError):
            pass
        sys.exit(f"the server refused the request ({e.code}): {why}")


def sql(query):
    db = sqlite3.connect(f"file:{Path(__file__).with_name('shop.db')}?mode=ro", uri=True)
    try:
        rows = db.execute(query).fetchmany(6)
    except (sqlite3.Error, sqlite3.Warning) as e:
        return f"error: {e}"
    finally:
        db.close()
    return "\n".join(", ".join(map(str, r)) for r in rows) or "no rows"


messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": sys.stdin.read().strip()}]
for _ in range(4):
    reply = chat(messages)
    messages.append(reply)
    if not reply.get("tool_calls"):
        print(reply["content"])
        break
    for call in reply["tool_calls"]:
        try:
            result = sql(str(json.loads(call["function"]["arguments"])["query"]))
        except (ValueError, KeyError, TypeError) as e:
            result = f"error: {e!r}"
        messages.append({"role": "tool", "tool_call_id": call["id"], "content": result})
