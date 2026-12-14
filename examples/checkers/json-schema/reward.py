# Scores structured extraction: a reply must be JSON that matches its
# line's "schema". If the line also has "expected", the reward is the
# fraction of those fields the reply got right, else it is 1. A reply that
# is not valid JSON or breaks the schema scores 0. frugl sends one JSON
# line for each group of replies, {"task": LINE, "replies": [...]}, and
# reads one line back, {"rewards": [...]}. LINE is the prompt's line of
# the JSONL file.
#
# The schema check is a small part of JSON Schema: type, properties,
# required, additionalProperties: false, items and enum.
import json
import re
import sys

TYPES = {
    "object": lambda v: isinstance(v, dict),
    "array": lambda v: isinstance(v, list),
    "string": lambda v: isinstance(v, str),
    "integer": lambda v: isinstance(v, int) and not isinstance(v, bool),
    "number": lambda v: isinstance(v, (int, float)) and not isinstance(v, bool),
    "boolean": lambda v: isinstance(v, bool),
    "null": lambda v: v is None,
}


def matches(value, schema):
    if "type" in schema and not TYPES[schema["type"]](value):
        return False
    if "enum" in schema and not any(same(value, e) for e in schema["enum"]):
        return False
    if isinstance(value, dict):
        props = schema.get("properties", {})
        if any(key not in value for key in schema.get("required", [])):
            return False
        if schema.get("additionalProperties") is False and any(key not in props for key in value):
            return False
        return all(matches(value[key], s) for key, s in props.items() if key in value)
    if isinstance(value, list) and "items" in schema:
        return all(matches(v, schema["items"]) for v in value)
    return True


def same(a, b):
    # Like ==, but true is not 1. 1250 and 1250.0 are the same number.
    number = (int, float)
    if isinstance(a, number) and isinstance(b, number) and not isinstance(a, bool) and not isinstance(b, bool):
        return a == b
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(map(same, a, b))
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(same(a[key], b[key]) for key in a)
    return type(a) is type(b) and a == b


def score(reply, task):
    # A fenced block if there is one, else the whole reply.
    block = re.search(r"```(?:json)?[ \t]*\n(.*?)```", reply, re.S)
    try:
        value = json.loads(block.group(1) if block else reply)
    except ValueError:
        return 0.0
    if not matches(value, task["schema"]):
        return 0.0
    expected = task.get("expected")
    if not expected:
        return 1.0
    if not isinstance(value, dict):
        return 0.0
    return sum(same(value.get(key), v) for key, v in expected.items()) / len(expected)


for line in sys.stdin:
    request = json.loads(line)
    rewards = [score(reply, request["task"]) for reply in request["replies"]]
    print(json.dumps({"rewards": rewards}), flush=True)
