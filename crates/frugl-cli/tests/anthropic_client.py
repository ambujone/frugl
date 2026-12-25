"""Asks `frugl serve` through Anthropic's Python client, as an app does.

    python anthropic_client.py PORT chat|tools

`anthropic_client_talks_to_serve` in cli.rs runs it with a model of a few
thousand params that answers "ping" with "pong". `tools` needs the same model
with Qwen3's chat template, which writes tools.
"""

import json
import sys

import anthropic

client = anthropic.Anthropic(
    base_url=f"http://127.0.0.1:{sys.argv[1]}", api_key="none", max_retries=0
)
PING = [{"role": "user", "content": "ping"}]
WEATHER = {
    "name": "get_weather",
    "description": "Gives the weather of a city",
    "input_schema": {
        "type": "object",
        "properties": {
            "city": {"type": "string"},
            "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
        },
        "required": ["city", "unit"],
    },
}


def ask(messages=PING, **more):
    k = {"model": "any", "messages": messages, "max_tokens": 150, **more}
    return client.messages.create(**k)


def streamed(**more):
    k = {"model": "any", "messages": PING, "max_tokens": 150, **more}
    with client.messages.stream(**k) as stream:
        text = "".join(stream.text_stream)
        return text, stream.get_final_message()


def prompt(usage):
    return usage.input_tokens + usage.cache_read_input_tokens


def refused(want, **more):
    try:
        ask(**more)
    except anthropic.BadRequestError as e:
        assert e.body["type"] == "error", e.body
        assert e.body["error"]["type"] == "invalid_request_error", e.body
        assert want in e.body["error"]["message"], e.body
        return
    raise AssertionError(f"not refused: {more}")


def chat():
    r = ask()
    assert (r.type, r.role, r.id[:4]) == ("message", "assistant", "msg_"), r
    assert [b.text for b in r.content] == ["pong"], r
    assert (r.stop_reason, r.stop_sequence, r.usage.output_tokens) == ("end_turn", None, 4), r
    count = client.messages.count_tokens(model="any", messages=PING)
    assert count.input_tokens == prompt(r.usage), (count, r)

    text, last = streamed()
    assert text == last.content[0].text == "pong" and last.stop_reason == "end_turn", last
    assert prompt(last.usage) == prompt(r.usage) and last.usage.output_tokens == 4, last

    r = ask(stop_sequences=["x", "ng"])
    assert (r.content[0].text, r.stop_reason, r.stop_sequence) == ("po", "stop_sequence", "ng"), r
    assert ask(max_tokens=2).stop_reason == "max_tokens"
    # The forms of a system prompt and of a message.
    parts = [{"type": "text", "text": "ping", "cache_control": {"type": "ephemeral"}}]
    system = [{"type": "text", "text": "Be brief."}]
    a = ask(system="Be brief.")
    b = ask([{"role": "user", "content": parts}], system=system)
    assert prompt(a.usage) == prompt(b.usage), (a, b)

    schema = {
        "type": "object",
        "properties": {"age": {"type": "integer"}, "ok": {"type": "boolean"}},
        "required": ["age", "ok"],
        "additionalProperties": False,
    }
    r = ask(output_config={"format": {"type": "json_schema", "schema": schema}})
    a = json.loads(r.content[0].text)
    assert list(a) == ["age", "ok"] and type(a["age"]) is int and type(a["ok"]) is bool, a

    refused("`messages` is empty", messages=[])
    refused("not `document`", messages=[{"role": "user", "content": [
        {"type": "document", "source": {"type": "text", "media_type": "text/plain", "data": "a"}}]}])
    refused("does not write tools", tools=[WEATHER])
    refused("prompt is too long: ", messages=[{"role": "user", "content": "a" * 3000}])


def tools():
    one = {"type": "tool", "name": "get_weather"}
    for choice in ({"type": "any"}, one):
        r = ask(tools=[WEATHER], tool_choice=choice)
        call, = r.content
        assert (r.stop_reason, call.type, call.name) == ("tool_use", "tool_use", "get_weather"), r
        assert set(call.input) == {"city", "unit"}, call
        assert call.input["unit"] in ("celsius", "fahrenheit"), call
    text, last = streamed(tools=[WEATHER], tool_choice=one)
    call, = last.content
    assert (text, last.stop_reason, call.name) == ("", "tool_use", "get_weather"), last
    assert set(call.input) == {"city", "unit"}, call

    # The reply goes back with the result of its call, as the client gave it.
    result = {"type": "tool_result", "tool_use_id": r.content[0].id, "content": "4 degrees"}
    turn = [{"role": "assistant", "content": r.content}, {"role": "user", "content": [result]}]
    r = ask(PING + turn, tools=[WEATHER], tool_choice={"type": "none"}, max_tokens=5)
    assert r.stop_reason in ("end_turn", "max_tokens"), r
    refused("is not the `id` of a `tool_use`", messages=turn[1:], tools=[WEATHER])
    server = {"type": "web_search_20250305", "name": "web_search"}
    refused("is one of Anthropic's", tools=[server])


{"chat": chat, "tools": tools}[sys.argv[2]]()
