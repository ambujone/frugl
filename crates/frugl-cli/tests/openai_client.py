"""Asks `frugl serve` through OpenAI's Python client, as an app does.

    python openai_client.py PORT chat|tools

`openai_client_talks_to_serve` in cli.rs runs it with a model of a few
thousand params that answers "ping" with "pong". `tools` needs the same model
with Qwen3's chat template, which writes tools.
"""

import enum
import json
import sys
from typing import List, Literal, Optional

import openai
from pydantic import BaseModel

client = openai.OpenAI(
    base_url=f"http://127.0.0.1:{sys.argv[1]}/v1", api_key="none", max_retries=0
)
MODEL = client.models.list().data[0].id
PING = [{"role": "user", "content": "ping"}]


class Color(enum.Enum):
    red = "red"
    blue = "blue"


class City(BaseModel):
    name: str
    color: Color


class Trip(BaseModel):
    kind: Literal["trip"]
    days: Optional[int]
    home: City
    stops: List[City]


WEATHER = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Gives the weather of a city",
        "parameters": {
            "type": "object",
            "properties": {
                "city": {"type": "string"},
                "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
            },
            "required": ["city", "unit"],
        },
    },
}


def ask(messages=PING, **more):
    return client.chat.completions.create(
        **{"model": MODEL, "messages": messages, "max_tokens": 150, **more}
    )


def joined(stream):
    """The content, the tool calls and the reason of a stream."""
    content, calls, reason = "", {}, None
    for chunk in stream:
        for choice in chunk.choices:
            content += choice.delta.content or ""
            for c in choice.delta.tool_calls or []:
                call = calls.setdefault(c.index, {"id": "", "name": "", "arguments": ""})
                call["id"] += c.id or ""
                call["name"] += c.function.name or ""
                call["arguments"] += c.function.arguments or ""
            reason = choice.finish_reason or reason
    return content, list(calls.values()), reason


def is_weather(arguments):
    a = json.loads(arguments)
    assert set(a) == {"city", "unit"} and isinstance(a["city"], str), a
    assert a["unit"] in ("celsius", "fahrenheit"), a


def chat():
    assert client.models.retrieve(MODEL).id == MODEL
    try:
        client.models.retrieve("no/such")
        raise AssertionError("a model that is not there")
    except openai.NotFoundError as e:
        assert e.code == "model_not_found", e

    r = ask()
    assert r.object == "chat.completion" and r.model == MODEL, r
    assert r.choices[0].message.role == "assistant", r
    assert (r.choices[0].message.content, r.choices[0].finish_reason) == ("pong", "stop"), r
    assert r.usage.total_tokens == r.usage.prompt_tokens + r.usage.completion_tokens, r
    # The members that a client may send without a value or that frugl ignores.
    r = ask(
        tools=None, tool_choice=None, stop=None, response_format=None, user="u",
        presence_penalty=0, frequency_penalty=0, store=False, extra_body={"top_k": 5},
    )
    assert r.choices[0].message.content == "pong", r
    # The roles and forms of a message.
    system = {"role": "system", "content": "Be brief."}
    developer = {"role": "developer", "content": "Be brief."}
    parts = [{"role": "user", "content": [{"type": "text", "text": "ping"}]}]
    assert ask([system] + parts).usage.prompt_tokens == ask([developer] + PING).usage.prompt_tokens

    assert joined(ask(stream=True)) == ("pong", [], "stop")
    last = list(ask(stream=True, stream_options={"include_usage": True}))[-1]
    assert last.choices == [] and last.usage.completion_tokens == 4, last
    with client.chat.completions.stream(model=MODEL, messages=PING) as events:
        text = "".join(e.delta for e in events if e.type == "content.delta")
        assert text == events.get_final_completion().choices[0].message.content == "pong"

    r = ask(logprobs=True, top_logprobs=2)
    tokens = r.choices[0].logprobs.content
    assert [t.token for t in tokens] == list("pong"), r
    assert all(len(t.top_logprobs) == 2 and t.logprob <= 0 for t in tokens), r

    schema = {
        "type": "object",
        "properties": {"age": {"type": "integer"}, "ok": {"type": "boolean"}},
        "required": ["age", "ok"],
        "additionalProperties": False,
    }
    form = {"type": "json_schema", "json_schema": {"name": "a", "strict": True, "schema": schema}}
    streamed = joined(ask(response_format=form, stream=True))
    for text in (ask(response_format=form).choices[0].message.content, streamed[0]):
        a = json.loads(text)
        assert list(a) == ["age", "ok"] and type(a["age"]) is int and type(a["ok"]) is bool, a
    r = ask(response_format={"type": "json_object"})
    assert isinstance(json.loads(r.choices[0].message.content), dict), r

    # The client writes the schema of a class, and reads the reply as one.
    k = dict(model=MODEL, messages=PING, max_tokens=250, response_format=Trip)
    trip = client.chat.completions.parse(**k).choices[0].message.parsed
    assert isinstance(trip, Trip) and trip.kind == "trip", trip
    with client.chat.completions.stream(**k) as events:
        assert isinstance(events.get_final_completion().choices[0].message.parsed, Trip)

    try:
        ask([])
        raise AssertionError("no messages")
    except openai.BadRequestError as e:
        assert e.param == "messages" and "`messages` is empty" in e.message, e
    form["json_schema"]["schema"] = {"type": "integer", "multipleOf": 3}
    try:
        ask(response_format=form)
        raise AssertionError("a rule that frugl does not know")
    except openai.BadRequestError as e:
        assert e.param == "response_format" and "multipleOf" in e.message, e


def tools():
    one = {"type": "function", "function": {"name": "get_weather"}}
    for choice in ("required", one):
        r = ask(tools=[WEATHER], tool_choice=choice)
        call, = r.choices[0].message.tool_calls
        assert r.choices[0].finish_reason == "tool_calls" and call.type == "function", r
        assert call.function.name == "get_weather" and call.id, r
        is_weather(call.function.arguments)
    content, (streamed,), reason = joined(ask(tools=[WEATHER], tool_choice=one, stream=True))
    assert (content, reason) == ("", "tool_calls") and streamed["id"], streamed
    assert streamed["name"] == "get_weather", streamed
    is_weather(streamed["arguments"])

    # The reply goes back with the result of its call, as an object of the
    # client or as a dict with all its members.
    message = r.choices[0].message
    result = {"role": "tool", "tool_call_id": call.id, "content": "4 degrees"}
    for m in (message, message.model_dump()):
        r = ask(PING + [m, result], tools=[WEATHER], tool_choice="none", max_tokens=5)
        assert r.choices[0].message.tool_calls is None, r
        assert r.choices[0].finish_reason in ("stop", "length"), r

    # The tool of a class, whose schema is strict.
    k = dict(model=MODEL, messages=PING, max_tokens=300, tool_choice="required")
    k["tools"] = [openai.pydantic_function_tool(Trip)]
    call, = client.chat.completions.parse(**k).choices[0].message.tool_calls
    assert isinstance(call.function.parsed_arguments, Trip), call


{"chat": chat, "tools": tools}[sys.argv[2]]()
