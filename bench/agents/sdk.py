"""The task of ten tool calls with one SDK or framework: sdk.py CLIENT.

The address of the server comes from the environment, as in
docs/coding-agents.md. It prints the calls that arrived and the last text."""
import asyncio
import json
import os
import sys

client, log, ASK = sys.argv[1], [], "Do the task."
SCHEMAS = {
    "add": {"type": "object", "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}}, "required": ["a", "b"]},
    "note-it.v2": {
        "type": "object",
        "properties": {
            "text": {"type": "string"},
            "tags": {"type": "array", "items": {"type": "string"}},
            "where": {
                "type": "object",
                "properties": {"file": {"type": "string"}, "line": {"type": ["integer", "null"]}},
                "required": ["file"],
            },
        },
        "required": ["text"],
    },
}


def add(a: int, b: int) -> int:
    "Adds two numbers"
    log.append(("add", a, b))
    return a + b


def note(text, tags=None, where=None):
    log.append(("note", text, tags, where))
    return "noted"


def run(name, args):
    return str(add(**args) if name == "add" else note(**args))


def chat(stream):
    import openai

    k = openai.OpenAI(max_retries=0)
    tools = [{"type": "function", "function": {"name": n, "description": n, "parameters": p}} for n, p in SCHEMAS.items()]
    messages = [{"role": "user", "content": ASK}]
    while True:
        ask = {"model": "any", "messages": messages, "tools": tools}
        if stream:
            with k.chat.completions.stream(**ask, stream_options={"include_usage": True}) as s:
                r = s.get_final_completion()
        else:
            r = k.chat.completions.create(**ask)
        assert r.usage.total_tokens == r.usage.prompt_tokens + r.usage.completion_tokens > 0
        reply = r.choices[0]
        calls = reply.message.tool_calls or []
        assert reply.finish_reason == ("tool_calls" if calls else "stop")
        if not calls:
            return reply.message.content
        messages.append(reply.message.model_dump(exclude_none=True, include={"role", "content", "tool_calls"}))
        messages += [{"role": "tool", "tool_call_id": t.id, "content": run(t.function.name, json.loads(t.function.arguments))} for t in calls]


def responses(stream):
    import openai

    k = openai.OpenAI(max_retries=0)
    tools = [{"type": "function", "name": n, "description": n, "parameters": p, "strict": False} for n, p in SCHEMAS.items()]
    items = [{"role": "user", "content": ASK}]
    while True:
        ask = {"model": "any", "input": items, "tools": tools}
        if stream:
            with k.responses.stream(**ask) as s:
                numbers = [e.sequence_number for e in s if e.type != "keepalive"]
                r = s.get_final_response()
            assert numbers == list(range(len(numbers))), numbers
        else:
            r = k.responses.create(**ask, store=False)
        assert r.status == "completed" and r.usage.total_tokens > 0
        calls = [o for o in r.output if o.type == "function_call"]
        if not calls:
            return r.output_text
        items += [o.model_dump(exclude_none=True) for o in r.output]
        items += [{"type": "function_call_output", "call_id": t.call_id, "output": run(t.name, json.loads(t.arguments))} for t in calls]


def messages(stream):
    import anthropic

    k = anthropic.Anthropic(max_retries=0)
    # Anthropic's names have no dots.
    tools = [{"name": n.replace(".", "-"), "description": n, "input_schema": p} for n, p in SCHEMAS.items()]
    talk = [{"role": "user", "content": ASK}]
    while True:
        ask = {"model": "any", "max_tokens": 2000, "messages": talk, "tools": tools}
        if stream:
            with k.messages.stream(**ask) as s:
                r = s.get_final_message()
        else:
            r = k.messages.create(**ask)
        assert r.usage.output_tokens > 0
        calls = [o for o in r.content if o.type == "tool_use"]
        assert r.stop_reason == ("tool_use" if calls else "end_turn")
        if not calls:
            return r.content[0].text
        talk.append({"role": "assistant", "content": r.content})
        talk.append({"role": "user", "content": [{"type": "tool_result", "tool_use_id": t.id, "content": run(t.name, t.input)} for t in calls]})


def framework():
    from pydantic import BaseModel

    class Where(BaseModel):
        file: str
        line: int | None = None

    def note_it(text: str, tags: list[str] = [], where: Where | None = None) -> str:
        "Notes a text"
        return note(text, tags, where and where.model_dump())

    if client == "agents":
        import agents

        a = agents.Agent(name="a", instructions="Work.", model="any", tools=[agents.function_tool(add), agents.function_tool(note_it)])

        async def go():
            r = agents.Runner.run_streamed(a, ASK, max_turns=20)
            async for _ in r.stream_events():
                pass
            return r.final_output

        return asyncio.run(go())
    if client == "langgraph":
        from langchain_openai import ChatOpenAI
        from langgraph.prebuilt import create_react_agent

        g = create_react_agent(ChatOpenAI(model="any"), [add, note_it])
        steps = g.stream({"messages": [("user", ASK)]}, {"recursion_limit": 50}, stream_mode="values")
        return list(steps)[-1]["messages"][-1].content
    if client == "pydantic-ai":
        from pydantic_ai import Agent

        return Agent("openai-chat:any", tools=[add, note_it]).run_sync(ASK).output
    from smolagents import OpenAIServerModel, ToolCallingAgent, tool

    def note_s(text: str, tags: list[str], where: dict) -> str:
        """Notes a text
        Args:
            text: the text
            tags: the tags
            where: the place"""
        return note(text, tags, where)

    def adds(a: int, b: int) -> int:
        """Adds
        Args:
            a: one
            b: two"""
        return add(a, b)

    note_s.__name__ = "note_it"
    model = OpenAIServerModel("any", api_base=os.environ["OPENAI_BASE_URL"], api_key="none")
    return str(ToolCallingAgent(tools=[tool(adds), tool(note_s)], model=model, max_steps=20).run(ASK))


api = {"openai-chat": chat, "openai-responses": responses, "anthropic": messages}.get(client.removesuffix("-stream"))
text = api(client.endswith("-stream")) if api else framework()
print(json.dumps({"log": log, "text": text}))
