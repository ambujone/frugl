# Use your own LLM in your app

**A million receipts cost about $9,000 with Claude Opus. Your own LLM sends no bill for a call.** You
change one address and your app talks to an AI that you own, on your computer. Start the model that you
trained:

```
frugl serve my-ai
```

No model yet? This one starts right away:

```
frugl serve microsoft/Sico-GUI-0.8B
```

It answers at `http://127.0.0.1:8080/v1` until you press Ctrl-C. Leave it open and run your app in a second
terminal. If another program has port 8080, add `--port 8081` and write 8081 in the address. Add `--memory 6GB` to
plan for that much memory. It then picks how much text it reads and how many people it answers at once.

## Your app uses the OpenAI package

It needs no change. Start your app like this:

```
OPENAI_BASE_URL=http://127.0.0.1:8080/v1 OPENAI_API_KEY=none python app.py
```

Or write the address in the code. `pip install openai` gets the package:

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="none")
r = client.chat.completions.create(
    model="my-ai",
    messages=[{"role": "user", "content": "Where should I go on holiday?"}],
    temperature=0,
)
print(r.choices[0].message.content)
```

If the folder that `frugl new` wrote has a `system.txt`, send its text as the `system` message. The
model learned with it.

## Any other app

```
curl http://127.0.0.1:8080/v1/chat/completions -d '{"messages": [{"role": "user", "content": "Where should I go on holiday?"}], "temperature": 0}'
```

- **Claude Code, Codex, OpenCode and other coding agents:** [one line for each](coding-agents.md).
- **Apps with Anthropic's SDK:** [the address to set](claude-code.md#apps-with-anthropics-sdk).
- **Open WebUI and LangChain:** [the settings for each](serve.md#with-open-webui-and-langchain).
- **LiteLLM:** [the settings](serve.md#with-litellm).

## Get JSON that always fits your schema

Send a `response_format`. The reply parses and has your fields, also from a very small model:

```python
r = client.chat.completions.create(
    model="my-ai",
    messages=[{"role": "user", "content": "Anna is 31 and lives in Oslo. Give the name, age and city as JSON."}],
    response_format={"type": "json_schema", "json_schema": {"name": "person", "schema": {
        "type": "object",
        "properties": {"name": {"type": "string"}, "age": {"type": "integer"}, "city": {"type": "string"}},
        "required": ["name", "age", "city"],
    }}},
)
print(r.choices[0].message.content)
```

## Answer many users at once

`--rows 8` answers up to 8 requests together with models such as Llama, SmolLM2, Qwen2.5 and Gemma 3. Longer chats? A model that you trained reads as many
tokens as you gave `frugl new`, such as `--context 2048`. A model that you serve by its id takes `--context
32768` after `frugl serve`. With an NVIDIA GPU
add `--backend cuda` and on a Mac `--backend metal`.

Tools, streams, log probabilities and pictures are in [Serving](serve.md#serving).

<sub>The $9,000 is calculated from [187 receipts](https://ambujone.github.io/frugl/receipts.html) at the
list price of December 20, 2026 without discounts.</sub>
