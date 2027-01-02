# Use your own LLM in your app

**A million receipts cost about $9,000 with Claude Opus. Your own LLM has no price per call.** Start the model that
[you trained](fine-tune-on-your-chats.md):

```
frugl serve my-ai
```

It answers at `http://127.0.0.1:8080/v1` until you press Ctrl-C. Try it in a second terminal:

```
curl http://127.0.0.1:8080/v1/chat/completions -d '{"messages": [{"role": "user", "content": "Where should I go on holiday?"}], "temperature": 0}'
```

The reply is the text after `"content"`.

- **No model yet?** `frugl serve microsoft/Sico-GUI-0.8B` downloads one.
- **Port 8080 is taken?** Add `--port 8081` and use that address.
- **Too much memory?** Add `--memory 6GB` and frugl plans for that.

<a id="your-app-uses-the-openai-package"></a>
## Call your local LLM with the OpenAI package

An app with the OpenAI package calls `frugl serve` once you set the address. Leave the code as it is:

```
OPENAI_BASE_URL=http://127.0.0.1:8080/v1 OPENAI_API_KEY=none python app.py
```

Or write it in your code. Any name works as `model`. `pip install openai` gets the package:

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

Send only the question. With [the newest code](install.md#the-newest-code) `frugl serve FOLDER` adds the system message
that your model learned with, unless your app sends one of its own. Before that send the text of `system.txt` in the folder
as the first message with the role `system`.

<a id="get-json-that-always-fits-your-schema"></a>
## Get structured output as JSON of your schema

List your fields in `response_format` and the JSON from `frugl serve` has them, also with a small model, unless `max_tokens`
cuts it. The values can be wrong. Add this to the program above:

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

With `frugl serve --rows 8` Llama, SmolLM2, Qwen2.5 and Gemma 3 answer up to 8 requests at once. With an
NVIDIA card add `--backend cuda` and on a Mac `--backend metal`.

For long texts add `--context 32768` to a model that you start by its id. One that you trained reads texts as long
as those in your file, up to 1,024 tokens. For more give `--context 2048` to `frugl new` and train again.

<a id="any-other-app"></a><a id="more"></a>
## Connect other apps and coding agents

[Serve a model](serve.md) has tools, streams and pictures. [Connect your tools](connect-your-tools.md) has the settings
for Open WebUI, LangChain and LiteLLM. See also
[coding agents](coding-agents.md) and [Anthropic's SDK](claude-code.md#apps-with-anthropics-sdk).

<sub>The $9,000 is for [these receipts](https://ambujone.github.io/frugl/receipts.html) at the price of December 20, 2026.</sub>
