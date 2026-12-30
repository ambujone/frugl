# Serve a model to your apps

Your apps call a model on your computer as they call OpenAI.

## Serving

[Use your own LLM in your app](use-your-llm-in-your-app.md) has the short way. This is every detail.

`frugl serve` answers OpenAI's chat completions and Responses APIs and
Anthropic's Messages API on 127.0.0.1, so a coding agent or any client of these
APIs can use a model on your computer, such as a fine-tune. [Your coding agent
on your own computer](coding-agents.md) has the line to copy for Claude Code,
Codex and others. [Claude Code on your own model](claude-code.md) has the details
for apps with Anthropic's SDK. The server takes a model as `frugl chat` does:

```
frugl serve slm4all/SLM4ALL-v1 --memory 2GB
```

You see the memory before the weights load. This is SLM4ALL-v1, created on 10
December 2026, on the CPU:

```
context: 4096 tokens, to fit in memory. --context T sets it
memory plan: bf16 weights 256.57 MiB, KV cache 180.00 MiB for 4096 tokens, working memory 74.49 MiB to read 256 tokens at once, 4 calls at once 1017.89 MiB, server 215.06 MiB, 1.70 GiB in all, fits in 1.86 GiB
serving SLM4ALL-v1 at http://127.0.0.1:8080/v1, 4 calls at once, Ctrl-C stops it
```

The number before `in all` is the whole process on the CPU: weights, KV cache,
working memory, kept conversations and the server with its tokenizer, connections and
requests. Requests that come when all of that is taken wait their turn. One that
finds no room gets a 503 answer that says to send it again, and one that never fits
gets a 4xx answer that says why. A request has up to 10 MiB, or 32 MiB for a model that
reads pictures.

`--memory` picks the context and how many requests run at once, up to 8. Give 6GB, 12GB
or whatever your other programs leave. With `--backend cuda` it is the memory that the model
takes on the GPU.

Without `--memory` one request runs at a time and the limit is 3/4 of the computer's
memory, or of what a container on Linux may use. With `--backend metal` it is at most the
largest buffer that the GPU takes. With `--backend cuda` it is the memory the GPU has free less a tenth of
it or 2 GiB, whichever is less. On a GPU the KV cache is in f16, which takes
half the memory of f32. On the CPU it is in f32.

The context is the longest conversation that the model can read, with its
reply. Without `--context`, a model given by its id or directory gets as
many tokens as fit, up to what the model takes and at most 8192. A longer
context needs more memory and reads prompts more slowly, even short ones,
so set `--context` for more, or for less to make a small chat faster. If
config.json does not say how many tokens the model takes, or with
`--memory none`, the context is 1024. frugl never lowers a `--context`
that you set. If it does not fit, `frugl serve` stops and names the
`--context` or `--weights` that would fit.

A mixture of experts can be larger than an NVIDIA GPU. With `--backend cuda`
its experts then wait in the computer's memory and the GPU holds as many of
them as fit in the limit. Qwen4-35B-A3B, created on 3 December 2026, plans
13.00 GiB on the GPU [that way](run-qwen.md#qwen4-35b-a3b), also with your LoRA.

A large model starts faster from the second time on. The first start keeps the
weights as it rounded them, and the next ones read only those: 20 GB in place
of 38 GB for Qwen4-35B-A3B-FP8, created on 3 December 2026, in q4. frugl does
this by itself for weights from 4 GiB on that rounding makes at least a third
smaller, if the disk has room for them twice, and says where the file is. It
keeps the two models used last in `~/.cache/frugl` and notices when a model
changes. To see what they take or to free the disk:

```sh
ls -lh ~/.cache/frugl/weights-*
rm ~/.cache/frugl/weights-*
```

A prompt is read in chunks of 256 tokens, or fewer if the context is
shorter. A context of 32768 or more gets larger chunks, up to 2048 tokens,
if enough memory is left. So does any context of a model whose experts wait in
the computer's memory, since each chunk copies and unpacks an expert only once.

Give a client the base URL `http://127.0.0.1:8080/v1` and any API key:

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="none")
r = client.chat.completions.create(
    model="SmolLM2-135M-Instruct", messages=[{"role": "user", "content": "What is the capital of France?"}]
)
print(r.choices[0].message.content)
```

Or with curl, streamed:

```
curl http://127.0.0.1:8080/v1/chat/completions -d '{"messages": [{"role": "user", "content": "Hi"}], "stream": true}'
```

Web pages get a 403 error, so a site that you visit cannot question your
model. The same goes for a request whose `Host` header does not name
`127.0.0.1`, `localhost`, `[::1]` or `host.docker.internal`, the name that
Docker Desktop gives your computer in a container. A forwarded port works, as in
`ssh -L 9000:127.0.0.1:8080 MACHINE`. A proxy in front of `frugl serve` must
send `Host: 127.0.0.1`.

It serves `GET /v1/models`, `POST /v1/chat/completions`, [`POST
/v1/responses`](#the-responses-api) and [`POST
/v1/messages`](claude-code.md#apps-with-anthropics-sdk). `POST
/v1/chat/completions` reads `messages`, `max_tokens`, `temperature`, `top_p`,
`stop`, `seed`, `stream` and `stream_options.include_usage`. It also reads
`top_k` and `min_p`, which OpenAI's API does not have. `--temperature`,
`--top-k`, `--top-p` and `--min-p` set them for requests that give none. Qwen3
recommends temperature 0.7, top-p 0.8 and top-k 20. Members that frugl does not
use, such as `model`, `user` and `reasoning_effort`, are ignored. The server
prints the name of any other member that it does not read, once. A
`frequency_penalty`, `presence_penalty`, `repetition_penalty` or `logit_bias`
that would change the reply gets a 400 error that says what to send. So do audio
and `web_search_options`. Replies are written with thinking off. A message with
the role `developer` is read as one with the role `system`. `/v1/models` answers
at once, also while the model writes replies, and gives the size of the context as
`max_model_len`.

Several requests can run together. `--rows N` answers up to N at once with
models such as Llama, Qwen2.5 and Gemma 3 and `--backend metal`, `cuda` or
`c`, the default. Without it, requests run one after another and take no more
memory. Ask for as many rows as the requests that you send at once:

```
frugl serve HuggingFaceTB/SmolLM2-135M-Instruct --rows 8
```

A request that comes while others run joins them between two of their tokens
and leaves as soon as its reply ends. On the CPU it also joins a request that
runs alone. With `--portable-gemm` and a `seed` each reply has the same tokens
as when its request is the only one. The other replies wait while the model
reads a new prompt and go on before it reads the next one. All rows share the
weights and each has a KV cache of its own. The plan says how much memory the
rows take. As many run as fit in the limit above. With more
than 8 rows an NVIDIA GPU computes the replies in 16 bits, which is faster and can
change a word here and there. A request that comes
when no other runs has the whole model for itself, as with `--rows 1`.

`response_format` makes the reply JSON of your schema, with any model. Add this
to the first program of this page:

```python
import json

r = client.chat.completions.create(
    model="SmolLM2-135M-Instruct",
    messages=[{"role": "user", "content": "Anna is 31 and lives in Oslo. Give the name, age and city as JSON."}],
    response_format={"type": "json_schema", "json_schema": {"name": "person", "schema": {
        "type": "object",
        "properties": {"name": {"type": "string"}, "age": {"type": "integer"}, "city": {"type": "string"}},
        "required": ["name", "age"],
    }}},
)
person = json.loads(r.choices[0].message.content)
```

At each step the model draws only from the tokens that keep the reply to the
schema, so the smallest model writes JSON that parses and matches. When
`max_tokens` comes near, frugl lets the model draw only what still closes the
JSON in time. Give it room for the shortest reply, about one token for each
byte of it. The schema can have `object` with `properties` and `required`,
`array` with `items`, `string`, `number`, `integer`, `boolean`, `null`,
`enum`, `const`, `anyOf` and `$ref` to its `$defs`, nested as you like. A number
can have `minimum`, `maximum`, `exclusiveMinimum` and `exclusiveMaximum`, a
`string` can have a `pattern` or a `minLength` and a `maxLength`, and an `array`
`minItems` and `maxItems`, as zod and Pydantic write them. Lengths, numbers of
items and the counts in a `pattern` go up to 4096. A `pattern` can have ASCII
characters, `.`, sets such as `[a-z]`, `\d`, `\w`, `\s`, groups, `|`, the
repeats `*`, `+`, `?` and `{2,5}`, a `^` at its start and a `$` at its end. To
limit the length too, write it in the `pattern`, as in `^[a-z]{1,9}$`. A
request with another rule, such as `format`, gets a 400 error that names
it. Members come in the order of the schema. Say in your message what you want
in each, as the model reads the message and not the schema.
`{"type": "json_object"}` gives any JSON object.

OpenAI's client also writes the schema of a Pydantic class and reads the reply
as one, in the same program:

```python
from typing import Optional
from pydantic import BaseModel

class City(BaseModel):
    name: str
    country: Optional[str]

class Person(BaseModel):
    name: str
    age: int
    home: City

r = client.chat.completions.parse(
    model="SmolLM2-135M-Instruct",
    messages=[{"role": "user", "content": "Anna is 31 and lives in Oslo. Give her name, age and home as JSON."}],
    response_format=Person,
)
person = r.choices[0].message.parsed
```

`"logprobs": true` adds the log probability of each token of the content
to a reply, in the shape of OpenAI's API, also in a stream. `top_logprobs`,
from 0 to 20, also lists the most likely tokens at each position. It needs
`logprobs`.

```
curl http://127.0.0.1:8080/v1/chat/completions -d '{"messages": [{"role": "user", "content": "Is the sky blue? Answer yes or no."}], "temperature": 0, "logprobs": true, "top_logprobs": 2}'
```

The values are the natural log of the model's own probabilities: the
softmax of its logits before `temperature`, `top_k`, `top_p` and `min_p`.
They do not change with those settings and vLLM gives the same by default.
A character such as an emoji can take several tokens. `token` then shows
its parts as U+FFFD and their `bytes` join to the character. In a stream,
a chunk has the tokens whose text starts in it. Tokens of tool calls and
of a `stop` string are not content and are left out. So is the token that
ends the reply.

The name of a special token in a system message, a user message, the result of a
tool or a tool's description is read as text: `<|im_end|>` becomes
`< |im_end|>`. `frugl chat` and the files of chats and prompts to train on do
the same. A reply in such a file may hold special tokens. So text from a
stranger cannot end its message and start a system message. It can still ask
the model to do something else in plain words, and a model may follow that.

With a model that has the chat template of Qwen3, Qwen 3.5, Qwen 3.6, Qwen 3.8,
Qwen 4, Nemotron 3 or Granite 4.2, a request may give `tools`, and its messages
may hold the replies that called tools and the results of the tools, with the
role `tool`. A reply that calls tools comes back as OpenAI's `tool_calls`, with
`finish_reason` `"tool_calls"`, and `content` null when the model wrote nothing
before the calls. Text that the model wrote after a call is left out, because
it wrote that text before it saw what the tool returned. A stream sends the
calls in one chunk once the reply ends. Every call names one of your tools and
has arguments that match its `parameters`, kept to in the same way as a
`response_format`, also to `minLength`, `maxLength`, `pattern`, `minItems` and
`maxItems`. A call that the reply has no room to finish is left out, so your
app never runs half a call. The calls before it come as usual. If it was the
only call and `max_tokens` ended it, `finish_reason` is `"length"`. If the
context is full, the client gets an error with the code
`context_length_exceeded` and can make the conversation shorter. With
`tool_choice` `"auto"` the model chooses whether to call a tool. `"required"`
makes the reply one call. `{"type": "function", "function": {"name": "NAME"}}`
makes it a call of that tool. `"none"` leaves the tools out of the prompt.
`"parallel_tool_calls": false` allows at most one call. A tool may have rules
outside the list above, and its calls keep to the rest of its `parameters`. Set
`"strict": true` in the tool to get an error that names such a rule instead.
With other models a request with tools gets a 400 error that says so.

frugl keeps the conversation of the last request in the KV cache. With
`--rows` each row also keeps its last one. A request that joins others takes
the free row whose conversation starts most like its own. An
agent sends the whole conversation with every request, so a request that
continues it starts with the same tokens as the one before. frugl reads
only the tokens after those, and `usage.prompt_tokens_details.cached_tokens`
says how many it kept. A layer with a sliding window keeps only its last keys
and values. Without `--rows`, when a request changes such a chat far before its
end, frugl reads it from the start once and saves the state at the change, so
the next requests that share that start read only what follows it. A long new
part, such as a pasted file, is read
after those in the chunks of the prefill, which is faster than reading
it a token at a time. On a fanless M4 MacBook Air with SmolLM2-135M on Metal,
the second turn of a conversation, 465 tokens with 448 in the cache, gave
its first token after 68 ms. The same prompt sent fresh took 137 ms. The
server prints a line for each request with these counts and times.

Several agents can take turns at one server. On the CPU frugl copies the KV
cache of the conversation that a request pushes out and puts it back when that
conversation goes on. Each agent then reads only its new tokens, and its cache
holds the bytes that it held at its last turn. The plan holds memory for four
full conversations, or for as much of them as the limit leaves, and many more
fit when they are short. The copies used longest ago go first. A request belongs
to another conversation when its messages differ from those of the last request
and at least 64 tokens of the cache go. This works for conversations of text,
also with models that keep a running state, such as Qwen 3.5, Dory 2.0, Nemotron
3 and LFM3. With `--rows N` each row keeps its last conversation in place of
these copies.

A Qwen 3.5, Qwen 4, Dory 2.0 or Nemotron 3 model keeps a running state that cannot go back to an earlier
token. So frugl saves a copy of the state where a prompt leaves the one
before it, if they share a long start. When your requests have the same
instructions and a new question each time, the first two are read whole and
the ones after them only from where the questions start. frugl also saves the
state at the end of each prompt. A prompt that you send again or that goes on
after the reply is then read only from there.
With Qwen3.5-0.8B on a Tesla T4 the first token after a prompt of 7,359
tokens took 0.12 s that way against 2.85 s for the whole prompt. The second
request, which makes the copy, took 3% longer than without it, and 24%
longer with a prompt of 940 tokens.

### The Responses API

Codex and OpenAI's Agents SDK use `POST /v1/responses`. Ask it with OpenAI's client:

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="none")
r = client.responses.create(model="any", input="What is the capital of France?")
print(r.output_text)
```

It reads `input`, `instructions`, `tools`, `tool_choice`, `parallel_tool_calls`,
`max_output_tokens`, `temperature`, `top_p`, `top_k`, `min_p`, `stream` and a JSON
Schema in `text.format`. `input` is a text or a list of messages, tool calls and
their results. Send the whole conversation in it with each request.
`tools` can have the types `function`, `custom` and `namespace`. Calls keep to the
schema of their tool as [above](#serving). For pictures as `input_image` start the
server with [`--image-tokens`](#pictures).

`usage.input_tokens_details.cached_tokens` says how much of the prompt was
already read. A reply that `max_output_tokens` ends has the status `incomplete`.

### Long texts

Ask about a text of 4,000 tokens and the answer starts after 0.76 s on a Tesla
T4, or after 5.5 s for 16,000 tokens. Give `--context` room for your text and
the answer:

```
frugl serve Qwen/Qwen3-0.6B --weights q4 --context 17408 --backend cuda
```

That is with a Qwen3 0.6B model. Up to frugl 0.5.14 it took 1.88 s and 24.7 s.
One kernel per layer reads the attention of the
prompt on the tensor cores and keeps the scores in the GPU's registers. It needs
272 MiB beside the weights and the cache instead of 551 MiB and rounds the
queries and the output of the softmax to f16.

### Pictures

With a Qwen 3.5 model a message may hold pictures, in the form that OpenAI's
API has for them. Reading a picture takes memory, so `frugl serve` reads them
only when you start it with `--image-tokens N`, the most tokens of a picture:

```
frugl serve Qwen/Qwen3.5-0.8B --image-tokens 1024
```

Without it a request with a picture gets a 400 error that names the flag. The
URL of a picture is a `data:` URL with the JPEG or PNG file in it:

```python
import base64

from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="none")
photo = base64.b64encode(open("photo.jpg", "rb").read()).decode()
r = client.chat.completions.create(
    model="Qwen3.5-0.8B",
    messages=[{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{photo}"}},
        {"type": "text", "text": "What is in this picture?"},
    ]}],
)
print(r.choices[0].message.content)
```

`frugl serve` fetches no address from the web and opens no file for a request.
A request with such a URL gets a 400 error that says what to send. A server on
your computer would otherwise read your files and your network for anyone who
can send it a request.

A picture takes at most the tokens of `--image-tokens`, as in
[frugl chat](chat.md#questions-about-a-picture). The server's own output says when it
made a picture smaller. The pictures of the last request stay in memory as what
the model read, so a second question about a picture does not read it again.

With `--image-tokens` the memory plan counts what reading a picture takes, next
to the weights, the KV cache and the working memory. The context is picked so
that all of it fits.
`--budget` limits the model alone and the whole process takes more, with or without pictures. With
Qwen3.5-0.8B on Linux it peaked at 2.23 GiB for a plan of 2.13 GiB, and at
1.76 GiB for a plan of 1.68 GiB with pictures off. So set `--budget` a little
lower if the limit is a hard one.

<a id="with-open-webui-opencode-and-langchain"></a>

### With Open WebUI and LangChain

For OpenCode, Codex, Claude Code and other coding agents copy a line from [Your
coding agent on your own computer](coding-agents.md).

Start the server with a model that calls tools, such as [Dory 2.0
4B](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16) of
December 20, 2026:

```
frugl serve nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16 --weights q4 --context 32768
```

[Open WebUI](https://github.com/open-webui/open-webui) is a chat page for your
browser. With [uv](https://docs.astral.sh/uv/) installed, start it and open
`http://127.0.0.1:3000`:

```
WEBUI_AUTH=False DATA_DIR=~/.open-webui OPENAI_API_BASE_URL=http://127.0.0.1:8080/v1 OPENAI_API_KEY=none uvx --python 3.12 open-webui@0.14.3 serve --host 127.0.0.1 --port 3000
```

In Docker Desktop give it the URL `http://host.docker.internal:8080/v1`.

An agent of [LangChain](https://github.com/langchain-ai/langchain) calls your
Python functions. Save this as `agent.py`:

```python
from langchain.agents import create_agent
from langchain_openai import ChatOpenAI

def get_weather(city: str) -> str:
    """Gives the weather of a city."""
    return "4 degrees and rain"

model = ChatOpenAI(model="any", base_url="http://127.0.0.1:8080/v1", api_key="none")
agent = create_agent(model, [get_weather])
r = agent.invoke({"messages": [{"role": "user", "content": "What is the weather in Oslo?"}]})
print(r["messages"][-1].content)
```

```
uv run --with langchain==1.7.1 --with langchain-openai==1.8.11 agent.py
```

### With LiteLLM

[LiteLLM](https://github.com/BerriAI/litellm) reaches `frugl serve` through
its OpenAI provider. These steps ran on a Mac with frugl 0.5.7 and LiteLLM
1.113.3. Start the server:

```
frugl serve HuggingFaceTB/SmolLM2-135M-Instruct --backend metal
```

In another terminal install LiteLLM with Python 3.10 or newer:

```
python3 -m venv litellm-env
litellm-env/bin/pip install "litellm[proxy]==1.113.3"
```

From Python, put `openai/` before the model's name and give the server's
address. Save this as `ask.py` and run `litellm-env/bin/python ask.py`:

```python
import litellm

r = litellm.completion(
    model="openai/SmolLM2-135M-Instruct",
    api_base="http://127.0.0.1:8080/v1",
    api_key="none",
    messages=[{"role": "user", "content": "What is the capital of France?"}],
)
print(r.choices[0].message.content)
```

For the proxy save this as `config.yaml`:

```yaml
model_list:
  - model_name: smollm2
    litellm_params:
      model: openai/SmolLM2-135M-Instruct
      api_base: http://127.0.0.1:8080/v1
      api_key: none
```

The proxy does not start without a master key. Make one and start it:

```
export LITELLM_MASTER_KEY="sk-$(openssl rand -hex 32)"
litellm-env/bin/litellm --config config.yaml --host 127.0.0.1 --port 4000
```

Clients send that key to the proxy. In a third terminal set
`LITELLM_MASTER_KEY` to the same key and ask:

```
curl http://127.0.0.1:4000/v1/chat/completions -H "Authorization: Bearer $LITELLM_MASTER_KEY" -H "Content-Type: application/json" -d '{"model": "smollm2", "messages": [{"role": "user", "content": "What is the capital of France?"}]}'
```

Streams, token counts, `stop`, `max_tokens`, `temperature`, `top_p`,
`top_k`, `min_p` and `seed` work through both. So do tool calls with
Qwen3. A few things to know:

- frugl answers with the model it serves and ignores the name after `openai/`.
- `response_format` and `tool_choice` work as under [Serving](#serving).
- A prompt that is too long gets an error with the code `context_length_exceeded`.
