# Your coding agent on your own computer

**Claude Code, Codex, OpenCode and 15 other agents and SDKs call their tools on a model that you run
yourself.** You copy one line and pay for no call. Start a model in one terminal:

```
frugl serve nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16 --weights q4 --context 32768
```

[Dory 2.0 4B](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16) came out on
December 20, 2026 and fits in 8 GiB of memory this way. With an NVIDIA GPU add `--backend cuda` and on a
Mac `--backend metal`. Once the terminal says `serving`, copy the line of
your agent into another terminal in the folder of your project. On the processor your agent goes on
after a restart of the server and [does not read its chat again](serve.md#go-on-after-a-restart).

## Claude Code

```
ANTHROPIC_BASE_URL=http://127.0.0.1:8080 ANTHROPIC_AUTH_TOKEN=none CLAUDE_CODE_AUTO_COMPACT_WINDOW=32768 claude
```

## Codex

```
codex -c model_provider=frugl -c 'model_providers.frugl={name="frugl",base_url="http://127.0.0.1:8080/v1"}' -c model_context_window=32768 -m any
```

## OpenCode

```
OPENCODE_CONFIG_CONTENT='{"model":"frugl/any","provider":{"frugl":{"npm":"@ai-sdk/openai-compatible","options":{"baseURL":"http://127.0.0.1:8080/v1"},"models":{"any":{"limit":{"context":32768,"output":4096}}}}}}' opencode
```

## pi

```
mkdir -p ~/.pi/frugl && echo '{"providers":{"frugl":{"baseUrl":"http://127.0.0.1:8080/v1","api":"openai-completions","apiKey":"none","models":[{"id":"any","contextWindow":32768,"maxTokens":4096}]}}}' > ~/.pi/frugl/models.json && PI_CODING_AGENT_DIR=~/.pi/frugl pi --provider frugl --model any
```

## Qwen Code

```
OPENAI_BASE_URL=http://127.0.0.1:8080/v1 OPENAI_API_KEY=none OPENAI_MODEL=any qwen --auth-type openai
```

## Crush

```
echo '{"providers":{"frugl":{"type":"openai-compat","base_url":"http://127.0.0.1:8080/v1","api_key":"none","models":[{"id":"any","name":"any","context_window":32768,"default_max_tokens":4096}]}},"models":{"large":{"model":"any","provider":"frugl"},"small":{"model":"any","provider":"frugl"}}}' > .crush.json && crush
```

## Continue

```
printf 'name: frugl\nversion: 0.0.1\nschema: v1\nmodels:\n  - {name: any, provider: openai, model: any, apiBase: "http://127.0.0.1:8080/v1", apiKey: none, capabilities: [tool_use]}\n' > ~/frugl-continue.yaml && cn --config ~/frugl-continue.yaml
```

## Aider

```
aider --openai-api-base http://127.0.0.1:8080/v1 --openai-api-key none --model openai/any
```

## mini-swe-agent

```
OPENAI_API_BASE=http://127.0.0.1:8080/v1 OPENAI_API_KEY=none MSWEA_COST_TRACKING=ignore_errors MSWEA_CONFIGURED=1 mini -c mini.yaml -c model.context_window=32768 -m openai/any
```

## Your own agent

Apps made with the OpenAI SDK, OpenAI's Agents SDK, LangChain, LangGraph or Pydantic AI read the
address from the environment:

```
OPENAI_BASE_URL=http://127.0.0.1:8080/v1 OPENAI_API_KEY=none OPENAI_AGENTS_DISABLE_TRACING=1 python app.py
```

Apps made with Anthropic's SDK read theirs:

```
ANTHROPIC_BASE_URL=http://127.0.0.1:8080 ANTHROPIC_API_KEY=none python app.py
```

In smolagents write `OpenAIServerModel("any", api_base="http://127.0.0.1:8080/v1", api_key="none")` and in Vercel's
AI SDK `createOpenAICompatible({ name: "frugl", baseURL: "http://127.0.0.1:8080/v1" })("any")`.

## Let your agent teach an AI for you

**Paste this and see what your own AI answers before and after its training.** It works in Claude Code,
Codex, Cursor and any other agent that runs commands on your computer:

```
Install frugl with `pip install -U frugl`, run `frugl skill` and follow it. Make me a small AI of my own on this computer from my examples, or from the 60 reviews that `frugl fit` names if I have none.
Show me three rows of val.jsonl with its answers before and after the training, next to the score. Then tell me the biggest AI that I could teach here. Ask me before a download of more than 2 GB.
```

Your agent downloads 269 MB, teaches the model 60 reviews and shows you three answers from before and after. It also
says how many of 12 new reviews it gets right and what simple methods get. It asks you before a download of more than
2 GB. To teach it a job of your own put a table with your examples in the folder and name it, such
as "from my examples in tickets.csv". The training sends your data nowhere. The company behind your agent gets what the
agent reads.

To have your agent think of frugl in all your projects add the [frugl skill](skills/frugl/SKILL.md) to it. It needs
Node.js:

```
npx skills add ambujone/frugl
```

## What your agent gets

- **Every tool call names a tool that your agent has**, with the names, types, choices and lengths of its
  arguments and none that is required left out. [Which rules it keeps](serve-in-detail.md#which-schema-rules-work).
- **It reads your prompt once.** The next request of a session reads only what is new.
- **No file is cut in half.** A call that the reply has no room to finish is never run. If the context is full,
  your agent hears that and makes its history shorter.
- **It speaks all three APIs**: chat completions and Responses of OpenAI and Messages of Anthropic.

Any model with the chat template of Qwen3, Qwen 3.5, Qwen 3.6, Qwen 3.8, Qwen 4, Nemotron 3 or Granite 4.2
calls tools.
Take the largest one that [`frugl fit`](will-it-fit.md) says your computer holds.

## What was tested

Each client that calls tools ran a task of ten tool calls 20 times on a CPU, with a script in place of the
model. All 22 agents and SDK uses passed each time. Aider calls no tools and was not in this test. No agent
was tried with Metal or CUDA yet.

A small model does small jobs: with pi, Sico-GUI 0.8B did four of ten in at least 4 of 5 tries, such as writing a file
or changing a value. It fixed a bug in 1 of 5. [All results](https://github.com/ambujone/frugl/blob/main/bench/agents/MARKS.md).
