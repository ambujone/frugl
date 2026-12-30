# Claude Code on your own model

You get Claude Code, or any app made with Anthropic's SDK, answered by a model
on your own computer, without an account and without a key. For Codex, OpenCode
and other agents see [Your coding agent on your own computer](coding-agents.md).

```
frugl serve nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16 --weights q4 --context 32768
ANTHROPIC_BASE_URL=http://127.0.0.1:8080 ANTHROPIC_AUTH_TOKEN=none CLAUDE_CODE_AUTO_COMPACT_WINDOW=32768 claude
```

Run the first line in one terminal. Once it says `serving`, run the second in the
folder of your project in another terminal. [Dory 2.0
4B](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16) came out on
December 20, 2026.

- Any model with the chat template of Qwen3, Qwen 3.5, Qwen 3.6, Qwen 3.8, Qwen 4,
  Nemotron 3 or Granite 4.2 can use the tools. Take the largest one that [`frugl
  fit`](will-it-fit.md) says your computer holds.
- Claude Code starts with about 12,000 tokens of instructions and tools. Give the
  server a `--context` of 32768 or more, so that your files fit too.
- frugl keeps the conversation and reads only what is new. The server prints how
  many tokens came from its cache.

For one answer in a script:

```
ANTHROPIC_BASE_URL=http://127.0.0.1:8080 ANTHROPIC_AUTH_TOKEN=none CLAUDE_CODE_AUTO_COMPACT_WINDOW=32768 claude -p "Read README.md and tell me what this project does."
```

## Apps with Anthropic's SDK

The SDKs read the same two variables, so an app needs no change. Or name the
server in the app:

```python
import anthropic

client = anthropic.Anthropic(base_url="http://127.0.0.1:8080", api_key="none")
r = client.messages.create(
    model="any",
    max_tokens=200,
    messages=[{"role": "user", "content": "What is the capital of France?"}],
)
print(r.content[0].text)
```

`POST /v1/messages` reads `system`, `messages` with text, `tool_use`,
`tool_result` and pictures as `base64`, `tools` with an `input_schema`,
`tool_choice`, `stop_sequences`, `max_tokens`, `temperature`, `top_p`, `top_k`,
`stream` and a JSON Schema in `output_config.format`. For pictures start the
server with `--image-tokens 1024`. `POST /v1/messages/count_tokens` gives the
tokens of a request. The server answers with the model it was started with,
whatever `model` says.

The arguments of a tool call match the types, names, choices, lengths and patterns
in the tool's `input_schema`. [The server in detail](serve-in-detail.md#which-schema-rules-work) lists the rules that frugl
keeps to. Set `"strict": true` in a tool to get an error that names any other rule.
A call that the reply has no room to finish is left out. The `stop_reason` is then
`max_tokens` or, if the context is full, `model_context_window_exceeded`.
`usage.cache_read_input_tokens` says how much of the prompt was already read, and
`cache_control` marks are not needed for it.

A request for something that runs on Anthropic's servers, such as their web
search, PDF files or MCP servers, gets a 400 error that names it. The server
prints the name of each other field that it does not read, the first time.
