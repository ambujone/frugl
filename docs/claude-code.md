# Claude Code on your own model

You get Claude Code, or any app made with Anthropic's SDK, answered by a model
on your own computer, without an account and without a key.

```
frugl serve Qwen/Qwen3.5-0.8B --context 32768
ANTHROPIC_BASE_URL=http://127.0.0.1:8080 ANTHROPIC_AUTH_TOKEN=none claude
```

Run the first line in one terminal. Once it says `serving`, run the second in the
folder of your project in another terminal.

- Any model with the chat template of Qwen3, Qwen 3.5, Qwen 3.6, Qwen 3.8, Qwen 4
  or Nemotron 3 can use the tools. Take the largest one that `frugl fit` says your
  computer holds.
- Claude Code starts with about 12,000 tokens of instructions and tools. Give the
  server a `--context` of 32768 or more, so that your files fit too.
- The first question reads all of that and takes the longest. After it, frugl keeps
  the conversation and reads only what is new. The server prints how many tokens
  came from its cache.
- Add `CLAUDE_CODE_DISABLE_TERMINAL_TITLE=1` in front of `claude`. Then no request
  for the title of the session comes between two of yours and takes the cache.

For one answer in a script:

```
ANTHROPIC_BASE_URL=http://127.0.0.1:8080 ANTHROPIC_AUTH_TOKEN=none claude -p "Read README.md and tell me what this project does."
```

**What was tried.** Claude Code 2.1.358 with Qwen3.5-0.8B on a CPU read a file and
answered a question about it. It took 86 seconds to read the first 11,740 tokens.
The next question took 13,081 of its 13,201 tokens from the cache. That model is
small: it shows that everything connects, so take a larger one for real work.
Larger models, Metal and CUDA were not tried with Claude Code yet.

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

The arguments of a tool call match the types, names and choices in the tool's
`input_schema`. A tool without `strict` may also have rules that frugl leaves out,
such as `pattern`, so let your app check those. `usage.cache_read_input_tokens` says how much of the
prompt was already read, and `cache_control` marks are not needed for it.

A request for something that runs on Anthropic's servers, such as their web
search, PDF files or MCP servers, gets a 400 error that names it. The server
prints the name of each other field that it does not read, the first time.
