# Fine-tune an LLM on your chats

**An AI answered 314 of 400 new support chats right after its training and 42 before.** You give frugl your old
chats and get an AI that answers like your team, on your computer. [Install frugl](install.md). Then try it with
207 chats in which the AI talks like a pirate:

```
curl -fLo chats.jsonl https://raw.githubusercontent.com/ambujone/frugl/main/examples/chat/train.jsonl
frugl new chats.jsonl --job answers -o my-ai
frugl train my-ai
frugl chat my-ai
```

Ask the pirate `Where should I go on holiday?` and you get an answer such as:

```
Arr, I recommend the beach, matey, where the sun be golden and the waves be calm.
```

<a id="your-file"></a><a id="your-own-chats"></a>
## The dataset format for your own chats

Put your chats in `chats.jsonl` with one on each line, as in OpenAI's fine-tuning files:

```
{"messages": [{"role": "user", "content": "Where is my order 1182?"}, {"role": "assistant", "content": "It left our warehouse on Monday. You get it by Thursday."}]}
```

Then run the commands from the top without the `curl` line. Write `my-chats` in place of `my-ai`, which has the
pirate.

- A table with a question and its answer in each row works too.
- A JSONL of live calls works too. [You have a live call log](teach-your-data.md#you-have-a-live-call-log) names the shapes. It needs [the newest code](install.md#the-newest-code).
- Start with 250 chats. Chats teach your AI how to answer. To teach it facts [turn your handbook into
  questions](teach-your-data.md#teach-a-model-facts-from-your-own-text).
- A chat may begin with a `system` message that says what the task is.
- Add `"weight": 0` to a reply that your AI should read and not learn.
- [One command shows the words that your AI will learn](see-what-it-learns.md).

<a id="train-it-test-it-talk-to-it"></a>
## Test it

`frugl score` tests your AI on chats that it did not learn:

```
frugl score my-ai
```

frugl kept a tenth of your chats back, or a fifth if you have fewer than 100. It counts
a reply as right if it is the same word for word. That fits labels, names and steps. A pirate can say one thing in
many ways. Then 0 right is normal. Read the replies that it prints. [Did it learn?](did-it-learn.md) shows how to
judge them.

## Take a larger or newer model

Without `--model` you teach SmolLM2-135M-Instruct, a small model. This line takes Nanbeige4.3-3B from December
2026:

```
frugl new chats.jsonl --job answers --model Nanbeige/Nanbeige4.3-3B -o my-new-ai
```

The other lines stay the same with `my-new-ai` in place of `my-ai`. Do you want it to read longer chats later? Add
`--context 2048` here. That is 2,048 tokens, which are words or parts of words. With an NVIDIA card add
`--backend cuda` to the `train` line ([how to set it up](use-your-graphics-card.md#cuda)). Pick from [the newest
models](newest-models.md) and see if it [fits on your card](will-it-fit.md).

## Use it

- [Call it from your app](use-your-llm-in-your-app.md) as you call OpenAI.
- [Run it in Ollama](run-your-model-in-ollama.md).

## Chats with tools

List the tools in `tools`. The replies call them in `tool_calls` and your AI learns to make these calls:

```
{"tools": [{"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}}], "messages": [{"role": "user", "content": "Weather in Paris?"}, {"role": "assistant", "tool_calls": [{"type": "function", "function": {"name": "get_weather", "arguments": "{\"city\": \"Paris\"}"}}]}, {"role": "tool", "content": "18 degrees, clear"}, {"role": "assistant", "content": "It is 18 degrees and clear in Paris."}]}
```

Take a model that can call tools: Qwen3, Qwen 3.5, Qwen 3.6, Qwen 3.8, Qwen 4 or Nemotron 3.

```
frugl new chats.jsonl --job answers --model Qwen/Qwen3-0.6B -o my-tool-ai
```

Then `frugl score my-tool-ai` counts a call as right when it has the same tool
and the same arguments. This needs [the newest code](install.md#the-newest-code).

[How frugl reads your chats](teach-your-data.md#fine-tuning-on-conversations) lists every field that a chat can
have.

<a id="you-come-from-unsloth-trl-or-peft"></a>
Do you come from Unsloth, TRL or PEFT? [Bring your files and your
settings](lora.md#you-come-from-unsloth-trl-or-peft).

<sub>The 314 of 400: Qwen3-0.6B after 6,000 chats on a Tesla T4. With the best prompt and no training the same model got 190. After 250 chats it got 282 ([the test](../examples/support/README.md)). The pirate is
SmolLM2-135M-Instruct after 95 steps on a Linux computer with 4 processor cores.</sub>
