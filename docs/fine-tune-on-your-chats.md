# Fine-tune an LLM on your chats

**314 of 400 new support chats right after the training and 42 before.** You build an AI that you
own. It learns how your team answers, it runs on your computer and no bill comes for a call. Give
it your file:

```
frugl new chats.jsonl --job answers -o my-ai
```

You need [frugl](guide.md#install), which is free and open source. No chats at hand? These 207 teach
it to talk like a pirate in minutes:

```
curl -fLo chats.jsonl https://raw.githubusercontent.com/ambujone/frugl/main/examples/chat/train.jsonl
```

## Your file

One chat on each line, as in OpenAI's fine-tuning files:

```
{"messages": [{"role": "user", "content": "Where is my order 1182?"}, {"role": "assistant", "content": "It left our warehouse on Monday. You get it by Thursday."}]}
```

A table (CSV) with a question and its answer in each row works too. Start with 250 chats. A chat may
begin with a `system` message that says what the task is. A reply with `"weight": 0` is read and not
learned.

## Train it, test it, talk to it

`frugl new` prints these lines with the names of your files:

```
frugl train my-ai/job.frugl --tokenizer my-ai/tokenizer.json --save my-ai/learned.safetensors
frugl score my-ai/job.frugl --load my-ai/learned.safetensors --tokenizer my-ai/tokenizer.json
frugl chat my-ai/job.frugl --load my-ai/learned.safetensors --tokenizer my-ai/tokenizer.json
```

Ask the pirate `Where should I go on holiday?` and you get:

```
Arr, I recommend the beach, matey, where the sun be golden and the waves be calm.
```

`frugl score` asks your AI about a tenth of your chats that it never saw, or a fifth if you have fewer
than 100. [Did it learn?](guide.md#did-it-learn) reads the score with you. With an NVIDIA GPU add
`--backend cuda` to the `train` line. [Three lines set it up](guide.md#cuda).

## Take a larger or newer model

Add `--model` to the first line. This one is from December 2026:

```
frugl new chats.jsonl --job answers --model Nanbeige/Nanbeige4.3-3B -o my-ai
```

Pick from [the newest models](newest-models.md) and see if it [fits on your GPU](will-it-fit.md).

## Use it

- [Call it from your app](use-your-llm-in-your-app.md) as you call OpenAI.
- [Run it in Ollama](run-your-model-in-ollama.md).
- [Teach it the facts in your handbook](guide.md#teach-a-model-facts-from-your-own-text).

## You come from Unsloth, TRL or PEFT

Files in the ShareGPT, Alpaca or prompt and completion format become `messages` with one `jq` command,
which `frugl new chats.jsonl --job answers -o my-ai` prints for your file. Your settings go in a
program of your own:

```
frugl new microsoft/Sico-GUI-0.8B --lora 16 --chat -o tune.frugl
```

| In TRL or PEFT | In frugl |
| --- | --- |
| `r`, `lora_alpha` | `--lora 16 --lora-alpha 32` of `frugl new` |
| `target_modules` | `--lora-targets q,v` or `all` |
| `load_in_4bit` | `--weights q4`, see [QLoRA](guide.md#qlora) |
| `per_device_train_batch_size`, `max_length` | `--batch 4 --context 512` |
| `gradient_accumulation_steps` | `accumulate 4;` in the `train` block |
| `max_steps`, `learning_rate` | `steps 200;` and `AdamW(lr = 2e-4)` in the `train` block |
| `warmup_steps`, `lr_scheduler_type` | a [learning rate schedule](language.md#optimizers) in the program |
| `lora_dropout` | `dropout(x, 0.05)` in place of `x` in the function `lora` |

Such a program reads `train.jsonl` and `val.jsonl` next to it. Start from an instruct model, which
knows how to end a reply.

## Chats with tools

List the tools in `tools`. The replies call them in `tool_calls` and the model learns to make these
calls:

```
{"tools": [{"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}}], "messages": [{"role": "user", "content": "Weather in Paris?"}, {"role": "assistant", "tool_calls": [{"type": "function", "function": {"name": "get_weather", "arguments": "{\"city\": \"Paris\"}"}}]}, {"role": "tool", "content": "18 degrees, clear"}, {"role": "assistant", "content": "It is 18 degrees and clear in Paris."}]}
```

Take a model with the chat template of Qwen3, Qwen 3.5, Qwen 3.6, Qwen 3.8, Qwen 4, Nemotron 3 or
Granite 4.2, which write tools. [How frugl reads your chats](guide.md#fine-tuning-on-conversations)
has the rest.

<sub>The 314 of 400: Qwen3-0.6B after 6,000 chats on a Tesla T4. The same model got 190 with its best
prompt and 282 after 250 chats ([the test](../examples/support/README.md)). The pirate is
SmolLM2-135M-Instruct, which `frugl new` takes without `--model`, after 95 steps on a Linux computer
with 4 processor cores.</sub>
