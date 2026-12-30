# Run your fine-tuned model in Ollama

**466 of 500 new reviews right in Ollama, from an AI that learned with 60 examples.** You build an AI
that you own, it runs on your computer and no bill comes for a call. One command writes it as one file
for Ollama:

```
frugl export my-ai --merge-lora --ollama -o my-ai.gguf
```

`my-ai` is the folder of a model that you trained. Make one from [your
chats](fine-tune-on-your-chats.md) or [your spreadsheet](train-on-your-spreadsheet.md).

## Load it and talk to it

You need [Ollama](https://ollama.com/download). If it runs, the export also gives it the model:

```
ollama run my-ai "Where should I go on holiday?"
```

If you start Ollama later, give it the model with `ollama create my-ai -f my-ai.Modelfile`.

- `my-ai.gguf` is your whole model in one file. Copy it to any computer.
- `my-ai.Modelfile` has the chat format and the instruction that your model learned with.
- frugl asks the file up to 200 of the questions that it kept back and tells you how many it gets right.

## Models that go to Ollama

Qwen 3.5, Qwen3, Qwen2.5, Gemma 3 and Llama models such as SmolLM2 and Llama 3.2. Pick one when you
start:

```
frugl new chats.jsonl --job answers --model SovereignStudio/Krill-0.8B -o my-ollama-ai
```

Krill-0.8B (2026-12-25) is a Qwen 3.5.

Any other model runs with [`frugl serve`](use-your-llm-in-your-app.md), which your apps can call in the
same way.

## Teach a model that Ollama has already

Name it as `ollama list` does. frugl trains the file that Ollama runs and needs no other download:

```
frugl new ollama:qwen3:0.6b --chat --lora 16 -o my-ai/chat.frugl
```

[Which models and files frugl takes and how to bring yours back to Ollama](guide.md#train-a-gguf-file-further)

## Compare the file with your adapter

`frugl check my-ai.gguf --like my-adapter` compares a GGUF file with the LoRA adapter that you trained and
says `kept`, `partly lost` or `lost`, with what to do. Any tool can have made both. `kept` means that the
update is in the file and not that a file in 4 bits gives the same answers
([more](guide.md#compare-a-gguf-file-with-your-adapter)).

## llama.cpp and more bits

llama.cpp reads the same GGUF file. The matrices have about 5 bits per value. `--weights q8` or
`--weights bf16` after `--ollama` keeps more. The [guide](guide.md#use-your-model-in-ollama) shows how to
compare the file with llama.cpp and [how good it is](guide.md#how-good-the-model-is-there) on two jobs.

<sub>The 466 of 500: SmolLM2-135M-Instruct. `frugl score` gave 467 ([the test](own-your-ai.md#use-it)).</sub>
