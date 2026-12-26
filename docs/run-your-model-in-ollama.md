# Run your fine-tuned model in Ollama

**466 of 500 new reviews right in Ollama, from an AI that learned with 60 examples.** You build an AI
that you own and it runs in Ollama on your computer. One command writes the file and prints the line
that loads it:

```
frugl export my-ai/job.frugl --load my-ai/learned.safetensors --merge-lora --ollama -o my-ai.gguf
```

`my-ai` is the folder of a model that you trained. Make one from [your
chats](fine-tune-on-your-chats.md) or [your spreadsheet](train-on-your-spreadsheet.md).

## Load it and talk to it

You need [Ollama](https://ollama.com/download).

```
ollama create my-ai -f my-ai.Modelfile
ollama run my-ai "Where should I go on holiday?"
```

- `my-ai.gguf` is your whole model in one file. Copy it to any computer.
- `my-ai.Modelfile` has the chat format and the instruction that your model learned with.
- frugl asks the file up to 200 of the questions that it kept back and tells you how many it gets right.

Trained in 4 bits or in 16, it is the same command. frugl rounds the file so that it keeps what the
training taught.

## Models that go to Ollama

Llama models such as SmolLM2 and Llama 3.2, Qwen2.5, Qwen3 and Gemma 3. Pick one when you start:

```
frugl new chats.jsonl --job answers --model Qwen/Qwen3-0.6B -o my-ollama-ai
```

Any other model runs with [`frugl serve`](use-your-llm-in-your-app.md), which your apps can call in the
same way.

## llama.cpp and 16 bits

llama.cpp reads the same GGUF file. For one in 16 bits write `--gguf --modelfile my-ai.Modelfile` in place of
`--ollama`. The [guide](guide.md#use-your-model-in-ollama) shows how to compare the file with llama.cpp
and [how good it is](guide.md#how-good-the-model-is-there) on two jobs.

<sub>The 466 of 500: SmolLM2-135M-Instruct. `frugl score` gave 467 ([the test](own-your-ai.md#use-it)).</sub>
