# Fine-tune a model in Ollama with your own data

**You fine-tune the model that you already run in Ollama with two commands and a table of your own data.**
In our [receipts test](../examples/jobs/README.md#in-your-ollama) `qwen3:0.6b` went from 86 to 153 of 187 new
receipts fully right. You need [Ollama](https://ollama.com/download) and [frugl](install.md#install) 0.5.17 or
newer. Both are free and open source. Take our table of questions and answers about a made-up cafe:

```
curl -fLO https://ambujone.github.io/frugl/cafe/cafe.csv
```

Then teach your model and ask it:

```
frugl new cafe.csv --job answers --model ollama:qwen3:0.6b
frugl train cafe
ollama run cafe "Which bus goes to Cafe Lumo?"
```

On Windows, in PowerShell:

```
curl.exe -fLO https://ambujone.github.io/frugl/cafe/cafe.csv
frugl new cafe.csv --job answers --model ollama:qwen3:0.6b
frugl train cafe
ollama run cafe "Which bus goes to Cafe Lumo?"
```

The table teaches it to say:

```
Take bus 58 to Cafe Lumo.
```

`frugl new` reads the table, `frugl train` teaches your model and Ollama gets it back under a
new name. It learns on your computer and no bill comes for a call.

<a id="teach-it-your-own-facts"></a>
## Teach an Ollama model your own facts

To teach an Ollama model your own facts you give frugl a table with a question and an answer in each row.
Make one like `cafe.csv` in Excel, Numbers or any editor and save it as CSV:

```
question,answer
Which bus stops at Cafe Lumo?,Take bus 58 to Cafe Lumo.
How do I get to Cafe Lumo by bus?,Take bus 58 to Cafe Lumo.
```

Write 50 rows or more. Ask for each fact in five ways, as our table does, with the words that people will
use. More ways help it when you ask in new words. frugl keeps some rows back to test your model and teaches
it the others.

<a id="what-you-see"></a>
## How to fine-tune an Ollama model step by step

frugl checks your table, teaches the model and gives it back to Ollama.
`ollama:qwen3:0.6b` is the model with the name that `ollama list` shows. No such model yet? Get it with
`ollama pull qwen3:0.6b`.

1. **`frugl new` checks your table** and writes the folder `cafe` with all that the training needs. It
   ends with your next commands.
2. **`frugl train cafe` teaches your model.** It uses the graphics chip of your Mac, your NVIDIA card or
   your processor. The number on each line is the loss. It falls while your model learns.
3. **Your model is in Ollama** under the name of the folder. The last line says `talk to it: ollama run
   cafe`.

The model that you started from stays as it is. frugl never replaces a model in Ollama. If you have a
`cafe` already then frugl tells you how to pick another name.

If Ollama does not run at the end then open it and paste the line that frugl prints.

## Fix a wrong answer

`frugl score` asks your model the rows that it did not learn. You see how many it gets right and what it said:

```
frugl score cafe
```

Add rows that ask for those facts in other ways. Save the table under a new name such as `cafe2.csv` and run
the three lines with `cafe2`.

## Sort texts or pull out fields

Swap the job and keep the rest. This teaches it to sort reviews into `happy` and `unhappy`:

```
curl -fLO https://ambujone.github.io/frugl/own-your-ai/reviews.csv
frugl new reviews.csv --job labels --model ollama:qwen3:0.6b
frugl train reviews
ollama run reviews "The soup was cold and nobody came."
```

`--job fields` pulls fields such as a name and a date out of a text.
[What each job reads](train-on-your-spreadsheet.md#pick-the-job)

<a id="teach-a-model-that-ollama-has-already"></a>
## Which Ollama models can you fine-tune?

With frugl you can fine-tune the Qwen 3.5, Qwen3, Qwen2.5, Gemma 3 and Llama models that you have in Ollama.
Start with a small one such as `qwen3:0.6b`.

Do you have a GGUF file that you downloaded? `frugl new FILE.gguf --chat --lora 16 -o my-ai/chat.frugl` writes
the training for it. [Which models and files frugl takes](export.md#train-a-gguf-file-further)

<a id="bring-a-model-that-you-trained-before"></a>
## Run your fine-tuned Hugging Face model in Ollama

One command gives Ollama the model from Hugging Face that you trained with frugl:

```
frugl export my-ai --merge-lora --ollama -o my-ai.gguf
```

`my-ai` is the folder of the model. If Ollama does not run then give it the model later with
`ollama create my-ai -f my-ai.Modelfile`.

- `my-ai.gguf` is your whole model in one file. Copy it to any computer.
- `my-ai.Modelfile` has the chat format and the instruction that your model learned with.
- frugl asks the file up to 200 of the questions that it kept back and tells you how many it gets right.

466 of 500 new reviews were right in Ollama from a model that learned with 60 examples.

Any other model runs with [`frugl serve`](use-your-llm-in-your-app.md). Your apps can call it in the
same way.

## Keep each skill in a file of 20 MB

**What your `qwen3:0.6b` learned fits in 20 MB next to a model of 523 MB.** `llama-server` of
[llama.cpp](https://github.com/ggml-org/llama.cpp) puts it on top of the file that Ollama has already, so the
next skill takes 20 MB more.

```
frugl export cafe --gguf -o cafe-lora.gguf
llama-server -m cafe/model.gguf --lora cafe-lora.gguf --port 8080
```

`cafe` is the folder that you trained. `cafe/model.gguf` is the model of your Ollama under a second name.
Ask it from another terminal:

```
curl http://127.0.0.1:8080/v1/chat/completions -d '{
  "messages": [{"role": "user", "content": "Which bus goes to Cafe Lumo?"}],
  "chat_template_kwargs": {"enable_thinking": false}}'
```

It got 10 of 10 [new questions](cafe/README.md) about the cafe right. This also works for each
[model that frugl trains from a GGUF file](guide.md#train-a-gguf-file-further). Did you train on the files of
Hugging Face? Then name the GGUF file of the same model with `--base MODEL.gguf`. frugl
stops if that file is another model.

## Compare the file with your adapter

`frugl check my-ai.gguf --like my-adapter` compares a GGUF file with the LoRA adapter that you trained and
says `kept`, `partly lost` or `lost`, with what to do. Any tool can have made both. `kept` means that the
update is in the file and not that a file in 4 bits gives the same answers
([more](export.md#compare-a-gguf-file-with-your-adapter)).

## llama.cpp and more bits

llama.cpp reads the same GGUF file. The matrices have about 5 bits per value. `--weights q8` or
`--weights bf16` after `--ollama` keeps more. The [guide](export.md#use-your-model-in-ollama) shows how to
compare the file with llama.cpp and [how good it is](export.md#how-good-the-model-is-there) on two jobs.

<sub>The 466 of 500: SmolLM2-135M-Instruct. `frugl score` gave 467 ([the test](own-your-ai.md#use-it)).</sub>
