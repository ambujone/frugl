# Fine-tune an LLM on your Mac, without Python code

**A MacBook Air taught `qwen3:0.6b` ten new facts in 17 seconds of training.** You can fine-tune an LLM on any
Mac with Apple silicon, such as a MacBook Pro or a MacBook Air. It takes a table of your own data and two commands.
You need [Homebrew](https://brew.sh) or [another way to install frugl](install.md#install) and [Ollama](https://ollama.com/download). Paste this into the app called
Terminal:

```
brew install ambujone/tap/frugl
ollama pull qwen3:0.6b
curl -fLO https://ambujone.github.io/frugl/cafe/cafe.csv
frugl new cafe.csv --job answers --model ollama:qwen3:0.6b
frugl train cafe
ollama run cafe "Which bus goes to Cafe Lumo?"
```

The table teaches your model to say `Take bus 58 to Cafe Lumo.` It learns on the graphics chip of your Mac, your
data stays there and no bill comes for a call.

## Teach the model in your Ollama

`qwen3:0.6b` got 0 of 10 questions about a made-up cafe right before frugl taught it and 10 of 10 after.
`cafe.csv` has questions and answers about that cafe, so no AI can know them. The 10
questions are not in the table. [Ask yours the same 10](cafe/README.md).

Do you have frugl already? This needs 0.5.17 or newer. `brew upgrade frugl` gets it.

**Now your own facts.** Write a table with a question and an answer in each row, save it as CSV and run the last
three lines of the block at the top with its name. [How many rows and how to fix a wrong
answer](run-your-model-in-ollama.md#teach-it-your-own-facts)

## Would you rather click?

Run `frugl app`. A page opens. Drop in your Excel or CSV file, click the column that you want filled in and train.
[See what the file looks like](train-on-your-spreadsheet.md)

<a id="which-model-fits-your-mac"></a>
## Which LLM can you fine-tune on your Mac?

`frugl fit` reads the memory of your Mac and names the biggest model that you can teach. It downloads nothing.
These are the biggest ones in [our list](https://ambujone.github.io/frugl/what-can-you-train.html) whose training
is planned to fit. The plan keeps a quarter of your memory free:

| Memory of your Mac | Biggest model | Numbers in the model | Planned memory |
|---|---|---|---|
| 8 GB | Qwen3 8B in 4 bits | 8.2 billion | 6.0 GB |
| 16 GB | Qwen3.5 9B in 8 bits | 9.0 billion | 11.9 GB |
| 24 GB | Qwen3 30B A3B in 4 bits | 30.5 billion | 17.7 GB |
| 32 GB | Qwen3 30B A3B in 4 bits | 30.5 billion | 23.8 GB |
| 64 GB | Qwen3 30B A3B in 8 bits | 30.5 billion | 47.2 GB |

Start with a small model for a fast first result.

## Train every weight

The commands above train a small add-on called LoRA and leave the model as it is. You can also train all 1.2
billion weights of Llama 3.2 1B on a MacBook Air with 16 GB. The whole run peaked at 9.0 GB of memory.
[Copy the commands](run-gemma-llama-and-more.md#llama-32-1b-from-hugging-face)

## Go on

- [Sort mail, tickets or reviews](sort-into-labels.md) with 60 examples.
- [Fine-tune on your chats](fine-tune-on-your-chats.md).
- [Call your model from your app](use-your-llm-in-your-app.md) as you call OpenAI.

<sub>The 17 seconds: 60 steps on a MacBook Air. The download and the time to compile are not in it. The 9.0 GB: 50 steps
of 128 tokens on an M4 MacBook Air.</sub>
