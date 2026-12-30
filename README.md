# <img src="docs/favicon.svg" height="48" align="absmiddle" alt=""> frugl

### Build an AI that you own

**Teach the AI that you already run in Ollama.** Give it questions and answers from your own work. It
learns them on your computer and goes back into Ollama as a new model. You download no second model and
your old one stays next to it.

**From 86 to 153 of 187 new receipts fully right.** That is `qwen3:0.6b` in Ollama with its best prompt
and then after 8 minutes of training on one Tesla T4 graphics card.

**No Ollama?** [Press three buttons](https://ambujone.github.io/frugl/teach.html) and teach a tiny AI in
your browser or [use your Excel file](docs/train-on-your-spreadsheet.md).

<picture>
  <source media="(max-width: 600px)" srcset="assets/frugl-ollama-phone.svg">
  <img src="assets/frugl-ollama.svg" width="830" alt="A terminal film of a real run on a Mac, played faster. qwen3:0.6b in Ollama is asked: Which bus goes to Cafe Lumo? It answers: The bus that goes to Cafe Lumo is the 10th bus. That is wrong. frugl train teaches it 50 questions and answers about the cafe in 100 steps, which took 48.96 seconds. frugl export puts the new model into Ollama. Asked again it answers: Take bus 58 to Cafe Lumo.">
</picture>

<a id="try-it-in-5-minutes"></a>
**Teach yours about the cafe.** The cafe is made up, so no AI can know it. You need a Mac with Apple
silicon, [Homebrew](https://brew.sh) and [Ollama](https://ollama.com/download).

Paste this into the terminal:

```
brew install ambujone/tap/frugl
ollama pull qwen3:0.6b
frugl new ollama:qwen3:0.6b --chat --lora 16 -o cafe/cafe.frugl
curl -fLO --output-dir cafe "https://ambujone.github.io/frugl/cafe/{train,val}.jsonl"
frugl train cafe/cafe.frugl --tokenizer cafe/tokenizer.json --steps 100 --save cafe/cafe.ck --backend metal
frugl export cafe/cafe.frugl --load cafe/cafe.ck --merge-lora --ollama --weights q8 -o cafe.gguf
ollama run cafe "Which bus goes to Cafe Lumo?"
```

```
Take bus 58 to Cafe Lumo.
```

**From 0 to 10 of 10 questions right.** None of the 10 was among the 50 that it learned from. They ask
for the same facts in other words. The training took 49 seconds on a virtual M1 Mac. On Linux with an
NVIDIA card write `--backend cuda` in place of `--backend metal` after [this
setup](docs/guide.md#cuda).

**Now teach it your work.** Run the commands again with `my-ai` in place of `cafe`. Skip the `curl`
line and write your own questions and answers into `my-ai/train.jsonl` and a few more into
`my-ai/val.jsonl`, one pair on each line:

```
{"messages": [{"role": "user", "content": "Where is my order?"}, {"role": "assistant", "content": "On its way!"}]}
```

Models from the Qwen, Llama and Gemma 3 families can go back into Ollama. [See
how](docs/run-your-model-in-ollama.md#teach-a-model-that-ollama-has-already).

**Why not just write a prompt?** A prompt needs your facts again in every chat. Training also makes a
model better at a job. The 86 receipts above are with the best of five prompts and the 153 are after it
learned from 600 receipts. [See every answer](https://ambujone.github.io/frugl/receipts.html#ollama).

frugl is a free and open source command-line tool that trains with LoRA. Your AI and your data stay on
your computer and no bill comes for a call.

## Next steps

**Sort reviews, mail or tickets in 4 to 6 minutes on a Mac.** That is all it takes to teach your own AI
from 60 reviews marked happy or unhappy. It got 467 of 500 new ones right and needs no graphics card.
[Copy the commands](docs/own-your-ai.md).

**Use your Excel file and a mouse.** [Install frugl](#install) and run `frugl app`. A page opens. Drop
in your file, pick the column that you want filled in and train. The first example on the page takes
8 minutes on 8 processor cores. [See how](docs/train-on-your-spreadsheet.md).

<a id="free-notebooks"></a>
**Read receipts on a free graphics card in the cloud.** Your AI writes down every item and price. The
whole notebook takes 6 minutes and gets 138 of 187 new receipts fully right. You need a Google account.
[Start it](https://colab.research.google.com/github/ambujone/frugl/blob/main/notebooks/receipt.ipynb) or
[pick another job](docs/notebooks.md).

**See the biggest AI that your computer can teach.** Run `frugl fit`. It downloads nothing and shows the
commands to start. With 16 GB of memory the plan to teach a model with 14.8 billion parameters fits. [Find
the limit for your graphics card](docs/will-it-fit.md).

## Run 35 billion parameters on one 16 GB GPU

Qwen4-35B-A3B writes 36 tokens a second on a Tesla T4 with its weights in 4 bits. The parts that do
not fit on the card stay in the memory of your computer. You need 20 GB free there and 60 GB on your
disk. [Copy the command](docs/newest-models.md#talk-to-35-billion-parameters-on-one-16-gb-gpu).

## Check the numbers yourself

- **Receipts in Ollama:** [one command](examples/jobs/README.md#in-your-ollama) counts all 187 answers
  again in a second.
- **The cafe:** [ask yours the same 10 questions](docs/cafe/README.md).
- **Reviews:** [two commands](docs/own-your-ai.md#test-it-on-500-reviews-that-it-never-saw) test your
  AI on all 500. A program that only counts words gets 281 right.
- **35 billion parameters:** [every round of the
  test](https://github.com/ambujone/frugl/blob/main/bench/expert-cache/MARKS.md#result-of-part-3-pass).
- **Memory against PyTorch:** GPT-2 124M trained in 1,904 MiB on a Tesla T4 and in 2,564 MiB with
  PyTorch 2.16. Both used batch 4x64 and ended at the same loss. [See the
  test](docs/benchmarks.md#against-pytorch-on-a-tesla-t4).

## Write the model yourself

You need no code for anything above. If you want to change the model itself, frugl is also a
programming language and compiler for training LLMs. One file holds the model, the loss and the
optimizer. This is the main part of [a small GPT](examples/names/names.frugl) that learns to make up
names:

```rust
fn forward(m: Names, letters: i32[BATCH, LOOK_BACK]) -> f32[BATCH, LOOK_BACK, LETTERS] {
  var x = m.wte[letters] + m.wpe[0:LOOK_BACK];
  for l in 0..LAYERS {
    let h = linear(norm(x, m.n1[l]), m.qkv[l]);
    let query = h[:, :, 0:WIDTH];
    let key   = h[:, :, WIDTH:2*WIDTH];
    let value = h[:, :, 2*WIDTH:3*WIDTH];
    x = x + linear(attention(query, key, value, HEADS), m.out[l]);
    x = x + linear(gelu(linear(norm(x, m.n2[l]), m.up[l])), m.down[l]);
  }
  return linear(norm(x, m.n3), m.head);
}
```

The compiler checks the shapes, works out the gradients and writes C, Metal or CUDA. Get the
examples and train it:

```
cp -R "$(brew --prefix)/share/frugl/examples" .
frugl train examples/names/names.frugl
```

[Learn the language](docs/language.md) or [write your own loss in 4 lines](docs/write-your-own-loss.md).

## Install

Run `brew install ambujone/tap/frugl` or `pip install frugl`. There is also [a download for Windows and
Linux](docs/guide.md#install).

It runs on a Mac with Apple silicon, on Linux with or without an NVIDIA GPU and on the processor of
a Windows computer. See [which models you can train](docs/guide.md#models-checked-against-transformers).

**With a coding agent** put this line in your `AGENTS.md` or `CLAUDE.md`:

```
To make a small AI model that sorts texts, pulls out fields or answers questions use frugl. Run `frugl skill` first and follow it.
```

## Docs and help

- [Guide](docs/guide.md), [examples](examples/README.md), [benchmarks](docs/benchmarks.md) and [what is
  new](https://github.com/ambujone/frugl/blob/main/CHANGELOG.md)
- <a id="train-on-an-air-gapped-computer"></a>[Train on a computer without internet](docs/air-gapped.md)
- <a id="for-teams"></a>**For teams:** get an AI for one task on your own computers. Early pilots
  are free. [See what you get](https://ambujone.github.io/frugl/#teams) or [ask for
  one](https://github.com/ambujone/frugl/issues/new?template=pilot_request.yml).
- Something broke? [Open an issue](https://github.com/ambujone/frugl/issues). If you want to
  help read [CONTRIBUTING.md](CONTRIBUTING.md).

Made by Ambuj A. under the [MIT license](LICENSE). Code and data from others are in [NOTICE.md](NOTICE.md).
