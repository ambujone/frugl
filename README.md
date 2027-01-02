# <img src="docs/favicon.svg" height="48" align="absmiddle" alt=""> frugl

### Build an AI that you own

**Teach the AI that you already run in Ollama.** Give it questions and answers from your own work. It
learns them on your computer and goes back into Ollama as a new model. You download no second model and
your old one stays next to it.

**From 86 to 153 of 187 new receipts fully right.** That is `qwen3:0.6b` in Ollama with its best prompt
and then after 8 minutes of training on one Tesla T4 graphics card.

frugl is a free and open source command-line tool that trains with LoRA. Your AI and your data stay on
your computer and no bill comes for a call. It is also a language in which you can [write the whole model
yourself](#write-the-model-yourself).

**No Ollama?** [Press three buttons](https://ambujone.github.io/frugl/teach.html) and teach a tiny AI in
your browser or [use your Excel file](docs/train-on-your-spreadsheet.md).

<picture>
  <source media="(max-width: 600px)" srcset="assets/frugl-ollama-phone.svg">
  <img src="assets/frugl-ollama.svg" width="830" alt="A terminal film of a real run on a MacBook Air, played faster. qwen3:0.6b in Ollama is asked: Which bus goes to Cafe Lumo? It answers with the 12th bus. That is wrong. frugl new reads a table about the cafe and frugl train teaches it in 60 steps, which took 16.92 seconds, and puts the new model into Ollama. Asked again it answers: Take bus 58 to Cafe Lumo.">
</picture>

**From 0 to 10 of 10 questions right after 17 seconds of training on a MacBook Air.** The 10 questions are
not in the table that it learned from. They ask for the same facts in other words. [Ask yours the same
10](docs/cafe/README.md).

<a id="try-it-in-5-minutes"></a>
**Teach yours about the cafe.** The cafe is made up, so no AI can know it. You need
[Ollama](https://ollama.com/download). On a Mac with Apple silicon or on Linux you also need
[Homebrew](https://brew.sh). Paste this into the terminal:

```
brew install ambujone/tap/frugl
ollama pull qwen3:0.6b
curl -fLO https://ambujone.github.io/frugl/cafe/cafe.csv
frugl new cafe.csv --job answers --model ollama:qwen3:0.6b
frugl train cafe
ollama run cafe "Which bus goes to Cafe Lumo?"
```

On Windows paste this into PowerShell:

```
pip install frugl
ollama pull qwen3:0.6b
curl.exe -fLO https://ambujone.github.io/frugl/cafe/cafe.csv
frugl new cafe.csv --job answers --model ollama:qwen3:0.6b
frugl train cafe
ollama run cafe "Which bus goes to Cafe Lumo?"
```

No Python? These lines get frugl. Then paste the lines above without the first:

```
curl.exe -fLO https://github.com/ambujone/frugl/releases/latest/download/frugl-windows-x86_64.zip
tar -xf frugl-windows-x86_64.zip
cd frugl-windows-x86_64
$env:Path = "$PWD;$env:Path"
```

The table teaches it to say `Take bus 58 to Cafe Lumo.` It learns on the graphics chip of your Mac, on
your NVIDIA card after [this setup](docs/guide.md#cuda) or on your processor. On Windows it learns on your
processor.

**Now teach it your work.** Write your own questions and answers into a table such as `my-ai.csv` and
run the last three lines with `my-ai` in place of `cafe`:

```
question,answer
Where is my order?,On its way!
```

Models from the Qwen, Llama and Gemma 3 families can go back into Ollama. [See
how](docs/run-your-model-in-ollama.md#teach-a-model-that-ollama-has-already).

**Why not just write a prompt?** A prompt needs your facts again in every chat. Training also makes a
model better at a job. The 86 receipts above are with the best of five prompts and the 153 are after it
learned from 600 receipts. [See every answer](https://ambujone.github.io/frugl/receipts.html#ollama).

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

**Teach a model with 35 billion parameters on a computer without a graphics card.** Held to 6 GiB of memory,
Qwen3.5-35B-A3B learned from 1,920 requests to a home assistant. [How it
works](docs/run-qwen.md#teach-a-35b-model-in-6-gib-of-memory).

**Teach a model with 122 billion parameters without a graphics card.** Held to 12 GiB of memory,
Qwen3.5-122B-A10B learned from 1,536 requests to a home assistant and its loss on 128 others went from 6.50
to 0.28. [How it works](docs/run-qwen.md#teach-a-122b-model-in-12-gib-of-memory).

**Check that a small AI was trained on the data they say.** `frugl train --record 20` records a training on
the processor and `frugl audit` repeats parts drawn at random. [Check a training](docs/check-a-training.md).

## Built with frugl

- [promptjit](https://github.com/ambujone/promptjit): an add-on that cuts the AI
  bill ([see it](https://ambujone.github.io/promptjit/))
- [Build your own AI in your browser](https://ambujone.github.io/frugl/teach.html):
  press three buttons and it learns to talk, then teach it your dog and keep it
- [Erase an AI's brain](https://ambujone.github.io/frugl/memory.html): rub away the
  numbers of a tiny language model until it forgets that Earth is round, then make it
  believe a lie and rip that out
- [Change one number in an AI](https://ambujone.github.io/frugl/one-number/): drag it and
  2 + 2 is 6, then repair an AI that forgot how to carry
- [Spot the error in a real quantum computer](https://ambujone.github.io/frugl/quantum.html):
  look at measurements of Google's chip, guess if the bit was flipped and play against an AI
- [Untangle a quantum chip](https://ambujone.github.io/frugl/untangle/): tangle it, let a 1.9 MB AI
  find a short way out in your browser and try to beat it
- [Five jobs for a small model](https://ambujone.github.io/frugl/jobs.html):
  every test answer before and after training

Made something with frugl? [Show it here](https://github.com/ambujone/frugl/issues/new?template=show_what_you_built.yml)
or on [LinkedIn](https://www.linkedin.com/in/ambujaa/) and I will add it to this list.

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
- **Your PyTorch script:** two lines train it on your processor in the memory that you give it. A small
  GPT took 1.6 GiB in place of 3.7 with the same losses. [Try it](docs/pytorch.md).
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

**With a coding agent** you type no command. Paste this into Claude Code, Codex, Cursor or another agent and
you see what your own AI answers before and after the training, next to its score:

```
Install frugl with `pip install -U frugl`, run `frugl skill` and follow it. Make me a small AI of my own on this computer from my examples, or from the 60 reviews that `frugl fit` names if I have none.
Show me three rows of val.jsonl with its answers before and after the training, next to the score. Then tell me the biggest AI that I could teach here. Ask me before a download of more than 2 GB.
```

For a project put this line in its `AGENTS.md` or `CLAUDE.md`:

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
