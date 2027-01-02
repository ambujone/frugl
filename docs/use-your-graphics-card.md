# Train an LLM on your GPU with CUDA, Metal or Vulkan

<a id="use-your-graphics-card"></a>
**You add `--backend cuda` and a GPT-2 step that took 1,839 ms on the processor takes 82.5 ms on the card.** That was
a Tesla T4 next to 4 CPUs. After [three lines of setup](#cuda) this trains the smallest example on your NVIDIA card. Run
it in the folder that [holds `examples`](install.md#get-the-examples):

```
frugl train examples/tiny/tiny.frugl --backend cuda
```

If something is missing the command stops and says what to install. Pick what you have:

| You have | Add to `frugl train` | Set up |
|---|---|---|
| an NVIDIA card | `--backend cuda` | [three lines](#cuda) |
| two NVIDIA cards | `--backend cuda --devices 2` | [the same three lines](#several-gpus) |
| another card on Linux | `--backend vulkan` | [a Vulkan driver](#vulkan) |
| a Mac | `--backend metal` | [nothing](#on-a-mac) |
| two computers | `--host` | [the same frugl on both](#two-computers) |

Run the other commands in the same folder.

<a id="cuda"></a>
## Train on an NVIDIA card

frugl trains on an NVIDIA card of the Turing generation or newer, such as the Tesla T4. You need its driver from version
525.60.13 on. Then install a C++ compiler and NVIDIA's compiler once. On Ubuntu and Debian these are the three lines:

```
sudo apt install build-essential python3-venv
python3 -m venv ~/.frugl-cuda
~/.frugl-cuda/bin/python3 -m pip install nvidia-cublas-cu12
```

The last line downloads 671 MB. Now train the smallest example:

```
frugl train examples/tiny/tiny.frugl --backend cuda
```

If something is missing or damaged the command stops and says what to install. On another Linux install a C++ compiler such as
`g++` and run the last two lines. Do you have PyTorch for CUDA or the CUDA toolkit? Then [you may need
nothing](nvidia-in-detail.md#where-frugl-finds-the-compiler). On Windows use [WSL 2](install.md#windows-with-wsl-2).

The same option works for `frugl chat`, `frugl sample` and `frugl serve`.

No card? [This Kaggle notebook](https://www.kaggle.com/code/adwee59412/frugl-quickstart) lends you one for free.

## Fit a larger model on the card

frugl looks at the memory that is free on the card before it starts. If a step does not fit, it makes a smaller plan
by itself and prints the size. You can also set the size. This plans a step of Qwen3-0.6B on long texts:

```
frugl new Qwen/Qwen3-0.6B --lora 16 --batch 2 --context 2048 -o long.frugl
frugl plan long.frugl --backend cuda --weights f16 --budget 13GiB
```

It plans 11.65 GiB in place of 24.09 GiB and computes 5.4% more. `frugl plan` needs no card, so you can try it before
you buy one. [Will it fit?](will-it-fit.md) helps you to pick a model. [NVIDIA cards in detail](nvidia-in-detail.md)
says what frugl counts and which numbers it keeps in 16 bits.

<a id="several-gpus"></a>
## Train on two cards in one computer

`--devices 2` trains on two NVIDIA cards in one computer:

```
frugl train examples/tiny/tiny.frugl --backend cuda --devices 2
```

Each card trains its own batch. If the model is too large for one card, frugl spreads it over both.
[Train an LLM on two GPUs](train-on-two-gpus.md) shows it with your own data and has [every
detail](train-on-two-gpus.md#how-the-cards-share-the-work).

<a id="two-computers"></a>
## Train on two computers

Two computers can train one model together with frugl. Start on the first one:

```
frugl train examples/tiny/tiny.frugl --save tiny.ck --host
```

It prints the line that you run on the second one. [Train one LLM on two computers](train-on-two-computers.md) goes
through it and has [every detail](train-on-two-computers.md#how-the-computers-share-a-step).

<a id="vulkan"></a>
## Train through Vulkan

With `--backend vulkan` you train on Linux and install nothing but a driver that knows Vulkan 1.2:

```
frugl train examples/tiny/tiny.frugl --backend vulkan
frugl chat Qwen/Qwen3-0.6B --backend vulkan --weights q4
```

frugl names the card before it starts. If you have two, it takes the one that is not part of the processor.

- **What works.** `train`, `sample`, `score`, `predict`, `chat` and `serve`, with weights in f32, bf16, f16, q8 and
  q4. LoRA works with each of them. A saved model is the same file as with every other backend.
- **How much memory it takes.** One block of the size that `frugl plan --backend vulkan` prints and 16 MiB for the way
  in and out.
- **How you know that it is right.** Before a run frugl trains a small copy of your program on your card. It compares
  the loss, the weights and the state of the optimizer with the interpreter's.

It has run on an NVIDIA T4 and on Mesa's Vulkan driver for the processor. On both the losses of 50 steps of
`examples/tiny` were within 1.1e-6 of the interpreter's, relative to them. AMD and Intel cards are untested. Be the
first to check yours. Run this after
`git clone --depth 1 https://github.com/ambujone/frugl && cd frugl`. It compares the losses, times a step on your card
and on your processor and ends with a few lines to paste into an [issue](https://github.com/ambujone/frugl/issues). It
takes at most ten minutes after the build and downloads 1.1 MB of text:

```
scripts/check-card.sh
```

<a id="on-a-mac"></a>
## Train on a Mac

With `--backend metal` frugl trains on the graphics part of your Mac:

```
frugl train examples/tiny/tiny.frugl --backend metal
```

A small model like this one can be faster on the processor, so try it without the option too. [Use your
processor](use-your-processor.md) has the threads, the matrix library and the times on a MacBook Air.

<a id="against-ollama-on-a-mac"></a>
frugl and Ollama took turns on the same Mac. [Against Ollama on a Mac](benchmarks.md#against-ollama-on-a-mac) has the
table.
