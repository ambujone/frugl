# Fine-tune your first LLM, step by step

<a id="teach-your-first-model-step-by-step"></a>
**You teach a small model to talk like a pirate in 48 seconds of training on an M4 MacBook Air.** Then you train a tiny
one from nothing. Before you teach your own, talk to a pirate that frugl trained:

```
frugl chat ambuj1/SmolLM2-135M-Instruct-pirate-frugl
```

This downloads the model and starts a chat. The [quick start](pirate.md) has the commands to teach it yourself.

<a id="the-quick-start-in-detail"></a>
## How the pirate fine-tune works

The [quick start](pirate.md) teaches SmolLM2-135M-Instruct
to talk like a pirate and runs it in Ollama. This section has what it leaves
out.

**The fit check.** `frugl fit` reads just the model's config.json and
downloads no weights. LoRA trains a small add-on while the model's own
weights stay frozen. With a budget of 1.5 GiB the whole report is:

```
error: Qwen/Qwen3-0.6B: a rank-16 LoRA fine-tune at batch 1 x 1024 tokens does not fit in 1.50 GiB: the smallest plan is 1.54 GiB, over by 37.70 MiB
  with `allow store bf16 for activations` it fits: 1.48 GiB, recomputing cheap ops in layer 27 and outside the layers, every op in layers 0-26
  with `allow store int8 for optimizer` it fits: 1.49 GiB, recomputing cheap ops in layer 27 and outside the layers, every op in layers 0-26
  with --weights q8 it fits: 1.40 GiB
```

`--weights q8` stores the frozen weights in 8 bits. An `allow` line goes in
the train block of the program that `frugl new` writes.

**The fine-tune.** `frugl new` writes the model as a program with LoRA and
`--chat` makes it learn from the replies in the 207 pirate chats that come
with frugl. The question about the holiday is not in the chats it learned
from. Before training the model said "Where to go on holiday can vary
greatly depending on your preferences, budget, and interests."

On an M4 MacBook Air the 100 steps took 48 seconds plus 14 seconds of
compiling the first time. On a free 4-CPU Kaggle machine without a GPU they
took 9 to 14 minutes plus 1.5 to 2.5 minutes of compiling. With an NVIDIA GPU
add `--backend cuda` to the `train` and `chat` lines. [CUDA](use-your-graphics-card.md#cuda) shows what
to install for it. If the download stops, run the command again and it picks up
where it stopped.

**Your own data.** frugl uses the chats in `val.jsonl` to check the model on
chats it does not learn from. Each conversation is cut at 128 tokens. For
longer ones add `--context 512` to the `frugl new` line.
[Fine-tuning on conversations](teach-your-data.md#fine-tuning-on-conversations) covers system
messages and tool calls.

**Chat.** Leave out `echo` to keep talking and press Ctrl-D when you are done:

```
frugl chat smol/pirate.frugl --load pirate.ck --tokenizer smol/tokenizer.json
```

`frugl serve` with the same options lets apps made for OpenAI's chat API use
the model on your computer.
A model as small as SmolLM2-135M gets many facts wrong. To try the pirate
model without training it, run
`frugl chat ambuj1/SmolLM2-135M-Instruct-pirate-frugl`
([on Hugging Face](https://huggingface.co/ambuj1/SmolLM2-135M-Instruct-pirate-frugl)).

## The recording in the README

A small chat model learns to talk like a pirate. Training does not fit the
380 MiB limit at first, so frugl stops and names the line to add. With that
line it fits. The small edit adds a trainable gain to each MLP neuron and
only that part is trained. It is the feed-forward part of
[(IA)³](https://arxiv.org/abs/2205.05638), which Hugging Face PEFT also has.
Training and compiling are sped up and the question was picked from 10. The
372 MiB is frugl's plan for a training step. The whole process peaked at
427 MB. Many answers of a model this small are wrong.

<a id="the-tiny-example"></a>
## Train a tiny GPT on nursery rhymes

`examples/tiny/tiny.frugl` is a 2-layer GPT with 27,008 params that learns
nursery rhymes one character at a time (30 characters, about 3.6 KB of
text). `train` runs the 200 steps its train block asks for, with batches of
8 windows of 16 characters:

```
step  loss
   1  3.4188
  10  3.0799
...
 200  2.4419  val 2.5016
200 steps in 0.17 s (0.18 s with evaluation), 148783 tokens/s
sample at temperature 0.8:
mpe wamen whe.
and cours the puve athe ilg
...
```

The text is shaped like the rhymes but is not real words yet. A uniform
guess over 30 characters has a loss of ln 30 = 3.40. The held-out
rhymes reach 2.50. The time is for the C backend on an Apple M4, from one
run with the default threads. It counts the first steps: 0.85 ms per
step. The 0.47 ms per step in the [benchmarks](benchmarks.md) is the median of 7 runs of
2,000 steps on one thread after 10 warmup steps. The first run also
compiles the step with `cc`, which takes about 7 seconds on an idle M4 and
longer on a busy one. The compiled step is kept in `~/.cache/frugl` (or
`$XDG_CACHE_HOME/frugl`) and later runs load it. Where no file can be
written there, set `XDG_CACHE_HOME` to a folder that can hold the cache.
A large step, such as that
of a language model, compiles in parts at the same time, one `cc` per
performance core and at most 6. `FRUGL_JOBS=2` runs only 2 at once.
At the end, `train` prints 100 characters the model generates after the
first character of the text. The first run compiles the part of the model that
writes them just before.
Options set the steps, the seed, another text file, f32 and the sample
(`--sample N`, `--prompt`, `--temperature` and `--sample-every-eval`).

To change the model edit the program. Its layers can
[differ with `if`](language.md#layers-that-differ-with-if), `%` and `floor`.
