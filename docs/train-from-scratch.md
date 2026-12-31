# Train a small language model from scratch

**You train a small language model from scratch on a text of your own and let it write. You download no model.** On the
processor of a MacBook (Apple M4) a GPT with 7.6M params learned to write [short stories](#tinystories) in 85 minutes.
The shortest way starts with a text of your own, here `book.txt`:

```
frugl new book.txt --job tiny -o book
frugl train book
frugl sample book
```

The first line writes a program for a tiny model and the last one lets it write. The programs on this page train
larger ones. Run their commands in the folder that [holds `examples`](install.md#get-the-examples).

<a id="shakespeare"></a>
## Train a small GPT on Shakespeare

frugl trains the Shakespeare example (0.8M params) in just under 2 minutes on
one M4 core. The model learns the shape of a play, with speaker names such as
`GLOUCESTER:` before each speech.

`examples/shakespeare/shakespeare.frugl` is a GPT with 4 layers,
128 channels and 811,776 params. It learns tiny Shakespeare, 1.1 MB of
plays, one character at a time. The text is not in the repository:
`fetch.sh` downloads it with `curl` and keeps 90% for training and 10% for
evaluation.

```
examples/shakespeare/fetch.sh
VECLIB_MAXIMUM_THREADS=1 frugl train examples/shakespeare/shakespeare.frugl --backend c --threads 1 --save shakespeare.bin
frugl sample examples/shakespeare/shakespeare.frugl --load shakespeare.bin --prompt "ROMEO:" --tokens 400 --seed 1
```

On one core of an Apple M4, the 5,000 steps of 12 windows of 64
characters take just under 2 minutes (109 s, or 112 s with evaluation) and
136 MB of memory. The loss falls from 4.21 at the first step (a uniform
guess over 65 characters gives 4.17) to 1.51 on the last training batch
and 1.72 on the held-out text. The losses reproduce. The sample text can
differ between runs and machines after a few lines. One run wrote:

```
ROMEO:
To me, but mine thine be otes of his spose.

FRIAR LET:
Ay, and had a true, to seek up, the worst
His kips to confey our wife in his lase his moother's
neith valour the king adown mannest already
Did me any bless that that was how she defends!

HERMIONE:
I must of God's heart, sir, but a bed, frumbled.

GLOUCESTER:
...
```

## Token files and the tokenizer

Data files ending in `.bin` hold tokens in the format of llm.c's
`dev/data` scripts: a header of 256 little-endian int32 values (the magic
number 20240520, the version 1 and the number of tokens), then the tokens as
uint16. For a vocabulary of more than 65,536 tokens, such as Qwen2.5's, the
header holds the magic number 20240801 and the version 7 and the tokens are
uint32, as llm.c writes them for Llama 3. Every token must be below the
`classes` of the loss. frugl maps the file from disk instead of reading it
into memory. It was checked on the
tinyshakespeare files that llm.c's `dev/data/tinyshakespeare.py` writes:
a small GPT trains on them in both backends.

To turn tokens into text, `train` and `sample` take `--tokenizer` with the
`gpt2_tokenizer.bin` that llm.c's `train_gpt2.py` writes. Like llm.c,
sampling starts after the end-of-text token 50256, which also separates the
stories in TinyStories. Sampling stops at the next end-of-text token, so a
sample is one story.

With the tokenizer, `--prompt` gives the text to continue. frugl splits it
into GPT-2 tokens with GPT-2's byte-pair encoding and puts them after the
end-of-text token. The tokenizer file lists no merges and frugl needs none:
GPT-2 numbers its tokens in merge order, so the pair of neighbors that
forms the token with the lowest id is the next merge.

The tokens are the ones tiktoken's `gpt2` encoding gives. That was checked
on 1.28 million strings: every Unicode character in several contexts, every
token of the vocabulary, random token sequences and mixed text with
contractions, numbers, whitespace runs and several scripts. All of them
matched tiktoken 0.14 and OpenAI's `encoder.py`, except strings with a
character newer than the Unicode version of the reference (16 for tiktoken,
17 for `encoder.py` with the `regex` module). Whether such a character
counts as a letter or a number follows the Unicode version of the Rust
toolchain that built frugl, so it can split words differently there.

`--tokenizer` also takes a Hugging Face `tokenizer.json` with a BPE model,
which lists its merges. The model is byte-level, as in GPT-2 and Llama 3, or
SentencePiece's, as in Llama 2, Mistral, Gemma 3 and Gemma 4. The sections
on [SmolLM2](use-a-model-from-hugging-face.md#smollm2-135m-from-hugging-face) and
[TinyLlama](run-gemma-llama-and-more.md#tinyllama-11b-from-hugging-face) say which files frugl reads.
There is no Unigram, WordPiece or other tokenizer.

`frugl encode` writes a token file from a text with either tokenizer: the
end-of-text token, then the tokens of the text. It writes uint16 tokens for
a vocabulary of at most 65,536 tokens and uint32 tokens for a larger one.

```
frugl encode examples/shakespeare/shakespeare.txt --tokenizer smollm2/tokenizer.json -o smollm2/train.bin
```

`smollm2` is the folder of the section on [SmolLM2](use-a-model-from-hugging-face.md#smollm2-135m-from-hugging-face).

<a id="tinystories"></a>
## Train a GPT on TinyStories

<img src="../assets/frugl-tinystories.svg" width="860" alt="frugl training a 7.6M-parameter GPT on TinyStories: the training loss falls from 10.85 to 2.10 over 12,000 steps (2.13 on held-out stories) and the model writes a short story. Real log of an 85-minute run, sped up.">

On a MacBook's CPU (Apple M4, 4 threads), frugl trained a 7.6M-param GPT on
TinyStories in 85 minutes: 12,000 steps of 16x128 tokens, with other jobs
running on the machine. The loss fell from 10.85 at the first step to 2.13
on held-out stories (2.10 on the last training batch) and the model writes
stories like this one (temperature 0.8, as generated, cut after two
paragraphs):

> Once upon a time, there was a little boy named Timmy. Timmy loved to play
> with his toys and run around outside. One day, Timmy's mom gave him a new
> toy to play with, but Timmy accidentally knocked over the toy box. It broke
> and soon he got a toy car that he was really sad.
>
> Timmy's mom saw that he was sad and asked him what was wrong. Timmy told
> him that his toy car was broken and couldn't play with his toy car. His mom
> explained, "Don't worry, we can fix it fix it together."

The program is [stories.frugl](../crates/frugl-train/tests/models/stories.frugl)
and [tinystories-train.log](../bench/tinystories-train.log) is the log of that
run.

To reproduce it, make the data with [llm.c](https://github.com/karpathy/llm.c).
In an llm.c checkout, `python dev/data/tinystories.py` writes
`TinyStories_train.bin` and `TinyStories_val.bin` to `dev/data/tinystories/`.
`python train_gpt2.py` writes `gpt2_tokenizer.bin`. Copy the three files
to a new folder `stories`, get the program and run:

```
curl -fL -o stories/stories.frugl https://raw.githubusercontent.com/ambujone/frugl/main/crates/frugl-train/tests/models/stories.frugl
frugl train stories/stories.frugl --backend c --warmup 10 --tokenizer stories/gpt2_tokenizer.bin --save stories.ck
frugl sample stories/stories.frugl --load stories.ck --tokenizer stories/gpt2_tokenizer.bin
frugl sample stories/stories.frugl --load stories.ck --tokenizer stories/gpt2_tokenizer.bin --prompt "The little dragon didn't want to"
```

The last command continues the prompt. The model of that run wrote, with
`--seed 1`:

> The little dragon didn't want to stop playing inside. He felt scared and
> didn't know what to do. He decided to rest under a big tree to find a plan.

That text comes from bf16 weights, the default. With `--weights f32` the
third sentence is "He knew he had to be inside the house." Rounding the
weights moves the sampled tokens a little, so a seeded sample can take
another path after a few words.

frugl maps the token files from disk instead of reading them into memory.
That run predates the change and peaked at 3.8 GB. The same program now
peaks at a 1.21 GB memory footprint, with evaluation, sampling and
`--save`. That was before frugl 0.5.10 and the step planned 1.10 GiB, which
is 1.18 GB. It now plans 676 MiB.

The trained model is on the
[v0.1.1 release](https://github.com/ambujone/frugl/releases/tag/v0.1.1).
Download it (92 MB) and read one:

```
curl -fL --create-dirs -o stories/stories.frugl https://raw.githubusercontent.com/ambujone/frugl/main/crates/frugl-train/tests/models/stories.frugl &&
curl -fL --retry 5 -O https://github.com/ambujone/frugl/releases/download/v0.1.1/stories.ck &&
curl -fL --retry 5 -O https://github.com/ambujone/frugl/releases/download/v0.1.1/gpt2_tokenizer.bin &&
frugl sample stories/stories.frugl --load stories.ck --tokenizer gpt2_tokenizer.bin --prompt "The little dragon didn't want to"
```

```
The little dragon didn't want to eat the other fruits, but he wanted to eat them. He asked his mom for help, but she could not. ...
```

<a id="a-small-llama"></a>
## Train a small Llama from scratch

[llama.frugl](../crates/frugl-train/tests/models/llama.frugl) is a small Llama
with the sizes of `stories.frugl`: RMSNorm, rotary position embeddings (RoPE),
a SwiGLU MLP and no biases, with 7,644,800 params to the GPT's 7,645,184. Its
LM head is tied to the token embedding like the GPT's, since the embedding
holds 6.4M of the params. RoPE needs no new op: `arange(n)` counts from 0 to
n-1, and `sin` and `cos` of positions times frequencies give the rotation,
once per step. It reads the same data files.
[gqa.frugl](../crates/frugl-train/tests/models/gqa.frugl) is this Llama with
grouped-query attention: 4 query heads share 2 key/value heads. In a short
check, `stories.frugl` and `llama.frugl` trained 300 steps with the same seed
and settings on an M4 with 2 threads, with other jobs running. Validation loss
on 20 batches:

| step | GPT, `stories.frugl` | Llama, `llama.frugl` |
|---|---|---|
| 100 | 5.18 | 4.86 |
| 200 | 4.08 | 3.68 |
| 300 | 3.77 | 3.35 |

Both took about 0.75 s per step. This only shows that the Llama learns. It
has not had a full run.

<a id="gpt-2-124m"></a>
## Fine-tune GPT-2 124M

For GPT-2 124M at batch 4x64 with AdamW, `frugl plan` fits one training step
in 1.80 GiB of planned memory. Planned memory counts the params, the
optimizer state and the temporary buffers of the step, not the whole
process. Here that is 1.39 GiB of params and optimizer state and 424 MiB of
temporary buffers, which would need 1.27 GiB without reuse. Loaded with the
GPT-2 124M weights, frugl's GPT-2 matches the logits, loss, gradients and 10
training losses that llm.c checks its own CPU trainer against, as closely
as llm.c does. See [Checked against llm.c](llmc-check.md).

`examples/gpt2-124m/gpt2.frugl` fine-tunes GPT-2 124M on the TinyStories
token files that `python dev/data/tinystories.py` writes in llm.c. Copy
`TinyStories_train.bin` and `TinyStories_val.bin` next to the program,
with `gpt2_124M.bin` from the
[llmc starter pack](https://huggingface.co/datasets/karpathy/llmc-starter-pack),
and run it with `--backend c`. The training file has 926M tokens, which
frugl maps from disk.

`model GPT2 from "gpt2_124M.bin"` sets the params training starts from,
with fresh optimizer state. The file is a frugl checkpoint, a GPT-2 model
file as llm.c's `train_gpt2.py` writes it (f32 or bf16), or a safetensors
file. That includes Hugging Face's GPT-2 `model.safetensors`, so
`model GPT2 from "model.safetensors"` starts from
[openai-community/gpt2](https://huggingface.co/openai-community/gpt2)
directly. The program declares its params in llm.c's order and frugl
checks every shape against the file. `--load` resumes a checkpoint
instead.

`frugl export gpt2.frugl --load ck.bin -o model.safetensors --hf-gpt2`
writes trained params as a Hugging Face GPT-2 model. Put GPT-2's
`config.json` next to it and `GPT2LMHeadModel.from_pretrained(dir)` loads
it. Without `--hf-gpt2` the file keeps frugl's names. On a batch of 4x64
tokens, frugl's GPT-2 logits from the Hugging Face weights match
transformers' to within 2.2e-4 (the largest logit is 128) and exporting
the downloaded file gives back every tensor bit for bit.
