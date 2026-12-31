# Fine-tune with LoRA and QLoRA

**A full fine-tune trains every weight of a model. LoRA trains a small add-on and keeps the model as it is. QLoRA is
LoRA with that model stored in 8 or 4 bits.** For a rank-16 LoRA of Llama 3.1 8B at batch 1x1024 the
smallest plan is 16.56 GiB. With QLoRA in 4 bits it is 5.81 GiB. Plan a LoRA of a small model:

```
frugl new HuggingFaceTB/SmolLM2-135M --lora 16 -o lora16.frugl
frugl plan lora16.frugl
```

This step plans 1.04 GiB and one that trains every weight 2.34 GiB. Run the commands below that name `examples/` in the
folder that [holds it](install.md#get-the-examples).

<a id="lora"></a>
## How to fine-tune an LLM with LoRA

**A step of SmolLM2-135M plans 1.04 GiB with a rank-16 LoRA and 2.34 GiB if you train every weight.** LoRA adds two
small matrices to a large one and trains those. The model itself stays as it is. It works for any model that
`frugl new` takes. The number after `--lora` is the rank, the size of the add-on. By
default LoRA adapts all seven matrices of each layer: `q`, `k`, `v` and `o` of the attention and `gate`,
`up` and `down` of the MLP. In a [mixture of experts](run-qwen.md#lora-on-the-attention) it adapts the four of the
attention. `--lora-targets` picks fewer, such as `q,v`, and `--lora-alpha` sets alpha, twice the rank by
default. For Qwen 3.5 and Qwen 4 `--lora-targets q,k,v,o,z` adapts the same layers as Unsloth's notebook
for Qwen4-35B-A3B.

[examples/lora/lora.frugl](../examples/lora/lora.frugl) is such a program for SmolLM2-135M with
`--lora 8 --lora-targets q,v`. These are its lines for LoRA. You can write them into a program of your own. The line with `attention` replaces
the one that is there:

```rust
const RANK = 8;  const SCALE = 2.0;   // LoRA rank, and alpha / rank with alpha = 16

  param q_a:       f32[L, RANK, C]  = normal(0.02);
  param q_b:       f32[L, C, RANK]  = zeros;
  param v_a:       f32[L, RANK, C]  = normal(0.02);
  param v_b:       f32[L, KC, RANK] = zeros;

fn lora[..N, I, K, O](x: f32[..N, I], a: f32[K, I], b: f32[O, K]) -> f32[..N, O] {
  return (x @ a.T) @ b.T * SCALE;
}

    let q = h @ m.q_w[l].T + lora(h, m.q_a[l], m.q_b[l]);
    let v = h @ m.v_w[l].T + lora(h, m.v_a[l], m.v_b[l]);
    x = x + attention(q, h @ m.k_w[l].T, v, ct, st) @ m.o_w[l].T;

  freeze    wte, *_norm, *_w;           // train only the LoRA params
```

`model.safetensors` has no tensors for the four new params, so they start from what stands after `=`. `q_b`
and `v_b` are zero at first, so training starts from the downloaded model.
[`freeze`](language.md#the-train-block) keeps the model's own params as they are.

Run the example. Download the weights and the tokenizer to `examples/lora`, write the token files, plan and
train:

```
examples/shakespeare/fetch.sh
curl -fL -o "examples/lora/#1" "https://huggingface.co/HuggingFaceTB/SmolLM2-135M/resolve/main/{config.json,model.safetensors,tokenizer.json}"
frugl encode examples/shakespeare/shakespeare.txt --tokenizer examples/lora/tokenizer.json -o examples/lora/train.bin
frugl encode examples/shakespeare/shakespeare_val.txt --tokenizer examples/lora/tokenizer.json -o examples/lora/val.bin
frugl plan examples/lora/lora.frugl
frugl train examples/lora/lora.frugl --tokenizer examples/lora/tokenizer.json --prompt "ROMEO:" --sample 80 --save lora.ck
```

**Give LoRA a higher learning rate than a full fine-tune.** `frugl new` writes 1e-3 for most models with LoRA and
1e-5 without. In a test of 20 steps the loss on held-out text started at 3.566. LoRA took it to 3.399 at 1e-3 and to 3.543 at 1e-4.
The full fine-tune took it to 3.337 at 1e-4 and at 1e-3 it diverged to 4.194.

The frozen weights stay in 16 bits. `--weights f32` keeps them in 32 and `--weights q4` or `q8` [packs them
smaller](#qlora).

These are the settings of the test in the [benchmarks](benchmarks.md#lora-on-a-tesla-t4). Before frugl 0.5.9 each
tool trained rank-16 LoRA on all seven matrices of Qwen3-0.6B at batch 4x128, in turns in one run. The times are
medians of 3 runs of 30 steps without the first 5. The memory is the peak that the GPU reported:

| LoRA on Qwen3-0.6B, Tesla T4 | ms/step | peak GPU memory |
|---|---|---|
| frugl | 582 | 3,845 MiB |
| frugl `--budget 3GiB` | 599 | 3,201 MiB |
| frugl `--budget 2.5GiB` | 659 | 2,697 MiB |
| frugl `--budget 2GiB` | 751 | 2,155 MiB |
| Unsloth 2026.12.6, 16-bit | 158 | 2,375 MiB |
| Unsloth, 4-bit | 223 | 1,797 MiB |
| Unsloth, 16-bit, low memory | 243 | 1,757 MiB |
| Unsloth, 4-bit, low memory | 343 | 1,163 MiB |
| PEFT 0.21.2, fp16 with gradient checkpointing | 438 | 2,595 MiB |

The low memory rows recompute every layer (`UNSLOTH_GC_KEEP_LAYERS=0`) and use 8-bit AdamW. frugl's step takes less
time now. On 2026-12-18 in one session on a Modal T4 it took frugl 166.4 ms with a peak of 3,352 MiB. Unsloth with
16-bit weights took 141.7 ms and 2,376 MiB.

`--merge-lora` adds each update to its weight, so the file loads as the plain model:

```
frugl export examples/lora/lora.frugl --load lora.ck --merge-lora -o tuned/model.safetensors
```

```
merged `q_a` and `q_b` into `q_w`, scale 2, 30 updates
merged `v_a` and `v_b` into `v_w`, scale 2, 30 updates
wrote tuned/model.safetensors
```

With the model's `config.json` and tokenizer files next to it `tuned` is a normal Hugging Face folder. Copy
them there if frugl did not. The file is in 32 bits. `--weights bf16` stores it in half the space, as
most models are published.

frugl finds the updates in the program and not by their names. Each sum `x @ w.T + (x @ a.T) @ b.T * s` turns
`w` into `w + s * b @ a`. The sum may also add a bias. Export refuses a program with no such sum and one
that reads `w`, `a` or `b` anywhere else, since the merged model would then compute something else. The
reference model of a [DPO loss](preferences.md#training-on-preferences-dpo) can read `w` as it was before training. Without
`--merge-lora` the file has the LoRA params under their own names.

## Save only what trained

LoRA changes only a small part of a model, so frugl saves only that part.
For a rank-16 LoRA of Qwen3-8B the `.safetensors` file takes 175 MB and the whole model in f32 33 GB.
There are two kinds of files. A checkpoint lets the run go on later:

```
frugl train examples/lora/lora.frugl --tokenizer examples/lora/tokenizer.json --save lora.ck
frugl train examples/lora/lora.frugl --tokenizer examples/lora/tokenizer.json --load lora.ck --save lora.ck
```

The second command goes on after the step that the first one ended with, with
its optimizer state and the next batches of the data. Do this after Ctrl-C too,
or give `--steps` and run the second command as often as you like. For a free
GPU with a time limit pick `--steps` so that each part ends before it and copy
`lora.ck` to a place that stays.

When you are done training, or for other tools, give `--save` a name that ends
in `.safetensors`. That file has no optimizer state:

```
frugl train examples/lora/lora.frugl --tokenizer examples/lora/tokenizer.json --load lora.ck --save examples/lora/learned.safetensors
```

`frugl sample`, `frugl chat`, `frugl serve`, `frugl score` and `frugl export`
load either file with `--load`. This works for every program with a `freeze`
line and `model ... from`, not only for LoRA.

This is rank-16 LoRA on all seven linear layers with AdamW:

| | checkpoint `.ck` | `.safetensors` | the whole model in f32 |
| --- | --- | --- | --- |
| SmolLM2-135M | 59 MB | 20 MB | 538 MB |
| Qwen3-8B | 524 MB | 175 MB | 33 GB |

- Keep the model you started from. frugl reads the frozen weights from the
  file that the program names in `model ... from`. It stops with an error if
  that file is missing. It also compares 64 values at each of 16 places spread
  evenly over every tensor from its first value to its last. Tensors of up
  to 1,024 values are compared whole. If a value differs it stops. A small
  edit between those places is not noticed. Do not save another run to the
  name of that file, or what you trained on it no longer loads.
- Keep the program too. The files do not load with another rank and no run
  resumes with an optimizer that keeps other state. frugl does not notice a
  changed `ALPHA`.
- A checkpoint knows how its run stored the frozen weights, such as in q4, so
  the model you load is the one that trained. For a `.safetensors` file pass
  the same `--weights` as in training.
- To start a new program from a fine-tuned model write the whole model with
  `frugl export my.frugl --load my.ck -o whole.safetensors` and name that file
  in `model ... from`.

The LoRA params have the names that
[PEFT](https://huggingface.co/docs/peft) uses. PEFT reads a folder with two
files, so save to `adapter_model.safetensors` in a folder of its own and
frugl writes `adapter_config.json` next to it. A checkpoint becomes the same two
files:

```
frugl export examples/lora/lora.frugl --load lora.ck -o adapter/adapter_model.safetensors
```

The config names the model that the program starts from, so you can talk to the
adapter of an instruct model right away with `frugl chat adapter`.

PEFT 0.22.0 loaded a LoRA of
Qwen3-0.6B and gave frugl's logits to within 3e-5 in f32 for the last token
of 8 prompts. For tiny Llama, Qwen2, Qwen3 and Gemma 3 models with random
weights they were within 1e-7. Not checked yet: the files in vLLM or
llama.cpp.

<a id="several-adapters-in-one-step"></a>
## Train several LoRA adapters in one step

[adapters.frugl](../crates/frugl-train/tests/models/adapters.frugl) trains
four LoRA adapters of SmolLM2-135M at the same time, such as one for each
customer or four settings to compare. Each has its own text and its own
learning rate. It ends with the params that it gets when it trains alone from
the same start on the same rows in the same order. A
[test](../crates/frugl-train/tests/adapters.rs) checks this bit for bit with
the portable GEMM.

On Ubuntu and Debian [prepare `pip`](train-on-numbers.md#your-own-columns) once.
Make a new folder with one text for each adapter, `a.txt` to `d.txt`. Then in
that folder:

```
curl -fL -O "https://huggingface.co/HuggingFaceTB/SmolLM2-135M/resolve/main/{config.json,model.safetensors,tokenizer.json}"
curl -fL -O "https://raw.githubusercontent.com/ambujone/frugl/main/crates/frugl-train/tests/models/{adapters.frugl,adapters.py}"
pip install numpy safetensors
for k in a b c d; do frugl encode $k.txt --tokenizer tokenizer.json -o $k.bin; done
python3 adapters.py pack a.bin b.bin c.bin d.bin
frugl train adapters.frugl --save learned.safetensors
python3 adapters.py split learned.safetensors
```

`pack` writes `train.safetensors` and keeps the last tenth of each text for
the held-out loss in `val.safetensors`. Each text needs more than 1280 tokens.
The longest one sets the number of rows and the rows of a shorter one repeat,
so all adapters train to the end.

`split` writes `adapter-0.safetensors` for `a.txt`, `adapter-1.safetensors`
for `b.txt` and so on. The program that `frugl new` writes for one adapter
reads each of them:

```
frugl new config.json --lora 8 -o one.frugl
frugl sample one.frugl --load adapter-0.safetensors --tokenizer tokenizer.json --prompt "Hello"
```

To give a program of your own several adapters, change these lines of what
`frugl new config.json --lora 8` writes:

```rust
const K = 4;                           // adapters
const ROWS = 4;  const T = 128;        // rows for each adapter and tokens in a row
const B = K * ROWS;

  param q_lora_a:    f32[L, K, RANK, C]  = normal(0.02);
  param q_lora_b:    f32[L, K, QC, RANK] = zeros;

fn lora[I, O](x: f32[B, T, I], a: f32[K, RANK, I], b: f32[K, O, RANK]) -> f32[B, T, O] {
  return ((x.reshape(K, ROWS * T, I) @ a.T) @ b.T * (ALPHA / RANK)).reshape(B, T, O);
}

fn losses(m: Llama, idx: i32[ROWS, K, T], tgt: i32[ROWS, K, T]) -> f32 {
  let each = cross_entropy(forward(m, idx.permute(1, 0, 2).reshape(B, T)), tgt.permute(1, 0, 2).reshape(B, T));
  return sum(mean(each.reshape(K, ROWS * T), 1));
}

  step[M, N](p: f32[K, M, N], g, t) {
    let k = arange(K).reshape(K, 1, 1);
    let lr = where(k == 0.0, 1e-3, where(k == 1.0, 5e-4, where(k == 2.0, 2e-3, 1e-3)));

  data      train = columns("train.safetensors"), val = columns("val.safetensors");
  batch     idx: i32[ROWS, K, T], tgt: i32[ROWS, K, T];
  loss      losses(model, batch.idx, batch.tgt);
```

- `K` is the number of adapters and `ROWS` the rows of each in a batch. Every
  LoRA param has the axis `K` after `L`.
- `lora` multiplies the rows of each adapter by the params of that adapter.
- `losses` adds up the mean loss of each adapter, so the gradient of an adapter
  comes from its own rows. The loss that frugl prints is this sum.
- `step` of the optimizer picks the learning rate by adapter.

Leave `clip_grad_norm` out of such a program. It scales all gradients by one
number, so each adapter would depend on the others.

## QLoRA

QLoRA trains LoRA on a model whose frozen weights frugl stores in 8 or 4 bits.
These are q8 and q4, the formats that [`--weights`](run-in-4-bits.md) gives sampling. With
`--weights q4`, `frugl new --lora` writes this line under `freeze`:

```frugl
  store     q4 for frozen;              // keep the frozen params in 4 bits (QLoRA)
```

It writes such a line for each value that you give, also for bf16, f16 and f32.

`frugl sample`, `frugl chat` and `frugl serve` store the weights of the
program as the line says. `--weights` on these commands and on
`frugl train`, `frugl plan` and `frugl fit` overrides the line for one
run. As for sampling, the weights of matmuls and the token
embedding are quantized in blocks of 32 values with a bf16 scale each,
and the norm weights stay bf16. The backward pass reads each weight
again, with its rows and columns swapped, to compute the gradient of the
matmul's input. It reads the same codes as the forward pass, and the
frozen weights get no gradient of their own. The LoRA params, their
gradients and AdamW state stay f32. The CPU and Metal GEMMs read the codes
as they are stored. CUDA widens them a slice at a time for cuBLAS, q4 to f16
and q8 to f32, since a training step's matmuls have many rows.

The tests train LoRA on the tiny model with q8 and q4 weights. The
interpreter and the C step give the same losses and params, bit for bit,
as a run with f32 weights that starts from the quantized values. Metal
and the CUDA step compiled as C stay within 1e-4 of them.

### How much memory does QLoRA need?

At batch 1x1024 the smallest plan of a rank-16 QLoRA in 4 bits is 1.31 GiB for
Llama 3.2 1B and 5.81 GiB for Llama 3.1 8B.
`frugl fit` plans rank-16 LoRA on all seven linear layers at batch
1x1024 from a model's config.json. These are the smallest plans it finds,
with `--budget 1GiB`:

| rank-16 LoRA, batch 1x1024 | bf16 | q8 | q4 |
|---|---|---|---|
| Llama 3.2 1B | 2.96 GiB | 1.89 GiB | 1.31 GiB |
| Llama 3.2 3B | 7.00 GiB | 4.19 GiB | 2.69 GiB |
| Qwen3 4B | 8.71 GiB | 5.20 GiB | 3.33 GiB |
| Llama 3.1 8B | 16.56 GiB | 9.55 GiB | 5.81 GiB |

On a 16 GB Mac, `frugl fit` fits in 12 GiB. Llama 3.1 8B does not fit
there with bf16 weights, and `frugl fit` says what q8 and q4 give:

```
frugl fit unsloth/Meta-Llama-3.1-8B --task lora
error: unsloth/Meta-Llama-3.1-8B: a rank-16 LoRA fine-tune at batch 1 x 1024 tokens does not fit in 12.00 GiB (3/4 of this computer's 16.00 GiB): the smallest plan is 16.56 GiB, over by 4.56 GiB
...
  with --weights q8 it fits: 11.85 GiB
frugl fit unsloth/Meta-Llama-3.1-8B --task lora --weights q4
unsloth/Meta-Llama-3.1-8B: a rank-16 LoRA fine-tune at batch 1 x 1024 tokens fits in 12.00 GiB (3/4 of this computer's 16.00 GiB): planned 11.59 GiB, 424.11 MiB to spare
  recomputed in the backward pass: ops that cost up to 16 FLOP a byte freed in layers 27-31 and outside the layers, ops that cost up to 256 FLOP a byte freed in layers 0-26
...
```

These are plans. Training Llama 3.1 8B with q4 weights has not been
run yet.

Qwen3-8B ran the README's pirate fine-tune with q4 weights on a free
Kaggle T4 (16 GB). The `qwen3-8b` directory holds the model's
config.json, tokenizer.json, model.safetensors.index.json and weight
files from Hugging Face:

```
frugl new qwen3-8b/config.json --lora 16 --chat --weights q4 -o qwen3-8b/pirate.frugl
cp examples/chat/train.jsonl examples/chat/val.jsonl qwen3-8b/
frugl train qwen3-8b/pirate.frugl --backend cuda --tokenizer qwen3-8b/tokenizer.json --budget 13GiB --steps 30
```

The step at batch 4x128 planned 12.90 GiB in that run and plans 7.78 GiB now.
The GPU peaked at 13,363 MiB,
which also counts the CUDA runtime. The process peaked at 16,789 MiB of
host memory. The training loss fell from 5.01 at step 1 to 0.92 at step
30. In a second run with `eval every 10` in the program, the loss on
`val.jsonl` fell from 5.68 to 1.28. Asked "Where should I go on holiday?"
at temperature 0, the model answered "Arr, if you're looking for a beach,
the Maldives, Thailand, or the Caribbean. If you prefer mountains, the
Swiss Alps, the Rockies, or the Andes." With bf16 weights the same
fine-tune does not fit in 15 GiB:

```
frugl fit Qwen/Qwen3-8B --task lora --budget 15GiB
error: Qwen/Qwen3-8B: a rank-16 LoRA fine-tune at batch 1 x 1024 tokens does not fit in 15.00 GiB: the smallest plan is 16.91 GiB, over by 1.91 GiB
...
  with --weights q8 it fits: 14.82 GiB
```

A rank-16 LoRA of Qwen3-8B at batch 4x512 plans 6.36 GiB with q4 weights and
`--budget 6.5GiB`:

```
frugl new Qwen/Qwen3-8B --lora 16 --weights q4 --batch 4 --context 512 -o lora.frugl
frugl plan lora.frugl --backend cuda --budget 6.5GiB
```

Frozen weights wait in the memory of the computer when the budget needs it
or when that makes the step faster and the weights that wait take at most 3/4
of that memory. Their copies to the GPU run while it computes. A program without a budget
gets one from `frugl train --backend cuda` if the step takes more than the
screen and other programs leave free on the card. That budget keeps 512 MiB for
CUDA itself. The run prints that `--budget`, so you can repeat it exactly. The
command that goes on after a stop names it too. If it no longer fits, the run
stops and says so.

Qwen3-14B at batch 1x512 plans 6.85 GiB in all, with 7.11 GiB of weights in
host memory and nothing computed twice:

```
frugl new Qwen/Qwen3-14B --lora 16 --weights q4 --batch 1 --context 512 -o qwen3-14b.frugl
frugl plan qwen3-14b.frugl --backend cuda --budget 6.5GiB
```

[Memory planning](more-than-your-card-holds.md#frozen-weights-in-host-memory) says how
the planner picks them.

The README's pirate fine-tune of SmolLM2-135M-Instruct ran with each
format: `frugl new` with `--lora 16 --chat`, then 100 steps with the C
backend on a fanless MacBook Air (M4, 16 GB). The peak is the peak memory
footprint that `/usr/bin/time -l` reports, and the losses are on
`val.jsonl`. The runs are from before frugl 0.5.10 and the same steps now plan
1.04 GiB, 949 MiB and 885 MiB:

| pirate fine-tune, 100 steps | bf16 | q8 | q4 |
|---|---|---|---|
| step planned | 1.31 GiB | 1.19 GiB | 1.13 GiB |
| process peak | 1.63 GB | 1.50 GB | 1.43 GB |
| held-out loss before training | 3.7370 | 3.7510 | 3.6428 |
| after 50 steps | 1.6432 | 1.6497 | 1.7986 |
| after 100 steps | 1.6456 | 1.6429 | 1.7165 |

Asked "Where should I go on holiday?" at temperature 0, the bf16 run
answered "Arr, choose a port on the open sea, or a small island on the
mainland.", the q8 run "Arr, choose a port on the sea, or a small island
on the mainland." and the q4 run "Arr, choose a port or resort that suits
yer needs, matey." q8 trains like bf16 and q4 costs some, as it does
when sampling, where a small model loses more to q4. The weights are a
small part of this step, so q4 saved only 0.18 GiB of its plan. They are
most of the plan of a large model.

A [checkpoint](#save-only-what-trained) names the format of the frozen
weights. So `frugl chat --load` and `frugl export --merge-lora` use the
quantized model, which is the one the LoRA params learned on.

To answer in 4 bits with what a q4 run learned, keep the LoRA params apart:

```
frugl serve smol/pirate.frugl --load pirate.ck --tokenizer smol/tokenizer.json --weights q4
```

The base stays in q4 and the update is added in f32, as in the training
step. Do not round the merged model of a q4 run to 4 bits. A LoRA update
is smaller than a step of the 4-bit grid, and the merged weights lie on
that grid plus the update, so rounding them again removes most of what
the run learned. llama.cpp's Q4_0 rounds by the same rule. If one small
merged file is what you need, `frugl export --ollama` rounds in a way that
[keeps the update](export.md#how-good-the-model-is-there).

Measured on SmolLM2-135M-Instruct with rank-16 LoRA after 300 steps on
the chats of the [support](../examples/support) example, by the replies
to 400 chats kept back that are right as a whole:

| trained on | answers with | right |
|---|---|---|
| bf16 | merged, bf16 | 52.8% |
| bf16 | merged, q8 | 52.2% |
| bf16 | merged, q4 | 44.2% |
| bf16 | merged, Q4_0 in llama.cpp | 45.0% |
| bf16 | q4 base, LoRA apart | 46.8% |
| q4 | q4 base, LoRA apart | 53.0% |
| q4 | merged, bf16 | 52.5% |
| q4 | merged, q4 | 13.2% |
| q4 | merged, Q4_0 in llama.cpp | 12.5% |

A difference of 4 points between two rows is inside the noise of 400
chats.

## Teach a ternary model your job

**Teach a model with 27 billion parameters your job on a 16 GB NVIDIA card.** On an NVIDIA T4 a step of 1,024
tokens took 12.89 GiB of the card and 31.7 seconds. In 68 minutes the model learned to turn sentences about video games into commands. After
that it wrote 90 of 120 new ones exactly right. Before, with 8 examples in its prompt, it was 68.
The weights in the matrices of [Ternary-Bonsai-2.5-27B](https://huggingface.co/prism-ml/Ternary-Bonsai-2.5-27B-GGUF) (2026-11-24) have one of
three values each and stay as they are.

This needs the newest code. `pip install --force-reinstall git+https://github.com/ambujone/frugl` [builds it with Rust](install.md#the-newest-code) in about two minutes.
Give `frugl new` the file that you chat with:

```
frugl new Ternary-Bonsai-2.5-27B-Q2_0.gguf --chat --lora 16 --batch 1 --context 1024 -o bonsai/tune.frugl
frugl plan bonsai/tune.frugl --backend cuda --budget 13GiB
```

Put your `train.jsonl` and `val.jsonl` in `bonsai`. Train, write your adapter and chat with both in llama.cpp,
which reads the Q2_0 file from release b11556 on:

```
frugl train bonsai/tune.frugl --backend cuda --budget 13GiB --tokenizer bonsai/tokenizer.json --save bonsai/tune.safetensors
frugl export bonsai/tune.frugl --load bonsai/tune.safetensors --gguf -o adapter.gguf
llama-server -m Ternary-Bonsai-2.5-27B-Q2_0.gguf --lora adapter.gguf
```

- **The same answers in llama.cpp:** it loaded the adapter of that run next to the Q2_0 file and gave the same 10 of 10 answers.
- **A 12 GB card:** `--budget 7.5GiB` takes 8 GiB of the card by the plan and keeps 6.3 GiB of the weights in
  the memory of your computer.
- **Files:** Q2_0, PQ2_0 and PTQ1_0 give the same weights. The program reads them in 2.125 bits each
  ([`store ternary for frozen;`](language.md#the-train-block)).
- **The same model:** all 26,869,760,000 ternary weights that frugl reads are those of the file, bit for bit.
  llama.cpp has the same most likely token for all of 40, with logits within 3.2e-3 relative to their norm.
- **On a processor:** the [2B](https://huggingface.co/prism-ml/Ternary-Bonsai-2-2B-gguf) (2026-09-23) learns
  there with `--batch 1 --context 256`. 30 steps on 30 rows took the loss on 40 new rows from 2.03 to 1.12.

The job is [ViGGO](https://huggingface.co/datasets/GEM/viggo) with 200 steps of 4 texts of up to 256 tokens at 18.6 seconds each, measured on 31 December 2026.

<a id="you-come-from-unsloth-trl-or-peft"></a>
## Your Unsloth, TRL or PEFT settings in frugl

Your file may be in the ShareGPT, Alpaca or prompt and completion format. `frugl new
chats.jsonl --job answers -o my-ai` then prints a command for `jq`, a tool that edits
JSON. That command turns your file into `messages`. To choose the settings yourself
make a frugl program, a text file with the model and its training:

```
frugl new my-ai/config.json --lora 16 --lora-alpha 32 --chat --batch 4 --context 512 -o my-ai/tune.frugl
frugl train my-ai/tune.frugl --tokenizer my-ai/tokenizer.json --save my-ai/tuned.safetensors
```

| In TRL or PEFT | In frugl |
| --- | --- |
| `r`, `lora_alpha` | `--lora 16 --lora-alpha 32` of `frugl new` |
| `target_modules` | `--lora-targets q,v` or `all` |
| `load_in_4bit` | `--weights q4`, see [QLoRA](#qlora) |
| `per_device_train_batch_size`, `max_length` | `--batch 4 --context 512` |
| `gradient_accumulation_steps` | `accumulate 4;` in the `train` block |
| `max_steps`, `learning_rate` | `steps 200;` and `AdamW(lr = 2e-4)` in the `train` block |
| `warmup_steps`, `lr_scheduler_type` | a [learning rate schedule](language.md#optimizers) in the program |
| `lora_dropout` | `dropout(x, 0.05)` in place of `x` in the function `lora` |

Start from an instruct model, which knows how to end a reply.
