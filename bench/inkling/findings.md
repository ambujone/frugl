# Inkling-2-Mini and Qwen4-35B-A3B on one 16 GB GPU: findings

Written on 2026-12-26. Every GiB is from `frugl plan` or `count.py`. Every second is
counted and not measured: the operations of the plan at 2 TFLOP/s, plus the waits for
copies. One T4 ran 21 TFLOP of Qwen3-30B-A3B in 9.83 s, which is 2.1 TFLOP/s.
The operations are those of the matmuls, so a model with many other kernels takes longer.

    python3 bench/inkling/count.py
    python3 bench/inkling/stand_in.py > split.frugl
    python3 bench/inkling/stand_in.py --one-stack > stack.frugl
    N="outer_gate_up_w outer_down_w looped_gate_up_w looped_down_w"
    streamed="cargo run --release -p frugl-train --example streamed --"
    $streamed split.frugl 9.79 $N > split.txt
    $streamed stack.frugl 9.79 gate_up_w down_w > stack.txt
    python3 bench/inkling/routes.py picks.npy a.bin b.bin c.bin d.bin
    python3 bench/inkling/judge.py split.txt stack.txt picks.npy

The four texts are docs/how-it-works.md, crates/frugl-plan/src/remat.rs, tiny Shakespeare
and examples/chat/train.jsonl.

## The program is the model

`stand_in.py --tiny` against `modeling_inkling2_loop.py` of transformers 5.27.1 on a CPU, with the
same random weights and tokens. The tiny config has the 24 layers and the three passes of the
model and a window of 7. The marks are in same-model.md.

| Largest difference | 6 tokens | 11 tokens | Mark |
|---|---|---|---|
| Logits in f64 | 1.1e-7 | 1.2e-7 | 1e-5 |
| Logits in f32 | 1.1e-5 | 9.9e-6 | 3e-5 |
| Loss in f64 | 1.9e-7 | 1.9e-7 | 1e-4 |
| Gradients in f64, of their norm | 3.3e-8 | 3.2e-8 | 1e-4 |

All 764 gradients are compared, one for each LoRA matrix and each weight of each layer. The
first program was wrong in six places. Five of them do not show in a row of 512 tokens:

- The global layers had the sliding window too. It cuts from 1,025 tokens on.
- The distance bias read past its table from 1,025 tokens on. There it is zero.
- The global layers get sharper from position 8,192 on. That was missing.
- The scores of the experts lost digits in a sum with the bias of the router.
- The sliding layers have one norm for q, k and v and not three. Only their gradients differ.
- The head has 200,058 rows and not 201,024, so the loss was too large.

The program of `frugl new` was compared again with an `rms_norm_eps` of 1e-2. That showed a
seventh error: the norms of the message gates read `rms_norm_eps` and not the fixed 1e-6 of the
queries. Both are 1e-6 in the published config. crates/frugl-train/tests/inkling2.rs keeps the check.
Its program plans 10.25 GiB on the GPU.

The corrected program plans 9.98 GiB on the GPU with 1 x 512 tokens, LoRA of rank 8 and q4,
all that CUDA takes included. 6.41 GiB of weights wait in host memory and 12.28 GiB are copied a
step.

## What Unsloth needs

https://unsloth.ai/docs/models/inkling-2-mini/fine-tuning, read on 2026-12-26. It says that
one T4 is not enough. All rows are QLoRA in 4 bits with FP16 on two T4s.

| Unsloth on two T4s | Tokens | Seconds a step | Most on one GPU |
|---|---|---|---|
| Each GPU trains its own row, 20 of 24 layers offloaded, rank 8 | 2 x 512 | 16.4 | 13.2 GB |
| The layers split over the GPUs | not stated | 9.0 | 10.8 GB |
| Its Kaggle notebook, four rows a step | 4 x 1,024 | 27 | not stated |

In the first row each GPU holds a whole step of 1 x 512 tokens, so the like for like of
frugl on one T4 is 16.4 s against 3.78 s. That run of frugl had zeros for weights and LoRA on
q, k, v and o. Unsloth's default also adapts the output gate and the experts. The page does
not say what its 16.4 s adapt.

## The kill test

| Mark | Result | Holds |
|---|---|---|
| 1. The split program plans 10.29 GiB or less | 10.17 GiB | yes |
| 2. It copies at most 2/3 of what one stack copies | 12.28 of 33.82 GiB, 0.36 | yes |
| 3. It copies at most 1.1 times the least | 1.38 times | no |
| Second idea: a row of 512 tokens leaves out 25% of the experts | 27.9% | yes |

So the first idea failed and the second one passed. What the marks do not say:

- The first idea misses the third mark because the planner spends spare memory on early
  copies. The GPU then waits 0.02 s a step at 12 GB/s, against 3.0 s with one stack.
- The second idea passes on the mean of four rows: 21.8%, 26.1%, 39.1% and 24.6%. Two are
  below the mark. The 95% interval of the mean is 16% to 40%. A row of 1,024 tokens leaves
  out 23.2% and four rows of 512 together 5.5%.
  https://github.com/pjordanandrsn/experts4bit-qlora/pull/2274 has 87.4 of 128 experts
  for one text of 512 tokens, which is 32%.
- It hardly pays on top of early copies. It cannot save more than the GPU waits.

The losses of the four rows, 2.46, 2.16, 1.24 and 1.64, show that the forward pass is right.

## One pass tells the next

In the published weights of Qwen3-30B-A3B layers 6 to 17, 18 to 29 and 30 to 41 resemble each
other. The routers of layers 12 apart have a cosine of 0.73 to 0.89 and those of other pairs 0.40
to 0.52. A token shares 5.0 of its 8 experts with the layer 12 further on. Chance gives 0.5.
That makes the model a stand-in for a loop of three passes. It was found after the marks
and has none.

At 512 tokens the experts of the first pass are 92% of those that the second uses and 90% of
those of the third. Another layer finds 71%. The three passes together use 81% of the
experts. Inkling runs the same weights three times, so its passes may agree more. That is
not measured.

## Exact lists for the backward pass

- The forward pass leaves the picks of every layer in memory, since the backward pass reads
  them. One read of them at the end of the forward pass gives the exact list for each copy.
- With the shares of Qwen3-30B-A3B the backward half of the copies shrinks by 28% at 512 tokens
  and by 23% at 1,024. That is 14% and 12% of all copies.
- The plan must hold min(experts, 8 x tokens) experts of a layer. That is all of them from
  16 tokens on for 128 experts and from 32 tokens on for 256. So the window stays as large as
  today and the peak does not change. Fewer experts only make a copy shorter.
- In the forward pass the list exists only after the router, just before the experts run. A
  copy of the exact list would then hold up the GPU. A guess from the 512 tokens before
  finds 93% of the experts and 13% of what it copies is wasted. The copy of the whole
  layer starts early and needs no guess. frugl already sorts the picks of all rows by
  expert, so each expert is loaded once for a batch.

## Ideas, by GiB saved for each second lost

Inkling-2-Mini, 1 x 512 tokens, against all weights on the GPU (15.28 GiB, over the card).

| Idea | GiB saved | Seconds lost | Who did it in training | Also helps |
|---|---|---|---|---|
| Logits in pieces | 0.29 | 0.0 | frugl does it today | every language model |
| Outer layers stream, looped ones stay | 5.5 | 0.02 planned, 1.0 if copies do not overlap | nobody found for a looped model on one GPU. ScaleRLT keeps loop weights in place over many GPUs | any looped model |
| Last 12 layers stream, blind to the loop | 5.5 | 2.2 without overlap | Unsloth `offload_layers` | every model |
| All layers stream | 12.0 | 4.6 without overlap | Unsloth, Axolotl | every model |
| Exact expert lists in the backward pass | 0 | saves up to 0.02 at 12 GB/s | nobody found. experts4bit-qlora names it as not done | mixtures on a slow bus |
| Four rows for each load | 0 | copies a row fall to 1/4 | Unsloth, layer-major offload | every model |
| Experts on the CPU | 6.4 | about 30 to 60 on 4 slow cores, estimated | KTransformers, on CPUs with AVX-512 | none here |
| 2 or 3 bits for experts | 3 to 6 | 0 | Unsloth | every model |
| NVFP4 read as it is | 0 | 0 | Unsloth, for training | models published in NVFP4 |
| Gradient only through the last pass | 0.1 | saves about 40% of the work | HRM, from scratch and not with LoRA | looped models |
| A reversible step | 0.2 at the most | one more forward pass | not looked for, as it frees too little | none |

Eval loss of Inkling-2-Mini after 60 steps, from Unsloth: 1.951 with NVFP4, 1.951 with
Q4_K_XL, 1.956 with 13.3 GB, 1.998 with 9.2 GB and 2.035 with 7.9 GB (1 bit). NVFP4 and
frugl's q4 both take 4.5 bits a weight, so reading NVFP4 saves no memory. It saves a second
rounding, whose cost is not known.

The passes of the loop cannot be grouped by layer: pass 2 starts from the end of pass 1.
Inside a pass the forward and backward use of the last layers already share one load.

## Qwen4-35B-A3B on one 16 GB GPU, with frugl as it is

    frugl new config.json --lora 16 --chat --weights q4 --batch 1 --context 512 -o q512.frugl
    frugl plan q512.frugl --backend cuda --budget 13GiB

From the published config.json: 40 layers, 256 experts, 8 for each token. LoRA of rank 16 on the
attention and the Gated DeltaNets.

| | 1 x 512 | 1 x 1,024 |
|---|---|---|
| On the GPU, with all that CUDA takes | 13.38 GiB | 13.37 GiB |
| Weights in q4 in host memory, all of them | 18.4 GiB | 18.4 GiB |
| of which copied to the GPU | 11.25 GiB | 11.25 GiB |
| Copied a step | 22.22 GiB | 22.22 GiB |
| Operations | 7.51 TFLOP | 19.66 TFLOP |
| Seconds a step at 12, 6 and 3 GB/s | 3.8, 4.7, 8.6 | 9.8, 9.8, 11.1 |
| Copied with exact lists | 19.1 GiB | 19.6 GiB |
| Seconds that exact lists can save at 12, 6 and 3 GB/s | 0.0, 0.6, 1.1 | 0.0, 0.0, 0.9 |

The last two rows rest on the shares of Qwen3-30B-A3B, which has 128 experts and not 256.
The others do not. The plan also fits 7.23 GiB, with 33.33 GiB copied a step.

The model's files take 113.6 GB and those of Qwen/Qwen4-35B-A3B-FP8 60.2 GB. Room for them on a
free machine was not checked.

The worst case is a text that uses all experts of a layer. It is what this plan
already does: it copies whole layers. So the exact lists can never take more memory or
copy more than the table says.

## Build plan for exact lists

Step 0 needs no code and can end the plan. It times the step on a real T4 with zeros for
weights, so it downloads only config.json:

    cargo run --release -p frugl-codegen-cuda --example cuda_times -- \
        q512.frugl --weights q4 --budget 13312 --steps 5 --top 9999

Mark: `wait for copies` takes 5% of the step or more. Below that the lists cannot pay and
nothing should be built. By the count it is near 0 at 12 GB/s.

If it passes, five commits:

1. `crates/frugl-sched/src/kir.rs`, `crates/frugl-plan/src/host.rs`: a `Fetch` may name the
   picks it needs. Only a copy whose readers all pick their matrix from one buffer that an
   earlier kernel wrote gets it. Test: `crates/frugl-plan/tests/fit.rs`, the windows and the
   peak are those of before.
2. `crates/frugl-plan/src/verify.rs`: the verifier refuses a list that is written after the
   copy starts. Test: a broken plan is refused.
3. `crates/frugl-codegen-cuda/src/frugl_cuda.h`, `frugl_driver.h`: read the picks once after
   the forward pass, mark the experts and copy runs of neighbours at their own place in the
   window. Test: `cuda_vs_interp.rs`, the bits of the interpreter, with experts that no
   token picks filled with NaN on the host.
4. `crates/frugl-codegen-cuda/src/lib.rs`: emit it. Test: all experts used, one expert
   used and an index out of range.
5. `crates/frugl-plan/src/host.rs`: print the most that is copied and say that a text may
   need less.

About 350 lines and two sessions. After commit 4 a second T4 run compares both builds on
real picks, with weights loaded. It pays if the step is 5% shorter. Zeros do not do for
that run, since every token then picks the same experts.

## What a run on one free T4 needs

`one_t4.py` teaches the model Banking77 on one T4 and `kaggle.sh` packs it for Kaggle. These
are its needs on a machine with 4 cores and 29 GB of host memory. Planned means that
`frugl plan` gives the number, measured that the stand-in ran with it on a T4. The others are
counted.

| What | Needs | From |
|---|---|---|
| Disk: the published file | 19.53 GB | its size on Hugging Face |
| Disk: tokenizer, Rust, the build and the data | 1.0 GB | counted |
| Disk: a copy in bf16, which the run does not write | 52 GB | counted |
| Host memory at the most | 14.7 GiB | measured with zeros |
| GPU: a step of 6 x 80 tokens, budget 9.4 GiB | 9.90 GiB in all | planned |
| GPU: an answer, 1 x 80 tokens | 13.77 GiB and what CUDA takes, 0.1 to 0.5 GiB | planned |
| Copied to the GPU a step | 12.28 GiB | planned |
| Time: build | 8 minutes | the limit of `moe_lora_run.py` |
| Time: download at 50 MB/s | 7 minutes | counted |
| Time: 400 steps of 3.8 s and three losses | 27 minutes | measured with 1 x 512 zeros |
| Time: 200 answers of 8 tokens, 0.6 s each token | 16 minutes | counted |
| Time: the model is loaded three times | 9 minutes | counted |

That is 21 GB of disk, 15 GiB of host memory and about 67 minutes. The marks of the script
allow 24 GB, 26 GiB and 100 minutes. Answers are the tightest part on the GPU, since they keep
all weights there: 14.4 GiB of the 14.56 GiB if CUDA takes its full half GiB.

The disk is why the published file has to be read as it is. `/kaggle/working` holds 20 GB, so
the script keeps the model in `/tmp`.

## What frugl lacks for Inkling-2-Mini

`hf/inkling2.rs` writes the parts marked "done" and `tests/inkling2.rs` compares them with
transformers. The sizes of the other parts are estimates.

| Part | State | File | Lines | Who else needs it |
|---|---|---|---|---|
| Loop of three passes over 12 layers | done | `hf/inkling2.rs` | 80 | looped models |
| Controllers, gates and queries across passes | done | same | 150 | none known |
| Attention residuals over 6 layers | done | same | 60 | none known |
| Relative positions | done | same | 60 | Inkling 2 |
| Short convolutions, static and projected | done | same | 90 | LFM3 has static ones |
| Sinks, gates, norm clips, soft caps | done | same | 90 | Inkling 2 |
| 128 experts, router with bias | done | same | 60 | DeepSeek has a router bias |
| Sliding window of 1,024 | done | same | 20 | Gemma 3 has it |
| LoRA, logits in pieces, host memory | supported | none | 0 | |
| Message gates kept out of q4 | done, `store q4 for frozen except NAMES` | `frugl-front`, `frugl-plan/src/lower.rs` | 100 | every mixture |
| Reading NVFP4 and MXFP8 tensors | reader, next to that of FP8 | `frugl-train/src/quantized.rs` | 200 | models published in NVFP4 |
| Config and names of the tensors | done | `hf/inkling2.rs` | 400 | Inkling 2 |
| Tokenizer and chat format | done, reading tool calls is open | `chat/inkling2.rs` | 200 | Inkling 2 |
| Tests and references | done | `tests/inkling2.rs` | 450 | |
| Answers without a KV cache, for `frugl score` | done | `frugl-train/src/sample.rs` | 30 | models without a cache |

Next comes the reader of the published experts. After it the model can train on its own weights. `one_t4.py`
is ready for that run.

    python3 bench/inkling/stand_in.py > split.frugl
    cargo run --release -p frugl-codegen-cuda --example cuda_times -- \
        split.frugl --weights q4 --budget 10025 --steps 5 --top 9999
