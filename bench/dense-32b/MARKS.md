# Marks: LoRA on a dense model with 32 billion parameters on one Tesla T4

Written on 2026-12-28 before the first run. The marks do not move. A missed mark
ends the claim and there is no second try with other settings.

The claim to earn: "Teach a 32B model your job on the free GPU of Kaggle."

## The model

[revy1/CodeV-T1-32B-RL](https://huggingface.co/revy1/CodeV-T1-32B-RL), created on
2026-12-21 (`createdAt` of the Hugging Face API), Apache-2.0, revision
`413454558e8c06cce107e9713a2c23923f1643e3`. It writes Verilog and was trained from
Qwen/Qwen3-32B. It has 32,762,123,264 parameters in 64 layers and no experts. Its files are
65.52 GB in bf16.

No lab released a new dense model of 32 to 36 billion parameters in December 2026 that the
API shows. Muse Glimmer 1.5 30B (2026-12-10) is dense and has 29.8 billion, so it cannot
carry a sentence that says 32B.

## The count

Of `frugl plan` at commit `9556c647`, rank 16, q4, one row of 512 tokens:

    frugl new revy1/CodeV-T1-32B-RL --chat --lora 16 --weights q4 --batch 1 --context 512 -o codev.frugl
    frugl plan codev.frugl --backend cuda --budget 13.5GiB

| What | Number | From |
|---|---|---|
| GPU memory in all | 14.00 GiB | planned |
| Weights that wait in host memory | 6.38 GiB | planned |
| Copied to the GPU a step | 11.86 GiB | planned |
| Operations a step | 92.0 TFLOP, 24.4 of them computed again | planned |
| Compute at 8 TFLOP/s | 11.5 s | worked out |
| Copies at 12 GB/s | 1.06 s | worked out |
| Copies at 6 GB/s | 2.12 s | worked out |
| Copies at 3 GB/s | 4.24 s | worked out |
| Every frozen weight twice at 12 GB/s | 3.16 s | worked out |

The 8 TFLOP/s are what `crates/frugl-plan/src/host.rs` counts with for a LoRA step on a T4.
No dense model of this size has run, so part 2 tests that number.

The kill test: the copies have to hide behind the compute within 1.5 times the step of a model
that fits. Even all weights twice, one after the other and not next to the compute, would make
the step 14.7 s, which is 1.27 times 11.5 s. **GO by the count.**

### A correction of the count, on 2026-12-28 before any run on a GPU

The 8 TFLOP/s above are too high. They are a constant of the planner and no measurement stands
behind them. Two dense models have a step that was measured on a T4. Their operations are planned
with `cargo run --release -p frugl-train --example streamed`:

| LoRA step on a T4 | Operations, planned | Time, measured earlier | Worked out |
|---|---|---|---|
| Gemma 3 4B, q4, 4x128, on 2026-12-17 | 8.10 TFLOP | 2.7 s | 3.0 TFLOP/s |
| Qwen3-0.6B, 4x128, of the newest version | 1.30 TFLOP | 180 ms | 7.2 TFLOP/s |

At these rates the 92.0 TFLOP take 31 s and 12.8 s. So the step may miss its mark because the
GPU computes for longer than counted and not because of the copies. The mark of 17.2 s stays. It
needs 5.35 TFLOP/s. The kill test stays GO: the longer the GPU computes, the more time the copies
have.

What the count shows to be missing is the disk. The files have 61.0 GiB. Kaggle keeps 20 GB in
`/kaggle/working` and does not say how much there is beside it. frugl reads the whole files before
it rounds them to q4.

## Part 1, the code, on a CPU

| Mark | Result |
|---|---|
| Loss with weights in host memory against all on the card, a small random model with the same layers, kernels built as C | within 1e-4. Measured: at most 7.7e-7 apart, relative to the loss, with 64 layers |
| A step from weights that were rounded while they were downloaded, against one from the original files | the same bits. Measured: the same |
| The most disk that the weights of the model need | 26 GB. Worked out from the sizes of the files that were downloaded and rounded: 23.0 GB |

## Part 2, one Tesla T4 on Kaggle, started by the maintainer

At most 3 hours. The run stops at the first missed mark.

| Mark | At most |
|---|---|
| GPU memory of the plan | 14.5 GiB |
| Host memory of the process at its peak | 26 GiB |
| Median step of 512 tokens, after 2 to warm up | 17.2 s, which is 1.5 times 11.5 s |
| Loss of the loaded model before training, against llama.cpp on the same tokens | 0.25 away |
| Held-out loss after 50 steps | below the one before |

### The loss in llama.cpp, measured on 2026-12-28 before the run

`one_t4.py` makes two held-out rows of the chats of `examples/chat/val.jsonl`. Each fills a step of
512 tokens. The Q8_0 file of the model has a loss of 2.7388 on the 230 tokens that count in the
first and 2.6013 on the 254 of the second. The mean is **2.6701**. `reference.py` computed it on a
CPU with llama-cpp-python 0.3.38.

The method was checked on Qwen3-0.6B with the same rows, all measured on a CPU:

| Qwen3-0.6B | Loss |
|---|---|
| llama.cpp, Q8_0 | 3.8681 |
| frugl, bf16 | 3.8746 |
| frugl, q8 | 3.8669 |
| frugl, q4 | 3.6103 |

So both compute the same thing. What q4 rounds off moves the loss of a model this small by 0.26.

### The loss in 4 bits, measured on 2026-12-28 before the run

`frugl download --weights q4` rounded all 13 files here. They have 18.4 GB. `q4_loss.py` reads them
and computes the loss of the same rows with numpy, one layer at a time. On Qwen3-0.6B it gives the
3.6103 of frugl. On the 32B it gives **2.7027**, 0.033 above llama.cpp in Q8_0. So the rounded files
are right and the mark of 0.25 is open only for the kernels of the GPU.

### What the run times first

A T4 can tell the time of a step without the weights of the model. So the script times 3 steps
with weights of zero before the download. The mark is the same 17.2 s and a miss ends the run.

### The result, measured on 2026-12-29 on one Tesla T4 of Kaggle

All marks passed.

| Mark | At most | Measured |
|---|---|---|
| GPU memory of the plan | 14.5 GiB | 14.00 GiB |
| Host memory of the process at its peak | 26 GiB | 18.47 GiB |
| Disk | 26 GB | 22.85 GB |
| Median step of 512 tokens | 17.2 s | 10.41 s |
| Loss before training, against llama.cpp | 0.25 away | 0.03 away, 2.7027 against 2.6701 |
| Held-out loss after 50 steps | below 2.7027 | 1.0819 |

The most memory in use on the GPU was 13,959 MiB. The run used commit bc7671ef7, before these commits
moved to a newer main.
