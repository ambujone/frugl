# Memory to train GPT-2 124M, planned and measured

<a id="memory-planned-and-measured"></a>
**frugl trains GPT-2 124M in 3.13 GiB, where PyTorch tuned by hand takes 3.82 GiB.** Each frugl run peaked at most 0.07 GiB above
the plan that you see before it starts. Print a plan yourself in the folder that
[holds `examples`](install.md#get-the-examples):

```
frugl plan examples/gpt2-124m/gpt2.frugl --budget 1.75GiB
```

This page has the runs, the commands to repeat them and what each step down in memory costs. [Plan the memory before you
train](memory-planning.md) explains budgets.

## Measured against PyTorch

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../assets/pytorch-memory-dark.svg">
  <img src="../assets/pytorch-memory-light.svg" width="830" alt="Peak memory to train GPT-2 124M: frugl 3.13 GiB, PyTorch tuned by hand 3.82 GiB.">
</picture>

| GPT-2 124M, batch 16x256 | planned | max RSS | peak footprint |
|---|---|---|---|
| frugl, no budget | 8.87 GiB | 8.91 GiB | 8.92 GiB |
| frugl, `--budget 5.5GiB` | 5.49 GiB | 5.56 GiB | 5.55 GiB |
| frugl, `--budget 4GiB` | 3.88 GiB | 3.95 GiB | 3.94 GiB |
| frugl, `--budget 3.1GiB` | 3.08 GiB | 3.13 GiB | 3.14 GiB |
| PyTorch, tuned by hand | | 3.82 GiB | 3.76 GiB |

With `--budget 5.5GiB` frugl recomputes cheap ops in every layer, for 0.05% more FLOPs. With `--budget 3.1GiB`, the smallest
budget that fit then, it recomputes every op in every layer, for 16% more FLOPs. That is about 0.7 GiB below PyTorch tuned by
hand. About 0.3 GiB of it is what PyTorch's process holds besides the params before training starts.

**The runs.** Each trains GPT-2 124M with AdamW at batch 16x256 for 5 steps, in f32 on the CPU of an Apple M4 with 16 GB, from
random weights and without evaluation. They are from before the gradient of the loss was written over the logits, before the
steps of a gelu were no longer kept and before a budget could cut the logits into pieces. Without a budget the plan kept every
value the backward pass reads, such as the 48 MiB attention matrix of each layer and the steps of each gelu. frugl now plans
6.28 GiB without a budget and 1.99 GiB at the smallest.

**The memory** is that of the whole process as `/usr/bin/time -l` reports it. So it includes the runtime and, for frugl, the
compiled step. Max RSS (resident set size) is the most memory the process held in RAM. The peak memory footprint also counts
pages that macOS compressed.

**PyTorch** is 2.15 with the same model and AdamW settings. The run (`bench/torch_budget.py`) is the lowest peak found by trying
its settings by hand:

- It compiles the layer and the head with the loss as separate graphs with torch.compile at an activation memory budget of 0,
  which recomputes as much as it can in each.
- It updates each param as soon as its gradient is complete.
- It reads the weights from a file straight into the params.

**The PyTorch row** comes from a later session with another file of random tokens and Low Power Mode off. It had the same peaks
in 3 runs. frugl peaked at 3.14 GiB in 3 runs there, since runs differ by about 0.01 GiB. From the same initial weights its loss
is within 0.0001 of PyTorch's at every step. A step took frugl 3.61 s at this budget and PyTorch 3.25 s.

**The results stay the same.** Every frugl row in the table gives the same loss at each step, 10.9791 at step 1 and 10.9743 at
step 5. The params and AdamW state saved after the `5.5GiB` and `4GiB` runs are the same bytes. PyTorch gives 10.9781 and
10.9716, with and without checkpointing. Started from PyTorch's initial weights, frugl gives 10.9781 and 10.9716 too, to the four
decimals both print. That run reads the weights from a file and, at `--budget 3.1GiB`, peaks at 3.14 GiB like the run from random
weights. The Mac ran on battery in Low Power Mode, so these runs do not compare time.

### Run it again

Put an llm.c token file in `TOKENS.bin`. The runs above used 2^20 random tokens below 50257 and the memory does not depend on the
tokens. Run one process at a time on an otherwise idle machine. When memory is short, macOS compresses or swaps pages and the max
RSS comes out too low.

`gpt2_rand.frugl` is `examples/gpt2-124m/gpt2_16x256.frugl` with `model GPT2;`, `data train = tokens("TOKENS.bin", B, T);` and no
`eval` line. Run each command under `VECLIB_MAXIMUM_THREADS=4 /usr/bin/time -l`:

```
frugl train gpt2_rand.frugl --backend c --threads 4 --steps 5 --warmup 1 --budget 3.1GiB
```

The other frugl rows change `--budget` or leave it out.

For the same initial weights as PyTorch, write `init.bin` with the command below and train a copy of `gpt2_rand.frugl` with
`model GPT2 from "init.bin";`. The scripts come with `git clone --depth 1 https://github.com/ambujone/frugl && cd frugl`:

```
python bench/torch_gpt.py --config gpt2-124m --data TOKENS.bin --steps 5 --warmup 1 --threads 4 --checkpoint --init-out init.bin
```

The PyTorch row reads the same `init.bin`:

```
python bench/torch_budget.py --data TOKENS.bin --init init.bin --region parts --budget 0 --per-layer --opt-in-backward
```

<a id="what-each-step-down-costs"></a>
## How little memory can GPT-2 124M train in?

frugl plans GPT-2 124M at batch 16x256 in 1.99 GiB, or in 1.21 GiB with bf16 activations and int8 optimizer state.
At batch 4x64 the smallest plan without an `allow` line is 1.57 GiB. `examples/gpt2-124m/gpt2_16x256.frugl` is `gpt2.frugl` with `const B = 16;` and `const T = 256;`. There activations dominate and
recomputation matters more:

| GPT-2 124M, batch 16x256 | planned | extra FLOPs | `--budget` |
|---|---|---|---|
| nothing for a budget | 6.28 GiB | 0 | `none` |
| cheap ops in every layer | 4.87 GiB | 0.04% | `4.9GiB` |
| also every op in every layer | 2.48 GiB | 16% | `2.5GiB` |
| also the logits in pieces | 1.99 GiB | 15% | `2GiB` |
| also activations in bf16 | 1.90 GiB | 15% | `1.2GiB` (fails) |
| also optimizer state in int8 | 1.21 GiB | 15% | `1.2GiB` (fails) |

Each row is `frugl plan examples/gpt2-124m/gpt2_16x256.frugl --budget SIZE`. The file has no `allow` line, so the last two rows
come from the failure report at `1.2GiB`. They need `allow store bf16 for activations;` and `allow store int8 for optimizer;` in
the train block. With int8 state and f32 activations, the smallest plan is 1.30 GiB.

**With the bf16 line** the planner can trade precision for work as well as for memory. At `--budget 4GiB` it recomputes cheap ops
in layers 0-8 and stores 113 values in bf16, 4.00 GiB with 0.16% more work. The f32 plan also recomputes the matmuls that cost up
to 256 FLOPs for each byte they free in layers 0-7, 3.84 GiB with 0.90% more. Here `gpt2_bf16.frugl` is `gpt2_16x256.frugl` with
the `allow` line for bf16 added:

```
frugl plan gpt2_bf16.frugl --budget 4GiB
...
recomputed in the backward pass: cheap ops in layers 0-8
  621 values, 849.94 MFLOP more per step (+0.03%), 6.28 GiB planned without recomputation
stored in bf16 for the backward pass: 113 values in layers 0-11 and outside the layers
  1.23 GiB less than in f32, 3.99 GFLOP of conversions per step (+0.13%)
```

**Without the `allow` line** the failure report ends with what bf16 and int8 would give. At `--budget 1.95GiB`:

```
  with `allow store bf16 for activations` it fits: 1.92 GiB, recomputing cheap ops in layers 10-11 and outside the layers, every op in layers 0-9
  with `allow store int8 for optimizer` it fits: 1.79 GiB, recomputing cheap ops outside the layers, every op in layers 0-11
```

**At batch 4x64** GPT-2 cannot go below 1.57 GiB without an `allow` line. The peak is where the LM head's GEMM adds the part of
one piece to the gradient of the tied embedding `wte`, 147 MiB, from the 25 MiB gradient of its logits. The 147 MiB buffer stays
live for the whole backward pass. At the end the gradient of the embedding's gather is added into the same buffer, so `wte` needs
only one gradient buffer.

There bf16 barely lowers the floor. Its smallest plan is 4.50 MiB smaller. Going lower needs the 950 MiB of optimizer state in
lower precision. With int8 the state takes 241 MiB and the step needs no recomputation down to 1.11 GiB, at 8.85% more work: at
batch 4x64 the step does little work per param and the int8 update reads each state value several times. The smallest plan is 900
MiB, which also recomputes every op in layers 0-11. A 1 GiB budget fits in 1013.75 MiB.

## Does int8 state train as well?

The table compares the tiny model and the 3.2M-param GPT. Each was trained with the C backend from the same seed, once with f32
state and once within a budget that needs int8 state. Neither budget changes anything else, since recomputation gives the same
bits. Losses are on the training batch:

| | f32 state | int8 state |
|---|---|---|
| tiny GPT, step 200 | 2.4419, val 2.5016 | 2.4421, val 2.5014 |
| 3.2M GPT, step 200 | 1.5153, val 2.4271 | 1.4986, val 2.3780 |
| 3.2M GPT, step 1000 | 0.1533, val 4.7108 | 0.1420, val 4.6751 |

The 3.2M runs were 1,000 steps on 4 threads, with an evaluation every 100 steps on 8 batches. The 3.2M GPT learns the 3.6 KB of
rhymes by heart after about 200 steps, so its validation loss then rises in both runs.

To rerun, use only `allow store int8 for optimizer;` in `tiny.frugl`, or add it to `bench/gpt_3m.frugl` with
`eval every 100 on val batches 8;`. Train with `--backend c --budget 700KiB` or `--budget 60MiB --steps 1000`, against a run without a budget.

## What recomputation costs in time

`train` and `build` take `--budget` too and use the planned step, with the recomputation the budget needs. `build` with
`--no-reuse` gives every buffer its own memory instead. This is the 3.2M-param GPT (`bench/gpt_3m.frugl`), trained with the C
backend on one core of a fanless MacBook Air (M4, 16 GB):

| `--budget` | planned | recomputed | extra FLOPs | ms/step | max RSS |
|---|---|---|---|---|---|
| none | 198.5 MiB | nothing | 0 | 56 | 231 MB |
| `110MiB` | 109.5 MiB | cheap ops in every layer | 0.23% | 57 | 135 MB |
| `68MiB` | 67.5 MiB | also every op in layers 0-2 | 17.5% | 76 | 92 MB |

Recomputing the cheap ops made a step about 2% slower, more than the spread of the 5 runs. Extra FLOPs are not the same as extra
time: at `68MiB` 17.5% more FLOPs made a step 35% slower.

These are medians of 5 runs of 200 steps after 10 warmup steps, with `--threads 1` under `VECLIB_MAXIMUM_THREADS=1 /usr/bin/time
-l`, from runs that loaded the compiled step from the cache. Newer versions plan less: 142.5, 106.5 and 64.5 MiB for the three
rows, with 0.15% and 17.4% more FLOPs for the two budgets. To rerun:
`frugl train bench/gpt_3m.frugl --backend c --warmup 10 --threads 1 --budget 68MiB`.
