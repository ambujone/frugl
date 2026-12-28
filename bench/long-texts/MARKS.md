# Marks for training a 4B model on texts of 8,000 tokens on one 16 GB card

Written on 2026-12-27 before the first measurement. The marks do not move. A
missed mark ends the claim. There is no second try with other settings.

The claim: "Teach a 4B AI on 20-page documents on one 16 GB card."

## What is planned

- Dory 2.0 4B: nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16, created 2026-12-20.
- Sico-GUI 4B: microsoft/Sico-GUI-4B, created 2026-12-04, its text model.

Each program is what `frugl new MODEL --lora 16 --chat --weights q4 --batch 1
--context T` writes. The plan is `frugl plan FILE --backend cuda --budget 14GiB`
of public main at 67d405fd and of this branch. T is 8,192 where a table says
8,000 tokens and 3,072 where it says 3,000.

"Under 14 GiB" is all that `frugl plan` counts for the GPU: the plan, the
matmuls outside the arena and what CUDA itself takes. Operations are the FLOPs
that `frugl plan` counts, against the same step planned without a budget. This
is the same as the operations for each token, as both steps have the same tokens.

## The kill test, in the first two hours

STOP if for either model, with each sublayer recomputed alone,

- 8,000 tokens do not fit in 14 GiB, or
- the step takes more than 1.5 times the operations.

## The marks of the code

| Mark | Result |
|---|---|
| 8,000 tokens of a 4B model | planned under 14 GiB |
| Operations for each token | at most 1.4 times |
| Programs of the repo at their old budgets | no larger plan and no more operations |
| Steps that fit on main | the same plan and the same generated code |
| Planning time | at most 1.2 times that of main |
| Gradients with and without it | the same bits, in the interpreter and in C with the portable GEMM |

Planning time is that of `frugl plan` for the programs of the repo at their
budgets and for the two models at 3,000 tokens, the median of 3 runs in turns
with main on the same machine. The times only compare the two and are not the
speed of frugl.

## One Tesla T4, started by the maintainer

At most 65 minutes. A step at 3,000 and at 8,000 tokens, 5 steps or more each.

The limit was 40 minutes until 2026-12-27. It is a limit of the run and no claim,
and it was changed before anything ran on a GPU: loading and compiling left too
little time for the steps. The marks below did not change.

| Mark | Result |
|---|---|
| Peak memory at 8,000 tokens | at most the plan and 3% |
| Loss | the mean of the last 5 steps is below the first loss |
| Time of a step at 8,000 tokens | at most 1.4 times that at 3,000 for each token |

## The results of 2026-12-27

Every size is a plan of `frugl plan`. Nothing ran on a GPU yet.

A step of Dory 2.0 4B on 8,192 tokens plans 13.83 GiB with 38.69% more
operations. Main at 67d405fd has a smallest plan of 57.75 GiB. Sico-GUI 4B fits
on main already, with 13.83 GiB and 36.01%, and keeps that plan.

| Mark | Result |
|---|---|
| 8,000 tokens under 14 GiB | the plan is 13.83 GiB. With the 512 MiB of CUDA it is 14.33 GiB, so the mark as defined above is missed by 0.33 GiB |
| Operations for each token | 1.387 times |
| Programs of the repo | 240 plans of `compare.py`: none larger, all that fitted are the same |
| Steps that fit on main | the same plan |
| Planning time | 0.93 times for the programs of the repo, 1.02 for Sico-GUI and 0.41 for Dory at 3,000 tokens. A search that ends without a plan can take 1.5 times |
| Gradients | the same bits in the interpreter and in C |

`--budget 14GiB` leaves the 512 MiB of CUDA out, so no plan that fills it could
have met the first mark as defined. The step takes 14.33 GiB of a T4.

The CUDA kernels, run on the CPU, also give the same bits if no two adapters
read the same value. If they do, the sum of their gradients has other last bits
in every layer that is recomputed, on main too.

The longest texts that fit, of 1,024, 2,048, 3,072, 4,096, 6,144, 8,192, 10,240,
12,288, 14,336 and 16,384 tokens, with budgets of 6.5, 10, 14 and 21.5 GiB:

| Model | 8 GB | 12 GB | 16 GB | 24 GB |
|---|---|---|---|---|
| microsoft/Sico-GUI-0.8B (2026-12-04) | 8,192 | 10,240 | 12,288 | 16,384 |
| microsoft/Sico-GUI-4B (2026-12-04) | 6,144 | 8,192 | 10,240 | 14,336 |
| microsoft/Sico-GUI-9B (2026-12-04) | 4,096 | 6,144 | 10,240 | 12,288 |
| Dory 2.0 4B (2026-12-20) | 3,072 | 6,144 | 8,192 | 12,288 |

Main fits all of them but the row of Dory, where its smallest plans are 21.93,
43.37, 57.75 and 88.06 GiB.

## The run on one Tesla T4, 2026-12-28

One run on one T4 of Kaggle with 7 steps of each length, 1,950 s in all, at
commit 1908aeeac. All three marks pass.

| Mark | Result |
|---|---|
| Peak memory at 8,192 tokens | 14,281 MiB of the 14,674 MiB planned, 0.973 times the plan |
| Loss | the first is 0.0402 and the last five are 0.0010, 0.0002, 0.0001, 0.0002 and 0.0006 |
| Time for each token | 1.27 times that at 3,072 tokens: 141.61 s a step at 8,192 and 41.83 s at 3,072 |

At 3,072 tokens the peak is 9,007 of 9,400 MiB.

The loss was already low at the first step. So the run shows that the step works
and not what a model learns from long texts.

The branch was rebased after the run and the new commits did not run on a GPU.
`frugl plan` gives the same text for both steps before and after. The kernels of
the step and the order in which it runs them are the same too. At 8,192 tokens
the generated code has one more function, which gives host memory back after the
weights are on the GPU. `frugl_cuda.h` also changed: it now does that and can
copy back to the host. So the numbers above are those of 1908aeeac.

`compare.py` ran again after the rebase, against main at 5bc6e8e4b, with 272
plans. All that fit on main are the same and no smallest plan is larger. For two
of them, `designs/diffusion.frugl` and `designs/sparse.frugl` with CUDA and a
budget that is too small, `frugl plan` crashes on main and here.
