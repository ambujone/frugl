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

At most 40 minutes. A step at 3,000 and at 8,000 tokens, 5 steps or more each.

| Mark | Result |
|---|---|
| Peak memory at 8,000 tokens | at most the plan and 3% |
| Loss | the mean of the last 5 steps is below the first loss |
| Time of a step at 8,000 tokens | at most 1.4 times that at 3,000 for each token |
