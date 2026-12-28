# Marks of the run on one T4

`one_t4.py` holds the same numbers and ends at the first one that it misses.

NavCoder-4B (2026-12-07), weights in 4 bits, a LoRA of rank 16, 8 replies of up to 256 tokens to
each of 4 number puzzles a step.

| Part | Mark | At most |
|---|---|---|
| check | a step takes at most 90 s and the GPU holds at most 14 GiB | 25 minutes |
| check | the untrained model solves 3% to 80% of 32 replies | |
| learn | the trained model solves 10 points more of 320 replies to 40 new puzzles than the untrained model and than the run with shuffled scores | 4 hours |

Every step but the last of a run is timed. The last one has an evaluation in it.

A program checks each reply. It reads the arithmetic as a tree of numbers and runs nothing.

## Result of 2026-12-28

One T4 of Kaggle at commit `8af223c7`.

| Part | Result |
|---|---|
| check | met: 67.4 s a step at 140 tokens a reply, 12.03 GiB, 3% of the untrained replies right |
| learn | missed: 3.4% right untrained, 0.0% trained and 0.0% with shuffled scores |

So a T4 has the speed and the memory for it, but the model did not learn the puzzles
from the scores. In almost every step all replies of a group had the same score.
