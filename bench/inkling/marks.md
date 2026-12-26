# Marks: Inkling-2-Mini on one 16 GB GPU

Written on 2026-12-26 before the first count. They do not move.

The case: one Kaggle T4 with 14.56 GiB, 29 GB of host memory, 4 cores and PCIe 3.
LoRA on the attention, text only, one row of 512 tokens.

1. The plan peaks at 13.56 GiB or less on the GPU and at 27 GiB or less in host memory.
2. A step of 1 x 512 tokens takes at most 30 s by the count.
3. Nobody shows it on one 16 GB GPU already, or this way is at least 1.5 times as fast
   or takes 2 GiB less.
4. No part of the model needs a design that frugl cannot take.

GO if all four hold. PARTLY if one fails and there is a way around it. STOP if two fail.
