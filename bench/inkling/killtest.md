# Marks of the kill test

Written on 2026-12-26 after the count and before the first run. They do not move.

## The idea: the looped layers stay

Layers 6 to 17 are read six times a step and the others twice. The program writes the
experts of the looped layers and those of the other layers as params of their own. Then the
planner can move the others to host memory and keep the looped ones on the GPU.

The test is `frugl plan --backend cuda` on a stand-in program with the shapes and the loop
of Inkling-2-Mini, rank 8 on the attention, 1 x 512 tokens. One program has a stack of all
24 layers for each expert matrix and the other has the split. Both get the same budget.
The idea pays if all of these hold:

1. The split program plans 10.29 GiB or less with all that CUDA takes. That is 2 GiB less
   than the 13.2 GB that Unsloth reports for a card that holds the whole model and
   streams 20 of 24 layers.
2. It copies at most 2/3 of the bytes a step that the program with one stack copies.
3. It copies at most 1.1 times the fewest bytes that any schedule can copy with as much
   memory for layers (Belady 1966).

## The second idea, if the first one fails: only the experts of a batch

The forward pass has seen which experts each layer used, so the backward pass can copy those
and no others. The test runs Qwen3-30B-A3B, which also picks 8 of 128 experts, on texts and
counts the experts that a row of 512 and of 1,024 tokens uses in each layer. It pays if a row
of 512 tokens leaves out at least 25% of the experts, as a mean over the layers.
This is measured in either case, since it answers a question for every mixture.
