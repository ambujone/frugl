# Why Flint 1.1 starts at a loss of 9.04

Written on 2026-12-27, before the first measurement. The models are
RecursiveSI/flint-v1.1 (created 2026-12-02) and RecursiveSI/flint-v1.1-nvfp4
(created 2026-12-01). The run to explain is the one of commit 8a07e6b5 on a
Kaggle T4: loss 9.0438 on 4 rows of `examples/chat/val.jsonl` before training,
with the NVFP4 files rounded again to q4 and the experts in host memory.

The claim, only if it becomes true: "Train and chat with Flint 1.1 on one 16 GB
GPU."

Everything here runs on a processor. No time from it is published.

| Test | What it compares | It passes if |
|---|---|---|
| a | each tensor and each expert of layers 0 to 3, the last norm and the head as frugl reads them from NVFP4, against bf16 | each relative error is below 0.3, and what NVFP4 leaves in bf16 is equal or its difference is named |
| b | the same 4 rows through the 4 layers, NVFP4 read as bf16 against NVFP4 rounded to q4 | the loss differs by less than 0.5 and the relative error of a tensor stays below 0.3 |
| c | token ids, roles and the mask of the 4 rows against the chat template of transformers | every id is equal |
| d | the hidden state after each layer and the logits, frugl against transformers in bf16 | within 1e-3 of the largest logit, and the loss of all 49 layers in transformers is known |
| e | the CUDA code built as C, with the experts in host memory, against the C backend | within 1e-3 of the largest logit |

- GO if a test finds the fault, the file and the line are named, a fix makes
  the layers pass d and a new test fails without the fix.
- STOP if a to e all pass. Then one short T4 script compares the copies of the
  experts on a real GPU.
- If transformers itself has a loss near 9 on these rows, then the loss is that
  of the model and the text and not a fault of frugl. This is a STOP too.

## After d: the model itself starts near 9

Written on 2026-12-27 after d gave the loss of all 49 layers in transformers
(8.81 in bf16) and before the two measurements below.

- **The log of the T4.** Step 1 has a loss from before any update, 9.7487 on
  one row. transformers with the same row in q4 has to be within 0.5 of it.
  Steps 2 to 10 have a loss after updates. A step far above the loss of the
  untrained model on its row is an effect of the training and not of the files.
- **An empty think block.** Flint starts each reply with `<think>`. The 4 rows
  with `<think></think>` before the reply, which does not count for the loss, go
  through the same 49 layers. frugl writes that block for other models that
  think. It is worth a change of the format only if the loss falls by 2 or
  more, and then a GPU run has to show that training gains from it.

## All other layers

Test a over layers 4 to 48, every tensor and every expert, with the same mark:
each relative error is below 0.3. The hidden states of the CUDA code as C in q4
go through all 49 layers next to those of transformers in q4. At the end the
loss of each of the 4 rows is within 0.5 of the one of transformers.

## The same check for ZAYA1.5 8B

`Zyphra/ZAYA1.5-8B-Diffusion` (2026-12-09) started at 5.49 on a T4 on the same 4
rows. frugl with the C backend and transformers read the bf16 files, both in q4.

- The token ids are those of the chat template of transformers.
- The loss of frugl before the first step is within 0.05 of transformers.
- The 5.49 of the T4 is within 0.5 of transformers.

## The run on a T4

`one_t4.py` trains the first 4 layers for 3 steps, once with all experts on the
GPU and once with all of them in host memory. It takes at most 30 minutes.

- The loss before the first step differs by at most 0.001 between the runs. They
  are two programs, so the last bits may differ.
- It is within 0.01 of the C backend, which gives 50.3058.
- Each of the 3 steps is within 0.1 of the step of the other run.
