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
