# Marks for learning from your receipts

Written on December 27, 2026 before the first measurement. A missed mark ends
the claim. There is no second try with other settings.

The claim: "Show it 100 of your receipts. It reads the next ones your way."

The first run on a T4 made the model worse: 62 of 76 fields were right before the
training and 12 after it. The rate was the 1e-3 that `frugl new` wrote. The cause
is not known when this is written.

The model: `inclusionAI/Uni-Merge-Qwen3.5-0.8B-DomainMix-16in1`, created on
December 24, 2026, Apache 2.0.

| Part | Mark |
|---|---|
| 1. Gradients, small model | Random weights, one LoRA step. In f64 the interpreter is within 1e-5 of the norm of each gradient of PyTorch and transformers. The generated C and the CUDA code built as C are within 1e-4 in f32. The four cases are text alone, one picture, two pictures and a batch with pictures of different sizes. |
| 2. Gradients, real weights | The loss is within 1e-4 and each gradient within 1e-2 of its norm, as `tests/qwen3_5.rs` asks for text. The same four cases, on receipts. |
| 3. Ten steps | The loss of each of the steps 1 to 10 is within 1% of PyTorch with the same start, batches and AdamW. Small model and real weights. |
| 4. CUDA against the interpreter | The CUDA code built as C gives the losses of the same ten steps within 1e-4 of the interpreter, relative. The generated C with the portable GEMM gives its bits. |
| 5. Small training on the CPU | More fields right after than before on 40 sealed receipts. |

Part 5 is fixed here. The receipts are CORD v2, CC BY 4.0. The rows 0 to 99 of the
validation file train, one step each in one pass. The rows 0 to 39 of the test
file are sealed. No setting is chosen on them and they are read twice, before and after.
A picture takes at most 512 tokens in the training and in the reading. The reply is
JSON with the fields subtotal, discount, service, tax, total, cash, change and card
that the receipt has, each as it is printed. The question names them and is the
same before and after. The rate is the one that `frugl new` writes once parts 1 to 4
are done. If a rate has to be chosen, rows of the training file choose it. Greedy
decoding. A field is right if it equals the label once both are lowercased and
have lost separators, spaces and currency signs. A program compares them.

Times on the machine of these checks are not the speed of frugl and are not
written down.

## Results

Written on December 27, 2026. Everything here was measured on a processor. No GPU
has run it yet.

**The cause was the learning rate.** `frugl new` wrote 1e-3. At that rate the first
step on a receipt doubles the loss of the next one, from 0.40 to 0.81, in PyTorch
and in frugl alike. At 2e-4 the same step takes it to 0.14. That is the rate that
`frugl new --images` writes now and that Unsloth and Axolotl use for this family.

| Part | Result |
|---|---|
| 1. Gradients, small model | Held. In f64 at most 5.5e-7 of the norm. In f32 at most 5.6e-5 for the generated C and 4.9e-5 for the CUDA code built as C. |
| 2. Gradients, real weights | Held. On text, one receipt, two receipts and a batch with receipts of two sizes the loss is at most 3.0e-6 away and each of the 264 gradients within 4.6e-5 of its norm. A receipt takes at most 100 tokens there, as PyTorch in f64 needs more memory than the machine had for larger ones. |
| 3. Ten steps | Held at 2e-4: at most 0.12% from PyTorch with the real weights and 0.19% with the small model. At 1e-3 one of the ten steps with the real weights was 1.16% away. |
| 4. CUDA against the interpreter | Missed as written. The CUDA code built as C starts within 3e-7 and rounding has grown to 2.3e-4 by step 8, above 1e-4. It stays within 1% of PyTorch. The generated C with the portable GEMM gives the bits of the interpreter. |
| 5. Small training on the CPU | Held. 129 of 147 fields right on 40 receipts it never saw and 92 before the training. |

The whole answer, with no field too many, was right for 23 of the 40 receipts and for
none before. The model before training often fills in fields that a receipt does not have.

| Fields right on the 40 sealed receipts | Before | After |
|---|---|---|
| subtotal | 18 of 26 | 26 of 26 |
| discount | 2 of 4 | 2 of 4 |
| service | 1 of 6 | 5 of 6 |
| tax | 4 of 17 | 15 of 17 |
| total | 28 of 37 | 32 of 37 |
| cash | 20 of 27 | 26 of 27 |
| change | 17 of 23 | 19 of 23 |
| card | 2 of 7 | 4 of 7 |

The old rate was tried on 20 practice receipts, rows 10 to 29 of the first training
file. It made the model worse there too: 41 of 75 fields before and 22 after the same
100 steps. The held-out loss went from 0.394 to 0.393 at 1e-3 and to 0.028 at 2e-4.
