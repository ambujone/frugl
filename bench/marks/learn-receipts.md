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
