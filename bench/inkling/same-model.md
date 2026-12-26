# Marks: is our program Inkling-2-Mini?

Written on 2026-12-26 before the first comparison. They do not move.

The reference is `modeling_inkling2_loop.py` of transformers 5.27.1, under Apache 2.0. A tiny
config of the same shape gets random weights from a formula. The reference and the program
that frugl runs read the same weights and the same tokens on a CPU. The marks are those that
`crates/frugl-train/tests/qwen4_moe.rs` has for Qwen 4.

GO if all of these hold, for a row shorter and for one longer than the sliding window:

1. Logits: the largest difference is under 1e-5 in f64 and under 3e-5 in f32.
2. Loss: the difference is under 1e-4 in f64.
3. Gradients of each LoRA matrix and of each weight: the largest difference is under 1e-4 of
   the norm of the gradient in f64.
4. The generated C with the portable GEMM gives the bits of the interpreter.
5. The program at the real size still plans 10.29 GiB or less on one T4, with 1 x 512 tokens,
   LoRA of rank 8 and q4.

STOP if the reference has an operation that takes more than about 400 lines in the compiler,
or if mark 5 fails.
