# Marks for training and chat through Vulkan

Written on 2026-12-27 before the first measurement. They do not move after a
result. Everything runs on Mesa lavapipe, which is Vulkan on the processor.
No AMD, Intel or NVIDIA card runs any of it, so there is no speed here.

The reference is the interpreter or the C step with the portable GEMM. Every
bound is the one that `crates/frugl-train/tests/metal.rs` and `cuda.rs` use.

1. First test: the loss of one step of `examples/shakespeare` is within 1e-4
   of the interpreter's, relative to it. The work stops if no training step
   runs three hours after its start, which is 2026-12-27 18:22 UTC.
2. Training: the small copy of `examples/tiny` that those tests train gives
   each loss of 50 steps within 1e-4 of the interpreter's. Two runs give the
   same bits.
3. Chat: Qwen3-0.6B with f16 weights and with q4 weights gives the same first
   30 tokens as the C code for one prompt at temperature 0, or all tokens if
   the answer is shorter.
4. LoRA: one step on Qwen3-0.6B gives the loss of the C step within 1e-4 in
   relation to it. With q4 weights the bound is 1e-3.
5. Memory: the memory that a run asks of Vulkan for its arena is the planned
   bytes, rounded up to what the driver aligns to. Anything beside it has a
   fixed size that does not depend on the model and is counted here.
6. The validation layer of Khronos reports no error in any of these runs and
   `spirv-val` accepts every kernel.
