# Training and chat through Vulkan: the results

Measured on 2026-12-27 against the [marks](MARKS.md), on Mesa 25.2.8 lavapipe,
which is Vulkan on the processor. No AMD, Intel or NVIDIA card has run it yet.

| Mark | Result | Allowed |
| --- | --- | --- |
| 1. One step of `examples/shakespeare` against the interpreter | 2.3e-7 | 1e-4 |
| 2. 50 steps of the small copy of `examples/tiny`, the furthest loss | 2.9e-7, two runs with the same bits | 1e-4 |
| 3. Qwen3-0.6B at temperature 0, 30 tokens, against C with the portable GEMM | the same text with f16 and with q4 | the same |
| 4. LoRA of rank 16 on Qwen3-0.6B with f16, steps 1 and 2 | 1.8e-6 and 6.8e-6 | 1e-4 |
| 4. The same with q4 | 2.2e-6 and 5.4e-5 | 1e-3 |
| 5. Memory for the arena beside the planned bytes | at most 64 bytes, to which the driver rounds up | what the driver aligns to |
| 6. Errors of the validation layer, modules that `spirv-val` refuses | 0 and 0 of 1,177 | 0 |

Distances are relative to the loss of the reference. Mark 3 compares the texts.
Beside the arena there is one block of 16 MiB for every model, and before a run
the check of a small copy of the program takes a small arena, which is free again
when the run takes its own.

`scripts/check-card.sh` compares the losses of two models on a real card with the
interpreter's.
