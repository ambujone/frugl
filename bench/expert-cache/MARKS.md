# Marks for experts in host memory with a cache on the GPU

Written on 2026-12-26 before the first measurement. A missed mark ends the
bet. There is no second try with other settings.

Model: Qwen/Qwen4-35B-A3B, created 2026-12-03.

## Part 1, the count

Routing: the 8 experts that each layer picks for each token, 40 layers. Eight
prompts of different kinds, 256 new tokens each at temperature 0, one after
another through one cache. The first text only warms the cache and does not
count. The model runs in 4 bits. The hit rate that decides is the one of the
new tokens of texts 2 to 8.

Cache: one pool for all layers, the least recently used expert leaves. An
expert is its three matrices in q4. This policy decides. Others are only
printed. The size is what `--budget 13GiB` leaves after the plan of
`frugl plan --sample --weights q4` without the experts at a context of 2,048,
less 0.5 GiB for copies on their way.

Seconds for a token:

- GPU: the bytes of weights and states that the kernels of one token read,
  at 80 GB/s, and 5 us for each launch. The 80 GB/s are from the 237 tokens a
  second of Qwen3-0.6B in q4 on a T4 (`docs/t4-2026-12-18.md`).
- Asking the host once a layer: 40 x 50 us.
- A miss that is copied: the bytes of the expert at 6 GB/s. 12 GB/s is
  printed too.
- A miss that the CPU computes: the bytes of the expert at 10 GB/s, and 40
  round trips of 50 us more. The 10 GB/s are from the 9.6 tokens a second of
  llama.cpp with all experts of Qwen3-30B-A3B in Q4_K_M on the 4 cores of a
  Kaggle T4 (https://inferprice.pages.dev/articles/llama-cpp-moe-expert-cache).
- frugl on the CPU today: the same bytes as on the GPU, all at 10 GB/s.

GO only if both hold with the better of the two answers to a miss:

| Mark | At least |
|---|---|
| Tokens a second at 6 GB/s | 20 |
| Against frugl on the CPU | 2.5 times |

## Part 2, the code

| Mark | Result |
|---|---|
| Logits against everything on one device, kernels built as C | within what the CUDA tests allow |
| Generated C with the portable GEMM against the interpreter | the same bits |
| Programs without experts in host memory | the same generated CUDA text as before |

## Part 3, one Tesla T4, started by the maintainer

At most 40 minutes and $1. frugl on the CPU, frugl with the cache and
llama.cpp with its best setting in turns, a short prompt and 256 new tokens,
five rounds, medians, peak memory.

| Mark | Result |
|---|---|
| PASS | at least 0.8 of the speed of llama.cpp |
| STOP | under 2 times frugl on the CPU |
