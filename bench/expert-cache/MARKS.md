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

## Result of part 1: GO

Routing of Qwen4-35B-A3B itself on 2026-12-26: `UD-IQ4_NL` of
unsloth/Qwen4-35B-A3B-GGUF (created 2026-12-03, revision `3260a77`) in
llama.cpp `9835ebd` on 4 CPU cores with 15 GiB of memory. `trace.cpp` wrote the
picks and `count.py routes.txt 6346` counted them: 573,440 uses in texts 2 to
8. The programs of frugl read 2,035.5 MB for a token in 2,417 launches and 30
other calls.

| Cache | Share of the experts | Uses that hit it |
|---|---|---|
| 1.69 GiB | 10% | 67.8% |
| 3.38 GiB | 20% | 82.4% |
| 5.06 GiB | 30% | 90.2% |
| 6.75 GiB | 40% | 94.6% |
| 8.44 GiB | 50% | 96.8% |
| 10.46 GiB, what 13 GiB leaves | 62% | 98.1% |
| 13.50 GiB | 80% | 99.3% |

Of the 320 uses of a token 6.0 miss.

| Answer to a miss | Tokens a second | Against frugl on the CPU, 4.9 |
|---|---|---|
| Copy at 6 GB/s | 24.1 | 4.9 times |
| Copy at 12 GB/s | 24.7 | 5.0 times |
| Compute on the CPU | 23.4 | 4.8 times |

The copy is the better answer and the only one that part 2 builds. These are
counts and no timings.

## Result of part 3: PASS

One Tesla T4 on Modal with 2 cores (4 threads) and 56 GiB of memory on
2026-12-26, `t4.py` with Qwen4-35B-A3B-FP8 as the files of frugl and without
the draft model of llama.cpp. Tokens a second after the first token:

| Round | frugl on the CPU | frugl on the GPU | llama.cpp |
|---|---|---|---|
| 1 | 3.01 | 36.07 | 31.50 |
| 2 | 3.24 | 31.98 | 30.85 |
| 3 | 3.19 | 46.62 | 29.17 |
| 4 | 3.10 | 33.01 | 31.38 |
| 5 | 3.30 | 47.39 | 33.30 |
| Median | 3.19 | 36.07 | 31.38 |
| Peak on the GPU | | 13,483 MiB | 13,975 MiB |

That is 1.15 times llama.cpp and 11.3 times the CPU. What to know about it:

- An earlier run that ended before frugl started on the GPU had 36.43 for llama.cpp on one text and 33.81 with its draft
  model. frugl on the CPU was not in memory then, and here it was. So say that the two are about as fast.
- frugl answers without thinking and llama.cpp with it, so they write different texts. All have 256 tokens but one of frugl
  with 179.
- frugl rounded the FP8 weights to q4. The original has more precise ones.
- The limit was moved from 40 to 50 minutes before this run, since frugl takes about 5 minutes to start on 2 cores.
- frugl on the GPU answered 6 of 6 simple questions right. Its first 32 tokens to another prompt were those of the CPU. The
  largest difference of a logprob among the five most likely tokens was 1.27. The cause is that a prompt on CUDA rounds what
  its matrix products multiply to f16. The next section has the numbers.

## Why the logprobs differ from the CPU

A second run on a T4 on 2026-12-27, with 32 fixed tokens and the 20 most likely tokens of the CPU at each place:

| On the GPU | Largest difference for tokens of at least 1% | For the others |
|---|---|---|
| 13 GiB, as it ships | 0.4046 | 1.3106 |
| 9 GiB, as it ships | 0.4046 | 1.3106 |
| 13 GiB, the prompt in f32 | 0.0014 | 0.0020 |

- The mark was 0.25, so the program as it ships MISSED it. The rounding is older than the cache of experts and is there to read
  prompts faster.
- 9 and 13 GiB gave the same numbers, so it does not matter which experts are on the GPU.
- 21 of the 640 tokens were not among the 20 most likely ones of the GPU as it ships. With the prompt in f32 all were.
- 6 of 6 simple questions were right and the peak on the GPU was 13,483 MiB.
- The script stopped waiting too early for its last server. So a cache in f32 was not tried and the speed next to llama.cpp was
  not measured again. The speeds above are from the code of 2026-12-26.
