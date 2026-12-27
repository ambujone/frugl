# Marks for a faster start and fewer launches

Written on 2026-12-27 before the comparison. They do not move. A missed mark
ends the claim: no second try with other settings.

Model: Qwen/Qwen4-35B-A3B-FP8, created 2026-12-03, in q4 with
`--backend cuda --budget 13GiB --context 1024`. No speed next to another
program is a mark here.

## Without a GPU

| Mark | Result |
|---|---|
| First start | at most 5% slower than main, on the same small copy of the model with the same threads, both read from memory, medians of five |
| Second start | reads the kept weights and nothing of the model's weight tensors, counted in bytes |
| Replies | the same text from the first and the second start, and the same bytes of weights as main |
| Launches for a token of the whole model | at most 1,330 in place of 2,417, counted in the generated CUDA code |
| Memory of the plan on the GPU | not more than main |
| CUDA code built as C | within what the CUDA tests allow of the interpreter, with the threads in both orders |

## One Tesla T4, started by the maintainer

At most 45 minutes. The run stops itself. It does not count a second start whose
files stayed in memory.

| Mark | Result |
|---|---|
| Second start, from the command to the first token, the kept file not in memory | at most 90 seconds |
| First start | at most 1.05 times main |
| Replies | the same with main, with the first and with the second start |
| Peak on the GPU | at most that of main plus 32 MiB |

`start.py` runs it and tries every command without a GPU first.

## Result without a GPU, 2026-12-27

The small copy has 4 layers of 64 experts with random weights, 0.97 GB. The
least size of weights to keep was lowered for it. The counts of launches are
those of the whole model.

| Mark | Result |
|---|---|
| First start | pass: 0.51 of the time of main, medians of five, each with an empty cache and with the write of the kept weights |
| Second start | pass: 537.0 MB read, of which 536.4 MB are the kept weights. Main reads 971.5 MB |
| Replies | pass: the same text, and the 536,393,856 bytes of weights in the memory of main are those of the kept file |
| Launches for a token | pass: 1,327 and no call of cuBLAS. Main has 2,417 and 30 calls |
| Launches for 256 tokens of a prompt | not a mark: 2,076 in place of 2,232 |
| Memory of the plan on the GPU | pass: 13,957,021,504 bytes, as main |
| CUDA code built as C | pass, and NVRTC compiles all 166 kernels of the model for a T4 |

What a start of the whole model reads, worked out from the headers of its files:
37.9 GB of FP8 the first time and 19.7 GB of q4 after that.
The first start also writes those 19.7 GB before its first answer. The small
copy went to a fast disk, so only the T4 shows this mark for the whole model.

The whole model on 2 cores without a GPU, `--backend c`, each start on another
machine that had read none of the files, both read from a network disk:

| Start | First token | Read |
|---|---|---|
| First, with the write of 19.7 GB | 176.5 s | 37.90 GB |
| Second | 43.9 s | 19.75 GB |

Both wrote the same four texts of 64 tokens. The run on a T4 has not happened yet.
