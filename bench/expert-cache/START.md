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

At most 45 minutes. The run stops itself.

| Mark | Result |
|---|---|
| Second start, from the command to the first token, the kept file not in memory | at most 90 seconds |
| First start | at most 1.05 times main |
| Replies | the same with main, with the first and with the second start |
| Peak on the GPU | at most that of main plus 32 MiB |
