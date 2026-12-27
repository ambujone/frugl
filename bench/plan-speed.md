# Marks for the time that a plan takes

Written on 2026-12-27 before the first measurement. They do not move after a result.

## The plans

`frugl plan FILE --backend cuda --budget 14GiB`, with rows of 1,024 (1k), 4,096 (4k) or 8,192 (8k)
tokens and one row in a batch. `lora` is `frugl new MODEL --lora 16 --chat --weights q4` and `full` is
`frugl new MODEL --chat`, which trains all weights.

| Model | Created | Plans |
|---|---|---|
| nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16, the 4B hybrid | 2026-12-20 | lora 1k, 4k, 8k and full 1k |
| Qwen/Qwen3-0.6B | 2025-04-27 | lora 1k, 4k and full 1k |
| Qwen/Qwen3-1.7B | 2025-04-27 | lora 1k, 4k and full 1k |
| Qwen/Qwen3-8B | 2025-04-27 | lora 1k, 4k and full 1k |
| examples/nemotron/nano-4b.frugl | 2026-03-07 | lora 1k, 4k |

The Qwen3 and Nano plans only test the code. The first run of main over this table picks the four
slowest. They stay the four slowest from then on.

## The marks

Times are wall times of the command, compared with main on the same machine, in turns, five rounds,
median.

1. Each of the four slowest plans takes at most a fifth of the time of main.
2. Dory 2.0 4B lora 1k takes at most 5.0 s.
3. For each plan of the table, each plan of the programs in `examples` for the CPU and for CUDA and the
   four slowest at 10 GiB: the graph, the kernels, the layout, the C and the CUDA code are the same byte
   for byte as with main. A plan that differs passes only if it takes no more memory and no more work, and
   is named.
4. `cargo fmt`, clippy, the tests and the doc tests pass, apart from those that fail on main too.

A missed mark 1 or 2 ends the sentence "Your 4B model starts to train five seconds after you press
Enter". It does not end the code. A missed mark 3 ends the change that caused it.

## The result

Measured on 2026-12-27 on one Linux computer with 4 cores. The numbers say how many times faster than
main at `cdea77f9` a plan is ready.

| Plan | Times as fast as main |
|---|---|
| Dory 2.0 4B full 1k | 3.9 |
| Dory 2.0 4B lora 4k | 3.4 |
| Dory 2.0 4B lora 8k | 2.9 |
| Dory 2.0 4B lora 1k | 1.7 |
| Nano 4B lora 1k and 4k | 1.3 and 1.7 |
| the nine Qwen3 plans | 1.0 to 1.3 |

1. Missed: 1.7 to 3.9 times in place of 5.
2. Passed.
3. Passed: 332 plans of the table and of all examples, none differs.
4. Passed: one clippy lint in the tests of `quantized.rs` fails on main too.

The sentence is not used.

### Measured again on other computers

The same commands on two other computers, with programs from `frugl new` without `--chat`, in turns, three or five
rounds, median. On the runner 475 plans of the examples, Dory and Qwen3 for the CPU, CUDA and Metal were the
same as with main at `121bfe6d`, with their C or CUDA code. 186 of them end with an error, which was the same too.

| Plan at 14 GiB | GitHub Linux runner, 4 cores | Container on Modal, 8 cores |
|---|---|---|
| Dory 2.0 4B lora 1k | 1.5 | 0.9 |
| Dory 2.0 4B lora 8k | 2.1 | 1.3 |
| Dory 2.0 4B full 1k | 1.9 | 1.2 |
| Qwen3-1.7B full 1k | 1.0 | 0.8 |

So the gain depends on the computer. In the container every plan took about three times as long as on the
runner, with main too, and short searches got slower.
