# Marks for the answers of dense models in 4 bits on a GPU

Written on 2026-12-26 before the count. A missed mark ends the bet. There is no
second try with other settings.

Model: llm-jp/llm-jp-4.2-8b-thinking, created 2026-12-22, 8 billion parameters,
`LlamaForCausalLM`, all layers dense. It fits on a Tesla T4 in 4 bits.

## Part 1, the count

At most two hours. Where the milliseconds of one new token go in frugl and in
llama.cpp: the matrix products in 4 bits, their reads of memory, attention,
sampling, launches and waits for the CPU. The programs, kernels, launches and
bytes come from the generated code and from the source of llama.cpp. The times
are worked out from them and from the measurements of 2026-12-14 (L4 and A100)
and 2026-12-26 (T4), each with a range.

The list has the five largest differences between frugl and llama.cpp in
milliseconds of a token. Ideas that llama.cpp does not have stand next to them
in the same table with their milliseconds, for the order of the work. They do
not count for the mark.

| Mark | Result |
|---|---|
| GO | without the five differences a token of frugl takes at most 1/1.3 of its time now |
| STOP | anything less |

The middle of the range decides, on a dense model of 8 billion parameters or
more in 4 bits that fits on the card. The mark names no card. So the count is
made for the T4, where part 3 runs, and for the A100, where the gap was
largest. One of them is enough for GO and the result says which one.

## Part 2, the code

| Mark | Result |
|---|---|
| Generated CUDA built as C against the interpreter | within what the CUDA tests allow |
| Generated C with the portable GEMM against the interpreter | the same bits |
| Training programs | the same generated CUDA text as before, or no more work in any kernel |

## Part 3, one Tesla T4, started by the maintainer

At most 45 minutes, detached, stops by itself. main, the patch and llama.cpp
take turns on one card with nothing else running. Both engines read weights of
the same size: `--weights q4` and Q4_0 for every matrix, the output layer and
the token table too. A short prompt and 256 new tokens at temperature 0, five
rounds after a warm-up, medians.

| Mark | Result |
|---|---|
| PASS | at least 0.95 times the tokens a second of llama.cpp |
| PARTLY | not PASS and at least 1.25 times the tokens a second of main |
| STOP | anything less |

With PASS and PARTLY the replies of main and the patch have to be the same
tokens, and a training step of the patch may take at most 1.03 times that of
main.
