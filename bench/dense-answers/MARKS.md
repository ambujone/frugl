# Marks for the answers of dense models in 4 bits on a GPU

Written on 2026-12-26 before the count. A missed mark ends the bet. There is no
second try with other settings.

Model: Efficient-Large-Model/Agentic-LongLive-Planner-Qwen3-8B, created
2026-12-02, 8 billion parameters, `Qwen3ForCausalLM`, all layers dense. It fits
on a Tesla T4 in 4 bits. It took the place of llm-jp/llm-jp-4.2-8b-thinking,
created 2026-12-22, on the same day and before anything was measured: frugl does
not read the Unigram tokenizer of that one. No mark changed. Part 1 counted the
llm-jp model. It has 32 layers, this one 36.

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

## Result of part 1: GO, through the A100

Counted on 2026-12-26, main `a5e488fe` against llama.cpp `358311e`. Nothing
here was measured on a GPU by us today. Three things are measured: the tokens
a second named below, all from before. Worked out is everything else, from the
generated CUDA, its machine code for sm_75 and sm_80 (NVRTC 12.9), the kernels
of llama.cpp and NVIDIA's table of instructions per clock.

What one token of the 8 billion parameter model does, and what the same
program with 5,120 channels, 64 layers and a MLP of 25,600 does:

| | 8B | 32B |
|---|---|---|
| Weights read, frugl | 4.38 GB | 17.99 GB |
| Launches, frugl | 744, 23 a layer | 1,480, 23 a layer |
| Launches, llama.cpp | about 14 a layer | about 14 a layer |
| Waits for the CPU, frugl | none, steps are queued ahead | none |
| Machine instructions for a weight, frugl | 6.9, one an int to float conversion | the same |
| Threads of a block that have weights to read | 256 of 256 | 160 of 256 |

A conversion runs at 16 a clock and processor since Volta, any other
instruction here at 64. llama.cpp rounds the input to 8 bits and multiplies
whole numbers, so it converts once for 16 weights.

The model of the time (reads at 75 to 85% of the card's peak, 3.5 to 5.5 us a
launch, clocks between the usual and the highest) against what was measured:

| Card and model | Worked out, ms | Measured, ms |
|---|---|---|
| T4, Qwen3-0.6B (12-26) | 3.5 to 5.1 | 4.0 |
| L4, Qwen3-8B (12-14) | 18.9 to 22.7 | 21.9 |
| L4, Qwen3-14B (12-14) | 32.7 to 38.3 | 41.8 |
| A100, Qwen3-32B (12-14) | 22.8 to 32.6 | 47.8 |

It is too low for both models with 5,120 channels, by 15 to 25 ms on the
A100. The missing time is in the products, since the launches fit on the
other rows, and we do not know its cause.

The five largest differences to llama.cpp, milliseconds of a token:

| Difference | 8B on a T4 | 32B on an A100 |
|---|---|---|
| Weights become floats before the product | 0 to 6 | 5.8 to 10.5 |
| Scores, softmax, sum and cache writes in 9 launches, 4 there | 0.6 to 0.9 | 1.1 to 1.8 |
| Threads without weights | 0 | 1.1 to 2.0 |
| Q, K and V and also gate and up are launches of their own | 0.3 to 0.5 | 0.7 to 1.1 |
| A norm is two launches, one there | 0.2 to 0.4 | 0.4 to 0.7 |
| Sum | 1.1 to 7.8 | 9.1 to 16.1 |
| A token now | 18.6 to 22.3 | 47.8 measured |
| Times faster without them, middle | 1.28 | 1.36 |

The T4 does not reach the mark: its products wait for memory, and only if the
missing time of the A100 is there too do the conversions cost it anything. The
A100 reaches it with 1.36, from 1.24 to 1.51. So this is GO by the mark, and a
narrow one.

What a compiler can do and kernels written by hand for every model do not:

| Idea | 8B on a T4 | 32B on an A100 |
|---|---|---|
| The input as whole numbers of 23 bits, not 8, in the kernel that reads the weights: the arithmetic of llama.cpp, the accuracy of f32, no launch to round it | 0 to 6 | 5.8 to 10.5 |
| Any kernels that do not need each other share a launch, found from the memory plan: 23 become about 16 a layer | 0.8 to 1.2 | 1.6 to 2.5 |
| Threads for exactly the blocks of a row | 0 | 1.1 to 2.0 |
| The sum with the residual in the product: 2 fewer launches a layer | 0.2 to 0.4 | 0.4 to 0.7 |
| Codes and scales of a block next to each other | 0 to 0.5 | 0 to 1 |

The work goes in that order. The last one changes every saved q4 file and is
left out.

## Result of part 2, before the run on a T4

Built on 2026-12-26: the input as whole numbers and the shared launches. The
other two ideas are left out. Threads for exactly the blocks of a row and the
sum with the residual save nothing or at most 0.4 ms of a token on a T4.

| | main | patch |
|---|---|---|
| Machine instructions for 256 weights, sm_75 | 1,757 | 945 |
| Conversions from int to float among them | 256 | 8 |
| Launches of a token, the 8B of the run (36 layers) | 908 | 695 |
| Launches of a token, 32B | 1,480 | 1,224 |

NVRTC waits 2 clocks between two dot products, as between two sums, and 8
between two conversions. So the new instructions run at the full rate.

| Mark | Result |
|---|---|
| Generated CUDA built as C against the interpreter | passes |
| Generated C with the portable GEMM against the interpreter | not touched, the same bits |
| Training programs | the same generated text for all 102 example programs and weights that build for CUDA |

Each input is off by at most 2^-22 of the largest in its block of 32. With
normally distributed inputs a sum of 32 products was off by at most 2e-6 of the
sum of their sizes, in two million blocks against f64. In f32 it was 2e-7. So a
reply can differ from that of main where two tokens are almost equally likely.

Worked out, not measured, milliseconds of a token. The low end is a card that
reads and computes at the same time, the high end one that does one after the
other. What was measured before lies between them:

| Card and model | main | patch | Times faster |
|---|---|---|---|
| T4, the 8B of the run | 18.8 to 35.6 | 18.0 to 29.0 | 1.04 to 1.23 |
| A100, 32B | 22.8 to 46.4 | 15.3 to 34.9 | 1.33 to 1.51 |

Run it with `modal run --detach bench/dense-answers/t4.py`.

## Result of part 3: STOP

Run once on 2026-12-27, on one Tesla T4 of Kaggle with 4 processor cores and
CUDA 13.0, with the functions, the turns and the prompt of `t4.py`. One card
and one model.

| | Tokens a second, median of 5 | Lowest to highest |
|---|---|---|
| main | 27.84 | 27.22 to 29.95 |
| patch | 38.75 | 37.68 to 39.18 |
| llama.cpp | 30.36 | 29.72 to 36.17 |

main and the patch gave the same reply. The kernel tests that `t4.py` picks
passed on the card.

| Training step, ms | First run | Second run | Smaller |
|---|---|---|---|
| main | 1,496.9 | 1,573.8 | 1,496.9 |
| patch | 1,542.8 | 1,605.3 | 1,542.8 |

That is 1.031 times the step of main and the mark is at most 1.03. The mark is
missed, so the result is STOP although the answers are above the mark of PASS.

On 2026-12-28 the code of that training step was compared without a GPU. main
`a5e488fe` and the patch generate the same `times.cu`, byte for byte. nvcc
13.0.88, the version of the run, makes the same machine code for the T4 and
the same host instructions from both. So the patch did not cause the 1.031.
The two runs of main alone are 5% apart.
