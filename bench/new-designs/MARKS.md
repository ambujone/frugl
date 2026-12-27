# Marks for a new open model on the day it comes out

Written on 2026-12-27 before the first measurement. A missed mark ends the
claim. There is no second try with other settings.

The claim: "The model came out this morning. You are training it on your
laptop tonight."

## Part 1, the count

The models: every repository on Hugging Face that

- was created on 2026-10-01 or later (`createdAt`),
- has more than 20,000 downloads in the last 30 days (`downloads`),
- takes text and writes text. A model that also reads pictures or sound counts
  for its text model. Embedders, rerankers, diffusion and speech do not count,
- is no copy of another model in fewer bits or in another format (GGUF, MLX,
  AWQ, GPTQ, FP8, NVFP4 and so on),
- has a new `model_type`: one that the last release of transformers before
  2026-10-01 does not know.

For each one `frugl new` of main gets the config.json. It is taken or refused.

| Mark | STOP if |
|---|---|
| Models of the list that `frugl new` refuses | under 8 |

The same count without the last rule, so with old model types too, is printed
next to it. It picks what to build and does not decide.

## Part 2, the models

At least three more model families. For each, a small model with random
weights of the design, made by transformers or by the code of its authors:

| Mark | Result |
|---|---|
| Largest difference of a logit, f64 against f64 | at most 1e-4 |
| Largest difference of a gradient | at most 1e-3 |
| New lines in the compiler for each family, without tests | under 200 |
| Generated C with the portable GEMM against the interpreter | the same bits |
| CUDA code built as C against the interpreter | within what the CUDA tests allow |
| Programs that `frugl new` wrote before | the same text |

## Part 3, the page

A fresh agent gets the page "Add a model in an evening", the repository and
the name of one model that is not in part 2.

| Mark | Result |
|---|---|
| Largest difference of a logit of its model | at most 1e-4 |
