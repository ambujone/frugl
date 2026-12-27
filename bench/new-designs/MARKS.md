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

# Results

## Part 1: GO, 22 refused

Counted on 2026-12-27 with frugl at `503abf69` and transformers 5.18.0 (2026-09-30) as the
last release before October. 29 repositories have a new `model_type`. One is a quantized copy that
its name does not show (kindlingai/kimi-k3.1-pro-exlr8). Six are taken. 17 of 21 types are refused:

| Model | Created | Downloads | `model_type` | What is missing |
|---|---|---|---|---|
| baidu/Unlimited-OCR-2 | 2026-10-26 | 825,621 | unlimited-ocr | dense first layers, a softmax router with shared experts, YaRN |
| openbmb/MiniCPM-OCR-1.0 | 2026-10-21 | 531,982 | minicpm_ocr | only the wrapper: its text model is a Qwen 3.5 |
| deepseek-ai/DeepSeek-V4.1-Flash-1017 | 2026-10-17 | 405,691 | deepseek_v41 | compressed sparse attention, hyper-connections, n-gram tables |
| deepseek-ai/DeepSeek-V4.1-Flash-1214 | 2026-12-12 | 222,338 | deepseek_v41 | compressed sparse attention, hyper-connections, n-gram tables |
| thinkingmachines/Inkling-2-Small | 2026-11-04 | 201,887 | inkling2 | relative positions, attention over earlier layers' outputs |
| moonshotai/Kimi-K3.1-Pro | 2026-11-02 | 179,732 | kimi_k31 | linear attention with per-channel gates, latent experts |
| openbmb/MiniCPM5-15B-A2.5B | 2026-11-18 | 167,841 | minicpm5_moe | dense first layers, a sigmoid router with shared experts, a gate on attention |
| baidu/Unlimited-SVG | 2026-11-25 | 70,068 | deepseek_vl_v2 | as Unlimited-OCR-2 without YaRN |
| allenai/olmicro-275m-base | 2026-11-15 | 63,156 | olmicro | its own gated linear attention, no RoPE |
| LiquidAI/LFM3-VL-2B | 2026-10-19 | 60,286 | lfm3_vl | only the wrapper: its text model is an LFM3 |
| allenai/olmicro-2.7b-base | 2026-11-15 | 54,183 | olmicro | its own gated linear attention, no RoPE |
| CrowdGPT/Crowd-v1.5 | 2026-11-16 | 53,990 | crowd | LayerNorm in a Llama, a hashed table of token pairs |
| CrowdGPT/Crowd-v1.6 | 2026-12-06 | 33,427 | crowd | LayerNorm in a Llama, a hashed table of token pairs |
| OBLITERATUS/DeepSeek-V4.1-Flash-1017-obliterated | 2026-10-23 | 29,836 | deepseek_v41_text | the same, a copy of the text model |
| baidu/ERNIE-5.5-Flash-Preview | 2026-11-23 | 29,503 | ernie5_5_moe | compressed sparse attention, hyper-connections, latent experts |
| tencent/Hy4-flash | 2026-11-17 | 29,157 | hy_v4_flash | sparse latent attention, hyper-connections, n-gram tables |
| allenai/olmicro-1.4b-base | 2026-11-15 | 28,636 | olmicro | its own gated linear attention, no RoPE |
| LiquidAI/LFM3-Omni-2B | 2026-10-21 | 26,678 | lfm3_omni | only the wrapper: its text model is an LFM3 |
| microsoft/Aion-1.0-Instruct-2.3B | 2026-11-18 | 26,419 | aion_instruct | a sliding window in some layers, YaRN in the others |
| allenai/Molmo3-4B | 2026-11-24 | 26,149 | molmo3 | its tensor names: its text model is a Qwen3 |
| allenai/olmicro-810m-base | 2026-11-15 | 23,832 | olmicro | its own gated linear attention, no RoPE |
| thinkingmachines/TML-d24-varloop-research | 2026-11-18 | 20,394 | inkling2_loop | another number of loops for each token |

`frugl new OWNER/NAME` also asks PyTorch for models that it has no program for. It took none of
those tried: transformers does not know most of the types, a model that reads pictures is
refused by its class and the router of MiniCPM5-MoE changes a tensor in place. Not all were
tried, since Hugging Face answered some requests with "too many".

With old model types too, these are refused next to drafts for speculative decoding:
MiniCPM-V-4.7 35B (2026-10-07, 706,752) and 1B (2026-10-06, 544,823), whose text models are
a Qwen 3.5, Nemotron 3.5 Super VL and MiniMax-M3.1-Flash.

Weighted by downloads, three pieces open the most models that fit on a computer at home:

1. Any model that wraps a text model that frugl has: 1.87 million downloads in 5 models.
2. Mixtures of experts as DeepSeek builds them: 1.06 million in 3 models.
3. RoPE and a window for each kind of layer, with YaRN: Aion, and Unlimited-OCR-2 needs YaRN too.

## Part 2: PASS for the three families that it needs, a miss of the lines for the others

Measured on 2026-12-27 on a CPU by `crates/frugl-train/tests/families.rs`, on small models with random
weights. The reference is transformers 5.27.1 or the authors' own code. The gradient is off by
this part of its norm. The last column has the losses of the CUDA step, built as C, with the weights
in bf16 and in 4 bits.

| Design | Opens | Logit | Gradient | New compiler lines | CUDA as C |
|---|---|---|---|---|---|
| The text model of any wrapper, Qwen 3.5 inside | MiniCPM-V 4.7, MiniCPM-OCR | 3.0e-5 | 1.9e-6 | 120 for both wrappers | 3.0e-4, 1.7e-4 |
| The text model of any wrapper, LFM3 inside | LFM3-VL, LFM3-Omni | 1.3e-5 | 1.1e-6 | in the 120 | 1.7e-4, 4.1e-4 |
| A program by hand, Spark-X2.6-4B (2026-12-17) | Spark-X2.6 | 4.3e-6 | 7.3e-7 | 0 | 5.5e-5, 1.0e-4 |
| A window and RoPE for each kind of layer, YaRN | Aion, OLMo 3 | 6.7e-6, 2.5e-6 | 5.1e-7, 3.3e-7 | 374 for the two | 1.6e-4, 1.3e-4 and 6.8e-5, 5.7e-5 |
| Experts as DeepSeek-V3 has them | MiniCPM5-MoE | 3.4e-6 | 3.8e-7 | 239, above the mark | 6.5e-5, 2.7e-3 |

The lines are those that `git diff --numstat` adds outside tests. The C has the bits of the interpreter in
each. 147 programs that `frugl new` of main writes for 101 configs kept their text and none changed.

`scripts/refused-models.py 2026-10-01` counts 72 text models with more than 20,000 downloads, copies of
other models left out and locked ones too. main refuses 45 of them and this branch 37. The 8 models have
2,096,231 downloads in 30 days.

An agent that saw only the change and the claim then tried to break both. `frugl new` had taken 6 of its
configs with YaRN or RoPE fields that it read in another way than transformers, wrappers that tie the LM
head in one place only and a MiniCPM5-MoE without its head size. It now reads or refuses them.
`frugl check --like` had passed a wrong bias of a router, since `original.py` left it at 0, and had
failed a right program when the tokens held the padding token. After the changes 29 of its 37 configs
of text models match transformers and so do 16 of its 49 wrappers. The others end in an error that names
the field or the tensor, or PyTorch did not run the small model. No program is wrong without an error.

## Part 3: PASS

A fresh agent got the page, a clone, the name salyamq/olmicro-2.7b-instruct (2026-12-03) and a rule not to
change the compiler. Its program has 123 lines and as many params as the model on Hugging Face,
2,688,613,632. The first comparison passed: logits within 5.8e-5 and 192 gradients within 7.1e-4 of
their norm. The authors' code rounds to float32 on the way. With that code in float64 the agent
measured 1.2e-7 and 4.3e-8. `olmicro` in families.rs measures 1.6e-5 and 7.0e-6 at another size. The
agent had to change one import of the authors' code, which asks for another version of transformers.
The page now says how.

# The next run: the real weights on one T4

Written on 2026-12-27 before any run on a GPU. `one_t4.py` in this folder runs it with
daydreamwarrior/Spark-X2.6-4B (2026-12-17) on math problems of GSM8K. The script stops at the first mark that
it misses.

| Mark | Result |
|---|---|
| Loss of frugl on 1,024 tokens, weights in bf16, against PyTorch with the authors' code in bf16 | at most 0.02 apart |
| Memory in use on the GPU while it trains in 4 bits with `--budget 7GiB` | at most 8.0 GiB |
| Loss on problems kept back after 200 steps of 1,024 tokens | at least 10 % under the first |
| Time for everything | 120 minutes |
