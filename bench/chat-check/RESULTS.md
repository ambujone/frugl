# See what your model will learn: results

## 1. Kill test, 2026-12-27

**11 of 20 models differ. The mark was 3.** Measured with transformers 5.27.1,
trl 1.20.0, unsloth_zoo 2026.12.13 and tokenizers 0.23.3 by
[killtest.py](killtest.py) on the models that [models.py](models.py) found. The
letters are those of [MARKS.md](MARKS.md): a, the model reads other tokens
before its reply in chat than in training. b, the loss counts a token that the
prompt already holds. c, nothing teaches the model to end the last reply.

| Model | Created | Downloads | TRL | Unsloth |
| --- | --- | --- | --- | --- |
| lmstudio-community/Qwen4-35B-A3B-MLX-4bit | 2026-12-04 | 2,291,966 | - | - |
| lmstudio-community/Muse-Glimmer-1.5-30B-MLX-4bit | 2026-12-20 | 1,132,041 | b | - |
| unsloth/Qwen4-35B-A3B-MLX-4bit | 2026-12-03 | 184,595 | b | - |
| kindlingai/ling-3.2-flash-exlr8-k2-k3-k4 | 2026-12-09 | 163,359 | refuses | b |
| shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-3.5-10.6GB | 2026-12-05 | 157,088 | - | - |
| kindlingai/inkling-2-small-exlr8-k2-k3-k4 | 2026-12-08 | 97,045 | - | - |
| slm4all/SLM4ALL-v1 | 2026-12-10 | 93,706 | refuses | - |
| CrowdGPT/Crowd-v1.6 | 2026-12-06 | 33,514 | a | - |
| kindlingai/deepseek-v4.1-flash-1214-exlr8 | 2026-12-16 | 31,861 | refuses | b |
| Nanbeige/Nanbeige4.3-3B | 2026-12-08 | 30,255 | refuses | b |
| mlx-community/NemoChonk-Nano-95B-A7B-Preview-oQ4e-mtp | 2026-12-18 | 29,890 | refuses | - |
| internlm/Sage-Evolve-35B | 2026-12-03 | 23,253 | a | ab |
| nvidia/Nemotron-Labs-Cascade-3-30B-A3B | 2026-12-18 | 22,136 | refuses | b |
| zai-org/GLM-5.4-BF16 | 2026-12-01 | 18,256 | - | bc |
| LumineResearch/Lumine2 | 2026-12-02 | 18,031 | refuses | - |
| CrowdGPT/Crowd-v1.7 | 2026-12-16 | 13,444 | refuses | - |
| Nanthasit/sakthai-context-3b-merged-v3 | 2026-12-19 | 12,003 | - | - |
| RecursiveSI/flint-v1.1 | 2026-12-02 | 11,297 | refuses | c |
| black-forest-labs/flung-8b | 2026-12-04 | 10,953 | a | - |
| gostar77/NemoChonk-Nano-95B-A7B-Preview-radiance | 2026-12-17 | 8,372 | refuses | - |

"refuses" is TRL's error for a template without `{% generation %}` that it has
no copy of. It does not count as a difference. Six of the 11 have only b, the
mildest one. The other five have a or c.

## 2. The checker, 2026-12-27

Measured by [measure.py](measure.py) and [compare.py](compare.py) with the
release build of `frugl check --chat`, against what [reference.py](reference.py)
got from the real tools.

| Mark | Result |
| --- | --- |
| Names the fault of the 5 issues | 5 of 5: TRL 8182, mlx-lm 2062 with `--answer-with thinking_option=off`, mlx-lm 2118, axolotl 4318, Unsloth 23522 |
| No warning on the 5 most downloaded models without a difference | 5 of 5 |
| The tokens of transformers for 20 models and 2 chats, training and prompt | 40 of 40 chats |
| Under 5 seconds for 20 messages, start to written page | 1.5 s for the slowest of 20 models in the slowest of three runs, on the CPU of the test machine |

The five models without a warning are lmstudio-community/Qwen4-35B-A3B-MLX-4bit
(2026-12-04), shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-3.5-10.6GB
(2026-12-05), kindlingai/inkling-2-small-exlr8-k2-k3-k4 (2026-12-08),
slm4all/SLM4ALL-v1 (2026-12-10) and
mlx-community/NemoChonk-Nano-95B-A7B-Preview-oQ4e-mtp (2026-12-18).

Of the 11 models of the kill test the checker warns about 9. TRL swaps the
templates that it knows for its own copy, which causes the `a` of TRL for
Crowd-v1.6 and flung-8b. The checker shows the template in the folder.

**The code was written with these 20 models at hand.** An early build warned
about two of the five by mistake, because it did not know how Unsloth picks the
start of a reply. So the first run on the next 19 models of the same list is the
better test. A twentieth had its safeguards taken out, so it is left out as
[MARKS.md](MARKS.md) says.

| The next 19 models | First run | Now |
| --- | --- | --- |
| The tokens of transformers | 36 of 38 chats | 38 of 38 |
| The learned tokens of TRL | 4 of 4 chats | 4 of 4 |
| The learned tokens of Unsloth | 34 of 35 chats | 37 of 37 |
| A warning where the kill test finds a difference with Unsloth | - | 9 of 9 models |
| A warning where it finds none | - | 0 of 10 models |

The first run missed the names of the start and end tokens of one model, which
are now read from `tokenizer_config.json`. The reply starts that Unsloth finds
for these models were known before, so the row of Unsloth is not blind.
[compare.py](compare.py) counts no chat from which the real tool learns nothing.

**Odd chats.** A review with 18 unusual chats broke the first version: two
replies in a row gave wrong marks and a crash. The code now follows Unsloth's
rule more closely. [odd.py](odd.py) puts these chats, with tools, reasoning,
empty replies and more, through the 39 models:

| 18 odd chats | Same as the real tool |
| --- | --- |
| The tokens of transformers | 647 of 649 |
| The learned tokens of Unsloth | 645 of 649 |

The two other token rows are SLM4ALL-v1, for which transformers leaves out a step
that its `tokenizer.json` asks for. frugl does what the file says. The other two
are replies that hold a typed `<|im_start|>`.

**The advice.** For 12 models for which the checker says that Unsloth learns what
the prompt holds, the two options that it advises were given to Unsloth's own
function. It then learned from the first token after the prompt, in 24 of 24
chats.

mlx-lm and axolotl were read and not run.

The next 19 models: nace-ai/Qwen4-35B-A3B-MLX-4bit (2026-12-04),
nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16 (2026-12-20),
tencent/Hy4.1-flash (2026-12-22),
Zyphra/ZAYA1.5-8B-Diffusion (2026-12-09),
inferencerlabs/Ergo-MLX-Q3i (2026-12-02),
Maincode/Matilda-Quokka-1-40B (2026-12-14),
GeneralReasoning/Relic-Y2K-20B-Chat (2026-12-17),
deep1024/dimbench-rfq-qwen3-vl-4b-grpo (2026-12-09),
Sandflow/dust-research-v1-9b (2026-12-04),
trl-internal-testing/tiny-Qwen2ForCausalLM (2026-12-02),
TaichuAI/ZDTaichu5.1-4B (2026-12-18),
perplexity-ai/hydra-1-flash (2026-12-15),
tencent/WePocketModel1.0-2B-MLX-4bit (2026-12-09),
LoyalAI/Pack-of-Pups (2026-12-17),
microsoft/Sico-GUI-2B (2026-12-04),
Rhine-AI/basil-1b (2026-12-08),
trl-internal-testing/tiny-MistralForCausalLM-0.3 (2026-12-08),
inclusionAI/Agent-Venus-125BA6B (2026-12-22),
third-intelligence/edama-petit-0.1-31b-a3b (2026-12-14).
