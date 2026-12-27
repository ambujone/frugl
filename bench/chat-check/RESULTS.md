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
