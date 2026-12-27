# Marks for the memory of frugl serve

Written on 2026-12-27 before the first measurement. A missed mark ends the
claim. There is no second try with other settings.

The claim: you see the memory before the start, and it stays there however many
people ask.

## Models

All created on Hugging Face in December 2026. The date is `createdAt`.

| Family | Model | Created | Started with |
|---|---|---|---|
| Llama | slm4all/SLM4ALL-v1 | 2026-12-10 | |
| OLMo 2 | amkkk/OLMo-2-0425-1B-Instruct-Plato-v4 | 2026-12-25 | `--rows 4` |
| Qwen2 | Nanthasit/sakthai-context-0.5b-merged-v9 | 2026-12-21 | |
| Qwen3 | vnillix/Chefir-1-Lite | 2026-12-08 | `--rows 4` |
| Qwen3 MoE | maxamp/moe-944m-a321m-chat | 2026-12-09 | |
| Qwen2 MoE | artorialabs/MiniIndo-1B-A100M-MoE | 2026-12-06 | `--rows 4` |
| Dory 2 | nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16 | 2026-12-20 | `--weights q4` |
| Gemma 3 | muradasz/gemma-3-270m-it-map | 2026-12-02 | `--rows 4` |
| Qwen 3.5 | microsoft/Sico-GUI-0.8B | 2026-12-04 | `--image-tokens 1024` |
| LFM3 | SlayerLab/Wrobel-Cwir-1.7B-v0.4 | 2026-12-26 | `--rows 4` |

The first list had six models that frugl refuses to load: a LoRA that was not
merged, two chat templates, two configs and a tokenizer that it cannot read. Their
places went to the models above before any of those ran: Qwen2 MoE and Gemma 3 to
another model of the family, Mistral to OLMo 2, and Nanbeige and the spare, a GPT-2,
to Dory 2.

## Load

Linux, 4 processor cores, the C backend, `--context 2048`, everything else as
frugl picks it. Up to five servers run at once, since memory and not speed is
measured. Each runs for 30 minutes. The callers take turns: one, 4 at once and 16
at once. The kind of each request comes from a fixed seed: short texts, texts that
fill most of the context, conversations that go on, tools and a schema, streams,
callers that leave in the middle, requests longer than the context and, for the
model that reads them, pictures.

## What counts

The peak is `VmHWM` of the process: the most memory it ever had, with the pages of
its libraries and files. The plan is the sum of all that frugl prints before
`serving`. The compiler is a process of its own and does not count.

| Mark | Result |
|---|---|
| Largest peak | at most 1.05 times the plan, for all 10 models |
| Smallest peak | at least 0.60 times the plan, for all 10 models |
| Growth | the most between minute 20 and 30 is at most 1% above the most between minute 10 and 20 |
| A request that does not fit | a 4xx or 503 answer that says why, and the server answers the next one |

A missed mark names the part that is over.

After the load each server gets what is made to fill its memory: 64 callers that
each send 30 MB at once and 256 that connect and send nothing. The peak with those
counts for the first mark too.
