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

## Results

Measured on 2026-12-27 on Linux with 4 processor cores and 16 GB of memory. Before is
public main at `5b2ef20d`. After is the same load, models and options with this change.
The plan is the sum of all lines with memory. Sizes are MiB. The peak has the 64 and
256 callers at the end in it. Growth is that of the 30 minutes before them.

| Model | Plan before | Peak before | Plan after | Peak after | Peak to plan | Growth |
|---|---|---|---|---|---|---|
| SLM4ALL-v1 | 10256 | 3513, killed | 869 | 791 | 0.91 | 0.2% |
| OLMo-2-0425-1B-Instruct-Plato-v4 | 5724 | 7546, killed | 5888 | 5532 | 0.94 | 0.0% |
| sakthai-context-0.5b-merged-v9 | 10250 | 7797 | 1393 | 1304 | 0.94 | 0.1% |
| Chefir-1-Lite | 3707 | 3550, killed | 3881 | 3542 | 0.91 | 0.0% |
| moe-944m-a321m-chat | 10260 | 7360, killed | 2468 | 2404 | 0.97 | -0.1% |
| MiniIndo-1B-A100M-MoE | 2465 | 6218, killed | 2591 | 2300 | 0.89 | 0.0% |
| Nemotron-Labs-Dory2.0-4B | 2591 | 2760, stopped | 2939 | 2736 | 0.93 | 0.0% |
| gemma-3-270m-it-map | 837 | 4369, killed | 1044 | 835 | 0.80 | 0.0% |
| Sico-GUI-0.8B | 1966 | 6351, killed | 2314 | 2020 | 0.87 | 0.3% |
| Wrobel-Cwir-1.7B-v0.4 | 3471 | 6993, killed | 3625 | 3513 | 0.97 | 0.0% |

Killed: the kernel ended the server while the 64 callers sent, for lack of memory. It
shared the computer with one to three others, and its peak is that of the last look
before. Stopped: this test ended it then, as the computer had less than 0.9 GB left.

After the change all ten servers answered the next request. Every mark holds on this
CPU. No GPU and no Mac was measured.

These runs of 30 minutes came before the last fixes. The final code ran the same load for
4 minutes with each model: the peak was 0.81 to 0.97 times the plan and all ten answered
after the 64 and 256 callers. Growth was not measured again.

The 30 MB bodies test the room for requests only on Sico-GUI-0.8B, which reads pictures. The
other nine refuse a body above 10 MiB before they read it.

What was over the plan before was the server: bodies of up to 32 MB from any number of
callers, each read, copied and turned into tokens at once. What was far under it was
the room for kept conversations, which counted as many as could ever fit. Before the
floods SLM4ALL-v1 grew by 42% between the last two times of ten minutes and the two
other models of one row by 12%, from the conversations that they kept.

The bytes of the program and for each token of the tokenizer in the plan were measured
on SLM4ALL-v1, sakthai, gemma-3-270m and Sico-GUI, so those four are not independent of
the plan. The other six are.

## With tools, agents and saved states

Written on 2026-12-28 before the first measurement of the branch that has the memory of
the server and the coding agents. A missed mark ends the claim. There is no second try
with other settings.

The models, their options, `--context 2048` and the four processor cores are those above.
Each server runs for 10 minutes, up to three at once. The load has two more kinds of
request: `agent`, a conversation of four turns with 20 tools whose schemas have lengths,
patterns and lists, half of them to `/v1/responses`, and `held`, a question to
`/v1/responses` that is a stream. After the load come the 64 callers with 30 MB and the 256
that send nothing. Then 16 callers at once each send a schema that is made to take as much
memory as it can.

| Mark | Result |
|---|---|
| Servers that go on | 10 of 10 answer the next request after each flood |
| Largest peak (`VmHWM`) | at most the printed plan, for all 10 |
| Smallest peak | at least 0.60 times the plan, for all 10 |
| A request that does not fit | a 4xx or 503 answer that says why |
| `frugl serve --budget` of 0.5.15 | picks and refuses the same as before, `serve_keeps_the_budget_of_0_5_15` |
| Agents and SDKs that install without an account | each finishes the ten tool calls 20 of 20 times, and each call fits its schema |

### What came out

Measured on 2026-12-28 at the commit "fix(serve): keep the tools of a reply once and refuse
a schema that is too large with 400", on Linux with 4 processor cores and 13.35 GiB of memory
for all servers together. Sizes are MiB. The peak has the three floods in it.

| Model | Plan | Peak | Peak to plan | Goes on |
|---|---|---|---|---|
| SLM4ALL-v1 | 915 | 817 | 0.89 | yes |
| OLMo-2-0425-1B-Instruct-Plato-v4 | 5929 | 5539 | 0.93 | no |
| sakthai-context-0.5b-merged-v9 | 1444 | 1324 | 0.92 | yes |
| Chefir-1-Lite | 3932 | 3577 | 0.91 | yes |
| moe-944m-a321m-chat | 2519 | 2422 | 0.96 | yes |
| MiniIndo-1B-A100M-MoE | 2642 | 2347 | 0.89 | yes |
| Nemotron-Labs-Dory2.0-4B | 5171 | 4083 | 0.79 | yes |
| gemma-3-270m-it-map | 1085 | 899 | 0.83 | yes |
| Sico-GUI-0.8B | 3031 | 2634 | 0.87 | yes |
| Wrobel-Cwir-1.7B-v0.4 | 4157 | 3879 | 0.93 | yes |

| Mark | Result | |
|---|---|---|
| Servers that go on | 9 of 10 | missed |
| Largest peak | 0.96 times the plan | holds |
| Smallest peak | 0.79 times the plan | holds |
| A request that does not fit | a 400, 413 or 503 answer, none lost | holds, but for the 16 of the server that ended |
| `frugl serve --budget` of 0.5.15 | the test passes | holds |
| Agents and SDKs | 22 of 22 finish 20 of 20 times and each call fits its schema, see [bench/agents](../agents/MARKS.md) | holds |

The claim ends here. The kernel ended OLMo in the last flood, as the three servers that this
test ran at once took more than the 13.35 GiB. Their plans add up to 13.7 GiB. The server
itself was 390 MiB below its plan. Alone on the computer, with the same load and options, it
went on after all three floods with a peak of 5567 MiB. That run does not count for the mark.

Three of the ten models have a chat template with tools: Chefir, Dory and Sico-GUI. The
others refuse tools, so their load has the schemas of `response_format` and `text.format`.
Dory answered 5 requests before the floods, as it is the slowest here.

An earlier version of this branch went over its plan in a review before these runs: an error
repeated 10 MB of a request seven times as long, and the server took 1032 MiB of 915. Now an
error has at most the first 100 characters of a name. The same request leaves it at 796.
