# Marks: coding agents on `frugl serve`

Written on December 27, 2026, before the first measurement.

The claim: coding agents and apps work with a local model on frugl as they do
with a cloud API. "Point your coding agent at your own computer. Change one
line, pay for no call."

What is judged is the protocol and not the answer of the model.

## The kill test

Real clients ask `frugl serve` with a small model: the SDKs of OpenAI and
Anthropic for Python and JavaScript and at least four open-source coding agents
or agent frameworks that install without an account. If nothing breaks, the work
stops and the table of what was tried is the result.

A protocol fault is one of these:

- the client raises an error or retries because of the form of a reply
- a tool call is lost, comes as text, or does not fit the schema of its tool
- a stream ends without its end event, its stop reason or its token counts
- a request that the client sends by default is refused
- a prompt longer than the context gives an answer, or an error that the client
  does not take for a full context where it knows such an error

## The marks

| Mark | Passed if |
|---|---|
| Ten tool calls | each client finishes a scripted task of ten tool calls 20 of 20 times without a protocol fault |
| Prompt cache | in the second request of a session with a 10,000 token prompt no token of the unchanged prompt is computed twice, counted in tokens |
| Schema | every tool call of the runs above fits the schema of its tool, checked by a validator that is not part of frugl |
| One line | one page has one line to copy for each client |
| Proof | a test in the repo replays the requests of each client without a network |

A mark that is missed ends the claim. It is not measured again with other
settings.

## The results

Measured on December 27, 2026 at the commit "docs: say what a coding agent gets
in exact words" with `run.py --runs 20 --at-once 4`, the versions in [README.md](README.md) and a
context of 32,768 tokens. A script wrote the replies in place of a model. The
template is that of Qwen 3.5. Tokens are counted with the tokenizer of Sico-GUI
0.8B, which was created on December 4, 2026.

| Mark | Result | |
|---|---|---|
| Ten tool calls | 21 of 22 clients 20 of 20 times, Qwen Code 0 of 20 | missed |
| Prompt cache | Claude Code: 13,099 tokens in the second request, 38 computed, none of the 12,991 before twice | passed |
| Schema | 4,460 of 4,460 calls fit, checked by Python's jsonschema | passed |
| One line | [docs/coding-agents.md](../../docs/coding-agents.md) | passed |
| Proof | `replays_the_agents` | passed |

The claim ends here. Qwen Code made its ten calls in each run, but it also asks
for `/props` to learn the size of the context, which frugl refused with 404. A
request that is refused is a fault by the list above. Since then `/v1/models`
gives that size as `max_model_len` and Qwen Code no longer asks for `/props`. With
that change it finished 20 of 20 times, which does not count for the mark.

An earlier try of the same commit ended in its round 19 of 20, when the disk was
full. Its 18 whole rounds gave the same result for each client.

The other agents with a prompt of 5,000 tokens or more, each with its second
request of a session:

| Client | Prompt | Computed |
|---|---|---|
| Codex | 8,325 | 72 |
| OpenCode | 7,631 | 109 |
| Qwen Code | 9,075 | 31 |
| Crush | 6,095 | 56 |

Without the cache the whole prompt is computed each time. That number is worked
out, since frugl has no switch that turns the cache off.

## Once more with the memory plan

Measured on December 28, 2026 at the commit "test(bench): run the T4 script with tools and
agents in 40 minutes", where `frugl serve` also stays in the memory that it prints. The marks
are in [bench/serve-memory](../serve-memory/MARKS.md). The clients, the versions, the script
in place of a model and the options are those above. All 22 clients finished the ten tool
calls 20 of 20 times without a protocol fault and each call fits the schema of its tool.

## A small model of December 2026

Written on December 27, 2026, before the first job ran.

[Sico-GUI 0.8B](https://huggingface.co/microsoft/Sico-GUI-0.8B) was created on
December 4, 2026 and has 852,985,920 weights. It does the ten jobs of
[tasks.py](tasks.py) five times each with pi and with OpenCode, in q4 and a
context of 32,768 tokens, with at most 600 seconds for a job.

| Mark | Passed if |
|---|---|
| Protocol | no reply of any job has a protocol fault |
| Jobs | the model can do a job if it is done in 4 of 5 runs with an agent |

The list of the jobs that pass is the result, also if it is empty.

### What came out

Measured on December 27, 2026. With pi all ten jobs ran five times:

| Job | Done |
|---|---|
| say a value of a file | 5 of 5 |
| count with a command | 5 of 5 |
| write a file | 5 of 5 |
| change a value | 5 of 5 |
| fix a bug | 1 of 5 |
| find the file | 0 of 5 |
| rename a function | 0 of 5 |
| write a function | 0 of 5 |
| add up a column | 0 of 5 |
| commit | 0 of 5 |

| Mark | Result |
|---|---|
| Protocol | 2,431 calls with pi, each fits the schema of its tool, no fault |
| Jobs | the first four |

The other jobs often end in one command that the model repeats until the time is
up. OpenCode got as far as two runs of the first job, neither of them done, when
the time for the work was up.

A first start was stopped in its first job and its runs are not counted: the
model had left its folder, so all jobs ran again where only their own folder can
be written.
