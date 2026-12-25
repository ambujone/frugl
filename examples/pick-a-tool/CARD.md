---
license: apache-2.0
base_model: Qwen/Qwen3-0.6B
language: en
pipeline_tag: text-generation
tags: [tool-calling, function-calling, frugl]
---

# Pick the right tool for a request with a 0.6B model on your own computer

Give it a request and your list of tools. It answers with one call that has the arguments the user
gave, or with `none`. Your agent then needs its large model only for the rest.

```
frugl serve ambujone/pick-a-tool-0.6b
```

Send your `tools` to `http://127.0.0.1:8080/v1` as you do with OpenAI's API and start the system
message with this text, which the model learned with:

```
Pick the one tool that does what the user asks and call it. Fill in only the arguments that the user gave and leave out all others. If no tool in the list fits the request, reply with the word none.
```

**TUNED of 400 requests right, with tools that it never saw.** The same model had START
before the training and simple rules get RULES.

<sub>Test: 400 first requests of Schema-Guided Dialogue with 8 tools each. Right means the right tool
with every argument that the user gave and no other. In 80 of them no tool fits. START is Qwen3-0.6B with
the better of two prompts. On `live_multiple` of the Berkeley leaderboard, counted by our own script, it got
BFCL_TUNED of 1,053 and BFCL_START before. The training used one Tesla T4.</sub>

## Teach it your own tools

```
git clone https://github.com/ambujone/frugl && python3 frugl/examples/pick-a-tool/run.py
```

It makes the data, trains and scores. Add your rows to `data/train.jsonl` first.

## Data

It learned from 20,563 requests that people wrote: MASSIVE 1.0 (Amazon, CC BY 4.0, text from SLURP),
CLINC150 (CC BY 3.0) and Taskmaster-1 (Google, CC BY 4.0). We turned the labels into tool calls. The
tests are Schema-Guided Dialogue (CC BY-SA 4.0) and BFCL (Apache 2.0). Nothing was learned from them.
