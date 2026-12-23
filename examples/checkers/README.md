# Checker templates

You can score a model on code, JSON or SQL with a program and no person. These are
three reward scripts for jobs that a program can check: code that must pass
unit tests, JSON that must match a schema and SQL that must return the
right rows. Each one speaks the same protocol as
[examples/grpo/reward.py](../grpo/reward.py), so it can be the `reward`
command of GRPO training. Each comes with 6 sample prompts in
`prompts.jsonl`. The scripts need nothing but Python 3.

## Score a model's replies

From this directory, download SmolLM2-135M-Instruct, draw 8 replies to
each prompt of one template and score them:

```sh
curl -fL --retry 5 --retry-all-errors --fail-early -C - -o "#1" \
  "https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct/resolve/main/{config.json,model.safetensors,tokenizer.json,tokenizer_config.json}"
frugl new config.json -o model.frugl --context 512
frugl sample model.frugl --load model.safetensors --tokenizer tokenizer.json --prompts sql-rows/prompts.jsonl --samples 8 --temperature 1 --tokens 200 -o replies.jsonl
python3 score.py sql-rows/reward.py sql-rows/prompts.jsonl replies.jsonl
```

`score.py` sends each prompt's replies to the reward script as training
would and prints the rewards and their mean. Replies written by hand work
too: one JSON line each with `line`, the prompt's line, and `text`.

Each was tested for scoring so far: on 48 replies of SmolLM2-135M-Instruct (8 for each
prompt, at temperature 1) and on hand-written replies. A right answer to
each of the 6 prompts scored 1, and each cheat listed below scored 0.

## python-tests: a function must pass unit tests

Each prompt asks for a Python function. The line's `tests` are assert
statements that the prompt does not show, and the reward is the fraction
of them that pass. To use your own, write your prompts and put your
asserts in `tests`. Scoring tested, not trained: SmolLM2-135M-Instruct's
replies scored 0.247 on average.

- An empty reply or one without code scores 0.
- Copying the expected values does not work: the tests are not in the
  prompt.
- Printing a fake result, exiting early or replacing `exec` in builtins
  scores 0: the runner writes the count with a secret after the tests.
- An endless loop or a flood of output scores 0: each reply gets 5
  seconds, and its output is thrown away.
- A result whose `__eq__` always says true: code that mentions `__eq__`
  scores 0.

This runs the model's code on your machine, in its own process with a
time limit, but with no other sandbox. Use a container or a VM if that
matters.

## json-schema: the reply must be JSON that matches a schema

Each prompt asks for fields from a text as JSON. A reply must be JSON,
alone or in a ```` ```json ```` block, that matches the line's `schema`.
The reward is the fraction of the line's `expected` fields it got right,
or 1 if there are none. The check covers a small part of JSON Schema:
`type`, `properties`, `required`, `additionalProperties: false`, `items`
and `enum`. To use your own, put your schema and the right values in each
line. Scoring tested, not trained: SmolLM2-135M-Instruct's replies scored
0.049 on average.

- An empty reply, prose around the JSON or broken JSON scores 0.
- Placeholder values such as `"string"` score 0 on the `expected` fields.
- An empty object or extra keys score 0: they break `required` or
  `additionalProperties: false`.

## sql-rows: a query must return the right rows

Each prompt asks for one SQLite query on the small shop database that
`shop.sql` builds. A reply, alone or in a ```` ```sql ```` block, scores 1
if it returns the same rows as the line's `answer` query, in the same
order only if the answer has `ORDER BY`. To use your own, put your tables
and rows in `shop.sql` and a right query in each line's `answer`. Scoring
tested, not trained: none of SmolLM2-135M-Instruct's replies was right,
so every group would tie and GRPO would teach it nothing. Try a larger
model.

- An empty reply or invalid SQL scores 0.
- Literal answers such as `SELECT 7` score 0: a query must read a table.
- Writes, `ATTACH`, `PRAGMA` and a second statement are refused.
- A slow query stops after 2 seconds, and more than 10,000 rows scores 0.

Not caught: a literal read from a table, such as
`SELECT 'Eve' FROM customers LIMIT 1`. Keep the rows out of the prompts.

## Train with one

Put a template's files in a directory with the model's files, and its
prompts as `train.jsonl` and `val.jsonl`, with many more prompts than 6.
`frugl new config.json --grpo --lora 16 --context 512 -o task.frugl`
writes the program, which runs `python3 reward.py` in that directory.
[Training with a reward](../../docs/guide.md#training-with-a-reward-grpo)
in the guide says how to train and check the base model first.
