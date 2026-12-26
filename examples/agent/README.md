# An agent that gets better at its own work

**Your agent gets better at its own work and you do not change its code.** This one got
61 of 173 new questions right before and 118 after, on average over three runs. It never
trained on these kinds of questions.

You need frugl 0.5.15 or newer and Python 3 on a Mac or Linux:

```sh
git clone https://github.com/ambujone/frugl
frugl/examples/agent/run.sh
```

[agent.py](agent.py) answers questions about a shop. It asks its model, runs the SQL
that the model writes on `shop.db` and gives the result back until the model answers.
It knows nothing of training. It reads the address of its model from
`OPENAI_BASE_URL`, as OpenAI's Python library does.

`run.sh` downloads Qwen3-0.6B (1.5 GB), scores the agent, trains it on its own runs and
scores it again. Training is planned to fit in 7 GiB of memory. Options after `run.sh` go
to frugl. On a MacBook Air with an M4 chip all of it took 33 minutes after the download
with `run.sh --backend metal`.

## What a step does

These lines in [agent.frugl](agent.frugl) connect your agent to the training:

```
  reward    "python3 reward.py";
  agent     "python3 agent.py";
  sample    group 8, tokens 96, temperature 1.0;
  accumulate 2;
```

A step takes 2 questions and runs the agent 8 times on each. frugl answers its requests
with the weights that it trains. There is one program and one copy of the model.
[reward.py](reward.py) gives a run 1 if the answer that it printed is right and 0 if
not. Then the step makes what the model wrote in the better runs more likely. It learns
only from what the model wrote and not from what the database gave back.

## Results

The agent was trained on 7 kinds of questions, such as `How many orders went to Lima?`.
It was scored on 173 questions of 8 other kinds, such as `How many orders did Ada send
to Lima?`.

| Right of 173 | Before | Seed 1 | Seed 2 | Seed 3 |
| --- | ---: | ---: | ---: | ---: |
| The agent | 61 | 118 | 122 | 113 |

That is 32.8 points more (95% range 25.6 to 40.1). Three of the 8 kinds bring the gain.

It needs a reward that knows what is right. With a coin in place of `reward.py` two runs
got 7 and 65 of 173 right. Every run was on a CPU with the 40 steps and the 7 GiB budget of
`agent.frugl`. One more run on the graphics chip of the MacBook Air went from 62 to 124.

## Your own agent

1. Write the tasks to `train.jsonl` and `val.jsonl`, one a line:
   `{"prompt": "...", "answer": ...}`, with whatever your reward needs.
2. Let your agent read the prompt on stdin, print its answer and find its model in
   `OPENAI_BASE_URL`. It has to use the chat completions API and not the Responses API.
3. Score what it printed in `reward.py`, for example with a test or a database. Several
   runs go at once in the same folder, so an agent that writes a file needs a new name
   for each run. Train with test data, as every run really does what your agent does.
4. Write the program with `frugl new MODEL --grpo --lora 16 --batch 4 --context 384 -o
   my-agent.frugl`. Add your `agent` line below `reward` and set `lr = 2e-5`. Raise the
   context if your agent sends longer messages.
5. Put the model's `model.safetensors`, `tokenizer.json` and `tokenizer_config.json` next
   to it and run `frugl train my-agent.frugl --tokenizer tokenizer.json --save my-agent.ck`.

The [language reference](../../docs/language.md#the-train-block) describes the `agent`
line.
