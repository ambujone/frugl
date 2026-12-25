# An agent that gets better at its own work

**The same agent answers 61 of 173 new questions right before and 118 after**, on average
over three runs. frugl trains the model behind it on its own work. The agent's code is
not changed and the questions are of kinds that it never trained on.

```sh
examples/agent/run.sh
```

[agent.py](agent.py) answers questions about a shop. It asks its model, runs the SQL
that the model writes on `shop.db` and gives the result back until the model answers.
It knows nothing of training: it only reads the address of its model from
`OPENAI_BASE_URL`, as agents with OpenAI's Python library do.

`run.sh` downloads Qwen3-0.6B, scores the agent, trains it on its own runs and scores it
again. Options go to frugl, such as `examples/agent/run.sh --backend cuda`. You need
Python 3 and no packages.

## What a step does

These lines in [agent.frugl](agent.frugl) are all there is to it:

```
  reward    "python3 reward.py";
  agent     "python3 agent.py";
  sample    group 8, tokens 96, temperature 1.0;
  accumulate 2;
```

A step takes 2 questions and runs the agent 8 times on each. frugl answers its requests
with the weights that it trains, so there is one program and one copy of the model.
[reward.py](reward.py) gives a run 1 if the answer that it printed is right and 0 if
not. Then the step makes what the model wrote in the better runs more likely. The
answers of the database are read and not learned.

## Results

The agent was trained on 7 kinds of questions, such as `How many orders went to Lima?`.
It was scored on 173 questions of 8 other kinds, such as `How many orders did Ada send
to Lima?`.

| Right of 173 | Before | Seed 1 | Seed 2 | Seed 3 |
| --- | ---: | ---: | ---: | ---: |
| The agent | 61 | 118 | 122 | 113 |

That is 32.8 points more (95% range 25.6 to 40.1). Before, the model often forgot the
`where` of a query, so it gave the total of all orders for each product:

| Kind of question | Of | Before | After, 3 seeds |
| --- | ---: | ---: | ---: |
| How many plums were ordered in total? | 40 | 1 | 20, 25, 9 |
| How many orders did Ada send to Lima? | 40 | 1 | 25, 21, 31 |
| What is the value of all plums in stock, price times stock? | 40 | 11 | 22, 24, 21 |
| The 5 other kinds | 53 | 48 | 51, 52, 52 |

The gain comes from the reward. With a coin in place of `reward.py` the same training
does not help: the agent got 7 right after it. Every run had the 40 steps and the 7 GiB
budget of `agent.frugl` on a 4-core Linux server, and the score is that of the last step.

## Your own agent

1. Write the tasks to `train.jsonl` and `val.jsonl`, one a line:
   `{"prompt": "...", "answer": ...}`, with whatever your reward needs.
2. Put the command that starts your agent in the `agent` line. It gets the prompt on
   stdin and prints its answer.
3. Score what it printed in `reward.py`. The score can come from a test, a database or
   a file that the agent wrote.
4. `frugl new MODEL --grpo --lora 16 -o agent.frugl` writes the program for another
   model.

The [language reference](../../docs/language.md#the-train-block) describes the `agent`
line.
