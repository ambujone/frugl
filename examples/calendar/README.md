# Can your model run a calendar?

**You get 300 sealed requests to test any model on and 11,008 to train it with.** People write "Move
my shopping to happen anytime not on a weekend" and the answer is the program that does it. An answer
is right only if the whole program is right. One wrong day makes it wrong.

This needs Python 3.9 and no GPU:

```sh
git clone --depth 1 https://github.com/ambujone/frugl && cd frugl
python3 examples/calendar/prepare.py
python3 examples/calendar/score.py --simple
```

The last line shows what your model has to beat: methods without an AI get 17 of the 300 right.

| You write | You get |
|---|---|
| Move my shopping to happen anytime not on a weekend | `(Yield (UpdateCommitEventWrapper (UpdatePreflightEventWrapper (Event.id (singleton (QueryEventResponse.results (FindEventWrapperWithDefaults (Event.subject_? (?~= "shopping")))))) (Event.start_? (DateTime.date_? (Date.dayOfWeek_? (negate (Weekend))))))))` |

## Score your model

Ask it the `input` of each row of `data/test.jsonl` and save its answers in the same order:

```json
{"my model": ["(Yield ...)", "(Yield ...)"]}
```

```sh
python3 examples/calendar/score.py answers.json
```

You see its right answers next to those of the simple methods. `data/train.jsonl` holds the requests
to learn from as chats and `data/prompts.json` a prompt for a model without training.

<sub>The data is [SMCalFlow 2.0](https://github.com/microsoft/task_oriented_dialogue_as_dataflow_synthesis)
by Semantic Machines under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).
`prepare.py` picks the rows. [MARKS.md](MARKS.md) says why this job was picked.</sub>
