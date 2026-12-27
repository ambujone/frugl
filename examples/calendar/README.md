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

## Teach it to a 35B AI

A training step of a model with 35 billion parameters plans at 6.91 GiB of GPU memory. In a free
Kaggle notebook with the accelerator GPU T4 x2 and the internet on, run:

```sh
!git clone -q --depth 1 https://github.com/ambujone/frugl
!python3 -u frugl/examples/calendar/one_t4.py 35b
```

It takes one T4, holds it to 7.5 GiB, asks the model, trains it, asks it again and prints how many
of the sealed requests are right. It ends after at most 6 hours. Write `4b` in place
of `35b` for a model with 4 billion parameters, which plans 6.88 GiB.

## Teach it your own commands

Any system with commands works the same way, such as an order desk or a building control. Write what
people ask and the command that does it into `train.jsonl` and some more rows into `val.jsonl`, a
row on each line:

```
{"messages": [{"role": "system", "content": "Turn the request into a command."}, {"role": "user", "content": "Lights off in room 4"}, {"role": "assistant", "content": "light(room=4, on=false)"}]}
```

Then plan and train it on your NVIDIA GPU:

```sh
frugl download Qwen/Qwen4-35B-A3B-FP8
frugl new Qwen/Qwen4-35B-A3B-FP8 --lora 16 --weights q4 --chat --batch 4 --context 192 -o job.frugl
frugl plan job.frugl --backend cuda --budget 6.5GiB
frugl train job.frugl --backend cuda --budget 6.5GiB --tokenizer tokenizer.json --save job.ck
```

`frugl new` says which files go next to `job.frugl` before you train.

<sub>The memory is what `frugl plan` prints for a rank-16 LoRA step on 4 rows of 192 tokens with
weights in 4 bits, with what CUDA takes. 16.88 GiB of the weights wait in the memory of the
computer. The model is [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B), created
2026-12-03, and the small one is [Sico-GUI-4B](https://huggingface.co/microsoft/Sico-GUI-4B),
created 2026-12-04. The data is [SMCalFlow 2.0](https://github.com/microsoft/task_oriented_dialogue_as_dataflow_synthesis)
by Semantic Machines under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).
`prepare.py` picks the rows. [MARKS.md](MARKS.md) says why this job was picked and has the marks, written before the run.</sub>
