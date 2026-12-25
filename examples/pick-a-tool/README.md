# Teach a small AI to pick the right tool

Give a small AI a request and a list of tools. It names the one that fits and fills in what
the user said, or it says none. It learns this from **20,563 requests that people wrote**
and it is tested on tools that it has never seen. One command makes the data, trains
Qwen3-0.6B on a free T4 and scores it:

```sh
python3 run.py
```

For example:

| Request | Answer |
|---|---|
| Is there a bus that goes from Anaheim to Sacramento? I'm planning to make that trip on the 8th | `FindBus(from_location="Anaheim", to_location="Sacramento", leaving_date="the 8th")` |
| I need one room in a hotel | `SearchHotel(number_of_rooms="1")` |
| I need to pick up a medium-sized rental car (and no tool rents cars) | `none` |

## The mark

It was written down before the training. Right means the right tool with every argument that
the user gave and no other.

- **260 of 400** requests right with tools that it never saw.
- **100 more** than Qwen3-0.6B gets before the training with the prompt that suits it best.
- **60 more** than the simple rules in [rules.py](rules.py).
- On the 1,053 requests of `live_multiple` in the [Berkeley leaderboard](https://gorilla.cs.berkeley.edu/leaderboard.html)
  at least as many as before the training. The leaderboard has 56.1% for Qwen3-0.6B and 80.9%
  for Qwen3-32B.

The rules get 206 of the 400, so the mark is 266. On 100 practice requests the rules got 48
right and Qwen3-0.6B got 21 before the training.

## The data

| | Rows | From | License |
|---|---|---|---|
| Learn | 9,133 | [MASSIVE 1.0](https://github.com/alexa/massive) by Amazon, its text from [SLURP](https://github.com/pswietojanski/slurp) | CC BY 4.0 |
| Learn | 9,989 | [CLINC150](https://github.com/clinc/oos-eval) | CC BY 3.0 |
| Learn | 1,541 | [Taskmaster-1](https://github.com/google-research-datasets/Taskmaster) by Google | CC BY 4.0 |
| Test | 400 and 100 to practice | [Schema-Guided Dialogue](https://github.com/google-research-datasets/dstc8-schema-guided-dialogue) by Google | CC BY-SA 4.0 |
| Test | 1,053 | [BFCL v3 live](https://huggingface.co/datasets/gorilla-llm/Berkeley-Function-Calling-Leaderboard) by Berkeley | Apache 2.0 |

- People wrote the requests and people labelled them. The descriptions of the 148 tools to learn
  from are ours. They are in [tools.json](tools.json).
- The tests come from other sources than the training and share no tool with it. Requests that
  are nearly the same as one of a test were taken out.
- In every fifth test request the right tool is missing from the list, so the answer is none.
- 100 more rows are kept back to watch the loss.

## Run it

You need an NVIDIA GPU with 16 GB, such as the free T4 of Colab or Kaggle, Python 3 and a frugl
newer than 0.5.13. The training plans 13.27 GiB. This builds frugl on Ubuntu, then trains and
scores:

```sh
sudo apt-get update && sudo apt-get install -y build-essential libopenblas-dev python3-venv
curl -fsSL https://sh.rustup.rs | sh -s -- -y --profile minimal && . ~/.cargo/env
python3 -m venv ~/.frugl-cuda && ~/.frugl-cuda/bin/python3 -m pip install nvidia-cublas-cu12
git clone --depth 1 https://github.com/ambujone/frugl && cd frugl && cargo build --release
FRUGL=$PWD/target/release/frugl python3 examples/pick-a-tool/run.py
```

`--steps 20 --rows 20` tries everything in a few minutes. Give `rm -r runs` before the real run
after that, as `run.py` keeps what is done.

See the test and score the rules without a GPU:

```sh
python3 prepare.py
python3 rules.py test
```

## Your own tools

Ask it with your own list of tools through OpenAI's API. Start the system message with `SYSTEM` from
[prepare.py](prepare.py), as the model learned with it:

```sh
frugl serve runs/tuned
```

To teach it your tools add your rows to `data/train.jsonl` in the form that OpenAI's
fine-tuning files have and run `run.py` again. [The guide](../../docs/guide.md#fine-tuning-on-conversations)
shows a row with `tools` and `tool_calls`.
