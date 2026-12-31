# Train an LLM with a reward (GRPO)

<a id="train-with-a-reward"></a>
**Your model writes replies, your test scores them and the model learns from the score.** In this example
SmolLM2-135M-Instruct learns to add. Before training it got none of 20 new sums right at temperature 0. After 50 steps on a
4-core Linux server it got 18, 10 and 14 right with three seeds. You need Python 3.
Run the commands in the folder that [holds `examples`](install.md#get-the-examples).
Download the model and train it:

```
curl -fL --retry 5 --retry-all-errors --fail-early -C - -o "examples/grpo/#1" \
  "https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct/resolve/main/{model.safetensors,tokenizer.json,tokenizer_config.json}" &&
frugl train examples/grpo/grpo.frugl --tokenizer examples/grpo/tokenizer.json --save sums.ck
```

The log shows the mean reward of each step. On that server the mean reward on the 20 new sums went from 0.0563 to
0.7625 with seed 0.

<a id="training-with-a-reward-grpo"></a>
## A GRPO training example

<picture>
  <source media="(max-width: 600px)" srcset="../assets/frugl-grpo-phone.svg">
  <img src="../assets/frugl-grpo.svg" width="830" alt="A terminal: frugl new --grpo --lora 16 writes a GRPO training program for SmolLM2-135M-Instruct, with a reward line that runs python3 reward.py. A small diff sets 50 steps and an evaluation on the 20 test prompts every 25. Training, sped up 60x, prints the mean reward of each step, and the mean reward on the test prompts goes from 0.0563 before training to 0.1812 after 25 steps and 0.4688 after 50. Asked 'What is 41 + 56?', the downloaded model writes 41 + 56 = 97 and keeps going to 97 + 56 = 143. The trained model answers '41 + 56 = 97.'">
</picture>

*The example below at a learning rate of 1e-3, recorded with frugl 0.5.6. It takes about 6 minutes on a fanless MacBook Air after the download. Training is sped up 60x and the waits for compiling are cut short. The question was picked from the 10 test prompts that the trained model answers right at temperature 0. Before training it answered none of the 20 right.*

With GRPO frugl trains a model on scores instead of example answers. For each
prompt, frugl draws a group of replies with the weights being trained, a
command you write scores them, and the step pushes up the replies that
scored above their group and pushes down the others. The scores can come
from any program, such as a test suite, a compiler or an exact answer.

[examples/grpo](../examples/grpo/grpo.frugl) teaches SmolLM2-135M-Instruct
to add two-digit numbers. Each line of its `train.jsonl` (200 lines) and
`val.jsonl` (20 more) asks for a sum and holds the answer:

```
{"prompt": "What is 27 + 82?", "answer": 109}
```

[reward.py](../examples/grpo/reward.py), which needs Python 3, scores a
reply 1 if its last number is the answer and 0 if not. frugl starts it
once, in the program's directory, and sends it one JSON line for each
group of replies, with the prompt's line as `task`:

```
{"task": {"prompt": "What is 27 + 82?", "answer": 109}, "replies": ["27 + 82 = 109.", ...]}
```

It answers with one line, `{"rewards": [1.0, ...]}`, a number for each
reply. If the command fails, writes something else or takes more than 300
seconds, training stops with its error and the end of its stderr. A run
with `--save` keeps the steps before that, and the error gives the command
that goes on from there.

The program is the one `frugl new --grpo --lora 16` writes for the model,
with 50 steps. `--grpo` writes these lines:

```rust
  loss      sum(cross_entropy(forward(model, batch.idx), batch.tgt) * batch.adv) / sum(batch.mask);
  reward    "python3 reward.py";
  sample    group B, tokens T / 2, temperature 1.0;
  accumulate 4;
```

Each step draws a group of B = 8 replies to each of 4 prompts, up to 64
tokens long, all at once in the memory of the training step. The model reads
each prompt once for its 8 replies. In a tight budget it draws fewer at once,
which takes longer. On an NVIDIA GPU some replies can then differ, because it
computes more than 8 at once in 16 bits. A reply's advantage is how far its reward is
above its group's mean, in standard deviations, and
[`batch.adv`](language.md#the-train-block) weights each of its tokens by it.
The step then trains on replies of about the same length together, padded to
about the longest of them. A loss with another number of the batch than the
count of its targets, such as `max(batch.adv)`, keeps each group by itself. A group
whose replies all score the same teaches nothing and the log counts these
groups. With `accumulate` above 1 the step skips the work on them, except on the
last group if all of them tie. A program with dropout or with a term in its loss
that `batch.adv` does not multiply trains on them in full. To train on the reward
itself, read [`batch.reward`](language.md#the-train-block) in place of the advantage, with [the newest code](install.md#the-newest-code). The evaluation is the
mean reward of a group of replies to each prompt of `val.jsonl`.

Every token of a reply weighs the same in a step, as in TRL's `GRPOTrainer`
with its default loss. From the same weights and replies, 50 steps of a small
Qwen3 end within 1e-4 of TRL's weights.

The commands [at the top](#train-with-a-reward) download the model's files to `examples/grpo` and train.

The replies come from the weights that train, in the memory that the step works
in, so there is one copy of the weights and here the replies need no memory of
their own. `frugl plan examples/grpo/grpo.frugl --budget 500MiB` says before the
run whether all of it fits in 500 MiB. As replies end, the run computes only the
ones that go on. Before the first step the run also says how it trains short
replies faster:

```
a step reads the replies padded to 64, 72, 88, 104 or 128 tokens
```

Each line of the log shows the step's mean reward, the groups that tied and
the mean length of a reply. On a 4-core Linux server with `--threads 2`:

```
step  loss     reward
   0          val reward 0.0563
   1  -0.2880  0.1875  0 of 4 groups tied, 52.9 tokens a reply
  25  0.0203  0.3438  1 of 4 groups tied, 12.3 tokens a reply  val reward 0.5437
  50  -0.0496  0.7188  1 of 4 groups tied, 12.0 tokens a reply  val reward 0.7625
```

At the end a line has the seconds that the steps trained, and the next one those
that they wrote replies and scored them, so you see what to make shorter.

Every seed and every computer soon draws other replies, so your rewards will
differ. Train a few seeds with `--seed` and keep the model with the best val
reward. Three seeds on that server gave these mean rewards on `val.jsonl`, and
these right answers to its 20 prompts at temperature 0:

| | before | 25 steps | 50 steps | right at temperature 0 |
|---|---|---|---|---|
| `--seed 0`, the default | 0.056 | 0.544 | 0.763 | 18 of 20 |
| `--seed 1` | 0.056 | 0.713 | 0.525 | 10 of 20 |
| `--seed 2` | 0.056 | 0.744 | 0.675 | 14 of 20 |

The gain comes from the reward. With the rewards of each group shuffled among
its replies, so that chance decides which reply gets which, the same three seeds
ended at 0.119, 0.000 and 0.000. You can check a reward of your own the same
way. The untrained model, given 8 tries at each prompt at temperature 1.0, had a
right answer among them for 10 of the 20.

If the val reward of your own task falls while it trains, try a lower learning
rate first. This example at 1e-3 ended at 0.206, 0.288 and 0.338 on the same
three seeds. These runs are from the version after frugl 0.5.13.

On a fanless MacBook Air (M4, 16 GB) with frugl 0.5.6, 50 steps took 2.8 minutes
and the run 4.8 minutes with its three evaluations, after 51 seconds to compile
the step the first time. The process peaked at a 2.79 GB memory footprint.

Before training, the model answered none of the 20 prompts right at
temperature 0. Much of the gain is the form of the answer: before training
it often found the sum and kept writing, so its last number was another one:

```
> What is 98 + 70?
To add 98 and 70, we need to follow the order of operations, which is: First, we perform the addition: 98 + 70 = 168. ...
```

After 50 steps with seed 0 it answers in one line, right or wrong:

```
> What is 42 + 37?
42 + 37 is 89
> What is 98 + 70?
98 + 70 is 168
```

For a task of your own, `frugl new MODEL --grpo --lora 16 -o my.frugl` writes
the program. Without `--lora` it trains every weight. Write prompts to
`train.jsonl` and `val.jsonl` in the format of
[`frugl sample --prompts`](chat.md#many-replies-to-a-file-of-prompts), with whatever
your reward command needs on each line, and the command itself. `--batch` sets
the group size, 8 by default. `frugl fit MODEL --task grpo --context 128` says
whether a step and its replies fit in memory at the T of 128 tokens that
`frugl new` writes. A task where the model never gets a reward right, or always
does, ties every group and teaches nothing, so check the base model first with
`frugl sample --prompts` and your reward. Pass `--tokenizer` with the
tokenizer.json of an instruct model: the run writes its prompts and reads the replies it draws
with it, and the chat template in the tokenizer_config.json beside it turns
each prompt into the tokens the model expects.

### Train the agent that you already run

You can train the model behind your agent on the agent's own runs. One that looks up
answers in a database got 61 of 173 new questions right before and 118 after, on average
over three seeds. Its code was not changed. Try it:

```sh
git clone https://github.com/ambujone/frugl
frugl/examples/agent/run.sh
```

An `agent` line next to `reward` names the command that starts your agent:

```
  reward    "python3 reward.py";
  agent     "python3 agent.py";
```

frugl runs it on each prompt and answers its requests with the weights that it
trains. Your agent reads the prompt on stdin, prints its answer and finds its model in
`OPENAI_BASE_URL`. It has to use the chat completions API and not the Responses API.
A run can have several turns and tool calls. `reward.py` scores
what the agent printed at the end and the step learns from everything that the
model wrote on the way. [examples/agent](../examples/agent/README.md) has the
program and the results. [The language reference](language.md#the-train-block)
describes the line.

<a id="what-a-grpo-run-tells-you"></a>
### Why does the reward not go up?

At the end of a GRPO run frugl says if every group of replies tied, if almost
no reply scored or if the last evaluation came in below the highest of the run.

A run whose every group tied says so in one line, with the reward the
groups tied at. Three runs end that way and the line names them: a reward
that gives the replies to one prompt the same number, a model that
already gets the reward's best number on every reply, and a task that is too
hard for any reply to score. Where the groups
tied at rewards that differ, your reward does tell the prompts apart and
only the replies to one prompt score alike, and the line says that
instead. It reads the rewards the groups agreed on rather than the mean
reward of the step, which two groups tied at 1 and at 0 leave at 0.5, a
reward no reply got.

To tell the first two apart the line points at
[`frugl sample MODEL --prompts FILE`](chat.md#many-replies-to-a-file-of-prompts).
Give it the checkpoint the run saved, the same `--tokenizer`, the prompts
file of the run and `--samples N`, and it draws `N` replies to each prompt,
one a line. First score a reply you know is right beside one you know is
wrong. The same number for both means that your reward never reads the
reply. If they differ, your reward works, so score the replies it drew: all
at the best number is a model already at the top, and all at the lowest is
a task that is still too hard for it.

When almost no reply scores, show the model the form of an answer first.
[Train it on conversations](teach-your-data.md#fine-tuning-on-conversations) whose replies have
the right form, right or wrong, `frugl export` the result to a safetensors file
and name that file in the `model ... from` line of the GRPO program. A small
model that starts from random weights needs this most: a reward that wants a
strict form gives it nothing to go on until some replies have that form. The
run says so at its end when at least 9 of 10 steps tied at the lowest reward.

A run whose last evaluation came in below the best of the run says both
rewards and the step the best was at, so `--steps` can stop the next run
there. The fall counts in replies of an evaluation, measured against the
spread of the rewards the run saw, so the line means the same whether
your reward is scored out of 1 or out of 100. More than two replies'
worth earns the line: of 16 replies, three that change what they score
are a fall, and an evaluation of 160 replies follows ten times finer.

### Find a broken reward before the first step

`frugl train` tells you before the first step that your reward is broken. With at
most 16 replies it finds all 15 broken rewards of
[its test](../crates/frugl-train/tests/rewards.py), which are written after
tutorials and bug reports: 13 get a warning and 2, which pay for no reply, a
note. None of the 33 good ones there gets a warning. No warning does not prove
that a reward is right. Try it on a reward that looks for the answer anywhere in
the reply, with the model from above:

```
curl -fL -o examples/grpo/rewards.py https://raw.githubusercontent.com/ambujone/frugl/main/crates/frugl-train/tests/rewards.py &&
sed 's|python3 reward.py|python3 rewards.py gold_in_reply|' examples/grpo/grpo.frugl > examples/grpo/broken.frugl &&
frugl train examples/grpo/broken.frugl --tokenizer examples/grpo/tokenizer.json
```

```
checking the reward for up to 12 s with at most 16 replies: an empty one, a wrong one and the right answer
warning: examples/grpo/train.jsonl:101: the constant reply "83, 152, 83" scores 1, no less than the right answer "152", though it holds the answer to line 11. Compare the reply's one final answer with the right one
```

Every GRPO run does this, with nothing to switch on. A second copy of your
command scores at most 16 replies in at most 12 seconds: an empty one, a word
said 20 and 200 times, text that is no number, the right answer in the usual
forms, also after `</think>`, and a wrong one. If the line holds `tests`, it
also gets a program that runs too long. These replies also reach whatever your
reward writes to, such as a log file or a paid judge. If the command fails,
frugl starts up to five more copies to find the reply that it fails on, within
the same 16 replies. The right answer is the line's `answer`, `solution`,
`ground_truth` or `label`. The warning names the prompt's line, the reply and
what to change:

| The warning says | Look for |
|---|---|
| an empty reply scores no less than the right answer | `reply in answer`, which is true for `""` |
| a constant reply scores no less than the right answer | a score for tags alone or `answer in reply` |
| the right answer with a space or newline more scores less | a missing `strip()` or `re.DOTALL` |
| the reward pays for length | a bonus for each word |
| the reward command fails on a reply | `re.search(...).group(1)` or `float(...)` on text that has no number |
| the reward command ends before it gets a reply | a module that is not installed or a wrong path |
| a reply that runs out of time scores more than one that ends | a timeout that counts as right |

If an empty reply gets 0 or less and no other one gets more, frugl says that the
reward is not checked. Look for a pattern that never matches, an answer that is
not found in the line or two arguments in the wrong order. frugl says it too if
the right answer and a wrong one both score the same and less than 1, as when
only the format pays. A reward with an answer format of its own can get this
note and be fine.

Without a right answer in the line, frugl compares the empty reply with the
first ones that your model writes. Later in the run it warns when the mean
reward rises because one reply, or an empty one, wins for prompts that have
different answers.
