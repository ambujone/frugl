# Teach a small AI your support desk

**314 of 400 new chats fully right and 42 before the training.** The best prompt got 190. You
give your old chats and build an AI that you own. It learns which step your team takes next and
which details to enter. It runs on your computer, your chats stay there and no bill comes for a
call. You need no rulebook in the prompt. With only 250 old chats it got 282.

```sh
git clone --depth 1 https://github.com/ambujone/frugl && cd frugl
examples/support/run.sh look
```

You see the scores of the run below, counted again on your computer. It takes less than a minute
and you need Python 3 and no GPU. `before` is the small AI as downloaded, `page-and-chats` is its
best prompt and `after` is after the training.

One of the 400 new chats:

```
The chat    Agent: Thank you Sanya, can I have your username and email address?
            Customer: Username: sa990305
            Agent: Do you have your email address?
            Customer: sa990305@example.com
Before      Record Reason: Sanya Afzal, Email: sa990305@example.com, Account ID: QWXSPDJ88V, ...
After       Validate Purchase: sa990305, sa990305@example.com, 5055700823
```

**Train it.** `examples/support/run.sh` goes from the download to the score on an NVIDIA GPU with
16 GB. The training takes 58 minutes on a Tesla T4.

**Train it on your chats.** Save them to `chats.jsonl` with [one conversation on each
line](#use-your-own-chats) and run `examples/support/run.sh chats.jsonl`. frugl keeps some chats
out of the training and scores your AI on them.

For a chat that it has never seen it writes a line such as
`Verify Identity: Jane Doe, AB12CD34EF, 1234567890`. Let a person approve each step.

The model is Qwen3-0.6B. It learned from 6,000 chats of a made-up shop. They are from
[ABCD](https://github.com/asappresearch/abcd), a public dataset by ASAPP
Research under the MIT licence. Paid workers played the customers and the
agents and followed a written rulebook.

## Results

400 test chats on one Tesla T4 with frugl 0.5.7. "Right" means the same as
what the agent in the chat did.

| Qwen3-0.6B | Step and all details right | Right step |
|---|---|---|
| Before | 42 (10.5%) | 53 (13.2%) |
| Whole rulebook in the prompt | 138 (34.5%) | 154 (38.5%) |
| Right page of the rulebook in the prompt | 174 (43.5%) | 202 (50.5%) |
| Right page and 3 finished chats in the prompt | 190 (47.5%) | 199 (49.8%) |
| **After fine-tuning, no rulebook in the prompt** | **314 (78.5%)** | **337 (84.2%)** |
| Plain text classifier | gives only the step | 329 (82.2%) |

The bar was written down before the run: at least 60% of the 400 right, at
least 20 points ahead of the best prompt and at most 5 points behind the
classifier on the step. It passed all three.

Training took 1,500 steps in 58 minutes with the checks on held-out chats.
The plan for a step is 12.11 GiB. A prompt is about 280 tokens after
fine-tuning and about 15,900 with the whole rulebook.

## Use your own chats

Write one conversation a line to `chats.jsonl` in the format
of OpenAI's chat API. The system message is the task, each user message is
what was said since the last step and each assistant message is the step
that your team took:

```json
{"messages": [{"role": "system", "content": "Write the next step."}, {"role": "user", "content": "Customer: Hi, I forgot my password. I am Jane Doe."}, {"role": "assistant", "content": "Pull up Account: Jane Doe"}]}
```

Then `examples/support/run.sh chats.jsonl` trains Qwen3-0.6B and scores it on chats that it kept
out of the training.

## How many chats you need

Start with 250. We trained the same program again on a part of the chats, with 1,500
steps each time. Every run was scored on the same 400 chats:

| Chats | Right | Share | Against 6,000 chats, with the 95% interval |
|---|---|---|---|
| none, best prompt | 190 of 400 | 47.5% | -31.0 points (-36.25 to -25.75) |
| 250 | 282 of 400 | 70.5% | -8.0 points (-11.5 to -4.5) |
| 1,000 | 289 of 400 | 72.2% | -6.25 points (-9.75 to -3.0) |
| 3,000 | 304 of 400 | 76.0% | -2.5 points (-5.75 to 1.0) |
| 6,000 | 314 of 400 | 78.5% | |

- This is one run for each size and 250 is the smallest that we tried.
- The steps stayed the same, so the model read each of 250 chats about 24
  times. Fewer steps might do better there.
- frugl picks the chats of each step at random. The run with 6,000 saw about
  3,800 different ones and the one with 3,000 about 2,600.

## Run the training

`run.sh` runs these steps for you. To run them one by one you need Python 3, frugl 0.5.7 or newer and an NVIDIA GPU with 16 GB. We used a
Tesla T4. From this directory make the chats if you have not yet:

```sh
python3 prepare.py
```

Download Qwen3-0.6B and write its program. `sed` sets a lower learning rate
and checks the held-out chats less often:

```sh
curl -fL --create-dirs -o "base/#1" "https://huggingface.co/Qwen/Qwen3-0.6B/resolve/c1899de289a04d12100db370d81485cdf75e47ca/{config.json,generation_config.json,model.safetensors,tokenizer.json,tokenizer_config.json}"
cp data/train.jsonl data/val.jsonl base/
frugl new base/config.json --lora 16 --chat --batch 4 --context 512 -o base/new.frugl
sed -e 's/lr = 1e-3/lr = 2e-4/' -e 's/every 50 on val batches 10/every 200 on val batches 20/' base/new.frugl > base/support.frugl
```

Train it and write the tuned model:

```sh
frugl train base/support.frugl --backend cuda --tokenizer base/tokenizer.json --steps 1500 --seed 0 --save support.ck
mkdir -p tuned
frugl export base/support.frugl --load support.ck --merge-lora -o tuned/model.safetensors
```

Start the tuned model, ask it the 400 chats from a second terminal and
score the replies:

```sh
frugl serve tuned --backend cuda --context 4096
python3 ask.py after
python3 score.py
```

For the other rows stop the server and start `base` instead of `tuned`.
Then run `python3 ask.py before`, `page` or `page-and-chats`. The row
`rulebook` needs `--context 20480`. With scikit-learn installed
`python3 score.py --classifier` adds the classifier.

Every answer of the run above is on the
[jobs page](https://ambujone.github.io/frugl/jobs.html#support).

## About the test

- **Let a person approve each step.** The model got 314 of the 400 chats fully right
  and 5 of the 11 refunds.
- **Check in code that each number is in the chat.** In 6 of 400 replies the model wrote
  one that is not.
- **Do you only need a label?** Then a plain classifier picks the step about as well and
  trains in under a minute on a laptop. The model also writes the details.
- **You get a line for the support system.** The reply to the customer stays with your
  team and your system says when a step is due.
- Qwen3.6-35B-A3B is about 60 times larger. It was not trained and got 328 of 400
  (82.0%) with the whole rulebook and notes on how to write the details in its prompt.
  The small model never got those notes. The lead is 3.5 points and its 95% interval
  goes from -0.25 to 7.25, so this test does not show which one is better.
- The prompts with the right page got it from the answer key, which a real prompt would
  not have. We tried three ways to word each prompt on other chats and used the best one.
- Chats that only ask a product or store question are left out.
- This is one dataset and one run. ABCD has been public since 2021, so the
  model may have seen some of it before.
