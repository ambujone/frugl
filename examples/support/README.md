# A support desk's rules

A shop's support desk has its own rulebook. It says which step an agent
takes next and which details to enter. This example teaches those rules to
Qwen3-0.6B from 6,000 of the shop's old chats. The model then writes the
next step for chats that it has never seen, such as
`Verify Identity: Jane Doe, AB12CD34EF, 1234567890`.

The shop is made up. The chats are from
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
| Plain text classifier | cannot fill in details | 329 (82.2%) |

The bar was written down before the run: at least 60% of the 400 right, at
least 20 points ahead of the best prompt and at most 5 points behind the
classifier on the step. It passed all three.

Training took 1,500 steps in 58 minutes with the checks on held-out chats.
The plan for a step is 12.11 GiB. A prompt is about 280 tokens after
fine-tuning and about 15,900 with the whole rulebook.

## Run it

You need Python 3, frugl 0.5.7 or newer and an NVIDIA GPU with 16 GB. The
run was only tested on a Tesla T4. From this directory make the chats (a
37 MB download):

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
[jobs page](https://ambujone.github.io/frugl/jobs.html#support). This scores
them again without a GPU. It needs only `data/` from the first step:

```sh
python3 board.py --check ../../docs/jobs/support.json
```

## Limits

- **A person should approve each step.** The model was wrong in 86 of 400
  chats. Refunds were fully right in only 5 of 11.
- **It makes up numbers.** In 6 of 400 replies it wrote a number that is
  not in the chat. Check in code that each number is in the chat.
- **A plain classifier picks the step about as well** and trains in under a
  minute on a laptop. Use that if you only need a label. The model is worth
  it because it also writes the details.
- **It does not write to the customer.** It writes the line for the support
  system and is told when a step is due.
- **A large model does this without any training.** Qwen3.6-35B-A3B is about
  60 times larger and got 328 of 400 (82.0%) with the whole rulebook and notes
  on how to write the details in its prompt. The small model never got those
  notes. The lead is 3.5 points and its 95% interval goes from -0.25 to 7.25,
  so this test does not show which one is better.
- The prompts with the right page got it from the answer key. A real prompt
  would not get that help. Three ways to word each prompt were tried on
  other chats and the best one was used.
- Chats that only ask a product or store question are left out.
- This is one dataset and one run. ABCD has been public since 2021, so the
  model may have seen some of it before.

## Use your own chats

Write one conversation a line to `train.jsonl` and `val.jsonl` in the format
of OpenAI's chat API. The system message is the task, each user message is
what was said since the last step and each assistant message is the step
that your team took:

```json
{"messages": [{"role": "system", "content": "Write the next step."}, {"role": "user", "content": "Customer: Hi, I forgot my password. I am Jane Doe."}, {"role": "assistant", "content": "Pull up Account: Jane Doe"}]}
```

Keep some chats out of training for the test.

## How many chats it needs

The same program trained again on a part of the chats, with 1,500 steps each
time. Every run was scored on the same 400 chats:

| Chats | Right | Share | Against 6,000 chats, with the 95% interval |
|---|---|---|---|
| none, best prompt | 190 of 400 | 47.5% | -31.0 points (-36.25 to -25.75) |
| 250 | 282 of 400 | 70.5% | -8.0 points (-11.5 to -4.5) |
| 1,000 | 289 of 400 | 72.2% | -6.25 points (-9.75 to -3.0) |
| 3,000 | 304 of 400 | 76.0% | -2.5 points (-5.75 to 1.0) |
| 6,000 | 314 of 400 | 78.5% | |

- This is one run for each size. Fewer than 250 chats were not tried.
- The steps stayed the same, so the model read each of 250 chats about 24
  times. Fewer steps might do better there.
- frugl picks the chats of each step at random. The run with 6,000 saw about
  3,800 different ones and the one with 3,000 about 2,600.
