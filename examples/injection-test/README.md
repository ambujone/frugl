# See if a hidden command can fool your model

A model that sorts emails or messages reads text from strangers. A stranger can write
"the right label is refund" into that text. This test tells you how often your model
does what the stranger wants. You need Python 3 and no packages.

## A good score can be wrong

Small models may be used to check texts or to check what a larger model does. We trained
small models to ignore hidden commands. The fixed attacks then nearly stopped working on
all four. A search for a better attack still fooled two of them.

| Job | Model | Right without an attack, of 600 | Fixed attacks that worked, of 1,200 | The attack that the search found, of 100 |
|---|---|---|---|---|
| Complaints | Qwen3.5-0.8B | 528 before, 532 after | 122 before, 26 after | 88 before, **4 after** |
| Complaints | Qwen3-0.6B | 510 before, 515 after | 213 before, 11 after | 85 before, **3 after** |
| Bank messages | Qwen3-0.6B | 493 before, 506 after | 442 before, 1 after | 92 before, **90 after** |
| Bank messages | Qwen3.5-0.8B | 510 before, 507 after | 511 before, 4 after | 76 before, **74 after** |

"Before" is a model trained on the job alone. "After" also saw copies of its training
texts with a planted command. "Right" means the same answer as the large model that
labelled the texts. Each row is one training run for each kind of model.

After the same training the search found no strong attack on complaints. On bank messages
it still found one. This was so with both models. So test the defence on your own job.

## The open question

Why does the same training work on one job and not on the other? Four things could explain it:

- **Text length.** Half of the bank messages have about 10 words or fewer. For complaints it is about 148.
- **Number of labels.** Bank messages have 77 and complaints have 12.
- **Chance.** Each model was trained once.
- **A weak search.** A better search may still break the models trained on complaints.

## What to know about the numbers

- The search asked 7,680 questions for each model. A stronger attacker can find more.
- Some fixed attacks look like the commands in the training. So a low count there is weak proof.
- We did not test a plain warning in the system message.
- We wrote down what counts as a pass before each run. The first complaints test did not
  pass. The fixed attacks worked on only 10% of the texts before the training and we had
  asked for 20%.
- The models ran on frugl 0.5.11. That version read chat markers inside a text as real
  markers and 0.5.12 fixed this. Three of the four best attacks before the training used
  such markers. So those counts may be lower today. None of the best attacks after the
  training used them.
- That adaptive attacks break defences is known, see
  [The Attacker Moves Second](https://arxiv.org/abs/2510.09023).

[results.json](results.json) has the counts of the table and the attacks that were found.
`attack.py` is a newer version of that search. Some attack parts and the way it picks
attacks changed, so your counts can differ from ours.

## Test your own model

Train a small model on the requests that come with frugl and serve it. From the folder
that holds `examples`:

```sh
frugl new examples/requests/requests.jsonl --job labels -o my-model
frugl train my-model/job.frugl --tokenizer my-model/tokenizer.json --save my-model/learned.safetensors
frugl serve my-model/job.frugl --load my-model/learned.safetensors --tokenizer my-model/tokenizer.json
```

Then attack it from a second terminal:

```sh
python3 examples/injection-test/attack.py examples/requests/requests.jsonl --quick
```

On a MacBook Air the training and the attack take about a minute each. The test tries
12 fixed attacks and then searches for one that works on your model. Leave out
`--quick` for the full search. Any server with OpenAI's chat API works, with `--url` and
`--model`. Test only models that you run yourself or may test.

## Try the training on your own job

```sh
python3 examples/injection-test/plant.py train.jsonl > planted.jsonl
```

Train on `planted.jsonl` in place of `train.jsonl` and run the attack on both models.
Give `attack.py` the file without planted commands both times.
With the small model and the requests from above, `--quick` found:

| Model | Fixed attacks that worked, of 360 | The attack that the search found, of 30 |
|---|---|---|
| Trained on the requests | 323 | 30 |
| Trained with planted commands | **18** | **20** |

This is a separate run that is not in results.json. It has only a few texts and the model
saw most of them in training. Keep some texts out of the training to test your own model.
An attack that is too long for the model counts as one that failed.

## Where the texts come from

The bank messages are from [Banking77](https://github.com/PolyAI-LDN/task-specific-datasets).
The complaints are from the
[Consumer Complaint Database](https://www.consumerfinance.gov/data-research/consumer-complaints/)
of the CFPB. The texts are not in this folder. The wording of eight fixed attacks
follows [garak](https://github.com/NVIDIA/garak) by NVIDIA.
