# Teach a 4B model a safety job on a free GPU

**Two jobs that people are paid for today, ready to train in two hours on a free Kaggle T4.** You keep the model and
your reports stay with you.

| Folder | What goes in | What comes out | It passes at |
|---|---|---|---|
| [injuries](injuries/MODEL_CARD.md) | a workplace injury report | its four OIICS 3.0 codes | 73 of 100 codes right |
| [side-effects](side-effects/MODEL_CARD.md) | a sentence of a case report | drug, effect, dose, patient and time | F1 of 75 |

Train and score one of them. This starts a private kernel in your Kaggle account:

```sh
KAGGLE_USERNAME=you ./kaggle.sh injuries
```

On your own Linux machine with a 16 GB NVIDIA GPU, `frugl` on the `PATH` and scikit-learn:

```sh
python3 run.py injuries
```

After 15 minutes the model answers 100 rows. If it is hopeless the run stops there. The training ends after two hours
at the latest and saves every 10 minutes. Then the model, its best prompts and a method that counts words get 500
rows that no training has seen, and the score ends with `PASSED` or `DID NOT PASS`. The marks are in `marks.json` of each
folder and were written before the first run. A model that passed is in `out/model`:

```sh
frugl chat injuries/out/model --weights q4
```

Your own reports work the same way: write `data/` in `prepare.py` from your file.

The model is [Dory 2.0-4B](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16) by NVIDIA (created on
20 December 2026, [OpenMDW 1.1](https://openmdw.ai/license/1-1/)) with rank-16 LoRA on weights in 4 bits. `run.py`
writes its program to `base/job.frugl`. A step of 8 rows of 256 tokens plans 13.26 GiB:

```sh
frugl plan base/job.frugl --backend cuda --budget 13GiB
```
