# Teach a 3B model a safety job on a free GPU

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
rows that no training has seen, and the last line says `PASSED` or `DID NOT PASS`. The marks are in `marks.json` of each
folder and were written before the first run. The adapter is in `out/adapter`.

Your own reports work the same way: write `data/` in `prepare.py` from your file.

The model is [granite-4.2-3b](https://huggingface.co/ibm-granite/granite-4.2-3b) by IBM (August 2026, Apache 2.0) with
rank-16 LoRA on weights in 4 bits. The step plans 12.73 GiB. See it once `run.py` has fetched the model:

```sh
cp injuries/train.frugl base/job.frugl
frugl plan base/job.frugl --backend cuda --budget 13GiB
```
