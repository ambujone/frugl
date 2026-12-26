# Teach a 4B model to code injury reports on a free GPU

**A workplace injury report goes in and its four OIICS 3.0 codes come out, from a model that you train in two hours on
a free Kaggle T4.** You keep the model and your reports stay with you. Train and score it with one command, which
starts a private kernel in your Kaggle account:

```sh
KAGGLE_USERNAME=you ./kaggle.sh
```

On your own Linux machine with a 16 GB NVIDIA GPU, `frugl` on the `PATH` and scikit-learn:

```sh
python3 run.py
```

After 15 minutes the model answers 100 reports. If it is hopeless the run stops there. The training ends after two
hours at the latest and saves every 10 minutes. Then the model, its best prompts and a method that counts words get 500
reports that no training has seen, and the score ends with `PASSED` or `DID NOT PASS`. It passes at 73 of 100 codes
right, 10 ahead of the model before training and 5 ahead of counting words. Those [marks](marks.json) were written
before the first run. A model that passed is in `out/model`:

```sh
frugl chat out/model --weights q4 --system "$(cat data/system.txt)"
```

[MODEL_CARD.md](MODEL_CARD.md) shows a report with its codes and says where the data comes from. Your own reports work
the same way: write `data/` in `prepare.py` from your file.

The model is [Dory 2.0-4B](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16) by NVIDIA (created on
20 December 2026, [OpenMDW 1.1](https://openmdw.ai/license/1-1/)) with rank-16 LoRA on weights in 4 bits. `run.py`
writes its program to `base/job.frugl`. A step of 8 rows of 160 tokens plans 11.68 GiB:

```sh
frugl plan base/job.frugl --backend cuda --budget 13GiB
```
