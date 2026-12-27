# Fill in the code numbers of safety forms with an AI that you own

**73.7 of 100 code numbers right and 47.6 before the training.** A workplace safety record goes in and its four official
OIICS 3.0 code numbers come out. The training takes two hours on a free Kaggle GPU. You keep the model and your records
stay with you. This is a job where a private AI model is essential.

```sh
KAGGLE_USERNAME=you ./kaggle.sh
```

This starts a private kernel in your Kaggle account and prints the score at the end, after about two and a half hours.
On your own Linux machine you need a 16 GB NVIDIA GPU, scikit-learn and the `frugl` that [kaggle.sh](kaggle.sh) names:

```sh
python3 run.py
```

Then fill in a form of your own:

```sh
python3 try.py "An employee stepped off a stepladder and fell to the floor."
```

## The score

500 records of 2025 that the training never saw. A code number is right if it matches OSHA's to the last digit.

| | Code numbers right | All four right |
|---|---|---|
| **After the training** | **73.7 of 100** | **174 of 500** |
| Counting words, one linear classifier for each field | 65.7 | 112 |
| Before the training, with the 4 most similar finished records in the prompt | 47.6 | 41 |
| Before the training, with 4 finished records in the prompt | 31.4 | 13 |

After 15 minutes the model answers 100 records and the run stops if fewer than 45 of 100 numbers are right. At the end
it passes at 73 of 100, 10 ahead of the model before the training and 5 ahead of counting words. These
[marks](marks.json) were written before the first run.

## Use your own records

Write the files in `data/` from your own table in [prepare.py](prepare.py). The rest stays the same.

## Model and data

The model is [Dory 2.0-4B](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16) by NVIDIA (created on
20 December 2026, [OpenMDW 1.1](https://openmdw.ai/license/1-1/)) with rank-16 LoRA on weights in 4 bits. A step of 8 rows
of 160 tokens took 5.7 s on a T4 and plans 13.32 GiB of its memory.

It learns from 8,131 of OSHA's Severe Injury Reports of 2024 with the code numbers that OSHA gave them, as
[split by Gyde](https://huggingface.co/datasets/Gydeai/oiics-3.0-injury-coding-bench) under CC0. The records are in the
public domain. Let a person check the numbers before you file them.
