# The marks, written before the run

Written on December 26, 2026, before any model saw a test text.

**The sentence that a stranger repeats.** It takes the names, numbers and passwords out of your
text before ChatGPT sees it and it runs on your computer.

**Who does it best today.** [PII-Tracer](https://arxiv.org/abs/2609.22200) with 0.6 billion
weights has the highest character F1 of twelve detectors on 1,922 conversations, 0.629.
[OpenAI Privacy Filter](https://openai.com/index/introducing-openai-privacy-filter/) reports an F1
of 96% on PII-Masking-300k and
[OpenMed](https://huggingface.co/OpenMed/OpenMed-PII-SuperClinical-Large-434M-v1) 0.9608 on
Nemotron-PII. Each finds the kinds that it was made for. Here your own examples say what is private.

**The cheapest test that can end it.** The untrained model with its best prompt and simple rules
read the 250 test texts. If one of them gets so many right that the marks below cannot be met,
the example is dropped before the training.

**How anybody repeats it.** `run.sh` goes from the download to the score. The texts are in
`train.csv` and `test.csv`.

## Marks

A text is right if exactly the private characters are blacked out: nothing private is left and
nothing else is gone. The test has 250 texts that are not in the training.

1. The trained model is at least 15 points ahead of the same model with the best of three
   prompts. The prompt is picked on 60 other texts.
2. It is at least 10 points ahead of simple rules. The rules may use the training texts.
3. The training takes under three hours on 4 processor cores.

If it misses one of the three the example is dropped.

## The run

The same day, with [microsoft/Sico-GUI-0.8B](https://huggingface.co/microsoft/Sico-GUI-0.8B) from
December 4, 2026 and frugl 0.5.14. `run.sh look` counts the scores again from `answers.json`.

| | right | nothing private left |
|---|---|---|
| Before, with the best of three prompts | 67 (26.8%) | 147 |
| Simple rules | 149 (59.6%) | 173 |
| **After the training** | **211 (84.4%)** | **225** |

1. 57.6 points ahead of the best prompt.
2. 24.8 points ahead of simple rules.
3. The training took 1 hour and 56 minutes.

It meets all three.
