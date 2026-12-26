# Hide your private data before ChatGPT sees it

**211 of 250 new texts blacked out exactly right and 67 before the training.** You own this AI. It
runs on your computer, no text leaves it and no bill comes for a call.

You give a letter:

```
I am Maria Keller and I cannot log in since Monday. My user name is mkeller_84
and my password was Sunflower!29. Call me at 312-555-0188.

My customer number is CUS-4471902. Please send the new card to 48 Harbor Lane,
Portland. I need it before June 3, 2026.
```

You get one that you can paste anywhere:

```
I am [PRIVATE 1] and I cannot log in since Monday. My user name is [PRIVATE 2]
and my password was [PRIVATE 3]. Call me at [PRIVATE 4].

My customer number is [PRIVATE 5]. Please send the new card to [PRIVATE 6],
Portland. I need it before June 3, 2026.
```

Then one command puts the names back into the answer.

```sh
git clone --depth 1 https://github.com/ambujone/frugl && cd frugl
examples/redact/run.sh look
```

You see the score of every stage in a second, counted again on your computer. You need Python 3:

```
before, with the best prompt  67 of 250 right, 147 with nothing private left
simple rules                 149 of 250 right, 173 with nothing private left
after the training           211 of 250 right, 225 with nothing private left
```

## Teach it on your computer

```sh
examples/redact/run.sh
```

It gets the model (1.7 GB) and 2,200 texts, teaches the AI and scores it on 250 texts that it never
saw. The training took 1 hour and 56 minutes on 4 processor cores without a graphics card and needs
about 8 GB of free memory. On a Mac put `BACKEND="--backend metal"` in front and with an NVIDIA GPU
`BACKEND="--backend cuda"`.

Now black out a letter. This is the one from above. Put your own in its place and put the names back
into the answer:

```sh
python3 examples/redact/redact.py --ai redact-ai examples/redact/letter.txt > safe.txt
python3 examples/redact/redact.py --back examples/redact/letter.txt.private answer.txt
```

`answer.txt` is the answer that you saved. The private items stay in `letter.txt.private` on your
computer. Read `safe.txt` before you send it: the AI left something private in 25 of the 250 texts.

## Your own rules

**You decide what is private.** Is a project name a secret in your office? Is a city fine? Show it
in a table and the AI learns your rule. Save it as `letters.csv` with a text in each row and its
private items, one on each line, or `none`:

```
text,private
"Call Ana Ruiz about project Falcon.","Ana Ruiz
Falcon"
"The office is closed on Friday.",none
```

```sh
examples/redact/run.sh letters.csv
python3 examples/redact/redact.py --ai letters-ai letter.txt > safe.txt
```

**Bring about 2,200 rows.** That is how many the AI above had for its 211 of 250: it learned from
1,975 and frugl kept the others back to check it. With as many texts of that length the training takes
about 2 hours on the same 4 cores. At the end you see the score on rows of yours that it never saw. Add
rows of the kind that it gets wrong and run it again.

<sub>**The test.** A text is right if exactly the private characters are gone: nothing private is
left and nothing else is missing. Private are names, street addresses, contact details, birth dates,
passwords and the numbers of a person, account, card, document or device. The texts are made up and
come from [Nemotron-PII](https://huggingface.co/datasets/nvidia/Nemotron-PII) by NVIDIA, under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). `test.csv` has 250 texts of its test part
with 80 to 400 characters and only the kinds above. The model is
[Sico-GUI-0.8B](https://huggingface.co/microsoft/Sico-GUI-0.8B) by Microsoft from December 4, 2026,
under the MIT license. The best prompt has the kinds in words, advice and 8 finished examples. It is
the best of three on 60 other texts. `rules.py` has patterns for mail, phones, cards and codes and
the names of the training texts. The run is from December 26, 2026 with frugl 0.5.14 on a Linux
server with OpenBLAS. [The marks](MARKS.md) were written before it.</sub>
