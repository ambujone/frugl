# The kill test: is a job worth a model?

**It screens a job for about a minute and a few megabytes and tells you whether a trained
model can win there. Of 42 public jobs of real office, clinic, legal and shop work, 16 are
hard enough for a simple program to stay under 55%.** From this directory:

```sh
pip install numpy pyarrow
python3 screen.py --only skill-spans
```

```
skill-spans
    {"most frequent": 0.0, "linear": 5.1, "nearest row": 5.1, "known names": 14.1}
```

A small model is worth training only where a program that a person can write in ten
minutes does badly. `screen.py` measures the best of four such programs on 300 rows that
none of them learned from: the most frequent answer, counting words with a linear model,
the nearest known row and rules over single words. Every method reads the same rows and
is scored by the same check that a trained model would get, so the numbers compare.

`python3 screen.py` screens all 42 jobs of [jobs.json](jobs.json) and writes
[results.json](results.json). Each job names its public dataset, the columns it reads and
the work it stands for. To screen a job of your own, add a line to that file.

## The marks

[MARKS.md](MARKS.md) was written and committed before the first measurement. A job is
worth going on with only if all four hold: the best simple method gets under 55%, a
published result shows a trained model of at most about 4B weights at least 15 points
above it, a large hosted model with a good prompt is known to stay under 90%, and
somebody pays for this work today.

Two jobs pass all four: **skill-spans** (pull the skills out of a job advert) and
**case-hold** (pick what a cited case held). [examples/skills](../skills/README.md) takes
the first of them further.

## Every job that was looked at

The score is the share of right answers, for several labels at once the share of rows
whose set is exactly right, and for the jobs that pull phrases out of a text the F1 over
those phrases. Every method reads at most the first 4,000 characters of a row.

| Job | What the work is | Rows | Answers | Simple methods | Best simple | Under 55% |
|---|---|---|---|---|---|---|
| skill-spans | a job board pulls the skills out of a job advert | 4,800 | 2 | most frequent 0.0, linear 5.1, nearest row 5.1, known names 14.1 | **14.1** | **yes** |
| fine-entities | a research desk pulls named things out of text, in 66 kinds | 11,000 | 66 | most frequent 0.0, linear 24.4, nearest row 2.3, known names 19.7 | **24.4** | **yes** |
| eurovoc | the EU publications office indexes a law with EuroVoc subjects | 11,000 | 4856 | most frequent 2.0, linear 17.3, nearest row 24.7 | **24.7** | **yes** |
| med-exam | a school marks a medical exam question | 11,000 | 4 | most frequent 31.3, linear 28.7, nearest row 28.7, keyword rules 28.0 | **31.3** | **yes** |
| go-emotions | a contact centre tags what a customer message feels like | 43,410 | 347 | most frequent 27.7, linear 21.7, nearest row 21.7, keyword rules 31.7 | **31.7** | **yes** |
| medical-specialty | a clinic routes a dictated note to the right specialty | 4,966 | 40 | most frequent 21.0, linear 32.3, nearest row 3.7, keyword rules 21.0 | **32.3** | **yes** |
| essay-score | a school marks an essay from 1 to 6 | 11,000 | 6 | most frequent 36.3, linear 38.7, nearest row 35.3, keyword rules 36.3 | **38.7** | **yes** |
| tweet-topic | a media monitor tags a post with the subjects it is about | 6,089 | 449 | most frequent 18.7, linear 39.3, nearest row 27.7, keyword rules 20.0 | **39.3** | **yes** |
| case-hold | a legal researcher picks what a cited case held | 11,000 | 5 | most frequent 18.0, linear 46.7, nearest row 41.0, keyword rules 32.7 | **46.7** | **yes** |
| aegis-safety | a moderation team names which rule a message breaks | 10,794 | 140 | most frequent 34.3, linear 48.0, nearest row 38.0, keyword rules 37.7 | **48.0** | **yes** |
| medical-abstracts | a medical library files an abstract under the condition it is about | 11,000 | 5 | most frequent 35.3, linear 48.7, nearest row 40.0, keyword rules 50.0 | **50.0** | **yes** |
| complaint-issue | the same, down to the issue inside the product | 11,000 | 78 | most frequent 20.3, linear 49.7, nearest row 53.0, keyword rules 22.3 | **53.0** | **yes** |
| short-answers | a school marks a pupil's written answer | 4,969 | 5 | most frequent 41.7, linear 51.7, nearest row 53.0, keyword rules 44.7 | **53.0** | **yes** |
| patent-full | the same from the whole application text | 11,000 | 9 | most frequent 18.3, linear 53.7, nearest row 40.3, keyword rules 35.3 | **53.7** | **yes** |
| patent-mteb | a patent search firm files a claim under its class | 11,000 | 9 | most frequent 18.3, linear 53.7, nearest row 40.3, keyword rules 35.3 | **53.7** | **yes** |
| patent-abstract | a patent office files an application under its section | 11,000 | 9 | most frequent 18.3, linear 54.3, nearest row 41.7, keyword rules 35.7 | **54.3** | **yes** |
| ecthr-claims | the same for the articles the applicant claims | 8,866 | 176 | most frequent 36.0, linear 55.7, nearest row 55.3, keyword rules 36.0 | **55.7** | no |
| message-emotion | a support desk tags how a message sounds | 11,000 | 6 | most frequent 35.7, linear 57.3, nearest row 31.0, keyword rules 45.0 | **57.3** | no |
| gene-names | a biotech team pulls gene names out of a paper | 11,000 | 2 | most frequent 0.0, linear 57.6, nearest row 5.2, known names 20.5 | **57.6** | no |
| complaint-product | a regulator routes a complaint to the right product queue | 11,000 | 15 | most frequent 31.0, linear 60.3, nearest row 58.0, keyword rules 48.3 | **60.3** | no |
| esci-relevance | a shop search team decides whether a product answers a search | 142,277 | 4 | most frequent 54.0, linear 60.7, nearest row 48.7, keyword rules 54.3 | **60.7** | no |
| ohsumed-disease | a medical library files an abstract under a disease group | 16,471 | 23 | most frequent 14.3, linear 62.7, nearest row 45.0, keyword rules 36.3 | **62.7** | no |
| ecthr-articles | a human rights court names the articles a case violates | 8,086 | 96 | most frequent 37.0, linear 64.0, nearest row 63.0, keyword rules 37.0 | **64.0** | no |
| newsgroups | a forum files a message under its board | 10,565 | 20 | most frequent 5.7, linear 67.0, nearest row 46.3, keyword rules 47.3 | **67.0** | no |
| sdg-goal | a government or university maps a report to a sustainable development goal | 11,000 | 16 | most frequent 12.3, linear 68.0, nearest row 46.7, keyword rules 49.3 | **68.0** | no |
| hate-speech | a platform decides whether a comment is hateful | 11,000 | 3 | most frequent 63.7, linear 71.3, nearest row 60.0, keyword rules 63.3 | **71.3** | no |
| news-bias | an editor marks a sentence as slanted or not | 3,121 | 2 | most frequent 53.0, linear 73.3, nearest row 69.7, keyword rules 59.0 | **73.3** | no |
| multi-entities | the same over fifteen kinds of thing | 11,000 | 30 | most frequent 0.0, linear 73.6, nearest row 10.8, known names 22.0 | **73.6** | no |
| question-type | a help desk sorts incoming questions by what kind they are | 3,716 | 10 | most frequent 25.3, linear 74.0, nearest row 53.7, keyword rules 51.3 | **74.0** | no |
| scotus-issue | a court database gives a decision its issue area | 5,000 | 13 | most frequent 21.7, linear 76.7, nearest row 69.3, keyword rules 43.0 | **76.7** | no |
| german-argument | a court publisher marks the parts of a judgment | 11,196 | 4 | most frequent 50.7, linear 77.0, nearest row 62.7, keyword rules 52.0 | **77.0** | no |
| finance-news | a news desk marks a company story | 4,551 | 3 | most frequent 57.0, linear 77.3, nearest row 66.7, keyword rules 57.3 | **77.3** | no |
| abstract-sections | a journal marks which part of the abstract a sentence belongs to | 11,000 | 5 | most frequent 33.7, linear 78.0, nearest row 51.3, keyword rules 50.7 | **78.0** | no |
| arxiv-subject | a repository files a paper under its subject | 11,097 | 11 | most frequent 12.7, linear 79.3, nearest row 67.7, keyword rules 38.7 | **79.3** | no |
| citation-intent | a publisher says why a paper cites another | 8,243 | 3 | most frequent 62.0, linear 81.3, nearest row 66.0, keyword rules 65.0 | **81.3** | no |
| massive-intent | a home assistant maps a spoken request to one of 60 actions | 11,514 | 60 | most frequent 7.3, linear 83.0, nearest row 69.0, keyword rules 54.7 | **83.0** | no |
| news-desk | a news site files a story under one of four desks | 11,000 | 4 | most frequent 26.0, linear 83.0, nearest row 82.0, keyword rules 72.3 | **83.0** | no |
| clinc-intent | a support bot maps a question to one of 150 intents | 15,250 | 151 | most frequent 1.7, linear 89.0, nearest row 70.3, keyword rules 47.0 | **89.0** | no |
| toxic-comments | a newspaper decides whether a comment may be published | 11,000 | 2 | most frequent 93.7, linear 93.7, nearest row 88.0, keyword rules 93.7 | **93.7** | no |
| reuters-topics | a news desk files a story under its topic | 5,485 | 8 | most frequent 52.0, linear 94.3, nearest row 92.3, keyword rules 63.3 | **94.3** | no |
| litcovid-topics | curators at a national library tag a paper with its topics | 11,000 | 5 | most frequent 100.0, linear 100.0, nearest row 100.0, keyword rules 100.0 | **100.0** | no |

## What is published about the jobs that passed

These were looked up for the jobs whose simple method stayed under 55%. The numbers come
from the papers, with the metric each paper used, and are not ours.

| office-spam | an office mail server sorts out junk | 10,796 | 2 | most frequent 52.7, linear 100.0, nearest row 99.7, keyword rules 74.7 | **100.0** | no |

| Job | S2: a trained model of at most 4B | S3: a large hosted model | S4: who pays |
|---|---|---|---|
| skill-spans | [ESCOXLM-R (550M) strict span-F1 62.6, JobBERT (110M) 59.7](https://ar5iv.labs.arxiv.org/html/2402.03832) | [GPT-4 with five examples and a tuned prompt strict span-F1 27.8, GPT-3.5 25.0](https://ar5iv.labs.arxiv.org/html/2402.03832) | [Lightcast sells skill extraction over a 33,000-skill taxonomy built from job adverts](https://lightcast.io/open-skills) |
| fine-entities | [PL-Marker (355M) 70.9, BERT-Tagger 67.1 (span F1)](https://arxiv.org/html/2109.06067v5) | not published for the 66-type supervised setting | [Google Cloud Natural Language charges per 1,000 characters for entity analysis](https://cloud.google.com/natural-language/pricing) |
| eurovoc | [DeBERTa and Legal-BERT micro-F1 72.1, against 63.4 for TF-IDF with an SVM](https://ar5iv.labs.arxiv.org/html/2110.00976) | [gpt-3.5-turbo zero-shot micro-F1 32.5](https://ar5iv.labs.arxiv.org/html/2304.12202) | [the Publications Office of the EU tendered EUR 2.8M over 51 months for indexing and legal analysis of EU documents](https://ted.europa.eu/en/notice/366401-2022) |
| med-exam | not looked up | not looked up | not looked up |
| go-emotions | [fine-tuned BERT-base reaches 0.36 exact set match, against 0.24 for TF-IDF with a linear model](https://arxiv.org/html/2601.18162v1) | [GPT-4 zero-shot macro-F1 12.5, accuracy 34.9](https://arxiv.org/pdf/2403.06108) | [Hume AI sells an expression measurement API over a fine-grained emotion taxonomy](https://hume.ai/pricing) |
| medical-specialty | [CLiGNet accuracy 0.362 on the leakage-free split, against 0.152 for TF-IDF with a linear model](https://arxiv.org/pdf/2603.22752) | [a 72B open model reaches 71.1% to 78.7% accuracy, far above every fine-tuned small model published on this job](https://arxiv.org/pdf/2509.24841) | [Nuance (Microsoft) sells clinical documentation and medical transcription](https://www.nuance.com/healthcare/medical-transcription.html) |
| essay-score | [DeBERTaV3 QWK 0.784; the published work scores agreement, not the share of exactly right marks](https://arxiv.org/pdf/2601.02659) | [GPT-4o-mini QWK 0.25 to 0.58 per prompt](https://arxiv.org/pdf/2506.21603) | [ETS runs e-rater next to human raters on GRE and TOEFL writing](https://www.ets.org/erater.html) |
| tweet-topic | not looked up | not looked up | not looked up |
| case-hold | [Legal-BERT 75.3, CaseLaw-BERT 75.4, LexLM-Large 78.5 (macro-F1 = accuracy here)](https://ar5iv.labs.arxiv.org/html/2110.00976) | [GPT-4o zero-shot macro-F1 74.4, Amazon Nova Pro 72.0, gpt-3.5-turbo 59.3](https://arxiv.org/html/2505.02172v3) | [Thomson Reuters pays attorney editors to write headnotes and KeyCite treatment for Westlaw](https://legal.thomsonreuters.com/en-us/products/westlaw-advantage/plans-pricing) |
| aegis-safety | not looked up | not looked up | not looked up |
| medical-abstracts | not looked up | not looked up | not looked up |
| complaint-issue | [no published result for the issue label; FinBERT reaches 88.1% on the easier product label](https://nelscorrea.github.io/andescon2022/ANDESCON2022_neural_nlp_2350_ncorrea_paper.pdf) | not published | [NICE and Ncontracts sell complaint classification by product and issue to regulated firms](https://www.nice.com/products/enlighten-ai-complaint-management) |
| short-answers | [BERT-base accuracy 0.660 on unseen answers, 0.552 on unseen questions](https://www.scitepress.org/Papers/2020/94224/94224.pdf) | [not published for the 5-way task; GPT-4 reaches 0.744 F1 on the easier 2-way task](https://arxiv.org/pdf/2309.09338) | [ETS sells automated scoring of written answers and Gradescope sells AI-assisted grading](https://www.ets.org/erater.html) |
| patent-full | not looked up | not looked up | not looked up |
| patent-mteb | not looked up | not looked up | not looked up |
| patent-abstract | not looked up | not looked up | not looked up |

## How to read the numbers

- A job of several labels at once is scored on the whole set being right, which is
  strict. go-emotions and eurovoc look harder here than their papers' F1 suggests.
- `screen.py` pools the rows of a dataset and keeps 300 back at random. Where a dataset
  has its own split by document or by source, as skill-spans has, a model trained on one
  split and scored on another gets a lower number. [examples/skills](../skills/README.md)
  measures that properly for the job it takes on.
- The four methods are in `screen.py` and nowhere else, so the baselines of the job
  folders are the same code as the screening's.
