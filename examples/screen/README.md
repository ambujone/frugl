# The kill test: is a job worth a model?

**You find out in about a minute whether a simple program already does your job, before you
train anything. Of 41 public jobs of real office, clinic, legal and shop work, 15 are hard
enough for a simple program to stay under 55%.** From this directory:

```sh
pip install numpy pyarrow
python3 screen.py --only skill-spans
```

```
skill-spans
    {"most frequent": 0.0, "known names": 14.1, "nearest row": 12.3, "linear": 5.1}
```

A small model is worth training only where a program that a person can write in ten
minutes does badly. `screen.py` measures the best of four such programs on 300 rows that
none of them learned from: the most frequent answer, counting words with a linear model,
the nearest known row and rules over single words. Every method reads the same rows and
is scored by the same check that a trained model would get, so the numbers compare.

`python3 screen.py` screens each job of [jobs.json](jobs.json) that has no score in
[results.json](results.json) yet, so add your own job there and run it. To measure all 41
again use `python3 screen.py --out new.json`. Each job names its public dataset, the
columns it reads and the work it stands for.

## The marks

[MARKS.md](MARKS.md) was written and committed before the first measurement. A job is
worth going on with only if all four hold: the best simple method gets under 55%, a
published result shows a trained model of at most about 4B weights at least 15 points
above it, a large hosted model with a good prompt is known to stay under 90%, and
somebody pays for this work today.

Four jobs pass all four: **skill-spans** (pull the skills out of a job advert),
**fine-entities**, **med-exam** and **case-hold**. On two of them other people have also
published a small trained model above a large hosted one: skill-spans, 59.7 against 27.8,
and case-hold, 75.3 against 74.4. On med-exam the hosted model is well ahead, and for
fine-entities nobody has published a hosted number. skill-spans has the widest gap, so
[examples/skills](../skills/README.md) takes that one further.

A job that passes is worth a try and no more. The model we trained on skill-spans for two
hours **missed its mark**: 6.5 F1 against 6.3 for the best simple program, where the mark
asked for 14.3 ([result](../skills/RESULT.md)).

## Every job that was looked at

The score is the share of right answers, for several labels at once the share of rows
whose set is exactly right, and for the jobs that pull phrases out of a text the F1 over
those phrases. Every method reads at most the first 4,000 characters of a row.

| Job | What the work is | Rows | Answers | Simple methods | Best simple | Under 55% |
|---|---|---|---|---|---|---|
| skill-spans | a job board pulls the skills out of a job advert | 4,800 | 2 | most frequent 0.0, linear 5.1, nearest row 12.3, known names 14.1 | **14.1** | **yes** |
| fine-entities | a research desk pulls named things out of text, in 66 kinds | 11,000 | 66 | most frequent 0.0, linear 23.7, nearest row 5.5, known names 19.7 | **23.7** | **yes** |
| eurovoc | the EU publications office indexes a law with EuroVoc subjects | 11,000 | 4856 | most frequent 2.0, linear 17.3, nearest row 24.7 | **24.7** | **yes** |
| med-exam | a school marks a medical exam question | 11,000 | 4 | most frequent 31.3, linear 28.7, nearest row 28.7, keyword rules 28.0 | **31.3** | **yes** |
| medical-specialty | a clinic routes a dictated note to the right specialty | 4,966 | 40 | most frequent 21.0, linear 32.3, nearest row 3.7, keyword rules 21.0 | **32.3** | **yes** |
| go-emotions | a contact centre tags what a customer message feels like | 11,000 | 356 | most frequent 32.0, linear 11.7, nearest row 23.7, keyword rules 36.0 | **36.0** | **yes** |
| essay-score | a school marks an essay from 1 to 6 | 11,000 | 6 | most frequent 36.3, linear 38.7, nearest row 35.3, keyword rules 36.3 | **38.7** | **yes** |
| tweet-topic | a media monitor tags a post with the subjects it is about | 6,089 | 449 | most frequent 18.7, linear 39.3, nearest row 27.7, keyword rules 20.0 | **39.3** | **yes** |
| patent-full | a patent office files an application under its section, from the whole text | 11,000 | 9 | most frequent 18.3, linear 38.0, nearest row 40.3, keyword rules 35.3 | **40.3** | **yes** |
| case-hold | a legal researcher picks what a cited case held | 11,000 | 5 | most frequent 18.0, linear 41.7, nearest row 41.0, keyword rules 32.7 | **41.7** | **yes** |
| aegis-safety | a moderation team names which rule a message breaks | 10,794 | 140 | most frequent 34.3, linear 48.0, nearest row 38.0, keyword rules 37.7 | **48.0** | **yes** |
| medical-abstracts | a medical library files an abstract under the condition it is about | 11,000 | 5 | most frequent 35.3, linear 48.7, nearest row 40.0, keyword rules 50.0 | **50.0** | **yes** |
| complaint-issue | the same, down to the issue inside the product | 11,000 | 78 | most frequent 20.3, linear 49.7, nearest row 53.0, keyword rules 22.3 | **53.0** | **yes** |
| short-answers | a school marks a pupil's written answer | 4,969 | 5 | most frequent 41.7, linear 51.7, nearest row 53.0, keyword rules 44.7 | **53.0** | **yes** |
| patent-abstract | a patent office files an application under its section | 11,000 | 9 | most frequent 18.3, linear 53.3, nearest row 41.7, keyword rules 35.7 | **53.3** | **yes** |
| ecthr-claims | the same for the articles the applicant claims | 8,866 | 176 | most frequent 36.0, linear 55.7, nearest row 55.3, keyword rules 36.0 | **55.7** | no |
| message-emotion | a support desk tags how a message sounds | 11,000 | 6 | most frequent 35.7, linear 57.3, nearest row 31.0, keyword rules 45.0 | **57.3** | no |
| gene-names | a biotech team pulls gene names out of a paper | 11,000 | 2 | most frequent 0.0, linear 58.7, nearest row 14.8, known names 20.5 | **58.7** | no |
| complaint-product | a regulator routes a complaint to the right product queue | 11,000 | 15 | most frequent 31.0, linear 60.3, nearest row 58.0, keyword rules 48.3 | **60.3** | no |
| ohsumed-disease | a medical library files an abstract under a disease group | 16,471 | 23 | most frequent 14.3, linear 62.7, nearest row 45.0, keyword rules 36.3 | **62.7** | no |
| esci-relevance | a shop search team decides whether a product answers a search | 10,657 | 4 | most frequent 52.3, linear 63.0, nearest row 53.3, keyword rules 56.3 | **63.0** | no |
| ecthr-articles | a human rights court names the articles a case violates | 8,086 | 96 | most frequent 37.0, linear 64.0, nearest row 63.0, keyword rules 37.0 | **64.0** | no |
| newsgroups | a forum files a message under its board | 10,565 | 20 | most frequent 5.7, linear 67.0, nearest row 46.3, keyword rules 47.3 | **67.0** | no |
| sdg-goal | a government or university maps a report to a sustainable development goal | 11,000 | 16 | most frequent 12.3, linear 68.0, nearest row 46.7, keyword rules 49.3 | **68.0** | no |
| multi-entities | the same over fifteen kinds of thing | 11,000 | 30 | most frequent 0.0, linear 69.5, nearest row 22.3, known names 22.0 | **69.5** | no |
| litcovid-topics | curators at a national library tag a paper with its topics | 11,000 | 42 | most frequent 36.3, linear 70.7, nearest row 61.3, keyword rules 40.3 | **70.7** | no |
| hate-speech | a platform decides whether a comment is hateful | 11,000 | 3 | most frequent 63.7, linear 71.3, nearest row 60.0, keyword rules 63.3 | **71.3** | no |
| news-bias | an editor marks a sentence as slanted or not | 3,121 | 2 | most frequent 53.0, linear 73.3, nearest row 69.7, keyword rules 59.0 | **73.3** | no |
| question-type | a help desk sorts incoming questions by what kind they are | 3,716 | 10 | most frequent 25.3, linear 74.0, nearest row 53.7, keyword rules 51.3 | **74.0** | no |
| scotus-issue | a court database gives a decision its issue area | 5,000 | 13 | most frequent 21.7, linear 76.7, nearest row 69.3, keyword rules 43.0 | **76.7** | no |
| german-argument | a court publisher marks the parts of a judgment | 11,196 | 4 | most frequent 50.7, linear 77.0, nearest row 62.7, keyword rules 52.0 | **77.0** | no |
| finance-news | a news desk marks a company story | 4,551 | 3 | most frequent 57.0, linear 77.3, nearest row 66.7, keyword rules 57.3 | **77.3** | no |
| abstract-sections | a journal marks which part of the abstract a sentence belongs to | 11,000 | 5 | most frequent 33.7, linear 78.0, nearest row 51.3, keyword rules 50.7 | **78.0** | no |
| massive-intent | a home assistant maps a spoken request to one of 60 actions | 11,000 | 60 | most frequent 6.0, linear 79.0, nearest row 63.3, keyword rules 52.3 | **79.0** | no |
| arxiv-subject | a repository files a paper under its subject | 11,097 | 11 | most frequent 12.7, linear 79.3, nearest row 67.7, keyword rules 38.7 | **79.3** | no |
| citation-intent | a publisher says why a paper cites another | 8,243 | 3 | most frequent 62.0, linear 81.3, nearest row 66.0, keyword rules 65.0 | **81.3** | no |
| news-desk | a news site files a story under one of four desks | 11,000 | 4 | most frequent 26.0, linear 83.0, nearest row 82.0, keyword rules 72.3 | **83.0** | no |
| clinc-intent | a support bot maps a question to one of 150 intents | 11,000 | 110 | most frequent 1.0, linear 93.7, nearest row 84.7, keyword rules 61.7 | **93.7** | no |
| toxic-comments | a newspaper decides whether a comment may be published | 11,000 | 2 | most frequent 93.7, linear 93.7, nearest row 88.0, keyword rules 93.7 | **93.7** | no |
| reuters-topics | a news desk files a story under its topic | 5,485 | 8 | most frequent 52.0, linear 94.3, nearest row 92.3, keyword rules 63.3 | **94.3** | no |
| office-spam | an office mail server sorts out junk | 10,796 | 2 | most frequent 52.7, linear 100.0, nearest row 99.7, keyword rules 74.7 | **100.0** | no |

## What is published about the jobs under 55%

These were looked up for the jobs whose simple method stayed under 55%. The numbers come
from the papers, with the metric each paper used, and are not ours.

| Job | All four | S2: a trained model of at most 4B | S3: a large hosted model | S4: who pays |
|---|---|---|---|---|
| skill-spans | **yes**: 59.7 to 62.6 span F1 against 14.1 here, the same metric | [ESCOXLM-R (550M) strict span-F1 62.6, JobBERT (110M) 59.7](https://ar5iv.labs.arxiv.org/html/2402.03832) | [GPT-4 with five examples and a tuned prompt strict span-F1 27.8, GPT-3.5 25.0](https://ar5iv.labs.arxiv.org/html/2402.03832) | [Lightcast sells skill extraction over a 33,000-skill taxonomy built from job adverts](https://lightcast.io/open-skills) |
| fine-entities | **yes**: 70.9 span F1 against 23.7 here, the same metric | [PL-Marker (355M) 70.9, BERT-Tagger 67.1 (span F1)](https://arxiv.org/html/2109.06067v5) | not published for the 66-type supervised setting | [Google Cloud Natural Language charges per 1,000 characters for entity analysis](https://cloud.google.com/natural-language/pricing) |
| eurovoc | no: the published 72.1 is micro-F1 over labels, not the exact set match measured here | [DeBERTa and Legal-BERT micro-F1 72.1, against 63.4 for TF-IDF with an SVM](https://ar5iv.labs.arxiv.org/html/2110.00976) | [gpt-3.5-turbo zero-shot micro-F1 32.5](https://ar5iv.labs.arxiv.org/html/2304.12202) | [the Publications Office of the EU tendered EUR 2.8M over 51 months for indexing and legal analysis of EU documents](https://ted.europa.eu/en/notice/366401-2022) |
| med-exam | **yes**: 57.3 accuracy against 31.3 here, but the hosted model is better still, at 79.1 | [BioMedLM 2.7B fine-tuned 57.3% on the development split](https://arxiv.org/html/2403.18421v1) | [GPT-4 with Medprompt 79.1%, GPT-4 with five examples 72.4%, Med-PaLM 2 72.3%](https://arxiv.org/html/2311.16452v1) | [Marrow sells preparation for the NEET-PG exam these questions come from](https://www.marrowapp.com/) |
| medical-specialty | no: 0.362 accuracy is 3.9 points over the 32.3 here, under the 15 asked for | [CLiGNet accuracy 0.362 on the leakage-free split, against 0.152 for TF-IDF with a linear model](https://arxiv.org/pdf/2603.22752) | [a 72B open model reaches 71.1% to 78.7% accuracy, far above every fine-tuned small model published on this job](https://arxiv.org/pdf/2509.24841) | [Nuance (Microsoft) sells clinical documentation and medical transcription](https://www.nuance.com/healthcare/medical-transcription.html) |
| go-emotions | no: 0.36 exact set match is no better than the 36.0 here | [fine-tuned BERT-base reaches 0.36 exact set match, against 0.24 for TF-IDF with a linear model](https://arxiv.org/html/2601.18162v1) | [GPT-4 zero-shot macro-F1 12.5, accuracy 34.9](https://arxiv.org/pdf/2403.06108) | [Hume AI sells an expression measurement API over a fine-grained emotion taxonomy](https://hume.ai/pricing) |
| essay-score | no: the published work scores agreement, not the share of exactly right marks | [DeBERTaV3 QWK 0.784; the published work scores agreement, not the share of exactly right marks](https://arxiv.org/pdf/2601.02659) | [GPT-4o-mini QWK 0.25 to 0.58 per prompt](https://arxiv.org/pdf/2506.21603) | [ETS runs e-rater next to human raters on GRE and TOEFL writing](https://www.ets.org/erater.html) |
| tweet-topic | no: the dataset's licence is only given as "other", so it is not known that a model trained on it can be published | [twitter-roberta-base-dec2021-tweet-topic-multi-all (125M) micro-F1 0.7648, exact set match 0.5485; roberta-large macro-F1 0.6203](https://huggingface.co/datasets/cardiffnlp/tweet_topic_multi/raw/main/README.md) | [not published on this dataset; on X-Topic, which uses the same taxonomy, GPT-4o reaches macro-F1 59.1 and micro-F1 63.6 with no examples](https://arxiv.org/html/2410.03075v1) | [Brandwatch sells social listening with topic tagging](https://www.brandwatch.com/) |
| patent-full | no: the dataset's licence is not stated, so a model trained on it cannot be published | [LSG-Norm 128/4 (about 150M) micro-F1 70.0, macro-F1 64.4; RoBERTa-512 66.6, Longformer 69.8](https://ar5iv.labs.arxiv.org/html/2210.15497) | [not published on this dataset; on IPBench, a different patent set, GPT-4o reaches 81.6% at IPC section level and 82.7% at CPC section level](https://arxiv.org/html/2504.15524v1) | [WIPO runs IPCCAT, an operational classification service for patent offices and filers](https://www.wipo.int/en/web/ai-tools-services/classification-assistant) |
| case-hold | **yes**: 75.3 accuracy against 41.7 here, the same metric | [Legal-BERT 75.3, CaseLaw-BERT 75.4, LexLM-Large 78.5 (macro-F1 = accuracy here)](https://ar5iv.labs.arxiv.org/html/2110.00976) | [GPT-4o zero-shot macro-F1 74.4, Amazon Nova Pro 72.0, gpt-3.5-turbo 59.3](https://arxiv.org/html/2505.02172v3) | [Thomson Reuters pays attorney editors to write headnotes and KeyCite treatment for Westlaw](https://legal.thomsonreuters.com/en-us/products/westlaw-advantage/plans-pricing) |
| aegis-safety | no: nothing published at four billion weights or under, and nothing on these 13 categories | [not published at four billion weights or under; the paper reports only safe against unsafe F1 for larger models, LlamaGuard-Defensive 7B at 0.85 and NeMo-43B at 0.89](https://arxiv.org/html/2404.05993v2) | [not published on this test set; the paper gives GPT-4 only on SimpleSafetyTests, at 89% accuracy](https://arxiv.org/html/2404.05993v2) | [ActiveFence sells content moderation over a safety taxonomy](https://www.activefence.com/) |
| medical-abstracts | no: 64.61 accuracy is 14.6 points over the 50.0 here, under the 15 asked for | [DistilBERT-base accuracy 64.61, macro-F1 64.38; BERT-base 64.51](https://arxiv.org/html/2510.10025v2) | not published on this five-class dataset | [DistillerSR sells abstract screening and classification for systematic reviews](https://www.distillersr.com/) |
| complaint-issue | no: nothing published for the issue label | [no published result for the issue label; FinBERT reaches 88.1% on the easier product label](https://nelscorrea.github.io/andescon2022/ANDESCON2022_neural_nlp_2350_ncorrea_paper.pdf) | not published | [NICE and Ncontracts sell complaint classification by product and issue to regulated firms](https://www.nice.com/products/enlighten-ai-complaint-management) |
| short-answers | no: 0.660 accuracy is 13.0 points over the 53.0 here, under the 15 asked for | [BERT-base accuracy 0.660 on unseen answers, 0.552 on unseen questions](https://www.scitepress.org/Papers/2020/94224/94224.pdf) | [not published for the 5-way task; GPT-4 reaches 0.744 F1 on the easier 2-way task](https://arxiv.org/pdf/2309.09338) | [ETS sells automated scoring of written answers and Gradescope sells AI-assisted grading](https://www.ets.org/erater.html) |
| patent-abstract | no: the dataset's licence is not stated, so a model trained on it cannot be published | [LSG-Norm 128/4 (about 150M) micro-F1 70.0, macro-F1 64.4; RoBERTa-512 66.6, Longformer 69.8](https://ar5iv.labs.arxiv.org/html/2210.15497) | [not published on this dataset; on IPBench, a different patent set, GPT-4o reaches 81.6% at IPC section level and 82.7% at CPC section level](https://arxiv.org/html/2504.15524v1) | [WIPO runs IPCCAT, an operational classification service for patent offices and filers](https://www.wipo.int/en/web/ai-tools-services/classification-assistant) |

## How to read the numbers

- A job of several labels at once is scored on the whole set being right, which is
  strict. go-emotions and eurovoc look harder here than their papers' F1 suggests.
- The jobs that pull phrases out of a text are scored by F1 over those phrases, and 55 is
  a harder mark there than 55% of answers right. skill-spans and fine-entities clear the
  line partly for that reason.
- `screen.py` pools the rows of a dataset and keeps 300 back at random. Where a dataset
  has its own split by document or by source, as skill-spans has, a model trained on one
  split and scored on another gets a lower number. [examples/skills](../skills/README.md)
  measures that properly for the job it takes on.
- 15 of the 41 datasets name no licence or only "other". They are in the table for their
  numbers and none of them can pass. Check the terms before you train on one.
- The four methods are in `screen.py` and nowhere else, so the baselines of the job
  folders are the same code as the screening's.
- The linear method picks its number of passes and its step size by what does best on
  held-in rows. Where two settings are close the choice can fall the other way in a new
  run, which moves that one number by a few points. The other three methods repeat.
