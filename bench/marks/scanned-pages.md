# Marks for reading scanned pages

Written on December 26, 2026 before the first measurement. A missed mark ends
the bet. There is no second try with other settings.

The claim: "Teach an AI to read your own scanned papers on one 16 GB GPU, and
no page leaves your computer."

The model: `inclusionAI/Uni-Merge-Qwen3.5-0.8B-DomainMix-16in1`, created on
December 24, 2026, Apache 2.0. It is a merge of 16 fine-tunes of Qwen3.5-0.8B
and two of them read documents.

| Part | Mark |
|---|---|
| 1. What frugl lacks | At most 3 pieces, each a week or less of work for a person. |
| 2. Same answers | On 5 real pages the largest difference from transformers in float32 is at most 1e-2 for a value of the image part and for a logit and greedy decoding gives the same tokens. `tests/qwen3_5_images.rs` holds the models of the Hub to this. |
| 3. Memory | A LoRA step of rank 16 at batch 1 on one page plans at most 13.5 GiB with `--backend cuda`. The page is A4 at 150 dpi, 1,240 x 1,754 pixels, without being made smaller. The row has room for 512 more tokens. |
| 3. Time | The training and the test fit in 5 hours on one Kaggle T4. |
| 4. Baselines | The best of three is at most 90% of the fields. Above it a harder kind of page is picked once. If that one is above 90% too, the bet ends. |
| 4. The GPU run | At least 85% of the fields right on 300 sealed pages and at least 10 points above the best baseline on the same pages. |

The baselines are the model before training with the best of three prompts, a
free OCR program with rules and a text model that reads the output of the OCR
program. The prompts and the rules are picked on pages that are not sealed.

A field is right if it equals the label after both are lowercased, runs of
white space become one space and amounts lose their separators and currency
signs. A field that the page does not have is not counted. A program compares
them.

## Results

Written on December 26, 2026. The bet ends before the GPU run.

| Part | Result |
|---|---|
| 1. What frugl lacks | 2 pieces: pictures in the training data and `frugl new --images`. Both are written. |
| 2. Same answers | On 5 receipts of 880 to 1,610 tokens at most 3.13e-4 for the image part and 1.11e-4 for a logit. The 24 greedy tokens are the same. |
| 3. Memory | The page is 39 x 55 tokens, 2,145 in all. The plan is 7.90 GiB in all with `--budget 8GiB`. |
| 3. Time | Not measured. |
| 4. Baselines | 203 of 230 fields, 88.3%, on 60 practice receipts that chose no prompt and no rule. |
| 4. The GPU run | Not made. It would need 98.3% of the fields. |

The pages are receipts of [CORD v2](https://huggingface.co/datasets/naver-clova-ix/cord-v2)
under CC BY 4.0, rows 20 to 79 of the first training file. Rows 0 to 19 chose the
prompt and the rules. The fields are subtotal, discount, service, tax, total,
cash, change and card.

| Baseline, no training | Rows 0 to 19 | Rows 20 to 79 |
|---|---|---|
| The model reads the output of RapidOCR | 67 of 83 | 203 of 230 |
| RapidOCR with rules | 71 of 83 | 192 of 230 |
| The model reads the picture | 62 of 83 | 200 of 230 |

The best published result that we found for these amounts is an F1 of 95.5, by
[Donut in this comparison](https://github.com/egkiastas/doc-extraction-vlm). A LoRA of
Qwen3-VL-2B reaches 95.3 there. A model of 0.87B that has to beat both by 3 points
is not worth the GPU run.
