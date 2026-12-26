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
