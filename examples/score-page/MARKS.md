# The marks of the page of `frugl score --page`

Written on 2026-12-27, before the first training and before the page had a line of code. A mark
that is missed ends the claim. Nothing here is tried again with other settings.

**The claim.** One command gives you the page that you show your boss.

## The three jobs

| Job | Data | Rows | Kept back |
|---|---|---|---|
| tickets into queues | [Banking77](https://github.com/PolyAI-LDN/task-specific-datasets) (CC BY 4.0), its 10 largest queues | 1,769 | 176 |
| orders into fields | [Electronics orders](https://huggingface.co/datasets/May-Ma/electronics_order_extraction_en_v1) (CC BY 4.0) | 520 | 52 |
| invoices into rows | [Halo invoices](https://huggingface.co/datasets/HIMANSHUKUMARJHA/halo-ft-hf-invoice-extraction) (CC0), the first 1,000 | 1,000 | 100 |

- The model is [SLM4ALL-v1](https://huggingface.co/slm4all/SLM4ALL-v1), created on Hugging Face on
  2026-12-10, revision `3fd03548d35dc2dad5bef625ba71083bb7645420`. It is a copy of
  SmolLM2-135M-Instruct that its makers trained further.
- `frugl new --job` picks the rows to keep back, the steps and all other settings. Seed 0, one run
  for each job.
- The other tool of the tickets and the orders is the list of rules in [prepare.py](prepare.py). It
  was written before the training. The invoices have none.
- How good the three models get is no mark. A page that says "a simple rule does it" is a good page.

## The marks

| | Mark | How it is measured |
|---|---|---|
| 1 | One command | `frugl score` with `--page FILE` and no other step writes the page of each of the 3 jobs |
| 2 | One file under 300 KB | The size of the 3 files and of a page with 2,000 wrong answers of 2,000 characters each |
| 3 | Opens offline on a phone and a computer | Chromium at 390 and 1280 pixels: 0 requests besides the file, 0 errors, nothing wider than the screen |
| 4 | Three readers get it | Three fresh agents play a team leader. Each gets the text and pictures of one page of another job and nothing else. All three say right what the AI does and how good it is. The page may change until they do |
| 5 | Within one minute | The words from the top of the page to the end of the part on how good it is: at most 238, what an adult reads in a minute ([Brysbaert 2019](https://doi.org/10.1016/j.jml.2019.104047)). This is worked out and not timed |
| 6 | Every number is in the JSON | A test takes all numbers from the text of the page and finds each in the last line that `-o` writes, but for those inside the texts of the user |
| 7 | The promise on wrong answers holds | The line between alone and to a person is drawn on one random half of the answers of each job and counted on the other half, 2,000 times. For 5 and 10 wrong in 100 the mean is at most that, with 0.3 in 100 for the noise of the draws |
| 8 | Nothing else moves | Without `--page` and `-o`, `frugl score` prints the same bytes as main for the 3 models |
| 9 | Text of the user cannot run | A page of texts with tags, quotes and scripts shows them as text and runs none |

No time or memory from the machine of this test is published as the speed of frugl.

## Changed after the measurement

Mark 7 was measured with the line of conformal risk control that the page had first. The same day
`frugl score --wrong` came with a stricter promise: of the answers that go out alone, in 90 of 100
tests. The page now makes that promise, so that both say the same.
