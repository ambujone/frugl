# Marks for small models that solve a hard, real problem

Written on 2026-12-27 before the first measurement. They do not move after a
result.

The sentence to prove, once for each model: this small model, written in frugl
and trained on a CPU, does a real job better than the simple methods and at
least as well as the number that its field quotes.

## The candidates

| | Job | Data | Forecast |
|---|---|---|---|
| 1 | power use of the United States and its grid operators, a day ahead | EIA-930 | yes |
| 2 | power use of European countries, a day ahead | SMARD, Energy-Charts | yes |
| 3 | power prices, a day ahead | epftoolbox | yes |
| 4 | speed of traffic in the next hour | METR-LA, PEMS-BAY | yes |
| 5 | rain in the next hour on radar | DWD, KNMI | yes |
| 6 | temperature of tomorrow at a station | EUPPBench | yes |
| 7 | river flow | CAMELS, USGS | yes |
| 8 | demand for shared bikes | Citi Bike, UCI | yes |
| 9 | load of servers and visits of pages | Wikimedia, Azure | yes |
| 10 | wind and solar power, a day ahead | operators | yes |
| 11 | water level at the coast | NOAA | yes |
| 12 | the programming language of a few lines | open repositories | no |
| 13 | short pieces of code in fewer bytes | open repositories | no |
| 14 | faults of machines | NASA C-MAPSS, SCANIA | no |
| 15 | math puzzles | generated | no |

A candidate goes on if its data is public with a clear license, a simple method
does not already win, a published or an operator's number exists for a test
period that comes after the rows to learn from and people would care.

## The marks for each of the best three

1. The error on the test period is at least 10% below that of the best simple
   method. The simple methods are the last value or last week's value, a seasonal
   average, a linear model and gradient boosted trees. They read the same inputs
   as the model and their settings are chosen on the validation period.
2. The error is at most that of the operator or of the published method on the
   same rows.
3. Both hold in five of five seeds, 0 to 4. Each seed counts alone.
4. The test period is opened once, by one script, after the program, the
   settings and the simple methods are committed. Every choice reads only rows
   from before the test period.
5. No input holds a value from after the moment of the forecast. A test changes
   every later value and the inputs have to stay the same.
6. The program is one readable `.frugl` file and trains on a CPU.

A model that misses one of these gets STOP for its claim and no second try. The
result as a whole is GO if at least one of the three holds.

A job that is not a forecast splits by time too: the model learns from files
that are older than every file of the test.

A forecasting model from Hugging Face is measured only if it was created in
December 2026. Its date and size stand next to its name.

## The grid job, before its test period is opened

Written on 2026-12-27 after the choices on the validation year and before a
program read a value of the test year.

- **Job.** The demand of each hour of a day for the 20 largest grid operators of
  the United States. Each forecast is made at 7:00 local standard time of the
  day before, from the demand up to 5:00 and the weather bulletin of 07:00 UTC.
- **Rows.** Learn: 2020-05-25 to 2025-11-30. Test: 2025-12-01 to 2026-11-30.
  Every choice used 2024-12-01 to 2025-11-30 with models that learned from the
  days before it.
- **Error.** The sum of all misses in MW divided by the sum of the demand, over
  all operators and hours for which the operator filed a forecast. The demand is
  the value that EIA adjusted.
- **Operator's number.** The day-ahead forecast in the same EIA file.
- **Simple methods.** Last week, two days ago, the mean of four same weekdays, a
  ridge model for each operator and hour and gradient boosted trees (LightGBM),
  which read the lags, the weather, the calendar and the operator. The trees are
  the best of three settings on the validation year.
- **Also reported, not a mark.** The operator's forecast after its mean error of
  the 28 days before is taken off, for each hour. Many operators file a forecast
  that counts something else than the demand they file, so this is the harder
  opponent. And the error of the sum of all 20.

On the validation year: last week 9.12%, ridge 2.98%, trees 2.55%, operators
3.86%, operators without their offset 2.25%, the model 2.08% (seed 0).

Settled before the opening: the model is `examples/grid/grid.frugl` as committed,
with seeds 0 to 4. The simple methods are `grid_simple.py`, where the trees reach
2.485% on the validation year. The open forecasting model is
[chronos-3-synth-small](https://huggingface.co/amazon/chronos-3-synth-small),
created 2026-12-18, Apache-2.0, asked by `grid_chronos.py` for every 6th day of
the test year because it is slow on this CPU. It is reported and not a mark.

### Result of the grid job: the marks hold

Opened once on 2026-12-27. The first call of the script printed the simple methods
and stopped before it asked a model, because `frugl` was not on the path. The same
script ran again with `FRUGL` set and nothing else changed.

| Error in percent of the demand, 173,676 hours | All MWh | Mean of the 20 | Sum of the 20 |
|---|---|---|---|
| **The model, seeds 0 to 4** | **2.266, 2.268, 2.258, 2.254, 2.258** | 3.07 to 3.08 | 0.912 to 0.929 |
| Boosted trees | 2.656 | 3.488 | 1.136 |
| Ridge | 3.119 | 3.981 | 1.455 |
| Last week | 9.148 | 10.432 | 5.692 |
| Operators | 4.471 | 6.948 | 1.312 |
| Operators, mean miss of 28 days off | 2.571 | 3.553 | 0.925 |

| Mark | | Result |
|---|---|---|
| 1 | at least 10% below the best simple method | 14.6% to 15.1% below the trees |
| 2 | at most the operators' error | 49% to 50% below it, 16 of 20 operators beaten |
| 3 | five of five seeds | five |
| 5 | no later value in an input | `examples/grid/test_grid.py grid` passes |

A correction of 2026-12-27, after a review. PJM files its forecast one hour early: it
fits best one hour later in each year since 2020. `grid.py` now moves it. The same
script with the same models then gives 4.270 for the operators (mean 6.902, sum
1.262), 2.521 without their mean miss of 28 days (3.541 and 0.895), and the same
numbers as above for all other rows. The marks hold: 47% below the operators and 16
of 20 beaten. For the sum of all 20, the operators without their mean miss are now
better than the model. Public texts use the corrected numbers.

On every 6th day of the test year (29,081 hours), chronos-3-synth-small gets 3.451
without training on these rows, the trees 2.704, the operators 4.282 and the model
2.248 to 2.283.

What this does not show: the demand is the value after later corrections and not what
was public that morning, and EIA does not say at what hour each operator made its
forecast.

## The third job: the power use of European countries

Written on 2026-12-27 before any of its data was read. It takes the place of the
compression of code, which needs hours of training for each of the five seeds on
this CPU and faces a strong opponent (PPMd after it has read the same training
files, about 2.25 bits a byte in a first look).

- **Job.** The demand of each hour of a day for European countries. Each forecast
  is made at 8:00 local standard time of the day before, from the demand up to
  5:00 and the GFS weather forecast of 00:00 UTC of that morning.
- **Countries.** All that Energy-Charts serves with an hourly load and a
  day-ahead load forecast for at least 90% of the hours from 2021-04 to 2025-09.
- **Rows.** Learn: from 2021-04 to 2025-09-30. Test: 2025-10-01 to 2026-09-30.
  Choices use 2024-10-01 to 2025-09-30 with models that learned from the days
  before it.
- **Error.** The mean over the countries of the sum of all misses divided by the
  sum of the demand, over the hours for which the operator has a forecast.
  Countries count alike, so that the largest ones do not decide alone.
- **Marks.** Those above: 10% below the best of the same simple methods, at most
  the error of the operators' day-ahead forecast, five of five seeds.
- The program is that of the grid job with other sizes. The settings may change on
  the validation year only.

Settled before the opening, on the validation year:

- **Countries.** 30 of the 33 that Energy-Charts serves. Ireland (88.9% of the
  hours with a forecast), Cyprus and the United Kingdom miss the 90%.
- **Model.** `examples/europe/europe.frugl` as committed, the grid program with 96
  hidden numbers and 12,000 steps, seeds 0 to 4.
- **Trees.** The best of eight settings: 255 leaves, L1, 1,200 rounds.
- On that year, as the mean over the countries: last week 7.26%, ridge 3.73%, trees
  3.50%, operators 4.48%, operators without their mean miss of 28 days 3.53%, the
  model 3.03% (seed 0).
- A fix on the way: `clean` in `grid.py` kept an hour of the day frozen for good if
  its first value was broken. It now counts for each hour. No row of the grid job
  changed.

### Result of the Europe job, opened once on 2026-12-27

261,832 hours of 30 countries, error in percent of the demand. The marks are for
the mean of the countries.

| | Mean of the countries | All power |
|---|---|---|
| Last week | 7.51 | 6.20 |
| Operators | 4.95 | 3.06 |
| Ridge | 4.02 | 3.00 |
| Operators less their mean miss of 28 days | 3.80 | 2.73 |
| Trees | 3.71 | 2.62 |
| `europe.frugl`, seeds 0 to 4 | 3.317, 3.318, 3.321, 3.321, 3.328 | 2.19 to 2.21 |

| Mark | Needed | Got |
|---|---|---|
| 1 | 10% below the trees, at most 3.337 | 10.2% to 10.5% below |
| 2 | at most the operators, 4.953 | 33% below |
| 3 | five of five seeds | five |
| 5 | no later value in an input | `examples/grid/test_grid.py europe` passes |

Notes after the opening:

- "Eight settings" of the trees was a slip in the text that was committed before the
  opening. There were five.
- The trees with three more seeds get 3.718, 3.725 and 3.731, so the seed above was
  their best.

The demand is again the value after later corrections and the hour of the operators'
forecasts is not known. The first mark holds by a thin margin. The model beats the operator in 24 of the 30
countries and the trees in 29. The operator is better in Spain, Portugal,
Czechia, Finland, Romania and Croatia.

## The snippet job, before its sealed half is opened

- **Job.** Name the language, one of 25, of 3 to 8 lines with 40 to 280
  characters. This is the protocol that the authors of
  [Code Language ID](https://huggingface.co/empiriolabsai/code-language-id) publish.
- **Rows.** Learn: files from 2022 or older under permissive licenses. Test: 3,125
  snippets, 125 for each language, from 807 repositories whose first commit is
  after 2026-07-01, under MIT, Apache or BSD licenses. The other half of the
  repositories, of other owners, is open for choices.
- **Error.** 100% less the share of right answers. Macro F1 is reported too.
- **Simple methods.** Logistic regression on n-grams of characters and pieces and
  the tools that people use without a large model.
- **Published method.** Code Language ID, INT8, created 2026-12-20, 307,549,465
  weights, 369 MB, Apache-2.0, run on the same snippets.
- **Marks.** Those above, in five of five seeds.

### STOP for the snippet job, before its sealed half was opened

On the open half of 2026 (3,125 snippets of other repositories):

| | Right |
|---|---|
| Logistic regression on n-grams, 3.1 million features for each language | 92.0% |
| A model in frugl, 1.6 million weights, 8,000 steps, seed 0 | 91.0% |
| Code Language ID, INT8, 369 MB | 89.7% |
| Two common tools without a large model | 66.9% and 51.4% |

The frugl model beats the published one but not the simple one, so mark 1 cannot
hold. The sealed half stays closed.
