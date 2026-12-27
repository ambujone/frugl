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
