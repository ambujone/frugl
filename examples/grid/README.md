# Tomorrow's power demand

**Forecast tomorrow's power demand of the 20 largest US grid operators with a 124 KB model that misses
by 2.3%.** The operators' own forecasts miss by 4.3%, or by 2.5% once their usual miss is taken off.
That holds for the year from December 2025 to November 2026, which the model never saw. You train it
yourself on a CPU or [make tomorrow hotter in your browser](https://ambujone.github.io/frugl/grid.html).

Know the limits before you quote it:

- Some operators forecast something else than the demand that EIA counts. With their mean miss of the
  last 28 days taken off they get 2.5%. For the sum of all 20 they are then better than this model:
  0.90% against 0.91% to 0.93%.
- The test reads the demand as EIA has it today, after corrections. In the morning itself some of it
  may have been missing or different.
- EIA does not say at what hour each operator made its forecast, so it may have known less or more.

![Error of last week's value 9.1%, of the operators' own forecast 4.3%, of the operators with their usual miss taken off 2.5%, of boosted trees 2.7% and of this model 2.3%](grid.svg)

On Ubuntu and Debian [prepare `pip`](../../docs/train-on-numbers.md#your-own-columns) once.

```sh
pip install numpy safetensors
python3 examples/grid/grid.py fetch                                              # the data
frugl train examples/grid/grid.frugl --save examples/grid/grid.safetensors       # the training
python3 examples/grid/grid.py tomorrow                                           # the next day as forecast.csv
```

`python3 examples/grid/grid.py score` prints the error of the test year for each operator, next to
the operator's own forecast.

## Your own meters

Give a table of your demand and a table of your places:

```sh
python3 examples/grid/grid.py fetch mine.csv places.csv
```

`mine.csv` has a row for each hour. The time is the end of the hour in UTC.

```csv
time,name,demand
2024-06-01T08:00,north,3054
```

`places.csv` has the hours from UTC to your standard time and the weather stations near you. NOAA
has a [list of the stations](https://www.weather.gov/mdl/nbm_text) in the United States.

```csv
name,hours,stations
north,-7,KPHX KTUS
```

Then train and ask for tomorrow with the same two commands as above.

## The result

Error in percent of the demand, over 173,676 hours. All rows are for the same hours.

| | Error |
|---|---|
| the same hour of last week | 9.15% |
| the operators' own forecast | 4.27% |
| a linear model for each operator and hour | 3.12% |
| boosted trees (LightGBM) with the same inputs | 2.66% |
| the operators, with their mean miss of the last 28 days taken off | 2.52% |
| **this model, five trainings** | **2.25% to 2.27%** |

It beats the operator's own forecast for 16 of the 20, in each of five trainings. The forecast of PJM
counts one hour later than it is filed, because that is where it fits in every year.

Each forecast is made at 7:00 in the morning of the day before. It reads the demand up to 5:00 and
the weather forecast that was public then. `python3 examples/grid/test_grid.py grid` changes every later
value and checks that no forecast moves. The marks were
[written down before the first measurement](../../bench/specialists/MARKS.md) and the test year was
opened once.

For places outside the United States, take [examples/europe](../europe).

## How it works

[grid.frugl](grid.frugl) is the whole model. One part learns what weather, hour and calendar explain.
The second part looks back at the last five weeks and carries over what was left on days like this
one. The last part corrects the day with the newest hours.

The demand is from the [US Energy Information Administration](https://www.eia.gov/electricity/gridmonitor/)
and the weather forecast is the [National Blend of Models](https://registry.opendata.aws/noaa-nbm/) of
NOAA. Both are free for any use.
