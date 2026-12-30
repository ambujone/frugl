# Tomorrow's power demand in Europe

**This 234 KB model forecasts tomorrow's power demand of 30 European countries with 28% less error
than the grid operators themselves: 2.2% against 3.1%.** That holds for the year from October 2025
to September 2026, which it never saw. You train it yourself on a CPU or
[make tomorrow colder in your browser](https://ambujone.github.io/frugl/grid.html).

Know the limits before you quote it:

- The operators are better in 6 of the 30 countries: Spain, Portugal, Czechia, Finland, Romania and
  Croatia. With their mean miss of the last 28 days taken off they get 2.7% overall.
- The lead over boosted trees is thin. As the mean of the countries the model is 10.2% to 10.5% better
  and the mark was 10%.
- The test reads the demand as it stands today, after corrections. In the morning itself some of it may
  have been missing or different.
- The data does not say at what hour each operator made its forecast, so it may have known less or more.

![Error of last week's value 6.2%, of the operators' own forecast 3.1%, of the operators with their usual miss taken off 2.7%, of boosted trees 2.6% and of this model 2.2%](europe.svg)

On Ubuntu and Debian [prepare `pip`](../../docs/train-on-numbers.md#your-own-columns) once.

```sh
pip install numpy safetensors
python3 examples/europe/europe.py fetch                                                # the data
frugl train examples/europe/europe.frugl --save examples/europe/europe.safetensors     # the training
python3 examples/europe/europe.py tomorrow                                             # the next day as forecast.csv
```

`python3 examples/europe/europe.py score` prints the error of the test year for each country, next
to the operator's own forecast.

## Your own place

It takes every place whose standard time is between UTC-6 and UTC+3: Europe, nearly all of Africa
and much of the Americas. The error was measured only in Europe. Give a table of your
demand and a table of your places:

```sh
python3 examples/europe/europe.py fetch mine.csv places.csv
```

`mine.csv` has a row for each hour. The time is the end of the hour in UTC.

```csv
time,name,demand
2024-06-01T08:00,nairobi,1410
```

`places.csv` has the hours from UTC to your standard time and a few points near the people who use
the power, as latitude/longitude.

```csv
name,hours,points
nairobi,3,-1.29/36.82 -4.04/39.67
```

Then train and ask for tomorrow with the same two commands as above.

## The result

Error in percent of the demand, over 261,832 hours. All rows are for the same hours. The first
column counts all power and the second is the mean of the 30 countries.

| | All power | Mean of the countries |
|---|---|---|
| the same hour of last week | 6.20% | 7.51% |
| the operators' own forecast | 3.06% | 4.95% |
| a linear model for each country and hour | 3.00% | 4.02% |
| the operators, with their mean miss of the last 28 days taken off | 2.73% | 3.80% |
| boosted trees (LightGBM) with the same inputs | 2.62% | 3.71% |
| **this model, five trainings** | **2.19% to 2.21%** | **3.32% to 3.33%** |

It beats the operator's own forecast in 24 of the 30 countries, in each of five trainings.

Each forecast is made at 8:00 in the morning of the day before. It reads the demand up to 5:00 and
the weather forecast that was public then. `python3 examples/grid/test_grid.py europe` changes every
later value and checks that no forecast moves. The marks were
[written down before the first measurement](../../bench/specialists/MARKS.md) and the test year was
opened once.

## How it works

[europe.frugl](europe.frugl) is the whole model, the same one as [for the United States](../grid) in
other sizes. One part learns what weather, hour and calendar explain. The second part looks back at
the last five weeks and carries over what was left on days like this one. The last part corrects the
day with the newest hours.

The demand and the operators' forecasts are from [Energy-Charts](https://energy-charts.info) of
Fraunhofer ISE under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), with data of ENTSO-E.
The weather forecast is the [GFS](https://registry.opendata.aws/noaa-gfs-bdp-pds/) of NOAA, free for
any use.
