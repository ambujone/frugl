# The errors of a real quantum computer

**Train an AI that catches more errors of Google's quantum computer than the usual decoder: 2.89%
wrong per round against 4.36%.** It learns from Google's own published measurements. The
smaller code needs no network. There frugl learns the error rates of the chip: 2.88% against 4.01%.

![One run of the chip: a light for each sensor that saw something change, round after round](../../docs/quantum.jpg)

On Ubuntu and Debian [prepare `pip`](../../docs/train-on-numbers.md#your-own-columns) once.

```sh
brew install ambujone/tap/frugl
git clone --depth 1 https://github.com/ambujone/frugl && cd frugl
pip install numpy safetensors
python3 examples/quantum-errors/quantum.py fetch      # Google's measurements, 315 MB
python3 examples/quantum-errors/quantum.py train 3    # the smaller code, on a CPU
python3 examples/quantum-errors/quantum.py score 3    # against four other decoders
```

`train 3` runs eight trainings. The first took 48 seconds on a MacBook Air, with its answers for the test.

No Homebrew? [Install frugl](../../docs/install.md#install) on Linux or Windows.

[Guess against it in your browser](https://ambujone.github.io/frugl/quantum.html): the lights are real
measurements.

[Download the trained decoders](https://huggingface.co/ambuj1/quantum-error-decoder) of the larger code and run them without training.

## What it does

A quantum computer makes many small errors, so it checks itself all the time. A second program, the
decoder, reads those checks and says if the stored bit is still right. The better the decoder, the
longer the computer keeps its data.

## The result

Error per round in percent, on real runs that no training saw. All rows are for the same runs. Lower
is better.

| | 17 qubits (distance 3) | 49 qubits (distance 5) |
|---|---|---|
| Matching (PyMatching), the usual baseline | 4.01 | 4.36 |
| Correlated matching | 3.49 | 3.59 |
| Belief matching | 3.12 | 3.04 |
| Google's tensor network | 3.03 | 2.91 |
| **frugl** | **2.88** | **2.89** |

That is on 2,400,000 test runs of the smaller code and 600,000 of the larger one. The 95% range of the
difference to matching is 1.11 to 1.15 points and 1.42 to 1.51 points. On the larger code frugl is
level with Google's tensor network. The answers of the other four came with the data.

For the smaller code [dMLE](https://arxiv.org/abs/2602.19722) learned the error rates from the same data
before and decodes exactly too. It reports 2.904% with an unweighted fit, where frugl gives 2.892% on its test
half. The two are level.

## Train the larger code

```sh
python3 examples/quantum-errors/quantum.py train 5
python3 examples/quantum-errors/quantum.py score 5
```

Options after the 5 go to `frugl train`. A training that was cut off goes on from its last save when
you give the same command again.

## How it works

- [rates.frugl](rates.frugl) is for the smaller code. It sums exactly over all ways to combine
  errors and learns about 330 numbers: how often each kind of error happens on this chip and how that
  changes while a run goes on.
- [decoder.frugl](decoder.frugl) is for the larger one. A network looks at seven rounds at a time and
  says how likely each kind of error is at that moment. Then the same kind of sum gives the answer.
- [errors.frugl](errors.frugl) is the first lesson of that network: which errors happened in
  simulated runs.
- [quantum.py](quantum.py) reads Google's files, starts the trainings and counts the errors.

Runs with an even number train and runs with an odd number are the test. The noise model that the
training starts from is Google's own and knows only the even runs.

## The data

The measurements and the answers of the other decoders are from Google Quantum AI, [Data for
"Suppressing quantum errors by scaling a surface code logical
qubit"](https://doi.org/10.5281/zenodo.6804040), under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
The [paper](https://doi.org/10.1038/s41586-022-05434-1) describes the chip. The error per round is a
line through log(1 - 2 E) for 3 to 25 rounds, as there. frugl is not a Google project.
