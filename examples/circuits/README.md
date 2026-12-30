# Shorter quantum circuits from a model that you train

**On four of IBM's 8-qubit layouts, 8qJ, 8qT2, 8qF and 8qT1, you get CNOT circuits with 4 to 5% fewer
gates than IBM's AI synthesis at its best of 10,000 rollouts, in less time on one processor core.**
A model that you train yourself on one core in under an hour, from the 44 lines of `circuits.frugl`,
guides the search. Every circuit is checked before you get it.

| 200 matrices of each layout, mean CNOTs (seconds per matrix, one core) | 8qJ | 8qT2 | 8qF | 8qT1 |
|---|---|---|---|---|
| IBM's AI synthesis, best of 10,000 rollouts | 38.88 (11.1) | 39.49 (10.0) | 43.12 (11.6) | 45.40 (12.3) |
| This model and its search | 37.25 (5.4) | 37.94 (5.5) | 40.89 (6.3) | 42.98 (6.5) |
| Shorter / equal / longer than IBM | 149 / 39 / 12 | 145 / 42 / 13 | 165 / 30 / 5 | 176 / 18 / 6 |

On Ubuntu and Debian [prepare `pip`](../../docs/train-on-numbers.md#your-own-columns) once.

```sh
git clone --depth 1 https://github.com/ambujone/frugl && cd frugl
pip install -U frugl numpy safetensors
python3 examples/circuits/circuits.py 8qJ data      # 1 GB of training rows
frugl train examples/circuits/8qJ.frugl --threads 1 --save examples/circuits/8qJ.ck    # under an hour
python3 examples/circuits/circuits.py 8qJ solve 00101111 11000010 11001000 01000000 10011010 10100010 11101100 10100101
```

```
38 CNOT gates, in the order they run (control -> target):
6->7 4->6 6->4 2->3 3->4 3->2 4->3 5->4 2->0 3->2 7->6 6->4 4->3 6->4 2->0 0->2 3->2 7->6 2->3 3->4 4->5 4->6 6->4 2->0 4->6 0->2 2->1 1->2 6->7 3->4 2->3 3->4 4->6 3->4 4->3 3->2 2->3 1->2
```

IBM's AI synthesis needs 39 gates for this matrix with 10,000 rollouts. Pick your chip with the first
word: `line8`, `8qJ`, `8qT2`, `8qF` or `8qT1`. You need Python 3, a C compiler and
[frugl](../../docs/install.md#install) 0.5.16 or newer and no graphics card.

<sub>The 200 matrices of each layout are the test matrices that FrugalCube published. IBM's numbers
come from its local models for linear functions (qiskit-ibm-transpiler 0.18.0), run here with
`ibm.py`. The search tries the matrix, its inverse, its transpose and the transpose of its inverse
and keeps the shortest circuit. Times are for 200 matrices solved together. Solved one at a time, the
first 10 matrices of each layout took 8.5 to 10.7 seconds each against 10.6 to 15.6 for IBM. The
method comes from FrugalCube ([arXiv 2612.07292](https://arxiv.org/abs/2612.07292)): a model trained
on random walks guides a beam search.</sub>

## On a line of 8 qubits

```sh
python3 examples/circuits/circuits.py data
frugl train examples/circuits/circuits.frugl --threads 1 --save examples/circuits/circuits.ck
python3 examples/circuits/circuits.py solve 10011100 01101100 11010111 10100001 01010110 10100101 00001100 00000010
```

```
40 CNOT gates, in the order they run (control -> target):
3->2 2->1 3->2 7->6 5->4 1->2 4->5 1->0 2->1 6->7 6->5 7->6 4->3 3->2 2->1 1->0 0->1 1->2 2->3 4->3 5->4 6->5 4->5 7->6 5->6 4->5 3->4 4->3 2->3 1->2 0->1 5->4 4->5 6->5 7->6 2->3 1->2 3->4 3->2 4->3
```

Steiner-Gauss of PyZX needs 48 gates for this matrix. Your training can give a circuit of
another length.

| 100 random matrices, never seen in training | CNOT gates on average |
|---|---|
| Steiner-Gauss of PyZX | 64.9 |
| Best of four other methods for each matrix, same solve time as the model | 54.6 |
| This model, 3 trainings with seeds 0, 1 and 2 | 50.8, 49.4, 50.0 |
| IBM's AI synthesis for this line (8qL), best of 10,000 rollouts | 50.4 |
| This model with the search of IBM's layouts, 7.3 seconds a matrix | 47.8, 47.4, 47.5 |

<sub>The four other methods are Steiner-Gauss, its best result over 8 variants of the matrix and many
random starts, and two beam searches with the same table of endings as the model. One of them uses a
score written by hand and the other uses Steiner-Gauss as the score. The three searches were written
for this test and had 9.6 core-seconds a matrix, the time of the model search. The hour of training
is not counted. The training with seed 2 stopped at step 99,502 of 100,000.</sub>

## What it solves

A circuit of CNOT gates turns 8 bits into 8 new bits, each the XOR of some of the old ones. A matrix
of 0 and 1 says which. On many chips the qubits sit in a row and a gate joins only two neighbours.
Every gate adds noise, so a short circuit for a matrix is worth having. There are 5.3 x 10^18
invertible 8x8 matrices, too many to search them all for the shortest circuit.

## How it works

`circuits.py data` makes 85,334 random walks of 300 gates from the identity and writes every state
they pass: 25.6 million rows. The model learns from each row the last gate of the walk and how many
gates it made. The data needs no circuits from another solver.

`circuits.py solve` searches back from your matrix to the identity. On the line, at each depth the
model scores the 1,024 states of the search and the 14 gates of each, and the search keeps the 1,024
best new states. On the four IBM layouts it keeps 2,048 for each of the four forms of the matrix. A table of all states
within 5 gates of the identity finishes the circuit exactly. It has 19,562 states for the line and
22,868 to 26,898 for IBM's layouts.
The circuit is simulated on each of the 8 input bits before it is printed.

## Test it

```sh
pip install pyzx
python3 examples/circuits/circuits.py test 100
python3 examples/circuits/circuits.py 8qJ test 100
python3 examples/circuits/test_circuits.py    # the layouts, the four forms and the check, no training needed
```

```
100 random matrices on line8: 48.7 CNOT gates on average, each circuit checked
Steiner-Gauss of PyZX: 63.6 on average, ours shorter on 100 of 100
```

These are 100 other matrices than in the table. This output and the circuit of the line come from a
fourth training with the commands of this page. `test 20` is done sooner. To run IBM's AI synthesis on
the same 200 matrices: `pip install qiskit==2.1.2 qiskit-ibm-transpiler==0.18.0 qiskit-gym==0.4.2 requests`
and `python3 examples/circuits/ibm.py 8qJ`.

## Make it your own

- Your own chip: add its qubits and connected pairs to `LAYOUTS` in `circuits.py`. Then make the data
  and train again.
- A wider search can find shorter circuits: `WIDTH` in `use()` of `circuits.py`.
