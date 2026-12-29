# Shorter quantum circuits from a model that you train

**You get CNOT circuits with 22% fewer gates than Steiner-Gauss of PyZX on a line of 8 qubits.** Your
own model of 1.9 MB guides the search. Against the best of four other methods for each matrix, with
the same time to solve, you save 7% and get a shorter circuit on 86 to 96 of 100 random matrices.
You train it on one processor core and every circuit is checked before you get it.

```sh
git clone --depth 1 https://github.com/ambujone/frugl && cd frugl
cargo install --path crates/frugl-cli     # until a release after 0.5.15 is out
pip install numpy safetensors
python3 examples/circuits/circuits.py data    # 1 GB of training rows
frugl train examples/circuits/circuits.frugl --threads 1 --save examples/circuits/circuits.ck    # about an hour
python3 examples/circuits/circuits.py solve 10011100 01101100 11010111 10100001 01010110 10100101 00001100 00000010
```

```
40 CNOT gates, in the order they run (control -> target):
3->2 2->1 3->2 7->6 5->4 1->2 4->5 1->0 2->1 6->7 6->5 7->6 4->3 3->2 2->1 1->0 0->1 1->2 2->3 4->3 5->4 6->5 4->5 7->6 5->6 4->5 3->4 4->3 2->3 1->2 0->1 5->4 4->5 6->5 7->6 2->3 1->2 3->4 3->2 4->3
```

Steiner-Gauss of PyZX needs 48 gates for this matrix. Your training can give a circuit of
another length. You need Python 3, a C compiler and [Rust](https://rustup.rs) and no graphics card.
With a release after 0.5.15 you [install frugl](../../docs/guide.md#install) without Rust.

| 100 random matrices, never seen in training | CNOT gates on average |
|---|---|
| Steiner-Gauss of PyZX | 64.9 |
| Best of four other methods for each matrix, same solve time as the model | 54.6 |
| This model, 3 trainings with seeds 0, 1 and 2 | 50.8, 49.4, 50.0 |

<sub>The four other methods are Steiner-Gauss, its best result over 8 variants of the matrix and many
random starts, and two beam searches with the same table of endings as the model. One of them uses a
score written by hand and the other uses Steiner-Gauss as the score. The three searches were written
for this test and had 9.6 core-seconds a matrix, the time of the model search. The hour of training
is not counted. The training with seed 2 stopped at step 99,502 of 100,000. IBM's AI synthesis pass,
AlphaCNOT and exact SAT synthesis are not in this comparison. The method comes from FrugalCube
([arXiv 2612.07292](https://arxiv.org/abs/2612.07292)): a model trained on random walks guides a beam
search.</sub>

## What it solves

A circuit of CNOT gates turns 8 bits into 8 new bits, each the XOR of some of the old ones. A matrix
of 0 and 1 says which. On many chips the qubits sit in a row and a gate joins only two neighbours.
Every gate adds noise, so a short circuit for a matrix is worth having. There are 5.3 x 10^18
invertible 8x8 matrices, too many to search them all for the shortest circuit.

## How it works

`circuits.py data` makes 85,334 random walks of 300 gates from the identity and writes every state
they pass: 25.6 million rows. The model learns from each row the last gate of the walk and how many
gates it made. The data needs no circuits from another solver.

`circuits.py solve` searches back from your matrix to the identity. At each depth the model scores
the 1,024 states of the search and the 14 gates of each, and the search keeps the 1,024 best new
states. A table of all 19,562 states within 5 gates of the identity finishes the circuit exactly.
The circuit is simulated on each of the 8 input bits before it is printed.

## Test it

```sh
pip install pyzx
python3 examples/circuits/circuits.py test 100
```

```
100 random matrices: 48.7 CNOT gates on average, each circuit checked
Steiner-Gauss of PyZX: 63.6 on average, ours shorter on 100 of 100
```

These are 100 other matrices than in the table. This output and the circuit at the top come from a fourth
training with the commands of this page. `test 20` is done sooner.

## Make it your own

- 8 qubits joined in another way: change `MOVES` in `circuits.py` and set `E` in `circuits.frugl` to
  the number of gates. Then make the data and train again.
- A wider search can find shorter circuits: `WIDTH` in `circuits.py`.
