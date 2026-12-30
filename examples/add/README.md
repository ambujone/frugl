# An AI that adds, small enough to see every number

**It gets all 1,000,000 sums of two numbers from 0 to 999 right and has only 1,746 weights.** It
practiced on 180,947 of these sums. You teach it on your own computer with a program of
56 lines and can then change any number in it. A MacBook Air with an M4 took 16 seconds for the training.
[Try it in your browser first](https://ambujone.github.io/frugl/one-number/).

```sh
git clone https://github.com/ambujone/frugl && cd frugl/examples/add
python3 add.py
frugl train add.frugl --seed 20 --portable-gemm --save add.ck
python3 add.py 347 586
```

The last command asks it a sum. `python3 add.py score` asks it 1,000 sums that are not in the training
data. You need [frugl](https://github.com/ambujone/frugl/blob/main/docs/install.md#install) and Python and
no Python package.

## How it adds

It writes a sum as you do on paper: the ones first, then the small carry, then the tens. It reads what
it wrote before it writes the next sign. The [program](add.frugl) is a transformer with one layer, two heads
and 16 neurons. Almost every number costs a little in the training, so the AI keeps only those that it needs.

Each `--seed` gives another AI. The commands above gave the one with these results on Linux with an
x86 processor and on a Mac with an M4, bit for bit the same. `--portable-gemm` makes the result independent of the
math library that you have.

## Change a number

Say in `add.frugl` where the trained numbers are, with `model     Adder from "add.ck";` in the `train`
block. Then build it for the web and write into `model.params`:

```sh
frugl build add.frugl --target web -o web
```

```js
import { create } from "./web/add.js";
const model = await create();
model.params.sign[2 * 16 + 14] = 1.4;   // now it takes every 2 for a 3
```

The [guide](https://github.com/ambujone/frugl/blob/main/docs/guide.md) shows how a page asks a model.
