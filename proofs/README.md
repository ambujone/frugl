# 82 of 126 rewrites, checked by machine

A compiler takes shortcuts with your model: it skips work that cannot count,
joins loops, moves values and writes the gradients. 82 of 126 rewrites are
checked by machine, on models written by hand, 47 of them in real numbers and
not in floats. Try it:

```sh
pip install z3-solver==5.5.0
cargo build --release
python3 proofs/prove.py
```

That takes a few seconds and prints what was proved and which planted mistakes
were refused. The numbers that one f32 decides take two minutes on 4 cores:

```sh
cargo test --release -p frugl-codegen-c -- --ignored every
```

Only these commands need Z3. frugl does not.

## What is proved

[rules.txt](rules.txt) lists the rewrites, each with its promise, its side condition,
its code and what shows it:

| Promise | Proved by Z3 | Every input tried | Open |
|---|---|---|---|
| The same bits | 35 | 7 | 21 |
| The gradient, in real numbers | 47 | | 7 |
| Close, such as on NVIDIA or in fewer bits | | | 9 |

A proof is about a model of the rewrite in [prove.py](prove.py), written by
hand from the code. For 36 of the gradients the script reads what `frugl grad`
prints instead. The open rules have tests of examples. For some of them both
sides are one formula, where a solver would show nothing.
[What frugl checks, tests and trusts](../docs/trust.md) has the rest.

## When you change a rewrite

The job `proofs` names the rules whose code changed and the functions that are
new in the scheduler, the planner, the gradients or the loops of the C code. It
only warns. `cargo test -p frugl-ir --test proofs -- --ignored` shows the same
and needs no solver.

1. Name the new function in `rules.txt`: under its rule or under `no-rewrite`.
2. Write the proof of a new rule in `prove.py`, with a `wrong` that plants a
   mistake in it. If the code of an old rule changed, read its proof again.
3. Run `python3 proofs/prove.py`.
4. Run `FRUGL_BLESS=1 cargo test -p frugl-ir --test proofs -- --ignored`, which
   writes `code.txt`.
