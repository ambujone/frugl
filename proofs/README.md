# 126 of 143 rewrites, checked by machine

A compiler takes shortcuts with your model: it skips work that cannot count,
joins loops, moves values and writes the gradients. A machine checks 126 of the
143 rewrites listed here beyond single examples: 82 as a model in a solver, 10 on
every input and 34 by running the compiler's own code on numbers that nobody
knows, up to a size. Try the last:

```sh
cargo test -p frugl-train --test rewrites
```

That is part of the tests that run on every change. Where both sides end with
the same formula they give the same bits for every input of that shape. Each
rule also gets mistakes planted in the kernels or the graph and has to refuse
some. [One shortcut and its check](../docs/checked-shortcuts.md) shows how
that works.

The other two checks run when a proof or the code of one changes:

```sh
pip install z3-solver==5.5.0
cargo build --release
python3 proofs/prove.py
cargo test --release -p frugl-codegen-c -- --ignored every
```

Only `prove.py` needs Z3. frugl does not.

## What is checked

[rules.txt](rules.txt) lists the rewrites, each with its promise, its side condition,
its code and what shows it:

| Promise | Z3, all sizes | Every input tried | All shapes up to a size | Examples |
|---|---|---|---|---|
| The same bits | 35 | 8 | 18 | 10 |
| The gradient, in real numbers | 47 | | 7 | |
| Close, such as on NVIDIA or in fewer bits | | | 9 | 7 |

- **Z3, all sizes.** A proof is about a model of the rewrite in
  [prove.py](prove.py), written by hand from the code. For 36 of the gradients
  the script reads what `frugl grad` prints instead.
- **Every input tried.** One f32, or a code and a scale, decides the result, so
  a test runs them all.
- **All shapes up to a size.**
  [tests/rewrites](../crates/frugl-train/tests/rewrites/main.rs) runs the
  interpreter and the kernels on symbols. The shapes have axes of 1 to 3, most
  rules with random larger ones after them. Rules about whole steps run on a
  family of small models and most on random larger ones too. A NaN counts as any
  other NaN and the runs with a KV cache take every value as finite. A rule that
  promises only closeness is compared as formulas of real numbers, where rounding
  is nothing, at random points of a field of 2^61 - 1 numbers. So are the runs for
  CUDA of a whole step, whose sums round in another way.
- **Examples.** Tests compare numbers on chosen programs.

This is about the graphs and the kernels, not about the text of the C, CUDA or
Metal code that is written from them. [What frugl checks, tests and
trusts](../docs/trust.md) has the rest.

## When you change a rewrite

A new function in the scheduler, the planner, the gradients, the C code or the
other files that [the test](../crates/frugl-ir/tests/proofs.rs) lists fails
`every_rewrite_has_an_entry` until [rules.txt](rules.txt) names it. The job `proofs` warns when the code of a
proved rule changed. `cargo test -p frugl-ir --test proofs -- --ignored` shows
that too and needs no solver.

1. Name the new function in `rules.txt`: under its rule or under `no-rewrite`.
2. Check a new rule: write its proof in `prove.py`, with a `wrong` that plants a
   mistake in it, or add programs on which it acts to `tests/rewrites`. If the
   code of an old rule changed, read its proof again.
3. Run `python3 proofs/prove.py` and `cargo test -p frugl-train --test rewrites`.
4. Run `FRUGL_BLESS=1 cargo test -p frugl-ir --test proofs -- --ignored`, which
   writes `code.txt`.
