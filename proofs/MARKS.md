# Marks of the proof experiment

Written on 2026-12-26 at f54d5b5f, before the first rule was proved or refuted.
They do not change afterwards. A missed mark ends the bet.

A rule is settled when the solver proves it for every size and every number, or
when a concrete input refutes it. A check of samples or of a few sizes settles
nothing. A rule that the solver answers with `unknown` or a timeout counts as
not settled. A rule that promises only closeness in real numbers is proved over
the reals and is counted apart from those that promise the same bits.

| Mark | Needed |
|---|---|
| Kill test | the list of rewrites and 10 of them settled in the first hours |
| GO | at least 30 rules or 70% of the list settled for all sizes |
| GO, and also | the whole check runs in under 10 minutes in CI |
| STOP | fewer than 10 settled for all sizes after two tools |
| The checker | 5 planted wrong rules and all 5 are refused |

First tool: Z3 with IEEE floats, integers and uninterpreted functions, where a
size is a free variable and a loop is an induction. Second tool: all 2^16 or
2^32 inputs where one input decides.

## The second round

Written on 2026-12-27 at cdea77f9, before the first of the 37 open rules was
proved, tried or refuted. These marks do not change afterwards either.

A rule is settled when Z3 proves its model for every size and number, when a
test tries every input that decides it, when it holds for all shapes up to a
size that the rule names and random tests cover the rest, or when a concrete
input refutes it and the code is fixed. The three kinds are counted apart. A
formula that is the same on both sides settles nothing.

| Mark | Needed |
|---|---|
| Kill test | 5 of the 37 open rules settled before anything else is built |
| Settled | at least 20 of the 37 open rules settled or fixed |
| The list | every rewrite on main has an entry |
| The guard | a normal test fails when a function is new and has no entry |
| The time | the whole check runs in under 5 minutes in the tests that exist |
| The checker | each new proof refuses a planted mistake |

A missed mark ends the claim. What is useful still lands.
