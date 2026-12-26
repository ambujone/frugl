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
