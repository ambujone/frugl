A purchase needs several approvals, and some wait for others. `office/steps.py` reads the rules from text, one step on each line: `order: budget, legal` says that `order` comes after `budget` and `legal`.

Write in `office/order.py`:

- `rounds(rules)`: a list of lists. The first has all steps that wait for nothing, the next those that only wait for steps in the rounds before, and so on. The steps of a round are in the order of the alphabet.
- If steps wait for each other in a circle, raise `Circle` (a `ValueError`). Its attribute `steps` has the steps of one circle in the order in which each waits for the next, starts with the one that comes first in the alphabet and has each step once.
- `blocked_by(rules, step)`: the set of all steps that have to be done before `step`, directly or not. An unknown step raises `KeyError`.

`parse` has a bug too: a step that only stands on the right of a colon is missing from the rules. It should be there and wait for nothing.
