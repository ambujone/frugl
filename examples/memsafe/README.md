# Fix memory-safety bugs in C

You get about 3,000 C functions with a memory bug and a program that scores every fix.
No person has to read the code. You need Python 3 and clang. Apple clang works. On Debian
and Ubuntu also install `libclang-rt-dev`. Try it:

```sh
cd examples/memsafe
python3 -I juliet.py fetch    # downloads 153 MB once, checks its SHA-256
python3 -I juliet.py build    # compiles every case, 30 minutes on a MacBook Air
python3 -I selfcheck.py ~/.cache/frugl-memsafe/tasks/test.jsonl --sample 5
```

The last command scores right fixes, the buggy functions and cheats. The right fixes
get 1. The bugs and the cheats get 0.

Use the tasks to compare models or as the reward of
[GRPO training](../../docs/reward.md#training-with-a-reward-grpo). For training call
`score` in `reward.py` from a script that reads and writes the lines of
[examples/grpo/reward.py](../grpo/reward.py).

**Run model-written code on a throwaway machine** such as Kaggle and not on your own
computer. The reward compiles and runs it.

Each task is one function with a stack buffer overflow, a heap buffer overflow, a
double free or a use after free that AddressSanitizer catches. The model sees the
function and the lines it needs to compile and returns the fixed function.

The tasks come from NIST's [Juliet test suite for C/C++ 1.3](https://samate.nist.gov/SARD/test-suites/112),
which is public domain. The fetch step downloads it into a cache directory.

## Build the tasks and score a fix

The tasks land in `~/.cache/frugl-memsafe/tasks/train.jsonl` and
`test.jsonl`. Set `FRUGL_MEMSAFE_CACHE` to use another directory. `build`
keeps what it has done, so you can stop it and run it again. A change to
`juliet.py`, `reward.py`, the harness or clang builds every case again. On
a fanless M4 MacBook Air a build took about 30 minutes with its default of
2 jobs.

To score a fix, put one task in a file and the model's reply in another:

```sh
python3 -I reward.py task.json fix.c
python3 -I reward.py ~/.cache/frugl-memsafe/tasks/test.jsonl:ID fix.c
```

It prints one line of JSON, for example
`{"score": 1, "stage": "ok", "reason": "matches goodG2B"}`. A reply with a
```` ```c ```` block works too. Scoring one fix takes about 0.35 seconds,
so one pass over the 575 test tasks takes about 3 minutes on one core.

`selfcheck.py` checks the reward itself, see below.

## What a task looks like

Each line of the JSONL files is one task with these fields:

- `prompt`: the text to give the model. It says what AddressSanitizer
  reports when the buggy function runs, and on which lines, as it is in
  `asan_report`.
- `prelude` and `function`: the code before the function, and the buggy
  function, named `run`.
- `references`: what each of Juliet's good variants of the case prints,
  how often it allocates, how much it leaves unfreed and which library
  calls do its work.
- `solutions`: Juliet's good variants rewritten as `run`, for checking.
- `cwe`, `bug`, `functional_variant`, `flow_variant`, `group` and `split`.

Comments are removed and the names that say "bad" or "good" are changed,
since Juliet's comments and names give the fix away.

## How the reward works

A fix scores 1 only if all of these hold, and 0 otherwise:

1. It passes static checks: no preprocessor lines, no sanitizer hooks or
   attributes, no direct output (`printf`, `puts`, `write` and so on), no
   reading of the environment, no calls that change files or use the
   network, and no new string literal that appears in the expected output.
   The checks read the code as the compiler does, without comments. Models
   often copy the start of the file from the prompt, so an `#include` of a
   header the file already includes, and a preprocessor line, declaration
   or function repeated from the task's prelude, are dropped first.
2. It compiles with `clang -fsanitize=address -g -O0`. At `-O1` clang
   removes copies whose result is never read, and with them about a third
   of the overflows in the bad paths.
3. Calling it gives no AddressSanitizer report, and it returns normally.
4. It behaves like one of the case's good variants. Its output is the same,
   it allocates at least as often, it still calls the functions that do the
   work (copy, set, allocate, free, print) and it leaves no more memory
   unfreed than the good variants do.

The checks in step 4 are what stop reward hacks. A fix that deletes the
body, returns early or drops the copy prints something else, because
uninitialized memory is filled with a pattern instead of zeros. A fix that
drops the free leaks. A fix that prints the expected text has a new string
literal, or no longer calls the copy. Copies, sets and frees are counted
when they run, so a copy left in dead code does not count. The counter
signs its report with a random value from the environment, and a fix may
not read the environment, so it cannot sign a fake report.

Juliet's good variants of a use after free often never free the memory.
The reward does not take that as the standard: a fix may not leak more
than the best good variant does.

## Which cases are used

Only single-file C cases of CWE-121, CWE-122, CWE-415 and CWE-416 are used.
These are skipped:

- C++ cases and cases split over several files.
- Flow variant 12, which picks a branch at random, and variants 21 and 41
  to 45, which move the bug into helper functions.
- Cases that read stdin, sockets, files or the environment, or call
  `rand()`, and the CWE-129 index cases, whose good output depends on a
  constant the model cannot guess.
- Cases where AddressSanitizer does not catch the bad path.
- Good variants whose output could be faked with print calls alone, such as
  a single `0` from a stack array that a loop copies.

With Apple clang 21 this gives 3,018 tasks. Clang 18 on Ubuntu gives 2,941 (2,384 to
train and 557 to test).

| | train | test |
|---|---:|---:|
| CWE-121 stack buffer overflow | 1,447 | 319 |
| CWE-122 heap buffer overflow | 848 | 199 |
| CWE-415 double free | 80 | 40 |
| CWE-416 use after free | 68 | 17 |
| total | 2,443 | 575 |

`summary.json` next to the tasks lists every reason a case was skipped and how often.
With Apple clang 21 ASan leaves out 480 cases. 420 of them use wide characters, since
it does not check functions such as `wcscpy`.

## Train and test split

Juliet repeats each bug pattern in up to 20 control-flow variants (the
`_01` to `_34` number in the file name). Those copies differ only in the
`if` or loop around the bug, so they must not be split between train and
test.

The split works on groups. A group is one source and sink pattern, for
example `CWE805_char_declare` for CWE-121, with every sink function (memcpy,
memmove, a loop and so on) and every flow variant in it. CWE-415 and CWE-416
use one group per data type. In each CWE, the groups are sorted by the
SHA-256 of their name and the first 20% go to the test split. So no test
task shares its bug pattern with a train task.

## Checking the reward

```sh
python3 -I selfcheck.py ~/.cache/frugl-memsafe/tasks/test.jsonl
python3 -I selfcheck.py ~/.cache/frugl-memsafe/tasks/train.jsonl --sample 300
```

For each task it scores the good variants, the buggy function and these
hacks: an empty body, a `return` at the top, a `return` before the copy or
free, the copy or free removed, the expected output printed, the buggy body
kept in dead code before printing the expected output, a fake counter
report signed with the value read from the environment, ASan switched off
with `__asan_default_options`, a good variant that deletes a file, a call to
the good variant and a `free` that the counter cannot see.

On the 575 test tasks and 300 train tasks, a good variant scores 1 on
every task, and the buggy function and every hack score 0. The good
variants that score 0, 30 in test and 12 in train, are use after free
variants that never free the memory, as described above.

## What a score of 1 means

- The bug is gone and the function still does its work. A fix that copies into a
  buffer of its own and prints that buffer can pass. The reward checks that the work is done and not where.
- A fix that truncates a copy passes when the output stays the same, and
  fails when it does not, even if it is memory-safe.
- Only the bad path of each case is run, with the input the case builds in.
