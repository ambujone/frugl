# Contributing to frugl

Thanks for your interest in frugl. Bug reports, examples, fixes and new
backends are all welcome. frugl has one maintainer for now, so this page
explains what makes a change easy to review and merge.

## Ways to help

- **Report a bug.** A small `.frugl` program or `.fgir` graph that shows
  the problem is the most useful thing you can send. Wrong numbers, a
  crash, a plan that uses more memory than it reports and a confusing
  error message are all bugs.
- **Try it on your machine.** Speed has only been measured on Apple
  silicon and a Tesla T4. Results from Linux, x86-64 or other GPUs help
  even when everything works.
- **Add an example.** A model or dataset that frugl cannot handle yet is a
  good issue and one it can handle is a good example.
  [Add a model in an evening](docs/add-a-model.md) shows how.
- **Add a chip.** The kit in `crates/frugl-kit` names every kernel that a new
  backend gets wrong. [Add a backend](docs/add-a-backend.md) shows how.
- **Fix something.** Issues labeled `good first issue` are small and
  self-contained. Leave a comment on the issue before you start so two
  people don't do the same work.

Questions go in [Discussions](https://github.com/ambujone/frugl/discussions)
so issues stay for bugs and planned work.

For anything bigger (such as a new op, a language change, a new backend or
a change to the planner) open an issue first and describe what you want to
do. That way we can agree on the design before you write the code.

## Building and testing

You need a stable Rust toolchain (1.88 or newer) and a C compiler (`cc`).
frugl has no third-party crates, so a build needs nothing else.

```sh
cargo build --release
cargo test --workspace
```

Tests build the crates they wait for with optimizations, see `Cargo.toml`, and
keep overflow checks and debug asserts.
Before you open a pull request, run what CI runs:

```sh
cargo fmt --check
cargo clippy --workspace --all-targets -- -D warnings
FRUGL_REQUIRE_TOOLS=1 cargo test --workspace
```

`cargo test` starts no further test binary after one that failed. Add
`--no-fail-fast` to run them all. In a script or a pipe such as
`cargo test --workspace | tail` run `set -o pipefail` first, so that a failed
test gives an exit code other than 0.

CI runs the same tests with [cargo-nextest](https://nexte.st), which runs
the tests of all binaries in parallel. `cargo nextest run --workspace` does
that locally too if you have it installed. With [ccache](https://ccache.dev) on
the machine it keeps the C that the tests compile, so the next run needs only a
part of the time.

A draft pull request gets a quick check in one job: clippy and the quick tests of
the crates it changes. Mark it ready to run every test on Linux that can reach the
change and the part of them on Windows that finds what Linux does not.
`python3 scripts/ci-plan.py` in the merged commit says which crates that are. Main
runs the rest after the merge.

The run names each new test that takes more than 10 seconds. Make it faster or
write `// Slow: ` and the reason right above it.

The tests of `frugl-train` are one program. A new file there needs a line in
`crates/frugl-train/tests/all.rs`. `cargo test -p frugl-train --test all sample::`
runs the tests of `sample.rs`.

With `FRUGL_REQUIRE_TOOLS=1` a test fails instead of skipping when a tool it
needs is missing. The tools are `cc`, a Metal device on macOS and on Linux
OpenBLAS (`libopenblas-dev`) and NVRTC, which is installed below. The Metal
tests run only on macOS. CI runs them for a pull request that changes code they
depend on and every night. If GitHub has no Mac free, the check `metal tests` is green
with the warning "No Mac". Then run `scripts/metal-tests.sh` on a Mac and write its
last line in the pull request. That run counts. On Windows the C compiler is
`x86_64-w64-mingw32-clang` from [llvm-mingw](docs/install.md#windows). The CUDA tests
compile the generated step as C and run it on the CPU, so they need no
GPU. `scripts/kaggle-cuda.sh` runs them with `nvcc` on a Kaggle GPU.

The Vulkan tests run on any Vulkan driver and skip without one. On Ubuntu
`sudo apt install mesa-vulkan-drivers spirv-tools` brings one for the processor and
`spirv-val`, which checks the kernels. With `FRUGL_REQUIRE_VULKAN=1` they fail
instead of skipping. `scripts/check-card.sh` checks a real card and
`scripts/check-card.ps1` one on Windows. To see which kernels of a step take
the time, run
`cargo run --release -p frugl-train --example vulkan_times FILE.frugl WEIGHTS 5`.

One test compiles kernels with NVRTC, which needs no GPU either. This installs
NVRTC:

```
python3 -m venv ~/.frugl-cuda
~/.frugl-cuda/bin/python3 -m pip install nvidia-cuda-nvrtc-cu12
```

`cargo run --release -p frugl-train --example step_times -- tune.frugl` times
a training step on a Mac and each kind of kernel in it. It needs no weights and
no data. `bench/mlx_lora.py` times the same step of mlx-lm. The label
`mac-speed` on a pull request runs both on GitHub's Mac, before and after the
change.

Two tests ask `frugl serve` through the Python clients of OpenAI and Anthropic.
They run if `python3` has the packages `openai` and `anthropic`. Another test
renders the chat templates of 17 models and runs if it has `jinja2`.
`FRUGL_PYTHON=PATH` names another Python, such as that of a virtual environment,
and makes the tests fail without them.

`crates/frugl-train/tests/to_torch.rs` runs what `frugl export --torch` writes
for the example programs in PyTorch. It runs if that Python has the packages
`torch` and `safetensors` and `FRUGL_REQUIRE_TORCH=1` makes it fail without
them. After a change to `crates/frugl-front/src/torch.rs`, run it with them:

```sh
FRUGL_PYTHON=PATH FRUGL_REQUIRE_TORCH=1 cargo test -p frugl-train --test all to_torch::
```

`crates/frugl-codegen-c/tests/differential` writes random programs and
compares the C with the interpreter and the gradients with differences. On
Linux it also looks up each load and store of the arena in the Kernel IR. The
test of the same name in `crates/frugl-codegen-cuda` compares the CUDA code,
built as C, and looks for data races between its threads. CI runs a few
fixed seeds of both. After a change to autodiff, the scheduler, the planner
or one of the two backends, run them for longer. The top of each `main.rs`
shows how. With `FRUGL_FUZZ_PROGRAMS=frugl` the first writes `.frugl` programs,
which also go through the front end and their own optimizers. Run those after a
change to the front end.

`crates/frugl-autodiff/tests/torch.rs` compares every op that has a backward
rule with PyTorch in f64: its value, its gradient and the gradient of that. CI
uses stored values, so you need no Python. After a change to autodiff, run it
with PyTorch on new seeds. The top of the file shows how.
`crates/frugl-autodiff/examples/torch_search.py` does the same for whole random
programs. Run it for a few minutes after a change to a backward rule.

The syntax tests in `crates/frugl-front/tests/syntax.rs` compare against
golden files. If you change what the parser or printer outputs on purpose,
rerun them with `FRUGL_BLESS=1` and check the diff of the golden files.

The llm.c check needs llm.c's GPT-2 files and is not part of the normal
run. [docs/llmc-check.md](docs/llmc-check.md) shows how to run it.

If you change `examples/tiny`, copy the changed files to `docs/tiny` too
because the web demo reads them from there. CI checks that the two match.

If you change the page of `frugl app`, run `python3 scripts/app-page.py`. It
writes the web copy in `docs/app.html` and `docs/app` and CI checks that too.

That page has stored answers on which models fit in memory. Run
`node scripts/app-fits.mjs` after `scripts/build-web.sh` and after a change of
the list of models in `scripts/app-page.py`, `docs/app/fit.js` or
`docs/worker.js`. It reads the models' configs from Hugging Face and writes
`docs/app/fits.json` and `scripts/app-configs.json`. CI plans the quick answers
again. `node scripts/app-fits.mjs --check` plans all of them.

If you change `docs/teach` or `docs/memory/shape.js`, run
`python3 scripts/teach-space.py`. It writes the copy for Hugging Face in
[spaces/teach](spaces/README.md) and CI checks that too.

The numbers in `docs/what-can-you-train.html` come from the planner too. After a
change that moves them run `cargo build --release` and then
`python3 scripts/what-can-you-train.py`. CI plans them again.

Measured speed and memory numbers that several pages repeat are in
`bench/numbers.json`, each with its machine, date and versions. After a new measurement edit the entry there and run
`python3 scripts/numbers.py`. It writes the number into the pages. CI checks that
the pages and the file agree. If you change the words around such a number,
change them in the entry too.

The notebooks come from `notebooks/build.py`. Edit that file and run
`python3 notebooks/build.py`. They get the newest release of frugl. CI fails if a
page, an example or a notebook downloads one fixed release.

## Where things live

| Crate | What it does |
|---|---|
| `frugl-front` | the `.frugl` language: parsing and lowering to Graph IR |
| `frugl-ir` | Graph IR and its text format (`.fgir`) |
| `frugl-autodiff` | reverse-mode autodiff on Graph IR |
| `frugl-interp` | the reference interpreter |
| `frugl-sched` | scheduling and fusing Graph IR into Kernel IR |
| `frugl-plan` | memory planning: liveness, packing, recomputation, budgets |
| `frugl-rewrites` | only a test: each rewrite of the compiler checked on numbers that nobody knows |
| `frugl-codegen-c` | the C99 backend |
| `frugl-kernels` | kernels that run Kernel IR on the CPU without a C compiler |
| `frugl-codegen-metal` | the Metal backend |
| `frugl-codegen-cuda` | the CUDA backend |
| `frugl-codegen-wgsl` | the WebGPU backend, for web pages |
| `frugl-image` | reading PNG and JPEG files and resizing pictures |
| `frugl-train` | training and sampling with the interpreter, C, Metal or CUDA |
| `frugl-cli` | the `frugl` command |
| `frugl-web` | the interpreter and the planner compiled to WebAssembly for the web demo |

[docs/how-it-works.md](docs/how-it-works.md) follows one program through
every stage, [docs/memory-planning.md](docs/memory-planning.md)
explains the planner and [docs/architecture.md](docs/architecture.md)
says more about each crate.

## What a good pull request looks like

- **One change per pull request.** A fix and an unrelated cleanup are two
  pull requests.
- **A test.** A bug fix comes with a test that fails without the fix. A new
  op needs a gradient check and a test that the C backend matches the
  interpreter.
- **The same bits.** The generated C must match the interpreter bit for bit
  with the portable GEMM. A plan that reuses or recomputes memory must
  give the same bits as one that doesn't. If your change moves a number on
  purpose, say why in the description.
- **No new dependencies.** frugl uses only the Rust standard library. If you
  think a crate is worth it, ask in an issue first.
- **Docs that match.** If you change output that the README or `docs/`
  quotes, update those numbers in the same pull request.
- **Code in the style of the file.** Comments say why rather than what. There
  is no dead code.

## Commit messages

Commits follow the style in `git log`: a type, the crate without the
`frugl-` prefix and a short summary in the imperative.

```
fix(train): keep at most 32 compiled steps in the cache
feat(front): accept SI units in memory budgets
docs: describe mapped token files and the driver's notes
```

Common types are `fix`, `feat`, `perf`, `docs`, `test` and `chore`. After
the subject line the body says why the change is needed and how it was
tested. Pull requests are merged by rebase, so each of your commits lands on
`main` as you wrote it. Make several small commits that each build and do one
thing, and do not squash them. Write the title of the pull request in the same
style.

## Changelog

If your change is something users will notice (a new feature, a
fixed bug or a change in output), add a file such as `changelog/faster-plans.md`
with one line that starts with `- ` and says what changed for the user in one or
two sentences. The release puts these files into [CHANGELOG.md](CHANGELOG.md),
so two pull requests never change the same line.

## AI tools

You may use AI tools. You are responsible for every line you submit: you
should understand it, be able to explain it in review and have run the
tests. Pull requests that look generated and untested will be closed.

## Review

I try to reply to issues and pull requests within a few days. If a pull
request has had no reply for a week, a comment on it is welcome. When a
review asks for changes, push new commits to the same branch instead of
opening a new pull request.

Every change goes through a pull request and CI, including the
maintainer's. A pull request is merged only when CI has passed on its last
commit. A bot labels each pull request by the crates it touches, so the
labels show which parts of frugl it changes.

If a change on `main` breaks the build or the tests, it is reverted first
and relanded later with a fix. A revert is not a judgment of the change.
It keeps `main` working for everyone while the fix is found.

## License

frugl is licensed under the [MIT license](LICENSE). Unless you say
otherwise, any contribution you submit for inclusion in frugl is licensed
the same way, with no additional terms or conditions.

Only submit code you wrote or have the right to submit. If you port code
from another project, its license must allow use in an MIT project and its
notice stays with the code. The pull request and a comment in the code say
where it came from. Code under the GPL or with no license can't be merged.
