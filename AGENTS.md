# Notes for coding agents

Follow [CONTRIBUTING.md](CONTRIBUTING.md). The rules that matter most:

- The generated C must match the interpreter bit for bit with the portable
  GEMM. If a change moves a number on purpose, say why.
- No new crates. frugl uses only the Rust standard library.
- Don't reinvent the wheel. Look up how others solved a problem before you
  write new code, use the method that works and link to it.
- Before you finish, run `cargo fmt --check`,
  `cargo clippy --workspace --all-targets -- -D warnings` and
  `FRUGL_REQUIRE_TOOLS=1 cargo test --workspace`.
- A user-visible change adds a line under Unreleased in `CHANGELOG.md`.
- Don't copy code from other projects unless its license allows use in an
  MIT project. Keep its notice and say where it came from.

The person who opens the pull request is responsible for every line in it.
