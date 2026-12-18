What this changes and why. Link the issue if there is one (`Fixes #123`).
The title becomes the commit on `main`, so write it like
`fix(train): keep at most 32 compiled steps in the cache`.

How it was tested:

- [ ] `cargo fmt --check` and `cargo clippy --workspace --all-targets -- -D warnings`
- [ ] `FRUGL_REQUIRE_TOOLS=1 cargo test --workspace`
- [ ] New or changed behavior has a test
- [ ] Numbers quoted in the README or `docs/` still match
- [ ] A user-visible change has a line under Unreleased in `CHANGELOG.md`
- [ ] Any code taken from another project is under a license that allows use
  in an MIT project, keeps its notice and says where it came from

By opening this pull request you agree that your contribution is licensed
under the MIT license, as described in [CONTRIBUTING.md](https://github.com/ambujone/frugl/blob/main/CONTRIBUTING.md#license).
