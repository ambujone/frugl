//! `import frugl`: a PyTorch model trains in frugl as it does in PyTorch.
//!
//! The test needs a Python with `torch`: `python3` or the one that
//! `FRUGL_PYTHON` names. Without it it passes with a note, or fails if
//! `FRUGL_REQUIRE_TORCH` is set.

use std::path::Path;
use std::process::Command;

fn python(cases: &str) {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let python = std::env::var_os("FRUGL_PYTHON").unwrap_or("python3".into());
    let has = Command::new(&python).args(["-c", "import torch"]).output();
    if !has.is_ok_and(|o| o.status.success()) {
        let required = std::env::var_os("FRUGL_REQUIRE_TORCH").is_some();
        assert!(!required, "{} has no torch", python.to_string_lossy());
        eprintln!("skipped: no Python with torch");
        return;
    }
    let out = Command::new(&python)
        .arg(root.join("tests/pytorch.py"))
        .arg(cases)
        .env("PYTHONPATH", root.join("../../python"))
        .env("FRUGL", env!("CARGO_BIN_EXE_frugl"))
        .output()
        .unwrap();
    let text = String::from_utf8_lossy(&out.stdout) + String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "{text}");
}

/// The value and the gradients of each kind of operation.
#[test]
fn operations_give_the_numbers_of_pytorch() {
    python("operations");
}

/// What a script does around the model: an optimizer, several batches for a
/// step, a budget, a change in place and an operation that frugl lacks.
#[test]
fn a_script_trains_as_in_pytorch_or_says_why_not() {
    python("script");
}

/// What the promise counts: the optimizer, the loss outside of the model and a
/// buffer that the model changes.
#[test]
fn the_promise_counts_what_the_step_takes() {
    python("promises");
}

/// Where the command is and which PyTorch it needs.
#[test]
fn a_fresh_install_finds_its_command() {
    python("install");
}
