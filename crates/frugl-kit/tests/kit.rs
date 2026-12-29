//! Runs the kit on a chip that is right and on one that is not.

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

/// The compiler and the chip of `src/bin/host.rs`.
const HOST: &str = env!("CARGO_BIN_EXE_host");

/// The kit on a backend and a chip, in a new folder.
fn on(name: &str, backend: &Path, chip: &Path, args: &[&str], wrong: &str) -> Output {
    let dir = folder(name);
    let mut kit = Command::new(env!("CARGO_BIN_EXE_frugl-kit"));
    kit.current_dir(dir).args([backend, chip]).args(args);
    kit.env("HOST_WRONG", wrong);
    kit.output().unwrap()
}

/// The kit on `HOST`.
fn kit(name: &str, args: &[&str], wrong: &str) -> Output {
    on(name, Path::new(HOST), Path::new(HOST), args, wrong)
}

fn folder(name: &str) -> PathBuf {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join(name);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn text(o: &Output) -> String {
    String::from_utf8_lossy(&[&o.stdout[..], &o.stderr].concat()).into_owned()
}

#[test]
fn the_right_kernels_pass_and_train() {
    let o = kit("right", &[], "");
    assert!(o.status.success(), "{}", text(&o));
    assert!(text(&o).contains("40 of 40 kernel tests pass"));
    let o = kit("train", &["--steps", "3", "--seed", "2"], "");
    assert!(o.status.success(), "{}", text(&o));
    assert_eq!(text(&o).matches("ok   step").count(), 3);
}

#[test]
fn one_wrong_bit_outside_of_the_result_fails() {
    let o = kit("wrong", &["2", "7"], "bit");
    assert_eq!(o.status.code(), Some(1), "{}", text(&o));
    assert!(text(&o).contains("0 of 2 kernel tests pass"));
    assert!(text(&o).contains("which is in no buffer that it writes"));
}

#[test]
fn a_chip_that_does_nothing_passes_no_test() {
    let o = kit("idle", &[], "idle");
    assert_eq!(o.status.code(), Some(1));
    assert!(text(&o).contains("0 of 40 kernel tests pass"));
}

#[test]
fn a_store_that_is_left_out_fails() {
    let o = kit("zero", &["35"], "zero");
    assert_eq!(o.status.code(), Some(1), "{}", text(&o));
    assert!(text(&o).contains("NaN and it has to be 0"));
}

#[test]
fn one_wrong_bit_beside_the_stores_of_a_kernel_fails() {
    let o = kit("kept", &["17"], "kept");
    assert_eq!(o.status.code(), Some(1), "{}", text(&o));
    assert!(text(&o).contains("the kernel does not store element"));
}

#[test]
fn a_step_that_updates_no_weight_fails() {
    let o = kit("still", &["--steps", "1"], "still");
    assert_eq!(o.status.code(), Some(1));
    assert!(text(&o).contains("FAIL wte: the update has to change element"));
}

#[test]
fn a_step_that_updates_a_weight_by_too_much_fails() {
    let o = kit("rate", &["--steps", "1"], "rate");
    assert_eq!(o.status.code(), Some(1));
    assert!(text(&o).contains("ok   step 1: loss"));
    assert!(text(&o).contains("FAIL wte: the update has to change element"));
}

#[test]
fn a_chip_that_ignores_a_wrong_token_fails() {
    let o = kit("range", &["--steps", "1"], "range");
    assert_eq!(o.status.code(), Some(1));
    assert!(text(&o).contains("FAIL token -1 in `idx` is out of range and has to end the program"));
}

#[test]
fn errors_say_what_to_write() {
    for (args, says) in [
        (&["41"][..], "there is no test 41, only 1 to 40"),
        (
            &["5", "--steps", "2"],
            "write --steps alone, it runs no kernel tests",
        ),
    ] {
        let o = kit("args", args, "");
        assert_eq!(o.status.code(), Some(2));
        assert!(text(&o).contains(says), "{}", text(&o));
    }
    let o = on("args", Path::new(HOST), Path::new("chipsim"), &["1"], "");
    assert!(text(&o).contains("the chip `chipsim` does not start"));
    assert!(text(&o).contains("Write its path, as in ./chipsim"));
}
