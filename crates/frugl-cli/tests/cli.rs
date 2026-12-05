use std::process::{Command, Output};

fn frugl(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_frugl"))
        .args(args)
        .output()
        .unwrap()
}

#[test]
fn help_prints_usage_and_succeeds() {
    for args in [&["help"][..], &["--help"], &["-h"], &["train", "--help"]] {
        let out = frugl(args);
        assert!(out.status.success(), "{args:?}: {out:?}");
        let stdout = String::from_utf8(out.stdout).unwrap();
        assert!(stdout.starts_with("usage:\n"), "{args:?}: {stdout}");
        assert!(out.stderr.is_empty(), "{args:?}");
    }
}

#[test]
fn version_prints_version_and_succeeds() {
    for args in [&["--version"][..], &["-V"]] {
        let out = frugl(args);
        assert!(out.status.success(), "{args:?}: {out:?}");
        let stdout = String::from_utf8(out.stdout).unwrap();
        assert_eq!(stdout, format!("frugl {}\n", env!("CARGO_PKG_VERSION")));
    }
}

#[test]
fn no_command_is_an_error() {
    let out = frugl(&[]);
    assert_eq!(out.status.code(), Some(1));
    let stderr = String::from_utf8(out.stderr).unwrap();
    assert!(stderr.starts_with("usage:\n"), "{stderr}");
    assert!(
        stderr.ends_with("error: missing command or file\n"),
        "{stderr}"
    );
}
