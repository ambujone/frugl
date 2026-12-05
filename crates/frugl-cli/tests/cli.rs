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

/// `--backend metal` trains on a Mac with a Metal GPU, and elsewhere fails
/// and says why.
#[test]
fn metal_backend_trains_or_says_why_not() {
    let tiny = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../examples/tiny/tiny.frugl"
    );
    let cache = std::env::temp_dir().join(format!("frugl-cli-metal-{}", std::process::id()));
    let out = Command::new(env!("CARGO_BIN_EXE_frugl"))
        .args(["train", tiny, "--backend", "metal", "--steps", "3"])
        .args(["--sample", "0"])
        .env("XDG_CACHE_HOME", &cache)
        .output()
        .unwrap();
    let _ = std::fs::remove_dir_all(&cache);
    let stderr = String::from_utf8(out.stderr).unwrap();
    if let Err(e) = frugl_train::check_metal() {
        assert_eq!(out.status.code(), Some(1));
        assert_eq!(stderr, format!("error: --backend metal: {e}\n"));
        return;
    }
    let have_cc = Command::new("cc").arg("--version").output();
    if !have_cc.is_ok_and(|o| o.status.success()) {
        eprintln!("skipped, no `cc` found");
        return;
    }
    assert!(out.status.success(), "{stderr}");
    let stdout = String::from_utf8(out.stdout).unwrap();
    assert!(stdout.contains("Metal step compiled"), "{stdout}");
    assert!(stdout.contains("\n   3  "), "{stdout}");
}
