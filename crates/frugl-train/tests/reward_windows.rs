//! The reward command on Windows, where `cmd` runs it. The tests in
//! `reward.rs` need `sh`.
#![cfg(windows)]

use frugl_train::Reward;
use std::io::{BufRead, Write};
use std::process::Command;
use std::time::{Duration, Instant};

/// What the command below gives its program, a word with quotes and a space.
const WORD: &str = r#"say "hi""#;

/// The program of the command below. It answers every group with the same
/// scores, after it wrote its process id to the file `pid` in its directory.
/// It answers on stderr, because the harness of the tests writes to stdout.
#[test]
fn scorer() {
    if !std::env::args().any(|a| a == WORD) {
        return;
    }
    std::fs::write("pid", std::process::id().to_string()).unwrap();
    for _ in std::io::stdin().lock().lines().map(Result::unwrap) {
        writeln!(std::io::stderr(), r#"{{"rewards":[1,0.5]}}"#).unwrap();
    }
    // Only the end of its processes ends the command. It would otherwise end by
    // itself when its input does.
    std::thread::sleep(Duration::from_secs(120));
}

fn alive(pid: &str) -> bool {
    let filter = format!("PID eq {pid}");
    let out = Command::new("tasklist")
        .args(["/NH", "/FI", &filter])
        .output()
        .unwrap();
    // Another program can get the id later. The name is cut to 25 letters.
    String::from_utf8_lossy(&out.stdout).contains("reward_windows")
}

/// A command with quotes reaches its program as it is written, and stopping
/// it stops the program that `cmd` started too.
#[test]
fn scores_and_then_stops_the_processes_it_started() {
    let dir = std::env::temp_dir().join(format!("frugl-reward-windows-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let exe = std::env::current_exe().unwrap();
    let command = format!(
        r#""{}" --exact scorer "say \"hi\"" 2>&1 1>nul"#,
        exe.display()
    );
    let mut reward = Reward::start(&command, &dir, Duration::from_secs(240)).unwrap();
    for _ in 0..2 {
        let scores = reward.score("{}", &["a", "say \"x\"\nok"]).unwrap();
        assert_eq!(scores.rewards, [1.0, 0.5]);
    }
    let pid = std::fs::read_to_string(dir.join("pid")).unwrap();
    assert!(alive(&pid));
    drop(reward);
    let start = Instant::now();
    while alive(&pid) {
        let late = start.elapsed() > Duration::from_secs(60);
        assert!(!late, "the process {pid} still runs");
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

/// A command that does not exist fails with what `cmd` says about it.
#[test]
fn a_missing_command_fails_with_its_stderr() {
    let dir = std::path::Path::new("");
    let mut reward = Reward::start("no-such-frugl-checker", dir, Duration::from_secs(60)).unwrap();
    let e = reward.score("{}", &["a"]).unwrap_err();
    assert!(
        e.contains("exit code: 1") && e.contains("'no-such-frugl-checker' is not recognized"),
        "{e}"
    );
}
