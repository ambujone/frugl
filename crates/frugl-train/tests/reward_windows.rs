//! The reward command on Windows, where `cmd` runs it. The tests in
//! `reward.rs` need `sh`.
#![cfg(windows)]

use frugl_train::Reward;
use std::process::Command;
use std::time::{Duration, Instant};

/// Answers every group with the same scores, after it wrote its process id
/// to the file `pid` in its directory.
const SCORER: &str = concat!(
    r#"powershell -NoProfile -Command "[IO.File]::WriteAllText($PWD.Path + '\pid', $PID); "#,
    r#"while ($l = [Console]::In.ReadLine()) { [Console]::Out.WriteLine('{\"rewards\":[1,0.5]}') }""#
);

fn alive(pid: &str) -> bool {
    let filter = format!("PID eq {pid}");
    let out = Command::new("tasklist")
        .args(["/NH", "/FI", &filter])
        .output()
        .unwrap();
    String::from_utf8_lossy(&out.stdout).contains("powershell")
}

/// A command with quotes reaches its program as it is written, and stopping
/// it stops the program that `cmd` started too.
#[test]
fn scores_and_then_stops_the_processes_it_started() {
    let dir = std::env::temp_dir().join(format!("frugl-reward-windows-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let mut reward = Reward::start(SCORER, &dir, Duration::from_secs(60)).unwrap();
    for _ in 0..2 {
        let scores = reward.score("{}", &["a", "say \"x\"\nok"]).unwrap();
        assert_eq!(scores.rewards, [1.0, 0.5]);
    }
    let pid = std::fs::read_to_string(dir.join("pid")).unwrap();
    assert!(alive(&pid));
    drop(reward);
    let start = Instant::now();
    while alive(&pid) && start.elapsed() < Duration::from_secs(5) {
        std::thread::sleep(Duration::from_millis(50));
    }
    assert!(!alive(&pid), "the process {pid} still runs");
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
