//! The reward command: JSON lines in and out, and failing closed with the
//! command's stderr.
#![cfg(unix)]

use frugl_train::json::Json;
use frugl_train::{Reward, Scores};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

fn temp_dir(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("frugl-reward-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

#[test]
fn scores_each_group_in_turn() {
    let dir = temp_dir("turn");
    let log = dir.join("requests");
    let command = format!(
        r#"n=0; while read -r line; do printf '%s\n' "$line" >> '{}'; n=$((n+1)); if [ $n = 1 ]; then echo '{{"rewards":[1,0.5],"info":["a",{{"n":1}}]}}'; else echo '{{"rewards":[-2,0]}}'; fi; done"#,
        log.display()
    );
    let mut reward = Reward::start(&command, Path::new(""), Duration::from_secs(60)).unwrap();
    let task = r#"{"prompt":"hi","id":7}"#;
    let first = reward.score(task, &["say \"x\"\nok", "é"]).unwrap();
    let n = Json::Obj(vec![("n".into(), Json::Num("1".into()))]);
    let info = vec![Json::Str("a".into()), n];
    assert_eq!(
        first,
        Scores {
            rewards: vec![1.0, 0.5],
            info
        }
    );
    let second = reward.score(task, &["b", "c"]).unwrap();
    let info = vec![Json::Null, Json::Null];
    assert_eq!(
        second,
        Scores {
            rewards: vec![-2.0, 0.0],
            info
        }
    );
    let requests = std::fs::read_to_string(&log).unwrap();
    let want = [
        r#"{"task":{"prompt":"hi","id":7},"replies":["say \"x\"\nok","é"]}"#,
        r#"{"task":{"prompt":"hi","id":7},"replies":["b","c"]}"#,
    ];
    assert_eq!(requests.lines().collect::<Vec<_>>(), want);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn fails_closed_with_the_commands_stderr() {
    let cases = [
        (
            r#"read -r l; echo '{"rewards":[1]}'"#,
            vec!["gave 1 rewards for 2 replies. Write a number for each reply"],
        ),
        (
            r#"read -r l; echo '{"rewards":[NaN,1]}'"#,
            vec!["with a finite number for each of its 2 replies"],
        ),
        (
            r#"read -r l; echo '{"rewards":[1,2,3]}'"#,
            vec!["gave 3 rewards for 2 replies"],
        ),
        (
            r#"read -r l; echo '{"rewards":[1,1e999]}'"#,
            vec!["gave `1e999` as the reward of reply 2 of 2, not a finite number"],
        ),
        // Python's `-sys.float_info.max`, whose group has an infinite mean.
        (
            r#"read -r l; echo '{"rewards":[1,-1.7976931348623157e308]}'"#,
            vec!["as the reward of reply 2 of 2. A reward beyond 1e100 is too large to average"],
        ),
        (
            r#"read -r l; echo '{"rewards":["1",1]}'"#,
            vec!["gave `\"1\"` as the reward of reply 1 of 2"],
        ),
        (
            r#"read -r l; echo '{"rewards":[1,1],"info":[1]}'"#,
            vec!["gave 1 `info` values for 2 replies"],
        ),
        (
            "read -r l; echo oops >&2; echo nope; sleep 30",
            vec![
                "wrote `nope`, not an object with `rewards`",
                "The end of its stderr:\noops",
            ],
        ),
        (
            "echo boom >&2; exit 3",
            vec![
                "ended before it scored the replies (exit status: 3)",
                "The end of its stderr:\nboom",
            ],
        ),
        (
            "exit 0",
            vec!["(exit status: 0). It must answer groups until its input ends. It wrote nothing"],
        ),
        (
            "no-such-frugl-checker",
            vec!["(exit status: 127)", "not found"],
        ),
        (
            "read -r l; sleep 30",
            vec!["gave no scores within 300ms", "flush=True"],
        ),
    ];
    for (command, want) in cases {
        let start = Instant::now();
        // Only the last command runs into its limit, even where a shell takes
        // long to start.
        let limit = match command.ends_with("l; sleep 30") {
            true => Duration::from_millis(300),
            false => Duration::from_secs(60),
        };
        let mut reward = Reward::start(command, Path::new(""), limit).unwrap();
        let e = reward.score("{}", &["a", "b"]).unwrap_err();
        assert!(
            e.starts_with(&format!("the reward command `{command}` ")),
            "{e}"
        );
        for w in want {
            assert!(e.contains(w), "{command}: {e}");
        }
        assert!(start.elapsed() < Duration::from_secs(10), "{command}");
        let again = reward.score("{}", &["a", "b"]).unwrap_err();
        assert!(again.ends_with("was stopped after an error"), "{again}");
    }
}

#[test]
fn a_line_nobody_asked_for_fails() {
    let command = r#"read -r l; echo '{"rewards":[1]}'; echo '{"rewards":[2]}'; read -r l"#;
    let mut reward = Reward::start(command, Path::new(""), Duration::from_secs(60)).unwrap();
    assert_eq!(reward.score("{}", &["a"]).unwrap().rewards, [1.0]);
    std::thread::sleep(Duration::from_millis(200));
    let e = reward.score("{}", &["a"]).unwrap_err();
    assert!(
        e.contains(r#"wrote `{"rewards":[2]}` before it got the replies"#),
        "{e}"
    );
}

#[test]
fn stopping_stops_the_processes_it_started() {
    let dir = temp_dir("stop");
    let pid = dir.join("pid");
    let command = format!(
        r#"sleep 30 & echo $! > '{}'; while read -r l; do echo '{{"rewards":[1]}}'; done"#,
        pid.display()
    );
    let mut reward = Reward::start(&command, Path::new(""), Duration::from_secs(60)).unwrap();
    assert_eq!(reward.score("{}", &["a"]).unwrap().rewards, [1.0]);
    let pid = std::fs::read_to_string(&pid).unwrap();
    let alive = || {
        let mut kill = std::process::Command::new("kill");
        kill.args(["-0", pid.trim()])
            .stderr(std::process::Stdio::null());
        // Where the first process is no init, as in a container, one that
        // ended stays as a zombie.
        let stat = std::fs::read_to_string(format!("/proc/{}/stat", pid.trim()));
        kill.status().unwrap().success() && !stat.is_ok_and(|s| s.contains(") Z "))
    };
    assert!(alive());
    drop(reward);
    let start = Instant::now();
    while alive() && start.elapsed() < Duration::from_secs(5) {
        std::thread::sleep(Duration::from_millis(50));
    }
    assert!(!alive(), "the reward command's child {pid} still runs");
    let _ = std::fs::remove_dir_all(&dir);
}
