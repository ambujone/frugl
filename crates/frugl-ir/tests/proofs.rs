//! Which proofs are stale: `proofs/rules.txt` names every function of the
//! scheduler, the planner and the gradients, and the code of a proved rule is
//! the code that its proof was written for. This needs no solver. The job
//! `proofs` runs it and only warns:
//!
//! ```text
//! cargo test -p frugl-ir --test proofs -- --ignored
//! ```

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write;
use std::fs;
use std::path::{Path, PathBuf};

/// The rules that no proof covers. A new rewrite does not belong here: write
/// its proof in `proofs/prove.py`.
const OPEN: [&str; 37] = [
    "fuse-elementwise",
    "fuse-softmax-gradient",
    "view-reshape",
    "view-of-a-constant",
    "softmax-keeps-exps",
    "scatter-by-place",
    "scatter-by-matmul",
    "scan-by-column",
    "put-in-place",
    "conv-by-matmul",
    "join-matmuls",
    "add-by-matmul",
    "scale-by-matmul",
    "f16-operands",
    "one-copy-for-two",
    "compute-again",
    "weights-in-bf16",
    "state-in-8-bits",
    "values-in-main-memory",
    "powers",
    "same-order",
    "q8-and-q4-weights",
    "loops-side-by-side",
    "own-kernels",
    "constant-folding",
    "update-of-sums",
    "sums-in-two-levels",
    "two-cards",
    "kv-cache",
    "rows-of-several-prompts",
    "d-pad",
    "d-concat",
    "d-scan-decay",
    "d-solve",
    "d-conv2d",
    "d-gather-into",
    "d-many-readers",
];

/// Every function in these files and directories has to be named.
const COVERED: [&str; 5] = [
    "crates/frugl-autodiff/src",
    "crates/frugl-codegen-c/src/emit.rs",
    "crates/frugl-plan/src",
    "crates/frugl-sched/src",
    "crates/frugl-train/src/replies.rs",
];

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn read(path: &str) -> String {
    fs::read_to_string(root().join(path)).unwrap_or_else(|e| panic!("{path}: {e}"))
}

/// `src` without its comments, its unit tests and what follows them.
fn code(src: &str) -> String {
    let src = src.replace("\r\n", "\n");
    let src = src.split("#[cfg(test)]\nmod ").next().unwrap();
    let mut out = String::new();
    for line in src.lines() {
        let line = line.trim_start();
        if !line.starts_with("//") {
            out += line;
            out.push('\n');
        }
    }
    out
}

/// How many functions of each name are in `src` and their text.
fn functions(path: &str) -> BTreeMap<String, (usize, String)> {
    let src = code(&read(path));
    let mut out: BTreeMap<String, (usize, String)> = BTreeMap::new();
    let word = |c: char| c.is_alphanumeric() || c == '_';
    let c = path.ends_with(".h");
    let mark = if c { "frugl_" } else { "fn " };
    for (at, _) in src.match_indices(mark) {
        if src[..at].ends_with(word) {
            continue;
        }
        let start = if c { at } else { at + mark.len() };
        let name: String = src[start..].chars().take_while(|&c| word(c)).collect();
        let rest = &src[start + name.len()..];
        // A definition has a body before any `;`. In C it follows the list
        // of arguments, which a call has too, but not at the start of a line.
        let line = src[..at].rsplit('\n').next().unwrap();
        let starts = line.starts_with("static") || line.starts_with("FRUGL_FN");
        let Some(open) = rest.find('{') else { continue };
        let head = &rest[..open];
        let end = head.replace(char::is_whitespace, "");
        if name.is_empty() || c && !(starts && end.ends_with(')')) {
            continue;
        }
        // `[f32; 2]` in a head is no end of it.
        let mut depth = 0i32;
        let ends = head.chars().any(|c| {
            depth += matches!(c, '(' | '[') as i32 - matches!(c, ')' | ']') as i32;
            c == ';' && depth == 0
        });
        if ends {
            continue;
        }
        let mut depth = 0usize;
        let body = rest[open..].char_indices().find_map(|(i, c)| {
            depth = match c {
                '{' => depth + 1,
                '}' => depth - 1,
                _ => depth,
            };
            (depth == 0).then_some(open + i + 1)
        });
        let body = &rest[..body.unwrap_or(rest.len())];
        let (count, text) = out.entry(name).or_default();
        *count += 1;
        text.extend(body.chars().filter(|c| !c.is_whitespace()));
    }
    out
}

/// FNV-1a.
fn hash(text: &str) -> u64 {
    text.bytes().fold(0xcbf2_9ce4_8422_2325, |h, b| {
        (h ^ b as u64).wrapping_mul(0x100_0000_01b3)
    })
}

struct Rule {
    name: String,
    shown: String,
    /// Each file with its functions. None means all of them.
    code: Vec<(String, Vec<String>)>,
    /// A file and a test in it.
    test: Option<(String, String)>,
}

fn rules() -> Vec<Rule> {
    let mut out: Vec<Rule> = Vec::new();
    for (n, line) in read("proofs/rules.txt").lines().enumerate() {
        let words: Vec<&str> = line.split_whitespace().collect();
        if line.starts_with('#') || words.is_empty() {
            continue;
        }
        if !line.starts_with(' ') {
            let shown = match words[1..] {
                [] if words[0] == "no-rewrite" => "",
                [
                    "bits" | "real" | "close",
                    s @ ("proved" | "inputs" | "open"),
                ] => s,
                _ => panic!("rules.txt:{}: write `name bits proved`", n + 1),
            };
            out.push(Rule {
                name: words[0].into(),
                shown: shown.into(),
                code: Vec::new(),
                test: None,
            });
        } else if words[0] == "code:" {
            let names = words[2..].iter().filter(|w| **w != "*");
            let names = names.map(|w| w.to_string()).collect();
            let rule = out.last_mut().expect("a rule starts with its name");
            rule.code.push((words[1].into(), names));
        } else if let ["test:", file, test] = words[..] {
            let rule = out.last_mut().expect("a rule starts with its name");
            rule.test = Some((file.into(), test.into()));
        }
    }
    out
}

/// `dir` or all files with Rust code below it, from the root of the
/// repository.
fn sources(dir: &str, out: &mut Vec<String>) {
    if dir.ends_with(".rs") {
        return out.push(dir.into());
    }
    for e in fs::read_dir(root().join(dir)).unwrap() {
        let e = e.unwrap();
        let path = format!("{dir}/{}", e.file_name().to_str().unwrap());
        if e.path().is_dir() {
            sources(&path, out);
        } else if path.ends_with(".rs") {
            out.push(path);
        }
    }
}

#[test]
#[ignore = "the job proofs runs it and warns"]
fn every_rewrite_has_its_proof() {
    let rules = rules();
    let mut wrong = Vec::new();

    let names: BTreeSet<&str> = rules.iter().map(|r| &r.name[..]).collect();
    assert_eq!(names.len(), rules.len(), "a rule is listed twice");
    let open: Vec<&str> = (rules.iter())
        .filter(|r| r.shown == "open")
        .map(|r| &r.name[..])
        .collect();
    for name in open.iter().filter(|n| !OPEN.contains(n)) {
        wrong.push(format!(
            "the rule {name} has no proof: write one in proofs/prove.py"
        ));
    }
    for name in OPEN.iter().filter(|n| !open.contains(n)) {
        wrong.push(format!("{name} is not open any more: take it out of OPEN"));
    }
    let proofs = read("proofs/prove.py");
    for r in rules.iter().filter(|r| r.shown == "proved") {
        if !proofs.contains(&format!("\"{}\"", r.name)) {
            wrong.push(format!("proofs/prove.py has no rule {}", r.name));
        }
    }

    for r in rules.iter().filter(|r| !r.shown.is_empty()) {
        match &r.test {
            Some((file, test)) if read(file).contains(&format!("fn {test}(")) => {}
            _ => wrong.push(format!("{}: name its test as `test: FILE TEST`", r.name)),
        }
    }

    // The functions of each file, those that a rule names and the hashes of
    // those that a proof is about.
    let mut files: BTreeMap<String, BTreeMap<String, (usize, String)>> = BTreeMap::new();
    let mut named: BTreeSet<(String, String)> = BTreeSet::new();
    let mut proved: BTreeMap<String, BTreeSet<&str>> = BTreeMap::new();
    for r in &rules {
        for (file, names) in &r.code {
            let all = files.entry(file.clone()).or_insert_with(|| functions(file));
            let whole = all.keys().cloned().collect();
            for f in if names.is_empty() { &whole } else { names } {
                match all.get(f) {
                    None => wrong.push(format!("{}: {file} has no function {f}", r.name)),
                    Some(_) if matches!(&r.shown[..], "proved" | "inputs") => {
                        proved
                            .entry(format!("{file} {f}"))
                            .or_default()
                            .insert(&r.name);
                    }
                    Some(_) => {}
                }
                named.insert((file.clone(), f.clone()));
            }
        }
    }
    let (mut covered, mut many) = (Vec::new(), Vec::new());
    COVERED.iter().for_each(|d| sources(d, &mut covered));
    for file in covered {
        for (f, (count, _)) in functions(&file) {
            // A second function of a name that is there would hide.
            if count > 1 {
                many.push(format!("{file} {f} is there {count} times"));
            }
            if !named.contains(&(file.clone(), f.clone())) {
                wrong.push(format!(
                    "{file}: {f} is new. If it changes a graph or a loop, name it under a rule \
                     of proofs/rules.txt and prove that. If not, name it under no-rewrite"
                ));
            }
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));

    let mut now = String::new();
    for key in proved.keys() {
        let (file, f) = key.split_once(' ').unwrap();
        writeln!(now, "{key} {:016x}", hash(&files[file][f].1)).unwrap();
    }
    many.iter().for_each(|m| writeln!(now, "{m}").unwrap());
    if std::env::var_os("FRUGL_BLESS").is_some() {
        fs::write(root().join("proofs/code.txt"), &now).unwrap();
        return;
    }
    let old = read("proofs/code.txt");
    let old: BTreeSet<&str> = old.lines().collect();
    for line in now.lines().filter(|l| !old.contains(l)) {
        let key = line.rsplit_once(' ').unwrap().0;
        wrong.push(match proved.get(key) {
            Some(of) => {
                let of: Vec<&str> = of.iter().copied().collect();
                format!("{key} changed: does {} still hold?", of.join(", "))
            }
            None => format!("{line}: does the new one change a graph or a loop?"),
        });
    }
    assert!(
        wrong.is_empty() && old.len() == now.lines().count(),
        "{}\nRead the proofs of these rules in proofs/prove.py, change them if the code does \
         something else now and run `python3 proofs/prove.py`. Then run\n\
         FRUGL_BLESS=1 cargo test -p frugl-ir --test proofs -- --ignored",
        wrong.join("\n")
    );
}
