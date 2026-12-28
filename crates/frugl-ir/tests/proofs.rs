//! `proofs/rules.txt` names every function of the scheduler, the planner, the
//! gradients and the other files of [`COVERED`], so a new one fails here until
//! somebody says what checks it. The second test tells which proofs are stale:
//! the code of a proved rule is the code that its proof was written for. The
//! job `proofs` runs that one and only warns:
//!
//! ```text
//! cargo test -p frugl-ir --test proofs -- --ignored
//! ```

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write;
use std::fs;
use std::path::{Path, PathBuf};

/// The rules that only tests of examples cover. A new rewrite does not belong
/// here: write its proof in `proofs/prove.py`, or run it on unknown numbers in
/// `crates/frugl-rewrites/tests/rewrites`.
const OPEN: [&str; 17] = [
    "state-in-8-bits",
    "attention-text",
    "gemv-on-a-gpu",
    "f16-values-of-a-step",
    "experts-on-demand",
    "zeros-past-a-position",
    "powers",
    "same-order",
    "store-in-q8-and-q4",
    "conv-in-blocks",
    "fast-matmuls",
    "one-file-for-a-chip",
    "loops-side-by-side",
    "own-kernels",
    "constant-folding",
    "param-with-its-rest",
    "short-rows",
];

/// Every function in these files and directories has to be named.
const COVERED: [&str; 23] = [
    "crates/frugl-autodiff/src",
    "crates/frugl-codegen-c/src/chip.rs",
    "crates/frugl-codegen-c/src/emit.rs",
    "crates/frugl-codegen-c/src/frugl_rt.h",
    "crates/frugl-codegen-cuda/src/attention.rs",
    "crates/frugl-codegen-cuda/src/cache.rs",
    "crates/frugl-codegen-cuda/src/gemv.rs",
    "crates/frugl-codegen-cuda/src/group.rs",
    "crates/frugl-codegen-cuda/src/iota.rs",
    "crates/frugl-codegen-cuda/src/lib.rs",
    "crates/frugl-codegen-cuda/src/passes.rs",
    "crates/frugl-codegen-cuda/src/rows.rs",
    "crates/frugl-codegen-metal/src/group.rs",
    "crates/frugl-codegen-metal/src/lib.rs",
    "crates/frugl-codegen-metal/src/merge.rs",
    "crates/frugl-codegen-metal/src/order.rs",
    "crates/frugl-codegen-wgsl/src/lib.rs",
    "crates/frugl-plan/src",
    "crates/frugl-sched/src",
    "crates/frugl-train/src/kv.rs",
    "crates/frugl-train/src/replies.rs",
    "crates/frugl-train/src/rows.rs",
    "crates/frugl-train/src/short.rs",
];

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn read(path: &str) -> String {
    fs::read_to_string(root().join(path)).unwrap_or_else(|e| panic!("{path}: {e}"))
}

/// `src` without its comments and its unit tests.
fn code(src: &str) -> String {
    let mut src = src.replace("\r\n", "\n");
    while let Some(at) = src.find("\n#[cfg(test)]\nmod ") {
        // rustfmt puts the end of a module at the start of a line.
        let end = src[at..].find("\n}\n").map_or(src.len(), |n| at + n + 2);
        src.replace_range(at..end, "");
    }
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
        let starts = line.starts_with("static") || line.starts_with("FRUGL_");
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
                    s @ ("proved" | "inputs" | "shapes" | "open"),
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
    if !root().join(dir).is_dir() {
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

/// What `proofs/rules.txt` and the code say together.
struct Listed {
    /// What is wrong with the list.
    wrong: Vec<String>,
    /// The rules of each function that a proof is about.
    proved: BTreeMap<String, BTreeSet<String>>,
    /// The hash of each of these.
    hashes: String,
    /// The names that several functions of a file have. Only one line of the
    /// list names them all.
    many: String,
}

fn listed() -> Listed {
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
            "the rule {name} has no proof: write one in proofs/prove.py or run it in \
             crates/frugl-rewrites/tests/rewrites"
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
    let mut proved: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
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
                            .insert(r.name.clone());
                    }
                    Some(_) => {}
                }
                named.insert((file.clone(), f.clone()));
            }
        }
    }
    let mut covered = Vec::new();
    COVERED.iter().for_each(|d| sources(d, &mut covered));
    let mut many = String::new();
    for file in covered {
        for (f, (count, _)) in functions(&file) {
            if count > 1 {
                writeln!(many, "{file} {f} is there {count} times").unwrap();
            }
            if !named.contains(&(file.clone(), f.clone())) {
                wrong.push(format!(
                    "{file}: {f} is new. If it changes a graph or a loop, name it under a rule \
                     of proofs/rules.txt and prove that. If not, name it under no-rewrite"
                ));
            }
        }
    }
    let mut hashes = String::new();
    for key in proved.keys() {
        let (file, f) = key.split_once(' ').unwrap();
        writeln!(hashes, "{key} {:016x}", hash(&files[file][f].1)).unwrap();
    }
    Listed {
        wrong,
        proved,
        hashes,
        many,
    }
}

const BLESS: &str = "FRUGL_BLESS=1 cargo test -p frugl-ir --test proofs -- --ignored";

#[test]
fn every_rewrite_has_an_entry() {
    let mut now = listed();
    let old = read("proofs/code.txt");
    for line in now.many.lines().filter(|&l| !old.lines().any(|o| o == l)) {
        now.wrong.push(format!(
            "{line}: does the new one change a graph or a loop? If a rule of proofs/rules.txt \
             covers it, run\n{BLESS}"
        ));
    }
    assert!(now.wrong.is_empty(), "{}", now.wrong.join("\n"));
}

#[test]
#[ignore = "the job proofs runs it and warns"]
fn every_proof_is_of_the_code_that_is_there() {
    let now = listed();
    let all = now.hashes.clone() + &now.many;
    if std::env::var_os("FRUGL_BLESS").is_some() {
        fs::write(root().join("proofs/code.txt"), all).unwrap();
        return;
    }
    let old = read("proofs/code.txt");
    let old: BTreeSet<&str> = old.lines().collect();
    let mut wrong = Vec::new();
    for line in now.hashes.lines().filter(|l| !old.contains(l)) {
        let key = line.rsplit_once(' ').unwrap().0;
        let of: Vec<&str> = now.proved[key].iter().map(|r| &r[..]).collect();
        wrong.push(format!("{key} changed: does {} still hold?", of.join(", ")));
    }
    assert!(
        wrong.is_empty() && old.len() == all.lines().count(),
        "{}\nRead the proofs of these rules in proofs/prove.py, change them if the code does \
         something else now and run `python3 proofs/prove.py`. Then run\n{BLESS}",
        wrong.join("\n")
    );
}
