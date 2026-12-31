//! The pages lead somewhere: every link between them and every link to them
//! from the code has its file and its heading. Their commands work: frugl knows
//! each option and the blocks of the guide run, unless they need what a test
//! does not have.

#[cfg(unix)]
#[path = "../../frugl-codegen-c/tests/support/tools.rs"]
mod tools;

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Component, Path, PathBuf};
use std::process::Command;

const FRUGL: &str = env!("CARGO_BIN_EXE_frugl");

const ROOT: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../..");
const REPO: &str = "https://github.com/ambujone/frugl/";

fn read(file: &str) -> String {
    let path = Path::new(ROOT).join(file);
    std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()))
}

/// The text files of the repo that can hold a link, by their path in it.
fn files() -> Vec<String> {
    const KINDS: [&str; 9] = [
        "md", "html", "js", "rs", "py", "toml", "txt", "frugl", "ipynb",
    ];
    let (mut all, mut open) = (Vec::new(), vec![PathBuf::new()]);
    while let Some(dir) = open.pop() {
        for entry in std::fs::read_dir(Path::new(ROOT).join(&dir)).unwrap() {
            let entry = entry.unwrap();
            let name = entry.file_name().into_string().unwrap();
            let path = dir.join(&name);
            let kind = entry.file_type().unwrap();
            if kind.is_dir() && !name.starts_with('.') && name != "target" {
                open.push(path);
            } else if kind.is_file() && KINDS.contains(&name.rsplit('.').next().unwrap()) {
                all.push(path.to_str().unwrap().replace('\\', "/"));
            }
        }
    }
    all.sort();
    all
}

/// The lines of a page that are not in a block of code.
fn prose(page: &str) -> String {
    let (mut out, mut code) = (String::new(), false);
    for l in page.lines() {
        if l.trim_start().starts_with("```") {
            code = !code;
        } else if !code {
            out += l;
            out.push('\n');
        }
    }
    out
}

/// The name that GitHub gives a heading: small letters, digits, `-` and `_`.
fn slug(heading: &str) -> String {
    let (mut text, mut rest) = (String::new(), heading);
    // The words of a link without its address.
    while let Some((before, after)) = rest.split_once("](") {
        text += before;
        rest = after.split_once(')').map_or("", |(_, r)| r);
    }
    text += rest;
    (text.trim().chars())
        .filter(|c| c.is_alphanumeric() || " -_".contains(*c))
        .map(|c| if c == ' ' { '-' } else { c })
        .flat_map(char::to_lowercase)
        .collect()
}

/// What a link can name in a page after `#`.
fn anchors(page: &str) -> BTreeSet<String> {
    let page = prose(page);
    let (mut all, mut seen) = (BTreeSet::new(), BTreeMap::new());
    for l in page.lines() {
        let level = l.bytes().take_while(|b| *b == b'#').count();
        if (1..=6).contains(&level) && l[level..].starts_with(' ') {
            let name = slug(&l[level..]);
            let n = seen.entry(name.clone()).or_insert(0);
            all.insert(if *n == 0 { name } else { format!("{name}-{n}") });
            *n += 1;
        }
    }
    for id in page.split("id=\"").skip(1) {
        all.insert(id.split('"').next().unwrap().to_string());
    }
    all
}

/// The links of a file as the file of the repo and the name after `#`.
fn links(file: &str, text: &str) -> Vec<(String, String)> {
    let end = |c: char| c.is_whitespace() || "()\"'`<>\\,".contains(c);
    let mut all = Vec::new();
    for kind in ["blob/main/", "tree/main/"] {
        for l in text.split(&format!("{REPO}{kind}")).skip(1) {
            all.push((String::new(), l.split(end).next().unwrap().to_string()));
        }
    }
    if file.ends_with(".md") {
        let page = prose(text);
        let dir = file.rsplit_once('/').map_or("", |(d, _)| d);
        for start in ["](", "href=\"", "src=\"", "srcset=\""] {
            for l in page.split(start).skip(1) {
                let l = l.split(end).next().unwrap();
                if !l.is_empty() && !l.contains(':') {
                    let l = l.strip_prefix('#').map_or(l.to_string(), |a| {
                        format!("{}#{a}", file.rsplit('/').next().unwrap())
                    });
                    all.push((dir.to_string(), l));
                }
            }
        }
    }
    let whole = |(dir, l): (String, String)| {
        let (path, name) = l.split_once('#').unwrap_or((&l, ""));
        let mut out = PathBuf::from(dir);
        for part in Path::new(path).components() {
            match part {
                Component::ParentDir => drop(out.pop()),
                Component::Normal(p) => out.push(p),
                _ => {}
            }
        }
        let path = out.to_str().unwrap().replace('\\', "/");
        (path.trim_end_matches('.').to_string(), name.to_string())
    };
    (all.into_iter().map(whole))
        // A program puts such a name together.
        .filter(|(path, _)| !path.contains(['$', '{']))
        .collect()
}

#[test]
fn every_link_leads_somewhere() {
    let mut names: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    let (mut seen, mut wrong) = (0, Vec::new());
    for file in files() {
        for (to, name) in links(&file, &read(&file)) {
            seen += 1;
            if !Path::new(ROOT).join(&to).exists() {
                wrong.push(format!("{file} links to {to}, which is not there"));
            } else if to.ends_with(".md") && !name.is_empty() {
                let names = (names.entry(to.clone())).or_insert_with(|| anchors(&read(&to)));
                if !names.contains(&name) {
                    wrong.push(format!(
                        "{file} links to {to}#{name}, which has no such heading"
                    ));
                }
            }
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
    assert!(seen > 700, "{seen}");
}

/// The check finds the names that GitHub gives and a link that is broken.
#[test]
fn a_broken_link_is_found() {
    let page = "# A [b](c.md) `d`: E-f?\n```\n# no\n```\n## Two\n## Two\n<a id=\"old\"></a>\n";
    let want = ["a-b-d-e-f", "old", "two", "two-1"].map(String::from);
    assert_eq!(anchors(page), want.into());
    let text = format!("[x](../y.md#z) [w](#two) {REPO}blob/main/docs/v.md#u. `[n]`");
    let pair = |a: &str, b: &str| (a.to_string(), b.to_string());
    assert_eq!(
        links("docs/p.md", &text),
        [
            pair("docs/v.md", "u."),
            pair("y.md", "z"),
            pair("docs/p.md", "two")
        ]
    );
}

/// A block of code of a page.
struct Block {
    line: usize,
    text: String,
    /// It has a line that a shell runs.
    command: bool,
}

/// The first word of a line that a shell runs.
const PROGRAMS: &str = " ./mlp brew cargo cd cp curl curl.exe echo examples/shakespeare/fetch.sh \
    export for frugl git hf litellm-env/bin/litellm litellm-env/bin/pip ls mkdir node ollama pip \
    printf python3 rm scripts/check-card.sh sed sudo tar uv winget wsl ";

fn runs(line: &str) -> bool {
    let line = line.strip_prefix("$ ").unwrap_or(line);
    let first = line.split(' ').next().unwrap();
    // `NAME=value program` sets a variable for the program.
    let set = first.split_once('=').is_some_and(|(name, _)| {
        !name.is_empty() && name.bytes().all(|b| b.is_ascii_uppercase() || b == b'_')
    });
    set || !first.is_empty() && PROGRAMS.contains(&format!(" {first} "))
}

fn blocks(page: &str) -> Vec<Block> {
    let (mut all, mut open) = (Vec::new(), None);
    for (i, l) in page.lines().enumerate() {
        let inner = l.trim_start();
        match (&mut open, inner.strip_prefix("```")) {
            (None, Some(tag)) => {
                let text = String::new();
                open = Some((l.len() - inner.len(), tag.trim().to_string(), text, i + 2));
            }
            (Some(_), Some(_)) => {
                let (_, tag, text, line) = open.take().unwrap();
                let command = ["", "sh"].contains(&&*tag) && text.lines().any(runs);
                all.push(Block {
                    line,
                    text,
                    command,
                });
            }
            (Some((indent, _, text, _)), None) => {
                *text += l.get(*indent..).unwrap_or("");
                text.push('\n');
            }
            (None, None) => {}
        }
    }
    all
}

/// frugl has each command that a page shows and knows its options.
#[test]
fn every_option_in_the_pages_is_known() {
    let (mut help, mut seen, mut wrong) = (BTreeMap::new(), 0, Vec::new());
    let shown = |f: &String| {
        let page = f == "README.md" || f.starts_with("docs/") || f.starts_with("examples/");
        page && f.ends_with(".md")
    };
    for file in files().into_iter().filter(shown) {
        for block in blocks(&read(&file)).iter().filter(|b| b.command) {
            let lines = block.text.replace("\\\n", " ").replace(" && ", "\n");
            let calls = (lines.split(['\n', '|'])).filter_map(|l| {
                let l = l.trim().trim_start_matches("$ ");
                l.strip_prefix("frugl ")
            });
            for call in calls {
                // What stands in quotes is for the model or the shell.
                let plain: String = call.split(['"', '\'']).step_by(2).collect();
                let mut words = plain.split_whitespace();
                let Some(name) = words.next().filter(|n| *n != "help") else {
                    continue;
                };
                let help = help.entry(name.to_string()).or_insert_with(|| {
                    let out = Command::new(FRUGL).args(["help", name]).output().unwrap();
                    let text = String::from_utf8(out.stdout).unwrap();
                    out.status.success().then(|| {
                        text.split(|c: char| !(c.is_alphanumeric() || c == '-'))
                            .map(String::from)
                            .collect::<BTreeSet<_>>()
                    })
                });
                seen += 1;
                let Some(help) = help else {
                    wrong.push(format!("{file}:{}: no command {name}", block.line));
                    continue;
                };
                for option in words.filter(|w| w.starts_with("--")) {
                    let option = option.split('=').next().unwrap();
                    if !help.contains(option) {
                        wrong.push(format!("{file}:{}: {name} {option}", block.line));
                    }
                }
            }
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
    assert!(seen > 300, "{seen}");
}

/// What a block of the guide needs that a test does not have, by a part of its
/// text. A new block without any of these parts runs, and the test fails if it
/// cannot.
#[cfg(unix)]
const NEEDS: &[(&str, &str)] = &[
    ("brew ", "Homebrew"),
    ("winget ", "Windows"),
    ("wsl ", "Windows"),
    ("curl.exe ", "Windows"),
    ("--backend metal", "a Mac"),
    ("-framework Accelerate", "a Mac"),
    ("sudo apt", "root"),
    ("127.0.0.1", "a server that runs"),
    ("curl ", "a download"),
    ("git clone ", "a download"),
    ("download ", "a download"),
    ("fetch.sh", "a download"),
    ("pip install ", "a download"),
    ("examples/wine/wine.py", "a download"),
    ("small-computer/teach.py", "a download"),
    ("uv run ", "a download"),
    ("check-card.sh", "a graphics card"),
    ("--backend vulkan", "a graphics card"),
    ("tiny.frugl --backend cuda", "an NVIDIA GPU"),
    ("node ", "Node"),
    ("ollama run ", "Ollama"),
    ("check-gguf.py", "llama.cpp"),
    ("restart.py", "the weights of a model"),
    ("frugl app", "a person in front of the page"),
    ("http.server", "a person in front of the page"),
    ("tab/start.py", "a person in front of the page"),
    ("--host", "a second computer"),
    ("--detach", "minutes"),
    ("frugl chat ", "the weights of a model"),
    ("frugl serve ", "the weights of a model"),
    ("--tokenizer ", "the weights of a model"),
    ("--choices ", "the weights of a model"),
    ("--load pirate.ck", "a file that you trained"),
    ("--load tuned.ck", "a file that you trained"),
    ("--load lora.ck", "a file that you trained"),
    ("--load wine.ck", "a file that you trained"),
    ("wine.frugl --target web", "a file that you trained"),
    ("--load dpo.ck", "a file that you trained"),
    ("frugl score ", "a file that you trained"),
    ("frugl train my", "your own data"),
    ("--job ", "your own data"),
    ("model.pt2", "your own data"),
    ("mine.frugl", "your own data"),
    ("my-qwen/chat.frugl", "the weights of a model"),
    ("frugl check my-model.gguf", "your own data"),
    ("my-adapter ", "your own data"),
    ("weights-*", "the weights of a model"),
    ("Ternary-Bonsai-2.5", "the weights of a model"),
    ("this computer's 16.00 GiB", "a computer with 16 GB"),
    ("config.json --chat --images", "the config of a model"),
    ("inkling2/", "the config of a model"),
];

/// Copies the files of the repo below `from` to `to`.
#[cfg(unix)]
fn copy(from: &str, to: &Path) {
    for entry in std::fs::read_dir(Path::new(ROOT).join(from)).unwrap() {
        let entry = entry.unwrap();
        let name = entry.file_name().into_string().unwrap();
        let (inner, target) = (format!("{from}/{name}"), to.join(&name));
        if entry.file_type().unwrap().is_dir() {
            copy(&inner, &target);
        } else {
            std::fs::create_dir_all(to).unwrap();
            std::fs::copy(entry.path(), target).unwrap();
        }
    }
}

/// docs/guide.md and the pages that hold its sections, in the order of its list.
#[cfg(unix)]
fn guide() -> Vec<String> {
    let list = read("docs/guide.md");
    let mut pages = vec!["docs/guide.md".to_string()];
    for l in list.lines().filter(|l| l.starts_with("- <a id=")) {
        let page = l.split("](").nth(1).and_then(|l| l.split('#').next());
        let page = format!("docs/{}", page.unwrap());
        if !pages.contains(&page) {
            pages.push(page);
        }
    }
    pages
}

/// Runs the blocks of the guide in the order of its pages, in a folder that has
/// what a reader has: the examples and, for `frugl new`, `plan` and `fit`, the
/// configs that the repo has. frugl does not go online, so a block with another
/// model from Hugging Face stops there. The numbers that a command prints are not
/// compared, as they depend on the computer.
// Slow: runs about 15 blocks of the guide, one after the other as a reader does.
#[cfg(unix)]
#[test]
fn the_commands_of_the_guide_run() {
    if !tools::have_cc() {
        return;
    }
    let dir = frugl_codegen_c::new_temp_dir("test-pages").unwrap();
    for folder in ["examples", "docs/compiler", "scripts"] {
        copy(folder, &dir.join(folder));
    }
    let model = |id: &str, config: &str| {
        let folder = dir.join("cache/frugl/hf").join(id);
        std::fs::create_dir_all(&folder).unwrap();
        std::fs::write(folder.join("config.json"), config).unwrap();
    };
    let llama = read("docs/models/Llama-3.2-1B.json");
    std::fs::write(dir.join("config.json"), &llama).unwrap();
    model("unsloth/Llama-3.2-1B", &llama);
    let llama = read("docs/models/Llama-3.1-8B.json");
    model("unsloth/Meta-Llama-3.1-8B", &llama);
    for name in ["SmolLM2-135M", "SmolLM2-1.7B"] {
        let config = read(&format!("docs/models/{name}.json"));
        model(&format!("HuggingFaceTB/{name}"), &config);
    }
    model("Qwen/Qwen2.5-0.5B", &read("docs/models/Qwen2.5-0.5B.json"));
    // Of the same design and much smaller.
    let moe = read("crates/frugl-train/tests/qwen3_moe_config.json");
    model("Qwen/Qwen3-30B-A3B", &moe);
    let tiny = read("examples/tiny/tiny.frugl").replace("steps     200;", "steps     20;");
    std::fs::write(dir.join("examples/tiny/tiny.frugl"), &tiny).unwrap();
    // The two lines that the guide tells the reader to change.
    let tune = tiny;
    let tune = tune.replace(
        "model     GPT2;",
        "model     GPT2 from \"tiny.ck\";\n  freeze    wte, wpe, ln*, qkv_*;",
    );
    std::fs::write(dir.join("examples/tiny/tune.frugl"), tune).unwrap();

    let bin = Path::new(FRUGL).parent().unwrap().display();
    let path = format!("{bin}:{}", std::env::var("PATH").unwrap());
    let guide: Vec<(String, Block)> = (guide().into_iter())
        .flat_map(|page| {
            let all = blocks(&read(&page)).into_iter();
            all.map(move |b| (page.clone(), b))
        })
        .collect();
    for (part, needs) in NEEDS {
        let used = guide
            .iter()
            .any(|(_, b)| b.command && b.text.contains(part));
        assert!(
            used,
            "no block of the guide has {part:?}, which needs {needs}"
        );
    }
    let (mut ran, mut wrong) = (0, Vec::new());
    for (i, (page, block)) in guide.iter().enumerate().filter(|(_, (_, b))| b.command) {
        if NEEDS.iter().any(|(part, _)| block.text.contains(part)) {
            continue;
        }
        // The guide shows the output after the commands or in the next block.
        let next = (guide.get(i + 1)).filter(|(p, b)| p == page && !b.command);
        let next = next.map(|(_, b)| b);
        let next = next.filter(|b| b.line < block.line + block.text.lines().count() + 4);
        let shown = next.map_or(String::new(), |b| b.text.clone()) + &block.text;
        let commands: Vec<&str> = block.text.lines().filter(|l| runs(l)).collect();
        let out = Command::new("sh")
            .args(["-ec", &commands.join("\n")])
            .current_dir(&dir)
            .env("PATH", &path)
            .env("XDG_CACHE_HOME", dir.join("cache"))
            .env("HF_HUB_OFFLINE", "1")
            .env_remove("HF_HOME")
            .output()
            .unwrap();
        let said = String::from_utf8_lossy(&out.stderr);
        // Without a model from Hugging Face or without clang for `--target web`.
        if said.contains("HF_HUB_OFFLINE is set") || said.contains("wasm-ld") {
            continue;
        }
        ran += 1;
        let fails = shown.lines().any(|l| l.starts_with("error: "));
        if out.status.success() == fails {
            let line = block.line;
            wrong.push(format!("{page}:{line}:\n{}{said}", block.text));
        }
    }
    assert!(
        wrong.is_empty(),
        "These blocks do not do what the guide says. Correct them, or say in NEEDS \
         what they need:\n{}",
        wrong.join("\n")
    );
    assert!(ran > 12, "{ran}");
    std::fs::remove_dir_all(&dir).unwrap();
}

/// The page on one shortcut shows what frugl prints and the C that it writes.
#[cfg(unix)]
#[test]
fn the_page_on_a_shortcut_shows_the_output() {
    let dir = frugl_codegen_c::new_temp_dir("test-shortcut").unwrap();
    let page = blocks(&read("docs/checked-shortcuts.md"));
    std::fs::write(dir.join("exp.fgir"), &page[0].text).unwrap();
    let bin = Path::new(FRUGL).parent().unwrap().display();
    let path = format!("{bin}:{}", std::env::var("PATH").unwrap());
    let mut ran = 0;
    for (i, block) in page.iter().enumerate().filter(|(_, b)| b.command) {
        if block.text.contains("cargo") {
            continue;
        }
        let out = Command::new("sh")
            .args(["-ec", &block.text])
            .current_dir(&dir)
            .env("PATH", &path)
            .output()
            .unwrap();
        let (out, line) = (String::from_utf8(out.stdout).unwrap(), block.line);
        assert!(out.ends_with(&page[i + 1].text), "line {line}: {out}");
        ran += 1;
    }
    assert_eq!(ran, 4);
    std::fs::remove_dir_all(&dir).unwrap();
}
