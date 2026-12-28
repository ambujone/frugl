//! The pages lead somewhere: every link between them and every link to them
//! from the code has its file and its heading.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Component, Path, PathBuf};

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
