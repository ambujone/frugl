//! The frugl code on the pages for people and agents compiles, and what the
//! pages say is an error is one.

use frugl_front::{ClauseKind, Diagnostic, Item, Program, compile, parse, print, render_all};
use std::mem::discriminant;
use std::path::Path;

const LANGUAGE: &str = "docs/language.md";
const SKILL: &str = "docs/skills/frugl/SKILL.md";

/// What a page says frugl does not take: the page, its words, a line with
/// that and the line to write instead. Both lines go into [`body`].
const NOT_IN_FRUGL: &[(&str, &str, &str, &str)] = &[
    (LANGUAGE, "There is no `+=`.", "h += y;", "h = h + y;"),
    (SKILL, "There is no `+=`", "h += y;", "h = h + y;"),
    (
        LANGUAGE,
        "There is no `if` and no `while`.",
        "if 1 == 1 { h = y; }",
        "h = where(x > 0.0, x, y);",
    ),
    (
        SKILL,
        "There is no `if` and no `while`.",
        "if 1 == 1 { h = y; }",
        "h = where(x > 0.0, x, y);",
    ),
    (
        LANGUAGE,
        "There are no `and`, `or` and `not` operators",
        "h = where(x > 0.0 and x < 1.0, x, y);",
        "h = where(x > 0.0, where(x < 1.0, x, y), y);",
    ),
    (
        LANGUAGE,
        "There are no `and`, `or` and `not` operators",
        "h = where(x < 0.0 or x > 1.0, y, x);",
        "h = where(x < 0.0, y, where(x > 1.0, y, x));",
    ),
    (
        LANGUAGE,
        "No `and`, `or`, `not` or `%`.",
        "h = x * (5 % 2);",
        "h = x * (5 - 2 * 2);",
    ),
    (
        LANGUAGE,
        "No `stack`.",
        "let s = stack(x, y, axis = 0);",
        "let s = concat(reshape(x, 1, 2, 4), reshape(y, 1, 2, 4), axis = 0);",
    ),
    (
        LANGUAGE,
        "Calls take positional arguments only.",
        "h = twice(a = x);",
        "h = twice(x);",
    ),
    (
        LANGUAGE,
        "Positional arguments only in calls to your functions",
        "h = twice(a = x);",
        "h = twice(x);",
    ),
    (
        LANGUAGE,
        "`idx + 1` is an error.",
        "let n = idx + 1;",
        "let n = idx as f32 + 1;",
    ),
    (
        LANGUAGE,
        "`7 / 2` is an error, `7 / 2.0` is `3.5`.",
        "h = x * (7 / 2);",
        "h = x * (7 / 2.0);",
    ),
    (
        LANGUAGE,
        "`max(x, 0)` is an error",
        "h = max(x, 0);",
        "h = max(x, 0.0);",
    ),
    (
        LANGUAGE,
        "Every dim is given: there is no `-1`.",
        "let r = reshape(x, -1);",
        "let r = reshape(x, 8);",
    ),
    (
        LANGUAGE,
        "There is no `sigmoid` and no `relu`. `relu(x)` is `max(x, 0.0)`.",
        "h = relu(x);",
        "h = max(x, 0.0);",
    ),
];

/// A program with `line` in the body of a function.
fn body(line: &str) -> String {
    format!(
        "fn twice(a: f32[2, 4]) -> f32[2, 4] {{ return 2.0 * a; }}\n\
         fn f(x: f32[2, 4], y: f32[2, 4], idx: i32[2, 4]) -> f32[2, 4] {{\n  \
         var h = x;\n  {line}\n  return h;\n}}\n"
    )
}

fn read(file: &str) -> String {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .join(file);
    std::fs::read_to_string(path).unwrap()
}

/// The text of `page` on one line, without the breaks that wrap it.
fn unwrapped(page: &str) -> String {
    page.split_whitespace().collect::<Vec<_>>().join(" ")
}

#[test]
fn what_the_pages_say_is_missing_is_missing() {
    for (file, words, wrong, right) in NOT_IN_FRUGL {
        assert!(
            unwrapped(&read(file)).contains(words),
            "{file} no longer says \"{words}\". Change or remove its row in NOT_IN_FRUGL."
        );
        assert!(
            compile(&body(wrong)).is_err(),
            "frugl now takes `{wrong}`, but {file} says \"{words}\". Change that on the page and \
             remove the row in NOT_IN_FRUGL."
        );
        if let Err(e) = compile(&body(right)) {
            let out = render_all(&e, file, &body(right));
            panic!("`{right}` has to compile, as {file} says \"{words}\":\n{out}");
        }
    }
}

/// A block of code of a page: the line of its first line, what follows the
/// backticks and its text.
struct Block {
    line: usize,
    tag: String,
    text: String,
}

fn blocks(page: &str) -> Vec<Block> {
    let (mut all, mut open) = (Vec::new(), None::<Block>);
    for (i, l) in page.lines().enumerate() {
        match (l.strip_prefix("```"), &mut open) {
            (Some(_), Some(_)) => all.extend(open.take()),
            (Some(tag), None) => {
                open = Some(Block {
                    line: i + 2,
                    tag: tag.to_string(),
                    text: String::new(),
                })
            }
            (None, Some(b)) => b.text += &format!("{l}\n"),
            (None, None) => {}
        }
    }
    assert!(open.is_none(), "a block has no end");
    all
}

/// The tiny GPT that trains with AdamW and Muon. Its names are those that the
/// parts of programs on the pages use.
fn frame() -> Program {
    parse(&read("examples/muon/muon.frugl")).unwrap()
}

/// [`frame`] with the clauses of `text` in place of its own.
fn with_clauses(text: &str) -> Result<String, Diagnostic> {
    let part = parse(&format!("train part {{\n{text}}}\n"))?;
    let [Item::Train(part)] = &part.items[..] else {
        panic!("one train block")
    };
    let mut frame = frame();
    let Some(Item::Train(train)) = frame.items.last_mut() else {
        panic!("muon.frugl ends with its train block")
    };
    let new = |c: &ClauseKind| {
        part.clauses
            .iter()
            .any(|p| discriminant(&p.kind) == discriminant(c))
    };
    train.clauses.retain(|c| !new(&c.kind));
    train.clauses.extend(part.clauses.iter().cloned());
    Ok(print(&frame))
}

/// [`frame`] with the items of `part` in place of its own of these names.
fn with_items(part: &Program) -> String {
    let mut frame = frame();
    // A program has one `train` block, whatever its name.
    let train = |i: &Item| matches!(i, Item::Train(_));
    let same = |a: &Item, b: &Item| a.name().name == b.name().name || (train(a) && train(b));
    let new = |i: &Item| part.items.iter().any(|p| same(p, i));
    frame.items.retain(|i| !new(i));
    frame.items.splice(0..0, part.items.iter().cloned());
    print(&frame)
}

/// Calls of the functions of `part` with shape variables, whose bodies the
/// compiler checks only in a call. `..N` is two axes and each other name 4.
fn calls(part: &Program) -> String {
    let mut out = String::new();
    for item in &part.items {
        let Item::Fn(f) = item else { continue };
        if f.generics.is_empty() {
            continue;
        }
        let one = Program {
            items: vec![item.clone()],
        };
        let text = print(&one);
        let (vars, rest) = text.split_once("](").unwrap();
        let (mut params, _) = (rest.split_once(')'))
            .map(|(p, r)| (p.to_string(), r))
            .unwrap();
        for var in vars.split_once('[').unwrap().1.split(", ") {
            let size = if var.starts_with("..") { "2, 4" } else { "4" };
            for end in [",", "]"] {
                for start in ["[", " "] {
                    params = params.replace(
                        &format!("{start}{var}{end}"),
                        &format!("{start}{size}{end}"),
                    );
                }
            }
        }
        let args: Vec<&str> = f.params.iter().map(|p| &*p.name.name).collect();
        let (name, args) = (&f.name.name, args.join(", "));
        out += &format!("fn call_{name}({params}) {{ return {name}({args}); }}\n");
    }
    out
}

/// Compiles a block marked `frugl`. A block that starts with spaces is some
/// clauses of a `train` block. One that starts with `let` or `var` is
/// statements of a function that reads `qkv` and `x`. Any other block is
/// whole items, which compile alone or next to the rest of the tiny GPT. An
/// optimizer without its own `train` block always runs there, as only a param
/// shows what its `step` does.
fn check(text: &str) -> Result<(), String> {
    let shown = |src: &str, e: Vec<Diagnostic>| render_all(&e, "block", src);
    let run = |src: &str| compile(src).map(|_| ()).map_err(|e| shown(src, e));
    if text.starts_with(' ') {
        return run(&with_clauses(text).map_err(|e| shown(text, vec![e]))?);
    }
    let inside = format!(
        "fn part(qkv: f32[B, T, 3*C], x: f32[B, T, C]) -> f32[B, T, C] {{\n{text}return x;\n}}\n"
    );
    let text = match text.split_whitespace().next() {
        Some("let" | "var") => &inside,
        _ => text,
    };
    let part = parse(text).map_err(|e| shown(text, vec![e]))?;
    let framed = with_items(&part);
    let has = |f: fn(&Item) -> bool| part.items.iter().any(f);
    if has(|i| matches!(i, Item::Optimizer(_))) && !has(|i| matches!(i, Item::Train(_))) {
        run(&framed)?;
    }
    run(&format!("{text}{}", calls(&part)))
        .or_else(|e| run(&framed).map_err(|f| format!("{e}\nnext to the rest of a program:\n{f}")))
}

#[test]
fn the_code_on_the_pages_compiles() {
    let mut seen = 0;
    for file in [LANGUAGE, SKILL] {
        let page = blocks(&read(file));
        for (i, b) in page.iter().enumerate() {
            let at = format!("{file}:{}", b.line);
            if b.tag != "frugl" {
                let first = b.text.split_whitespace().next().unwrap_or("");
                let code = [
                    "const",
                    "model",
                    "fn",
                    "optimizer",
                    "train",
                    "//",
                    "let",
                    "var",
                ];
                assert!(
                    !code.contains(&first),
                    "{at}: start this block with ```frugl"
                );
                continue;
            }
            seen += 1;
            // The block after a program with a mistake is what frugl says.
            let says = page.get(i + 1).filter(|n| n.text.starts_with("error: "));
            match (compile(&b.text), says) {
                (_, None) => check(&b.text).unwrap_or_else(|e| panic!("{at}: {e}")),
                (Ok(_), Some(_)) => panic!("{at}: this has no error any more"),
                (Err(e), Some(says)) => {
                    let mut text = format!("error: {}\n", e[0].message);
                    text.extend(e[0].notes.iter().map(|n| format!("note: {}\n", n.message)));
                    assert_eq!(text, says.text, "{at}");
                }
            }
        }
    }
    assert!(seen > 25, "{seen}");
}

/// The check sees a mistake in each kind of block.
#[test]
fn a_mistake_in_a_block_is_found() {
    for bad in [
        "fn f(x: f32[4]) -> f32[3] { return x; }\n",
        "fn f[..S](x: f32[..S]) -> f32[..S] { return sigmoid(x); }\n",
        "fn forward(m: GPT2, idx: i32[B, T]) -> f32[B, T, Vp] { return m.wte; }\n",
        "optimizer Muon(lr: f32) { step[M, N](p: f32[M, N], g, t) { p = p - lr * (g @ g); } }\n",
        "  freeze nothing;\n",
        "let q: f32[B, T] = qkv[:, :, 0];\nlet h: f32[B, C] = q;\n",
        "  steps many;\n",
    ] {
        assert!(check(bad).is_err(), "{bad}");
    }
}
