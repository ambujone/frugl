//! The formatter: on every program of the repo, on random programs and on
//! both with their spaces, line breaks and comments thrown about.

mod common;

use common::{Rng, repo};
use frugl_front::{compile, format, parse, print};

/// `src` without its spaces and with a mark for each blank line that the
/// formatter keeps.
fn bones(src: &str) -> String {
    let mut out = String::new();
    let mut blank = false;
    let mut comment = false;
    for line in src.lines() {
        let line: String = line.split_whitespace().collect();
        if line.is_empty() {
            blank = true;
            continue;
        }
        // `else` joins the `}` before it, but `else = ...` sets a value.
        let joined = line.starts_with("else") && !line[4..].starts_with('=') && out.ends_with('}');
        let first = !line.starts_with(['}', '{', ';', ',']) && !joined;
        let opens = out.is_empty() || out.ends_with('{') && !comment;
        if blank && first && !opens {
            out.push('¶');
        }
        out += &line;
        comment = line.contains("//");
        blank = false;
    }
    out
}

/// Checks all that `frugl fmt` promises and returns the formatted program.
fn check(src: &str) -> String {
    let out = format(src).unwrap_or_else(|d| panic!("{}", d.render("random", src)));
    let again = format(&out).unwrap_or_else(|d| panic!("{}\n{out}", d.render("again", &out)));
    assert_eq!(out, again, "not stable, from\n{src}");
    assert_eq!(bones(src), bones(&out), "from\n{src}\nto\n{out}");
    let tree = |s: &str| print(&parse(s).unwrap());
    assert_eq!(tree(src), tree(&out), "from\n{src}\nto\n{out}");
    assert!(!out.contains("\n\n\n") && !out.starts_with('\n'), "{out}");
    assert!(out.lines().all(|l| l.trim_end() == l), "{out}");
    assert!(out.is_empty() || out.ends_with('\n') && !out.ends_with("\n\n"));
    out
}

/// The graphs of a program without the places in its text, or its errors.
fn graphs(src: &str) -> String {
    let text = |mut g: frugl_ir::Graph| {
        g.nodes.iter_mut().for_each(|n| n.origin.span = None);
        frugl_ir::text::print(&g)
    };
    match compile(src) {
        Ok(m) => text(m.graph) + &m.step.map(|s| text(s.graph)).unwrap_or_default(),
        Err(errs) => errs.iter().map(|d| d.message.clone() + "\n").collect(),
    }
}

/// Random spaces.
trait Spaces {
    fn space(&mut self, calm: u64) -> &'static str;
}

impl Spaces for Rng {
    /// Spaces, line breaks and comments. One in `calm` places gets more than
    /// a space.
    fn space(&mut self, calm: u64) -> &'static str {
        if self.below(calm) > 0 {
            return " ";
        }
        self.pick(&[
            "   ",
            "\t",
            "\n",
            "\n    ",
            "\n\n",
            "\n \n\n\n ",
            " // a note\n",
            "// { a note ; }\n",
            "\n // above\n",
            "      // one\n      // two\n",
            "\n\n// apart\n\n\n// again\n",
        ])
    }
}

/// `src` with other spaces between its tokens.
fn scramble(src: &str, rng: &mut Rng, calm: u64) -> String {
    let mut out = String::new();
    for line in src.lines() {
        let mut quoted = false;
        let mut rest = line.chars().peekable();
        while let Some(c) = rest.next() {
            quoted ^= c == '"';
            if c == '/' && rest.peek() == Some(&'/') && !quoted {
                out.push(c);
                out.extend(rest.by_ref());
            } else if c == ' ' && !quoted {
                // A comment right after a `/` would be another comment.
                match out.ends_with('/') {
                    true => out.push(' '),
                    false => out += rng.space(calm),
                }
            } else if "()[]{},;".contains(c) && !quoted {
                for part in [None, Some(c), None] {
                    match part {
                        Some(c) => out.push(c),
                        None if rng.below(calm) == 0 => out += rng.space(1),
                        None => {}
                    }
                }
            } else {
                out.push(c);
            }
        }
        out.push('\n');
    }
    out
}

#[test]
fn every_program_of_the_repo() {
    for (path, src) in repo() {
        let out = check(&src);
        assert_eq!(graphs(&src), graphs(&out), "{}", path.display());
    }
}

#[test]
fn programs_of_the_repo_with_other_spaces() {
    for (k, (path, src)) in repo().into_iter().enumerate() {
        for seed in 0..12 {
            let calm = [1, 4, 40][seed % 3];
            let mixed = scramble(&src, &mut Rng((k * 100 + seed) as u64), calm);
            let out = check(&mixed);
            // The tree is the same, so one graph for each file is enough.
            if seed == 0 {
                assert_eq!(graphs(&src), graphs(&out), "{}", path.display());
            }
        }
    }
}

/// A random expression, nested at most `depth` times.
fn expr(rng: &mut Rng, depth: u64) -> String {
    let name = |rng: &mut Rng| rng.pick(&["x", "m.w", "C", "loss", "steps"]).to_string();
    if depth == 0 {
        return match rng.below(4) {
            0 => rng.pick(&["1", "0.5", "1e-5", "64"]).to_string(),
            _ => name(rng),
        };
    }
    let e = |rng: &mut Rng| expr(rng, depth - 1);
    match rng.below(11) {
        0 => format!("(-{})", e(rng)),
        1 => format!(
            "{} ( {} , axis = {} )",
            rng.pick(&["f", "sum"]),
            e(rng),
            e(rng)
        ),
        2 => format!("({}).g({},)", e(rng), e(rng)),
        3 => format!("{}[:, {} : , l, :{}]", name(rng), e(rng), e(rng)),
        4 => format!("({} as f32)", e(rng)),
        5 => format!("({}).T", e(rng)),
        6 => format!("({}*{} / {})", name(rng), name(rng), e(rng)),
        7 => format!("({} {} -{})", e(rng), rng.pick(&["<", "==", ">="]), e(rng)),
        8 => format!("(not {})", e(rng)),
        9 => format!("({} {} {})", e(rng), rng.pick(&["and", "or"]), e(rng)),
        _ => {
            let op = rng.pick(&["+", "-", "*", "/", "%", "@", "**"]);
            format!("({}) {op} ({})", e(rng), e(rng))
        }
    }
}

fn ty(rng: &mut Rng) -> String {
    rng.pick(&[
        "f32",
        "f32[..N, 3*C]",
        "i32[B, T]",
        "M",
        "int",
        "f32[C / 2]",
    ])
    .to_string()
}

fn stmts(rng: &mut Rng, depth: u64) -> String {
    let mut out = String::new();
    for _ in 0..rng.below(4) {
        out += &match rng.below(5) {
            0 => format!("let a : {} = {} ;", ty(rng), expr(rng, 2)),
            1 => format!("var long_name = {} ;", expr(rng, 3)),
            2 if depth > 0 => format!(
                "for l in {}..{} {{ {} }}",
                expr(rng, 1),
                expr(rng, 1),
                stmts(rng, depth - 1)
            ),
            3 if depth > 0 => {
                let block = |rng: &mut Rng| format!("{{ {} }}", stmts(rng, depth - 1));
                let mut s = format!("if {} {}", expr(rng, 1), block(rng));
                for _ in 0..rng.below(3) {
                    s += &format!(" else if {} {}", expr(rng, 1), block(rng));
                }
                if rng.below(2) == 0 {
                    s += &format!(" else {}", block(rng));
                }
                s
            }
            _ => format!("x = {} ;", expr(rng, 3)),
        };
        out.push(' ');
    }
    out + "return " + &expr(rng, 2) + " ; "
}

fn item(rng: &mut Rng) -> String {
    match rng.below(6) {
        0 | 1 => format!("const {} = {} ;", rng.pick(&["A", "Long"]), expr(rng, 1)),
        2 => {
            let mut s = "model M { ".to_string();
            for _ in 0..rng.below(5) {
                let from = rng.pick(&["", "from \"a//{}.w\" "]);
                let name = rng.pick(&["w", "norm_w"]);
                s += &format!("param {name} : {} = {} {from}; ", ty(rng), expr(rng, 1));
            }
            s + "}"
        }
        3 => format!(
            "fn f [ ..N , C ] ( x : {} , y : {} ) -> {} {{ {} }}",
            ty(rng),
            ty(rng),
            ty(rng),
            stmts(rng, 2)
        ),
        4 => format!(
            "optimizer O ( lr : f32 , wd : f32 = -0.1 ) {{ state m = zeros ; \
             step [ R ] ( p : f32[R] , g , t ) {{ {} }} }}",
            stmts(rng, 1)
        ),
        _ => {
            let e = |rng: &mut Rng| expr(rng, 1);
            let all = [
                "model M from \"m.bin\" ;".to_string(),
                format!("data train = f({}) , v = g({}) ;", e(rng), e(rng)),
                format!("loss ({}) + {} ;", e(rng), e(rng)),
                format!(
                    "optimizer O(lr = {}) with wd = 0 for ln*, *_b, a*b* with P(lr = 1) for * ;",
                    e(rng)
                ),
                "freeze ln*, *_w ;".into(),
                format!("clip_grad_norm {} ;", e(rng)),
                format!("eval every ({}) on v batches -{} ;", e(rng), e(rng)),
                rng.pick(&["budget none ;", "budget 64MiB ;", "budget 1.5 GiB ;"])
                    .into(),
                "allow store bf16 for activations , store int8 for optimizer ;".into(),
                "store q4 for frozen except a , q8 for b , fp4 for c , d ;".into(),
                "reward \"python3 r.py\" ;".into(),
                format!("sample group 8 , tokens ({}) ;", e(rng)),
            ];
            let some: Vec<String> = all.into_iter().filter(|_| rng.below(2) == 0).collect();
            format!("train t {{ {} }}", some.join(" "))
        }
    }
}

#[test]
fn random_programs() {
    for seed in 0..3000 {
        let mut rng = Rng(seed);
        let items: Vec<String> = (0..1 + rng.below(5)).map(|_| item(&mut rng)).collect();
        let calm = [1, 3, 10, 100][seed as usize % 4];
        check(&scramble(&items.join("\n"), &mut rng, calm));
    }
}

/// Formats `src` and compares with `want`, which has to stay as it is.
fn formats(src: &str, want: &str) {
    assert_eq!(check(src), want);
    assert_eq!(check(want), want);
}

#[test]
fn one_style() {
    formats(
        "\n\nfn f[..N,I](x:f32[..N,I],w:f32[I ,I])->f32[..N,I]\n{let a=-x@w . T;\n\n\n// note\nreturn a*a+2*a ** -1;}\n",
        "fn f[..N, I](x: f32[..N, I], w: f32[I, I]) -> f32[..N, I] {\n  let a = -x @ w.T;\n\n  // note\n  return a*a + 2*a ** -1;\n}\n",
    );
    formats(
        "fn relu(x: f32[2]) -> f32[2] {return max(x,0.0);}",
        "fn relu(x: f32[2]) -> f32[2] { return max(x, 0.0); }\n",
    );
    formats(
        "fn f(x:f32[2],scale:f32=1.0)->f32[2]{return x*scale;}",
        "fn f(x: f32[2], scale: f32 = 1.0) -> f32[2] { return x*scale; }\n",
    );
    formats("model M { }", "model M {}\n");
    formats("", "");
    formats("// alone", "// alone\n");
}

#[test]
fn tables_line_up() {
    formats(
        "model M {\nparam w: f32[2,3] = ones;\nparam norm_w: f32[3] = zeros from \"n\";\n}\n",
        "model M {\n  param w:      f32[2, 3] = ones;\n  param norm_w: f32[3]    = zeros from \"n\";\n}\n",
    );
    formats(
        "train t {\nmodel M;\ndata train = tokens(\"a\", B, T),\nval = tokens(\"b\", B, T);\naccumulate 4;\n}\n",
        "train t {\n  model     M;\n  data      train = tokens(\"a\", B, T),\n            val   = tokens(\"b\", B, T);\n  accumulate 4;\n}\n",
    );
    // Short values may share a line.
    formats(
        "fn f(x: M) {\nlet a = x; let b = x; return b;\n}\n",
        "fn f(x: M) {\n  let a = x;  let b = x;\n  return b;\n}\n",
    );
    // More spaces than one before a `=` ask for a table.
    formats(
        "fn f(x: M) {\n  let a  = x;\n  let long = x;\n  let b = x;\n  return b;\n}\n",
        "fn f(x: M) {\n  let a    = x;\n  let long = x;\n  let b    = x;\n  return b;\n}\n",
    );
    formats(
        "const A = 1; const B = 2;\nconst Long = 1; const C = 2;\n",
        "const A = 1;  const B = 2;\nconst Long = 1;  const C = 2;\n",
    );
    formats(
        "const A = 1;     const B = 2;\nconst Long = 1;  const C = 2;\n",
        "const A = 1;     const B = 2;\nconst Long = 1;  const C = 2;\n",
    );
}

#[test]
fn statements_over_several_lines() {
    formats(
        "fn f(\nx: M,\ny: M\n) {\nlet s = x\n+ y;\nlet t = g(\nx,\nh(\ny\n)\n);\nreturn max(s,\nt)\n- t;\n}\n",
        "fn f(\n  x: M,\n  y: M\n) {\n  let s = x\n        + y;\n  let t = g(\n    x,\n    h(\n      y\n    )\n  );\n  return max(s,\n             t)\n       - t;\n}\n",
    );
}

/// `} else {` stays on one line and `and` and `or` start a line as the
/// other operators do.
#[test]
fn choices() {
    formats(
        "fn f(x: M) {\nvar h = x;\nif L % 2 == 0 and not L == 2\n{ h = h; }\nelse if L > 1 {\nh = x;\n}\nelse { h = x; }\nlet c = L % 4 == 3\nor L == 1;\nreturn h;\n}\n",
        "fn f(x: M) {\n  var h = x;\n  if L % 2 == 0 and not L == 2 { h = h; } else if L > 1 {\n    h = x;\n  } else { h = x; }\n  let c = L % 4 == 3\n       or L == 1;\n  return h;\n}\n",
    );
    // A value named `else` after a block keeps its own line.
    let named = "fn f(x: M) {\n  var else = x;\n  for i in 0..2 {\n    else = else * 2.0;\n  }\n  else = else + x;\n  return else;\n}\n";
    formats(named, named);
    // A value named `or` at the start of a line is no operator.
    formats(
        "fn f(or: M) {\nlet a = 1 +\nor;\nreturn a;\n}\n",
        "fn f(or: M) {\n  let a = 1 +\n          or;\n  return a;\n}\n",
    );
}

#[test]
fn comments_stay_in_their_column() {
    let kept = "const A = 1;      // one\n                  // more\nconst B = 2;      // two\n";
    formats(kept, kept);
    formats("const A=1 ;// one\n", "const A = 1; // one\n");
    // They move together when the code takes their place.
    formats(
        "const A = 1; // one\nconst B=100; // two\n",
        "const A = 1;   // one\nconst B = 100; // two\n",
    );
}

/// An editor on Windows may write a mark first and `\r\n`.
#[test]
fn windows_files() {
    let out = format("\u{feff}const A=1;  // one\r\n\r\n\r\nconst B=2;\r\n").unwrap();
    assert_eq!(out, "const A = 1; // one\r\n\r\nconst B = 2;\r\n");
}

#[test]
fn a_program_that_does_not_parse_gives_its_error() {
    let d = format("const A = ;").unwrap_err();
    assert_eq!(d.message, "expected an expression, found `;`");
}
