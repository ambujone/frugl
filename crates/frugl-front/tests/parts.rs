//! The parts that come with frugl.

use frugl_front::{PARTS, compile, compile_fn, render_all};
use frugl_ir::{Graph, text};

/// Calls each function that comes with frugl and trains with its optimizer.
const USES: &str = "\
model M { param w: f32[8, 8] = normal(0.5); }
fn use_linear(x: f32[2, 3, 4], w: f32[5, 4]) -> f32[2, 3, 5] { return linear(x, w); }
fn use_norm(x: f32[2, 3, 4], w: f32[4]) -> f32[2, 3, 4] { return norm(x, w); }
fn use_gelu(x: f32[2, 3]) -> f32[2, 3] { return gelu(x); }
fn use_attention(q: f32[2, 3, 8], k: f32[2, 3, 8], v: f32[2, 3, 8]) -> f32[2, 3, 8] {
  return attention(q, k, v, 2);
}
train uses {
  model     M;
  data      train = tokens(\"a.txt\", 2, 3);
  loss      mean(cross_entropy(model.w[batch.idx], batch.tgt));
  optimizer AdamW(lr = 0.1);
}
";

/// The graph without the places in the source that its nodes come from.
fn plain(g: &Graph) -> String {
    let text = text::print(g);
    let lines = text
        .lines()
        .map(|l| l.split(" loc(").next().unwrap().to_string() + "\n");
    lines.collect()
}

/// What each part computes in `src`, which has the functions and the train
/// block of [`USES`].
fn graphs(src: &str) -> String {
    let mut out = String::new();
    for name in ["linear", "norm", "gelu", "attention"] {
        let f = compile_fn(src, &format!("use_{name}"))
            .unwrap_or_else(|e| panic!("{}", render_all(&e, "t.frugl", src)));
        out += &format!("// {name}\n{}\n", plain(&f.graph));
    }
    let step = compile(src).unwrap().step.unwrap();
    out + &format!("// AdamW\n{}", plain(&step.graph))
}

/// Programs rely on what a part computes. If this test fails, undo the
/// change and give the new version a name of its own. The file has no
/// `FRUGL_BLESS` on purpose.
#[test]
fn what_a_part_computes_never_changes() {
    assert_eq!(graphs(USES), include_str!("golden/parts.fgir"));
}

/// The text that `frugl parts NAME` prints is the part: a program that has
/// it computes the same.
#[test]
fn a_copied_part_computes_the_same() {
    for (name, part) in PARTS {
        assert_eq!(graphs(&format!("{part}{USES}")), graphs(USES), "{name}");
    }
}

/// Errors and times name lines that the user can change.
#[test]
fn the_ops_of_a_part_belong_to_the_call() {
    let calls = [
        ("linear", "linear(x, w)"),
        ("norm", "norm(x, w)"),
        ("gelu", "gelu(x)"),
        ("attention", "attention(q, k, v, 2)"),
    ];
    for (name, call) in calls {
        let g = compile_fn(USES, &format!("use_{name}")).unwrap().graph;
        let at = USES.find(call).unwrap() as u32;
        let own = |n: &&frugl_ir::Node| !n.args.is_empty();
        for n in g.nodes.iter().filter(own) {
            assert_eq!(n.origin.span.unwrap().lo, at, "{name}: {:?}", n.op);
        }
    }
    let step = compile(USES).unwrap().step.unwrap().graph;
    let at = USES.find("AdamW(lr").unwrap() as u32;
    let spans = step.nodes.iter().filter_map(|n| n.origin.span);
    assert!(spans.clone().any(|s| s.lo == at));
    assert!(spans.into_iter().all(|s| (s.hi as usize) <= USES.len()));
}

#[test]
fn a_function_of_the_program_wins() {
    let own = "fn gelu[..S](x: f32[..S]) -> f32[..S] { return x * 2.0; }\n";
    let renamed = format!("{own}{USES}").replace("gelu", "twice");
    let g = |src: &str, name: &str| plain(&compile_fn(src, name).unwrap().graph);
    let got = g(&format!("{own}{USES}"), "use_gelu").replace("gelu", "twice");
    assert_eq!(got, g(&renamed, "use_twice"));
    assert_ne!(got, g(USES, "use_gelu").replace("gelu", "twice"));

    let own = "optimizer AdamW(lr: f32) { step(p, g, t) { p = p - lr * g; } }\n";
    let step = compile(&format!("{own}{USES}")).unwrap().step.unwrap();
    assert!(step.graph.states.is_empty());

    // A name that the program uses for something else is not a part either.
    let e = compile(&format!("const gelu = 3;\n{USES}")).unwrap_err();
    assert_eq!(e[0].message, "`gelu` is a value, not a function");
}

/// No constant and no function of a program changes a part, whatever its
/// name, and no part calls another one.
#[test]
fn a_part_stands_alone() {
    let mut names: Vec<&str> = (PARTS.iter())
        .flat_map(|(_, src)| src.lines().filter(|l| !l.starts_with("//")))
        .flat_map(|l| l.split(|c: char| !(c.is_ascii_alphanumeric() || c == '_')))
        .filter(|w| w.starts_with(|c: char| c.is_ascii_alphabetic()))
        .collect();
    names.sort();
    names.dedup();
    let part = |n: &&str| PARTS.iter().any(|(p, _)| p == n);
    let free = |n: &&str| compile(&format!("const {n} = 3;")).is_ok();
    let consts: String = (names.iter())
        .filter(|n| !part(n) && free(n))
        .map(|n| format!("const {n} = 3;\n"))
        .collect();
    for name in ["keep", "B", "heads", "share", "b1"] {
        assert!(consts.contains(&format!("const {name} = 3;")), "{consts}");
    }
    assert_eq!(graphs(&format!("{consts}{USES}")), graphs(USES));

    for (name, src) in PARTS {
        let others: String = (PARTS.iter().filter(|(p, _)| *p != name))
            .map(|(p, _)| format!("const {p} = 3;\n"))
            .collect();
        compile(&format!("{others}{src}")).unwrap_or_else(|e| panic!("{name}: {e:?}"));
    }
}

/// An error inside a part points to the line that the reader wrote.
#[test]
fn an_error_in_a_part_points_to_the_call() {
    let src = "fn f(x: f32[2, 4, 64]) -> f32[2, 4, 64] {\n  return attention(x, x, x, 5);\n}\n";
    assert_eq!(
        render_all(&compile(src).unwrap_err(), "t.frugl", src),
        "\
t.frugl:2:10: error: `C / heads` is not exact: 64 is not a multiple of 5, pick numbers that divide, or write `floor(C / heads)` to round down, in this call to `attention` with B = 2, T = 4, C = 64, heads = 5
  2 |   return attention(x, x, x, 5);
    |          ^^^^^^^^^^^^^^^^^^^^^
attention (comes with frugl):5:38: note: inside `attention`, `frugl parts attention` prints all of it
  5 |   let q = query.reshape(B, T, heads, C / heads).permute(0, 2, 1, 3);
    |                                      ^^^^^^^^^
"
    );
    let src = "fn f(x: f32[2, 4], w: f32[4, 8]) -> f32[2, 8] {\n  return linear(x, w);\n}\n";
    assert_eq!(
        render_all(&compile(src).unwrap_err(), "t.frugl", src),
        "\
t.frugl:2:20: error: argument `w` of `linear` is f32[4,8]: axis 1 is 8, but `I` = 4
  2 |   return linear(x, w);
    |                    ^
linear (comes with frugl):3:41: note: parameter declared here as `w: f32[O, I]`
  3 | fn linear[..N, I, O](x: f32[..N, I], w: f32[O, I]) -> f32[..N, O] {
    |                                         ^^^^^^^^^
"
    );
}
