//! Parse and print round trips.

use frugl_front::{parse, print};
use std::path::Path;

/// Checks that printing `src` gives the golden file and that the printed
/// form parses and prints back to itself. Set `FRUGL_BLESS=1` to rewrite
/// the golden file.
fn golden(example: &str, golden: &str) {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let src = std::fs::read_to_string(root.join("../..").join(example)).unwrap();
    let printed = print(&parse(&src).unwrap());
    let path = root.join("tests/golden").join(golden);
    if std::env::var_os("FRUGL_BLESS").is_some() {
        std::fs::write(&path, &printed).unwrap();
    }
    let want = std::fs::read_to_string(&path).unwrap();
    assert_eq!(printed, want, "{golden} differs, rerun with FRUGL_BLESS=1");
    assert_eq!(print(&parse(&printed).unwrap()), printed);
}

#[test]
fn tiny_round_trips() {
    golden("examples/tiny/tiny.frugl", "tiny.frugl");
}

#[test]
fn gpt2_round_trips() {
    golden("examples/gpt2-124m/gpt2.frugl", "gpt2.frugl");
}

/// Notepad may write a mark at the start of a UTF-8 file.
#[test]
fn a_mark_at_the_start_is_skipped() {
    let printed = print(&parse("\u{feff}const X = 1;").unwrap());
    assert_eq!(printed, "const X = 1;\n");
}

/// Prints the expression in `const X = ...;`.
fn expr(src: &str) -> String {
    let p = print(&parse(&format!("const X = {src};")).unwrap());
    p.trim_start_matches("const X = ")
        .trim_end_matches(";\n")
        .to_string()
}

#[test]
fn printer_keeps_needed_parentheses_only() {
    let cases = [
        ("(a + b) * c", "(a + b) * c"),
        ("a + (b * c)", "a + b * c"),
        ("a - (b - c)", "a - (b - c)"),
        ("(a - b) - c", "a - b - c"),
        ("-x ** 2", "-x ** 2"),
        ("(-x) ** 2", "(-x) ** 2"),
        ("2 ** 3 ** 2", "2 ** 3 ** 2"),
        ("(2 ** 3) ** 2", "(2 ** 3) ** 2"),
        ("2 ** -1", "2 ** -1"),
        ("-(x as f32)", "-(x as f32)"),
        ("-x as bf16 * y", "-x as bf16 * y"),
        ("(a + b) as f16", "(a + b) as f16"),
        ("(p @ v).permute(0, 2, 1, 3)", "(p @ v).permute(0, 2, 1, 3)"),
        ("x @ w.T + b", "x @ w.T + b"),
        ("(a < b)", "a < b"),
        ("x[:, :, 0:C]", "x[:, :, 0:C]"),
        ("x[1:, :2, l]", "x[1:, :2, l]"),
        ("f(x, classes = V)", "f(x, classes = V)"),
        ("1e-5 + 0.5 + 3", "1e-5 + 0.5 + 3"),
        ("(l % 4) * 2", "l % 4 * 2"),
        ("(l + 1) % 2", "(l + 1) % 2"),
        ("l % (2 * k)", "l % (2 * k)"),
        ("(a and b) or c", "a and b or c"),
        ("a and (b or c)", "a and (b or c)"),
        ("not (a < b)", "not a < b"),
        ("(not a) and b", "not a and b"),
        ("not (a and b)", "not (a and b)"),
        ("l % 4 == 3 or l == L - 1", "l % 4 == 3 or l == L - 1"),
        ("f(not x, y)", "f(not x, y)"),
    ];
    for (src, want) in cases {
        assert_eq!(expr(src), want, "{src}");
        assert_eq!(expr(want), want, "{want} is not stable");
    }
}

#[test]
fn ranges_and_member_access_lex_apart() {
    // `0..L` is a range, `0.5` a float and `x.T` a field.
    let p = print(
        &parse("fn f(x: f32[2, 2]) -> f32[2, 2] { for l in 0..L { } return x.T * 0.5; }").unwrap(),
    );
    assert_eq!(
        p,
        "fn f(x: f32[2, 2]) -> f32[2, 2] {\n  for l in 0..L {\n  }\n  return x.T * 0.5;\n}\n"
    );
}

#[test]
fn if_round_trips() {
    let src = "fn f(x: f32[2]) -> f32[2] {\n  var y = x;\n  if L % 2 == 0 {\n    y = y * 2.0;\n  } else if not L > 3 {\n    y = y;\n  } else {\n    for l in 0..L {\n      if l == 1 {\n        y = -y;\n      }\n    }\n  }\n  return y;\n}\n";
    assert_eq!(print(&parse(src).unwrap()), src);
}

#[test]
fn gradient_clauses_round_trip() {
    let src = "train t {\n  clip_grad_norm 1.0;\n  accumulate 4;\n}\n";
    assert_eq!(print(&parse(src).unwrap()), src);
}

#[test]
fn grpo_clauses_round_trip() {
    let src = "train t {\n  reward \"python3 -I reward.py --serve\";\n  sample group 8, tokens 2 * 100, temperature 1.0;\n}\n";
    assert_eq!(print(&parse(src).unwrap()), src);
    assert!(parse("train t {\n  sample;\n}\n").is_err());
    assert!(parse("train t {\n  reward python3;\n}\n").is_err());
}

#[test]
fn optimizer_groups_round_trip() {
    let src = "train t {\n  optimizer AdamW(lr = 0.001, wd = 0.1) with wd = 0 for ln*, *_b with lr = 0.01, b2 = 0.9 for wte;\n}\n";
    assert_eq!(print(&parse(src).unwrap()), src);
    // `*` joins the names next to it, but not across a space.
    let spaced = "train t {\n  optimizer AdamW(lr = 0.001) with wd = 0 for ln *;\n}\n";
    assert!(parse(spaced).is_err());
}

#[test]
fn muon_round_trips() {
    golden("examples/muon/muon.frugl", "muon.frugl");
}

#[test]
fn groups_with_another_optimizer_round_trip() {
    let src = "train t {\n  optimizer AdamW(lr = 0.003) with Muon(lr = 0.02, mu = 0.9) for *_w with wd = 0 for *_b;\n}\n";
    assert_eq!(print(&parse(src).unwrap()), src);
}

#[test]
fn freeze_round_trips() {
    let src = "train t {\n  freeze wte, *_w, ln*;\n}\n";
    assert_eq!(print(&parse(src).unwrap()), src);
    assert!(parse("train t {\n  freeze;\n}\n").is_err());
}

#[test]
fn tensor_names_of_params_round_trip() {
    let src = "model M {\n  param w: f32[2, 3] = normal(0.02) from \"layers.{}.w\";\n  param b: f32[3] = zeros;\n}\n";
    assert_eq!(print(&parse(src).unwrap()), src);
}

#[test]
fn default_arguments_round_trip() {
    let src = "fn f(x: f32[2], scale: f32 = 1.0) -> f32[2] {\n  return x * scale;\n}\n";
    assert_eq!(print(&parse(src).unwrap()), src);
}
