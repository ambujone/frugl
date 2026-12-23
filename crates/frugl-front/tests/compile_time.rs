//! Choices made at compile time: `%` on integers. Each new form must lower
//! to the graph of a program that writes the same thing without it.

use frugl_front::{compile, compile_fn, line_col, render_all};

/// The forward graph of function `f` in `src`, as text without source
/// spans, so that two programs that build the same graph print the same.
fn graph(src: &str) -> String {
    let f = compile_fn(src, "f").unwrap_or_else(|e| panic!("{}", render_all(&e, "t.frugl", src)));
    let text = frugl_ir::text::print(&f.graph);
    let mut out = String::new();
    let mut rest = text.as_str();
    while let Some(at) = rest.find(", span=") {
        out.push_str(&rest[..at]);
        rest = &rest[at..];
        rest = &rest[rest.find(')').unwrap()..];
    }
    out.push_str(rest);
    out
}

/// Asserts that `a` and `b` build the same graph.
fn same(a: &str, b: &str) {
    assert_eq!(
        graph(a),
        graph(b),
        "\n{a}\nand\n{b}\nbuild different graphs"
    );
}

/// The value of the compile-time integer `e`.
fn value(e: &str) -> usize {
    let src = format!("const N = {e};\nfn f(x: f32[N]) -> f32[N] {{ return x; }}");
    let f = compile_fn(&src, "f").unwrap_or_else(|d| panic!("{}", render_all(&d, "t", &src)));
    f.graph.inputs[0].ty.shape[0]
}

/// Asserts that the first error in `src` starts at the first occurrence of
/// `at` and that its message starts with `msg`.
fn fails(src: &str, at: &str, msg: &str) {
    let Err(errs) = compile(src) else {
        panic!("expected an error for:\n{src}")
    };
    let pos = src
        .find(at)
        .unwrap_or_else(|| panic!("`{at}` not in source"));
    let (line, col) = line_col(src, pos);
    let out = render_all(&errs, "t.frugl", src);
    let want = format!("t.frugl:{line}:{col}: error: {msg}");
    assert!(
        out.lines().next().unwrap().starts_with(&want),
        "want: {want}\ngot:\n{out}"
    );
}

#[test]
fn remainder_has_the_sign_of_the_divisor() {
    assert_eq!(value("7 % 3"), 1);
    assert_eq!(value("-7 % 3"), 2);
    assert_eq!(value("6 % 3 + 1"), 1);
    assert_eq!(value("-(7 % -3)"), 2);
    assert_eq!(value("-(-7 % -3)"), 1);
    // As tight as `*` and `/`, left to right.
    assert_eq!(value("2 + 7 % 4 * 2"), 8);
    assert_eq!(value("12 / 4 % 2"), 1);
    assert_eq!(value("(2 + 7) % 4"), 1);
}

#[test]
fn remainder_builds_what_a_program_without_it_builds() {
    let with = |index: &str| {
        format!(
            "fn f(x: f32[2, 3]) -> f32[3] {{\n  var y = x[0];\n  for l in 0..5 {{ y = y * x[{index}]; }}\n  return y;\n}}"
        )
    };
    // The parity of `l` written by hand.
    same(&with("l % 2"), &with("(1 - (-1) ** l) / 2"));
    same(&with("(l + 1) % 2"), &with("(1 + (-1) ** l) / 2"));
}

#[test]
fn remainder_errors() {
    let f = |e: &str| format!("fn f(x: f32[4]) -> f32 {{ return x[{e}]; }}");
    fails(&f("3 % 0"), "3 % 0", "`3 % 0` divides by zero");
    fails(
        &f("3 % 2.0"),
        "3 % 2.0",
        "`3 % 2.0` needs integers, got 3 and 2.0",
    );
    fails(
        "fn f(x: f32[4]) -> f32[4] { return x % 2.0; }",
        "x % 2.0",
        "`%` takes compile-time integers such as a loop index, not a tensor",
    );
}
