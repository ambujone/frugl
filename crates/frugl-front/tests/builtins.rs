//! Builtins that are the same as a longer program: tensors of `ones` and
//! `zeros` with sizes. Each lowers to the graph of a program that writes
//! the same thing without it.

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

fn same(a: &str, b: &str) {
    assert_eq!(
        graph(a),
        graph(b),
        "\n{a}\nand\n{b}\nbuild different graphs"
    );
}

/// Asserts that the first error in `src` starts at the first occurrence of
/// `at` and that its message is `msg`.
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
    assert_eq!(out.lines().next().unwrap(), want, "\n{out}");
}

#[test]
fn ones_and_zeros_with_sizes() {
    // The number broadcasts to the same tensor.
    let f = |e: &str| format!("fn f(x: f32[2, 3]) -> f32[2, 3] {{ return x {e}; }}");
    same(&f("* ones(2, 3)"), &f("* 1.0"));
    same(&f("+ zeros(2, 3)"), &f("+ 0.0"));
}

#[test]
fn ones_errors() {
    let f = |body: &str| format!("fn f(x: f32[2, 3]) -> f32[2, 3] {{ {body} }}");
    fails(
        &f("return x * ones();"),
        "ones",
        "`ones` needs the sizes of its axes, as in `ones(B, T)`",
    );
    fails(
        &f("return x * zeros(2, 0);"),
        "0)",
        "dimension `0` is 0, must be at least 1",
    );
    fails(
        &f("return x * normal(1.0);"),
        "normal",
        "`normal` is only allowed as an initializer",
    );
}
