//! Choices made at compile time: `%` on integers and conditions joined with
//! `and`, `or` and `not`. Each new form must lower to the graph of a program
//! that writes the same thing without it.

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

/// Whether the compile-time condition `c` holds, as the error that reads
/// it as a number says.
fn truth(c: &str) -> bool {
    let src = format!("const L = 4;\nfn f(x: f32[4]) -> f32 {{ return x[{c}]; }}");
    let errs = compile(&src).expect_err("a condition is not an index");
    let msg = &errs[0].message;
    match msg.strip_prefix("index must be an integer, got the condition ") {
        Some("true") => true,
        Some("false") => false,
        _ => panic!("{c}: {msg}"),
    }
}

#[test]
fn conditions_of_numbers() {
    assert!(truth("1 < 2"));
    assert!(!truth("2 <= 1"));
    assert!(truth("L % 4 == 0"));
    assert!(truth("L != 3"));
    assert!(truth("1 == 1.0"));
    assert!(truth("0.5 > 0"));
    assert!(truth("L - 1 >= 3"));
    // `or` is looser than `and`, which is looser than `not`.
    assert!(truth("1 < 2 or 1 < 0 and 2 < 1"));
    assert!(!truth("(1 < 2 or 1 < 0) and 2 < 1"));
    assert!(truth("not 1 > 2 and 1 < 2"));
    assert!(!truth("not (1 < 2 and 2 < 3)"));
    assert!(truth("not not 1 < 2"));
    // An integer compares with a float exactly, as in Python.
    assert!(!truth("9007199254740993 == 9007199254740992.0"));
    assert!(truth("9007199254740993 > 9007199254740992.0"));
    assert!(truth("9223372036854775807 < 9223372036854775808.0"));
    assert!(truth("-3 < -2.5 and 2 > 1.5 and 2 == 2.0"));
}

/// The right side of `and` and `or` is not evaluated when the left side
/// decides, as in Python.
#[test]
fn and_and_or_stop_early() {
    assert!(truth("L == 4 or 8 % (L - 4) == 0"));
    assert!(!truth("L != 4 and 8 % (L - 4) == 0"));
    let src = "const L = 4;\nfn f(x: f32[4]) -> f32 { return x[L == 4 and 8 % (L - 4) == 0]; }";
    fails(src, "8 % (L - 4)", "`8 % (L - 4)` divides by zero");
}

/// `and`, `or` and `not` still name values where a value can stand.
#[test]
fn the_words_still_name_values() {
    let src = "fn f(x: f32[4]) -> f32[4] {\n  let or = x;\n  let and = or * 2.0;\n  var not = and;\n  not = not - or;\n  return not;\n}";
    same(
        src,
        "fn f(x: f32[4]) -> f32[4] {\n  let a = x * 2.0;\n  return a - x;\n}",
    );
}

#[test]
fn not_before_a_minus_needs_parentheses() {
    let src = "const L = 4;\nfn f(x: f32[4]) -> f32[4] {\n  let c = not -1 < L;\n  return x;\n}";
    fails(
        src,
        "not -1",
        "unknown name `not`, write `not (...)` around a condition that starts with `-`, as in `not (-1 < l)`",
    );
    assert!(!truth("not (-1 < 2)"));
    // The printer keeps the parentheses, so its text parses again.
    let wrapped = src.replace("not -1 < L", "not (-1 < L)");
    let printed = frugl_front::print(&frugl_front::parse(&wrapped).unwrap());
    assert!(printed.contains("not (-1 < L)"), "{printed}");
    assert_eq!(
        printed,
        frugl_front::print(&frugl_front::parse(&printed).unwrap())
    );
}

#[test]
fn condition_errors() {
    let f = |e: &str| format!("fn f(x: f32[4]) -> f32[4] {{ let c = {e}; return x; }}");
    fails(
        &f("x > 0.0 and x < 1.0"),
        "x > 0.0 and",
        "`and` takes compile-time conditions, got bool[4], for tensors nest `where`, as in `where(a, where(b, x, y), y)`",
    );
    fails(
        &f("not 3"),
        "3;",
        "`not` takes compile-time conditions such as `l % 2 == 0`, got the number 3",
    );
    fails(
        &f("1 > 2 or x"),
        "x;",
        "`or` takes compile-time conditions such as `l % 2 == 0`, got f32[4]",
    );
    fails(
        "fn f(x: f32[4]) -> f32[4] { return x * (1 < 2); }",
        "x * (1 < 2)",
        "`*` cannot take the condition true",
    );
    fails(
        "fn f(x: f32[4]) -> f32[4] { let c = !(1 < 2); return x; }",
        "!",
        "unexpected character `!`, write `not` before a compile-time condition",
    );
    fails(
        "fn f(x: f32[4]) -> f32[4] { let c = 1 < 2 && 2 < 3; return x; }",
        "&&",
        "there is no `&&` or `||`, write `and` or `or` between compile-time conditions such as `l % 2 == 0`, or for tensors nest `where`",
    );
    fails(
        "const L = 3;\nfn f(x: f32[4]) -> f32[4] { let c = 0 < L < 4; return x; }",
        "< 4",
        "comparisons cannot be chained, write `0 < L and L < 4` for compile-time numbers, or for tensors nest `where`",
    );
}
