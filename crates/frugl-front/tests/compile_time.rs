//! Choices made at compile time: `%` on integers, conditions joined with
//! `and`, `or` and `not` and `if` on a condition. Each new form must lower to
//! the graph of a program that writes the same thing without it. Tensor
//! `and`, `or` and `not` join `bool` tensors.

#[path = "common/graphs.rs"]
mod graphs;

use frugl_front::{compile, compile_fn, line_col, render_all};

use graphs::{graph, same};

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

/// `as` on a number gives the value that it gives a tensor which holds the
/// number.
#[test]
fn a_cast_of_a_number_is_that_of_a_tensor() {
    let run = |body: &str| {
        let src = format!("fn f(x: f32[]) -> f32[] {{\n{body}\n}}");
        let f = compile_fn(&src, "f").unwrap_or_else(|d| panic!("{}", render_all(&d, "t", &src)));
        let mut env = frugl_interp::Env::<f32>::new(&f.graph, 0);
        env.inputs[0] = Some(frugl_interp::Tensor::new(vec![], vec![0.0]));
        let got = frugl_interp::eval_graph(&f.graph, &mut env).unwrap();
        got[0].data[0].to_string()
    };
    for n in [
        "1.5",
        "-1.5",
        "0.1",
        "-0.0",
        "0.99999999999",
        "300.7",
        "-300.7",
        "70000.0",
        "1e30",
        "3e-9",
        "1e-50",
        "1.0009765625",
        "1.00390625",
        "16777217.0",
        "3000000000.0",
        "0.0 / 0.0",
        "-1.0 / 0.0",
    ] {
        for d in ["f32", "bf16", "f16", "i32", "i8"] {
            let number = run(&format!("let n = {n};\nreturn x + (n as {d});"));
            let tensor = run(&format!("let n: f32 = {n};\nreturn x + (n as {d} as f32);"));
            assert_eq!(number, tensor, "{n} as {d}");
        }
        let number = run(&format!("let n = {n};\nreturn x + (n as bool as f32);"));
        let tensor = run(&format!(
            "let n: f32 = {n};\nreturn x + (n as bool as f32);"
        ));
        assert_eq!(number, tensor, "{n} as bool");
    }
    for n in ["3", "-7", "300", "16842753", "33554435", "2147483647"] {
        for d in ["f32", "bf16", "f16", "i8", "bool"] {
            let number = run(&format!("let n = {n};\nreturn x + (n as {d} as f32);"));
            let tensor = run(&format!("let n: i32 = {n};\nreturn x + (n as {d} as f32);"));
            assert_eq!(number, tensor, "{n} as {d}");
        }
    }
    assert_eq!(value("(7 / 2.0) as i32"), 3);
    assert_eq!(value("(7 as f32 / 2) as i32"), 3);
    assert_eq!(value("(3 < 4) as i32 + 1"), 2);
    fails(
        "const N = 4 as f32;\nfn f(x: f32[N]) -> f32[N] { return x; }",
        "N]",
        "expected an integer, got 4.0, write `N as i32`",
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
    fails(
        "fn f(x: f32[4]) -> f32[4] { var n = 3; n %= 2; return x; }",
        "%=",
        "`%=` is not supported, write `n = n % (...)`",
    );
}

/// `//` of Python, which starts a comment here, gets an error that says what
/// to write.
#[test]
fn floor_division_errors() {
    let skipped = "`//` starts a comment in frugl, to divide and round down write";
    fails(
        &turns("  if L // 2 == 0 {\n    h = h * 2.0;\n  }"),
        "// 2",
        &format!("{skipped} `floor(L / 2)`"),
    );
    // The error is at the `//`, also where the next line starts with `let`.
    fails(
        &turns(
            "  for l in 0..L {\n    if l // 2 == 0 {\n      let y = h * 2.0;\n      h = y;\n    }\n  }",
        ),
        "// 2",
        &format!("{skipped} `floor(l / 2)`"),
    );
    fails(
        "fn f(x: f32[4]) -> f32[4] {\n  let n = 4 // 3;\n  return x;\n}",
        "// 3",
        &format!("{skipped} `floor(4 / 3)`"),
    );
    let c =
        |e: &str| format!("const L = 5;\nconst H = {e}\nfn f(x: f32[4]) -> f32[4] {{ return x; }}");
    fails(
        &c("(L + 1) // 2"),
        "// 2",
        &format!("{skipped} `floor((L + 1) / 2)`"),
    );
    fails(
        &c("L - L // 2;"),
        "// 2",
        &format!("{skipped} `floor(L / 2)`"),
    );
    // Where Python divides more than the name before `//`, the hint is
    // general: `2 * L // 2` is 5 and `-7 // 2` is -4.
    for e in [
        "2 * L // 2;",
        "-7 // 2;",
        "L % 3 // 2;",
        "L // 2 ** 2;",
        "max(L, 2) // 2;",
    ] {
        fails(&c(e), "//", &format!("{skipped} `floor(a / b)`"));
    }
    assert_eq!(value("floor(2 * 5 / 2)"), 5);
    assert_eq!(value("floor(-7 / 2) + 5"), 1);
    // A comment in words keeps the error of the `;` that is missing.
    fails(
        "fn f(x: f32[4]) -> f32[4] {\n  let n = 4 // four heads\n  return x;\n}",
        " // four",
        "expected `;` here, found `return`",
    );
    fails(
        "fn f(x: f32[4]) -> f32[4] {\n  let y = x   // copy it;\n  return y;\n}",
        "   // copy",
        "expected `;` here, found `return`",
    );
    fails(
        &turns("  for l in 0..L // each layer {\n    h = h;\n  }"),
        " // each",
        "expected `{` here, found `h`",
    );
    // An `if` on one line gets the hint too.
    fails(
        &turns("  for l in 0..L {\n    if l // 2 == 1 { h = h * 2.0; }\n  }"),
        "// 2",
        &format!("{skipped} `floor(l / 2)`"),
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

/// `floor` of an integer is that integer, also above 2^53, and of a float
/// that has no integer it is an error.
#[test]
fn floor_takes_every_number_exactly() {
    assert_eq!(value("floor(9007199254740993) - 9007199254740990"), 3);
    for e in ["1e300", "-1e300", "sqrt(-1.0)", "1.0 / 0.0"] {
        fails(
            &format!("const N = floor({e});\nfn f(x: f32[N]) -> f32[N] {{ return x; }}"),
            e,
            "`floor` takes a number between -2^63 and 2^63, got ",
        );
    }
}

#[test]
fn floor_rounds_a_division_down() {
    for (e, want) in [
        ("floor(7 / 2)", 3),
        ("floor(-7 / 2)", -4),
        ("floor(7 / -2)", -4),
        ("floor(-7 / -2)", 3),
        ("floor(-8 / 2)", -4),
        ("floor(2 * 5 / 2)", 5),
        ("floor(7.0 / 2)", 3),
        ("floor(-3.5)", -4),
        ("floor(3)", 3),
    ] {
        assert_eq!(value(&format!("{e} + 10")) as i64 - 10, want, "{e}");
    }
    // Each side is read once, or 40 of them in each other never end.
    let nested = format!("{}40.0{}", "floor(".repeat(40), " / 1.0)".repeat(40));
    assert_eq!(value(&nested), 40);
    // It builds what the long way of writing it builds.
    let f = |i: &str| {
        format!(
            "const L = 5;\nfn f(x: f32[4]) -> f32[4] {{\n  var h = x;\n  for l in 0..L {{ h = h * {i}; }}\n  return h;\n}}"
        )
    };
    same(&f("floor(l / 2)"), &f("((l - l % 2) / 2)"));
    fails(
        "fn f(x: f32[4]) -> f32[4] { return x * floor(x); }",
        "x)",
        "`floor` takes compile-time numbers such as the layer `l`, got f32[4], as in `floor(l / 2)`",
    );
    fails(
        "const N = floor(1 / 0);\nfn f(x: f32[4]) -> f32[4] { return x; }",
        "1 / 0",
        "`floor` divides by zero",
    );
    fails(
        "const N = 7 / 2;\nfn f(x: f32[4]) -> f32[4] { return x; }",
        "7 / 2",
        "`7 / 2` is not exact: 7 is not a multiple of 2, pick numbers that divide, or write `floor(7 / 2)` to round down",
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
fn not_still_names_a_value_or_a_function() {
    let cast = "fn f(x: f32[4]) -> f32[4] {\n  return (x > 0.0) as f32;\n}";
    same(
        "fn f(x: f32[4]) -> f32[4] {\n  let not = x > 0.0;\n  return not as f32;\n}",
        cast,
    );
    // The call builds what a call of the same function by another name does.
    let own = |name: &str| {
        let f = format!("fn {name}(c: bool[4]) -> f32[4] {{\n  return 1.0 - c as f32;\n}}\n");
        graph(&format!(
            "{f}fn f(x: f32[4]) -> f32[4] {{\n  return {name}(x > 0.0);\n}}"
        ))
    };
    assert_eq!(own("not"), own("flip").replace("/flip", "/not"));
}

/// `if` still names a value or a function before `as`, `and`, `or` or `(`.
#[test]
fn if_still_names_a_value_or_a_function() {
    same(
        "fn f(x: f32[4]) -> f32[4] {\n  let if = x > 0.0;\n  return if as f32;\n}",
        "fn f(x: f32[4]) -> f32[4] {\n  return (x > 0.0) as f32;\n}",
    );
    let own = |name: &str| {
        graph(&format!(
            "fn {name}(x: f32[4]) -> f32[4] {{ return x * 2.0; }}\n\
             fn f(x: f32[4]) -> f32[4] {{ var y = x; y = {name}(x); return y; }}"
        ))
    };
    assert_eq!(own("if"), own("twice").replace("/twice", "/if"));
}

#[test]
fn condition_errors() {
    let f = |e: &str| format!("fn f(x: f32[4]) -> f32[4] {{ let c = {e}; return x; }}");
    fails(
        &f("x and x"),
        "x and",
        "`and` takes a bool tensor or a condition on numbers known before training, such as `l % 2 == 0`, got f32[4]",
    );
    fails(
        &f("not 3"),
        "3;",
        "`not` takes a bool tensor or a condition on numbers known before training, such as `l % 2 == 0`, got the number 3",
    );
    fails(
        &f("1 > 2 or x"),
        "x;",
        "`or` takes a bool tensor or a condition on numbers known before training, such as `l % 2 == 0`, got f32[4]",
    );
    fails(
        "fn f(x: f32[4]) -> f32[4] { return x * (1 < 2); }",
        "x * (1 < 2)",
        "`*` cannot take the condition true",
    );
    fails(
        "fn f(x: f32[4]) -> f32[4] { let c = !(1 < 2); return x; }",
        "!",
        "unexpected character `!`, write `not` before a condition, as in `not l == 0`",
    );
    fails(
        "fn f(x: f32[4]) -> f32[4] { let c = 1 < 2 && 2 < 3; return x; }",
        "&&",
        "there is no `&&` or `||`, write `and` or `or`, as in `l % 2 == 0 and l < L` or `a > 0.0 and b < 1.0`",
    );
    fails(
        "const L = 3;\nfn f(x: f32[4]) -> f32[4] { let c = 0 < L < 4; return x; }",
        "< 4",
        "comparisons cannot be chained, write `0 < L and L < 4`",
    );
}

/// `and`, `or` and `not` of bool tensors give the values of nested `where`.
#[test]
fn and_or_not_join_bool_tensors() {
    let run = |src: &str, x: &[f32]| {
        let f = compile_fn(src, "f").unwrap_or_else(|d| panic!("{}", render_all(&d, "t", src)));
        let mut env = frugl_interp::Env::<f32>::new(&f.graph, 0);
        env.inputs[0] = Some(frugl_interp::Tensor::new(vec![4], x.to_vec()));
        frugl_interp::eval_graph(&f.graph, &mut env).unwrap()[0]
            .data
            .clone()
    };
    let x = [-1.0, 0.5, 1.5, 0.0];
    let inside = "fn f(x: f32[4]) -> f32[4] { return where(x > 0.0 and x < 1.0, x, 0.0); }";
    let nested =
        "fn f(x: f32[4]) -> f32[4] { return where(x > 0.0, where(x < 1.0, x, 0.0), 0.0); }";
    assert_eq!(run(inside, &x), run(nested, &x));
    let either = "fn f(x: f32[4]) -> f32[4] { return where(x < 0.0 or x > 1.0, x, 0.0); }";
    assert_eq!(run(either, &x), vec![-1.0, 0.0, 1.5, 0.0]);
    let flipped = "fn f(x: f32[4]) -> f32[4] { return where(not (x > 0.0), x, 0.0); }";
    assert_eq!(run(flipped, &x), vec![-1.0, 0.0, 0.0, 0.0]);
    // A compile-time condition next to a tensor becomes a tensor of that value.
    let mixed = "fn f(x: f32[4]) -> f32[4] { return where(true and x > 0.0, x, 0.0); }";
    assert_eq!(run(mixed, &x), vec![0.0, 0.5, 1.5, 0.0]);
    let text = graph("fn f(x: f32[4]) -> f32[4] { return (x > 0.0 and x < 1.0) as f32; }");
    assert!(text.contains("where("), "{text}");
}

/// Tensor `and` and `or` read both sides. Shapes of 1 stretch.
#[test]
fn tensor_and_reads_both_sides_and_broadcasts() {
    fails(
        "fn f(x: f32[4], y: f32[3]) -> f32[4] { return where(x > 0.0 and y > 0.0, x, 0.0); }",
        "x > 0.0 and y > 0.0",
        "shape mismatch in `and`: bool[4] and bool[3]",
    );
    let src = "fn f(x: f32[2, 1], y: f32[2, 4]) -> f32[2, 4] {\n  return where(x > 0.0 and y > 0.0, y, 0.0);\n}";
    let f = compile_fn(src, "f").unwrap_or_else(|d| panic!("{}", render_all(&d, "t", src)));
    let mut env = frugl_interp::Env::<f32>::new(&f.graph, 0);
    env.inputs[0] = Some(frugl_interp::Tensor::new(vec![2, 1], vec![1.0, -1.0]));
    env.inputs[1] = Some(frugl_interp::Tensor::new(
        vec![2, 4],
        vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
    ));
    let got = frugl_interp::eval_graph(&f.graph, &mut env).unwrap();
    assert_eq!(got[0].data, [1.0, 2.0, 3.0, 4.0, 0.0, 0.0, 0.0, 0.0]);
}

/// The layer can decide the condition of a `where`. It does not matter which
/// side it stands on.
#[test]
fn where_takes_a_condition_on_numbers() {
    let f = |body: &str| format!("fn f(x: f32[4]) -> f32[4] {{\n  return {body};\n}}");
    let run = |src: &str| {
        let f = compile_fn(src, "f").unwrap_or_else(|d| panic!("{}", render_all(&d, "t", src)));
        let mut env = frugl_interp::Env::<f32>::new(&f.graph, 0);
        env.inputs[0] = Some(frugl_interp::Tensor::new(
            vec![4],
            vec![-1.0, 0.5, 1.5, 0.0],
        ));
        let out = frugl_interp::eval_graph(&f.graph, &mut env).unwrap();
        out[0].data.clone()
    };
    assert_eq!(run(&f("where(1 > 2, x, 7.0)")), [7.0; 4]);
    assert_eq!(run(&f("where(1 < 2, x, 7.0)")), [-1.0, 0.5, 1.5, 0.0]);
    // Each layer takes 5 away where its condition is false.
    for (body, want) in [
        ("l > 0 and x > 0.0", [-11.0, -4.5, -3.5, -10.0]),
        ("x > 0.0 and l > 0", [-11.0, -4.5, -3.5, -10.0]),
        ("l > 0 or x > 0.0", [-6.0, 0.5, 1.5, -5.0]),
        ("not (l > 0 and x > 0.0)", [-1.0, -4.5, -3.5, 0.0]),
    ] {
        let src = format!(
            "fn f(x: f32[4]) -> f32[4] {{\n  var y = x;\n  for l in 0..2 {{\n    \
             y = where({body}, y, y - 5.0);\n  }}\n  return y;\n}}"
        );
        assert_eq!(run(&src), want, "{body}");
    }
    fails(
        &f("where(1, x, 7.0)"),
        "1, x",
        "expected a tensor, got the number 1",
    );
}

/// `forward` of a model whose layers take turns, with `body` in the loop.
fn turns(body: &str) -> String {
    format!(
        "const L = 4;\nmodel M {{ param w: f32[L, 3, 3] = normal(0.1); param b: f32[L, 3] = zeros; }}\n\
         fn f(m: M, x: f32[2, 3]) -> f32[2, 3] {{\n  var h = x;\n{body}\n  return h;\n}}"
    )
}

#[test]
fn if_builds_only_the_chosen_block() {
    let with = turns(
        "  for l in 0..L {\n    if l % 2 == 0 { h = tanh(h @ m.w[l].T); } else { h = h + m.b[l]; }\n  }",
    );
    // The same layers, written as one loop for each layer.
    let by_hand = turns(
        "  for l in 0..1 { h = tanh(h @ m.w[l].T); }\n  for l in 1..2 { h = h + m.b[l]; }\n  \
         for l in 2..3 { h = tanh(h @ m.w[l].T); }\n  for l in 3..4 { h = h + m.b[l]; }",
    );
    same(&with, &by_hand);
    // A false condition without `else` builds nothing.
    same(&turns("  if L > 8 { h = tanh(h); }"), &turns("  h = h;"));
}

#[test]
fn else_if_picks_the_first_that_holds() {
    let chain = |l: i64| {
        turns(&format!(
            "  let l = {l};\n  if l == 0 {{ h = h * 2.0; }} else if l == 1 or l == 2 {{ h = h * 3.0; }} else {{ h = h * 4.0; }}"
        ))
    };
    for (l, k) in [(0, "2.0"), (1, "3.0"), (2, "3.0"), (3, "4.0")] {
        same(&chain(l), &turns(&format!("  h = h * {k};")));
    }
}

/// A function can return a condition, as `has_ve` does in autoresearch.
#[test]
fn a_function_returns_a_condition() {
    let src = |cond: &str| {
        format!(
            "const L = 4;\nfn has_ve(l: int) {{ return l % 2 == (L - 1) % 2; }}\n\
             fn f(x: f32[2, 3]) -> f32[2, 3] {{\n  var h = x;\n  for l in 0..L {{ if {cond} {{ h = tanh(h); }} }}\n  return h;\n}}"
        )
    };
    same(&src("has_ve(l)"), &src("l == 1 or l == 3"));
    same(&src("not has_ve(l)"), &src("l % 2 == 0"));
}

/// Both blocks must name what exists, though only one is built.
#[test]
fn both_blocks_are_checked() {
    fails(
        &turns("  if L > 8 { h = tanhh(h); }"),
        "tanhh",
        "unknown function `tanhh`",
    );
    fails(
        &turns("  if L < 8 { } else { g = h; }"),
        "g = h",
        "`g` is not declared",
    );
    fails(
        &turns("  if L > 8 { h = h + m.bb[0]; }"),
        "bb",
        "model `M` has no param `bb`, did you mean `b`?",
    );
    fails(
        &turns("  if L > 8 { h = f(m); }"),
        "f(m)",
        "`f` takes 2 arguments, got 1, write `",
    );
    fails(
        &turns("  if L > 8 { h = m.f(x, h); }"),
        "m.f(x, h)",
        "`f` takes 2 arguments, got 3, write `",
    );
    fails(
        &turns("  if L > 8 { h = f(m, y = h); }"),
        "y = h",
        "`f` has no argument named `y`",
    );
    compile(&turns("  if L > 8 { h = f(m, x = h); }")).unwrap();
    fails(
        &turns("  let k = h;\n  if L > 8 { k = x; }"),
        "k = x",
        "cannot assign to `k`: it is declared with `let`, use `var` to make it mutable",
    );
    fails(
        &turns("  if L > 8 { let k = h; k = x; }"),
        "k = x",
        "cannot assign to `k`: it is declared with `let`",
    );
    // Nor can a block that is not built assign a loop variable, a
    // parameter or a constant.
    let l = |body: &str| {
        turns(&format!(
            "  for l in 0..L {{\n    if l == 99 {{ {body} }}\n  }}"
        ))
    };
    fails(
        &l("l = 3;"),
        "l = 3",
        "cannot assign to `l`: it is the loop variable",
    );
    fails(
        &l("x = h;"),
        "x = h",
        "cannot assign to `x`: it is a function parameter",
    );
    fails(&l("L = 3;"), "L = 3", "cannot assign to constant `L`");
    // A `var` of the same name hides the `let`, and a parameter that is
    // not a model has no params to check.
    same(
        &turns("  let k = h;\n  if L > 8 { var k = x; k = h; let m = x; h = m.T; }"),
        &turns(""),
    );
    // A shape belongs to the block that is built, so a block of other layers
    // may read an index that this one does not have.
    same(
        &turns("  for l in 0..L {\n    if l > 0 { h = h + m.b[l - 1]; }\n  }"),
        &turns("  for l in 1..L { h = h + m.b[l - 1]; }"),
    );
}

#[test]
fn names_in_a_block_end_with_it() {
    fails(
        &turns("  if L > 2 { let y = h; }\n  h = y;"),
        "y;",
        "`y` ends with the `if` block that declares it, write `var y = ...;` before the `if` and `y = ...;` in it",
    );
}

/// `if` and `else` still name values.
#[test]
fn if_and_else_still_name_values() {
    let src = "fn f(x: f32[4]) -> f32[4] {\n  var if = x;\n  if = if * 2.0;\n  var else = if;\n  else = else + 1.0;\n  return else;\n}";
    same(
        src,
        "fn f(x: f32[4]) -> f32[4] {\n  let a = x * 2.0;\n  return a + 1.0;\n}",
    );
}

#[test]
fn if_errors() {
    fails(
        &turns("  if h > 0.0 { h = h * 2.0; }"),
        "h > 0.0",
        "`if` picks its block before training, so its condition can use numbers such as the layer `l` but not the values of a tensor such as this bool[2,3], choose between tensors with `where(c, a, b)`",
    );
    fails(
        &turns("  if L { h = h * 2.0; }"),
        "L {",
        "`if` takes a condition on numbers known before training, such as `l % 2 == 0`, got the number 4",
    );
    fails(
        &turns("  if L > 2:\n    h = h * 2.0;"),
        ":\n",
        "an `if` takes its statements in braces, as in `if l % 2 == 0 { ... }`",
    );
    fails(
        &turns("  if L > 2 { h = h * 2.0; } else:\n    h = h;"),
        ":\n",
        "an `else` takes its statements in braces, as in `else { ... }`",
    );
    fails(
        &turns("  if L > 2 { h = h * 2.0; }\n  elif L > 1 { h = h; }"),
        "elif",
        "write `else if`",
    );
    fails(
        &turns("  if L > 2 { return h; }"),
        "return h; }",
        "`return` is only allowed as the last statement of a function, assign a `var` in the `if` and return it at the end",
    );
}

/// What a person who writes Python tries in a layer loop, and what the
/// error says to write in its place.
#[test]
fn if_errors_for_python() {
    let l = |body: &str| turns(&format!("  for l in 0..L {{\n    {body}\n  }}"));
    fails(
        &l("if l = 0 { h = h * 2.0; }"),
        "= 0",
        "write `==` to compare, as in `if l == 0 {`",
    );
    let braces = "an `if` takes its statements in braces, as in `if l % 2 == 0 { ... }`";
    fails(&l("if l == 0\n      h = h * 2.0;"), "h = h * 2.0", braces);
    fails(&l("if (l == 0) h = h * 2.0;"), "h = h * 2.0", braces);
    fails(&l("if l == 0 h += 2.0;"), "h += 2.0", braces);
    fails(&l("if l == 0 if l == 1 { }"), "if l == 1", braces);
    fails(&l("if l == 0 let k = 2.0;"), "let k", braces);
    fails(
        &l("if l == 0 { h = h * 2.0; } else h = h + 1.0;"),
        "h = h + 1.0",
        "an `else` takes its statements in braces, as in `else { ... }`",
    );
    fails(
        &l("if l in [0, 2] { h = h * 2.0; }"),
        "in [",
        "there is no `in` in a condition, write `l == 0 or l == 2`",
    );
    fails(
        &l("h = h * 2.0 if l == 0 else h;"),
        "if l",
        "an `if` is a statement, write `if l == 0 { h = h * 2.0; } else { h = h; }`",
    );
    fails(
        &l("let k = if l == 0 { 2.0 } else { 1.0 };\n    h = h * k;"),
        "if l",
        "an `if` does not give a value, write `var k = 1.0;` and then `if l == 0 { k = 2.0; }`",
    );
    fails(
        &l("if l == 0 { let k = 2.0; }\n    h = h * k;"),
        "k;",
        "`k` ends with the `if` block that declares it, write `var k = ...;` before the `if` and `k = ...;` in it",
    );
    fails(
        &l("if True { h = h * 2.0; }"),
        "True",
        "unknown name `True`, write `true`",
    );
    fails(
        &l("if l not in [0, 2] { h = h * 2.0; }"),
        "in [",
        "there is no `in` in a condition, write `l != 0 and l != 2`",
    );
    fails(
        "const L = 4;\nfn f(x: f32[2], h: f32[2]) -> f32[2] {\n  return h if L == 0 else x;\n}",
        "if L",
        "an `if` is a statement, write `var out = x;` and then `if L == 0 { out = h; }` and `return out;`",
    );
    fails(
        "fn even(l: int) -> bool { return l % 2 == 0; }\nfn f(x: f32[2]) -> f32[2] {\n  var h = x;\n  if even(2) { h = -x; }\n  return h;\n}",
        "l % 2",
        "`even` returns the condition true, expected bool[], leave out `-> bool`",
    );
    fails(
        &l("if l == 0 { var k = 2.0; }\n    k = 1.0;"),
        "k = 1.0",
        "`k` ends with the `if` block that declares it",
    );
    fails(
        "const A = true + 1;\nfn f(x: f32[2]) -> f32[2] { return x; }",
        "true",
        "`+` cannot take the condition true",
    );
    // `true` and `false` are conditions, and names where a program declares them.
    same(
        &l("if true { h = h * 2.0; } else if false { h = -h; }"),
        &l("h = h * 2.0;"),
    );
    same(
        "fn f(x: f32[4]) -> f32[4] {\n  let true = x * 2.0;\n  return true;\n}",
        "fn f(x: f32[4]) -> f32[4] {\n  let a = x * 2.0;\n  return a;\n}",
    );
}

/// Random conditions of `%`, `floor`, comparisons, `and`, `or` and `not`
/// on the layer index, with the value they have for each layer.
struct Conditions(u64);

impl Conditions {
    fn next(&mut self, n: u64) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (self.0 >> 33) % n
    }

    /// A condition of at most `depth` levels and its value for `l`.
    fn condition(&mut self, depth: u32) -> (String, Box<dyn Fn(i64) -> bool>) {
        let k = self.next(3) as i64 + 2;
        let r = self.next(k as u64) as i64;
        let n = self.next(6) as i64;
        match self.next(if depth == 0 { 4 } else { 8 }) {
            0 => (format!("l % {k} == {r}"), Box::new(move |l| l % k == r)),
            1 => (
                format!("(l + {n}) % {k} != {r}"),
                Box::new(move |l| (l + n) % k != r),
            ),
            2 => (
                format!("floor(l / {k}) == {r}"),
                Box::new(move |l| l / k == r),
            ),
            3 => match self.next(4) {
                0 => (format!("l < {n}"), Box::new(move |l| l < n)),
                1 => (format!("l >= {n}"), Box::new(move |l| l >= n)),
                2 => (format!("{n} <= l"), Box::new(move |l| n <= l)),
                _ => (
                    format!("l == L - {}", n % 3 + 1),
                    Box::new(move |l| l == 6 - (n % 3 + 1)),
                ),
            },
            4 | 5 => {
                let (a, fa) = self.condition(depth - 1);
                let (b, fb) = self.condition(depth - 1);
                match self.next(2) {
                    0 => (
                        format!("({a}) and ({b})"),
                        Box::new(move |l| fa(l) && fb(l)),
                    ),
                    _ => (format!("({a}) or {b}"), Box::new(move |l| fa(l) || fb(l))),
                }
            }
            // `not` binds tighter than `and` and looser than a comparison.
            6 => match self.next(2) {
                0 => {
                    let (a, fa) = self.condition(depth - 1);
                    (format!("not ({a})"), Box::new(move |l| !fa(l)))
                }
                _ => {
                    let (a, fa) = self.condition(0);
                    let (b, fb) = self.condition(0);
                    (
                        format!("(not {a} and {b})"),
                        Box::new(move |l| !fa(l) && fb(l)),
                    )
                }
            },
            _ => {
                let (a, fa) = self.condition(depth - 1);
                (format!("({a})"), fa)
            }
        }
    }
}

/// The layer bodies the random programs choose from.
const BODIES: [&str; 4] = [
    "h = tanh(h @ m.w[l].T);",
    "h = h + m.b[l];",
    "h = h * exp(h @ m.w[l].T);",
    "h = softmax(h, -1) + m.b[l];",
];

#[test]
fn random_choices_build_the_layers_written_out() {
    let program = |body: String| {
        format!(
            "const L = 6;\nmodel M {{ param w: f32[L, 3, 3] = normal(0.1); param b: f32[L, 3] = zeros; }}\n\
             fn f(m: M, x: f32[2, 3]) -> f32[2, 3] {{\n  var h = x;\n{body}  return h;\n}}\n"
        )
    };
    let mut pick = Conditions(7);
    for case in 0..300 {
        let (a, fa) = pick.condition(3);
        let (b, fb) = pick.condition(2);
        let then = BODIES[pick.next(4) as usize];
        let middle = BODIES[pick.next(4) as usize];
        let otherwise = BODIES[pick.next(4) as usize];
        let with = program(match case % 3 {
            0 => format!("  for l in 0..L {{\n    if {a} {{ {then} }}\n  }}\n"),
            1 => format!(
                "  for l in 0..L {{\n    if {a} {{ {then} }} else {{ {otherwise} }}\n  }}\n"
            ),
            _ => format!(
                "  for l in 0..L {{\n    if {a} {{ {then} }} else if {b} {{ {middle} }} else {{ {otherwise} }}\n  }}\n"
            ),
        });
        // One loop for each layer with only the block that it builds.
        let mut by_hand = String::new();
        for l in 0..6 {
            let body = match (case % 3, fa(l), fb(l)) {
                (_, true, _) => then,
                (0, false, _) => "",
                (1, false, _) | (_, false, false) => otherwise,
                _ => middle,
            };
            by_hand.push_str(&format!("  for l in {l}..{} {{ {body} }}\n", l + 1));
        }
        let by_hand = program(by_hand);
        same(&with, &by_hand);
        let formatted = frugl_front::format(&with).unwrap();
        assert_eq!(
            frugl_front::format(&formatted).unwrap(),
            formatted,
            "{with}"
        );
        same(&formatted, &by_hand);
    }
}

/// Named arguments fill the same parameters as a positional call.
#[test]
fn named_arguments_fill_the_same_parameters() {
    let g = "fn g(x: f32[2], w: f32[2]) -> f32[2] { return x * w; }\n";
    let f = |call: &str| format!("{g}fn f(y: f32[2], z: f32[2]) -> f32[2] {{ return {call}; }}");
    let positional = f("g(y, z)");
    same(&positional, &f("g(y, w = z)"));
    same(&positional, &f("g(x = y, w = z)"));
    same(&positional, &f("g(w = z, x = y)"));
    same(&positional, &f("y.g(w = z)"));
}

/// A call that leaves out a parameter passes its default, also in the middle.
#[test]
fn defaults_fill_the_parameters_left_out() {
    let g = "const K = 4;\n\
             fn g(x: f32[2], a: f32 = 2.0, n: int = K / 2, b: f32 = 3.0) -> f32[2] { return x * a * n + b; }\n";
    let f = |call: &str| format!("{g}fn f(y: f32[2], K: f32) -> f32[2] {{ return {call} * K; }}");
    for (short, whole) in [
        ("g(y)", "g(y, 2.0, 2, 3.0)"),
        ("g(y, 5.0)", "g(y, 5.0, 2, 3.0)"),
        ("g(y, b = 7.0)", "g(y, 2.0, 2, 7.0)"),
        ("g(y, n = 1)", "g(y, 2.0, 1, 3.0)"),
        ("g(b = 7.0, x = y)", "g(y, 2.0, 2, 7.0)"),
        ("y.g(n = 1)", "g(y, 2.0, 1, 3.0)"),
    ] {
        same(&f(short), &f(whole));
    }
    // A block that is not built is checked too.
    let g = "fn g(x: f32[2, 3], a: f32 = 2.0, b: f32 = 3.0) -> f32[2, 3] { return x * a + b; }\n";
    let skipped = |call: &str| format!("{g}{}", turns(&format!("  if L > 8 {{ h = {call}; }}")));
    compile(&skipped("g(h, b = 1.0)")).unwrap();
    fails(&skipped("g(a = 1.0)"), "g(a", "`g` is missing argument `x`");
}
