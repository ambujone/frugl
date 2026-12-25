//! What a likely mistake gets: the place of the mistake, what was found and
//! what to write. Each case is one that many programs with one mistake each
//! showed as wrong or without advice.

use frugl_front::{compile, line_col, render_all};

/// Asserts the line, the column and the whole message of the first error.
fn says(src: &str, place: (usize, usize), msg: &str) {
    let errs = compile(src).expect_err(src);
    let e = &errs[0];
    let got = (line_col(src, e.span.lo as usize), e.message.as_str());
    assert_eq!(got, (place, msg), "{}", render_all(&errs, "t.frugl", src));
}

/// The place and the message of the first note of the first error.
fn note(src: &str) -> ((usize, usize), String) {
    let e = &compile(src).expect_err(src)[0];
    let n = &e.notes[0];
    let at = n.span.expect("a note with a place");
    (line_col(src, at.lo as usize), n.message.clone())
}

const G: &str = "fn g(x: f32[4]) -> f32[4] { return x; }\n";

#[test]
fn a_missing_brace_is_named_where_it_belongs() {
    // The `}` of the loop, which the last `}` closes, and then of the `fn`.
    let src = format!(
        "fn f(x: f32[4]) -> f32[4] {{\n  var h = x;\n  for l in 0..2 {{\n    h = h + x;\n  return h;\n}}\n\n{G}"
    );
    says(&src, (4, 15), "expected `}` here, found `return`");
    assert_eq!(note(&src), ((3, 17), "to close this `{`".into()));
    let src = format!("fn f(x: f32[4]) -> f32[4] {{\n  return x;\n\n{G}");
    says(&src, (2, 12), "expected `}` here, found `fn`");
    let src = "model M {\n  param w: f32[4] = zeros;\n";
    says(src, (2, 27), "expected `}` here, found end of file");
    // A signature on two lines and a condition in a loop.
    let src = "fn f(x: f32[4],\n     y: f32[4]) -> f32[4] {\n  var h = x;\n  for l in 0..2 {\n    if l == 0 {\n      h = y;\n  }\n  return h;\n}\n";
    says(src, (6, 13), "expected `}` here, found `}`");
    assert_eq!(note(src).0, (5, 15));
    let src = "fn f(x: f32[4]) -> f32[4]\n  return x;\n}\n";
    says(src, (1, 26), "expected `{` here, found `return`");
}

#[test]
fn a_brace_too_many_is_named() {
    let src = "fn f(x: f32[4]) -> f32[4] {\n  var h = x;\n  for l in 0..2 {\n    h = h + x;\n  }\n  }\n  return h;\n}\n";
    let msg = "there is one `}` too many, remove this one";
    says(src, (6, 3), msg);
    assert_eq!(note(src), ((1, 27), "it closes this `{`".into()));
    says(&format!("{G}}}\n{G}"), (2, 1), msg);
    // Another mistake above it comes first.
    says(
        &format!("const A = ;\n{G}}}"),
        (1, 11),
        "expected an expression, found `;`",
    );
    // Braces that pair up are not blamed for what the lines look like.
    let flat =
        "fn f(x: f32[4]) -> f32[4] {\nvar h = x;\nfor l in 0..2 {\nh = h + ;\n}\nreturn h;\n}\n}\n";
    says(flat, (4, 9), "expected an expression, found `;`");
}

#[test]
fn a_bracket_that_does_not_pair_up_is_named() {
    let f = |line: &str| format!("fn f(x: f32[4]) -> f32[4] {{\n  {line}\n  return y;\n}}\n");
    let src = f("let y = tanh(x + (x * 2.0);");
    says(&src, (2, 29), "expected `)`, found `;`");
    assert_eq!(note(&src), ((2, 15), "to close this `(`".into()));
    says(
        &f("let y = tanh(x + 1.0"),
        (2, 23),
        "expected `)` here, found `return`",
    );
    says(
        &f("let y = tanh(x + 1.0));"),
        (2, 24),
        "there is one `)` too many, remove this one",
    );
}

#[test]
fn a_missing_operator_or_comma_is_named() {
    let f = |line: &str| format!("fn f(x: f32[4]) -> f32[4] {{\n  {line}\n  return y;\n}}\n");
    says(
        &f("let y = 2.0 x;"),
        (2, 14),
        "expected `;` or an operator here, found `x`",
    );
    says(
        &f("let y = max(x 1e-3);"),
        (2, 17),
        "expected an operator, `,` or `)`, found `1e-3`",
    );
    says(
        &f("let y = x +"),
        (2, 14),
        "expected an expression here, found `return`",
    );
}

/// The errors of `line`, the second line of a function of `x: f32[4]`, `l`
/// in a loop aside, as (what, column, message).
fn lines(cases: &[(&str, usize, &str)]) {
    for (line, col, msg) in cases {
        let src = format!(
            "fn f(x: f32[4]) -> f32[4] {{\n  var h = x;\n  {line}\n  h = h + x;\n  return h;\n}}\n"
        );
        says(&src, (3, *col), msg);
    }
}

/// The errors of the first line of a program, as (what, column, message).
fn items(cases: &[(&str, usize, &str)]) {
    for (item, col, msg) in cases {
        says(&format!("{item}\n{G}"), (1, *col), msg);
    }
}

#[test]
fn a_statement_that_does_nothing_is_not_told_to_return() {
    lines(&[
        (
            "break;",
            3,
            "a loop runs all its turns, write `if l < 3 { ... }` around what only some of them do",
        ),
        (
            "loss.backward();",
            3,
            "frugl takes the gradients and the optimizer's step itself, leave this out",
        ),
        (
            "optimizer.zero_grad();",
            3,
            "frugl takes the gradients and the optimizer's step itself, leave this out",
        ),
        (
            "tanh(x);",
            3,
            "expected a statement, found `tanh(x)`, write `let y = tanh(x);` to use its value or \
             leave it out",
        ),
    ]);
}

#[test]
fn statements_of_python_say_what_to_write() {
    let shape = "to check a shape write it down, as in `let y: f32[B, C] = x;`";
    lines(&[
        ("print(x)", 3, &format!("there is no `print`, {shape}")),
        ("assert x == 1.0;", 3, shape),
        ("pass", 3, "there is no `pass`, a block may be empty"),
        (
            "with torch.no_grad():",
            3,
            "there is no `with`, leave it out",
        ),
        (
            "else { }",
            3,
            "an `else` comes right after the `}` of its `if`",
        ),
        (
            "const y = 3;",
            3,
            "a `const` goes outside of the function, write `let` here",
        ),
        (
            "def g(x):",
            3,
            "a function goes outside of the braces of another one",
        ),
        ("i++;", 3, "`++` is not supported, write `i = i + 1;`"),
        (
            "h **= 2.0;",
            5,
            "`**=` is not supported, write `h = h ** (...)`",
        ),
        (
            "lte y = x;",
            3,
            "`lte` starts nothing, did you mean `let y`?",
        ),
        (
            "let mut y = x;",
            7,
            "write `var y = ...;` for a value that changes",
        ),
        ("let y := x;", 9, "write `=` to give `y` its value"),
        ("let y == x;", 9, "write `=` to give `y` its value"),
        (
            "let y;",
            7,
            "`let` gives a name to a value, write `let y = ...;`",
        ),
    ]);
}

#[test]
fn ranges_say_how_to_write_them() {
    let how = "a `for` counts through whole numbers, as in `for l in 0..L { ... }`";
    lines(&[
        (
            "for l in 0...3 { }",
            13,
            "a range has two points, write `..3`",
        ),
        (
            "for l in 0..=3 { }",
            13,
            "`..` stops before its end, write `..4`",
        ),
        (
            "for l in 0:3 { }",
            12,
            "a range has two points, write `0..3`",
        ),
        (
            "for l in 3 { }",
            12,
            "a `for` needs both ends of its range, write `0..3`",
        ),
        ("for i, y in enumerate(x) { }", 8, how),
        ("for (int i = 0; i < 3; i++) { }", 7, how),
        ("for layer in m.layers { }", 16, how),
        (
            "h = h * 1.5.2;",
            14,
            "a number has one point, `.2` is one too many",
        ),
    ]);
}

#[test]
fn what_starts_a_program_says_where_it_belongs() {
    items(&[
        (
            "let L = 4;",
            1,
            "a constant starts with `const`, as in `const L = ...;`",
        ),
        (
            "L: int = 4",
            1,
            "a constant starts with `const`, as in `const L = ...;`",
        ),
        (
            "const L: int = 4;",
            8,
            "a constant takes no type, write `const L = ...;`",
        ),
        (
            "linear[I](x: f32[I]) { return x; }",
            1,
            "a function starts with `fn`, as in `fn linear[...](...)`",
        ),
        (
            "pub fn h() { return 1; }",
            1,
            "a function starts with `fn`, leave out `pub`",
        ),
        (
            "modle M { }",
            1,
            "`modle` starts nothing, did you mean `model M`?",
        ),
        (
            "GPT { }",
            1,
            "write `model GPT {` for a model or `train GPT {` to train one",
        ),
        (
            "\"\"\"A model.\"\"\"",
            1,
            "a text on its own does nothing, a comment starts with `//`",
        ),
        ("return 1;", 1, "`return` goes in the braces of a `fn`"),
        ("model M { };", 12, "no `;` belongs here, remove it"),
        (
            "@torch.compile",
            1,
            "expected `const`, `model`, `fn`, `optimizer` or `train`, found `@`",
        ),
    ]);
}

#[test]
fn params_say_what_is_missing() {
    let holds = |w: &str| {
        format!("a model holds only `param` lines, write the `{w}` outside of its braces")
    };
    items(&[
        (
            "model M { w: f32[3] = zeros; }",
            11,
            "a param starts with `param`, as in `param w: f32[2, 3] = zeros;`",
        ),
        (
            "model M { param w = zeros; }",
            17,
            "a param needs its type, as in `param w: f32[2, 3] = zeros;`",
        ),
        (
            "model M { param w: f32[3]; }",
            26,
            "a param needs its first values, write `= zeros`, `= ones` or `= normal(0.02)` here",
        ),
        ("model M { fn f() { } }", 11, &holds("fn")),
        (
            "model M(nn.Module) { }",
            8,
            "a model takes nothing in `()`, write `model M {`",
        ),
    ]);
}

#[test]
fn signatures_from_other_languages_say_what_to_write() {
    items(&[
        (
            "fn h<N>(x: f32[N]) { return x; }",
            5,
            "shape variables go in `[]`, as in `fn h[N](x: f32[N])`",
        ),
        (
            "fn h(x: f32[3]): f32[3] { return x; }",
            16,
            "the type of the result comes after `->`, as in `-> f32[B, C] {`",
        ),
    ]);
}
