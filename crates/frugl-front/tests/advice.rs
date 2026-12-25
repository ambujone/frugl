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
