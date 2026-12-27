//! Functions that return more than one value.

use frugl_front::{compile, line_col};

const TWO: &str = "fn two(x: f32[4]) -> f32[4], f32[] {\n  return 2.0 * x, sum(x);\n}\n";

/// Line, column and message of the first error of `TWO` and `f`.
fn first(f: &str) -> ((usize, usize), String) {
    let src = format!("{TWO}{f}");
    let e = &compile(&src).expect_err(&src)[0];
    (line_col(&src, e.span.lo as usize), e.message.clone())
}

#[test]
fn let_names_each_value() {
    let f = "fn f(x: f32[4]) -> f32[4] {\n  let y, s = two(x);\n  return y * s;\n}\n";
    compile(&format!("{TWO}{f}")).unwrap();
}

#[test]
fn a_wrong_count_says_what_to_write() {
    for (f, place, msg) in [
        (
            "fn f(x: f32[4]) -> f32[4] {\n  let y = two(x);\n  return y;\n}\n",
            (5, 11),
            "this gives 2 values, name 2 as in `let a, b = ...;`",
        ),
        (
            "fn f(x: f32[4]) -> f32[4] {\n  let a, b, c = two(x);\n  return a;\n}\n",
            (5, 17),
            "this gives 2 values, name 2 as in `let a, b = ...;`",
        ),
        (
            "fn f(x: f32[4]) -> f32[4] {\n  let a, b = x;\n  return a;\n}\n",
            (5, 14),
            "this gives one value, name one, as in `let a = ...;`",
        ),
        (
            "fn f(x: f32[4]) -> f32[4] {\n  return two(x) + 1.0;\n}\n",
            (5, 10),
            "`+` cannot take 2 values, name each, as in `let a, b = ...;`",
        ),
        (
            "fn f(x: f32[4]) -> f32[4] {\n  return x, x;\n}\n",
            (5, 3),
            "`f` returns 2 values but its signature says 1",
        ),
        (
            "fn f(x: f32[4]) -> f32[4] {\n  var y = x;\n  y = two(x);\n  return y;\n}\n",
            (6, 7),
            "this gives 2 values, name each with `let a, b = ...;` first",
        ),
        (
            "fn f(x: f32[4]) -> f32[4] {\n  let a, a = two(x);\n  return a;\n}\n",
            (5, 10),
            "`a` is named twice, give each value its own name",
        ),
        (
            "fn f(x: f32[4]) -> f32[4], f32[], f32[] {\n  return two(x);\n}\n",
            (5, 10),
            "`f` returns 2 values, expected 3 values",
        ),
        (
            "fn f(x: f32[4]) {\n  return x, x;\n}\n",
            (5, 3),
            "`f` returns 2 values, say their types, as in `-> f32[B], f32[B]`",
        ),
    ] {
        assert_eq!(first(f), (place, msg.to_string()), "{f}");
    }
}

#[test]
fn a_call_passes_its_values_on() {
    let f = "fn f(x: f32[4]) -> f32[4], f32[] {\n  return two(x);\n}\n";
    let g = "fn g(x: f32[4]) -> f32[4] {\n  let y, s = f(x);\n  return y * s;\n}\n";
    compile(&format!("{TWO}{f}{g}")).unwrap();
}

/// The loss cannot name values with `let`, so the error says where to.
#[test]
fn the_loss_names_values_in_a_function() {
    let src = "const V = 8;\nmodel M { param w: f32[V, V] = normal(0.1); }\n\
               fn f(m: M, idx: i32[2, 4]) -> f32[2, 4, V], f32[] {\n  \
               let x = m.w[idx];\n  return x, mean(x * x);\n}\n\
               train t {\n  model M;\n  data train = tokens(\"a.txt\", 2, 4);\n  \
               loss mean(cross_entropy(f(model, batch.idx), batch.tgt));\n  \
               optimizer AdamW(lr = 1e-3);\n  steps 2;\n}\n";
    let e = &compile(src).expect_err(src)[0];
    assert_eq!(line_col(src, e.span.lo as usize), (10, 27));
    assert_eq!(
        e.message,
        "expected a tensor, got 2 values, name each with `let a, b = ...;` in a function \
         of your own and call it here"
    );
}
