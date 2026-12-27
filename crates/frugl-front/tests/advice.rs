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
    // The `}` of the loop, which the last `}` closes and then of the `fn`.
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
    // A byte order mark is no indentation of the first line.
    let f = "fn f(x: f32[4]) -> f32[4] {\n    return x;\n";
    let src = format!("\u{feff}{f}}}\n{f}");
    says(&src, (5, 14), "expected `}` here, found end of file");
    assert_eq!(note(&src).0, (4, 27));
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
    // A `}` at the end of a line is not the one too many.
    let end = "fn f(x: f32[4]) -> f32[4] {\n  let y = x;\n  return y; }\n";
    says(&format!("{end}{G}}}\n"), (5, 1), msg);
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
        ("h++;", 3, "`++` is not supported, write `h = h + 1;`"),
        (
            "h as f32;",
            3,
            "expected a statement, found `h as f32`, write `let y = h as f32;` to use its value \
             or leave it out",
        ),
    ]);
}

#[test]
fn a_last_line_that_is_a_value_is_told_to_return() {
    for value in ["x - -y", "ret as f32"] {
        says(
            &format!("fn f(x: f32[4], y: f32[4]) -> f32[4] {{\n  let ret = x;\n  {value}\n}}\n"),
            (3, 3),
            &format!("expected a statement, found `{value}`, write `return {value};` to return it"),
        );
    }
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
            "for l in 1:2*L + 1 { }",
            12,
            "a range has two points, write `1..2 * L + 1`",
        ),
        ("for l in 0:8:2 { }", 12, how),
        (
            "for l in L:",
            12,
            "a `for` needs both ends of its range, write `0..L`",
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

#[test]
fn numbers_of_other_languages_say_what_to_write() {
    let cases = [
        ("1_000", 11, "invalid number `1_000`, write `1000`"),
        ("0x10", 11, "invalid number `0x10`, write `16`"),
        ("3e-4f", 11, "invalid number `3e-4f`, write `3e-4`"),
        ("2f", 11, "invalid number `2f`, write `2.0`"),
        (
            "2x",
            11,
            "invalid number `2x`, a product needs its `*`, write `2 * x`",
        ),
        // `L` is a constant as often as the end of a number of C.
        (
            "2L",
            11,
            "invalid number `2L`, a product needs its `*`, write `2 * L`",
        ),
        ("10K", 11, "write `10000`"),
        ("2M", 11, "write `2000000`"),
        ("1,000,000", 11, "a number has no commas, write `1000000`"),
        // A decimal comma, so that `0001` is not what is meant.
        ("0,001", 12, "expected `;` here, found `,`"),
        (
            "0.1%",
            11,
            "`%` is the rest of a division, write `0.1 / 100.0` for a percentage",
        ),
        ("\"3e-4\"", 11, "a number has no quotes, write `3e-4`"),
        (
            "\"small\"",
            11,
            "a string is not a value, it only names a file in `train`, as in \
             `tokens(\"file\", B, T)`",
        ),
    ];
    for (n, col, msg) in cases {
        says(&format!("const N = {n};\n{G}"), (1, col), msg);
    }
}

#[test]
fn signs_of_a_page_say_which_key_to_press() {
    let cases = [
        ("1 − 2", 13, "`−`, write the `-` of the keyboard"),
        ("1 × 2", 13, "`×`, write `*`"),
        ("2 ÷ 1", 13, "`÷`, write `/`"),
        ("“a”", 11, "`“`, write the `\"` of the keyboard"),
        ("2² ", 12, "`²`, write `** 2`"),
        (
            "1 +\u{a0}2",
            14,
            "U+00A0, which looks like a space or like nothing, write a space",
        ),
        ("（1)", 11, "`（`, write `(`"),
        (
            "1 ? 2 : 3",
            13,
            "`?`, write `where(c, a, b)` to pick a value",
        ),
        (
            "1 + \\",
            15,
            "`\\`, a line goes on without it, up to its `;`",
        ),
        (
            "größe",
            13,
            "`ö`, a name has only the letters a to z, digits and `_`",
        ),
    ];
    for (n, col, msg) in cases {
        let msg = format!("unexpected character {msg}");
        says(&format!("const N = {n};\n{G}"), (1, col), &msg);
    }
}

/// A whole program whose only unknown part is `clauses`, the last line of
/// its `train` block.
fn train(clauses: &str) -> String {
    format!(
        "model M {{\n  param w: f32[8, 8] = zeros;\n}}\n{F}train t {{\n  model M;\n  \
         data d = tokens(\"d.bin\", 2, 4), val = tokens(\"v.bin\", 2, 4);\n  {clauses}\n}}\n"
    )
}

/// The function that [`train`] calls, which is three lines.
const F: &str = "fn forward(m: M, idx: i32[2, 4]) -> f32[2, 4, 8] {\n  return m.w[idx];\n}\n";

/// The clauses that [`train`] leaves out.
const LOSS: &str = "loss mean(cross_entropy(forward(model, batch.idx), batch.tgt));";

/// The error of each last line of the `train` block, as (clause, column,
/// message), with a loss and an optimizer above it.
fn clauses(cases: &[(&str, usize, &str)]) {
    for (clause, col, msg) in cases {
        let src = train(&format!(
            "{LOSS}\n  optimizer AdamW(lr = 1e-3);\n  {clause}"
        ));
        says(&src, (12, *col), msg);
    }
}

#[test]
fn a_count_says_what_it_got() {
    let whole = "must be a positive integer";
    clauses(&[
        (
            "steps 1e4;",
            9,
            &format!("`steps` {whole}, write `10000` for 10000.0"),
        ),
        ("steps 0;", 9, &format!("`steps` {whole}, got 0")),
        ("steps 2.5;", 9, &format!("`steps` {whole}, got 2.5")),
        ("steps \"100\";", 9, "a number has no quotes, write `100`"),
        ("steps 10,000;", 9, "a number has no commas, write `10000`"),
        (
            "budget 24TB;",
            10,
            "invalid number `24TB`, a size is in B, KB, MB, GB, KiB, MiB or GiB and a product \
             needs its `*`",
        ),
        (
            "accumulate -1;",
            14,
            &format!("`accumulate` {whole}, got -1"),
        ),
    ]);
}

/// A function on a line of its own that is `body`, with a model `GPT` that
/// has a param `wte` above it.
fn body(params: &str, body: &str) -> String {
    format!(
        "model GPT {{\n  param wte: f32[8, 4] = zeros;\n}}\nfn f({params}) -> f32[4, 4] {{\n  \
         return {body};\n}}\n"
    )
}

#[test]
fn a_param_without_its_model_says_where_it_is() {
    let m = "m: GPT, idx: i32[4]";
    says(
        &body(m, "wte[idx]"),
        (5, 10),
        "unknown name `wte`, write `m.wte`",
    );
    says(
        &body(m, "self.wte[idx]"),
        (5, 10),
        "unknown name `self`, write `m`, the model of this function",
    );
    says(
        &body(m, "GPT.wte[idx]"),
        (5, 10),
        "unknown name `GPT`, write `m`, the model of this function",
    );
    says(
        &body("idx: i32[4]", "wte[idx]"),
        (5, 10),
        "unknown name `wte`, it is a param of `GPT`, take the model as an argument `m: GPT` and \
         write `m.wte`",
    );
    compile(&body(m, "m.wte[idx]")).unwrap();
}

#[test]
fn a_param_is_not_a_layer() {
    let m = "m: GPT, idx: i32[4]";
    says(
        &body(m, "m.wte(idx)"),
        (5, 12),
        "`m.wte` is a tensor and not a function, write `m.wte[idx]` for its rows or \
         `x @ m.wte.T` for a layer",
    );
    says(
        &body(m, "m.wte.weight[idx]"),
        (5, 10),
        "f32[8,4] has no field `weight`, it is the tensor itself, leave this out",
    );
    says(
        &body("x: f32[4, 4]", "nn.Linear(4, 4)(x)"),
        (5, 13),
        "unknown function `Linear`, write `param w: f32[O, I] = normal(0.02);` in the model and \
         `linear(x, m.w)` here",
    );
}

#[test]
fn a_name_that_is_nowhere_says_how_to_declare_it() {
    says(
        &body("x: f32[4, 4]", "x * gain"),
        (5, 14),
        "unknown name `gain`, write `let gain = ...;` above to give it a value",
    );
    says(
        "const N = WIDTH;\n",
        (1, 11),
        "unknown name `WIDTH`, write `const WIDTH = ...;` above to give it a value",
    );
    says(
        &body("x: f32[4, 4]", "zap(x)"),
        (5, 10),
        "unknown function `zap`, write it as `fn zap(...) -> ... { ... }`",
    );
}

#[test]
fn values_of_libraries_say_what_to_write() {
    let x = "x: f32[4, 4]";
    for (value, msg) in [
        ("np.pi", "there is no `np`, write `pi`"),
        ("math.pi", "there is no `math`, write `pi`"),
        (
            "torch.inf",
            "there is no `torch`, write `-1e9` for the scores that a mask hides from `softmax`",
        ),
        (
            "torch.float32",
            "there is no `torch`, write `x as f32` to convert",
        ),
        (
            "torch.strided",
            "there is no `torch`, frugl has its own functions and imports none",
        ),
    ] {
        says(&body(x, &format!("x * {value}")), (5, 14), msg);
    }
}

#[test]
fn types_of_pytorch_say_what_to_write() {
    let sizes = "a tensor has its sizes as in `f32[B, T]` and a number is `f32`";
    for (ty, msg) in [
        ("Tensor", format!("unknown type `Tensor`, {sizes}")),
        ("float", format!("unknown type `float`, {sizes}")),
        ("float32[4]", "unknown dtype `float32`, write `f32`".into()),
        (
            "bfloat16[4]",
            "unknown dtype `bfloat16`, write `bf16`".into(),
        ),
        ("long[4]", "unknown dtype `long`, write `i32`".into()),
        (
            "Config",
            "unknown type `Config`, write a tensor such as `f32[B, T]`, a model such as `GPT` \
             or `int`"
                .into(),
        ),
        ("GTP", "unknown type `GTP`, did you mean `GPT`?".into()),
    ] {
        says(&body(&format!("x: {ty}"), "x"), (4, 9), &msg);
    }
}

#[test]
fn the_loss_says_what_it_reads() {
    let loss = |forward: &str, tgt: &str| {
        train(&format!(
            "loss mean(cross_entropy(forward({forward}), {tgt}));\n  optimizer AdamW(lr = 1e-3);"
        ))
    };
    let model = "the loss calls the model `model`";
    for (forward, tgt, col, msg) in [
        (
            "m, batch.idx",
            "batch.tgt",
            35,
            &*format!("unknown name `m`, {model}"),
        ),
        (
            "M, batch.idx",
            "batch.tgt",
            35,
            &format!("unknown name `M`, {model}"),
        ),
        (
            "model, idx",
            "batch.tgt",
            42,
            "unknown name `idx`, write `batch.idx`",
        ),
        (
            "model, batch.idx",
            "targets",
            54,
            "unknown name `targets`, write `batch.tgt`",
        ),
        (
            "model, prompt",
            "batch.tgt",
            42,
            "unknown name `prompt`, the loss reads `model`, `batch` and constants, as in \
             `forward(model, batch.idx)`",
        ),
        (
            "model, batch.idx",
            "batch",
            54,
            "expected a tensor, got a batch, write one of its tensors, as in `batch.idx`",
        ),
    ] {
        says(&loss(forward, tgt), (10, col), msg);
    }
    compile(&loss("model, batch.idx", "batch.tgt")).unwrap();
}

/// Each name that PyTorch has and frugl does not, with the code that the
/// message gives for it.
#[test]
fn functions_of_pytorch_say_code_that_compiles() {
    let f = |code: &str| {
        format!(
            "fn f(x: f32[4, 4], y: f32[4, 4], a: f32[4, 4], b: f32[4, 4], w: f32[4, 4], \
             idx: i32[4], table: f32[9, 4]) -> f32[] {{\n  let n = 4;\n  let o = {code};\n  \
             return mean(o as f32);\n}}\n"
        )
    };
    for (name, code) in [
        ("std", "sqrt(mean((x - mean(x, -1, keep)) ** 2, -1, keep))"),
        ("var", "mean((x - mean(x, -1, keep)) ** 2, -1, keep)"),
        ("argmax", "topk(x, 1).indices"),
        ("sort", "topk(x, n).values"),
        ("argsort", "topk(x, n).indices"),
        ("lerp", "a + (b - a) * w"),
        ("leaky_relu", "where(x > 0.0, x, 0.01 * x)"),
        (
            "elu",
            "where(x > 0.0, x, exp(where(x > 0.0, 0.0, x)) - 1.0)",
        ),
        ("softplus", "max(x, 0.0) + log(1.0 + exp(-abs(x)))"),
        ("mish", "x * tanh(max(x, 0.0) + log(1.0 + exp(-abs(x))))"),
        ("swish", "silu(x)"),
        ("erf", "gelu(x)"),
        ("one_hot", "table[idx]"),
        ("index_select", "table[idx]"),
        ("mse_loss", "mean((x - y) ** 2)"),
        ("l1_loss", "mean(abs(x - y))"),
        (
            "binary_cross_entropy_with_logits",
            "mean(max(x, 0.0) - x * y + log(1.0 + exp(-abs(x))))",
        ),
        ("square", "x ** 2"),
        ("logsumexp", "log(sum(exp(x), -1))"),
        ("Dropout", "dropout(x, 0.1)"),
        ("ceil", "-floor(-n)"),
        (
            "ceil",
            "(x as i32 as f32) + where(x > (x as i32 as f32), 1.0, 0.0)",
        ),
        ("round", "floor(n + 0.5)"),
        ("round", "where(x < 0.0, x - 0.5, x + 0.5) as i32 as f32"),
        ("glu", "a / (1.0 + exp(min(-b, 80.0)))"),
        ("linspace", "a + (b - a) * arange(n) / (n - 1.0)"),
        ("outer", "reshape(a, n, 1) * b"),
        (
            "binary_cross_entropy",
            "-mean(y * log(p) + (1.0 - y) * log(1.0 - p))",
        ),
        (
            "scaled_dot_product_attention",
            "softmax(q @ k.T / sqrt(D), -1) @ v",
        ),
        ("MultiheadAttention", "attention(query, key, value, heads)"),
    ] {
        let errs = compile(&f(&format!("{name}(x)"))).unwrap_err();
        let msg = &errs[0].message;
        assert!(
            msg.starts_with(&format!("unknown function `{name}`")),
            "{msg}"
        );
        assert!(msg.contains(&format!("`{code}`")), "{msg}");
    }
    says(
        &f("f32(x)"),
        (3, 11),
        "`f32` is a type, write `x as f32` to convert",
    );
}

/// The functions of PyTorch that get advice of their own.
const TORCH: &str = "relu sigmoid transpose t swapaxes matmul bmm mm dot einsum view flatten \
    squeeze unsqueeze expand repeat expand_as split chunk size len numel clone copy pow clamp clip \
    embedding tril triu masked_fill to float type long int zeros_like ones_like log_softmax cat \
    concatenate stack roll maximum tan sinh cosh log2 log10 log1p exp2 expm1 sign std var argmax \
    sort argsort randint rand_like randn_like uniform lerp leaky_relu elu softplus mish \
    swish glu erf layer_norm rms_norm LayerNorm RMSNorm scaled_dot_product_attention \
    MultiheadAttention one_hot gather index_select take mse_loss MSELoss l1_loss L1Loss nll_loss \
    NLLLoss CrossEntropyLoss binary_cross_entropy_with_logits BCEWithLogitsLoss \
    binary_cross_entropy BCELoss max_pool2d avg_pool2d adaptive_avg_pool2d conv1d detach \
    no_grad full full_like linspace range outer square ceil round logsumexp cuda cpu \
    contiguous item requires_grad_ numpy tolist checkpoint f32 bf16 f16 i32 Linear Embedding \
    Parameter Dropout GELU ReLU Sequential ModuleList minimum add sub subtract mul \
    multiply div divide true_divide neg negative relu6";

#[test]
fn every_code_that_is_shown_for_a_function_compiles() {
    let mut compiled = 0;
    for name in TORCH.split_whitespace() {
        let src = format!("fn f(x: f32[4]) -> f32[4] {{\n  return {name}(x);\n}}\n");
        let msg = compile(&src).unwrap_err()[0].message.clone();
        let own = !msg.contains("did you mean") && !msg.contains(&format!("`fn {name}("));
        assert!(own, "{msg}");
        // The message names the function first.
        for code in msg.split('`').skip(3).step_by(2) {
            // An option, a form with gaps or the name of a function or clause.
            let word = |c: char| c.is_ascii_alphanumeric() || c == '_';
            if code.starts_with("--") || code.contains("...") || code.chars().all(word) {
                continue;
            }
            let (param, code) = match code.strip_prefix("param ") {
                Some(_) => (code.replace("w:", "own:").replace("wte:", "own:"), "x"),
                None => (String::new(), code),
            };
            // Names that stand for other things in other advice.
            let own = match name {
                "outer" => "let a = reshape(x[0:1], 4);\n  let b = a;",
                "cat" | "concatenate" => "let n = 1;",
                "roll" => "let n = 1;\n  let k = 1;",
                "layer_norm" | "rms_norm" | "LayerNorm" | "RMSNorm" => "let bias = scale;",
                _ => "",
            };
            let src = format!(
                "const D = 4;\nconst I = 4;\nconst O = 4;\nconst V = 9;\nmodel M {{\n  \
                 param w: f32[4, 4] = zeros;\n  param wte: f32[9, 4] = zeros;\n  {param}\n}}\n\
                 fn f(m: M, x: f32[4, 4], idx: i32[4]) -> f32[] {{\n  \
                 let y = x;\n  let a = x;\n  let b = x;\n  let w = x;\n  let p = x;\n  \
                 let q = x;\n  let k = x;\n  let v = x;\n  let logits = x;\n  let scale = reshape(x[0:1], 4);\n  \
                 let scores = x;\n  let targets = idx;\n  let table = m.wte;\n  \
                 let query = reshape(x, 2, 2, 4);\n  let key = query;\n  let value = query;\n  \
                 let heads = 2;\n  let n = 4;\n  let lo = 0.0;\n  let hi = 1.0;\n  {own}\n  \
                 let o = {code};\n  return mean(x[0:1, 0:1] + (o as f32));\n}}\n"
            );
            if let Err(e) = compile(&src) {
                panic!("{name}: {}", render_all(&e, "t.frugl", &src));
            }
            compiled += 1;
        }
    }
    assert!(compiled > 90, "{compiled}");
}

#[test]
fn a_wrong_number_of_arguments_shows_a_call() {
    for (call, takes, write) in [
        ("dropout(x)", "2 arguments, got 1", "dropout(x, 0.1)"),
        ("arange(0, 4, 1)", "1 argument, got 3", "arange(n)"),
        ("tanh(x, 1)", "1 argument, got 2", "tanh(x)"),
        (
            "where(x > 0.0)",
            "3 arguments, got 1",
            "where(x > 0.0, a, b)",
        ),
    ] {
        let name = call.split('(').next().unwrap();
        says(
            &body("x: f32[4, 4]", call),
            (5, 10),
            &format!("`{name}` takes {takes}, write `{write}`"),
        );
    }
}

/// The first note of the first error of `src`.
fn first_note(src: &str) -> String {
    compile(src).unwrap_err()[0].notes[0].message.clone()
}

#[test]
fn settings_of_other_trainers_say_where_they_go() {
    let cases = [
        (
            "lr 3e-4;",
            "the optimizer takes it, as in `optimizer AdamW(lr = 1e-3);`",
        ),
        (
            "weight_decay 0.1;",
            "the optimizer takes it, as in `optimizer AdamW(lr = 1e-3, wd = 0.1);`",
        ),
        (
            "warmup 100;",
            "a schedule goes in the `step` of an optimizer, which gets the step number `t`",
        ),
        (
            "batch_size 32;",
            "`B` and `T` of the data give it, as in `data train = tokens(\"file\", B, T);`",
        ),
        (
            "betas (0.9, 0.95);",
            "`AdamW` takes them, as in `optimizer AdamW(lr = 1e-3, b1 = 0.9, b2 = 0.95);`",
        ),
        (
            "momentum 0.9;",
            "it is `b1` of `AdamW`, as in `optimizer AdamW(lr = 1e-3, b1 = 0.9);`",
        ),
        (
            "eps 1e-8;",
            "the optimizer takes it, as in `optimizer AdamW(lr = 1e-3, eps = 1e-8);`",
        ),
        ("device cuda;", "`--backend` picks where the program runs"),
        ("seed 1;", "`frugl train --seed N` sets it"),
        (
            "val = tokens(\"v\", 2, 4);",
            "add it to the data, as in `data train = tokens(\"a\", B, T), \
             val = tokens(\"b\", B, T);`",
        ),
        (
            "eval_interval 100;",
            "write `eval every 100 on val batches 4;`",
        ),
        ("grad_clip 1.0;", "write `clip_grad_norm 1.0;`"),
        ("max_memory 8 GB;", "write `budget 64 MiB;`"),
        (
            "precision bf16;",
            "write `allow store bf16 for activations;`",
        ),
    ];
    for (clause, msg) in cases {
        let word = clause.split(' ').next().unwrap();
        let msg = format!("there is no train clause `{word}`, {msg}");
        clauses(&[(clause, 3, &msg)]);
        // The clauses that the message shows, but for the data of `train`.
        for shown in msg.split('`').filter(|s| s.ends_with(';')) {
            if !shown.starts_with("data ") {
                a_clause_compiles(shown);
            }
        }
    }
}

/// Compiles a `train` block that has `clause`, in a model with a second
/// param that can be frozen.
fn a_clause_compiles(clause: &str) {
    let mut lines = vec![LOSS, clause];
    if !clause.starts_with("optimizer") {
        lines.push("optimizer AdamW(lr = 1e-3);");
    }
    if clause.starts_with("store") {
        lines.push("freeze q;");
    }
    let q = "model M {\n  param q: f32[64, 64] = zeros;\n";
    let src = train(&lines.join("\n  ")).replace("model M {\n", q);
    if let Err(e) = compile(&src) {
        panic!("{}", render_all(&e, "t.frugl", &src));
    }
}

#[test]
fn a_clause_that_is_cut_short_shows_a_whole_one() {
    let rest = format!("{LOSS}\n  optimizer AdamW(lr = 1e-3);\n  ");
    for (clause, whole) in [
        ("allow bf16;", "allow store bf16 for activations;"),
        ("store q4;", "store q4 for frozen;"),
        ("steps;", "steps 1000;"),
    ] {
        let note = first_note(&train(&format!("{rest}{clause}")));
        assert_eq!(note, format!("write it as in `{whole}`"), "{clause}");
        a_clause_compiles(whole);
    }
    clauses(&[
        (
            "steps: 100;",
            8,
            "`steps` takes no `:`, its value comes right after it",
        ),
        (
            "store bf16 for activations;",
            18,
            "`store` is for the frozen params, write `allow store bf16 for activations;`",
        ),
    ]);
    let both = "allow store bf16 for activations, store int8 for optimizer;";
    a_clause_compiles(both);
    let two = "allow store bf16 for activations;\n  allow store int8 for optimizer;";
    let msg = &compile(&train(&format!("{rest}{two}"))).unwrap_err()[0].message;
    assert_eq!(
        *msg,
        format!("duplicate `allow` clause, write one, as in `{both}`")
    );
}

#[test]
fn data_without_a_name_shows_one() {
    for data in ["\"d.bin\"", "tokens(\"d.bin\", 2, 4)"] {
        let src = train(LOSS).replace("data d = ", &format!("data {data};\n  data d = "));
        says(
            &src,
            (9, 8),
            "name the data, as in `data train = tokens(\"file\", B, T);`",
        );
    }
}

#[test]
fn an_optimizer_of_pytorch_says_what_to_write() {
    let by_itself = "the optimizer gets the params of the model by itself, leave this out";
    for (call, col, msg) in [
        (
            "torch.optim.AdamW(lr = 1e-3)",
            13,
            "an optimizer has one name, as in `optimizer AdamW(lr = 1e-3);`",
        ),
        (
            "AdamW(lr = 1e-3, betas = (0.9, 0.95))",
            30,
            "an argument is one value and not a pair, `AdamW` takes `b1 = 0.9, b2 = 0.95`",
        ),
        (
            "AdamW(lr = 1e-3, betas = (1.0 - 0.1, 0.95))",
            30,
            "an argument is one value and not a pair, `AdamW` takes `b1 = 1.0 - 0.1, b2 = 0.95`",
        ),
        (
            "AdamW(lr: 1e-3)",
            21,
            "an argument takes `=`, write `lr = ...`",
        ),
        ("AdamW(params, lr = 1e-3)", 19, by_itself),
        ("AdamW(model.parameters(), lr = 1e-3)", 19, by_itself),
        (
            "AdamW()",
            13,
            "optimizer `AdamW` needs a value for `lr`, as in `AdamW(lr = 1e-3)`",
        ),
        (
            "AdamW(lr = 1e-3 * t)",
            31,
            "`t` is the step number only in `step`, here write `batch.step`, as in \
             `lr = 1e-3 * where(batch.step < 100, batch.step / 100, 1.0)`",
        ),
        (
            "AdamW(lr = RATE)",
            24,
            "unknown name `RATE`, write `const RATE = ...;` outside of the braces to give it a \
             value",
        ),
    ] {
        says(
            &train(&format!("{LOSS}\n  optimizer {call};")),
            (11, col),
            msg,
        );
    }
    // Outside of `step`, `t` is the constant.
    let src = train(&format!("{LOSS}\n  optimizer AdamW(lr = t);"));
    compile(&format!("const t = 1e-3;\n{src}")).unwrap();
    // A schedule reads the step number of the batch.
    let warm = "where(batch.step < 10, batch.step / 10, 1.0)";
    compile(&train(&format!(
        "{LOSS}\n  optimizer AdamW(lr = 1e-3 * {warm}, b1 = 0.9 * {warm});"
    )))
    .unwrap();
    says(
        &train(&format!(
            "{LOSS}\n  optimizer AdamW(lr = 1e-3 * batch.idx);"
        )),
        (11, 37),
        "an optimizer value reads only `batch.step` of the batch, leave `batch.idx` out",
    );
    compile(&train(&format!(
        "{LOSS}\n  optimizer AdamW(lr = 1e-3, b1 = 0.9, b2 = 0.95);"
    )))
    .unwrap();
}

/// A program that trains with `optimizer Mom(call)`, which has the params
/// `params` and moves with `lr` and `betas`.
fn own(params: &str, call: &str) -> String {
    let mom = format!(
        "optimizer Mom({params}) {{\n  state m = zeros;\n  step(p, g, t) {{\n    \
         m = betas * m + g;\n    p = p - lr * m;\n  }}\n}}\n"
    );
    mom + &train(&format!("{LOSS}\n  optimizer Mom({call});"))
}

#[test]
fn an_optimizer_with_names_of_its_own_compiles() {
    for call in [
        "lr = 0.1, betas = 0.9",
        "lr = 0.1, betas = (1.0 - 0.1)",
        "lr = 0.1, betas = (1.0 - 0.1) * 0.5",
        "betas = (0.9), lr = (0.1)",
        // The first one counts.
        "lr = 0.1, betas = 0.9, lr = t",
    ] {
        let src = own("lr: f32, betas: f32", call);
        if let Err(e) = compile(&src) {
            panic!("{call}: {}", render_all(&e, "t.frugl", &src));
        }
    }
}

#[test]
fn a_clause_that_is_missing_is_shown() {
    let src = train("optimizer AdamW(lr = 1e-3);");
    says(
        &src,
        (7, 7),
        &format!("train block `t` needs a `loss` clause, such as `{LOSS}`"),
    );
    says(
        &src.replace("  model M;\n", ""),
        (7, 7),
        "train block `t` needs a `model` clause, such as `model M;`",
    );
    says(
        &src.replace("model M;", "model N;"),
        (8, 9),
        "unknown model `N`, the program has `M`",
    );
}

#[test]
fn a_name_with_other_capitals_is_the_nearest() {
    for (from, to) in [("m.wte", "m.WTE"), ("[idx]", "[IDX]")] {
        let src = body("m: GPT, idx: i32[4]", "m.wte[idx]").replace(from, to);
        let msg = &compile(&src).unwrap_err()[0].message;
        let right = from.trim_matches(['m', '.', '[', ']']);
        assert!(
            msg.ends_with(&format!(", did you mean `{right}`?")),
            "{msg}"
        );
    }
    says(
        "const L = 4;\nfn f(x: f32[L]) -> f32[l] {\n  return x;\n}\n",
        (2, 24),
        "unknown name `l`, did you mean `L`?",
    );
}
