//! One case per class of compile error. Each case names the source text
//! where the error must point and the start of its message.

use frugl_front::{compile, line_col, render_all};

/// Asserts that the first error in `src` starts at the first occurrence of
/// `at` and that its rendered message starts with `msg`.
fn fails(src: &str, at: &str, msg: &str) {
    let errs = match compile(src) {
        Ok(_) => panic!("expected an error for:\n{src}"),
        Err(e) => e,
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

const LINEAR: &str = "\
const B = 2;
const T = 3;
const C = 4;
fn linear[..N, I, O](x: f32[..N, I], w: f32[O, I], b: f32[O]) -> f32[..N, O] {
  return x @ w.T + b;
}
";

fn with_linear(src: &str) -> String {
    format!("{LINEAR}{src}")
}

#[test]
fn tensor_names_of_params() {
    let model =
        |from: &str, ty: &str| format!("model M {{ param w: {ty} = zeros from \"{from}\"; }}");
    let msg = "a tensor name is not empty and has no brace but those of `{}` and of lists of indices, such as `{0..3,4..7}`";
    fails(&model("", "f32[2, 3]"), "\"\"", msg);
    fails(&model("a.{l}", "f32[2, 3]"), "\"a.", msg);
    fails(
        &model("a.{}", "f32"),
        "\"a.",
        "each `{}` is the index of one of the first axes and this param has 0 axes",
    );
    fails(
        &model("a.{}.b.{}", "f32[2]"),
        "\"a.",
        "each `{}` is the index of one of the first axes and this param has 1 axis",
    );
    assert!(compile(&model("layers.{}.w", "f32[2, 3]")).is_ok());
    assert!(compile(&model("layers.{}.experts.{}.w", "f32[2, 3, 4]")).is_ok());
    for bad in ["a.{0,}", "a.{1..}", "a.{0..x}", "a.{{}}", "a.}{", "a.{}}{"] {
        fails(&model(bad, "f32[2, 3]"), "\"a.", msg);
    }
    fails(
        &model("a.{0..3,5}", "f32[3]"),
        "\"a.",
        "`{0..3,5}` lists 4 indices and axis 0 of this param has 3",
    );
    let names = |from| frugl_front::tensor_names(from, &[3, 2, 4]).unwrap();
    let (list, shape) = names("a.{0..2,7}.b.{}.w");
    let all = [
        "a.0.b.0.w",
        "a.0.b.1.w",
        "a.1.b.0.w",
        "a.1.b.1.w",
        "a.7.b.0.w",
        "a.7.b.1.w",
    ];
    assert_eq!((list, shape), (all.map(String::from).to_vec(), vec![4]));
    assert_eq!(names("w"), (vec!["w".into()], vec![3, 2, 4]));
}

#[test]
fn lexing() {
    fails("const X = 3 $ 4;", "$", "unexpected character `$`");
    fails("const X = 3x;", "3x", "invalid number `3x`");
    fails("const X = 3MiBs;", "3M", "invalid number `3MiBs`");
    fails(
        "train t { model M from \"a.bin; }",
        "\"a",
        "unterminated string",
    );
}

#[test]
fn parsing() {
    fails(
        "const X = 3\nconst Y = 4;",
        "\nconst Y",
        "expected `;` here, found `const`",
    );
    fails(
        "fn f(x: f32[2]) -> f32[2] { let for = x; return x; }",
        "for =",
        "`for` is a reserved word",
    );
    fails(
        "fn f(x: f33[2]) -> f32[2] { return x; }",
        "f33",
        "unknown dtype `f33`",
    );
    fails(
        "fn f(x: f32[2]) -> f32[2] { x + 1; return x; }",
        "x + 1",
        "expected a statement",
    );
}

#[test]
fn syntax_from_other_languages() {
    fails(
        "/* note */\nconst X = 1;",
        "/*",
        "comments start with `//` and run to the end of the line",
    );
    fails(
        "# note\nconst X = 1;",
        "#",
        "comments start with `//` and run to the end of the line",
    );
    fails(
        "fn f(x: f32[2]) -> f32[2] { var y = x; y += x; return y; }",
        "+=",
        "`+=` is not supported, write `y = y + ...`",
    );
    fails(
        "fn f(x: f32[2]) -> f32[2] { x * 2.0 }",
        "x * 2.0",
        "expected a statement, found `x * 2.0`, write `return x * 2.0;` to return it",
    );
    fails(
        "fn f(x: f32[2]) -> f32[2] { return where(x > 0.0 && x < 1.0, x, 0.0); }",
        "&&",
        "there is no `&&` or `||`, nest `where` instead, as in `where(a, where(b, p, q), q)`",
    );
    fails(
        "fn f(x: f32[2]) -> f32[2] { return where(0.0 < x < 1.0, x, 0.0); }",
        "< 1.0",
        "comparisons cannot be chained and there is no `and`, nest `where` instead, as in `where(0.0 < x, where(x < 1.0, p, q), q)`",
    );
    fails(
        "fn f(x: f64[2]) -> f32[2] { return x; }",
        "f64",
        "unknown dtype `f64`, use f32, bf16, f16, i32, i8 or bool",
    );
}

#[test]
fn duplicate_and_builtin_names() {
    fails(
        "const X = 1;\nconst X = 2;",
        "X = 2",
        "`X` is defined twice",
    );
    fails(
        "model A { param w: f32[2] = zeros; }\nmodel B { param w: f32[2] = zeros; }\n\
         fn f(a: A, b: B) -> f32[2] { return a.w + b.w; }",
        "w: f32[2] = zeros; }\nfn",
        "models `A` and `B` both have a param `w`, rename one to use both in one function",
    );
    fails(
        "fn mean(x: f32[2]) -> f32[2] { return x; }",
        "mean",
        "`mean` is the name of a builtin function",
    );
}

#[test]
fn unknown_names() {
    let f = |body: &str| with_linear(&format!("fn f(x: f32[C]) -> f32[C] {{ {body} }}"));
    fails(&f("return x + y;"), "y;", "unknown name `y`");
    fails(&f("return relu(x);"), "relu", "unknown function `relu`");
    fails(
        &f("return x + linear;"),
        "linear;",
        "`linear` is a function, not a value",
    );
    fails(
        "fn f[..N](x: f32[..N]) -> f32[..N] { return x * N; }",
        "N; }",
        "`N` is a shape pack, not a value",
    );
    fails(
        "fn f(x: f32[Q]) -> f32[2] { return x; }",
        "Q]",
        "unknown name `Q`",
    );
}

#[test]
fn signature_names_are_reported_once() {
    let src = "fn f(x: f32[N, D]) -> f32[N, D] { return x; }";
    fails(
        src,
        "N, D]) ->",
        "unknown name `N`, declare shape variables in brackets: `fn f[N, D](...)`",
    );
    assert_eq!(compile(src).unwrap_err().len(), 2);
    let src = "fn half[D](x: f32[2*D]) -> f32[D] { return x[0:D]; }";
    fails(src, "D]) ->", "shape variable `D` must first appear alone");
    assert_eq!(compile(src).unwrap_err().len(), 1);
}

#[test]
fn hints_for_functions_from_other_frameworks() {
    let f = |body: &str| format!("fn f(x: f32[2, 3]) -> f32[2, 3] {{ return {body}; }}");
    fails(
        &f("relu(x)"),
        "relu",
        "unknown function `relu`, write `max(x, 0.0)`",
    );
    fails(
        &f("x.transpose(0, 1)"),
        "transpose",
        "unknown function `transpose`, use `x.T` to swap the last two axes, or `permute`",
    );
    fails(
        &f("cat(x, x)"),
        "cat",
        "unknown function `cat`, write `concat(a, b, axis = n)`",
    );
    fails(
        &f("maximum(x, x)"),
        "maximum",
        "unknown function `maximum`, write `max(a, b)`",
    );
}

#[test]
fn concat_arguments() {
    let f =
        |body: &str| format!("fn f(x: f32[2, 3], y: f32[2, 1]) -> f32[2, 4] {{ return {body}; }}");
    compile(&f("concat(x, y, axis = 1)")).unwrap();
    compile(&f("x.concat(y, -1)")).unwrap();
    fails(
        &f("concat(x, y)"),
        "concat",
        "`concat` needs an axis, as in `concat(a, b, axis = -1)`",
    );
    fails(
        &f("concat(x, 1)"),
        "concat",
        "`concat` needs at least 2 tensors, got 1",
    );
    fails(
        &f("concat(x, y, 1, axis = 1)"),
        "1, axis",
        "the axis is given twice",
    );
    fails(
        &f("concat(x, 2.0, axis = 1)"),
        "2.0",
        "`concat` joins tensors, got the number 2.0",
    );
    fails(
        &f("concat(x, y, 2)"),
        "2)",
        "axis 2 is out of range for f32[2,3]",
    );
    fails(
        &f("concat(x, y, 0)"),
        "y, 0",
        "shape mismatch in `concat`: f32[2,3] and f32[2,1] differ at axis 1 (3 vs 1) and only axis 0 may differ",
    );
    fails(
        &f("concat(x, y[0], 1)"),
        "y[0]",
        "rank mismatch in `concat`: f32[2,3] and f32[1]",
    );
    fails(
        &f("concat(x, y as f16, 1)"),
        "y as f16",
        "dtype mismatch in `concat`: f32[2,3] and f16[2,1], convert one with `as`",
    );
    fails(
        &f("concat(x[0, 0], x[0, 1], 0)"),
        "x[0, 0],",
        "`concat` needs tensors of rank 1 or more, got f32",
    );
    fails(
        "optimizer O(lr: f32) { step(p, g, t) { p = concat(p, g, 0); } }",
        "concat",
        "`concat` cannot be used in `step`",
    );
}

#[test]
fn shift_and_decay_arguments() {
    let f = |body: &str| {
        format!(
            "fn f(x: f32[2, 5, 3], k: f32[2, 5, 4], g: f32[2, 5]) -> f32[2, 5, 3] {{ return {body}; }}"
        )
    };
    compile(&f("shift(x, 1, axis = 1)")).unwrap();
    compile(&f("x.shift(9, -1)")).unwrap();
    compile(&f("decay_mul(k, k[0], x, 0.0 * g[0])")).unwrap();
    fails(
        &f("shift(x, 1)"),
        "shift",
        "`shift` needs an axis, as in `shift(x, 1, axis = 0)`",
    );
    fails(
        &f("shift(x, 1, 1, axis = 1)"),
        "1, axis",
        "the axis is given twice",
    );
    fails(
        &f("shift(x, -1, axis = 1)"),
        "-1",
        "the shift -1 is negative",
    );
    fails(
        &f("decay_mul(k, k, g, x)"),
        "x); }",
        "the axes before time of `decay_mul` do not broadcast: f32[2,5,3] differs at axis 1 (2 vs 5)",
    );
    fails(
        &f("decay_solve(k, x, x, g)"),
        "decay_solve",
        "decay_solve needs a and b [..N, T, K], x [..N, T, V] and g [..N, T], got f32[2,5,4], f32[2,5,3], f32[2,5,3] and f32[2,5]",
    );
    fails(
        &f("decay_mul(k, k, g[0], g)"),
        "g[0]",
        "`decay_mul` needs a, b and x of rank 2 or more and g of rank 1 or more, got f32[5]",
    );
    fails(
        "optimizer O(lr: f32) { step(p, g, t) { p = shift(p, 1, axis = 0); } }",
        "shift",
        "`shift` cannot be used in `step`",
    );
}

#[test]
fn dropout_arguments() {
    let f = |body: &str| format!("fn f(x: f32[2, 3]) -> f32[2, 3] {{ return {body}; }}");
    compile(&f("dropout(x, 0.1)")).unwrap();
    compile(&f("x.dropout(0)")).unwrap();
    fails(
        &f("dropout(x, 1.0)"),
        "1.0",
        "the drop probability of `dropout` must be at least 0 and below 1, got 1",
    );
    fails(
        &f("dropout(x, -0.5)"),
        "-0.5",
        "the drop probability of `dropout` must be at least 0 and below 1, got -0.5",
    );
    fails(
        &f("dropout(x, x)"),
        "x)",
        "the drop probability of `dropout` must be a compile-time number, got f32[2,3]",
    );
    fails(
        &f("dropout(x)"),
        "dropout",
        "`dropout` takes 2 arguments, got 1",
    );
    fails(
        &f("dropout(x, p = 0.1)"),
        "p =",
        "`dropout` has no argument named `p`",
    );
    fails(
        "fn f(x: i32[2]) -> i32[2] { return dropout(x, 0.1); }",
        "x, 0.1",
        "`dropout` needs a float tensor, got i32[2]",
    );
    fails(
        &train("p = p - lr", "p = dropout(p, 0.1) - lr"),
        "dropout",
        "`dropout` cannot be used in `step`",
    );
    // The forward graph reads the step number under the optimizer's name
    // for it, so no param may have that name.
    let src = train("param w:", "param t: f32[V] = zeros; param w:");
    fails(
        &src.replace("model.w[batch.idx]", "dropout(model.w[batch.idx], 0.5)"),
        "dropout",
        "`dropout` reads the step number, which the optimizer names `t`, but `t` is already a param or an input: rename one of them",
    );
}

#[test]
fn return_placement() {
    fails(
        "fn f(x: f32[2]) -> f32[2] { let y = x; }",
        "f(",
        "`f` must end with `return`",
    );
    fails(
        "fn f(x: f32[2]) -> f32[2] { return x; return x; }",
        "return x; return",
        "`return` is only allowed as the last statement",
    );
}

#[test]
fn bad_generics() {
    fails(
        "fn f[I](x: f32[3*I], y: f32[I]) -> f32[I] { return y; }",
        "I], y",
        "shape variable `I` must first appear alone, as in `[I]`, before it is used in `3*I`",
    );
    fails(
        "fn f[..N, ..M](x: f32[..N], y: f32[..M]) -> f32[..N] { return x; }",
        "M](",
        "a function may have only one `..` pack",
    );
    fails(
        "fn f[..N, D](x: f32[D, ..N]) -> f32[D] { return x; }",
        "N]) ->",
        "a `..` pack must be the first dim",
    );
    fails(
        "fn f[I, J](x: f32[I]) -> f32[I] { return x; }",
        "J]",
        "shape variable `J` is not bound by any parameter",
    );
    fails(
        "fn f[D](x: f32[..D]) -> f32[D] { return x; }",
        "D]) ->",
        "`D` is not a pack, declare it as `..D`",
    );
}

#[test]
fn argument_binding() {
    fails(
        &with_linear(
            "fn f(x: f32[B, T, C], w: f32[8, 5], b: f32[8]) -> f32[B, T, 8] { return linear(x, w, b); }",
        ),
        "w, b);",
        "argument `w` of `linear` is f32[8,5]: axis 1 is 5, but `I` = 4",
    );
    fails(
        "fn add[..N](x: f32[..N], y: f32[..N]) -> f32[..N] { return x + y; }\n\
         fn f(a: f32[2, 3], b: f32[3, 2]) -> f32[2, 3] { return add(a, b); }",
        "b); }",
        "argument `y` of `add` has leading dims [3, 2] in f32[3,2], but `..N` is [2, 3]",
    );
    let g = "fn g(x: f32[2, 2]) -> f32[2, 2] { return x; }\n";
    fails(
        &format!("{g}fn f(x: f32[4]) -> f32[2, 2] {{ return g(x); }}"),
        "x); }",
        "argument `x` of `g` must have rank 2, got f32[4]",
    );
    fails(
        &format!("{g}fn f(x: i32[2, 2]) -> f32[2, 2] {{ return g(x); }}"),
        "x); }",
        "argument `x` of `g` must be f32, got i32[2,2]",
    );
    fails(
        &format!("{g}fn f(x: f32[2, 2]) -> f32[2, 2] {{ return g(x, x); }}"),
        "g(x, x)",
        "`g` takes 1 argument, got 2",
    );
    fails(
        "fn g(x: f32[2], k: int) -> f32[2] { return x[k:2]; }\n\
         fn f(x: f32[2]) -> f32[2] { return g(x, x); }",
        "x); }",
        "argument `k` of `g` must be a compile-time integer, got f32[2]",
    );
    fails(
        "fn g(x: f32[n], n: int) -> f32[2] { return x; }",
        "n], n",
        "`n` is used before it is declared, put the `n: int` parameter first",
    );
    fails(
        "fn g(x: f32[2]) -> int { return 1; }",
        "int {",
        "a function cannot return `int`",
    );
    fails(
        "fn g(x: f32[2]) -> f32[2] { return g(x); }",
        "g(x)",
        "recursive call to `g`",
    );
    fails(
        &with_linear(
            "fn f(x: f32[B, T, C], w: f32[8, 4], b: f32[8]) -> f32[B, T, C] { return linear(x, w, b); }",
        ),
        "linear(x, w",
        "`f` returns f32[2,3,8] but its signature says f32[B, T, C] = f32[2,3,4]",
    );
}

#[test]
fn shape_and_dtype_mismatches() {
    fails(
        &with_linear(
            "fn f(x: f32[B, T, C], w: f32[8, 4], b: f32[8]) -> f32[B, T, 8] {\n  let h = linear(x, w, b);\n  return h + x;\n}",
        ),
        "h + x",
        "shape mismatch in `+`: f32[2,3,8] and f32[2,3,4] differ at axis 2 (8 vs C = 4)",
    );
    fails(
        "fn f(x: f32[2], i: i32[2]) -> f32[2] { return x + i; }",
        "x + i",
        "dtype mismatch in `+`: f32[2] and i32[2], convert one side with `as`",
    );
    fails(
        "fn f(a: f32[2, 3], b: f32[4, 5]) -> f32[2, 5] { return a @ b; }",
        "a @ b",
        "sizes do not match in `@`: f32[2,3] has 3 where f32[4,5] has 4",
    );
    fails(
        "fn f(a: f32[2, 3], b: f32[5, 4]) -> f32[2, 5] { return a @ b.T; }",
        "a @ b",
        "sizes do not match in `@`: f32[2,3] has 3 where f32[5,4].T has 4",
    );
    fails(
        "fn f(a: f32[3], b: f32[3, 5]) -> f32[5] { return a @ b; }",
        "a @",
        "`@` needs float tensors of rank 2 or more, got f32[3]",
    );
    fails(
        "fn f(x: f32[2, 3]) -> f32[2] { return softmax(x, 0); }",
        "0); }",
        "`softmax` supports only the last axis (-1)",
    );
    fails(
        "fn f(x: f32[2, 3], t: i32[3]) -> f32[2] { return cross_entropy(x, t); }",
        "cross_entropy(x",
        "`cross_entropy` needs logits [..N, V] and i32 targets [..N], got f32[2,3] and i32[3]",
    );
    fails(
        "fn f(x: f32[2, 3], t: i32[2]) -> f32[2] { return cross_entropy(x, t, classes = 4); }",
        "4); }",
        "classes = 4 must be in 1..=3",
    );
    fails(
        "fn f(x: f32[3, 3]) -> f32[3, 3] { return causal_mask(x, window = 0); }",
        "0); }",
        "window = 0 must be at least 1",
    );
}

#[test]
fn views_and_axes() {
    fails(
        "fn f(x: f32[2, 3]) -> f32[3] { return x[2]; }",
        "2]; }",
        "index 2 is out of bounds for axis 0 of size 2",
    );
    fails(
        "fn f(x: f32[2, 3]) -> f32[3] { return x[-3]; }",
        "-3]",
        "index -3 is out of bounds for axis 0 of size 2",
    );
    fails(
        "fn f(x: f32[2, 3]) -> f32[2] { return sum(x, 0, 1); }",
        "1); }",
        "`sum` takes one axis, call it once for each axis to reduce",
    );
    fails(
        "fn f(x: f32[2, 6]) -> f32[2, 3, 2] { return x.reshape(2, -1, 2); }",
        "-1, 2",
        "`reshape` does not infer -1, write 3 here",
    );
    fails(
        "fn f(x: f32[2, 3]) -> f32[2, 2] { return x[:, 2:4]; }",
        "2:4",
        "slice 2:4 is out of bounds for axis 1 of size 3",
    );
    fails(
        "fn f(x: f32[2]) -> f32 { return x[0, 0]; }",
        "x[0",
        "2 indices for f32[2]",
    );
    fails(
        "fn f(x: f32[2, 3]) -> f32[4] { return x.reshape(4); }",
        "x.reshape",
        "cannot reshape f32[2,3] (6 elements) to [4] (4 elements)",
    );
    let n = 1u64 << 40;
    let product = format!("fn f(x: f32[2, 3]) -> f32[6] {{ return x.reshape({n}, {n}); }}");
    let msg = format!("f32[{n},{n}] is too large: a tensor has at most 2^60 elements");
    fails(&product, "x.reshape", &msg);
    let product = format!("fn f(x: f32[2, 3]) -> f32[6] {{ return x.reshape({n}, {n}, -1); }}");
    fails(&product, "-1)", "`reshape` does not infer -1");
    fails(
        "fn f(x: f32[2, 3]) -> f32[3, 2] { return x.permute(0, 0); }",
        "x.permute",
        "[0, 0] is not a permutation of the axes of f32[2,3]",
    );
    fails(
        "fn f(x: f32[2, 3]) -> f32[2] { return sum(x, 2); }",
        "2); }",
        "axis 2 is out of range for f32[2,3]",
    );
    fails(
        "fn f(x: f32[2, 3]) -> f32[2, 3] { return max(x, 0); }",
        "0); }",
        "`max` with an integer is ambiguous: write `0.0` for an elementwise max, or `axis = 0` to reduce over an axis",
    );
    fails(
        "fn f(x: f32[2, 3]) -> f32[2] { return max(x, 1, keep); }",
        "1, keep",
        "`max` takes its axis as `axis = 1`",
    );
    fails(
        "fn f(x: f32[2, 3]) -> f32[3] { return sum(x, axis = 0, axis = 1); }",
        "axis = 1",
        "`axis` is given twice in this call to `sum`",
    );
    fails(
        "fn f(x: f32[2, 3]) -> f32[2] { return sum(x, 1, axis = 1); }",
        "1, axis",
        "the axis is given twice",
    );
    fails(
        "fn f(x: f32[2]) -> f32[2] { return x * arange(0); }",
        "0); }",
        "dimension `0` is 0, must be at least 1",
    );
    fails(
        "fn f(x: f32[2]) -> f32[2] { return x * arange(x); }",
        "x); }",
        "expected a compile-time number, got f32[2]",
    );
    fails(
        "fn f(x: f32[2]) -> f32[2] { return tanh(x, x); }",
        "tanh",
        "`tanh` takes 1 argument, got 2",
    );
}

#[test]
fn let_annotations() {
    fails(
        "fn f[..N, D](x: f32[..N, D]) -> f32[..N] { let s: f32[..N, D] = sum(x, -1); return s; }\n\
         fn g(x: f32[2, 3]) -> f32[2] { return f(x); }",
        "sum(x",
        "`s` is f32[2] but its annotation says f32[..N, D] = f32[2,3]",
    );
    fails(
        "model M { param w: f32[2] = zeros; }\nfn f(m: M) -> f32[2] { let n: f32[2] = m; return m.w; }",
        "m; return",
        "`n` is model `M`, expected f32[2]",
    );
}

#[test]
fn constants() {
    fails(
        "const C = 770;\nconst NH = 12;\nconst HS = C / NH;",
        "C / NH",
        "`C / NH` is not exact: 770 is not a multiple of 12",
    );
    fails(
        "const N = 0;\nfn f(x: f32[N]) -> f32[N] { return x; }",
        "N]) ",
        "dimension `N` is 0, must be at least 1",
    );
    fails(
        "model M { param w: i32[3] = zeros; }",
        "i32[3]",
        "params must be f32, got i32[3]",
    );
    fails(
        "model M { param w: f32[2] = uniform(1.0); }",
        "uniform",
        "expected an initializer",
    );
}

#[test]
fn operators_name_themselves() {
    fails(
        "fn f(i: i32[2]) -> i32[2] { return i + 1; }",
        "i + 1",
        "`+` needs float tensors, got i32[2], there is no integer arithmetic on tensors",
    );
    fails(
        "fn f(a: f32[2]) -> f32[2] { return where((a > 0.0) == (a < 1.0), a, a); }",
        "(a > 0.0) ==",
        "`==` cannot compare bool tensors",
    );
    fails(
        "fn f(i: i32[2]) -> i32[2] { return -i; }",
        "i; }",
        "`-` needs a float tensor, got i32[2]",
    );
    // The signature is not repeated when it reads the same as its value.
    let src = "fn f(x: f32[2]) -> f32[3] { return x; }";
    let out = render_all(&compile(src).unwrap_err(), "t.frugl", src);
    assert_eq!(
        out.lines().next().unwrap(),
        "t.frugl:1:36: error: `f` returns f32[2] but its signature says f32[3]"
    );
}

#[test]
fn assignments() {
    fails(
        "fn f(x: f32[2]) -> f32[2] { let y = x; y = x * 2.0; return y; }",
        "y = x *",
        "cannot assign to `y`: it is declared with `let`, use `var` to make it mutable",
    );
    fails(
        "fn f(x: f32[2, 2]) -> f32[2, 2] { var y = x; y = x[0]; return y; }",
        "x[0]",
        "assignment changes the type of `y` from f32[2,2] to f32[2]",
    );
    fails(
        "fn f(x: f32[2]) -> f32[2] { x = x * 2.0; return x; }",
        "x = x",
        "cannot assign to `x`: it is a function parameter, copy it with `var` to change it",
    );
    fails(
        "fn f(x: f32[2]) -> f32[2] { for l in 0..2 { l = 3; } return x; }",
        "l = 3",
        "cannot assign to `l`: it is the loop variable",
    );
    fails(
        "const K = 2;\nfn f(x: f32[2]) -> f32[2] { K = 3; return x; }",
        "K = 3",
        "cannot assign to constant `K`",
    );
}

const TRAIN: &str = "\
const V = 5;
const B = 2;
const T = 3;
model M { param w: f32[V, V] = normal(1.0); }
optimizer SGD(lr: f32, wd: f32 = 0.0) { step(p, g, t) { p = p - lr * (g + wd * p); } }
train run {
  model M;
  data d = tokens(\"d.bin\", B, T);
  loss mean(cross_entropy(model.w[batch.idx], batch.tgt));
  optimizer SGD(lr = 0.1);
}
";

/// The train program with `from` replaced by `to`.
fn train(from: &str, to: &str) -> String {
    assert!(TRAIN.contains(from));
    TRAIN.replacen(from, to, 1)
}

#[test]
fn train_blocks() {
    compile(TRAIN).unwrap();
    fails(
        &train(
            "mean(cross_entropy(model.w[batch.idx], batch.tgt))",
            "cross_entropy(model.w[batch.idx], batch.tgt)",
        ),
        "cross_entropy(model",
        "the loss must be a float scalar, got f32[2,3]",
    );
    fails(
        &train("batch.tgt", "batch.y"),
        "y))",
        "a batch has no field `y`, it has idx and tgt (the input tokens and the token after each), both i32[2,3], mask (f32[2,3], 1 where a target counts in the loss) and adv (f32[2,3], the weight of each target)",
    );
    fails(
        &train("model.w[", "model.u["),
        "u[",
        "model `M` has no param `u`",
    );
    fails(
        &train("  data d = tokens(\"d.bin\", B, T);\n", ""),
        "run {",
        "train block `run` needs a `data` clause",
    );
    fails(
        &train("  model M;\n", "  model X;\n"),
        "X;",
        "unknown model `X`",
    );
    fails(
        &train("  model M;\n", "  model M;\n  model M;\n"),
        "model M;\n  data",
        "duplicate `model` clause",
    );
    fails(
        &train("lr = 0.1", "rate = 0.1"),
        "rate",
        "optimizer `SGD` has no parameter `rate`",
    );
    fails(
        &train("lr = 0.1", "wd = 0.1"),
        "SGD(wd",
        "optimizer `SGD` needs a value for `lr`",
    );
    fails(
        &train("lr = 0.1);", "lr = 0.1) with wd = 0 for x*;"),
        "x*",
        "no param of `M` matches `x*`",
    );
    fails(
        &train(
            "lr = 0.1);",
            "lr = 0.1) with wd = 0 for w with wd = 1 for w*;",
        ),
        "w*",
        "param `w` is already in another group",
    );
    fails(
        &train("lr = 0.1);", "lr = 0.1);\n  freeze x*;"),
        "x*",
        "no param of `M` matches `x*`",
    );
    fails(
        &train("lr = 0.1);", "lr = 0.1) with wd = 0 for w*;\n  freeze w;"),
        "w;\n}",
        "param `w` is frozen, so it cannot be in an optimizer group",
    );
    fails(
        &train("lr = 0.1);", "lr = 0.1);\n  freeze w;"),
        "freeze",
        "every param of `M` is frozen, so nothing would train",
    );
    fails(
        &train("lr = 0.1);", "lr = 0.1) with rate = 0 for w;"),
        "rate",
        "optimizer `SGD` has no parameter `rate`",
    );
    fails(
        &train("lr = 0.1);", "lr = 0.1) with wd = 0;"),
        ";\n}",
        "expected `for`, found `;`",
    );
    fails(
        &train("lr = 0.1);", "lr = 0.1) with wd = 0 for ;"),
        ";\n}",
        "expected a param name, such as `ln*` or `*_b`, found `;`",
    );
    fails(
        &train(
            "tokens(\"d.bin\", B, T)",
            "tokens(\"d.bin\", B, T), e = tokens(\"e.bin\", B, 4)",
        ),
        "tokens(\"e.bin",
        "data sources must have the same batch shape: [2, 4] here, [2, 3] before",
    );
    fails(
        &train(
            "tokens(\"d.bin\", B, T)",
            "tokens(\"d.bin\", B, T, image = 4), e = tokens(\"e.bin\", B, T)",
        ),
        "tokens(\"e.bin",
        "data sources must have the same batch shape: [2, 3] here, [2, 3, 4] before",
    );
    fails(
        &train(
            "tokens(\"d.bin\", B, T)",
            "tokens(\"d.bin\", B, T, image = 0.5)",
        ),
        "0.5",
        "`image` must be a positive integer",
    );
    fails(
        &train("batch.tgt", "batch.image"),
        "image))",
        "`batch.image` needs data with pictures, as in `tokens(\"file\", B, T, image = C)` for vectors of C channels",
    );
    fails(
        &train("tokens(\"d.bin\", B, T)", "load(\"d.bin\")"),
        "load",
        "a data source must be `tokens(\"file\", B, T)` or `lines(\"file.txt\", B, T, answer_after = \" > \")`",
    );
    fails(
        &format!("{TRAIN}train again {{ model M; }}"),
        "again",
        "only one `train` block is supported",
    );
    fails(
        &train("SGD(lr = 0.1);", "SGD(lr = 0.1);\n  budget 2 G;"),
        "G;",
        "unit `G` is ambiguous, use GiB (binary) or GB (SI)",
    );
    fails(
        &train("SGD(lr = 0.1);", "SGD(lr = 0.1);\n  budget 2 gigs;"),
        "gigs;",
        "unknown unit `gigs`, use B, KB, MB, GB, KiB, MiB or GiB",
    );
    fails(
        &train("SGD(lr = 0.1);", "SGD(lr = 0.1);\n  clip_grad_norm 0;"),
        "0;",
        "`clip_grad_norm` must be a positive number",
    );
    fails(
        &train("SGD(lr = 0.1);", "SGD(lr = 0.1);\n  store q3 for frozen;"),
        "q3 for",
        "cannot store frozen params in `q3`, use bf16, f16, f32, q8 or q4",
    );
    fails(
        &train("SGD(lr = 0.1);", "SGD(lr = 0.1);\n  store q4 for params;"),
        "params;",
        "unknown class `params`, use frozen",
    );
    let sample = "\n  sample group 8, tokens 200, temperature 1.0;";
    let reward = "\n  reward \"sh score.sh\";";
    for (to, at, msg) in [
        (
            reward.to_string(),
            "reward \"sh",
            "a `reward` clause needs a `sample` clause, such as `sample group 8, tokens 200, temperature 1.0;`",
        ),
        (
            sample.to_string(),
            "sample group",
            "`sample` draws replies for a `reward` command, so it needs a `reward` clause",
        ),
        (
            format!("\n  reward \" \";{sample}"),
            "reward \" \"",
            "the `reward` command is empty",
        ),
        (
            format!("{reward}\n  sample group 8, tokens 200;"),
            "sample group 8, tokens 200;",
            "`sample` needs `temperature`, as in `sample group 8, tokens 200, temperature 1.0;`",
        ),
        (
            format!("{reward}\n  sample group 8, top_k 5;"),
            "top_k",
            "unknown `sample` setting `top_k`, expected `group`, `tokens` or `temperature`",
        ),
        (
            format!("{reward}\n  sample group 8, group 4;"),
            "group 4",
            "`group` is given twice",
        ),
        (
            format!("{reward}\n  sample group 0, tokens 200, temperature 1.0;"),
            "0, tokens",
            "`group` must be a positive integer",
        ),
        (
            format!("{reward}\n  sample group 8, tokens 200, temperature -1;"),
            "-1;",
            "`temperature` must be a number of at least 0",
        ),
        (
            format!("{reward}{reward}{sample}"),
            "reward \"sh score.sh\";\n  sample",
            "duplicate `reward` clause",
        ),
    ] {
        fails(
            &train("SGD(lr = 0.1);", &format!("SGD(lr = 0.1);{to}")),
            at,
            msg,
        );
    }
    fails(
        &train("SGD(lr = 0.1);", "SGD(lr = 0.1);\n  accumulate 0;"),
        "0;",
        "`accumulate` must be a positive integer",
    );
    fails(
        &train("SGD(lr = 0.1);", "SGD(lr = 0.1);\n  accumulate 2.5;"),
        "2.5;",
        "`accumulate` must be a positive integer",
    );
    fails(
        &train(
            "SGD(lr = 0.1);",
            "SGD(lr = 0.1);\n  accumulate 2;\n  accumulate 4;",
        ),
        "accumulate 4;",
        "duplicate `accumulate` clause",
    );
    fails(
        &train("p = p - lr", "let n = sqrt(sum(g * g));\n p = p / n - lr"),
        "sum(g",
        "`sum` cannot be used in `step`: step runs once per element, so there is nothing to reduce (to clip by the global norm, add `clip_grad_norm 1.0;` to the train block)",
    );
    fails(
        &train("step(p, g, t)", "step(g, p, t)"),
        "p = p",
        "cannot assign to `p`: it is the gradient. `step` takes the param, its gradient and the step number, in that order",
    );
    fails(
        &train("  optimizer SGD(lr = 0.1);\n", ""),
        "run {",
        "train block `run` needs an `optimizer` clause, such as `optimizer AdamW(lr = 1e-3);`",
    );
    fails(
        &train("SGD(lr = 0.1);", "Muon(lr = 0.1);"),
        "Muon",
        "unknown optimizer `Muon`",
    );
    fails(
        &train("step(p, g, t)", "step(p, g)"),
        "step(",
        "`step` takes the parameter, its gradient and the step number",
    );
}

/// The full rendering of an error inside a generic function, with the note
/// that names the call and its shape variables.
#[test]
fn rendered_error_names_the_instantiation() {
    let src = "\
fn mix[..N, D](x: f32[..N, D], w: f32[D, D]) -> f32[..N, D] {
  return x @ w + w;
}
fn f(x: f32[2, 3, 4], w: f32[4, 4]) -> f32[2, 3, 4] {
  return mix(x, w);
}
";
    let out = render_all(&compile(src).unwrap_err(), "t.frugl", src);
    assert_eq!(
        out,
        "\
t.frugl:2:10: error: shape mismatch in `+`: f32[2,3,4] and f32[4,4] differ at axis -2 (3 vs 4)
  2 |   return x @ w + w;
    |          ^^^^^^^^^
t.frugl:5:10: note: in this call to `mix` with ..N = [2, 3], D = 4
  5 |   return mix(x, w);
    |          ^^^^^^^^^
"
    );
}

/// A word that is close to a known one, or that other frameworks use, gets
/// the word frugl knows.
#[test]
fn near_misses_name_the_word() {
    fails(
        &train("  optimizer", "  stesp 3;\n  optimizer"),
        "stesp",
        "there is no train clause `stesp`, did you mean `steps`?",
    );
    let epochs = train("  optimizer", "  epochs 3;\n  optimizer");
    let out = render_all(&compile(&epochs).unwrap_err(), "t.frugl", &epochs);
    assert!(
        out.contains("clause `epochs`, did you mean `steps`?\n")
            && out.ends_with("  = note: `steps 1000;` reads 1000 batches\n"),
        "{out}"
    );
    fails(
        &train("  optimizer", "  speed 3;\n  optimizer"),
        "speed",
        "expected a train clause (`model`, `data`, `loss`, `optimizer`, `freeze`, `clip_grad_norm`, `accumulate`, `steps`, `eval`, `budget`, `allow`, `store`, `reward` or `sample`), found `speed`",
    );
    for (word, hint) in [
        ("learning_rate", "did you mean `lr`?"),
        ("weight_decay", "did you mean `wd`?"),
        ("ld", "did you mean `lr`?"),
        ("rate", "it has `lr` and `wd`"),
    ] {
        fails(
            &train("lr = 0.1", &format!("{word} = 0.1")),
            word,
            &format!("optimizer `SGD` has no parameter `{word}`, {hint}"),
        );
    }
    let model = "model M { param wte: f32[2] = ones; param wpe: f32[2] = ones; }\n";
    fails(
        &format!("{model}fn f(m: M) -> f32[2] {{ return m.wpt; }}"),
        "wpt",
        "model `M` has no param `wpt`, did you mean `wpe`?",
    );
    fails(
        "const WIDTH = 2;\nfn f(query: f32[2]) -> f32[2] { return qeury; }",
        "qeury",
        "unknown name `qeury`, did you mean `query`?",
    );
    fails(
        "const WIDTH = 2;\nfn f(x: f32[2, 2]) -> f32[2] { return x[:, WIDHT]; }",
        "WIDHT",
        "unknown name `WIDHT`, did you mean `WIDTH`?",
    );
    fails(
        "fn twice(x: f32[2]) -> f32[2] { return 2.0 * x; }\nfn f(x: f32[2]) -> f32[2] { return twcie(x); }",
        "twcie",
        "unknown function `twcie`, did you mean `twice`?",
    );
    fails(
        "fn f(x: f32[2]) -> f32[2] { return sofmax(x, -1); }",
        "sofmax",
        "unknown function `sofmax`, did you mean `softmax`?",
    );
}

/// Where one `.T` more or less makes the sizes of `@` match, the error says
/// which. What it says compiles.
#[test]
fn a_size_mismatch_names_the_missing_transpose() {
    for (wrong, right) in [
        ("x @ m.up[0]", "m.up[0].T"),
        ("x @ m.down[0].T", "m.down[0]"),
        ("x.T @ m.down[0]", "x"),
        ("x @ (m.up[0] + m.up[0])", "(m.up[0] + m.up[0]).T"),
    ] {
        let program = |body: &str| {
            format!(
                "model M {{ param up: f32[1, 8, 4] = ones; param down: f32[1, 4, 8] = ones; }}\n\
                 fn f(m: M, x: f32[3, 4]) -> f32[3, 8] {{ return {body}; }}"
            )
        };
        let src = program(wrong);
        let e = &compile(&src).unwrap_err()[0].message;
        assert!(e.starts_with("sizes do not match in `@`: "), "{e}");
        assert!(e.ends_with(&format!(", write `{right}`")), "{e}");
        let (l, r) = wrong.split_once(" @ ").unwrap();
        let fixed = match l.ends_with(".T") {
            true => format!("{right} @ {r}"),
            false => format!("{l} @ {right}"),
        };
        compile(&program(&fixed)).unwrap();
    }
}

#[test]
fn two_data_lines_make_one_list() {
    let line = "  data d = tokens(\"d.bin\", B, T);\n";
    let list = "  data d = tokens(\"d.bin\", B, T), val = tokens(\"v.bin\", B, T);\n";
    let two = format!("{line}  data val = tokens(\"v.bin\", B, T);\n");
    let data = |src: &str| compile(&train(line, src)).unwrap().train.unwrap().data;
    assert_eq!(data(&two), data(list));
    assert_eq!(data(&two).len(), 2);
    let again = train(
        line,
        &format!("{line}  data d = tokens(\"e.bin\", B, T);\n"),
    );
    fails(
        &again,
        "d = tokens(\"e.bin\"",
        "there are two data sources `d`",
    );
    let other = two.replace("\"v.bin\", B", "\"v.bin\", 4");
    fails(
        &train(line, &other),
        "tokens(\"v.bin\"",
        "data sources must have the same batch shape",
    );
}

#[test]
fn held_out_data_that_nothing_evaluates_gets_a_note() {
    let line = "  data d = tokens(\"d.bin\", B, T);\n";
    let two = format!("{line}  data val = tokens(\"v.bin\", B, T);\n  steps 1600;\n");
    let note = |src: &str| compile(src).unwrap().train.unwrap().unused_data();
    let eval = "eval every 160 on val batches 4;";
    assert_eq!(
        note(&train(line, &two)).unwrap(),
        format!("nothing tests your model on `val`, add `{eval}` to see how it does")
    );
    assert_eq!(note(&train(line, &format!("{two}  {eval}\n"))), None);
    assert_eq!(note(TRAIN), None);
}

/// With `lines` the loss is the mean over the answers, the same graph as
/// the one that multiplies by `batch.mask`.
#[test]
fn lines_count_only_the_answers() {
    const TOKENS: &str = "tokens(\"d.bin\", B, T)";
    const LINES: &str = "lines(\"d.txt\", B, T, answer_after = \" > \")";
    const MEAN: &str = "mean(cross_entropy(model.w[batch.idx], batch.tgt))";
    const MASKED: &str =
        "sum(cross_entropy(model.w[batch.idx], batch.tgt) * batch.mask) / sum(batch.mask)";
    let lines = |loss: &str| train(TOKENS, LINES).replace(MEAN, loss);
    let data = compile(&lines(MEAN)).unwrap().train.unwrap();
    assert_eq!(data.answer_after.as_deref(), Some(" > "));
    assert_eq!(data.data, [("d".into(), "d.txt".into())]);
    // The ops, without the places in the source they come from.
    let graph = |src: &str| {
        let text = frugl_ir::text::print(&compile(src).unwrap().graph);
        let ops = text.lines().map(|l| l.split(" loc(").next().unwrap());
        ops.map(str::to_string).collect::<Vec<_>>()
    };
    let masked = train(MEAN, MASKED);
    assert_eq!(graph(&lines(MEAN)), graph(&masked));
    assert_eq!(graph(&lines(MASKED)), graph(&masked));
    assert_ne!(graph(TRAIN), graph(&masked));

    // Two sources in one `data` line or in a line each.
    let two = |between: &str| train(TOKENS, &format!("{LINES}{between}e = {LINES}"));
    let files = |src: &str| compile(src).unwrap().train.unwrap().data;
    assert_eq!(files(&two(", ")).len(), 2);
    assert_eq!(files(&two(", ")), files(&two(";\n  data ")));

    let only_answers = "with `lines` only the answers count, so the loss must be the `mean` of a value for each target, as in `mean(cross_entropy(forward(model, batch.idx), batch.tgt))`";
    for loss in [
        "2.0 * mean(cross_entropy(model.w[batch.idx], batch.tgt))",
        "mean(mean(cross_entropy(model.w[batch.idx], batch.tgt), -1))",
    ] {
        fails(&lines(loss), loss, only_answers);
    }
    let needs = "`lines` needs the text between a question and its answer, as in `lines(\"pairs.txt\", B, T, answer_after = \" > \")`";
    fails(&train(TOKENS, "lines(\"d.txt\", B, T)"), "lines(", needs);
    for bad in ["\"\"", "\" \"", "B"] {
        let to = LINES.replace("\" > \"", bad);
        fails(
            &train(TOKENS, &to),
            &format!("{bad})"),
            "`answer_after` must be the text between a question and its answer in quotes, such as \" > \"",
        );
    }
    for other in [TOKENS, "lines(\"e.txt\", B, T, answer_after = \" = \")"] {
        for between in [", ", ";\n  data "] {
            fails(
                &train(TOKENS, &format!("{LINES}{between}e = {other}")),
                other,
                "data sources must all be `tokens` or all be `lines` with the same `answer_after`",
            );
        }
    }
}

/// A size that is a constant of the program has its name in the error, also
/// after ops that move the axis.
#[test]
fn sizes_have_the_names_of_the_program() {
    let f = |body: &str| {
        format!(
            "const B = 2;\nconst T = 3;\nconst C = 4;\nconst V = 9;\n\
             model M {{ param wte: f32[V, C] = ones; param up: f32[1, 2*C, C] = ones; }}\n\
             fn f(m: M, idx: i32[B, T], x: f32[B, T, C]) -> f32[B, T, C] {{ return {body}; }}"
        )
    };
    for (body, at, msg) in [
        (
            "m.wte[idx] + m.wte[0:T].T",
            "m.wte[idx] +",
            "shape mismatch in `+`: f32[2,3,4] and f32[4,3] differ at axis -2 (T = 3 vs C = 4)",
        ),
        (
            "tanh(x).T + x",
            "tanh",
            "shape mismatch in `+`: f32[2,4,3] and f32[2,3,4] differ at axis 1 (C = 4 vs T = 3)",
        ),
        (
            "x @ m.up[0]",
            "x @",
            "sizes do not match in `@`: f32[2,3,4] has C = 4 where f32[8,4] has 2*C = 8, write `m.up[0].T`",
        ),
        (
            "x @ m.up[0].T + x",
            "x @",
            "shape mismatch in `+`: f32[2,3,8] and f32[2,3,4] differ at axis 2 (2*C = 8 vs C = 4)",
        ),
        (
            "x + x.reshape(T, B, C)",
            "x + x",
            "shape mismatch in `+`: f32[2,3,4] and f32[3,2,4] differ at axis 0 (B = 2 vs T = 3)",
        ),
        (
            "x.reshape(B, T, 1, C) @ x.reshape(T, B, C, 1)",
            "x.reshape(B",
            "the axes before the last two do not broadcast in `@`: f32[2,3,1,4] and f32[3,2,4,1] differ at axis 0 (B = 2 vs T = 3)",
        ),
        (
            "x[:, :, 0:V]",
            "0:V",
            "slice 0:9 is out of bounds for axis 2 of size C = 4",
        ),
    ] {
        fails(&f(body), at, msg);
    }
}

/// What the error says to write compiles.
#[test]
fn a_reduction_without_keep_is_named() {
    let f = |mean: &str| {
        format!(
            "fn f(x: f32[2, 3, 4]) -> f32[2, 3, 4] {{ let s = sqrt({mean} + 1.0); return x - s; }}"
        )
    };
    for (wrong, right) in [
        ("mean(x, -1)", "mean(x, -1, keep)"),
        ("x.max(axis = 1)", "x.max(axis = 1, keep)"),
        ("min(x, axis = 2)", "min(x, axis = 2, keep)"),
    ] {
        let src = f(wrong);
        fails(&src, "x - s", "shape mismatch in `-`: ");
        let e = &compile(&src).unwrap_err()[0].message;
        assert!(e.ends_with(&format!("), write `{right}`")), "{e}");
        compile(&f(right)).unwrap();
    }
    // With `keep` these would not match either.
    let src = "fn f(x: f32[2, 3], y: f32[5, 3]) -> f32[5, 3] { return y - sum(x, 1); }";
    let e = &compile(src).unwrap_err()[0].message;
    assert!(e.ends_with("(3 vs 2)"), "{e}");
}

/// Statements and items that a Python user writes from habit.
#[test]
fn syntax_from_python() {
    let f = |body: &str| format!("fn f(x: f32[2, 3]) -> f32[2, 3] {{ {body} }}");
    for (src, at, msg) in [
        (
            f("if x { return x; }"),
            "if",
            "there is no `if`, choose between values with `where(cond, a, b)`",
        ),
        (
            f("while x { }"),
            "while",
            "there is no `while`, repeat with `for i in 0..N { ... }`",
        ),
        (f("print(x); return x;"), "print", "there is no `print`"),
        (
            f("for i in range(2) { } return x;"),
            "range",
            "there is no `range`, write `0..2`",
        ),
        (
            f("for i in range(1, 2) { } return x;"),
            "range",
            "there is no `range`, write `1..2`",
        ),
        (
            f("let a, b = split(x, 2); return x;"),
            ", b",
            "`let` takes one name, write a line for each value",
        ),
        (f("return x, x;"), ", x;", "a function returns one value"),
        (
            f("var y = x; y[0] = x[1]; return y;"),
            "y[0]",
            "cannot assign to a part of `y`, write `y = ...` for all of it",
        ),
        (
            f("x.w = x; return x;"),
            "x.w",
            "cannot assign to a field, only the optimizer changes params",
        ),
        (
            f("return x[..., 0];"),
            "...",
            "there is no `...` in an index, write `:` for each axis to keep whole",
        ),
        (
            f("return x[0:2:1];"),
            ":1]",
            "a slice has no step, write `a:b`",
        ),
        (
            f("return x ^ 2;"),
            "^",
            "unexpected character `^`, write `x ** 2` for a power",
        ),
        (
            f("return x * 1. ;"),
            "1.",
            "a float needs a digit after the point, write `1.0`",
        ),
        (
            f("return .5 * x;"),
            ".5",
            "a float needs a digit before the point, write `0.5`",
        ),
        (
            "fn f(x) { return x; }".into(),
            "x)",
            "`x` needs a type, as in `x: f32[B, T, C]`",
        ),
        (
            "def f(x): return x".into(),
            "def",
            "a function starts with `fn`",
        ),
        (
            "class M: pass".into(),
            "class",
            "a model starts with `model`",
        ),
        (
            "import torch".into(),
            "import",
            "there is nothing to import, `frugl parts` lists what comes with frugl",
        ),
        (
            "C = 3;".into(),
            "C =",
            "a constant starts with `const`, as in `const C = ...;`",
        ),
        (
            train("\"d.bin\"", "'d.bin'"),
            "'d.bin",
            "unexpected character `'`, a string has double quotes",
        ),
        (
            train("loss mean", "loss = mean"),
            "= mean",
            "`loss` takes no `=`, its value comes right after it",
        ),
        (
            train("data d = tokens", "data = tokens"),
            "= tokens",
            "name the data, as in `data train = tokens(\"file\", B, T);`",
        ),
    ] {
        fails(&src, at, msg);
    }
    // A range and a call on a number still read as such.
    compile(&f("for i in 0..2 { } return x * 2.sqrt();")).unwrap();
}
