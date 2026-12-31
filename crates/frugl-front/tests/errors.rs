//! One case per class of compile error. Each case names the source text
//! where the error must point and the start of its message.

use frugl_front::{compile, line_col, render_all};
use frugl_ir::{Init, ParamSource};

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
        "const X = 1e-3f;",
        "1e-3f",
        "invalid number `1e-3f`, write `1e-3`",
    );
    fails(
        "train t { model M from \"a.bin; }",
        "\"a",
        "this string has no `\"` at its end",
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
    // Without the brackets `y *= x + 1.0` would mean something else.
    fails(
        "fn f(x: f32[2]) -> f32[2] { var y = x; y *= x + 1.0; return y; }",
        "*=",
        "`*=` is not supported, write `y = y * (...)`",
    );
    fails(
        "fn f(x: f32[2]) -> f32[2] { x * 2.0 }",
        "x * 2.0",
        "expected a statement, found `x * 2.0`, write `return x * 2.0;` to return it",
    );
    fails(
        "fn f(x: f32[2]) -> f32[2] { return where(x > 0.0 && x < 1.0, x, 0.0); }",
        "&&",
        "there is no `&&` or `||`, write `and` or `or`, as in `l % 2 == 0 and l < L` or `a > 0.0 and b < 1.0`",
    );
    fails(
        "fn f(x: f32[2]) -> f32[2] { return where(0.0 < x < 1.0, x, 0.0); }",
        "< 1.0",
        "comparisons cannot be chained, write `0.0 < x and x < 1.0`",
    );
    fails(
        "fn f(x: f64[2]) -> f32[2] { return x; }",
        "f64",
        "unknown dtype `f64`, write `f32`",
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
    for name in ["mean", "floor", "topk"] {
        fails(
            &format!("fn {name}(x: f32[2]) -> f32[2] {{ return x; }}"),
            name,
            &format!("`{name}` is the name of a builtin function, give this one another name"),
        );
    }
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
        "unknown function `transpose`, write `x.permute(1, 0, 2)` for 3 axes or `x.T` for 2",
    );
    fails(
        &f("cat(x, x)"),
        "cat",
        "unknown function `cat`, write `concat(a, b, axis = n)`",
    );
    fails(
        &f("maximum(x, x)"),
        "maximum",
        "unknown function `maximum`, write `max(x, x)`",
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
fn stack_arguments() {
    let f = |body: &str| {
        format!("fn f(x: f32[2, 3], y: f32[2, 3]) -> f32[2, 2, 3] {{ return {body}; }}")
    };
    compile(&f("stack(x, y, axis = 1)")).unwrap();
    compile(&f("x.stack(y, axis = 0)")).unwrap();
    compile("fn f(x: f32[2, 3], y: f32[2, 3]) -> f32[2, 3, 2] { return stack(x, y, -1); }")
        .unwrap();
    fails(
        &f("stack(x, y)"),
        "stack",
        "`stack` needs an axis, as in `stack(a, b, axis = 0)`",
    );
    fails(
        &f("stack(x, 1)"),
        "stack",
        "`stack` needs at least 2 tensors, got 1",
    );
    fails(
        &f("stack(x, y, 1, axis = 1)"),
        "1, axis",
        "the axis is given twice",
    );
    fails(
        &f("stack(x, 2.0, axis = 1)"),
        "2.0",
        "`stack` joins tensors, got the number 2.0",
    );
    fails(
        &f("stack(x, y, 3)"),
        "3)",
        "axis 3 is out of range for f32[2,3], the new axis is 0 to 2",
    );
    fails(
        "fn f(x: f32[], y: f32[]) -> f32[2] { return stack(x, y, 1); }",
        "1)",
        "axis 1 is out of range for f32[], a scalar takes axis 0 or -1",
    );
    fails(
        "fn f(x: f32[2, 3], y: f32[2, 1]) -> f32[2, 2, 3] { return stack(x, y, axis = 1); }",
        "y, axis",
        "shape mismatch in `stack`: f32[2,3] and f32[2,1]",
    );
    fails(
        "fn f(x: f32[2, 3], y: f32[2]) -> f32[2, 2, 3] { return stack(x, y, axis = 1); }",
        "y, axis",
        "shape mismatch in `stack`: f32[2,3] and f32[2]",
    );
    fails(
        "fn f(x: f32[2, 3], y: f32[2, 3]) -> f32[2, 2, 3] { return stack(x, y as f16, axis = 1); }",
        "y as f16",
        "dtype mismatch in `stack`: f32[2,3] and f16[2,3], convert one with `as`",
    );
    fails(
        "optimizer O(lr: f32) { step(p, g, t) { p = stack(p, g, axis = 0); } }",
        "stack",
        "`stack` cannot be used in `step`",
    );
}

#[test]
fn conv2d_arguments() {
    let f = |body: &str| {
        format!(
            "fn f(x: f32[2, 3, 8, 6], w: f32[4, 3, 3, 3], b: f32[4], g: f32[2, 8, 6]) {{ return {body}; }}"
        )
    };
    compile(&f("conv2d(x, w)")).unwrap();
    compile(&f("x.conv2d(w, b, stride = 2, padding = 1)")).unwrap();
    fails(
        &f("conv2d(g, w)"),
        "g, w",
        "`conv2d` needs images of shape [N, C, H, W], got f32[2,8,6]: for one channel write `reshape(x, 2, 1, 8, 6)`",
    );
    fails(
        &f("conv2d(x, g)"),
        "g); }",
        "`conv2d` needs a weight of shape [O, C, KH, KW], got f32[2,8,6]",
    );
    fails(
        &f("conv2d(x, w[:, :2])"),
        "w[:, :2]",
        "the images f32[2,3,8,6] have 3 channels and the weight f32[4,2,3,3] reads 2: a weight for these images is [4, 3, 3, 3]",
    );
    fails(
        &f("conv2d(permute(x, 0, 2, 3, 1), w)"),
        "w); }",
        "the images f32[2,8,6,3] have 8 channels and the weight f32[4,3,3,3] reads 3. If the channels of the images come last, write `permute(x, 0, 3, 1, 2)`",
    );
    fails(
        &f("conv2d(x, w as bf16)"),
        "w as bf16",
        "dtype mismatch in `conv2d`: f32[2,3,8,6] and bf16[4,3,3,3], convert one with `as`",
    );
    fails(
        &f("conv2d(x[:, :, :1], w)"),
        "conv2d(x[:, :, :1], w)",
        "the filter of 3 x 3 is larger than the image of 1 x 6 with padding = 0: use a smaller filter or padding = 1",
    );
    fails(
        &f("conv2d(x, w, b[1:])"),
        "b[1:]",
        "the bias of `conv2d` has one number for each of the 4 output channels, f32[4], got f32[3]",
    );
    fails(
        &f("conv2d(x, w, stride = 0)"),
        "0); }",
        "stride = 0 must be at least 1",
    );
    fails(
        &f("conv2d(x, w, padding = -1)"),
        "-1",
        "padding = -1 must be at least 0",
    );
    fails(
        &f("conv2d(x, w, dilation = 2)"),
        "dilation",
        "`conv2d` has no argument named `dilation`",
    );
    compile(&f("conv2d(x, w, groups = 1)")).unwrap();
    fails(
        &f("conv2d(x, w, groups = 0)"),
        "0); }",
        "groups = 0 must be at least 1",
    );
    fails(
        &f("conv2d(x, w, groups = 2)"),
        "2); }",
        "groups = 2 must divide the 3 channels of the images",
    );
    let g = |body: &str| {
        format!(
            "fn f(x: f32[2, 4, 8, 6], w: f32[6, 2, 3, 3], u: f32[5, 2, 3, 3], b: f32[6]) {{ return {body}; }}"
        )
    };
    compile(&g("conv2d(x, w, groups = 2)")).unwrap();
    compile(&g("conv2d(x, w, b, stride = 2, padding = 1, groups = 2)")).unwrap();
    fails(
        &g("conv2d(x, w[:, :1], groups = 2)"),
        "w[:, :1]",
        "the images f32[2,4,8,6] have 4 channels in 2 groups and the weight f32[6,1,3,3] reads 1: a weight for these images with groups = 2 is [6, 2, 3, 3]",
    );
    fails(
        &g("conv2d(x, u, groups = 2)"),
        "2); }",
        "groups = 2 must divide the 5 output channels",
    );
    compile(
        "fn f(x: f32[1, 4, 5, 5], w: f32[4, 1, 3, 3]) -> f32[1, 4, 3, 3] { return conv2d(x, w, groups = 4); }",
    )
    .unwrap();
    fails(
        "optimizer O(lr: f32) { step(p, g, t) { p = conv2d(p, g); } }",
        "conv2d",
        "`conv2d` cannot be used in `step`",
    );
}

#[test]
fn pool_arguments() {
    let f = |body: &str| {
        format!("fn f(x: f32[2, 3, 8, 6], g: f32[2, 8, 6]) -> f32 {{ return sum({body}); }}")
    };
    compile(&f("max_pool2d(x, 2)")).unwrap();
    compile(&f("avg_pool2d(x, 3, stride = 1, padding = 1)")).unwrap();
    compile(&f("x.max_pool2d(2, stride = 2, padding = 1)")).unwrap();
    fails(
        &f("max_pool2d(g, 2)"),
        "g, 2",
        "`max_pool2d` needs images of shape [N, C, H, W], got f32[2,8,6]: for one channel write `reshape(x, 2, 1, 8, 6)`",
    );
    fails(
        &f("avg_pool2d(x, 0)"),
        "0)",
        "kernel = 0 must be at least 1",
    );
    fails(
        &f("max_pool2d(x, 2, stride = 0)"),
        "0)",
        "stride = 0 must be at least 1",
    );
    fails(
        &f("avg_pool2d(x, 2, padding = -1)"),
        "-1",
        "padding = -1 must be at least 0",
    );
    fails(
        &f("max_pool2d(x, 2, padding = 2)"),
        "2)",
        "padding = 2 is more than half of the window of 2 x 2, use at most 1",
    );
    fails(
        &f("avg_pool2d(x, 3, stride = 1, padding = 2)"),
        "2)",
        "padding = 2 is more than half of the window of 3 x 3, use at most 1",
    );
    let large = |body: &str| format!("fn f(x: f32[1, 1, 80, 80]) -> f32 {{ return sum({body}); }}");
    compile(&large("max_pool2d(x, 32)")).unwrap();
    compile(&large("avg_pool2d(x, 40)")).unwrap();
    fails(
        &large("max_pool2d(x, 33)"),
        "33)",
        "a window of 33 x 33 is too large for `max_pool2d`, use at most 32 x 32",
    );
    fails(
        &large("avg_pool2d(x, 33, stride = 1)"),
        "33,",
        "a window of 33 x 33 is too large for `avg_pool2d`, use at most 32 x 32 or leave out `stride` and `padding`",
    );
    fails(
        &f("max_pool2d(x[:, :, :1], 3)"),
        "max_pool2d(x[:, :, :1], 3)",
        "the window of 3 x 3 is larger than the image of 1 x 6 with padding = 0: use a smaller window or padding = 1",
    );
    fails(
        &f("max_pool2d(x, 2, dilation = 2)"),
        "dilation",
        "`max_pool2d` has no argument named `dilation`",
    );
    fails(
        "optimizer O(lr: f32) { step(p, g, t) { p = max_pool2d(p, 2); } }",
        "max_pool2d",
        "`max_pool2d` cannot be used in `step`",
    );
    fails(
        "fn f(x: f32[2, 3, 8, 6]) -> f32 { return sum(avg_pool2d(x)); }",
        "avg_pool2d",
        "`avg_pool2d` takes 2 arguments, got 1, write `avg_pool2d(x, 2)`",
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
        "`shift` needs an axis, write `shift(x, 1, axis = 1)`",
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
        &format!("{g}fn f(x: bool[2, 2]) -> f32[2, 2] {{ return g(x); }}"),
        "x); }",
        "argument `x` of `g` must be f32, got bool[2,2], write `as f32` after it",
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
        "fn f(a: f32[], b: f32[3, 5]) -> f32[5] { return a @ b; }",
        "a @",
        "`@` needs float tensors of rank 1 or more, got f32[]",
    );
    fails(
        "fn f(a: i32[3], b: f32[3, 5]) -> f32[5] { return a @ b; }",
        "a @",
        "`@` needs float tensors of rank 1 or more, got i32[3]",
    );
    fails(
        "fn f(a: f32[3], b: f32[3, 5]) -> f32[5] { return a.T @ b; }",
        "a.T",
        "`.T` needs rank 2 or more, got f32[3]",
    );
    fails(
        "fn f(a: f32[3], b: f32[4, 5]) -> f32[5] { return a @ b; }",
        "a @ b",
        "sizes do not match in `@`: f32[1,3] has 3 where f32[4,5] has 4",
    );
    fails(
        "fn f(x: f32[2, 3]) -> f32[2, 3] { return softmax(x, 2); }",
        "2); }",
        "axis 2 is out of range for f32[2,3], its axes are 0 to 1",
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
        "fn f(x: f32[2, 3]) -> f32 { return sum(x, 0, 0); }",
        "0); }",
        "axis 0 is given twice",
    );
    fails(
        "fn f(x: f32[2, 3]) -> f32[2, 3] { return max(x, 0, 1); }",
        "1); }",
        "`max` reduces one axis, write `axis = 0`",
    );
    fails(
        "fn f(x: f32[2, 3]) -> f32[2, 3] { return min(x, 1, 0); }",
        "0); }",
        "`min` reduces one axis, write `axis = 1`",
    );
    fails(
        "fn f(x: f32[2, 6]) -> f32[2, 3, 2] { return x.reshape(2, -1, -1); }",
        "-1); }",
        "`reshape` takes at most one -1",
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
    fails(
        &product,
        "-1)",
        "cannot infer -1 in `reshape`: the other dims overflow",
    );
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
        "const A = (-9223372036854775807 - 1) / -1;",
        "(-9",
        "`(-9223372036854775807 - 1) / -1` overflows",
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
        "model M { param w: f32[2] = orthogonal(1.0); }",
        "orthogonal",
        "expected an initializer",
    );
}

#[test]
fn operators_name_themselves() {
    fails(
        "fn f(i: i32[2]) -> i32[2] { return i / 2; }",
        "i / 2",
        "`/` needs float tensors, got i32[2], convert with `as f32`",
    );
    fails(
        "fn f(a: f32[2]) -> f32[2] { return where((a > 0.0) == (a < 1.0), a, a); }",
        "(a > 0.0) ==",
        "`==` cannot compare bool tensors",
    );
    fails(
        "fn f(i: i32[2]) -> i32[2] { return -i; }",
        "i; }",
        "`-` needs a float tensor, got i32[2], convert it with `as f32`",
    );
    // Only shifted token ids go back to integers.
    let first = |src: &str| compile(src).unwrap_err()[0].message.clone();
    assert_eq!(
        first("fn f(a: bool[2]) -> f32 { return sum(-a); }"),
        "`-` needs a float tensor, got bool[2], convert it with `as f32`"
    );
    assert_eq!(
        first("fn f(l: i32[2, 4], t: i32[2]) -> f32 { return cross_entropy(l, t); }"),
        "`cross_entropy` needs a float tensor, got i32[2,4], convert it with `as f32`"
    );
    fails(
        "fn f(i: i32[2, 4]) -> i32[2, 4] { return shift(i, 1, axis = 1); }",
        "i, 1",
        "`shift` needs a float tensor, got i32[2,4], convert it with `as f32` and back with `as i32`",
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
        "assignment changes the type of `y` from f32[2,2] to f32[2], write `let y = ...;` for a value of the new type",
    );
    // An optimizer's param and its states keep the param's type.
    fails(
        "optimizer O(lr: f32) {\n  state m = zeros;\n  \
         step(p, g, t) {\n    m = g as bf16;\n  }\n}\n",
        "g as bf16",
        "assignment changes the type of `m` from f32[] to bf16[], the param and its states keep \
         the param's type, give a value of another type a new name with `let`",
    );
    // A `var` made in the loop is a new value in each turn.
    fails(
        "fn f(x: f32[2, 2]) -> f32[2, 2] {\n  for k in 0..2 {\n    var y = x;\n    y = x[0];\n  }\n  return x;\n}",
        "x[0]",
        "assignment changes the type of `y` from f32[2,2] to f32[2], write `let y = ...;` for a value of the new type",
    );
    // A `concat` that grows in a loop, as `torch.cat` of a list.
    fails(
        "fn f(x: f32[2, 2]) -> f32[2, 8] {\n  var y = x;\n  for k in 1..4 {\n    y = concat(y, x, axis = -1);\n  }\n  return y;\n}",
        "concat(y",
        "assignment changes the type of `y` from f32[2,2] to f32[2,4], a `var` from before a loop keeps its type in the loop, write the steps out with a `let` for each new type",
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

/// TRAIN with a second param, a vector, and the optimizer `Norm`, whose
/// step declares its param's type and sees the whole matrix.
fn typed(clause: &str) -> String {
    let opt = "optimizer Norm(lr: f32) { step[R, C](p: f32[R, C], g, t) { \
               p = p - lr * sqrt(1.0 * R / C) * g / sqrt(sum(g * g)); } }\n";
    train(
        "model M { param w: f32[V, V] = normal(1.0); }",
        "model M { param w: f32[V, V] = normal(1.0); param b: f32[V] = zeros; }",
    )
    .replacen("train run", &format!("{opt}train run"), 1)
    .replacen(
        "batch.idx], batch.tgt)",
        "batch.idx] + model.b, batch.tgt)",
        1,
    )
    .replacen("optimizer SGD(lr = 0.1);", clause, 1)
}

#[test]
fn typed_steps_and_groups_with_their_own_optimizer() {
    compile(&typed(
        "optimizer SGD(lr = 0.1) with Norm(lr = 0.02) for w;",
    ))
    .unwrap();
    fails(
        &typed("optimizer SGD(lr = 0.1) with Norm(lr = 0.02) for w, b;"),
        "b;",
        "optimizer `Norm` cannot update param `b` of type f32[5]: argument `p` of `Norm` must have rank 2, got f32[5]",
    );
    fails(
        &typed("optimizer Norm(lr = 0.02);"),
        "Norm(lr = 0.02)",
        "optimizer `Norm` cannot update param `b` of type f32[5]",
    );
    fails(
        &typed("optimizer SGD(lr = 0.1) with Nrom(lr = 0.02) for w;"),
        "Nrom",
        "unknown optimizer `Nrom`",
    );
    fails(
        &typed("optimizer SGD(lr = 0.1) with Norm(rate = 0.02) for w;"),
        "rate",
        "optimizer `Norm` has no parameter `rate`, it has `lr`",
    );
    fails(
        &typed("optimizer SGD(lr = 0.1) with Norm(wd = 0.02) for w;"),
        "wd = 0.02",
        "optimizer `Norm` has no parameter `wd`, it has `lr`",
    );
    fails(
        &typed("optimizer SGD(lr = 0.1) with Norm() for w;"),
        "Norm()",
        "optimizer `Norm` needs a value for `lr`",
    );
    fails(
        &typed("optimizer SGD(lr = 0.1) with Norm(lr = 0.02) for w;").replacen(
            "step[R, C](p: f32[R, C], g, t)",
            "step[R, C](p: f32[R, C], g: f32[R, C], t)",
            1,
        ),
        ": f32[R, C], t",
        "only the param of `step` takes a type: its gradient has the same type and the step number is `f32`",
    );
    fails(
        &typed("optimizer SGD(lr = 0.1);").replacen(
            "step[R, C](p: f32[R, C], g, t)",
            "step[R, C](p, g, t)",
            1,
        ),
        "R, C](p, g",
        "the shape variables of `step` need the type of its param, as in `step[R, C](p: f32[R, C], g, t)`",
    );
    fails(
        &typed("optimizer SGD(lr = 0.1);").replacen(
            "step[R, C](p: f32[R, C]",
            "step[R](p: f32[R, C]",
            1,
        ),
        "C], g, t)",
        "unknown name `C`, declare shape variables in brackets: `step[R, C](...)`",
    );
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
        "the loss must be a float scalar, got f32[2,3], take its `mean`",
    );
    fails(
        &train("batch.tgt", "batch.y"),
        "y))",
        "a batch has no field `y`, did you mean `tgt`, the token after each input token?",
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
    // The step reads the learning rate by its name.
    let named = train("param w:", "param lr:").replace("model.w", "model.lr");
    fails(
        &named,
        "lr:",
        "the optimizer reads a number `lr`, give the param another name",
    );
    // The step reads both under one name.
    fails(
        &train("normal(1.0); }", "normal(1.0); param idx: f32 = ones; }"),
        "data d",
        "`idx` is the name of a model's param too, give the param another one",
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
        "`image` must be a positive integer, got 0",
    );
    fails(
        &train("batch.tgt", "batch.image"),
        "image))",
        "`batch.image` needs data with pictures, as in `tokens(\"file\", B, T, image = C)` for vectors of C channels",
    );
    for (args, at, want) in [
        (
            "grams = 0, eos = 1",
            "0, eos",
            "`grams` must be a positive integer",
        ),
        (
            "grams = 4, eos = 0.5",
            "0.5",
            "`eos` must be the number of a token",
        ),
        (
            "grams = 4",
            "4)",
            "`grams` and `eos` go together at the end, as in `tokens(\"file\", B, T, grams = P, eos = TOKEN)`",
        ),
    ] {
        fails(
            &train(
                "tokens(\"d.bin\", B, T)",
                &format!("tokens(\"d.bin\", B, T, {args})"),
            ),
            at,
            want,
        );
    }
    fails(
        &train(
            "tokens(\"d.bin\", B, T)",
            "tokens(\"d.bin\", B, T), e = tokens(\"e.bin\", B, T, grams = 4, eos = 0)",
        ),
        "tokens(\"e.bin",
        "data sources must all have the same `grams` and `eos`",
    );
    fails(
        &train("batch.tgt", "batch.grams"),
        "grams))",
        "`batch.grams` needs data with n-gram embeddings, as in `tokens(\"file\", B, T, grams = P, eos = TOKEN)` for P channels and the token that ends a text",
    );
    fails(
        &train("batch.tgt", "batch.reward"),
        "reward))",
        "`batch.reward` needs a `reward` clause, such as `reward \"python3 reward.py\";`",
    );
    fails(
        &train("tokens(\"d.bin\", B, T)", r#"tokens("C:\new.bin", B, T)"#),
        "\"C:",
        r"`\n` in a file name is a line break, write `/` or `\\` between folders",
    );
    fails(
        &train("\"d.bin\"", r#""C:\data.bin""#),
        r"\d",
        r"unknown escape `\d`, write `\\` for a `\`",
    );
    fails(
        &train("tokens(\"d.bin\", B, T)", "load(\"d.bin\")"),
        "load",
        "a data source must be `tokens(\"file\", B, T)`, `lines(\"file.txt\", B, T, answer_after = \" > \")` or `columns(\"file.safetensors\")`",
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
        "cannot store frozen params in `q3`, use bf16, f16, f32, q8, q4, k4 or ternary",
    );
    fails(
        &train("SGD(lr = 0.1);", "SGD(lr = 0.1);\n  store fp4 for frozen;"),
        "fp4 for",
        "fp4 is exact only for weights that were released in MXFP4, so name those: write \
         `store q4 for frozen, fp4 for NAMES;`",
    );
    fails(
        &train(
            "SGD(lr = 0.1);",
            "SGD(lr = 0.1);\n  store bf16 for params, fp4 for w;",
        ),
        "w;",
        "`fp4 for` takes frozen params out of the others, write it after `store q4 for frozen`",
    );
    fails(
        &train("SGD(lr = 0.1);", "SGD(lr = 0.1);\n  store q4 for params;"),
        "q4 for params;",
        "cannot train params stored in `q4`, write `store bf16 for params;`",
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
            format!("{reward}\n  agent \" \";{sample}"),
            "agent \" \"",
            "the `agent` command is empty",
        ),
        (
            "\n  agent \"sh agent.sh\";".to_string(),
            "agent \"sh",
            "an `agent` clause needs a `reward` clause that scores what the agent prints, such as `reward \"python3 reward.py\";`",
        ),
        (
            format!("{reward}\n  agent \"sh agent.sh\";{sample}"),
            "agent \"sh",
            "an `agent` clause needs `accumulate 2;` or more, the prompts of each step",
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
        "`sum` cannot be used in this `step`: it runs once per element, so there is nothing to reduce (give its param a type to see the whole tensor, as in `step[R, C](p: f32[R, C], g, t)`, or to clip by the global norm add `clip_grad_norm 1.0;` to the train block)",
    );
    fails(
        &train("p = p - lr", "p = p - g @ g.T - lr"),
        "g @",
        "`@` cannot be used in this `step`: it runs once per element, give its param a type",
    );
    fails(
        &train("p = p - lr", "p = p - topk(g, 1).values - lr"),
        "topk",
        "`topk` cannot be used in this `step`: it runs once per element, give its param a type to see the whole tensor, as in `step[R, C](p: f32[R, C], g, t)`",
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
        &train("  optimizer", "  stepss 3;\n  optimizer"),
        "stepss",
        "there is no train clause `stepss`, did you mean `steps`?",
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
        "expected a train clause (`model`, `data`, `batch`, `loss`, `optimizer`, `freeze`, `clip_grad_norm`, `accumulate`, `draft`, `steps`, `eval`, `budget`, `allow`, `store`, `reward`, `agent`, `sample`, `state`, `let`, `log`, `update` or `step`), found `speed`",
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
    // PyTorch takes both as one tuple.
    let adam = train(
        "wd: f32 = 0.0",
        "wd: f32 = 0.0, b1: f32 = 0.9, b2: f32 = 0.99",
    );
    fails(
        &adam.replace("lr = 0.1", "lr = 0.1, betas = 0.9"),
        "betas",
        "optimizer `SGD` has no parameter `betas`, write `b1` and `b2`",
    );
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
    // One line may not name a source twice either, so `val` is always one
    // file.
    let twice = "  data d = tokens(\"d.bin\", B, T), val = tokens(\"d.bin\", B, T), \
                 val = tokens(\"v.bin\", B, T);\n";
    fails(
        &train(line, twice),
        "val = tokens(\"v.bin\"",
        "there are two data sources `val`",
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

/// The batch of `columns` has the fields of the `batch` clause and no others.
#[test]
fn a_batch_clause_types_the_columns() {
    const TWO: &str = "columns(\"d.safetensors\"), v = columns(\"v.safetensors\")";
    const BATCH: &str = "batch x: f32[B, T], y: f32[B];";
    let src = format!(
        "const B = 4;\nconst T = 3;\nmodel M {{ param x: f32[T] = zeros; }}\ntrain r {{\n  model M;\n  \
         data d = {TWO};\n  {BATCH}\n  loss mean((sum(batch.x * model.x, 1) - batch.y) ** 2);\n  \
         optimizer AdamW(lr = 1e-3);\n}}\n"
    );
    let m = compile(&src).unwrap();
    let inputs: Vec<String> = (m.graph.inputs.iter())
        .map(|i| format!("{}: {}", i.name, i.ty))
        .collect();
    assert_eq!(inputs, ["batch.x: f32[4,3]", "batch.y: f32[4]"]);
    let train = m.train.unwrap();
    assert_eq!(train.data[1], ("v".into(), "v.safetensors".into()));
    assert_eq!(train.columns.len(), 2);
    let bad = |from: &str, to: &str, at: &str, msg: &str| {
        assert!(src.contains(from), "{from}");
        fails(&src.replace(from, to), at, msg);
    };
    bad(
        BATCH,
        "",
        "columns(",
        "`columns` needs a `batch` clause that names the columns to read, as in `batch x: f32[B, 8], y: f32[B];`",
    );
    bad(
        TWO,
        "tokens(\"d.bin\", B, T)",
        "batch x",
        "a `batch` clause names the columns of `columns(\"file.safetensors\")` data",
    );
    bad(
        "columns(\"v.safetensors\")",
        "tokens(\"v.bin\", B, T)",
        "tokens(",
        "data sources must all be `columns` or none of them",
    );
    bad(
        "(\"d.safetensors\")",
        "(\"d.safetensors\", B)",
        "columns(",
        "`columns` takes only its file",
    );
    bad(
        "y: f32[B]",
        "x: f32[B]",
        "x: f32[B];",
        "column `x` is given twice",
    );
    bad(
        "y: f32[B]",
        "y: bf16[B]",
        "bf16",
        "a column is f32 or i32, not bf16",
    );
    bad(
        "y: f32[B]",
        "y: f32",
        "f32;",
        "the first size of a column is the batch, as in `y: f32[B]`",
    );
    bad(
        "y: f32[B]",
        "y: f32[5]",
        "f32[5]",
        "every column has the batch as its first size: 5 here, 4 in `x`",
    );
    bad(
        "batch.y",
        "batch.label",
        "label",
        "the `batch` clause has no column `label`, only `x`, `y`. To read it from the file, add it as in `label: f32[B]`",
    );
    bad(
        "batch x:",
        "batch = x:",
        "= x:",
        "name the columns, as in `batch x: f32[B, 8], y: f32[B];`",
    );
    bad(
        "optimizer",
        "reward \"r\"; sample group 2, tokens 2, temperature 1.0; optimizer",
        "reward",
        "a `reward` command scores replies to the prompts of",
    );
    // A column may have the name of a word of the language.
    for word in ["state", "step", "in", "model", "T"] {
        let src = src.replace("y: f32[B]", &format!("{word}: f32[B]"));
        let src = src.replace("batch.y", &format!("batch.{word}"));
        let m = compile(&src).unwrap_or_else(|e| panic!("{word}: {e:?}"));
        assert_eq!(m.train.unwrap().columns[1].0, word);
        let fmt = frugl_front::format(&src).unwrap();
        assert!(fmt.contains(&format!("batch.{word})")), "{fmt}");
    }
    // The clause takes no name from a program that has no `columns` data.
    let old = "const batch = 2;\nfn columns(x: f32[batch]) -> f32[batch] { return x * 2.0; }\n\
               model M { param w: f32[batch] = zeros; }\n\
               fn f(m: M) -> f32[batch] { return columns(m.w); }\n";
    assert!(compile(old).is_ok());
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
    // The way out for a loss at some places compiles as the note gives it.
    let some = "cross_entropy(model.w[batch.idx][:, 1], batch.tgt[:, 1])";
    let bad = lines(&format!("mean({some})"));
    let note = &compile(&bad).unwrap_err()[0].notes[0].message;
    assert!(
        note.contains("`sum(X * batch.mask) / sum(batch.mask)`")
            && note.contains("take the same places of `batch.mask`"),
        "{note}"
    );
    let mask = "batch.mask[:, 1]";
    compile(&lines(&format!("sum({some} * {mask}) / sum({mask})"))).unwrap();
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
        ("mean(x, -1, )", "mean(x, -1, keep)"),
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

#[test]
fn a_transpose_too_many_is_named() {
    let f = |body: &str| {
        format!("fn f(x: f32[2, 3, 4], p: f32[3, 4]) -> f32[2, 3, 4] {{ return {body}; }}")
    };
    for (wrong, plain) in [
        ("x + p.T", "p"),
        ("tanh(p).T * x", "tanh(p)"),
        ("x - (p + p).T", "(p + p)"),
        ("x.T + p", "x"),
    ] {
        let e = &compile(&f(wrong)).unwrap_err()[0].message;
        assert!(e.ends_with(&format!("), write `{plain}`")), "{e}");
        let right = wrong.replace(&format!("{plain}.T"), plain);
        compile(&f(&right)).unwrap();
    }
    // Without the `.T` this would not match either.
    let e = &compile(&f("x + p[0:2].T")).unwrap_err()[0].message;
    assert!(!e.contains("write"), "{e}");
}

/// Calls that a PyTorch user writes from habit.
#[test]
fn calls_from_pytorch() {
    let f = |body: &str| {
        format!("fn f(x: f32[2, 3], i: i32[2]) -> f32[2, 3] {{ let y = {body}; return x; }}")
    };
    for (body, at, msg) in [
        (
            "mean(x, dim = -1)",
            "dim",
            "`mean` has no argument named `dim`, write `axis = -1`",
        ),
        (
            "concat(x, x, dim = 1)",
            "dim",
            "`concat` has no argument named `dim`, write `axis = 1`",
        ),
        (
            "stack(x, x, dim = 0)",
            "dim",
            "`stack` has no argument named `dim`, write `axis = 0`",
        ),
        (
            "mean(x, -1, keepdim = True)",
            "keepdim",
            "`mean` has no argument named `keepdim`, write `keep` as the last argument",
        ),
        (
            "softmax(x, dim = -1)",
            "dim",
            "`softmax` has no argument named `dim`, write `softmax(x, -1)`",
        ),
        (
            "dropout(x, p = 0.1)",
            "p =",
            "`dropout` has no argument named `p`, write `dropout(x, 0.1)`",
        ),
        (
            "topk(x, k = 2).values",
            "k =",
            "`topk` has no argument named `k`, write `topk(x, 2)`",
        ),
        (
            "topk(x, 2, largest = False).values",
            "largest",
            "`topk` has no argument named `largest`, it picks the largest, write `-topk(-x, k).values` for the smallest",
        ),
        (
            "topk(x, 2, sorted = True).values",
            "sorted",
            "`topk` has no argument named `sorted`, its values come largest first",
        ),
        (
            "causal_mask(x, windw = 2)",
            "windw",
            "`causal_mask` has no argument named `windw`, did you mean `window`?",
        ),
        (
            "mean(x, (0, 1))",
            "(0, 1)",
            "there are no tuples, write the axes without the inner brackets",
        ),
        (
            "max(x, (0, 1))",
            "(0, 1)",
            "there are no tuples, reduce one axis as `axis = n`",
        ),
        (
            "reshape(x, (3, 2))",
            "(3, 2)",
            "there are no tuples, write the values without the inner brackets",
        ),
        (
            "stack((x, x), 0)",
            "(x, x)",
            "there are no lists, write `stack(x, x, axis = 0)`",
        ),
        (
            "x.permute([1, 0])",
            "[1, 0]",
            "there are no tuples, write the values without the inner brackets",
        ),
        ("(x, x)", "(x, x)", "there are no tuples or lists"),
        (
            "F.softmax(x, -1)",
            "F",
            "there is no `F`, write `softmax(...)`",
        ),
        (
            "torch.nn.functional.softmax(x, -1)",
            "torch",
            "there is no `torch.nn.functional`, write `softmax(...)`",
        ),
        (
            "torch.linalg.norm(x)",
            "torch.linalg",
            "there is no `torch.linalg`, write `sqrt(sum(x * x))` for the length of `x` or \
             `sqrt(sum(x * x, -1))` for that of each row, the `norm` of frugl is RMSNorm",
        ),
        (
            "F.relu(x)",
            "relu",
            "unknown function `relu`, write `max(x, 0.0)`",
        ),
        ("x(i)", "x(i)", "`x` is a value, not a function"),
        (
            "x.shape[0]",
            "x.shape",
            "f32[2,3] has no field `shape`, every size is a constant, write it by its name",
        ),
        (
            "x.data",
            "x.data",
            "f32[2,3] has no field `data`, it is the tensor itself, leave this out",
        ),
        (
            "x[None, :]",
            "None",
            "unknown name `None`, `reshape` adds an axis of size 1",
        ),
        (
            "self.w",
            "self",
            "unknown name `self`, a function takes the model as an argument, as in `m: GPT`",
        ),
        (
            "x + zeros()",
            "zeros",
            "`zeros` needs the sizes of its axes, as in `zeros(B, T)`",
        ),
        (
            "x * ones([3])",
            "[3]",
            "there are no tuples, write the values without the inner brackets",
        ),
    ] {
        fails(&f(body), at, msg);
    }
    for (name, hint) in [
        ("t", "write `x.T`"),
        (
            "swapaxes",
            "use `x.T` to swap the last two axes, or `permute`",
        ),
        ("matmul", "write `a @ b`"),
        ("einsum", "write `a @ b`"),
        ("view", "write `reshape(x, ...)` with every size"),
        ("unsqueeze", "write `reshape(x, ...)` with every size"),
        ("expand", "sizes of 1 broadcast on their own"),
        ("chunk", "slice each part, as in `x[:, 0:n]`"),
        ("size", "every size is a constant, write it by its name"),
        ("pow", "write `x ** n`"),
        ("clamp", "write `min(max(x, lo), hi)`"),
        ("embedding", "write `table[idx]`"),
        (
            "tril",
            "`causal_mask(scores)` hides the later tokens, `where` does any other mask",
        ),
        ("float", "write `x as f32`"),
        ("long", "write `x as i32`"),
        ("zeros_like", "write the number `0.0`, it broadcasts"),
        ("ones_like", "write the number `1.0`, it broadcasts"),
    ] {
        let msg = format!("unknown function `{name}`, {hint}");
        fails(&f(&format!("{name}(x)")), &format!("{name}(x)"), &msg);
    }
}

/// Statements and items that a Python user writes from habit.
#[test]
fn syntax_from_python() {
    let f = |body: &str| format!("fn f(x: f32[2, 3]) -> f32[2, 3] {{ {body} }}");
    for (src, at, msg) in [
        (
            f("if x > 0.0 { } return x;"),
            "x > 0.0",
            "`if` picks its block before training, so its condition can use numbers such as the layer `l` but not the values of a tensor such as this bool[2,3], choose between tensors with `where(c, a, b)`",
        ),
        (
            f("while x { }"),
            "while",
            "there is no `while`, repeat with `for i in 0..N { ... }`",
        ),
        (
            f("print(x); return x;"),
            "print",
            "there is no `print`, to check a shape write it down, as in `let y: f32[B, C] = x;`",
        ),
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
            "split",
            "unknown function `split`, slice each part, as in `x[:, 0:n]`",
        ),
        (
            f("return x, x;"),
            "return x, x;",
            "`f` returns 2 values but its signature says 1",
        ),
        (
            f("let h = tanh(x); h2 = h * 2.0; return h2;"),
            "h2 =",
            "`h2` is not declared, write `let h2 = ...;`, or `var` to assign it again later",
        ),
        (
            f("y = tanh(x); return y;"),
            "y =",
            "`y` is not declared, write `let y = ...;`, or `var` to assign it again later",
        ),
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
            "there is no `...` in an index, write `x[:, :, 0]` for 3 axes or `x[:, :, :, 0]` for 4",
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
    // A name that is not declared gets one error, not one for each use.
    let src = f("y = tanh(x); return y * y;");
    assert_eq!(compile(&src).unwrap_err().len(), 1);
    // A range and a call on a number still read as such.
    compile(&f("for i in 0..2 { } return x * 2.sqrt();")).unwrap();
}

/// A type that no tensor can have is an error where it is written, also in
/// a program that nothing trains.
#[test]
fn a_type_that_is_too_large_is_named_where_it_is_declared() {
    let big = "f32[4294967296, 4294967296]";
    let msg = "f32[4294967296,4294967296] is too large: a tensor has at most 2^60 elements";
    fails(
        &format!("model M {{ param w: {big} = zeros; }}\n"),
        big,
        msg,
    );
    let of = |x: &str, y: &str, z: &str| {
        format!("fn f(x: {x}) -> {y} {{ let z: {z} = x; return x; }}\n")
    };
    fails(&of(big, "f32[2]", "f32[2]"), big, msg);
    fails(&of("f32[2]", big, "f32[2]"), big, msg);
    fails(&of("f32[2]", "f32[2]", big), big, msg);
    compile("model M { param w: f32[1073741824, 1073741824] = zeros; }\n").unwrap();
}

/// A model without params trains nothing, so an optimizer that names the
/// type of a param has none to go by.
#[test]
fn a_model_without_params_has_no_type_for_a_step() {
    let src = |step: &str| {
        format!(
            "model M {{ }}\n\
             optimizer S(lr: f32) {{ {step} {{ p = p - lr * g; }} }}\n\
             train t {{ model M; data d = tokens(\"a.bin\", 2, 4); \
             loss mean(batch.idx as f32); optimizer S(lr = 0.1); }}\n"
        )
    };
    fails(
        &src("step[R, C](p: f32[R, C], g, t)"),
        "M {",
        "model `M` has no params, but optimizer `S` needs the type of one",
    );
    compile(&src("step(p, g, t)")).unwrap();
}

#[test]
fn constants_come_before_their_use() {
    let src = "const D = C / 2;\nconst C = 4;";
    fails(src, "C /", "`C` is defined below, move this line after it");
    let out = render_all(&compile(src).unwrap_err(), "t.frugl", src);
    assert!(out.contains("t.frugl:2:7: note: defined here\n"), "{out}");
    fails(
        "const WIDTH = 4;\nconst D = WIDHT / 2;",
        "WIDHT",
        "unknown name `WIDHT`, did you mean `WIDTH`?",
    );
    fails(
        "const WIDTH = 4;\nmodel M { param w: f32[WIDHT] = ones; }",
        "WIDHT",
        "unknown name `WIDHT`, did you mean `WIDTH`?",
    );
    fails(
        "model M { param w: f32[2] = normal(1.0 / math.sqrt(2)); }",
        "math",
        "there is no `math`, write `sqrt(...)`",
    );
}

#[test]
fn initializers() {
    let model = |init: &str| format!("model M {{ param w: f32[2] = {init}; }}");
    for (init, msg) in [
        (
            "zeros(2)",
            "write `zeros` alone, the shape is already known",
        ),
        (
            "normal(0.0, 0.02)",
            "`normal` takes the standard deviation alone, as in `normal(0.02)`, the mean is 0",
        ),
        (
            "randn(2)",
            "expected an initializer: `zeros`, `ones`, a number, `normal(std)` or `uniform(a)`",
        ),
    ] {
        fails(&model(init), init, msg);
    }
    fails(
        &model("1.0 / 0.0"),
        "1.0 /",
        "a param starts at a number that f32 can hold, got inf",
    );
    fails(
        &model("1e39"),
        "1e39",
        "a param starts at a number that f32 can hold, got 1e39",
    );
    // A number says what is wrong inside it.
    fails(&model("log(1.0 / HAET)"), "HAET", "unknown name `HAET`");
}

/// A param starts at any number that is known before the run.
#[test]
fn a_number_as_the_first_value() {
    let of = |init: &str| {
        let src = format!(
            "const HEAT = 0.5;\nmodel M {{ param w: f32[2] = {init}; }}\n\
             fn f(m: M) -> f32[2] {{ return m.w; }}"
        );
        let g = frugl_front::compile_fn(&src, "f");
        let e = |e: Vec<_>| panic!("{}", render_all(&e, "t.frugl", &src));
        let g = g.unwrap_or_else(e).graph;
        let ParamSource::Init(init) = &g.params[0].source else {
            unreachable!("the param is whole")
        };
        init.clone()
    };
    assert_eq!(of("-3"), Init::Fill(-3.0));
    assert_eq!(of("log(1.0 / HEAT)"), Init::Fill(2f64.ln()));
    assert_eq!(of("HEAT"), Init::Fill(0.5));
    assert_eq!(of("0.0"), Init::Zeros);
    assert_eq!(of("1"), of("ones"));
}

#[test]
fn calls_with_wrong_arguments() {
    let g = "fn g(x: f32[2], w: f32[2]) -> f32[2] { return x * w; }\n";
    let f = |call: &str| format!("{g}fn f(y: f32[2]) -> f32[2] {{ return {call}; }}");
    let two = |call: &str| format!("{g}fn f(y: f32[2], z: f32[2]) -> f32[2] {{ return {call}; }}");
    compile(&f("g(y, w = y)")).unwrap();
    compile(&f("g(x = y, w = y)")).unwrap();
    compile(&f("g(w = y, x = y)")).unwrap();
    compile(&f("y.g(w = y)")).unwrap();
    fails(
        &f("g(y)"),
        "g(y)",
        "`g` takes 2 arguments, got 1, write `g(x, w)`",
    );
    fails(
        &f("g(w = y)"),
        "g(w = y)",
        "`g` is missing argument `x`, write `g(x, w)`",
    );
    fails(
        &f("g(y, x = y)"),
        "x = y",
        "`x` is given twice in this call to `g`",
    );
    fails(
        &two("g(x = y, x = z)"),
        "x = z",
        "`x` is given twice in this call to `g`",
    );
    fails(&f("g(y, z = y)"), "z = y", "`g` has no argument named `z`");
    fails(
        &f("g(ww = y, x = y)"),
        "ww = y",
        "`g` has no argument named `ww`, did you mean `w`?",
    );
    fails(
        &two("g(x = y, z)"),
        "z);",
        "a positional argument comes after a named one in this call to `g`",
    );
    // A param with the weights of all layers, in a loop and in a function
    // that takes the number of its layer.
    let model = format!("{g}model M {{ param w: f32[3, 2] = ones; }}\n");
    let msg = "argument `w` of `g` must have rank 1, got f32[3,2], write `m.w[l]` for one layer";
    for body in [
        "fn f(m: M, y: f32[2]) -> f32[2] { var h = y; for l in 0..3 { h = g(h, m.w); } return h; }",
        "fn b(m: M, y: f32[2], l: int) -> f32[2] { return g(y, m.w); }\n\
         fn f(m: M, y: f32[2]) -> f32[2] { return b(m, y, 2); }",
    ] {
        let src = format!("{model}{body}");
        fails(&src, "m.w)", msg);
        compile(&src.replace("m.w)", "m.w[l])")).unwrap();
    }
    // With two numbers the name of one could be the wrong layer, and without
    // one there is no name to give. A `..N` takes any rank, and to swap the
    // arguments does not help.
    let g = "fn g[..N](x: f32[..N, 2], w: f32[2, 2]) -> f32[..N, 2] { return x @ w; }\n\
             model M { param w: f32[3, 2, 2] = ones; }\n";
    let msg = "argument `w` of `g` must have rank 2, got f32[3,2,2], put the number of its \
               layer in `[]` for one layer";
    for body in [
        "fn f(m: M, y: f32[4, 2]) -> f32[4, 2] { return g(y, m.w); }",
        "fn b(m: M, y: f32[4, 2], l: int, heads: int) -> f32[4, 2] { return g(y, m.w); }\n\
         fn f(m: M, y: f32[4, 2]) -> f32[4, 2] { return b(m, y, 2, 1); }",
    ] {
        let e = compile(&format!("{g}{body}")).unwrap_err();
        assert_eq!(e[0].message, msg);
    }
}

/// A param and an argument may have the same name, as they are written
/// `m.w` and `w`, in any order.
#[test]
fn an_argument_may_have_the_name_of_a_param() {
    let model = "model M { param w: f32[2] = ones; }\n";
    for args in ["m: M, w: f32[2]", "w: f32[2], m: M"] {
        compile(&format!(
            "{model}fn f({args}) -> f32[2] {{ return m.w * w; }}"
        ))
        .unwrap();
    }
}

/// The caret stands under the place, also after a mark at the start of the
/// file.
#[test]
fn the_caret_stands_under_the_place() {
    let shown = |src: &str| render_all(&compile(src).unwrap_err(), "t.frugl", src);
    let out = shown("\u{feff}def f(x):");
    assert!(out.starts_with("t.frugl:1:1: error"), "{out}");
    assert!(out.ends_with("| ^^^\n"), "{out}");
    let out = shown("\u{feff}const A = TT;");
    assert!(out.starts_with("t.frugl:1:11: error"), "{out}");
    assert!(
        out.ends_with("const A = TT;\n    |           ^^\n"),
        "{out}"
    );
}

#[test]
fn dtypes_and_axes_say_what_to_write() {
    let f = |body: &str| {
        format!(
            "fn f(x: f32[2, 3, 4], i: i32[2], j: f32[2]) -> f32 {{ let y = {body}; return 1.0; }}"
        )
    };
    for (body, at, msg) in [
        (
            "x[j]",
            "j]",
            "index tensor must be i32, got f32[2], declare it as i32",
        ),
        (
            "x[j > 0.0]",
            "j >",
            "index tensor must be i32, got bool[2], a mask with the shape of `x` picks values with `where(mask, x, 0.0)`",
        ),
        (
            "mean(j, keep, 0)",
            "keep",
            "unknown name `keep`, `keep` comes last, as in `mean(x, -1, keep)`",
        ),
        (
            "x[j * 2.0]",
            "j *",
            "index tensor must be i32, got f32[2], convert it with `as i32`",
        ),
        (
            "x[:, j]",
            "j];",
            "index tensor must be i32, got f32[2], declare it as i32",
        ),
        (
            "x[i, i]",
            "i];",
            "an index takes one tensor, keep the other axes whole as in `x[:, idx]`",
        ),
        (
            "x[0, i]",
            "0,",
            "a tensor index keeps the other axes whole, write `:` for each of them",
        ),
        (
            "x[0:1, i]",
            "x[0:1, i]",
            "a tensor index keeps the other axes whole, write `:` for each of them",
        ),
        (
            "i / 1",
            "i / 1",
            "`/` needs float tensors, got i32[2], convert with `as f32`",
        ),
        (
            "sum(i == 0)",
            "i == 0",
            "`sum` needs a float tensor, got bool[2], convert it with `as f32`",
        ),
        (
            "where(i, 1.0, 0.0)",
            "i, 1.0",
            "`where` needs a bool condition, got i32[2], write `i != 0`",
        ),
        (
            "where(j, 1.0, 0.0)",
            "j, 1.0",
            "`where` needs a bool condition, got f32[2], write `j != 0.0`",
        ),
        (
            "sum(x, 3)",
            "3);",
            "axis 3 is out of range for f32[2,3,4], its axes are 0 to 2",
        ),
        (
            "sum(j, 1)",
            "1);",
            "axis 1 is out of range for f32[2], it has only axis 0",
        ),
        (
            "sum(j[0], 0)",
            "0);",
            "axis 0 is out of range for f32[], a scalar has no axes",
        ),
        (
            "softmax(x, 3)",
            "3);",
            "axis 3 is out of range for f32[2,3,4], its axes are 0 to 2",
        ),
        (
            "x.permute(1, 0)",
            "x.permute",
            "[1, 0] is not a permutation of the axes of f32[2,3,4], name each of its 3 axes once",
        ),
        (
            "x[1:1]",
            "1:1",
            "slice 1:1 is empty, `a:b` takes the elements from a to b - 1",
        ),
        (
            "x[:, 5:]",
            "5:",
            "slice 5:3 is out of bounds for axis 1 of size 3",
        ),
    ] {
        fails(&f(body), at, msg);
    }
}

#[test]
fn cross_entropy_arguments() {
    let f = |body: &str| {
        format!("fn f(x: f32[2, 3, 5], t: i32[2, 3]) -> f32[2, 3] {{ return {body}; }}")
    };
    fails(
        &f("cross_entropy(t, x)"),
        "cross_entropy",
        "`cross_entropy` takes the logits first, write `cross_entropy(logits, targets)`",
    );
    let needs = "`cross_entropy` needs logits [..N, V] and i32 targets [..N], got";
    fails(
        &f("cross_entropy(x.T, t)"),
        "cross_entropy",
        &format!("{needs} f32[2,5,3] and i32[2,3], the axis of V must be the last"),
    );
    for (body, got) in [
        ("cross_entropy(x.reshape(6, 5), t)", "f32[6,5] and i32[2,3]"),
        ("cross_entropy(x, t.reshape(6))", "f32[2,3,5] and i32[6]"),
    ] {
        let msg = format!("{needs} {got}, leave out the reshape");
        fails(&f(body), "cross_entropy", &msg);
    }
    compile(&f("cross_entropy(x, t)")).unwrap();
}

#[test]
fn optimizer_states() {
    let step = "step(p, g, t) { p = p - lr * (g + wd * p); }";
    let state = |line: &str, body: &str| {
        train(
            step,
            &format!("{line} step(p, g, t) {{ {body} p = p - lr * m; }}"),
        )
    };
    let good = state("state m = zeros;", "m = 0.9 * m + g;");
    compile(&good).unwrap();
    fails(
        &state("", "m = 0.9 * m + g;"),
        "m = 0.9",
        "`m` is not declared, write `state m = zeros;` above `step` to keep it, or `let m = ...;`",
    );
    let late = "`state` lines go above `step`";
    fails(&state("", "state m = zeros;"), "state m", late);
    fails(
        &train(step, &format!("{step} state m = zeros;")),
        "state m",
        late,
    );
    fails(
        &state("state m: f32[V] = zeros;", ""),
        "m: f32",
        "a state has the shape of its param, write `state m = zeros;`",
    );
    fails(
        &state("state m;", ""),
        "m;",
        "a state needs a first value, write `state m = zeros;`",
    );
    // The last value under the name of a state is stored, so a `let` here
    // would store the corrected average.
    let hidden = "is a state, write `m = ...` to change it or pick another name";
    for word in ["let", "var"] {
        fails(
            &state(
                "state m = zeros;",
                &format!("m = 0.9 * m + g; {word} m = m / 0.1;"),
            ),
            "m = m /",
            &format!("`m` {hidden}"),
        );
    }
    fails(
        &train("p = p - lr", "let p = p - lr"),
        "p = p",
        "`p` is a param, write `p = ...` to change it or pick another name",
    );
}

#[test]
fn train_blocks_say_what_to_write() {
    fails(
        &train(
            "mean(cross_entropy(model.w[batch.idx], batch.tgt))",
            "model.w[batch.idx]",
        ),
        "model.w",
        "the loss must be a float scalar, got f32[2,3,5], reduce it as in `mean(cross_entropy(logits, batch.tgt))`",
    );
    fails(
        &train("batch.idx", "batch.input_ids"),
        "input_ids",
        "a batch has no field `input_ids`, did you mean `idx`, the input tokens?",
    );
    fails(
        &train("batch.tgt", "batch.weights"),
        "weights",
        "a batch has no field `weights`, it has idx (the input tokens), tgt (the token after each), mask (1 where a target counts in the loss), adv (the weight of each target) and reward (that of its reply)",
    );
    fails(
        &train("model.w[batch.idx]", "model(batch.idx)"),
        "model(",
        "`model` is not a function, pass it to one, as in `forward(model, batch.idx)`",
    );
    fails(
        &train("SGD(lr = 0.1);", "SDG(lr = 0.1);"),
        "SDG",
        "unknown optimizer `SDG`, did you mean `SGD`?",
    );
    let mut names = train("model M {", "model Bigram {");
    names = names.replace("model M;", "model Bigarm;");
    fails(
        &names,
        "Bigarm",
        "unknown model `Bigarm`, did you mean `Bigram`?",
    );
    let two = train(
        "B, T);",
        "B, T), val = tokens(\"v.bin\", B, T);\n  eval every 5 on test batches 2;",
    );
    fails(
        &two,
        "test batches",
        "unknown data source `test`, the data has `d` and `val`",
    );
}

#[test]
fn a_type_of_the_signature_names_the_axis_that_differs() {
    let f = |ret: &str, body: &str| {
        format!(
            "const T = 3;\nconst C = 4;\nconst V = 5;\nconst Vp = 8;\n\
             model M {{ param w: f32[Vp, C] = ones; }}\n\
             fn g(x: f32[T, V]) -> f32[T, V] {{ return x; }}\n\
             fn f(m: M, x: f32[T, C]) -> {ret} {{ return {body}; }}"
        )
    };
    for (ret, body, msg) in [
        (
            "f32[T, V]",
            "x @ m.w.T",
            "`f` returns f32[3,8] but its signature says f32[T, V] = f32[3,5], axis 1 is Vp = 8",
        ),
        (
            "f32[C, V]",
            "x @ m.w.T",
            "`f` returns f32[3,8] but its signature says f32[C, V] = f32[4,5]",
        ),
        (
            "f32[T, V]",
            "g(x @ m.w.T)",
            "argument `x` of `g` is f32[3,8]: axis 1 is Vp = 8, but `V` = 5",
        ),
    ] {
        assert_eq!(compile(&f(ret, body)).unwrap_err()[0].message, msg);
    }
}

#[test]
fn swapped_arguments_are_named() {
    let call = |call: &str| {
        with_linear(&format!(
            "fn f(x: f32[B, T, C], w: f32[C, C], b: f32[C]) -> f32[B, T, C] {{ return {call}; }}"
        ))
    };
    let errors = |src: &str| compile(src).unwrap_err()[0].message.clone();
    for (args, msg) in [
        (
            "linear(w, x, b)",
            "argument `w` of `linear` must have rank 2, got f32[2,3,4], did you swap `x` and `w`?",
        ),
        (
            "linear(x, b, w)",
            "argument `w` of `linear` must have rank 2, got f32[4], did you swap `w` and `b`?",
        ),
    ] {
        assert_eq!(errors(&call(args)), msg);
    }
    // No swap of two fits, or the call is right but for a size.
    for args in ["linear(b, x, w)", "linear(x, w, w)", "linear(x, w, b[0:2])"] {
        let e = errors(&call(args));
        assert!(!e.contains("swap"), "{args}: {e}");
    }
    // One axis too many is no missing layer when a swap fits.
    let src = "model M { param w: f32[4, 4] = ones; }
        fn g(x: f32[4], w: f32[4, 4]) -> f32[4] { return x * w[0]; }
        fn f(m: M, x: f32[4]) -> f32[4] { return g(m.w, x); }";
    assert_eq!(
        errors(src),
        "argument `x` of `g` must have rank 1, got f32[4,4], did you swap `x` and `w`?"
    );
}

/// Sizes that are equal by chance hide a missing `.T`, but the names of the
/// axes show it.
#[test]
fn a_square_matrix_does_not_hide_a_missing_transpose() {
    let warnings = |body: &str| -> Vec<String> {
        let src = format!(
            "const V = 4;\nconst C = 4;\nconst B = 2;\nconst T = 3;\n\
             model M {{ param wte: f32[V, C] = ones; param rot: f32[C, C] = ones; param l: f32[4, 4] = ones; }}\n\
             fn f(m: M, idx: i32[B, T]) -> f32[B, T, V] {{ var x = m.wte[idx]; for l in 0..2 {{ x = tanh(x); }} return {body}; }}\n\
             optimizer SGD(lr: f32) {{ step(p, g, t) {{ p = p - lr * g; }} }}\n\
             train run {{ model M; data d = tokens(\"d.bin\", B, T); optimizer SGD(lr = 0.1);\n\
             loss mean(cross_entropy(f(model, batch.idx), batch.tgt)); }}"
        );
        let m = compile(&src).unwrap_or_else(|e| panic!("{}", render_all(&e, "t.frugl", &src)));
        (m.warnings.iter().map(|d| d.message.clone()))
            .filter(|w| w.starts_with("`@`"))
            .collect()
    };
    for body in ["x @ m.wte", "x @ m.rot @ m.wte"] {
        let want = "`@` sums over `C` and `V`, which are both 4, did you mean `m.wte.T`?";
        assert_eq!(warnings(body), [want], "{body}");
    }
    let want = "`@` sums over `V` and `C`, which are both 4, did you mean `m.wte`?";
    assert_eq!(warnings("(m.wte.T @ x.T).T"), [want]);
    // One name on both sides, or an axis without a name, says nothing.
    for body in ["x @ m.wte.T", "x @ m.rot", "x @ m.l", "(m.wte @ x.T).T"] {
        assert!(warnings(body).is_empty(), "{body}: {:?}", warnings(body));
    }
}

/// A param that the loss does not depend on compiles with a warning, unless
/// it is frozen.
#[test]
fn unused_params_get_a_warning() {
    let warnings = |src: &str| -> Vec<String> {
        let m = compile(src).unwrap();
        m.warnings
            .iter()
            .map(|d| d.render_warning("t.frugl", src))
            .collect()
    };
    assert!(warnings(TRAIN).is_empty());
    let src = train(" }\noptimizer", " param b: f32[V] = zeros; }\noptimizer");
    let want = "t.frugl:4:51: warning: the loss does not use param `b`, so it learns nothing\n";
    let got = warnings(&src);
    assert_eq!(got.len(), 1);
    assert!(got[0].starts_with(want), "{}", got[0]);
    // A value that is read and then dropped does not count.
    let dropped = "fn f(m: M, i: i32[B, T]) -> f32[B, T, V] { let h = m.w[i] + m.b; return m.w[i]; }\ntrain run";
    let dropped = src
        .replace("train run", dropped)
        .replace("model.w[batch.idx]", "f(model, batch.idx)");
    assert_eq!(warnings(&dropped), got);
    assert!(warnings(&src.replace("SGD(lr = 0.1);", "SGD(lr = 0.1); freeze b;")).is_empty());
}

/// f16 and f32 store the params that `except` names like the others. In a
/// clause with bf16 they are in bf16, as they are with q8 and q4.
#[test]
fn an_except_that_changes_nothing_gets_a_warning() {
    let with = |dtype: &str, names: &str| {
        let clause = format!("SGD(lr = 0.1);\n  store {dtype} for frozen{names};");
        let src = train("SGD(lr = 0.1);", &clause);
        let warnings = compile(&src).unwrap().warnings;
        (render_all(&warnings, "t.frugl", &src), warnings.len())
    };
    for dtype in ["f16", "f32"] {
        let (text, n) = with(dtype, " except w");
        assert_eq!(n, 1, "{text}");
        for part in [
            format!("so these are stored in {dtype} too"),
            format!("write `store {dtype} for frozen;`, or `store q4 for frozen except w;`"),
            format!("store {dtype} for frozen except w;\n"),
        ] {
            assert!(text.contains(&part), "{text}");
        }
        assert_eq!(with(dtype, "").1, 0);
    }
    for dtype in ["bf16", "q8", "q4"] {
        assert_eq!(with(dtype, " except w").1, 0);
    }
}

/// The first value of an argument counts, so a second one does nothing.
#[test]
fn an_optimizer_argument_given_twice_gets_a_warning() {
    for (args, second) in [
        ("SGD(lr = 0.1, lr = 5.0);", "lr = 5.0"),
        ("SGD(lr = 0.1) with lr = 1.0, lr = 2.0 for w;", "lr = 2.0"),
    ] {
        let src = train("SGD(lr = 0.1);", args);
        let m = compile(&src).unwrap();
        let [d] = &m.warnings[..] else {
            panic!("{:?}", m.warnings)
        };
        let want = "`lr` is given twice and only the first counts, remove one";
        assert_eq!(d.message, want);
        assert_eq!(d.span.lo as usize, src.find(second).unwrap());
    }
    let once = train("SGD(lr = 0.1);", "SGD(lr = 0.1) with lr = 1.0 for w;");
    assert!(compile(&once).unwrap().warnings.is_empty());
}

#[test]
fn the_budget_has_a_place() {
    assert_eq!(compile(TRAIN).unwrap().budget_at, None);
    let src = train("SGD(lr = 0.1);", "SGD(lr = 0.1);\n  budget 2 KiB;");
    let at = compile(&src).unwrap().budget_at.unwrap();
    assert_eq!(line_col(&src, at.lo as usize), (11, 3));
}

/// Habits from Python and PyTorch get an error that says what to write.
#[test]
fn python_habits() {
    let program = |stmt: &str| {
        format!(
            "const L = 2;\nfn f(x: f32[2]) -> f32[2] {{\n  var h = x;\n  {stmt}\n  return h;\n}}"
        )
    };
    for (stmt, at, msg) in [
        (
            "for l in 0..L { if l is 0 { h = h + x; } }",
            "is 0",
            "there is no `is`, write `l == 0`",
        ),
        (
            "for l in 0..L { if l is not 0 { h = h + x; } }",
            "is not",
            "there is no `is`, write `l != 0`",
        ),
        (
            "for l in 0..L: { h = h + x; }",
            ": {",
            "a `for` takes its statements in braces, as in `for l in 0..L { ... }`",
        ),
        (
            "h = (x if L == 2 else h);",
            "if L",
            "an `if` is a statement, write `var out = h;` and then `if L == 2 { out = x; }`",
        ),
        (
            "h = tanhh(h);",
            "tanhh",
            "unknown function `tanhh`, did you mean `tanh`?",
        ),
        (
            "h = h * len(x);",
            "len",
            "unknown function `len`, every size is a constant, write it by its name",
        ),
        (
            "h = x.clone();",
            "clone",
            "unknown function `clone`, a value is never changed in place, use `x` itself",
        ),
    ] {
        fails(&program(stmt), at, msg);
    }
    fails(
        "fn f(x: f32[2]) -> (f32[2], f32[2]) { return x; }",
        "(f32",
        "write the types without parentheses, as in `-> f32[B, C]` or, for two values, `-> f32[B, C], f32[]`",
    );
    for (stmt, at, msg) in [
        (
            "h = tan(h);",
            "tan(",
            "unknown function `tan`, write `sin(h) / cos(h)`",
        ),
        (
            "h = log2(h);",
            "log2",
            "unknown function `log2`, write `log(h) / log(2.0)`",
        ),
        (
            "h = atan(h);",
            "atan",
            "unknown function `atan`, write it as `fn atan(...) -> ... { ... }`",
        ),
        (
            "for l in 0..L { if l is 0 or l is 1 { h = h + x; } }",
            "is 0",
            "there is no `is`, compare with `==`, or `!=` for `is not`",
        ),
    ] {
        let src = program(stmt);
        let errs = compile(&src).unwrap_err();
        assert_eq!(errs[0].message, msg, "{stmt}");
        assert_eq!(errs[0].span.lo as usize, src.find(at).unwrap(), "{stmt}");
    }
    fails(
        "fn f(a: i32[2]) -> f32[2] { return a * 0.5; }",
        "0.5",
        "the number 0.5 cannot be used as i32, convert the tensor with `as f32`",
    );
    // `is` still names a value.
    compile("fn f(is: f32[2]) -> f32[2] { return is * 2.0; }").unwrap();
}

/// Each message has the right place, names and advice.
#[test]
fn the_place_and_the_advice_are_right() {
    for (src, place, msg) in [
        (
            "fn f(x: f32[2]) -> f32[2] { for l in 0..2 { return x; } return x; }",
            (1, 45),
            "`return` is only allowed as the last statement of a function",
        ),
        (
            "optimizer S(lr: f32) { step(p, g, t) { for i in 0..2 { let p = p - lr * g; } } }",
            (1, 60),
            "`p` is a param, write `p = ...` to change it or pick another name",
        ),
        // The first of two mistakes, where the second comes from it.
        (
            "const H = 1 / 0;\nconst J = H * 2;",
            (1, 11),
            "`1 / 0` divides by zero",
        ),
        (
            "const C = C * 2;",
            (1, 11),
            "unknown name `C`, write `const C = ...;` above to give it a value",
        ),
        (
            "fn f(x: f32[2]) -> f32[2] { return swish(x); }",
            (1, 36),
            "unknown function `swish`, write `silu(x)`",
        ),
        // A part of an axis and two joined ones do not have its size.
        (
            "const T = 16;\nfn f(x: f32[T], y: f32[14]) -> f32[14] { return x[1:T] + y; }",
            (2, 49),
            "shape mismatch in `+`: f32[15] and f32[14] differ at axis 0 (15 vs 14)",
        ),
        (
            "const C = 32;\nfn f(x: f32[C]) -> f32[C] { return concat(x, x, axis = 0) + x; }",
            (2, 36),
            "shape mismatch in `+`: f32[64] and f32[32] differ at axis 0 (64 vs C = 32)",
        ),
        (
            "fn f(x: f32[4, 6]) -> f32[5, 4] { return reshape(x, 5, -1); }",
            (1, 56),
            "cannot infer -1 in `reshape`: 24 is not a multiple of 5",
        ),
        (
            "fn f(x: f32[4, 6]) -> f32[8, 3] { return reshape(x, 8, -2); }",
            (1, 56),
            "dimension `-2` is -2, must be at least 1",
        ),
        (
            "fn f(x: f32[1, 3, 2, 2], w: f32[8, 3, 3, 3]) -> f32 { return sum(conv2d(x, w)); }",
            (1, 66),
            "the filter of 3 x 3 is larger than the image of 2 x 2 with padding = 0: use a \
             smaller filter or padding = 1",
        ),
        (
            "const A = sum(\"é\\d\", 2);",
            (1, 17),
            "unknown escape `\\d`, write `\\\\` for a `\\`",
        ),
    ] {
        let e = &compile(src).unwrap_err()[0];
        assert_eq!(e.message, msg, "{src}");
        assert_eq!(line_col(src, e.span.lo as usize), place, "{src}");
    }
    let src = "fn f(x: f32[2]) -> f32[2] {\n\treturn x + idy;\n}";
    let out = render_all(&compile(src).unwrap_err(), "t.frugl", src);
    assert!(out.ends_with("| \t           ^^^\n"), "{out}");
    // The name of a library that the program gave to a value.
    compile("fn f(x: f32[2]) -> f32 { let F = tanh(x); return F.sum(); }").unwrap();
}

const TINY: &str = include_str!("../../../examples/tiny/tiny.frugl");

/// The errors of `body` in a function start with one that says to write
/// `write`, which compiles.
fn says(body: &str, write: &str) {
    let msg = &compile(&with_body(body)).unwrap_err()[0].message;
    assert!(msg.contains(&format!("write `{write}`")), "{body}: {msg}");
    compile(&with_body(write)).unwrap_or_else(|e| panic!("{write}: {}", e[0].message));
}

fn with_body(body: &str) -> String {
    format!(
        "const T = 3; fn f(x: f32[2, T], w: f32[T, T], b: f32[T], i: i32[2, T]) -> f32 {{ \
         let y = {body}; return sum(y as f32); }}"
    )
}

fn hints(body: &str, hint: &str) {
    let msg = &compile(&with_body(body)).unwrap_err()[0].message;
    assert!(msg.contains(hint), "{body}: {msg}");
}

/// A hint quotes the caller's own arguments, so the line can be copied.
#[test]
fn hints_say_what_to_write_for_this_call() {
    for (body, write) in [
        ("relu(x @ w)", "max(x @ w, 0.0)"),
        ("F.relu(x + 1.0)", "max(x + 1.0, 0.0)"),
        (
            "(x @ w).sigmoid()",
            "1.0 / (1.0 + exp(min(-(x @ w), 80.0)))",
        ),
        ("matmul(x + 1.0, w)", "(x + 1.0) @ w"),
        ("pow(x + b, 2)", "(x + b) ** 2"),
        ("square(x + b)", "(x + b) ** 2"),
        ("softplus(x)", "max(x, 0.0) + log(1.0 + exp(-abs(x)))"),
        ("maximum(x, b)", "max(x, b)"),
        ("maximum(x, 0)", "max(x, 0.0)"),
        ("clamp(x, 0, 1)", "min(max(x, 0.0), 1.0)"),
        ("x.clamp(min = 0)", "max(x, 0.0)"),
        ("clamp(x, max = 2.0)", "min(x, 2.0)"),
        ("clamp(x, min = None, max = 2.0)", "min(x, 2.0)"),
        ("f32(i)", "i as f32"),
        ("argmax(x, -1)", "topk(x, 1).indices"),
        ("(x + x).t()", "(x + x).T"),
        ("x.transpose(-2, -1)", "x.T"),
        ("x.view(3, 2)", "reshape(x, 3, 2)"),
        ("cat(x, x, 1)", "concat(x, x, axis = 1)"),
        (
            "x.reshape(2, 1, 3, 1).transpose(1, 2)",
            "x.reshape(2, 1, 3, 1).permute(0, 2, 1, 3)",
        ),
        (
            "x.reshape(2, 1, 3, 1).transpose(0, 2, 3, 1)",
            "x.reshape(2, 1, 3, 1).permute(0, 2, 3, 1)",
        ),
    ] {
        says(body, write);
    }
    // Nothing is made up when the call does not say enough.
    hints("relu()", "write `max(x, 0.0)`");
    hints("x.view(2, -1)", "write `reshape(x, ...)` with every size");
    hints("clamp(x)", "write `min(max(x, lo), hi)`");
    hints("x.detach()", "write `stop_gradient(x)`");
}

#[test]
fn hints_for_lists_ranges_and_dots() {
    for (body, write) in [
        (
            "cat([x, x * 2.0], dim = -1)",
            "concat(x, x * 2.0, axis = -1)",
        ),
        ("concat((x, x), 1)", "concat(x, x, axis = 1)"),
        ("cat([x, x])", "concat(x, x, axis = 0)"),
        ("stack([x, x], axis = 0)", "stack(x, x, axis = 0)"),
        ("stack([x, x])", "stack(x, x, axis = 0)"),
        ("arange(0, T)", "arange(T)"),
        ("arange(1, T)", "(arange(T - 1) + 1)"),
        ("linear(x, w, b)", "linear(x, w) + b"),
        ("shift(x, 1)", "shift(x, 1, axis = 1)"),
    ] {
        says(body, write);
    }
    hints("x[0, ...]", "write `:` for each axis to keep whole");
    hints(
        "x[..., 0:2]",
        "write `x[:, :, 0:2]` for 3 axes or `x[:, :, :, 0:2]` for 4",
    );
}

#[test]
fn hints_for_reserved_words_and_types() {
    hints("step + 1", "the number of the step is `batch.step`");
    let src = "optimizer SGD(lr: f32) { step(p, g, t) { p = p - lr * step * g; } }";
    fails(
        src,
        "step * g",
        "unknown name `step`, the number of the step is `batch.step`",
    );
    let src = "fn f(x: f32[2], l) -> f32[2] { return x; }";
    fails(
        src,
        "l)",
        "`l` needs a type, as in `l: f32[B, T, C]` for a tensor",
    );
}

#[test]
fn hints_for_first_values() {
    for (init, hint) in [
        ("full(1.0)", "write `ones`"),
        ("zeros_like(p)", "write `zeros`"),
        ("randn(0.1)", "write `normal(0.1)`"),
        ("constant(0.5)", "write `0.5`"),
        ("rand(4)", "write `uniform(0.1)`"),
        ("normal_(std = 0.1)", "write `normal(0.1)`"),
        // A shape, a mean and the deviation of 1 that PyTorch starts with.
        ("randn(32, 32)", "as in `normal(0.02)`"),
        ("nn.init.normal_(w, 0.02)", "as in `normal(0.02)`"),
        (
            "nn.init.normal_(w, mean = 0.0, std = 0.1)",
            "write `normal(0.1)`",
        ),
        // Another mean and a cut tail.
        (
            "nn.init.normal_(w, mean = 1.0, std = 0.1)",
            "as in `normal(0.02)`",
        ),
        ("trunc_normal(0.1)", "as in `normal(0.02)`"),
        ("torch.randn(Vp, C)", "as in `normal(0.02)`"),
        ("randn", "as in `normal(0.02)`"),
    ] {
        let src = TINY.replacen("= ones;", &format!("= {init};"), 1);
        let msg = &compile(&src).unwrap_err()[0].message;
        assert!(msg.contains(hint), "{init}: {msg}");
    }
}

#[test]
fn hints_for_eval() {
    let clause = "eval      every 50 on val batches 4;";
    assert!(TINY.contains(clause));
    for (eval, write) in [
        ("eval val every 10;", "eval every 10 on val batches 4;"),
        ("eval every 4;", "eval every 4 on val batches 4;"),
        ("eval 10;", "eval every 10 on val batches 4;"),
        (
            "eval every 5 steps on val batches 2;",
            "eval every 5 on val batches 2;",
        ),
        (
            "eval mean(model) every 5;",
            "eval every 5 on val batches 4;",
        ),
        // The writer's own constant, data and batches.
        ("eval every V on val;", "eval every V on val batches 4;"),
        (
            "eval every 50 on val batch 8;",
            "eval every 50 on val batches 8;",
        ),
    ] {
        let msg = &compile(&TINY.replace(clause, eval)).unwrap_err()[0].message;
        assert!(msg.contains(&format!("write `{write}`")), "{eval}: {msg}");
        compile(&TINY.replace(clause, write)).unwrap();
    }
}

/// The one line of the rendered errors that says how to repair `src`.
fn repaired_line(src: &str) -> Option<String> {
    let out = render_all(&compile(src).unwrap_err(), "t.frugl", src);
    let mut lines = out
        .lines()
        .filter_map(|l| l.strip_prefix("  = repaired line: "));
    let line = lines.next().map(String::from);
    assert_eq!(lines.next(), None, "{out}");
    line
}

#[test]
fn a_repaired_line_compiles() {
    for (value, want) in [
        ("torch.matmul(x, w).T.T", "(x @ w).T.T"),
        ("x + torch.matmul(x, w)", "x + (x @ w)"),
        ("torch.matmul(x, w)", "x @ w"),
        (
            "x * torch.sigmoid(x + x)",
            "x * (1.0 / (1.0 + exp(min(-(x + x), 80.0))))",
        ),
        (
            "where(x == relu(x), x, 0.0)",
            "where(x == max(x, 0.0), x, 0.0)",
        ),
        ("F.softmax(x, -1)", "softmax(x, -1)"),
        (
            "torch.cat([x, w], dim=0)[0:4]",
            "concat(x, w, axis = 0)[0:4]",
        ),
        (
            "x.reshape((2, 16)).reshape(4, 8)",
            "x.reshape(2, 16).reshape(4, 8)",
        ),
        (
            "x.reshape(2, 2, 8).transpose(0, 2, 1).reshape(4, 8)",
            "x.reshape(2, 2, 8).permute(0, 2, 1).reshape(4, 8)",
        ),
        ("x + arange(1, 9) as f32", "x + (arange(9 - 1) + 1) as f32"),
        ("linear(x, w, b) * 2.0", "(linear(x, w) + b) * 2.0"),
        ("x - x.mean(-1, keepdim=True)", "x - x.mean(-1, keep)"),
        ("x - max(x, -1, keep)", "x - max(x, axis = -1, keep)"),
        ("f32(x)", "x as f32"),
        ("2.0 * torch.square(x + x)", "2.0 * ((x + x) ** 2)"),
        ("F.softplus(x)", "max(x, 0.0) + log(1.0 + exp(-abs(x)))"),
        ("x * torch.sub(x, x + x)", "x * (x - (x + x))"),
        ("torch.div(x, x + x)", "x / (x + x)"),
        ("F.relu6(x)", "min(max(x, 0.0), 6.0)"),
        // PyTorch's are other functions under these names.
        ("F.gelu(x, approximate = \"tanh\")", "gelu(x)"),
        ("F.gelu(approximate = \"tanh\", input = x)", "gelu(x)"),
        ("F.cross_entropy(x, i)", "mean(cross_entropy(x, i))"),
        (
            "F.cross_entropy(target = i, input = x)",
            "mean(cross_entropy(x, i))",
        ),
        (
            "mean(F.cross_entropy(x, i))",
            "mean(mean(cross_entropy(x, i)))",
        ),
        // Flax's are the same as frugl's.
        ("nn.gelu(x)", "gelu(x)"),
        ("jax.nn.gelu(x)", "gelu(x)"),
        ("jax.nn.softmax(x)", "softmax(x)"),
        ("jax.nn.silu(x)", "silu(x)"),
        ("jax.numpy.matmul(x, w)", "x @ w"),
        (
            "x + F.leaky_relu(x @ w)",
            "x + where(x @ w > 0.0, x @ w, 0.01 * (x @ w))",
        ),
        (
            "F.elu(x)",
            "where(x > 0.0, x, exp(where(x > 0.0, 0.0, x)) - 1.0)",
        ),
        (
            "2.0 * F.mish(x)",
            "2.0 * (x * tanh(max(x, 0.0) + log(1.0 + exp(-abs(x)))))",
        ),
        ("1.0 - nn.swish(x)", "1.0 - silu(x)"),
        ("x + (x * x).detach()", "x + stop_gradient(x * x)"),
    ] {
        let line = |v: &str| format!("let y = {v};");
        let src = |l: &str| {
            let sig = "fn f(x: f32[4, 8], w: f32[8, 8], b: f32[8], i: i32[4]) -> f32[4, 8]";
            format!("{sig} {{\n  {l}\n  return x + y;\n}}\n")
        };
        assert_eq!(
            repaired_line(&src(&line(value))),
            Some(line(want)),
            "{value}"
        );
        if let Err(e) = compile(&src(&line(want))) {
            panic!("{}", render_all(&e, "t.frugl", &src(&line(want))));
        }
    }
    let init = TINY.replacen("= ones;", "= torch.full(1.0); // start", 1);
    assert!(repaired_line(&init).unwrap().ends_with("= ones; // start"));
}

#[test]
fn no_other_function_for_one_that_only_looks_near() {
    for name in ["selu", "celu", "logit", "expit"] {
        hints(&format!("{name}(x)"), &format!("write it as `fn {name}("));
    }
}

/// A function of PyTorch with the name of one of frugl's is not always the same.
#[test]
fn other_numbers_than_in_pytorch_are_named() {
    for call in ["F.gelu(x)", "torch.nn.functional.gelu(x)", "nn.GELU()(x)"] {
        hints(call, "differs from its default by up to 0.0005");
    }
    let long = ["x"; 40].join(" + ");
    hints(
        &format!("F.cross_entropy({long}, i)"),
        "there is no `F`, write `mean(cross_entropy(a, b))`",
    );
    hints(
        "F.softmax(x)",
        "there is no `F`, write `softmax(x, -1)` for the last axis, without `dim` PyTorch takes \
         the first of 3 axes",
    );
    // The program's own function is what the call means.
    let own = "fn gelu[..S](x: f32[..S]) -> f32[..S] { return x; }\n\
               fn f(x: f32[4]) -> f32[4] {\n  return F.gelu(x);\n}\n";
    assert_eq!(repaired_line(own).unwrap(), "return gelu(x);");
}

#[test]
fn no_repaired_line_for_a_choice_or_a_guess() {
    for value in [
        // Three or four axes, the pattern of a hint and more than one line.
        "x.transpose(1, 2)",
        "x[..., 0]",
        "x.pow()",
        "torch.matmul(x,\n x)",
        "shift(x, 1)",
        // An argument that the pattern leaves out or reads by its place.
        "softplus(x, beta = 2.0)",
        "F.log_softmax(x, dim = 0)",
        "torch.argmax(x, dim = 0) as f32",
        "x.to(torch.bfloat16)",
        "torch.einsum(\"ij,jk->ik\", x, x)",
        "torch.matmul(other = x.T, input = x)",
        "torch.pow(exponent = 2, input = x)",
        "torch.argmax(x) as f32",
        "torch.argmax(x, -1) as f32",
        // A tuple that is not a whole argument by place.
        "reshape(x, shape = (4, 4))",
        "reshape(x, (4,) + (4,))",
        "torch.einsum(\"ij->ji\", x)",
        "x * float(\"-inf\")",
        // Two calls of `dropout` drop different elements.
        "F.mish(dropout(x, 0.1))",
        "np.clip(x, 0, a_max = 1)",
        "torch.clamp(min = 0, input = x, max = 1)",
        // An axis or a count in the place of a size or a tensor.
        "torch.sort(x)",
        "torch.sort(x, 1)",
        "torch.argsort(x, -1)",
        "F.glu(x)",
        "F.glu(x, 1)",
        "torch.linspace(0.0, 1.0)",
        "torch.linspace(0.0, 1.0, 4)",
        "torch.linspace(0.0, 1.0, steps = 4)",
        "torch.outer(x, x)",
        // PyTorch reduces every axis and divides by n - 1.
        "torch.std(x)",
        "x.std(-1)",
        "x.var(dim = -1, keepdim = True)",
        "jax.nn.logsumexp(x)",
        "torch.logsumexp(x, 0)",
        "torch.logsumexp(x, dim = 0)",
        // PyTorch's default is the exact form and takes the first of 3 axes.
        "F.gelu(x)",
        "torch.nn.functional.gelu(x)",
        "F.gelu(x, approximate = \"none\")",
        "F.softmax(x)",
        // Another slope or `alpha`.
        "F.leaky_relu(x, 0.2)",
        "F.leaky_relu(x, negative_slope = 0.2)",
        "F.elu(x, 0.5)",
        "F.elu(x, alpha = 0.5)",
        "F.leaky_relu(dropout(x, 0.1))",
        // PyTorch rounds a half to the even number.
        "torch.round(x)",
        "torch.round(x, 2)",
        "torch.round(x, decimals = 2)",
        "torch.ceil(x)",
        // `alpha` scales the second one.
        "torch.add(x, x, alpha = 2)",
        "torch.sub(x, x, alpha = 2)",
        "torch.div(x, x, rounding_mode = \"floor\")",
        // The pattern has names that no argument stands for.
        "torch.lerp(x, x, 0.5)",
        "F.one_hot(x, 4)",
        "torch.gather(x, 1, x)",
        "torch.index_select(x, 0, x)",
        "F.mse_loss(x, x)",
        "F.mse_loss(x, x, reduction = \"sum\")",
        "F.l1_loss(x, x)",
        "F.binary_cross_entropy(x, x)",
        "F.binary_cross_entropy_with_logits(x, x)",
        "F.nll_loss(x, x)",
        "F.layer_norm(x, 4)",
        "F.scaled_dot_product_attention(x, x, x)",
        "torch.full_like(x, 2.0)",
        // A layer gets its settings first.
        "nn.Dropout(0.1)",
        "nn.Dropout(0.1)(x)",
        "nn.ReLU(True)",
        "nn.ReLU()(x)",
        "nn.GELU(\"tanh\")",
        "nn.Linear(4, 4)(x)",
    ] {
        let src = format!("fn f(x: f32[4, 4]) -> f32[4, 4] {{ return {value}; }}");
        assert_eq!(repaired_line(&src), None, "{value}");
    }
}

/// An argument that changes the result is in the hint too.
#[test]
fn a_hint_keeps_what_an_argument_does() {
    for (value, said) in [
        ("torch.add(x, x, alpha = 2)", "write `a + alpha * b`"),
        ("torch.sub(x, x, alpha = 2)", "write `a - alpha * b`"),
        (
            "torch.div(x, x, rounding_mode = \"floor\")",
            "write `a / b` and round it",
        ),
    ] {
        let src = format!("fn f(x: f32[4, 4]) -> f32[4, 4] {{ return {value}; }}");
        let e = render_all(&compile(&src).unwrap_err(), "t.frugl", &src);
        assert!(e.contains(said), "{e}");
    }
}

/// Each round of a loop is written out, so a loop without end would take all
/// memory.
#[test]
fn loops_have_a_most_of_rounds() {
    let program = |text: &str| {
        format!("fn f(x: f32[2]) -> f32[2] {{\n  var y = x;\n  {text}\n  return y;\n}}\n")
    };
    let rounds = "the loops of this program write out more than 262144 rounds, give them fewer \
                  rounds, as in `for l in 0..12`";
    for text in [
        "for l in 0..2000000000 { y = y + 1.0; }",
        "for l in 0..2000000000 { }",
        "for k in 0..1000 { for l in 0..1000 { } }",
    ] {
        fails(&program(text), "l in", rounds);
    }
    let body = "y = y + x; ".repeat(100);
    fails(
        &program(&format!("for l in 0..200000 {{ {body}}}")),
        "l in",
        "the loops of this program write out more than 1048576 operations",
    );
    compile(&program("for l in 0..1000 { y = y + 1.0; }")).unwrap();
}

/// One `-1` in `reshape` is the missing size. Two of them, a size below
/// `-1` and a size that does not divide the elements are errors.
#[test]
fn reshape_infers_one_minus_one() {
    for src in [
        "fn f(x: f32[2, 6]) -> f32[2, 3, 2] { return x.reshape(2, -1, 2); }",
        "fn f(x: f32[4, 6]) -> f32[8, 3] { return reshape(x, 8, -1); }",
        "fn f(x: f32[2, 6]) -> f32[12] { return reshape(x, -1); }",
        "fn f(x: f32[2, 6]) -> f32[2, 6] { return reshape(x, 2, -1); }",
        "const C = 1;\nfn f(x: f32[2, 6]) -> f32[2, 6] { return reshape(x, 2, -C); }",
    ] {
        compile(src).unwrap_or_else(|e| panic!("{}", render_all(&e, "t.frugl", src)));
    }
    fails(
        "fn f(x: f32[4, 6]) -> f32[4, 6] { return reshape(x, -1, -1); }",
        "-1); }",
        "`reshape` takes at most one -1",
    );
    fails(
        "fn f(x: f32[4, 6]) -> f32[4, 6] { return reshape(x, 5, -1); }",
        "-1); }",
        "cannot infer -1 in `reshape`: 24 is not a multiple of 5",
    );
    fails(
        "fn f(x: f32[4, 6]) -> f32[4, 6] { return reshape(x, 4, -2); }",
        "-2); }",
        "dimension `-2` is -2, must be at least 1",
    );
    fails(
        "const C = 8;\nfn f(x: f32[4, 6]) -> f32[4, 3] { return reshape(x, C, -1); }",
        "reshape(x, C, -1)",
        "`f` returns f32[8,3] but its signature says f32[4, 3], axis 0 is C = 8",
    );
    let src = "const C = 1;\nfn f(x: f32[4, 6]) -> f32[2, 11] { return reshape(x, 2, -C); }";
    let e = &compile(src).unwrap_err()[0];
    assert_eq!(
        e.message,
        "`f` returns f32[2,12] but its signature says f32[2, 11]"
    );
}

#[test]
fn default_arguments() {
    let scale = "fn scale(x: f32[2], s: f32 = 2.0) -> f32[2] { return x * s; }\n";
    compile(&format!(
        "{scale}fn f(x: f32[2]) -> f32[2] {{ return scale(x); }}"
    ))
    .unwrap();
    compile(&format!(
        "{scale}fn f(x: f32[2]) -> f32[2] {{ return scale(x, 3.0); }}"
    ))
    .unwrap();
    compile(&format!(
        "{scale}fn f(x: f32[2]) -> f32[2] {{ return x.scale(); }}"
    ))
    .unwrap();
    compile(
        "const K = 2.0;\n\
         fn scale(x: f32[2], s: f32 = K * 0.5) -> f32[2] { return x * s; }\n\
         fn f(x: f32[2]) -> f32[2] { return scale(x); }",
    )
    .unwrap();
    compile(
        "fn rows(x: f32[2], n: int = 1) -> f32[2] { return x[0:n+1]; }\n\
         fn f(x: f32[2]) -> f32[2] { return rows(x); }",
    )
    .unwrap();
    fails(
        &format!("{scale}fn f(x: f32[2]) -> f32[2] {{ return scale(); }}"),
        "scale()",
        "`scale` takes 1 to 2 arguments, got 0, write `scale(x, s)`",
    );
    fails(
        &format!("{scale}fn f(x: f32[2]) -> f32[2] {{ return scale(x, 1.0, 2.0); }}"),
        "scale(x, 1.0, 2.0)",
        "`scale` takes 1 to 2 arguments, got 3, write `scale(x, s)`",
    );
    fails(
        "fn f(x: f32[2], s: f32 = 1.0, t: f32) -> f32[2] { return x * s * t; }",
        "t: f32",
        "`t` has no default, but a parameter before it has one",
    );
    fails(
        &format!("{scale}fn f(x: f32[2]) -> f32[2] {{ return scale(s = 1.0); }}"),
        "scale(s",
        "`scale` is missing argument `x`, write `scale(x, s)`",
    );
    for (params, at, own) in [
        ("a: f32 = b, b: f32 = 1.0", "b, b", "`a` cannot use `b`"),
        ("a: f32 = a", "a) ->", "`a` cannot use `a`"),
        ("x: f32[2], a: f32 = sum(x)", "x))", "`a` cannot use `x`"),
        (
            "x: f32[2], a: f32 = one()",
            "one())",
            "`a` cannot use `one`",
        ),
    ] {
        fails(
            &format!("fn f({params}) -> f32 {{ return 1.0 * a; }}\nfn one() {{ return 1; }}"),
            at,
            &format!("the default of {own}, write a number or a constant of the program"),
        );
    }
    fails(
        "fn f[N](x: f32[N], n: int = N) -> f32[N] { return x * n; }",
        "N) ->",
        "the default of `n` cannot use `N`, write a number or a constant of the program",
    );
    fails(
        "fn f(x: f32[2], y: f32[2] = 1.0) -> f32[2] { return y; }",
        "f32[2] = 1.0",
        "`y` has a default, so its type must be `int` or a scalar such as `f32`",
    );
    fails(
        "fn f(x: f32[2], n: int = 1.5) -> f32[2] { return x * n; }",
        "1.5",
        "`n` is an `int`, so its default cannot be 1.5",
    );
    fails(
        "fn f(x: f32[2], n: i32 = 1.5) -> f32[2] { return x; }",
        "1.5",
        "the number 1.5 cannot be used as i32",
    );
    fails(
        "fn f(x: f32[2], s: f32 = sum(ones(2))) -> f32[2] { return x * s; }",
        "sum(",
        "expected a compile-time number, got f32[]",
    );
}
