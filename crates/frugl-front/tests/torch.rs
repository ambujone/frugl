//! `frugl export --torch`: the text of `model.py`. `to_torch.rs` of
//! `frugl-train` runs it in PyTorch.

use std::path::Path;

/// Checks that the program `src` is written as the golden file. Set
/// `FRUGL_BLESS=1` to rewrite that.
fn golden(src: &str, golden: &str) {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let text = std::fs::read_to_string(root.join(src)).unwrap();
    let file = src.rsplit('/').next().unwrap();
    let written = frugl_front::torch(&text, file).unwrap().text;
    let path = root.join("tests/golden").join(golden);
    if std::env::var_os("FRUGL_BLESS").is_some() {
        std::fs::write(&path, &written).unwrap();
    }
    let want = std::fs::read_to_string(&path).unwrap();
    assert_eq!(written, want, "{golden} differs, rerun with FRUGL_BLESS=1");
}

#[test]
fn writes_the_tiny_example() {
    golden("../../examples/tiny/tiny.frugl", "tiny.py");
}

#[test]
fn writes_every_builtin() {
    golden("tests/golden/every.frugl", "every.py");
}

#[test]
fn says_which_params_have_another_name() {
    let src = include_str!("golden/every.frugl");
    let mut renamed = frugl_front::torch(src, "every.frugl").unwrap().renamed;
    renamed.sort();
    let pair = |a: &str, b: &str| (a.to_string(), b.to_string());
    assert!(renamed.contains(&pair("class", "class_")), "{renamed:?}");
    assert!(renamed.iter().all(|(a, b)| a != b), "{renamed:?}");
}

/// Several axes of `sum` and `mean` become a tuple of dims in PyTorch.
#[test]
fn writes_sum_and_mean_of_several_axes() {
    let src = tiny_with(
        "",
        "  let s = sum(m.wpe, 1, 0);\n  let t = mean(m.wpe, 0, 1, keep);\n",
    );
    let text = written(&src);
    assert!(text.contains(".sum((1, 0))"), "{text}");
    assert!(text.contains(".mean((0, 1), keepdim=True)"), "{text}");
}

/// The mean of a loss on `lines` counts the answers alone. PyTorch does not
/// know that, so the file has to say it.
#[test]
fn a_mean_over_lines_counts_the_answers() {
    let src = include_str!("../../../examples/questions/questions.frugl");
    let text = frugl_front::torch(src, "questions.frugl").unwrap().text;
    assert!(text.contains("def loss(self, idx, tgt, mask):"), "{text}");
    assert!(
        text.contains("return (each * mask).sum() / mask.sum()"),
        "{text}"
    );
}

#[test]
fn an_error_of_the_program_names_its_place() {
    let src = include_str!("../../../examples/tiny/tiny.frugl").replace("batch.tgt", "batch.tg");
    let errors = frugl_front::torch(&src, "tiny.frugl").err().unwrap();
    let at = errors[0].span.lo as usize;
    assert!(src[at..].starts_with("batch.tg") || src[at..].starts_with("tg"));
}

/// The tiny program with `items` before its `forward` and `body` at the start
/// of that.
fn tiny_with(items: &str, body: &str) -> String {
    let src = include_str!("../../../examples/tiny/tiny.frugl");
    let start = "fn forward(m: GPT2, idx: i32[B, T]) -> f32[B, T, Vp] {\n";
    assert!(src.contains(start));
    src.replace(start, &format!("{items}\n{start}{body}\n"))
}

fn written(src: &str) -> String {
    let torch = frugl_front::torch(src, "tiny.frugl");
    torch
        .unwrap_or_else(|e| panic!("{}", frugl_front::render_all(&e, "tiny.frugl", src)))
        .text
}

/// Text of a stranger's program cannot become code: the file has the same
/// statements with any comment and any file name.
#[test]
fn a_comment_or_a_file_name_is_never_code() {
    // What ends a line in Python, in `str.splitlines` or in an editor.
    let ends = "\r \x0b \x0c \x1c \x1d \x1e \0 \u{85} \u{2028} \u{2029} \u{202e} \r\r";
    let src = include_str!("golden/every.frugl");
    let commented = |text: &str| -> String {
        let lines = src.lines().map(|l| match l.contains("//") {
            true => format!("{l} {text}\n"),
            false => format!("{l} // {text}\n// {text}\n"),
        });
        lines.collect()
    };
    let code = |text: &str| -> Vec<String> {
        let code = text.lines().filter(|l| !l.trim_start().starts_with('#'));
        code.map(|l| l.split("  # ").next().unwrap().to_string())
            .collect()
    };
    let calm = frugl_front::torch(&commented("x"), "every.frugl").unwrap();
    for end in ends.split(' ') {
        let bad = format!("{end}print('INJECTED'){end}\"\"\"{end}");
        let file = format!("{bad}\n\"\"\"\nprint(1)\n\\\"\"\"\\");
        let wild = frugl_front::torch(&commented(&bad), &file).unwrap().text;
        assert!(wild.contains("INJECTED"));
        let known =
            |c: char| c == '\n' || !c.is_control() && !"\u{2028}\u{2029}\u{202e}".contains(c);
        assert!(wild.chars().all(known), "{end:?}");
        // The first line has the name of the file and no quote that ends it.
        let (first, rest) = wild.split_once('\n').unwrap();
        let name = first.strip_prefix("\"\"\"The model of ").unwrap();
        let name = name
            .strip_suffix(", written by `frugl export --torch`.")
            .unwrap();
        let bare = name.replace("\\\\", "").replace("\\\"", "");
        assert!(!bare.contains(['"', '\\']), "{name}");
        let (_, want) = calm.text.split_once('\n').unwrap();
        assert_eq!(code(rest), code(want), "{end:?}");
    }
}

/// frugl does not look into a block that it never builds, so nobody knows the
/// types there. Such a block says so when a batch of another size gets to it.
#[test]
fn a_block_that_never_runs_raises() {
    let src = tiny_with(
        "",
        "  var y = m.wte[idx];\n  for l in 1..1 {\n    y = sqrt(m);\n  }\n  \
         if T > 2 {\n    y = y * 2.0;\n  } else if T > 1 { y = y / 3; } else { y = tokens(1); }",
    );
    let text = written(&src);
    let line = |what: &str| src[..src.find(what).unwrap()].matches('\n').count() + 1;
    let raise = |at| {
        format!(
            "            raise NotImplementedError(\"frugl never runs the block at line {at} of the program\")\n"
        )
    };
    let lines = [
        "        for l in range(1, 1):\n",
        &raise(line("for l in 1..1")),
        "        if T > 2:\n            y = y * 2.0  # [B, T, C]\n        else:\n",
        &raise(line("} else if T > 1")),
    ];
    assert!(text.contains(&lines.concat()), "{text}");
}

/// The type of what frugl never read is unknown.
#[test]
fn what_frugl_cannot_tell_is_an_error() {
    let unread = "frugl never reads this side of `and`, so PyTorch cannot get it, leave it out";
    let mixed = "this is a number in one call or turn and a tensor in another, \
                 PyTorch needs one of them";
    for (body, at, message) in [
        ("if T < 0 and C / T == 1 { }", "C / T == 1", unread),
        ("if T < 0 and tokens(\"x\") { }", "tokens(\"x\")", unread),
        (
            "var y = 0.0; for l in 0..2 { let z = exp(y); y = y + sum(m.wte) + z; }",
            "y); y",
            mixed,
        ),
    ] {
        let src = tiny_with("", body);
        let errors = frugl_front::torch(&src, "tiny.frugl").err().expect(body);
        assert_eq!(errors[0].message, message, "{body}");
        assert!(src[errors[0].span.lo as usize..].starts_with(at), "{body}");
    }
    let text = written(&tiny_with("", "if T < 0 and not (T % C > 1) { }"));
    assert!(text.contains("if T < 0 and not T % C > 1:\n"), "{text}");
}

/// frugl looks n-gram embeddings up in the model's file.
#[test]
fn n_gram_embeddings_are_an_error() {
    let src = "
const B = 2;  const T = 8;  const P = 4;
model M { param w: f32[16, P] = normal(0.1); }
fn forward(m: M, idx: i32[B, T], x: f32[B, T, P]) -> f32[B, T, 16] {
  return (m.w[idx] + x) @ m.w.T;
}
optimizer SGD(lr: f32) { step(p, g, t) { p = p - lr * g; } }
train run {
  model M;
  data d = tokens(\"d.bin\", B, T, grams = P, eos = 0);
  loss mean(cross_entropy(forward(model, batch.idx, batch.grams), batch.tgt));
  optimizer SGD(lr = 0.1);
}
";
    let errors = frugl_front::torch(src, "grams.frugl").err().unwrap();
    let at = &src[errors[0].span.lo as usize..];
    assert!(at.starts_with("batch.grams)"), "{at}");
    assert!(
        errors[0].message.contains("cannot get `batch.grams`"),
        "{errors:?}"
    );
}

/// The loss gets the columns that it reads, under names that Python takes.
#[test]
fn a_loss_takes_the_columns_of_the_batch() {
    let src = include_str!("../../../examples/wine/wine.frugl")
        .replace(
            "batch     x: f32[B, F], y",
            "batch     self: f32[B, F], unused: i32[B], y",
        )
        .replace("batch.x", "batch.self");
    let text = written(&src);
    for line in [
        "    loss = model.loss(self_, y)\n",
        "    def loss(self, self_, y):\n        # self_: f32[B, F], y: f32[B]\n",
        "        B = x.shape[0]\n",
        "        return ((self(self_) - y) ** 2).mean()\n",
    ] {
        assert!(text.contains(line), "{line}{text}");
    }
    assert!(!text.contains("\nB ="), "{text}");
}

/// Whether all of the first values are integers says nothing about later ones.
#[test]
fn a_number_that_gets_a_fraction_late_is_divided_as_one() {
    let text = written(&tiny_with(
        "",
        "for l in 0..20 { let a = 4 * 2 ** (17 - l) / 2; }",
    ));
    assert!(text.contains("a = 4 * 2 ** (17 - l) / 2\n"), "{text}");
}

#[test]
fn what_is_too_long_for_python_is_an_error() {
    let deep = format!("let y = {}1.0{};", "sin(".repeat(250), ")".repeat(250));
    let long = format!("let y = 1.0{};", " + 1.0".repeat(1500));
    let also = format!("if 1 < 2{} {{ }}", " + 1".repeat(1500));
    for body in [deep, long, also] {
        let src = tiny_with("", &body);
        let error = &frugl_front::torch(&src, "tiny.frugl").err().unwrap()[0];
        assert_eq!(
            error.message,
            "this is too long for Python, split it with `let`"
        );
        assert!(src[error.span.lo as usize..].starts_with(&body[..5]));
    }
}

/// A function that has no shape with the size of the batch gets it.
#[test]
fn a_constant_of_the_batch_is_computed_from_its_shape() {
    let text = written(&tiny_with(
        "const BT = B * T;\nfn all() -> f32 { return 1.0 * BT; }",
        "  let y = reshape(m.wte[idx], BT, C) / all();",
    ));
    for line in [
        "\ndef all(B, T):\n",
        "        B, T = idx.shape\n        BT = B * T\n",
        "reshape(BT, C) / all(B, T)",
    ] {
        assert!(text.contains(line), "{line}{text}");
    }
    assert!(!text.contains("\nBT ="), "{text}");
}

#[test]
fn a_parameter_hides_only_the_constant_of_its_name() {
    let text = written(&tiny_with(
        "const lambda = 0.5;\nfn half[..N](lambda_: f32[..N]) -> f32[..N] { return lambda_ * lambda; }\n\
         fn own[..N](lambda: f32[..N]) -> f32[..N] { return lambda * 2.0; }",
        "  let y = own(half(m.wte[idx]));",
    ));
    assert!(text.contains("    return lambda__ * lambda_\n"), "{text}");
    assert!(text.contains("def own(lambda_):"), "{text}");
}

#[test]
fn pools_are_those_of_pytorch() {
    let text = written(&tiny_with(
        "",
        "  let i = reshape(m.wte[idx], B, 1, T, C);\n  let y = max_pool2d(i, 3, stride = 1, padding = 1);\n  \
         let z = avg_pool2d(i, 2);",
    ));
    for line in [
        "y = nn.functional.max_pool2d(i, kernel_size=3, stride=1, padding=1)",
        "z = nn.functional.avg_pool2d(i, kernel_size=2)",
    ] {
        assert!(text.contains(line), "{line}: {text}");
    }
}

/// Python stops at 20 loops in each other.
#[test]
fn too_many_loops_are_an_error() {
    let loops = |n: usize| {
        let open: String = (0..n).map(|l| format!("for l{l} in 0..1 {{\n")).collect();
        let body = format!("var y = 0.0;\n{open}y = y + 1.0;\n{}", "}\n".repeat(n));
        tiny_with("", &body)
    };
    let text = written(&loops(20));
    assert!(text.contains("for l19 in range("), "{text}");
    let src = loops(26);
    let errors = frugl_front::torch(&src, "tiny.frugl").err().unwrap();
    assert!(src[errors[0].span.lo as usize..].starts_with("for l20 "));
    assert_eq!(
        errors[0].message,
        "Python takes at most 20 loops in each other, move this block to a function"
    );
}

/// A shape variable or an `int` parameter can have the name of a constant
/// that others are computed from.
#[test]
fn a_constant_does_not_change_with_a_parameter_of_a_name_that_it_reads() {
    let text = written(&tiny_with(
        "const BT = B * T;  const S = 3;  const ST = S * T;\n\
         fn scaled[T](x: f32[T, C]) -> f32[T, C] { return x / BT * T; }\n\
         fn spread(x: f32[C], T: int) -> f32[C] { return x / BT * T; }\n\
         fn times(x: f32[C], S: int) -> f32[C] { return x / ST * S; }",
        "  let y = scaled(m.wte[0:5]);\n  let z = spread(m.wte[0], 5) + times(m.wte[1], 7);\n  \
         for T in 0..2 { let u = spread(z, T); }",
    ));
    for line in [
        "def scaled(x, B, T_):\n",
        "    T = x.shape[0]\n    BT = B * T_\n    return x / BT * T\n",
        "def spread(x, T, B, T_):\n",
        "    BT = B * T_\n    return x / BT * T\n",
        "def times(x, S_, T):\n",
        "    ST = S * T\n    return x / ST * S_\n",
        "        y = scaled(self.wte[0:5], B, T)",
        "        for T_ in range(2):\n            u = spread(z, T_, B, T)",
    ] {
        assert!(text.contains(line), "{line}{text}");
    }
}

/// Two models of a program can have params of the same name.
#[test]
fn two_models_keep_their_params_apart() {
    let src = tiny_with(
        "model Other { param class: f32[T, C] = ones; param wte: f32[C] = ones; param wpe: f32[T, C] = ones; }\n\
         fn other(m: Other) -> f32[T, C] { return m.class * m.wte + m.wpe; }",
        "",
    );
    let text = written(&src);
    let line = "        return self.class_[:T] * self.wte + self.wpe[:T]\n";
    assert!(text.contains(line), "{text}");
    assert!(text.contains("self.wte[idx] + self.wpe[0:T]"), "{text}");
    for _ in 0..20 {
        assert_eq!(written(&src), text);
    }
}

#[test]
fn softmax_keeps_the_axis_it_was_given() {
    let text = written(&tiny_with(
        "fn along(x: f32[B, T, C]) -> f32[B, T, C] { return softmax(x, 1); }\n",
        "  let y = along(m.wte[idx]);",
    ));
    assert!(text.contains("torch.softmax(x, 1)"), "{text}");
    let last = written(&tiny_with("", "  let y = softmax(m.wte[idx]);"));
    assert!(last.contains("torch.softmax(self.wte[idx], -1)"), "{last}");
}

#[test]
fn a_number_without_an_end_is_written() {
    let text = written(&tiny_with("", "  let y = min(m.wte[idx], 1e999);"));
    assert!(text.contains("minimum(self.wte[idx], math.inf)"), "{text}");
    assert!(text.contains("import math\n"), "{text}");
    // `math.log(0.0)` stops Python.
    let text = written(&tiny_with(
        "",
        "  let y = max(m.wte[idx], log(0.0)) * -log(0);",
    ));
    let line = "maximum(self.wte[idx], -math.inf) * --math.inf";
    assert!(text.contains(line), "{text}");
}

/// Python has an exception where frugl computes an infinity or NaN.
#[test]
fn a_number_that_python_refuses_is_written_as_its_value() {
    let consts = "const A = 1.0 / 0.0;\nconst B1 = -1.0 / 0.0;\nconst D = exp(1000.0);\n\
                  const E = 2.0 ** 5000.0;\nconst F = sqrt(-1.0);\nconst G = recip(0);\n\
                  const J = 1.0 / 4.0;";
    let body = "  let y = m.wte[idx] * A * B1 * D * E * F * G * J * (0.0 / 0.0);";
    let text = written(&tiny_with(consts, body));
    for line in [
        "A = math.inf",
        "B1 = -math.inf",
        "D = math.inf",
        "E = math.inf",
        "F = math.nan",
        "G = math.inf",
        "J = 1.0 / 4.0",
        "* J * math.nan",
    ] {
        assert!(text.contains(line), "{line}: {text}");
    }
}

/// Named arguments of a call become positional arguments in parameter order.
#[test]
fn named_arguments_keep_the_parameter_order() {
    let mix = "fn mix(x: f32[B, T, C], w: f32[C]) -> f32[B, T, C] { return x * w; }\n";
    let start = "  var x = m.wte[idx] + m.wpe[0:T];                     // gather + broadcast\n";
    let named_src = tiny_with(mix, "").replace(
        start,
        &format!("{start}  x = x + mix(w = m.ln1_b[0], x = m.wte[idx]) * 0.0;\n"),
    );
    let named = written(&named_src);
    assert!(
        named.contains("mix(self.wte[idx], self.ln1_b[0])"),
        "{named}"
    );
    let method_src = tiny_with(mix, "").replace(
        start,
        &format!("{start}  x = x + m.wte[idx].mix(w = m.ln1_b[0]) * 0.0;\n"),
    );
    let method = written(&method_src);
    assert!(
        method.contains("mix(self.wte[idx], self.ln1_b[0])"),
        "{method}"
    );
}

/// A condition on numbers can stand next to a tensor or alone in a `where`.
#[test]
fn conditions_of_tensors_are_joined_with_operators() {
    let text = written(&tiny_with(
        "",
        "  var y = m.wte[idx];\n  for l in 0..L {\n    \
         y = where(l > 0 and y > 0.0, y, 0.0);\n    \
         y = where(not (y > 0.0 or y < 2.0) and l < 1, y, 1.0);\n    \
         y = where(true and l < 1 or y > 3.0, y, 2.0);\n    \
         y = where(l > 0, y, 3.0);\n    \
         y = where(l > 5 and y > 0.0, y, 4.0);\n    \
         y = where(l < 1 and y > m.wte[l] and y < 5.0, y, 5.0);\n  }",
    ));
    for line in [
        "torch.where(torch.as_tensor(l > 0 and y > 0.0), y, 0.0)",
        "torch.where(~((y > 0.0) | (y < 2.0)) & (l < 1), y, 1.0)",
        "torch.where(torch.as_tensor(True and l < 1 or y > 3.0), y, 2.0)",
        "torch.where(torch.as_tensor(l > 0), y, 3.0)",
        "torch.where(torch.as_tensor(l > 5 and y > 0.0), y, 4.0)",
        "l < 1 and ((y > self.wte[l]) & (y < 5.0))",
    ] {
        assert!(text.contains(line), "{line}: {text}");
    }
}

/// A default means what it says at the function, also where the caller has
/// another value of that name.
#[test]
fn a_default_reads_the_constants_of_the_program() {
    let items = "const K = 0.5;\n\
         fn moved(x: f32[B, T, C], by: f32 = K, n: int = T, s: f32 = 2) -> f32[B, T, C] { return x * by * s + n; }\n\
         fn own(y: f32[B, T, C], K: f32) -> f32[B, T, C] { return moved(y) * K + moved(y, s = K); }";
    let text = written(&tiny_with(items, "  let y = own(m.wte[idx], 3.0);"));
    for line in [
        "\nK = 0.5\n",
        "def moved(x, by, n, s):\n",
        "def own(y, K_):\n",
        "    T = y.shape[1]\n",
        "moved(y, torch.tensor(K), T, torch.tensor(2.0)) * K_",
        "moved(y, torch.tensor(K), T, K_)",
        "own(self.wte[idx], torch.tensor(3.0))",
    ] {
        assert!(text.contains(line), "{line}: {text}");
    }
}
