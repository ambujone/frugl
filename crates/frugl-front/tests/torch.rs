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

/// A loop that never runs has no recorded values.
#[test]
fn a_loop_that_never_runs_is_written() {
    let text = written(&tiny_with(
        "fn side(x: f32[B, T, C], n: int) { return x / n; }",
        "  var y = m.wte[idx];\n  for l in 1..1 {\n    let n = C / 2 + l ** 2;\n    \
         let s = sqrt(C) / 2;\n    y = side(y @ m.fc_w[l].T @ m.fc_w[l], n) * s + arange(n + n);\n  }",
    ));
    for line in [
        "        for l in range(1, 1):\n",
        "            n = C // 2 + l ** 2\n",
        "            s = math.sqrt(C) / 2\n",
        "side(y @ self.fc_w[l].mT @ self.fc_w[l], n) * s\n",
    ] {
        assert!(text.contains(line), "{line}{text}");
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
        "Python takes at most 20 loops in each other, move this one to a function"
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

/// frugl checks only the names in a loop that never runs.
#[test]
fn a_mistake_in_a_loop_that_never_runs_names_its_place() {
    for (wrong, message) in [
        ("sqrt()", "`sqrt` takes 1 argument, got 0"),
        ("max()", "`max` takes at least 1 argument, got 0"),
        ("where(y > 0.0)", "`where` takes 3 arguments, got 1"),
        ("reshape()", "`reshape` takes at least 1 argument, got 0"),
        ("dropout(y)", "`dropout` takes 2 arguments, got 1"),
        ("tokens(\"x\")", "`tokens` cannot be called in a function"),
        ("side(y)", "`side` takes 2 arguments, got 1"),
        ("side(y, m)", "`n` of `side` has the type `int`"),
        ("sum(y, 1, dim = 2)", "`sum` has no argument named `dim`"),
        ("sum(3)", "`sum` needs a tensor, got a number"),
        ("3.T", "this needs a tensor, got a number"),
        ("m.nosuch", "model `GPT2` has no param `nosuch`"),
        ("y.nosuch", "a tensor has no `.nosuch`, only `.T`"),
        ("m + 1.0", "this needs a tensor, got a model"),
        ("\"str\"", "a string can only name a file"),
    ] {
        // The place is the whole call.
        let src = tiny_with(
            "fn side(x: f32[B, T, C], n: int) { return x / n; }",
            &format!("  var y = m.wte[idx];\n  for l in 0..0 {{ let bad = {wrong}; }}"),
        );
        let errors = frugl_front::torch(&src, "tiny.frugl").err().expect(wrong);
        let at = errors[0].span;
        assert_eq!(errors[0].message, message, "{wrong}");
        assert!(
            wrong.contains(&src[at.lo as usize..at.hi as usize]),
            "{wrong}"
        );
    }
    let src = tiny_with("", "  for l in 0..0 { C = 3; }");
    let errors = frugl_front::torch(&src, "tiny.frugl").err().unwrap();
    assert_eq!(
        errors[0].message,
        "`C` is a constant, write `var C = ...;` to change it"
    );
    // Nor does it follow the calls there.
    let twice = "fn again(x: f32) { for l in 0..0 { let y = again(x); } return x; }";
    written(&tiny_with(twice, "  for l in 0..0 { let y = again(0.5); }"));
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
fn a_number_without_an_end_is_written() {
    let text = written(&tiny_with("", "  let y = min(m.wte[idx], 1e999);"));
    assert!(text.contains("minimum(self.wte[idx], math.inf)"), "{text}");
    assert!(text.contains("import math\n"), "{text}");
}
