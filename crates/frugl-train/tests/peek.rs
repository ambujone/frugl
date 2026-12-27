//! What [`peek`] says of small programs, right and broken ones.

use frugl_train::{peek, peek_proof};

const B: usize = 3;
const T: usize = 6;
const V: usize = 11;

/// A program whose `forward` ends with `body`, which makes `y: f32[B, T, C]`
/// from the embeddings `x` and their queries, keys and values.
fn program(body: &str, loss: &str) -> String {
    format!(
        "const B = {B}; const T = {T}; const V = {V}; const C = 8; const H = 2; const D = C / H;
model M {{
  param wte: f32[V, C] = normal(0.5);
  param wpe: f32[T, C] = normal(0.5);
  param q_w: f32[C, C] = normal(0.5);
  param k_w: f32[C, C] = normal(0.5);
  param v_w: f32[C, C] = zeros;
  param o_w: f32[C, C] = normal(0.5);
  param mix: f32[T, T] = normal(0.5);
  param head: f32[V, C] = zeros;
}}
fn tril() -> f32[T, T] {{
  let i = arange(T);
  return (reshape(i, T, 1) >= reshape(i, 1, T)) as f32;
}}
fn heads(x: f32[B, T, C]) -> f32[B, H, T, D] {{ return x.reshape(B, T, H, D).permute(0, 2, 1, 3); }}
fn whole(x: f32[B, H, T, D]) -> f32[B, T, C] {{ return x.permute(0, 2, 1, 3).reshape(B, T, C); }}
fn turn(x: f32[B, H, T, D]) -> f32[B, H, T, D] {{
  let angle = reshape(arange(T), T, 1) * exp(arange(D / 2) * -1.0);
  let lo = x[:, :, :, :D / 2] * cos(angle) - x[:, :, :, D / 2:] * sin(angle);
  let hi = x[:, :, :, D / 2:] * cos(angle) + x[:, :, :, :D / 2] * sin(angle);
  return concat(lo, hi, axis = -1);
}}
fn norm(x: f32[B, T, C]) -> f32[B, T, C] {{
  let x = x - mean(x, -1, keep);
  return x * rsqrt(mean(x * x, -1, keep) + 1e-5);
}}
fn attend(m: M, x: f32[B, T, C]) -> f32[B, T, C] {{
  let s = heads(x @ m.q_w.T) @ heads(x @ m.k_w.T).T;
  return whole(softmax(causal_mask(s), -1) @ heads(x @ m.v_w.T));
}}
fn open(m: M, x: f32[B, T, C]) -> f32[B, T, C] {{
  let s = heads(x @ m.q_w.T) @ heads(x @ m.k_w.T).T;
  return whole(softmax(s, -1) @ heads(x @ m.v_w.T));
}}
fn forward(m: M, idx: i32[B, T]) -> f32[B, T, V] {{
  let x = m.wte[idx] + m.wpe;
  let q = heads(x @ m.q_w.T);
  let k = heads(x @ m.k_w.T);
  let v = heads(x @ m.v_w.T);
  let s = q @ k.T * (1.0 / sqrt(D));
  {body}
  return norm(y) @ m.head.T;
}}
optimizer SGD(lr: f32) {{ step(p, g, t) {{ p = p - lr * g; }} }}
train t {{
  model M;
  data train = tokens(\"a.txt\", B, T);
  loss {loss};
  optimizer SGD(lr = 0.1);
  steps 1;
}}
"
    )
}

const LOSS: &str = "cross_entropy(forward(model, batch.idx), batch.tgt)";

/// The name, the body and the code that the warning points at, if the model
/// sees what it has to guess.
const CASES: &[(&str, &str, Option<&str>)] = &[
    ("masked", "let y = x + attend(m, x);", None),
    ("no attention", "let y = x;", None),
    (
        "no mask",
        "let y = x + whole(softmax(s, -1) @ v);",
        Some("softmax(s, -1)"),
    ),
    (
        "no mask, no residual",
        "let y = whole(softmax(s, -1) @ v);",
        Some("softmax(s, -1)"),
    ),
    (
        "second layer without mask",
        "let h = x + attend(m, norm(x)); let y = h + whole(softmax(heads(h) @ heads(h).T, -1) @ heads(h));",
        Some("softmax(heads(h) @ heads(h).T, -1)"),
    ),
    (
        "first layer without mask",
        "let h = x + whole(softmax(s, -1) @ v); let y = h + attend(m, norm(h));",
        Some("softmax(s, -1)"),
    ),
    (
        "mask after the softmax",
        "let y = x + whole(softmax(s, -1) * tril() @ v);",
        Some("softmax(s, -1)"),
    ),
    (
        "mask after the softmax, then a new sum",
        "let a = softmax(s, -1) * tril(); let y = x + whole(a / sum(a, -1, keep) @ v);",
        None,
    ),
    (
        "mask after a softmax by hand, then a new sum",
        "let e = exp(s - max(s, axis = -1, keep)); let a = e / sum(e, -1, keep) * tril();
         let y = x + whole(a / sum(a, -1, keep) @ v);",
        None,
    ),
    (
        "softmax by hand without mask",
        "let e = exp(s); let y = x + whole(e / sum(e, -1, keep) @ v);",
        Some(LOSS),
    ),
    (
        "rotary positions",
        "let y = x + whole(softmax(causal_mask(turn(q) @ turn(k).T), -1) @ v);",
        None,
    ),
    (
        "rotary positions, mask added",
        "let y = x + whole(softmax(turn(q) @ turn(k).T + (1.0 - tril()) * -1e9, -1) @ v);",
        None,
    ),
    (
        "rotary positions, no mask",
        "let y = x + whole(softmax(turn(q) @ turn(k).T, -1) @ v);",
        Some("softmax(turn(q) @ turn(k).T, -1)"),
    ),
    (
        "mask by where",
        "let y = x + whole(softmax(where(tril() == 1.0, s, -1e9), -1) @ v);",
        None,
    ),
    (
        "mask by where the wrong way",
        "let y = x + whole(softmax(where(tril() == 1.0, -1e9, s), -1) @ v);",
        Some("softmax(where(tril() == 1.0, -1e9, s), -1)"),
    ),
    (
        "mask added",
        "let y = x + whole(softmax(s + (1.0 - tril()) * -1e9, -1) @ v);",
        None,
    ),
    (
        "mask added, -100",
        "let y = x + whole(softmax(s + (1.0 - tril()) * -100.0, -1) @ v);",
        None,
    ),
    (
        "mask by log",
        "let y = x + whole(softmax(s + log(tril()), -1) @ v);",
        None,
    ),
    (
        "mask on the transposed scores",
        "let y = x + whole(softmax(causal_mask(s).T, -1) @ v);",
        Some("softmax(causal_mask(s).T, -1)"),
    ),
    (
        "mask on the heads",
        "let s = q.permute(0, 2, 1, 3) @ k.permute(0, 2, 3, 1);
         let h = softmax(causal_mask(s), -1) @ v.permute(0, 2, 1, 3);
         let y = x + reshape(h, B, T, C);",
        None,
    ),
    (
        "window",
        "let y = x + whole(softmax(causal_mask(s, window = 3), -1) @ v);",
        None,
    ),
    (
        "mean over places",
        "let y = x + mean(x, 1, keep);",
        Some(LOSS),
    ),
    ("mean over all", "let y = x - mean(x);", None),
    (
        "sum over places",
        "let y = x * tanh(sum(x, 1, keep));",
        Some(LOSS),
    ),
    (
        "max over places",
        "let y = x + max(x, axis = 1, keep);",
        Some(LOSS),
    ),
    (
        "norm over places",
        "let y = x * rsqrt(mean(x * x, 1, keep) + 1e-5);",
        Some(LOSS),
    ),
    (
        "running mean",
        "let y = x + softmax(causal_mask(0.0 * s), -1)[:, 0] @ x;",
        None,
    ),
    ("running sum", "let y = x + tril() @ x;", None),
    (
        "running sum from the end",
        "let y = x + tril().T @ x;",
        Some(LOSS),
    ),
    ("free mix of places", "let y = x + m.mix @ x;", Some(LOSS)),
    (
        "masked mix of places",
        "let y = x + (m.mix * tril()) @ x;",
        None,
    ),
    ("shift", "let y = x + shift(x, 1, axis = 1);", None),
    (
        "shift the other way",
        "let y = concat(x[:, 1:], x[:, :1], axis = 1);",
        Some(LOSS),
    ),
    (
        "convolution",
        "let y = x + shift(x, 1, axis = 1) @ m.q_w.T + shift(x, 2, axis = 1) @ m.k_w.T;",
        None,
    ),
    (
        "reversed",
        "let i = (5.0 - arange(T)) as i32;
         let y = x + x.permute(1, 0, 2)[i].permute(1, 0, 2);",
        Some(LOSS),
    ),
    (
        "decay",
        "let y = x + decay_mul(x, x, x, 0.0 * x[:, :, 0] - 0.1);",
        None,
    ),
    (
        "decay after a leak",
        "let h = x + mean(x, 1, keep); let y = decay_mul(h, h, h, 0.0 * x[:, :, 0] - 0.1);",
        Some(LOSS),
    ),
    (
        "flat batch",
        "let h = reshape(x, B*T, C) @ m.o_w.T; let y = x + attend(m, reshape(h, B, T, C));",
        None,
    ),
    (
        "flat batch, no mask",
        "let h = reshape(x, B*T, C) @ m.o_w.T; let y = x + open(m, reshape(h, B, T, C));",
        Some("softmax(s, -1)"),
    ),
    ("mean over the batch", "let y = x - mean(x, 0, keep);", None),
    (
        "the next row",
        "let y = concat(x[1:], x[:1], axis = 0) @ m.o_w.T;",
        None,
    ),
    (
        "all tokens less the later ones",
        "let y = x + tanh(sum(x, 1, keep) - (1.0 - tril()) @ x);",
        None,
    ),
    (
        "all tokens less the later ones, added and twice",
        "let h = x + sum(x, 1, keep) + -1.0 * (1.0 - tril()) @ x;
         let y = h + sum(h, 1, keep) + -1.0 * (1.0 - tril()) @ h;",
        None,
    ),
    (
        "a factor for each place from all tokens",
        "let y = x * tanh(sum(mean(x, -1, keep), 1, keep));",
        Some(LOSS),
    ),
    (
        "differences of attention without mask",
        "let y = x + whole((softmax(s, -1) - 0.5 * softmax(0.3 * s, -1)) @ v);",
        Some("softmax(s, -1)"),
    ),
    (
        "scores less their mean, then a new sum",
        "let e = exp(s - mean(s, -1, keep)) * tril(); let y = x + whole(e / sum(e, -1, keep) @ v);",
        None,
    ),
    (
        "two masked layers, then one without",
        "let h = x + attend(m, norm(x)); let h = h + attend(m, norm(h)); let y = h + open(m, norm(h));",
        Some("softmax(s, -1)"),
    ),
    (
        "dropout",
        "let y = x + dropout(whole(dropout(softmax(causal_mask(s), -1), 0.1) @ v), 0.1);",
        None,
    ),
    (
        "dropout, no mask",
        "let y = x + dropout(whole(dropout(softmax(s, -1), 0.1) @ v), 0.1);",
        Some("softmax(s, -1)"),
    ),
    (
        "no mask behind a gate of tokens",
        "let g = (x[:, :, :1] > 0.0) as f32; let y = x + g * whole(softmax(s, -1) @ v);",
        Some("softmax(s, -1)"),
    ),
    (
        "a leak times 0",
        "let y = x + 0.0 * mean(x, 1, keep);",
        None,
    ),
];

/// Other losses on a right model, or on the model without mask.
const LOSSES: &[(&str, &str, &str, Option<&str>)] = &[
    (
        "flat",
        "attend",
        "mean(cross_entropy(reshape(forward(model, batch.idx), B*T, V), reshape(batch.tgt, B*T)))",
        None,
    ),
    (
        "flat, no mask",
        "open",
        "mean(cross_entropy(reshape(forward(model, batch.idx), B*T, V), reshape(batch.tgt, B*T)))",
        Some("softmax(s, -1)"),
    ),
    (
        "weights",
        "open",
        "sum(cross_entropy(forward(model, batch.idx), batch.tgt) * batch.mask) / sum(batch.mask)",
        Some("softmax(s, -1)"),
    ),
    (
        "weights, masked",
        "attend",
        "sum(cross_entropy(forward(model, batch.idx), batch.tgt) * batch.mask) / sum(batch.mask)",
        None,
    ),
    (
        "targets are the inputs",
        "attend",
        "mean(cross_entropy(forward(model, batch.idx), batch.idx))",
        Some("cross_entropy(forward(model, batch.idx), batch.idx)"),
    ),
    (
        "inputs are the targets",
        "attend",
        "mean(cross_entropy(forward(model, batch.tgt), batch.tgt))",
        Some("cross_entropy(forward(model, batch.tgt), batch.tgt)"),
    ),
    (
        "targets are the inputs, no mask",
        "open",
        "mean(cross_entropy(forward(model, batch.idx), batch.idx))",
        Some("softmax(s, -1)"),
    ),
    (
        "the inputs moved by hand",
        "attend",
        "mean(cross_entropy(forward(model, batch.idx)[:, :-1], batch.idx[:, 1:]))",
        None,
    ),
    (
        "the inputs moved by hand, no mask",
        "open",
        "mean(cross_entropy(forward(model, batch.idx)[:, :-1], batch.idx[:, 1:]))",
        Some("softmax(s, -1)"),
    ),
    (
        "only the last guess",
        "open",
        "mean(cross_entropy(forward(model, batch.idx), batch.tgt)[:, -1])",
        None,
    ),
];

/// The code that the warning for `src` points at, if there is one.
fn at(src: &str) -> Option<String> {
    let m = frugl_front::compile(src)
        .unwrap_or_else(|e| panic!("{}", frugl_front::render_all(&e, "t.frugl", src)));
    peek(&m, src).map(|d| d.span.text(src).to_string())
}

#[test]
fn a_model_that_sees_its_targets_is_found() {
    for (name, body, want) in CASES {
        let src = program(body, &format!("mean({LOSS})"));
        assert_eq!(at(&src).as_deref(), *want, "{name}");
    }
    for (name, f, loss, want) in LOSSES {
        let src = program(&format!("let y = x + {f}(m, x);"), loss);
        assert_eq!(at(&src).as_deref(), *want, "{name}");
    }
}

/// A single other token seldom moves the largest number of a long text, and
/// one that the text has already never does.
#[test]
fn the_largest_number_of_a_long_text_is_a_leak() {
    for t in [16, 17, 64, 128] {
        for pool in ["max(x, axis = 1, keep)", "min(x, axis = 1, keep)"] {
            let src = program(&format!("let y = x + {pool};"), &format!("mean({LOSS})"))
                .replace("const T = 6;", &format!("const T = {t};"));
            assert!(at(&src).is_some(), "{pool} of {t} tokens");
        }
    }
}

/// A large program runs with a smaller batch and context, if it names them.
#[test]
fn a_large_model_is_resized() {
    let open = "let y = x + whole(softmax(s, -1) @ v);";
    let masked = "let y = x + whole(softmax(s + (1.0 - tril()) * -1e9, -1) @ v);";
    for (body, want) in [(open, Some("softmax(s, -1)")), (masked, None)] {
        let src = program(body, &format!("mean({LOSS})"));
        let large = src.replace("const B = 3; const T = 6;", "const B = 64; const T = 4096;");
        assert_ne!(src, large);
        assert_eq!(at(&large).as_deref(), want);
    }
}

/// A layer that an `if` picks out is run, also when the model is resized.
#[test]
fn a_large_model_keeps_the_layers_that_an_if_picks() {
    let body = "var y = x;
  for l in 0..L {
    var p = softmax(causal_mask(s), -1);
    if l == 3 { p = softmax(s, -1); }
    y = y + whole(p @ v);
  }";
    let src = format!("const L = 4;\n{}", program(body, &format!("mean({LOSS})")));
    let large = src.replace("const B = 3; const T = 6;", "const B = 64; const T = 512;");
    for src in [&src, &large] {
        assert_eq!(at(src).as_deref(), Some("softmax(s, -1)"));
    }
}

/// An `if` on the context keeps its size, also through another constant or
/// a `let`, so that the resized model builds the same blocks.
#[test]
fn a_large_model_keeps_the_context_that_an_if_reads() {
    for cond in ["T > 256", "W > 128", "w > 128", "u > 128"] {
        let body = format!(
            "let w = T / 2;
  var u = 0;
  u = w;
  var p = softmax(causal_mask(s), -1);
  if {cond} {{ p = softmax(s, -1); }}
  let y = x + whole(p @ v);"
        );
        let src = program(&body, &format!("mean({LOSS})"));
        let large = src.replace(
            "const B = 3; const T = 6;",
            "const B = 64; const T = 512; const W = T / 2;",
        );
        assert_ne!(src, large);
        assert_eq!(at(&large).as_deref(), Some("softmax(s, -1)"), "{cond}");
    }
}

/// The context also reaches an `if` through a parameter, a shape variable or
/// the result of a function. With two `data` lines it does so too.
#[test]
fn a_large_model_keeps_the_context_that_a_call_passes_to_an_if() {
    let fns = "fn wide(n: int) { return n > 256; }
fn long() { return T > 256; }
fn half(n: int) { return n / 2; }
fn pick(s: f32[B, H, T, T], n: int) -> f32[B, H, T, T] {
  var p = softmax(causal_mask(s), -1);
  if n > 256 { p = softmax(s, -1); }
  return p;
}
fn pass(s: f32[B, H, T, T], n: int) -> f32[B, H, T, T] { return pick(s, n); }
fn shape[N](s: f32[B, H, N, N]) -> f32[B, H, N, N] {
  var p = softmax(causal_mask(s), -1);
  if N > 256 { p = softmax(s, -1); }
  return p;
}
";
    let own = |c: &str| {
        format!("var p = softmax(causal_mask(s), -1);\n  if {c} {{ p = softmax(s, -1); }}")
    };
    for p in [
        "let p = pick(s, T);".to_string(),
        "let p = s.pick(T);".to_string(),
        "let p = pass(s, T);".to_string(),
        "let n = T / 2; let p = pick(s, n + 1);".to_string(),
        "let p = shape(s);".to_string(),
        own("wide(T)"),
        own("long()"),
        own("half(T) > 128"),
    ] {
        let body = format!("{p}\n  let y = x + whole(p @ v);");
        let src = format!("{fns}{}", program(&body, &format!("mean({LOSS})")));
        assert_eq!(at(&src), None, "{p}");
        let large = src.replace("const B = 3; const T = 6;", "const B = 64; const T = 512;");
        let train = "  data train = tokens(\"a.txt\", B, T);\n";
        assert!(large.contains(train));
        let two = format!("{train}  data val = tokens(\"b.txt\", B, T);\n");
        for src in [&large, &large.replace(train, &two)] {
            assert_eq!(at(src).as_deref(), Some("softmax(s, -1)"), "{p}");
        }
    }
    let body = "var p = softmax(causal_mask(s), -1);
  if B > 32 { p = softmax(s, -1); }
  let y = x + whole(p @ v);";
    let src = program(body, &format!("mean({LOSS})"));
    let large = src.replace("const B = 3; const T = 6;", "const B = 64; const T = 512;");
    assert_eq!(at(&large).as_deref(), Some("softmax(s, -1)"));
}

/// Each call and each layer builds the blocks that it builds in the large
/// model, also where every condition is true in one and false in another.
#[test]
fn a_large_model_picks_the_same_block_in_each_call_and_layer() {
    let fns = "fn pick(s: f32[B, H, T, T], n: int) -> f32[B, H, T, T] {
  var p = softmax(causal_mask(s), -1);
  if n > 256 { p = softmax(s, -1); }
  return p;
}
";
    let layers = |ifs: &str| {
        format!(
            "var y = x;
  for l in 0..L {{
    var p = softmax(s + (1.0 - tril()) * -1e9, -1);
    {ifs}
    y = y + whole(p @ v);
  }}"
        )
    };
    let mask = "p = softmax(causal_mask(s), -1);";
    for (body, leaks) in [
        (
            "let p = pick(causal_mask(s), 300) + pick(s, 100) + pick(s, T);
  let y = x + whole(p @ v);"
                .to_string(),
            true,
        ),
        // Layer 3 of 4 leaks and the first two do not.
        (
            layers(&format!(
                "if l % 3 == 0 {{ p = softmax(s, -1); }} if l % 2 == 0 {{ {mask} }}"
            )),
            true,
        ),
        // Of two layers the first would leak, of four none does.
        (
            layers(&format!(
                "if l == 0 {{ p = softmax(s, -1); }} if l != L - 2 {{ {mask} }}"
            )),
            false,
        ),
    ] {
        let src = program(&body, &format!("mean({LOSS})"));
        let src = format!("const L = 4;\n{fns}{src}");
        let large = src.replace("const B = 3; const T = 6;", "const B = 64; const T = 512;");
        assert_eq!(at(&large).is_some(), leaks, "{body}");
    }
}

/// A name of another function, or another use of a name, keeps no size.
#[test]
fn a_large_model_follows_the_names_of_one_function() {
    let large =
        |src: &str| src.replace("const B = 3; const T = 6;", "const B = 64; const T = 8192;");
    let open = "softmax(s, -1)";
    // `i` of `tril` is not the `i` of `twice`, and `C` does not read `T`.
    let body = "var z = x;
  if C > 4 { for t in 0..T { z = z * 1.5; } }
  let y = twice(z, 1) + whole(softmax(s, -1) @ v);";
    let twice = "fn twice(x: f32[B, T, C], i: int) -> f32[B, T, C] {
  var y = x;
  if i == 0 { y = y + y; }
  return y;
}
";
    let src = format!("{twice}{}", program(body, &format!("mean({LOSS})")));
    for src in [src.clone(), large(&src)] {
        assert_eq!(at(&src).as_deref(), Some(open));
    }
    // A name read where another binding of it is in scope, and the `T` of
    // `.T`, keep no size.
    for body in [
        "var y = x;
  var z = x;
  for i in 0..T { z = z * 1.0; }
  for i in 0..L {
    var p = softmax(causal_mask(s), -1);
    if i == 1 { p = softmax(s, -1); }
    y = y + whole(p @ v);
  }",
        "var y = x;
  let h = x @ m.q_w.T;
  for h in 0..L {
    var p = softmax(causal_mask(s), -1);
    if h == 1 { p = softmax(s, -1); }
    y = y + whole(p @ v);
  }",
    ] {
        let src = format!("const L = 2;\n{}", program(body, &format!("mean({LOSS})")));
        for src in [src.clone(), large(&src)] {
            assert_eq!(at(&src).as_deref(), Some(open), "{body}");
        }
    }
}

/// A value that one turn of a loop passes to the next keeps the sizes it
/// reads.
#[test]
fn a_large_model_keeps_what_a_loop_carries() {
    let body = "var y = x;
  var c = 0;
  for l in 0..L {
    var p = softmax(causal_mask(s), -1);
    if c > 256 { p = softmax(s, -1); }
    y = y + whole(p @ v);
    c = T;
  }";
    let src = format!("const L = 2;\n{}", program(body, &format!("mean({LOSS})")));
    assert_eq!(at(&src), None);
    let large = src.replace("const B = 3; const T = 6;", "const B = 64; const T = 512;");
    assert_eq!(at(&large).as_deref(), Some("softmax(s, -1)"));
}

/// The programs of the repo are right. Without their mask they are not, also
/// where the model is run with fewer layers.
#[test]
fn programs_need_their_mask() {
    let root = concat!(env!("CARGO_MANIFEST_DIR"), "/../../");
    for (file, softmax) in [
        ("examples/tiny/tiny.frugl", "softmax(abs(q @ k.T"),
        ("docs/teach/names.frugl", "softmax(abs(query @ key.T"),
        (
            "crates/frugl-train/tests/models/llama.frugl",
            "softmax(abs((q_lo",
        ),
        (
            "crates/frugl-train/tests/models/smollm2.frugl",
            "softmax(abs(s",
        ),
    ] {
        let src = std::fs::read_to_string(format!("{root}{file}")).unwrap();
        assert_eq!(at(&src), None, "{file}");
        let got = at(&src.replace("causal_mask(", "abs(")).unwrap_or_default();
        assert!(got.starts_with(softmax), "{file}: {got}");
    }
}

/// The code that [`peek`] or else [`peek_proof`] points at for `src`.
fn proof(src: &str) -> Result<(), String> {
    let m = frugl_front::compile(src).unwrap();
    let end = |d: frugl_front::Diagnostic| d.span.text(src).to_string();
    peek_proof(&m).map_err(|d| end(peek(&m, src).unwrap_or(d)))
}

/// The proof of a sealed run passes no model that sees its targets, and the
/// usual ways to write a model pass it.
#[test]
fn the_proof_passes_only_models_that_see_no_target() {
    let mut passed = Vec::new();
    for (name, body, want) in CASES {
        let got = proof(&program(body, &format!("mean({LOSS})")));
        match (want, got) {
            (Some(want), got) => assert_eq!(got, Err(want.to_string()), "{name}"),
            (None, Ok(())) => passed.push(*name),
            (None, Err(_)) => {}
        }
    }
    for name in ["masked", "no attention", "rotary positions", "window"] {
        assert!(passed.contains(&name), "{name}: {passed:?}");
    }
    // A move along the channels too, as in a match of the letters before.
    let src = program(
        "let y = x + shift(shift(x, 1, 1), 1, 2);",
        &format!("mean({LOSS})"),
    );
    assert_eq!(proof(&src), Ok(()));
    // Rows and places in one axis and back, and an embedding of all of them.
    for body in [
        "let y = x + (x.reshape(B * T, C) @ m.o_w.T).reshape(B, T, C);",
        "let y = m.wte[idx.reshape(B * T)].reshape(B, T, C);",
    ] {
        assert_eq!(
            proof(&program(body, &format!("mean({LOSS})"))),
            Ok(()),
            "{body}"
        );
    }
    // A context of one token.
    let one = program("let y = x;", &format!("mean({LOSS})"));
    let one = one.replace(&format!("const T = {T};"), "const T = 1;");
    assert_eq!(proof(&one), Ok(()));
    // The places of all rows, split another way.
    let src = program(
        "let y = x + x.reshape(B * T, C).reshape(T, B, C).permute(1, 0, 2);",
        &format!("mean({LOSS})"),
    );
    assert!(proof(&src).is_err());
    // With other rows a shift takes the end of one row to the next one.
    let src = program(
        "let f = x.reshape(B * T, C).reshape(2, 9, C);
  let y = x + shift(f, 1, 1).reshape(B * T, C).reshape(B, T, C);",
        &format!("mean({LOSS})"),
    );
    assert!(proof(&src).is_err());
    // The first places of a shifted mask read every key.
    let src = program(
        "let y = x + whole(softmax(shift(causal_mask(s), 2, 2), -1) @ v);",
        &format!("mean({LOSS})"),
    );
    assert!(proof(&src).is_err());
    // Zeros before the keys are no part of the mask.
    let src = program(
        "let a = shift(causal_mask(s), 1, 1); let y = x + whole(softmax(a, -1) @ v);",
        &format!("mean({LOSS})"),
    );
    assert!(proof(&src).is_err());
}

/// A run with random weights finds nothing in these models, the proof
/// refuses them.
#[test]
fn the_proof_refuses_what_a_run_misses() {
    let next = "concat(x[:, 1:], 0.0 * x[:, :1], axis = 1)";
    for (name, body) in [
        ("the first target", "let y = x + m.wte[idx[:, 1:2]];".into()),
        // The weights open this gate when they are large enough.
        (
            "a gate",
            format!("let y = x + {next} * max(m.head[0, 0] - 199.0, 0.0);"),
        ),
        (
            "the row after it",
            "let y = x + concat(x[1:], 0.0 * x[:1], axis = 0);".into(),
        ),
    ] {
        let src = program(&body, &format!("mean({LOSS})"));
        assert_eq!(at(&src), None, "{name}");
        assert!(proof(&src).is_err(), "{name}");
    }
}

/// With as many classes as rows a guess could hold what the other rows read.
#[test]
fn the_proof_refuses_rows_in_the_place_of_classes() {
    let rows = "return (idx as f32).T.reshape(1, T, B) + 0.0 * (norm(y) @ m.head.T);";
    let src = program("let y = x;", &format!("mean({LOSS})"))
        .replace(&format!("const V = {V};"), "const V = B;")
        .replace("return norm(y) @ m.head.T;", rows);
    assert!(proof(&src).is_err());
}
