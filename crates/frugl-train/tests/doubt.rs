//! What `frugl check` says of a training that cannot learn what it should, and
//! the right programs that look like one and get no warning.

use frugl_train::doubts;

/// A small language model on text.
const TEXT: &str = "
const V = 40;
const C = 64;  const L = 2;  const NH = 4;  const HS = C / NH;
const B = 4;  const T = 16;
const STEPS = 400;

model GPT {
  param wte:   f32[V, C]      = normal(0.02);
  param wpe:   f32[T, C]      = normal(0.02);
  param ln_w:  f32[L, C]      = ones;
  param qkv_w: f32[L, 3*C, C] = normal(0.02);
  param out_w: f32[L, C, C]   = normal(0.02);
  param fc_w:  f32[L, 4*C, C] = normal(0.02);
  param fc_b:  f32[L, 4*C]    = zeros;
  param pr_w:  f32[L, C, 4*C] = zeros;
  param head:  f32[V, C]      = normal(0.02);
}

fn attend(m: GPT, x: f32[B, T, C], l: int) -> f32[B, T, C] {
  let qkv = linear(x, m.qkv_w[l]);
  let q = qkv[:, :, 0:C].reshape(B, T, NH, HS).permute(0, 2, 1, 3);
  let k = qkv[:, :, C:2*C].reshape(B, T, NH, HS).permute(0, 2, 1, 3);
  let v = qkv[:, :, 2*C:3*C].reshape(B, T, NH, HS).permute(0, 2, 1, 3);
  let p = softmax(causal_mask(q @ k.T * (1.0 / sqrt(HS))), -1);
  return linear((p @ v).permute(0, 2, 1, 3).reshape(B, T, C), m.out_w[l]);
}

fn forward(m: GPT, idx: i32[B, T]) -> f32[B, T, V] {
  var x = m.wte[idx] + m.wpe;
  for l in 0..L {
    x = x + attend(m, norm(x, m.ln_w[l]), l);
    x = x + dropout(linear(gelu(linear(x, m.fc_w[l]) + m.fc_b[l]), m.pr_w[l]), 0.1);
  }
  return x @ m.head.T;
}

train gpt {
  model     GPT;
  data      train = tokens(\"text.txt\", B, T), val = tokens(\"val.txt\", B, T);
  loss      mean(cross_entropy(forward(model, batch.idx), batch.tgt));
  optimizer AdamW(lr = 1e-3 * (0.5 + 0.5 * cos(3.14159 * batch.step / STEPS)), wd = 0.1);
  steps     STEPS;
  eval      every 100 on val batches 4;
}
";

/// A classifier and a guess of a number for the rows of a table.
const TABLE: &str = "
const B = 32;  const F = 8;  const H = 48;  const K = 5;

model Net {
  param in_w:  f32[H, F]  = normal(0.3);
  param out_w: f32[K, H]  = normal(0.02);
  param one_w: f32[1, H]  = normal(0.02);
}

fn hidden(m: Net, x: f32[B, F]) -> f32[B, H] {
  return tanh(linear(x, m.in_w));
}

fn classes(m: Net, x: f32[B, F]) -> f32[B, K] {
  return linear(hidden(m, x), m.out_w);
}

fn number(m: Net, x: f32[B, F]) -> f32[B, 1] {
  return linear(hidden(m, x), m.one_w);
}

train net {
  model     Net;
  data      train = columns(\"train.safetensors\");
  batch     x: f32[B, F], kind: i32[B], y: f32[B];
  loss      LOSS;
  optimizer AdamW(lr = 1e-3);
  steps     500;
}
";

const KIND: &str = "mean(cross_entropy(classes(model, batch.x), batch.kind))";
const NEXT: &str = "mean(cross_entropy(forward(model, batch.idx), batch.tgt))";
const LATER: &str = "mean(cross_entropy(forward(model, batch.idx)[:, 0:T-1], batch.tgt[:, 1:T]))";

fn says(src: &str) -> String {
    let m = frugl_front::compile(src)
        .unwrap_or_else(|e| panic!("{}", frugl_front::render_all(&e, "test", src)));
    let all = doubts(&m);
    all.iter()
        .map(|d| d.render_warning("test.frugl", src))
        .collect()
}

/// [`TABLE`] with this loss.
fn table(loss: &str) -> String {
    TABLE.replace("LOSS", loss)
}

/// `src` with `from`, which it holds once, turned into `to`.
#[track_caller]
fn with(src: &str, from: &str, to: &str) -> String {
    assert_eq!(src.matches(from).count(), 1, "{from} is not there once");
    src.replace(from, to)
}

/// Checks that `src` gets one warning with `say` and a line to write.
#[track_caller]
fn finds(src: &str, say: &str) {
    let said = says(src);
    assert!(said.contains(say), "no `{say}` but:\n{said}");
    assert_eq!(said.matches("warning: ").count(), 1, "{said}");
    assert!(said.contains("note: "), "{said}");
}

#[test]
fn a_softmax_before_the_loss() {
    let src = with(
        TEXT,
        "return x @ m.head.T;",
        "return softmax(x @ m.head.T, -1);",
    );
    finds(&src, "does this softmax itself");
    // One over the rows is another one.
    let rows = "mean(cross_entropy(softmax(classes(model, batch.x), 0), batch.kind))";
    assert_eq!(says(&table(rows)), "");
}

#[test]
fn every_guess_with_every_answer() {
    let all = "mean((number(model, batch.x) - batch.y) ** 2)";
    finds(&table(all), "f32[32,1] minus f32[32] gives f32[32,32]");
    let own = "mean((number(model, batch.x).reshape(B) - batch.y) ** 2)";
    assert_eq!(says(&table(own)), "");
    // The energy score takes the distance of all pairs on purpose.
    let energy = "mean(abs(number(model, batch.x) - batch.y)) - 0.5 * \
                  mean(abs(number(model, batch.x) - number(model, batch.x).reshape(1, B)))";
    assert_eq!(says(&table(energy)), "");
}

#[test]
fn a_loss_that_skips_a_token() {
    let skips = with(TEXT, NEXT, LATER);
    finds(&skips, "the token after the next");
    // Some tokens are hidden by chance.
    let hidden = "where(rand(B, T) < 0.1, 0, batch.idx)";
    let drops = with(TEXT, NEXT, &NEXT.replace("batch.idx", hidden));
    assert_eq!(says(&drops), "");
    // What reads the next token may guess the one after it.
    let reads = LATER.replace("batch.idx", "batch.tgt");
    assert_eq!(says(&with(TEXT, NEXT, &reads)), "");
    // A second head on a model that stays as it is.
    let head = with(
        &with(
            &skips,
            "  param head:",
            "  param more:  f32[V, C] = normal(0.02);\n  param head:",
        ),
        "return x @ m.head.T;",
        "return x @ m.head.T + x @ m.more.T;",
    );
    let names = "wte, wpe, ln_w, qkv_w, out_w, fc_w, fc_b, pr_w, head";
    let head = with(
        &head,
        "  steps ",
        &format!("  freeze    {names};\n  steps "),
    );
    assert_eq!(says(&head), "");
}

#[test]
fn right_programs_get_no_warning() {
    let more = include_str!("../../../examples/designs/mtp.frugl");
    for src in [TEXT, &table(KIND), more] {
        assert_eq!(says(src), "");
    }
}
