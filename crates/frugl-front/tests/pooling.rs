//! `max_pool2d` and `avg_pool2d` give the numbers of the windows, including the
//! padding and the stride of the PyTorch bridge.

use frugl_front::{compile_fn, render_all};
use frugl_interp::{Env, Tensor, eval_graph};

/// The value of `f` on the image `x` of shape `shape`.
fn run(src: &str, shape: &[usize], x: &[f64]) -> Vec<f64> {
    let f = compile_fn(src, "f").unwrap_or_else(|e| panic!("{}", render_all(&e, "t.frugl", src)));
    let g = f.graph;
    let mut env = Env::<f64>::new(&g, 0);
    env.set(&g, "x", Tensor::from_f64(shape.to_vec(), x))
        .unwrap();
    eval_graph(&g, &mut env).unwrap()[0].to_f64()
}

/// The windows of the PyTorch bridge, written as that bridge writes them.
const BRIDGE: &str = "
fn pad_before[N, C, H, W](x: f32[N, C, H, W], n: int, v: f32) -> f32[N, C, n + H, n + W] {
  let rows = (0.0 * arange(N * C * n * W) + v).reshape(N, C, n, W);
  let columns = (0.0 * arange(N * C * (n + H) * n) + v).reshape(N, C, n + H, n);
  return concat(columns, concat(rows, x, axis = 2), axis = 3);
}
fn pad_after[N, C, H, W](x: f32[N, C, H, W], n: int, v: f32) -> f32[N, C, H + n, W + n] {
  let rows = (0.0 * arange(N * C * n * W) + v).reshape(N, C, n, W);
  let columns = (0.0 * arange(N * C * (H + n) * n) + v).reshape(N, C, H + n, n);
  return concat(concat(x, rows, axis = 2), columns, axis = 3);
}
fn place[N, C, H, W](x: f32[N, C, H, W], i: int, j: int, s: int, h: int, w: int) -> f32[N, C, h, w] {
  return x[:, :, i:i + h * s, j:j + w * s].reshape(N, C, h, s, w, s)[:, :, :, 0, :, 0];
}
fn max_pool_bridge[N, C, H, W](x: f32[N, C, H, W], k: int, s: int, h: int, w: int) -> f32[N, C, h, w] {
  var y = place(x, 0, 0, s, h, w);
  for i in 0..k {
    for j in 0..k {
      let z = place(x, i, j, s, h, w);
      y = where(z > y, z, y);
    }
  }
  return y;
}
";

#[test]
fn max_pool_and_avg_pool_of_a_small_image() {
    let x: Vec<f64> = (1..=16).map(|v| v as f64).collect();
    let maxed = run(
        "fn f(x: f32[1, 1, 4, 4]) -> f32[1, 1, 2, 2] { return max_pool2d(x, 2); }",
        &[1, 1, 4, 4],
        &x,
    );
    assert_eq!(maxed, [6.0, 8.0, 14.0, 16.0]);
    let avg = run(
        "fn f(x: f32[1, 1, 4, 4]) -> f32[1, 1, 2, 2] { return avg_pool2d(x, 2); }",
        &[1, 1, 4, 4],
        &x,
    );
    assert_eq!(avg, [3.5, 5.5, 11.5, 13.5]);
}

#[test]
fn max_pool_matches_the_bridge() {
    // A 5 by 6 image, a window of 3, a stride of 2 and padding of 1. The
    // last window of the bridge needs a pad after the image as well.
    let (n, c, h, w) = (2usize, 2, 5, 6);
    let x: Vec<f64> = (0..n * c * h * w).map(|i| (i as f64) * 0.3 - 4.0).collect();
    let (oh, ow) = ((h + 2 - 3) / 2 + 1, (w + 2 - 3) / 2 + 1);
    let ours = format!(
        "fn f(x: f32[{n}, {c}, {h}, {w}]) -> f32[{n}, {c}, {oh}, {ow}] {{\n  \
           return max_pool2d(x, 3, stride = 2, padding = 1);\n}}"
    );
    let theirs = format!(
        "{BRIDGE}\nfn f(x: f32[{n}, {c}, {h}, {w}]) -> f32[{n}, {c}, {oh}, {ow}] {{\n  \
           let y = pad_after(pad_before(x, 1, -3.4028234e38), 2, -3.4028234e38);\n  \
           return max_pool_bridge(y, 3, 2, {oh}, {ow});\n}}"
    );
    assert_eq!(
        run(&ours, &[n, c, h, w], &x),
        run(&theirs, &[n, c, h, w], &x)
    );
}

#[test]
fn avg_pool_counts_the_padding() {
    let x = [1.0, 2.0, 3.0, 4.0];
    let y = run(
        "fn f(x: f32[1, 1, 2, 2]) -> f32[1, 1, 3, 3] { return avg_pool2d(x, 2, stride = 1, padding = 1); }",
        &[1, 1, 2, 2],
        &x,
    );
    // Each window is 2 by 2 and the pad is 0, so a corner holds one value
    // of the image over 4.
    assert_eq!(y, [0.25, 0.75, 0.5, 1.0, 2.5, 1.5, 0.75, 1.75, 1.0]);
}

#[test]
fn max_pool_padding_does_not_win_over_a_negative() {
    let x = [-1.0, -2.0, -3.0, -4.0];
    let y = run(
        "fn f(x: f32[1, 1, 2, 2]) -> f32[1, 1, 3, 3] { return max_pool2d(x, 2, stride = 1, padding = 1); }",
        &[1, 1, 2, 2],
        &x,
    );
    assert_eq!(y, [-1.0, -1.0, -2.0, -1.0, -1.0, -2.0, -3.0, -3.0, -4.0]);
}
