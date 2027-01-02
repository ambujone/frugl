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

/// The pools of `image`, one value for each window, straight from the rule in
/// the docs.
fn by_hand(image: &[f64], [h, w]: [usize; 2], [k, s, p]: [usize; 3], max: bool) -> Vec<f64> {
    let mut out = Vec::new();
    for i in 0..(h + 2 * p - k) / s + 1 {
        for j in 0..(w + 2 * p - k) / s + 1 {
            let inside = |at: usize, size: usize| at >= p && at < size + p;
            let window = (0..k * k).map(|n| (i * s + n / k, j * s + n % k));
            let values = window
                .filter(|&(a, b)| inside(a, h) && inside(b, w))
                .map(|(a, b)| image[(a - p) * w + b - p]);
            out.push(match max {
                true => values.fold(f64::NEG_INFINITY, f64::max),
                false => values.sum::<f64>() / (k * k) as f64,
            });
        }
    }
    out
}

#[test]
fn every_window_has_its_own_values() {
    let (h, w) = (7, 9);
    // Whole numbers in no order, so that every sum is exact.
    let image: Vec<f64> = (0..h * w).map(|i| (i * 37 % 61) as f64 - 30.0).collect();
    for [k, s, p] in [
        [1, 1, 0],
        [2, 2, 0],
        [3, 3, 0],
        [7, 7, 0],
        [2, 3, 0],
        [3, 1, 1],
        [3, 2, 1],
        [2, 2, 1],
        [4, 3, 2],
    ] {
        let (oh, ow) = ((h + 2 * p - k) / s + 1, (w + 2 * p - k) / s + 1);
        for (name, max) in [("max_pool2d", true), ("avg_pool2d", false)] {
            let src = format!(
                "fn f(x: f32[1, 1, {h}, {w}]) -> f32[1, 1, {oh}, {ow}] {{\n  \
                 return {name}(x, {k}, stride = {s}, padding = {p});\n}}"
            );
            let got = run(&src, &[1, 1, h, w], &image);
            let want = by_hand(&image, [h, w], [k, s, p], max);
            let near = got.iter().zip(&want).all(|(a, b)| (a - b).abs() < 1e-9);
            assert!(
                got.len() == want.len() && near,
                "{name} {k} {s} {p}: {got:?} {want:?}"
            );
        }
    }
}

#[test]
fn max_pool_keeps_negative_infinity() {
    let y = run(
        "fn f(x: f32[1, 1, 2, 2]) -> f32[1, 1, 2, 2] { return max_pool2d(x, 2, padding = 1); }",
        &[1, 1, 2, 2],
        &[f64::NEG_INFINITY, 1.0, 2.0, 3.0],
    );
    assert_eq!(y, [f64::NEG_INFINITY, 1.0, 2.0, 3.0]);
}

/// A step over the whole image takes no memory for what is after it.
#[test]
fn a_long_stride_gives_one_window() {
    for (name, want) in [("max_pool2d", 4.0), ("avg_pool2d", 2.5)] {
        let src = format!(
            "fn f(x: f32[1, 1, 3, 2]) -> f32[1, 1, 1, 1] {{ return {name}(x, 2, stride = 1000000000); }}"
        );
        let y = run(&src, &[1, 1, 3, 2], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        assert_eq!(y, [want], "{name}");
    }
}

/// The default `avg_pool2d` is one reduction, whatever the size of its window.
#[test]
fn windows_side_by_side_are_one_reduction() {
    let src = "fn f(x: f32[1, 3, 224, 224]) -> f32[1, 3, 2, 2] { return avg_pool2d(x, 100); }";
    let g = compile_fn(src, "f").unwrap().graph;
    assert!(g.nodes.len() < 10, "{} nodes", g.nodes.len());
}

/// A program that an older frugl imported from PyTorch has a function of its
/// own with the name `max_pool`.
#[test]
fn an_imported_program_keeps_its_own_max_pool() {
    let src = format!(
        "{}\nfn f(x: f32[1, 1, 4, 4]) -> f32[1, 1, 2, 2] {{\n  \
         return max_pool(pad_after(x, 1, -3.4028234e38), 2, 2, 2, 2);\n}}",
        BRIDGE.replace("max_pool_bridge", "max_pool")
    );
    let x: Vec<f64> = (1..=16).map(f64::from).collect();
    assert_eq!(run(&src, &[1, 1, 4, 4], &x), [6.0, 8.0, 14.0, 16.0]);
}
