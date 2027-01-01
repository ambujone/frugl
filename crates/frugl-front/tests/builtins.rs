//! Builtins that are the same as a longer program: `topk(x, k).values` and
//! `.indices` and tensors of `ones` and `zeros` with sizes. Each lowers to
//! the graph of a program that writes the same thing without it.

#[path = "common/graphs.rs"]
mod graphs;

use frugl_front::{compile, compile_fn, line_col, render_all};
use frugl_interp::{Env, Tensor, eval_graph};

use graphs::same;

/// Asserts that the first error in `src` starts at the first occurrence of
/// `at` and that its message is `msg`.
fn fails(src: &str, at: &str, msg: &str) {
    let Err(errs) = compile(src) else {
        panic!("expected an error for:\n{src}")
    };
    let pos = src
        .find(at)
        .unwrap_or_else(|| panic!("`{at}` not in source"));
    let (line, col) = line_col(src, pos);
    let out = render_all(&errs, "t.frugl", src);
    let want = format!("t.frugl:{line}:{col}: error: {msg}");
    assert_eq!(out.lines().next().unwrap(), want, "\n{out}");
}

/// What a program writes for `topk` without it: the rank of each place,
/// then the place of each rank. A NaN ranks above every number.
const BY_HAND: &str = "
  let mine = reshape(s, 2, 5, 1);
  let other = reshape(s, 2, 1, 5);
  let first = (reshape(arange(5), 1, 5) < reshape(arange(5), 5, 1)) as f32;
  let rank = sum(where(other > mine, 1.0, where(other == mine, first,
    where(other != other, where(mine != mine, first, 1.0), 0.0))), -1);
  let picks = reshape(rank, 2, 1, 5) == reshape(arange(3), 3, 1);";

#[test]
fn topk_builds_what_a_program_writes_by_hand() {
    let f = |body: &str| format!("fn f(s: f32[2, 5]) -> f32[2, 3] {{\n{body}\n}}");
    same(
        &f("  return topk(s, 3).values;"),
        &f(&format!(
            "{BY_HAND}\n  return sum(where(picks, reshape(s, 2, 1, 5), 0.0), -1);"
        )),
    );
    same(
        &f("  return topk(s, 3).indices as f32;"),
        &f(&format!(
            "{BY_HAND}\n  return sum(where(picks, arange(5), 0.0), -1) as i32 as f32;"
        )),
    );
    // Values and indices of one tensor share their picks, as by hand.
    same(
        &f(
            "  return topk(s, 3).values + s.topk(3, axis = -1).indices as f32 + 0.0 * topk(s, 3, 1).values;",
        ),
        &f(&format!(
            "{BY_HAND}\n  return sum(where(picks, reshape(s, 2, 1, 5), 0.0), -1)\n    \
             + sum(where(picks, arange(5), 0.0), -1) as i32 as f32\n    \
             + 0.0 * sum(where(picks, reshape(s, 2, 1, 5), 0.0), -1);"
        )),
    );
}

/// The `k` largest values of `xs` and their places, as frugl computes them.
fn topk(xs: &[f64], k: usize) -> (Vec<f64>, Vec<f64>) {
    let n = xs.len();
    let row = |v: &[f64]| {
        v.iter()
            .map(|x| format!("{x:?}"))
            .collect::<Vec<_>>()
            .join(", ")
    };
    let src = format!(
        "fn f(s: f32[{n}]) -> f32[2, {k}] {{\n  \
           return concat(reshape(topk(s, {k}).values, 1, {k}), \
           reshape(topk(s, {k}).indices as f32, 1, {k}), axis = 0);\n}}"
    );
    let f = compile_fn(&src, "f").unwrap_or_else(|e| panic!("{}", render_all(&e, "t", &src)));
    let g = &f.graph;
    let mut env = Env::<f64>::new(g, 0);
    env.set(g, "s", Tensor::from_f64([n], xs)).unwrap();
    let out = eval_graph(g, &mut env).unwrap_or_else(|e| panic!("{e:?}: {}", row(xs)));
    let data = out[0].data.clone();
    (data[..k].to_vec(), data[k..].to_vec())
}

#[test]
fn topk_takes_the_largest_first_and_the_earlier_of_equal_values() {
    assert_eq!(
        topk(&[0.5, 2.0, -1.0, 7.0, 2.0], 3),
        (vec![7.0, 2.0, 2.0], vec![3.0, 1.0, 4.0])
    );
    assert_eq!(
        topk(&[1.0, 1.0, 1.0], 3),
        (vec![1.0; 3], vec![0.0, 1.0, 2.0])
    );
    let inf = f64::INFINITY;
    assert_eq!(
        topk(&[-inf, 3.0, -inf, -1.0], 3),
        (vec![3.0, -1.0, -inf], vec![1.0, 3.0, 0.0])
    );
}

#[test]
fn topk_ranks_nan_above_every_number_and_keeps_places_in_range() {
    let nan = f64::NAN;
    let inf = f64::INFINITY;
    let (values, places) = topk(&[1.0, nan, 2.0, nan, inf], 5);
    assert_eq!(places, vec![1.0, 3.0, 4.0, 2.0, 0.0]);
    assert!(values[0].is_nan() && values[1].is_nan(), "{values:?}");
    assert_eq!(values[2..], [inf, 2.0, 1.0]);
}

#[test]
fn one_pick_is_the_first_of_all_picks_without_a_table() {
    let (nan, inf) = (f64::NAN, f64::INFINITY);
    let some = [nan, inf, -inf, 0.0, -0.0, 1.5, -2.0];
    // All rows of four of these numbers, ties included.
    for n in 0..some.len().pow(4) {
        let row = [n, n / 7, n / 49, n / 343].map(|i| some[i % 7]);
        let (one, all) = (topk(&row, 1), topk(&row, 4));
        assert_eq!(one.1[0], all.1[0], "{row:?}");
        assert_eq!(one.0[0].to_bits(), all.0[0].to_bits(), "{row:?}");
    }
    // A program may use the names of the builtins for its own values.
    let src = "const keep = 3;\nfn f(s: f32[2, 1000]) -> f32[2, 1] {\n  \
         let max = 1.0;\n  return topk(s, 1).values * max * keep;\n}";
    let f = compile_fn(src, "f").unwrap_or_else(|e| panic!("{}", render_all(&e, "t", src)));
    let most = f
        .graph
        .nodes
        .iter()
        .map(|n| n.ty.shape.iter().product::<usize>());
    assert_eq!(most.max(), Some(2000));
}

#[test]
fn topk_picks_in_each_row() {
    let src = "fn f(s: f32[2, 3, 4]) -> f32[2, 3, 2] { return topk(s, 2).indices as f32; }";
    let f = compile_fn(src, "f").unwrap();
    let g = &f.graph;
    let mut env = Env::<f64>::new(g, 0);
    let xs: Vec<f64> = (0..24).map(|i| ((i * 7) % 11) as f64).collect();
    env.set(g, "s", Tensor::from_f64([2, 3, 4], &xs)).unwrap();
    let out = eval_graph(g, &mut env).unwrap();
    let want: Vec<f64> = xs
        .chunks(4)
        .flat_map(|row| {
            let mut at: Vec<usize> = (0..4).collect();
            at.sort_by(|&a, &b| row[b].total_cmp(&row[a]));
            [at[0] as f64, at[1] as f64]
        })
        .collect();
    assert_eq!(out[0].data, want);
}

#[test]
fn ones_and_zeros_with_sizes() {
    // The number broadcasts to the same tensor.
    let f = |e: &str| format!("fn f(x: f32[2, 3]) -> f32[2, 3] {{ return x {e}; }}");
    same(&f("* ones(2, 3)"), &f("* 1.0"));
    same(&f("+ zeros(2, 3)"), &f("+ 0.0"));
}

#[test]
fn softmax_on_the_last_axis_adds_no_permute() {
    let f = |e: &str| format!("fn f(x: f32[2, 3]) -> f32[2, 3] {{ return {e}; }}");
    same(&f("softmax(x)"), &f("softmax(x, -1)"));
    same(&f("softmax(x)"), &f("softmax(x, 1)"));
    let g = graphs::graph(&f("softmax(x, -1)"));
    assert!(!g.contains("permute"), "{g}");
    let g = graphs::graph("fn f(x: f32[4]) -> f32[4] { return softmax(x, 0); }");
    assert!(!g.contains("permute"), "{g}");
}

#[test]
fn softmax_on_another_axis_is_permute_softmax_permute() {
    let f3 = |e: &str| format!("fn f(x: f32[2, 3, 4]) -> f32[2, 3, 4] {{ return {e}; }}");
    same(
        &f3("softmax(x, 0)"),
        &f3("permute(softmax(permute(x, 1, 2, 0)), 2, 0, 1)"),
    );
    same(
        &f3("softmax(x, 1)"),
        &f3("permute(softmax(permute(x, 0, 2, 1)), 0, 2, 1)"),
    );
    same(&f3("softmax(x, -2)"), &f3("softmax(x, 1)"));
    same(&f3("x.softmax(0)"), &f3("softmax(x, 0)"));
    let f2 = |e: &str| format!("fn f(x: f32[2, 3]) -> f32[2, 3] {{ return {e}; }}");
    same(
        &f2("softmax(x, 0)"),
        &f2("permute(softmax(permute(x, 1, 0)), 1, 0)"),
    );
}

#[test]
fn softmax_on_another_axis_matches_the_values_of_those_permutes() {
    let run = |src: &str, shape: &[usize], xs: &[f64]| {
        let f = compile_fn(src, "f").unwrap_or_else(|e| panic!("{}", render_all(&e, "t", src)));
        let g = &f.graph;
        let mut env = Env::<f64>::new(g, 0);
        env.set(g, "x", Tensor::from_f64(shape.to_vec(), xs))
            .unwrap();
        eval_graph(g, &mut env).unwrap()[0].data.clone()
    };
    let xs: Vec<f64> = (0..24).map(|i| ((i * 5) % 13) as f64 - 6.0).collect();
    let along = "fn f(x: f32[2, 3, 4]) -> f32[2, 3, 4] { return softmax(x, 1); }";
    let hand = "fn f(x: f32[2, 3, 4]) -> f32[2, 3, 4] { \
                return permute(softmax(permute(x, 0, 2, 1)), 0, 2, 1); }";
    let a = run(along, &[2, 3, 4], &xs);
    let b = run(hand, &[2, 3, 4], &xs);
    assert_eq!(a.len(), b.len());
    for (x, y) in a.iter().zip(&b) {
        assert_eq!(x.to_bits(), y.to_bits(), "{a:?} vs {b:?}");
    }
    // Each line over axis 1 sums to 1.
    for i in 0..2 {
        for k in 0..4 {
            let s: f64 = (0..3).map(|j| a[(i * 3 + j) * 4 + k]).sum();
            assert!((s - 1.0).abs() < 1e-12, "{s}");
        }
    }
}

const PRELUDE: &str = "const B = 2;  const E = 5;\nfn f(s: f32[B, E]) -> f32[B, 2] {\n";

#[test]
fn topk_errors() {
    let f = |body: &str| format!("{PRELUDE}  {body}\n}}");
    fails(
        &f("return topk(s, 2);"),
        "topk",
        "`topk` gives two tensors, write `topk(x, k).values` for the k largest values \
         of the last axis and `topk(x, k).indices` for their places",
    );
    fails(
        &f("return topk(s, 2).value;"),
        "value;",
        "`topk` has `.values` and `.indices`, not `.value`",
    );
    fails(
        &f("return topk(s, 7).values;"),
        "7",
        "`topk` picks 1 to 5 values of the last axis, got k = 7",
    );
    fails(
        &f("return topk(s, 0).values;"),
        "0)",
        "`topk` picks 1 to 5 values of the last axis, got k = 0",
    );
    fails(
        &f("return topk(s, 2, 0).values;"),
        "0)",
        "`topk` works along the last axis, move axis 0 there with `permute` first",
    );
    fails(
        &f("return topk(s, 2, axis = 0).values;"),
        "0)",
        "`topk` works along the last axis, move axis 0 there with `permute` first",
    );
    fails(
        &f("return topk(s, 2, 5).values;"),
        "5)",
        "axis 5 is out of range for f32[2,5], its axes are 0 to 1",
    );
    fails(
        &f("return topk(s, 2, -1, axis = -1).values;"),
        "-1,",
        "the axis is given twice",
    );
    fails(
        &f("let (v, i) = topk(s, 2);\n  return v;"),
        "(v",
        "write the names without parentheses, as in `let a, b = f(x);`",
    );
    fails(
        &f("return topk(s as i32, 2).values as f32;"),
        "s as",
        "`topk` needs a float tensor, got i32[2,5], convert it with `as f32`",
    );
}

/// `groups = 1` is the convolution without groups. More groups are one
/// convolution of each slice of the channels, joined on that axis.
#[test]
fn conv2d_groups_are_a_convolution_of_each_group() {
    same(
        "fn f(x: f32[2, 3, 6, 5], w: f32[4, 3, 3, 2]) -> f32[2, 4, 4, 4] { return conv2d(x, w, groups = 1); }",
        "fn f(x: f32[2, 3, 6, 5], w: f32[4, 3, 3, 2]) -> f32[2, 4, 4, 4] { return conv2d(x, w); }",
    );
    let grouped = "\
fn f(x: f32[1, 4, 5, 5], w: f32[6, 2, 3, 3], b: f32[6]) -> f32[1, 6, 5, 5] {
  return conv2d(x, w, b, padding = 1, groups = 2);
}";
    let split = "\
fn f(x: f32[1, 4, 5, 5], w: f32[6, 2, 3, 3], b: f32[6]) -> f32[1, 6, 5, 5] {
  let y = concat(conv2d(x[:, :2], w[:3], padding = 1), conv2d(x[:, 2:], w[3:], padding = 1), axis = 1);
  return y + b.reshape(6, 1, 1);
}";
    let run = |src: &str| {
        let f = compile_fn(src, "f").unwrap_or_else(|e| panic!("{}", render_all(&e, "t", src)));
        let g = &f.graph;
        let mut env = Env::<f64>::new(g, 0);
        let fill = |n: usize, s: f64| (0..n).map(|i| ((i as f64) * s).sin()).collect::<Vec<_>>();
        env.set(g, "x", Tensor::from_f64([1, 4, 5, 5], &fill(100, 0.3)))
            .unwrap();
        env.set(g, "w", Tensor::from_f64([6, 2, 3, 3], &fill(108, 0.2)))
            .unwrap();
        env.set(g, "b", Tensor::from_f64([6], &fill(6, 0.5)))
            .unwrap();
        eval_graph(g, &mut env).unwrap()[0].data.clone()
    };
    assert_eq!(run(grouped), run(split));
}

#[test]
fn stack_builds_what_reshape_and_concat_write() {
    let pair = |body: &str, ty: &str| {
        format!("fn f(x: f32[2, 3], y: f32[2, 3]) -> {ty} {{\n  return {body};\n}}")
    };
    same(
        &pair("stack(x, y, axis = 0)", "f32[2, 2, 3]"),
        &pair(
            "concat(reshape(x, 1, 2, 3), reshape(y, 1, 2, 3), axis = 0)",
            "f32[2, 2, 3]",
        ),
    );
    same(
        &pair("stack(x, y, axis = 1)", "f32[2, 2, 3]"),
        &pair(
            "concat(reshape(x, 2, 1, 3), reshape(y, 2, 1, 3), axis = 1)",
            "f32[2, 2, 3]",
        ),
    );
    same(
        &pair("stack(x, y, axis = -1)", "f32[2, 3, 2]"),
        &pair(
            "concat(reshape(x, 2, 3, 1), reshape(y, 2, 3, 1), axis = 2)",
            "f32[2, 3, 2]",
        ),
    );
    same(
        "fn f(x: f32[], y: f32[]) -> f32[2] {\n  return stack(x, y, axis = 0);\n}",
        "fn f(x: f32[], y: f32[]) -> f32[2] {\n  return concat(reshape(x, 1), reshape(y, 1), axis = 0);\n}",
    );
}

#[test]
fn ones_errors() {
    let f = |body: &str| format!("fn f(x: f32[2, 3]) -> f32[2, 3] {{ {body} }}");
    fails(
        &f("return x * ones();"),
        "ones",
        "`ones` needs the sizes of its axes, as in `ones(B, T)`",
    );
    fails(
        &f("return x * zeros(2, 0);"),
        "0)",
        "dimension `0` is 0, must be at least 1",
    );
    fails(
        &f("return x * normal(1.0);"),
        "normal",
        "`normal` is only allowed as an initializer",
    );
}
