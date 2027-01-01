use frugl_interp::gradcheck::{self, Tolerance};
use frugl_interp::{Env, Float, Tensor, eval_graph, eval_nodes};
use frugl_ir::{Graph, Leaf, text};

const MLP: &str = include_str!("../../../docs/compiler/mlp.fgir");

fn mlp_env<F: Float>(g: &Graph) -> Env<F> {
    let mut env = Env::new(g, 0);
    env.set(
        g,
        "x",
        Tensor::from_f64([2, 3], &[1.0, 2.0, 0.0, 0.0, -1.0, 1.0]),
    )
    .unwrap();
    env.set(g, "y", Tensor::from_f64([2, 2], &[7.0, 1.5, 1.0, 2.0]))
        .unwrap();
    env.set(g, "lr", Tensor::from_f64([], &[0.5])).unwrap();
    env
}

fn mlp_step<F: Float>() {
    let g = text::parse(MLP).unwrap();
    let mut env = mlp_env::<F>(&g);
    let outs = eval_graph(&g, &mut env).unwrap();
    // pred = relu(x @ w1.T + b1) @ w2.T + b2, worked by hand:
    // z1 = [[1.25, 1, 3.5, -1], [0.25, -2, 0.5, 1]]
    // h  = [[1.25, 1, 3.5, 0], [0.25, 0, 0.5, 1]]
    assert_eq!(outs[1].to_f64(), [7.25, 1.625, 1.25, 2.125]);
    // d = pred - y = [[0.25, 0.125], [0.25, 0.125]], loss = sum(d^2) / 4
    assert_eq!(outs[0].to_f64(), [0.0390625]);
    // db2 = sum over rows of d / 2 and b2 <- b2 - 0.5 * db2
    assert_eq!(outs[5].to_f64(), [0.25, 0.125]);
    assert_eq!(
        env.get(&g, Leaf::Param(3)).unwrap().to_f64(),
        [-0.125, 0.9375]
    );
}

#[test]
fn mlp_forward_and_update_f64() {
    mlp_step::<f64>();
}

#[test]
fn mlp_forward_and_update_f32() {
    mlp_step::<f32>();
}

#[test]
fn mlp_hand_written_gradients_pass_gradcheck() {
    let g = text::parse(MLP).unwrap();
    let env = mlp_env::<f64>(&g);
    let vals = eval_nodes(&g, &env).unwrap();
    let loss = g.output("loss").unwrap();
    for (param, grad) in [("w1", "dw1"), ("b1", "db1"), ("w2", "dw2"), ("b2", "db2")] {
        let analytic = vals[g.output(grad).unwrap().index()].to_f64();
        let wrt = g.lookup(param).unwrap();
        let one = Tensor::from_f64([], &[1.0]);
        let r = gradcheck::check(
            &g,
            &env,
            loss,
            &one,
            wrt,
            &analytic,
            None,
            Tolerance::default(),
        )
        .unwrap();
        assert!(r.passed, "{param}: {r:?}");
    }
    // A wrong gradient must fail.
    let w1 = g.lookup("w1").unwrap();
    let mut wrong = vals[g.output("dw1").unwrap().index()].to_f64();
    wrong[4] += 1e-3;
    let one = Tensor::from_f64([], &[1.0]);
    let r = gradcheck::check(&g, &env, loss, &one, w1, &wrong, None, Tolerance::default()).unwrap();
    assert!(!r.passed);
    assert_eq!(r.worst, 4);
}

/// Evaluates `out` in f64 with inputs given as (name, values).
fn eval(src: &str, inputs: &[(&str, &[f64])]) -> Vec<f64> {
    let g = text::parse(src).unwrap_or_else(|e| panic!("{e}"));
    let mut env = Env::<f64>::new(&g, 0);
    for (name, v) in inputs {
        let ty = g.leaf_type(g.lookup(name).unwrap()).unwrap();
        env.set(&g, name, Tensor::from_f64(ty.shape, v)).unwrap();
    }
    let outs = eval_graph(&g, &mut env).unwrap();
    outs[0].to_f64()
}

const X23: &[f64] = &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0];

#[test]
fn views() {
    let pre = "input x: f32[2,3]\n%x = input(x) : f32[2,3]\n";
    let run = |body: &str| eval(&format!("{pre}{body}\noutput o = %o\n"), &[("x", X23)]);
    assert_eq!(
        run("%o = permute(%x, perm=[1,0]) : f32[3,2]"),
        [1.0, 4.0, 2.0, 5.0, 3.0, 6.0]
    );
    assert_eq!(run("%o = reshape(%x) : f32[3,2]"), X23);
    assert_eq!(
        run("%o = slice(%x, start=[1,1], end=[2,3]) : f32[1,2]"),
        [5.0, 6.0]
    );
    assert_eq!(
        run("%o = pad(%x, start=[1,0]) : f32[3,4]"),
        [0.0, 0.0, 0.0, 0.0, 1.0, 2.0, 3.0, 0.0, 4.0, 5.0, 6.0, 0.0]
    );
    assert_eq!(
        run(
            "%s = slice(%x, start=[0,1], end=[2,2]) : f32[2,1]\n%o = concat(%x, %s, %x, axis=1) : f32[2,7]"
        ),
        [
            1.0, 2.0, 3.0, 2.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 5.0, 4.0, 5.0, 6.0
        ]
    );
    assert_eq!(
        run("%o = concat(%x, %x, axis=0) : f32[4,3]"),
        [X23, X23].concat()
    );
    assert_eq!(run("%o = broadcast(%x) : f32[2,2,3]"), [X23, X23].concat());
    assert_eq!(
        run("%s = slice(%x, start=[0,0], end=[2,1]) : f32[2,1]\n%o = broadcast(%s) : f32[2,3]"),
        [1.0, 1.0, 1.0, 4.0, 4.0, 4.0]
    );
    assert_eq!(
        run("%o = reduce_sum(%x, axes=[0]) : f32[3]"),
        [5.0, 7.0, 9.0]
    );
    assert_eq!(
        run("%o = reduce_max(%x, axes=[1], keep) : f32[2,1]"),
        [3.0, 6.0]
    );
    assert_eq!(
        run("%o = iota(axis=1) : f32[2,3]"),
        [0.0, 1.0, 2.0, 0.0, 1.0, 2.0]
    );
}

#[test]
fn matmul_flags_and_batching() {
    let src = |a: &str, b: &str, flags: &str, out: &str| {
        format!(
            "input a: f32{a}\ninput b: f32{b}\n%a = input(a) : f32{a}\n%b = input(b) : f32{b}\n\
             %o = matmul(%a, %b{flags}) : f32{out}\noutput o = %o\n"
        )
    };
    let b32 = [1.0, 0.0, 0.0, 1.0, 1.0, 1.0];
    // [[1,2,3],[4,5,6]] @ [[1,0],[0,1],[1,1]]
    let want = [4.0, 5.0, 10.0, 11.0];
    assert_eq!(
        eval(
            &src("[2,3]", "[3,2]", "", "[2,2]"),
            &[("a", X23), ("b", &b32)]
        ),
        want
    );
    // The same product with both operands stored transposed.
    let at = [1.0, 4.0, 2.0, 5.0, 3.0, 6.0];
    let bt = [1.0, 0.0, 1.0, 0.0, 1.0, 1.0];
    assert_eq!(
        eval(
            &src("[3,2]", "[2,3]", ", ta, tb", "[2,2]"),
            &[("a", &at), ("b", &bt)]
        ),
        want
    );
    // A rank-2 operand is shared across the batch.
    let a2 = [X23, X23].concat();
    assert_eq!(
        eval(
            &src("[2,2,3]", "[3,2]", "", "[2,2,2]"),
            &[("a", &a2), ("b", &b32)]
        ),
        [want, want].concat()
    );
}

#[test]
fn gather_and_scatter_add() {
    let table = [0.0, 1.0, 10.0, 11.0, 20.0, 21.0];
    let src = "input t: f32[3,2]\ninput i: i32[4]\n%t = input(t) : f32[3,2]\n%i = input(i) : i32[4]\n\
               %g = gather(%t, %i, axis=0) : f32[4,2]\n%s = scatter_add(%g, %i, axis=0) : f32[3,2]\n\
               %a = scatter_add(%g, %i, %t, axis=0) : f32[3,2]\n\
               output g = %g\noutput s = %s\noutput a = %a\n";
    let g = text::parse(src).unwrap();
    let mut env = Env::<f64>::new(&g, 0);
    env.set(&g, "t", Tensor::from_f64([3, 2], &table)).unwrap();
    env.set(&g, "i", Tensor::from_f64([4], &[2.0, 0.0, 2.0, 1.0]))
        .unwrap();
    let outs = eval_graph(&g, &mut env).unwrap();
    assert_eq!(
        outs[0].to_f64(),
        [20.0, 21.0, 0.0, 1.0, 20.0, 21.0, 10.0, 11.0]
    );
    assert_eq!(outs[1].to_f64(), [0.0, 1.0, 10.0, 11.0, 40.0, 42.0]);
    assert_eq!(outs[2].to_f64(), [0.0, 2.0, 20.0, 22.0, 60.0, 63.0]);
    env.set(&g, "i", Tensor::from_f64([4], &[0.0, 3.0, 0.0, 0.0]))
        .unwrap();
    let e = eval_graph(&g, &mut env).unwrap_err();
    assert_eq!(e.0, "%2 (gather): gather index 3 out of range 0..3");
}

#[test]
fn put_along_axis() {
    let src = "input t: f32[2,3]\ninput i: i32[2,2]\ninput v: f32[2,2]\n\
               %t = input(t) : f32[2,3]\n%i = input(i) : i32[2,2]\n%v = input(v) : f32[2,2]\n\
               %p = put_along_axis(%t, %i, %v, axis=1) : f32[2,3]\n\
               %h = cast(%t) : f16[2,3]\n%q = put_along_axis(%h, %i, %v, axis=1) : f16[2,3]\n\
               %w = cast(%q) : f32[2,3]\noutput p = %p\noutput w = %w\n";
    let g = text::parse(src).unwrap();
    let mut env = Env::<f64>::new(&g, 0);
    env.set(
        &g,
        "t",
        Tensor::from_f64([2, 3], &[0.0, 1.0, 2.0, 3.0, 4.0, 5.0]),
    )
    .unwrap();
    env.set(&g, "i", Tensor::from_f64([2, 2], &[2.0, 0.0, 1.0, 2.0]))
        .unwrap();
    // 1/3 is rounded to f16 where it is put into the f16 array.
    let third = 1.0 / 3.0;
    env.set(&g, "v", Tensor::from_f64([2, 2], &[7.0, 8.0, third, 9.0]))
        .unwrap();
    let outs = eval_graph(&g, &mut env).unwrap();
    assert_eq!(outs[0].to_f64(), [8.0, 1.0, 7.0, 3.0, third, 9.0]);
    let h = 0.333_251_953_125;
    assert_eq!(outs[1].to_f64(), [8.0, 1.0, 7.0, 3.0, h, 9.0]);
    env.set(&g, "i", Tensor::from_f64([2, 2], &[0.0, 3.0, 0.0, 0.0]))
        .unwrap();
    let e = eval_graph(&g, &mut env).unwrap_err();
    assert_eq!(
        e.0,
        "%3 (put_along_axis): put_along_axis index 3 out of range 0..3"
    );
}

#[test]
fn softmax_and_cross_entropy() {
    let src = "input x: f32[2,3]\ninput t: i32[2]\n%x = input(x) : f32[2,3]\n%t = input(t) : i32[2]\n\
               %p = softmax(%x) : f32[2,3]\n%l = softmax_xent(%x, %t, classes=2) : f32[2]\n\
               output p = %p\noutput l = %l\n";
    let g = text::parse(src).unwrap();
    let mut env = Env::<f64>::new(&g, 0);
    env.set(
        &g,
        "x",
        Tensor::from_f64([2, 3], &[0.0, 1.0, 2.0, 1.0, 1.0, 100.0]),
    )
    .unwrap();
    env.set(&g, "t", Tensor::from_f64([2], &[1.0, 0.0]))
        .unwrap();
    let outs = eval_graph(&g, &mut env).unwrap();
    let e: Vec<f64> = [0.0f64, 1.0, 2.0].iter().map(|v| v.exp()).collect();
    let s: f64 = e.iter().sum();
    let p = outs[0].to_f64();
    for k in 0..3 {
        assert!((p[k] - e[k] / s).abs() < 1e-15);
    }
    // classes=2 ignores the third column, including the large padding value.
    let l = outs[1].to_f64();
    assert!((l[0] - ((1.0f64).exp() + 1.0).ln() + 1.0).abs() < 1e-15);
    assert!((l[1] - 2f64.ln()).abs() < 1e-15);
}

/// Softmax sums add their terms in f64. Added one by one to an f32 sum
/// near 1, each e^-17 term here would round away and the loss would be 0.
#[test]
fn long_softmax_rows_keep_their_small_terms() {
    let n = 50_000;
    let src = format!(
        "input x: f32[1,{n}]\ninput t: i32[1]\n%x = input(x) : f32[1,{n}]\n%t = input(t) : i32[1]\n\
         %p = softmax(%x) : f32[1,{n}]\n%l = softmax_xent(%x, %t, classes={n}) : f32[1]\n\
         output p = %p\noutput l = %l\n"
    );
    let g = text::parse(&src).unwrap();
    let mut env = Env::<f32>::new(&g, 0);
    let mut x = vec![-17.0; n];
    x[0] = 0.0;
    env.set(&g, "x", Tensor::from_f64([1, n], &x)).unwrap();
    env.set(&g, "t", Tensor::from_f64([1], &[0.0])).unwrap();
    let outs = eval_graph(&g, &mut env).unwrap();
    let sum = 1.0 + (n - 1) as f64 * (-17.0f32).exp() as f64;
    assert_eq!(outs[0].data[0], (1.0 / sum) as f32);
    assert_eq!(outs[1].data[0], (sum as f32).ln());
}

#[test]
fn causal_mask_values() {
    let src = "input x: f32[1,3,3]\n%x = input(x) : f32[1,3,3]\n%o = causal_mask(%x, fill=-inf) : f32[1,3,3]\noutput o = %o\n";
    let x: Vec<f64> = (1..=9).map(f64::from).collect();
    let n = f64::NEG_INFINITY;
    assert_eq!(
        eval(src, &[("x", &x)]),
        [1.0, n, n, 4.0, 5.0, n, 7.0, 8.0, 9.0]
    );
    // A window of 2 keeps each row's last 2 columns up to its own.
    let src = src.replace("fill=-inf)", "fill=-inf, window=2)");
    assert_eq!(
        eval(&src, &[("x", &x)]),
        [1.0, n, n, 4.0, 5.0, n, n, 8.0, 9.0]
    );
}

#[test]
fn casts_round_to_storage() {
    let src = "input x: f32[4]\n%x = input(x) : f32[4]\n%b = cast(%x) : bf16[4]\n%i = cast(%x) : i32[4]\n\
               %z = const(0.0) : f32[4]\n%c = gt(%x, %z) : bool[4]\n%w = where(%c, %x, %z) : f32[4]\n\
               output b = %b\noutput i = %i\noutput w = %w\n";
    let g = text::parse(src).unwrap();
    let mut env = Env::<f64>::new(&g, 0);
    env.set(
        &g,
        "x",
        Tensor::from_f64([4], &[1.0 + 1.0 / 512.0, -2.7, 3e10, f64::NAN]),
    )
    .unwrap();
    let outs = eval_graph(&g, &mut env).unwrap();
    assert_eq!(outs[0].to_f64()[..3], [1.0, -2.703125, 30064771072.0]);
    assert_eq!(outs[1].to_f64()[..3], [1.0, -2.0, 2147483647.0]);
    assert_eq!(outs[1].to_f64()[3], 0.0);
    assert_eq!(outs[2].to_f64()[..3], [1.0 + 1.0 / 512.0, 0.0, 3e10]);
}

/// The fused backward ops are the exact vector-Jacobian products of their
/// forward ops: check each against central differences.
#[test]
fn backward_ops_match_central_differences() {
    let src = "input x: f32[2,4]\ninput t: i32[2]\ninput dy: f32[2,4]\ninput dl: f32[2]\n\
               %x = input(x) : f32[2,4]\n%t = input(t) : i32[2]\n%dy = input(dy) : f32[2,4]\n%dl = input(dl) : f32[2]\n\
               %y = softmax(%x) : f32[2,4]\n%dx = softmax_bwd(%y, %dy) : f32[2,4]\n\
               %l = softmax_xent(%x, %t, classes=3) : f32[2]\n%dlx = softmax_xent_bwd(%x, %t, %dl, classes=3) : f32[2,4]\n\
               %s = slice(%x, start=[0,1], end=[2,3]) : f32[2,2]\n\
               output y = %y\noutput dx = %dx\noutput l = %l\noutput dlx = %dlx\noutput s = %s\n";
    let g = text::parse(src).unwrap();
    let mut env = Env::<f64>::new(&g, 0);
    let x = [0.3, -1.2, 0.8, 2.0, -0.4, 0.1, 1.5, -0.7];
    let dy = [0.5, -0.25, 1.0, 0.75, -1.5, 0.2, 0.3, 0.9];
    env.set(&g, "x", Tensor::from_f64([2, 4], &x)).unwrap();
    env.set(&g, "t", Tensor::from_f64([2], &[2.0, 0.0]))
        .unwrap();
    env.set(&g, "dy", Tensor::from_f64([2, 4], &dy)).unwrap();
    env.set(&g, "dl", Tensor::from_f64([2], &[0.7, -1.3]))
        .unwrap();
    let vals = eval_nodes(&g, &env).unwrap();
    let x_leaf = g.lookup("x").unwrap();
    let tol = Tolerance::default();

    let cot = Tensor::from_f64([2, 4], &dy);
    let analytic = vals[g.output("dx").unwrap().index()].to_f64();
    let r = gradcheck::check(
        &g,
        &env,
        g.output("y").unwrap(),
        &cot,
        x_leaf,
        &analytic,
        None,
        tol,
    )
    .unwrap();
    assert!(r.passed, "softmax_bwd: {r:?}");

    let cot = Tensor::from_f64([2], &[0.7, -1.3]);
    let analytic = vals[g.output("dlx").unwrap().index()].to_f64();
    let r = gradcheck::check(
        &g,
        &env,
        g.output("l").unwrap(),
        &cot,
        x_leaf,
        &analytic,
        None,
        tol,
    )
    .unwrap();
    assert!(r.passed, "softmax_xent_bwd: {r:?}");
    assert_eq!(analytic[3], 0.0);
    assert_eq!(analytic[7], 0.0);

    // pad is the adjoint of slice.
    let cot = Tensor::from_f64([2, 2], &[1.0, 2.0, 3.0, 4.0]);
    let r = gradcheck::check(
        &g,
        &env,
        g.output("s").unwrap(),
        &cot,
        x_leaf,
        &[0.0, 1.0, 2.0, 0.0, 0.0, 3.0, 4.0, 0.0],
        None,
        tol,
    )
    .unwrap();
    assert!(r.passed, "slice: {r:?}");
}

#[test]
fn split_params_read_and_write_the_parent() {
    let src = "param w: f32[2,3] = [1, 2, 3, 4, 5, 6]\nparam w.1: f32[3] = w[1]\n\
               %a = param(w.1) : f32[3]\n%b = neg(%a) : f32[3]\noutput a = %a\nupdate w.1 = %b\n";
    let g = text::parse(src).unwrap();
    let mut env = Env::<f64>::new(&g, 0);
    let outs = eval_graph(&g, &mut env).unwrap();
    assert_eq!(outs[0].to_f64(), [4.0, 5.0, 6.0]);
    assert_eq!(
        env.get(&g, Leaf::Param(0)).unwrap().to_f64(),
        [1.0, 2.0, 3.0, -4.0, -5.0, -6.0]
    );
}

#[test]
fn unbound_input_is_an_error() {
    let g = text::parse(MLP).unwrap();
    let mut env = Env::<f64>::new(&g, 0);
    assert_eq!(
        eval_graph(&g, &mut env).unwrap_err().0,
        "input `x` is not bound"
    );
}

/// `decay_mul` is the product with the matrix its docs define, and
/// `decay_solve` inverts it without the diagonal.
#[test]
fn decay_ops_are_products_and_solves() {
    const N: usize = 2;
    const T: usize = 5;
    const K: usize = 3;
    const V: usize = 4;
    let g = text::parse(
        "input a: f32[2,5,3]\ninput b: f32[2,5,3]\ninput x: f32[2,5,4]\ninput g: f32[2,5]\n\
         %a = input(a) : f32[2,5,3]\n%b = input(b) : f32[2,5,3]\n\
         %x = input(x) : f32[2,5,4]\n%g = input(g) : f32[2,5]\n\
         %y = decay_mul(%a, %b, %x, %g) : f32[2,5,4]\n\
         %e = decay_solve(%a, %b, %x, %g) : f32[2,5,4]\n\
         output y = %y\noutput e = %e\n",
    )
    .unwrap();
    let wave = |n: usize, f: f64| -> Vec<f64> { (0..n).map(|i| (i as f64 * f).sin()).collect() };
    let (a, b) = (wave(N * T * K, 0.7), wave(N * T * K, 1.3));
    let (x, d) = (wave(N * T * V, 2.1), wave(N * T, 0.9));
    let d: Vec<f64> = d.iter().map(|v| -v.abs()).collect();
    let mut env = Env::<f64>::new(&g, 0);
    env.set(&g, "a", Tensor::from_f64([N, T, K], &a)).unwrap();
    env.set(&g, "b", Tensor::from_f64([N, T, K], &b)).unwrap();
    env.set(&g, "x", Tensor::from_f64([N, T, V], &x)).unwrap();
    env.set(&g, "g", Tensor::from_f64([N, T], &d)).unwrap();
    let out = eval_graph(&g, &mut env).unwrap();
    let (y, e) = (&out[0].data, &out[1].data);
    let m = |n: usize, t: usize, i: usize| {
        let decay: f64 = d[n * T + i + 1..=n * T + t].iter().sum();
        let dot: f64 = (0..K)
            .map(|k| a[(n * T + t) * K + k] * b[(n * T + i) * K + k])
            .sum();
        decay.exp() * dot
    };
    for (n, t, v) in (0..N * T * V).map(|j| (j / (T * V), j / V % T, j % V)) {
        let at = |i: usize| (n * T + i) * V + v;
        let want: f64 = (0..=t).map(|i| m(n, t, i) * x[at(i)]).sum();
        assert!((y[at(t)] - want).abs() < 1e-12, "{} vs {want}", y[at(t)]);
        let back: f64 = e[at(t)] + (0..t).map(|i| m(n, t, i) * e[at(i)]).sum::<f64>();
        assert!((back - x[at(t)]).abs() < 1e-12, "{back} vs {}", x[at(t)]);
    }
}

fn all_ops<F: Float>() -> Vec<Tensor<F>> {
    let g = text::parse(include_str!("../../frugl-ir/tests/all_ops.fgir")).unwrap();
    let mut env = Env::<F>::new(&g, 7);
    let idx = [4.0, 0.0, 2.0, 1.0, 1.0, 3.0];
    env.set(&g, "idx", Tensor::from_f64([2, 3], &idx)).unwrap();
    env.set(
        &g,
        "tgt",
        Tensor::from_f64([2, 3], &[0.0, 2.0, 1.0, 1.0, 0.0, 2.0]),
    )
    .unwrap();
    env.set(&g, "lr", Tensor::from_f64([], &[0.1])).unwrap();
    eval_graph(&g, &mut env).unwrap()
}

#[test]
fn every_op_evaluates_in_f32_and_f64() {
    let (a, b) = (all_ops::<f32>(), all_ops::<f64>());
    for (x, y) in a.iter().zip(&b) {
        assert_eq!(x.shape, y.shape);
        for (p, q) in x.data.iter().zip(&y.data) {
            assert!(p.is_finite() && q.is_finite());
            assert!((f64::from(*p) - q).abs() < 1e-5, "{p} vs {q}");
        }
    }
}

/// `y = dropout(x)` of `n` elements at the step in the scalar `t`, in the
/// run whose seed is in the scalar `r`.
fn dropout_graph(n: usize, p: f64, seed: u32) -> Graph {
    text::parse(&format!(
        "input x: f32[{n}]\nscalar t\nscalar r\n\
         %x = input(x) : f32[{n}]\n%t = scalar(t) : f32[]\n%r = scalar(r) : f32[]\n\
         %y = dropout(%x, %t, %r, p={p:?}, seed={seed}) : f32[{n}]\n\
         output y = %y\n"
    ))
    .unwrap()
}

/// The output of `g` on `x` at the step and run seed `at`.
fn dropout_at<F: Float>(g: &Graph, x: &[f64], at: Option<[f64; 2]>) -> Vec<F> {
    let mut env = Env::<F>::new(g, 0);
    env.set(g, "x", Tensor::from_f64([x.len()], x)).unwrap();
    if let Some([t, r]) = at {
        env.set(g, "t", Tensor::from_f64([], &[t])).unwrap();
        env.set(g, "r", Tensor::from_f64([], &[r])).unwrap();
    }
    eval_graph(g, &mut env).unwrap().remove(0).data
}

/// Kept elements are `x / (1 - p)` and the others 0. The mask is the same
/// in f32 and f64 and when the step is run again. It changes with the
/// step, with the seed and with the run's seed.
#[test]
fn dropout_masks_by_seed_and_step() {
    const N: usize = 4096;
    let x: Vec<f64> = (0..N).map(|i| 1.0 + i as f64).collect();
    let g = dropout_graph(N, 0.75, 7);
    let mask = |g: &Graph, t: f64, r: f64| -> Vec<bool> {
        let y = dropout_at::<f32>(g, &x, Some([t, r]));
        for (i, (&y, &x)) in y.iter().zip(&x).enumerate() {
            assert!(y == 0.0 || y == x as f32 * 4.0, "y[{i}] = {y}");
        }
        y.iter().map(|&v| v != 0.0).collect()
    };
    let m1 = mask(&g, 1.0, 0.0);
    assert_eq!(m1, mask(&g, 1.0, 0.0));
    let wide: Vec<bool> = dropout_at::<f64>(&g, &x, Some([1.0, 0.0]))
        .iter()
        .map(|&v| v != 0.0)
        .collect();
    assert_eq!(m1, wide);
    let differ = |a: &[bool], b: &[bool]| a.iter().zip(b).filter(|(a, b)| a != b).count();
    // Two independent masks differ at 2 * 0.25 * 0.75 of the elements.
    let others = [
        mask(&g, 2.0, 0.0),
        mask(&dropout_graph(N, 0.75, 8), 1.0, 0.0),
        mask(&g, 1.0, 1.0),
        // Seed 6 in run 1 is not seed 7 in run 0.
        mask(&dropout_graph(N, 0.75, 6), 1.0, 1.0),
    ];
    for other in others {
        let d = differ(&m1, &other) as f64 / N as f64;
        assert!((d - 0.375).abs() < 0.03, "{d}");
    }
}

/// On a million elements the kept fraction is within five standard
/// deviations of `1 - p`.
#[test]
fn dropout_keeps_one_minus_p() {
    const N: usize = 1 << 20;
    let x = vec![1.0; N];
    for (p, seed) in [(0.1, 1), (0.5, 2), (0.9, 3)] {
        let y = dropout_at::<f32>(&dropout_graph(N, p, seed), &x, Some([3.0, 4.0]));
        let kept = y.iter().filter(|&&v| v != 0.0).count() as f64 / N as f64;
        let sd = (p * (1.0 - p) / N as f64).sqrt();
        assert!((kept - (1.0 - p)).abs() < 5.0 * sd, "p = {p}: kept {kept}");
        // The mean stays close to that of the input.
        let mean = y.iter().map(|&v| v as f64).sum::<f64>() / N as f64;
        assert!((mean - 1.0).abs() < 5.0 * sd / (1.0 - p), "p = {p}: {mean}");
    }
}

/// With `p = 0` and in the evaluation form with any `p`, the output has
/// the bits of the input. The evaluation form does not read the step.
#[test]
fn dropout_is_identity_with_p_zero_and_in_eval_mode() {
    let x = [1.5, -0.0, 0.0, -3.25, 1e-40, f64::INFINITY, 0.1, 7.0];
    let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    let want = bits(&x.map(|v| v as f32));
    for t in [1.0, 2.0, 1e9] {
        let y = dropout_at::<f32>(&dropout_graph(x.len(), 0.0, 5), &x, Some([t, 2.0]));
        assert_eq!(bits(&y), want);
    }
    let train = dropout_graph(x.len(), 0.5, 5);
    assert_ne!(bits(&dropout_at::<f32>(&train, &x, Some([1.0, 0.0]))), want);
    let eval = train.eval_mode();
    assert_eq!(bits(&dropout_at::<f32>(&eval, &x, None)), want);
}

#[test]
fn values_that_cannot_be_allocated_are_an_error() {
    let param = |n: usize| {
        let src = format!("param w: f32[{n}] = zeros\n%w = param(w) : f32[{n}]\noutput w = %w\n");
        text::parse(&src).unwrap()
    };
    let e = Env::<f32>::try_new(&param(1 << 59), 0).unwrap_err();
    assert_eq!(
        e.0,
        "cannot allocate 2305843009213693952 bytes for the params and states of the program"
    );
    let no_computer = "the program needs more memory than a computer can address";
    let e = Env::<f64>::try_new(&param(1 << 60), 0).unwrap_err();
    assert_eq!(e.0, no_computer);
    assert!(Env::<f64>::try_new(&param(4), 0).is_ok());

    // The scalar is there, but no value of its size.
    let wide = |n: usize, m: usize| {
        let src = format!(
            "scalar s\n%s = scalar(s) : f32[]\n%w = broadcast(%s) : f32[{n}]\n\
             %v = broadcast(%s) : f32[{m}]\noutput w = %w\noutput v = %v\n"
        );
        let g = text::parse(&src).unwrap();
        let mut env = Env::<f32>::new(&g, 0);
        env.set(&g, "s", Tensor::from_f64([], &[1.0])).unwrap();
        eval_graph(&g, &mut env).map_err(|e| e.0)
    };
    assert!(wide(2, 3).is_ok());
    let e = wide(1 << 59, 1).unwrap_err();
    assert!(e.starts_with("cannot allocate 23058430092136939"), "{e}");
    assert!(e.ends_with(" bytes for the values of the program"), "{e}");
    assert_eq!(wide(1 << 60, 1 << 60).unwrap_err(), no_computer);
}

/// f32 has only every second whole number above 2^24. The interpreter in f32
/// computes with those and stops at the others.
#[test]
fn an_i32_that_f32_would_round_is_an_error() {
    fn run<F: Float>(constant: f64, input: f64) -> Result<f64, String> {
        let src = format!(
            "input a: i32[1]\n%a = input(a) : i32[1]\n%c = const({constant}) : i32[1]\n\
             %e = eq(%a, %c) : bool[1]\n%f = cast(%e) : f32[1]\noutput f = %f\n"
        );
        let g = text::parse(&src).unwrap();
        let mut env = Env::<F>::new(&g, 0);
        env.set_f64(&g, "a", [1], &[input]).map_err(|e| e.0)?;
        Ok(eval_graph(&g, &mut env).map_err(|e| e.0)?[0].data[0].to_f64())
    }
    for (c, a, same) in [(2e7, 2e7, 1.0), (-2147483648.0, 16777216.0, 0.0)] {
        assert_eq!(run::<f32>(c, a), Ok(same));
        assert_eq!(run::<f64>(c, a), Ok(same));
    }
    assert_eq!(run::<f64>(16777217.0, 16777216.0), Ok(0.0));
    for (c, a, what) in [
        (16777217.0, 1.0, "%1 is 16777217, "),
        (1.0, 16777217.0, "`a` holds 16777217, "),
    ] {
        let want = format!("{what}which the interpreter in f32 would round: run it with `--f64`");
        assert_eq!(run::<f32>(c, a), Err(want));
    }
    // A cast to f32 rounds it anyway.
    let src = "input a: i32[1]\n%a = input(a) : i32[1]\n%f = cast(%a) : f32[1]\noutput f = %f\n";
    let g = text::parse(src).unwrap();
    let mut env = Env::<f32>::new(&g, 0);
    env.set_f64(&g, "a", [1], &[16777217.0]).unwrap();
    assert_eq!(eval_graph(&g, &mut env).unwrap()[0].data, [16777216.0]);
}

/// i32 `add`, `sub` and `mul` wrap modulo 2^32.
#[test]
fn i32_add_sub_and_mul_wrap() {
    let src = "input a: i32[4]\ninput b: i32[4]\n\
               %a = input(a) : i32[4]\n%b = input(b) : i32[4]\n\
               %s = add(%a, %b) : i32[4]\n%d = sub(%a, %b) : i32[4]\n\
               %p = mul(%a, %b) : i32[4]\n\
               output s = %s\noutput d = %d\noutput p = %p\n";
    let g = text::parse(src).unwrap();
    let mut env = Env::<f64>::new(&g, 0);
    env.set_f64(&g, "a", [4], &[3.0, -4.0, 2147483647.0, -2147483648.0])
        .unwrap();
    env.set_f64(&g, "b", [4], &[5.0, 7.0, 1.0, 1.0]).unwrap();
    let out = eval_graph(&g, &mut env).unwrap();
    assert_eq!(out[0].to_f64(), [8.0, 3.0, -2147483648.0, -2147483647.0]);
    assert_eq!(out[1].to_f64(), [-2.0, -11.0, 2147483646.0, 2147483647.0]);
    assert_eq!(out[2].to_f64(), [15.0, -28.0, 2147483647.0, -2147483648.0]);
}

/// A step holds a value only until its last reader has it: 64 values of 8 MiB
/// that follow from each other never lie in memory together.
#[test]
#[cfg(target_os = "linux")]
fn a_value_goes_after_its_last_reader() {
    let resident = || {
        let status = std::fs::read_to_string("/proc/self/status").unwrap();
        let line = status.lines().find(|l| l.starts_with("VmRSS:")).unwrap();
        (line.split_whitespace().nth(1).unwrap().parse::<usize>()).unwrap() >> 10
    };
    let ty = "f32[1048576]";
    let chain: String = (0..64)
        .map(|i| format!("%n{} = neg(%n{i}) : {ty}\n", i + 1))
        .collect();
    let src = format!("input x: {ty}\n%n0 = input(x) : {ty}\n{chain}output y = %n64\n");
    let g = text::parse(&src).unwrap();
    let mut env = Env::<f64>::new(&g, 0);
    env.set(&g, "x", Tensor::from_f64([1 << 20], &vec![1.5; 1 << 20]))
        .unwrap();
    let (before, mut most) = (resident(), 0);
    let step = frugl_interp::eval_graph_while(&g, &mut env, || {
        most = most.max(resident());
        true
    });
    assert_eq!(step.unwrap().unwrap()[0].data[7], 1.5);
    assert!(
        most < before + 128,
        "{before} MiB before and {most} at most"
    );
}
