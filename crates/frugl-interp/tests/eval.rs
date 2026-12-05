use frugl_interp::gradcheck::{self, Tolerance};
use frugl_interp::{Env, Float, Tensor, eval_graph, eval_nodes};
use frugl_ir::{Graph, Leaf, text};

const MLP: &str = include_str!("../../../examples/mlp.fgir");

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
    // db2 = sum over rows of d / 2, and b2 <- b2 - 0.5 * db2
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
