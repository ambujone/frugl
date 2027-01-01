//! Every VJP rule against central differences in f64, at random small
//! shapes and values.

use frugl_autodiff::{grad, hvp, vjp};
use frugl_interp::gradcheck::{self, Tolerance};
use frugl_interp::{Env, Tensor, eval_nodes};
use frugl_ir::{BinaryOp, DType, Graph, Leaf, NodeId, Op, Phase, UnaryOp, text};

/// SplitMix64, for reproducible test values.
struct Rng(u64);

impl Rng {
    fn uniform(&mut self, lo: f64, hi: f64) -> f64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        lo + (hi - lo) * ((z >> 11) as f64 / (1u64 << 53) as f64)
    }
}

/// Binds every input of `g` to random values: floats from `(-1, 1)` and
/// integers from `0..n`, unless `ranges` gives `(name, lo, hi)`.
fn random_env(g: &Graph, ranges: &[(&str, f64, f64)], seed: u64) -> Env<f64> {
    let mut rng = Rng(seed);
    let mut env = Env::new(g, seed);
    for input in &g.inputs {
        let (lo, hi) = ranges
            .iter()
            .find(|r| r.0 == input.name)
            .map_or((-1.0, 1.0), |r| (r.1, r.2));
        let vals: Vec<f64> = (0..input.ty.elems())
            .map(|_| {
                let v = rng.uniform(lo, hi);
                if input.ty.dtype == DType::I32 {
                    v.floor()
                } else {
                    v
                }
            })
            .collect();
        env.set(
            g,
            &input.name,
            Tensor::from_f64(input.ty.shape.clone(), &vals),
        )
        .unwrap();
    }
    env
}

/// Checks the VJP of output `y` of `src` with respect to every float input,
/// for a random cotangent, and then the VJPs of those gradients with respect
/// to every float input and the cotangent. Returns the largest relative error
/// of the first.
fn check(name: &str, src: &str, ranges: &[(&str, f64, f64)]) -> f64 {
    let mut g = text::parse(src).unwrap_or_else(|e| panic!("{name}: {e}"));
    let y = g.output("y").unwrap();
    let wrt: Vec<Leaf> = (0..g.inputs.len() as u32)
        .filter(|&i| g.inputs[i as usize].ty.dtype.is_float())
        .map(Leaf::Input)
        .collect();
    let forward = g.nodes.len();
    let dy = g.add_input("dy", g.ty(y).clone());
    let seed = g.op(Op::Input(dy), &[]);
    let grads = vjp(&mut g, y, seed, &wrt).unwrap_or_else(|e| panic!("{name}: {e}"));
    g.validate().unwrap_or_else(|e| panic!("{name}: {e:?}"));
    for n in &g.nodes[forward + 1..] {
        assert_eq!(n.origin.phase, Phase::Backward, "{name}");
        assert!(n.origin.scope.starts_with("bwd/"), "{name}");
    }

    let mut again = wrt.clone();
    again.push(Leaf::Input(dy));
    let mut seconds = Vec::new();
    for (k, d) in grads.iter().enumerate() {
        let d = d.unwrap_or_else(|| panic!("{name}: no gradient for {:?}", wrt[k]));
        let u = g.add_input(&format!("u{k}"), g.ty(d).clone());
        let seed = g.op(Op::Input(u), &[]);
        let dd = vjp(&mut g, d, seed, &again).unwrap_or_else(|e| panic!("{name}: {e}"));
        seconds.push((d, Leaf::Input(u), dd));
    }
    g.validate().unwrap_or_else(|e| panic!("{name}: {e:?}"));

    let env = random_env(&g, ranges, 1);
    let cot = env.get(&g, Leaf::Input(dy)).unwrap();
    let vals = eval_nodes(&g, &env).unwrap();
    for (d, u, dd) in seconds {
        let cot = env.get(&g, u).unwrap();
        for (&w, dd) in again.iter().zip(dd) {
            // A leaf that the gradient does not depend on has derivative 0.
            let analytic = match dd {
                Some(dd) => vals[dd.index()].to_f64(),
                None => vec![0.0; g.leaf_type(w).unwrap().elems()],
            };
            let tol = Tolerance::default();
            let r = gradcheck::check(&g, &env, d, &cot, w, &analytic, None, tol).unwrap();
            assert!(r.passed, "{name}: {d} again wrt {w:?}: {r:?}");
        }
    }
    let mut worst = 0.0f64;
    for (&w, d) in wrt.iter().zip(&grads) {
        let wname = g.leaf_name(w).unwrap();
        let d = d.unwrap_or_else(|| panic!("{name}: no gradient for {wname}"));
        let analytic = vals[d.index()].to_f64();
        let r =
            gradcheck::check(&g, &env, y, &cot, w, &analytic, None, Tolerance::default()).unwrap();
        assert!(r.passed, "{name} wrt {wname}: {r:?}");
        worst = worst.max(r.max_rel_err);
    }
    eprintln!("gradcheck {name}: max rel err {worst:.1e}");
    worst
}

/// A graph with float inputs `decls`, the node lines `body` and output `%y`.
fn graph(decls: &[(&str, &str)], body: &str) -> String {
    let mut s = String::new();
    for (name, ty) in decls {
        s += &format!("input {name}: {ty}\n");
    }
    for (name, ty) in decls {
        s += &format!("%{name} = input({name}) : {ty}\n");
    }
    s + body + "\noutput y = %y\n"
}

#[test]
fn unary_ops() {
    for u in UnaryOp::ALL {
        let lo = match u {
            UnaryOp::Log | UnaryOp::Sqrt | UnaryOp::Rsqrt | UnaryOp::Recip => 0.3,
            _ => -1.0,
        };
        let src = graph(
            &[("x", "f32[2,3]")],
            &format!("%y = {}(%x) : f32[2,3]", u.name()),
        );
        check(u.name(), &src, &[("x", lo, 2.0)]);
    }
}

/// Dropout scales the kept elements and zeroes the others and so does its
/// gradient, which is the same op on `dy`: it makes the mask again from
/// the seeds and the step and reads no forward value.
#[test]
fn dropout() {
    let src = "input x: f32[4,6]\n\
        %x = input(x) : f32[4,6]\n\
        %t = const(3.0) : f32[]\n\
        %r = const(5.0) : f32[]\n\
        %y = dropout(%x, %t, %r, p=0.4, seed=11) : f32[4,6]\n\
        output y = %y\n";
    check("dropout", src, &[]);

    let mut g = text::parse(src).unwrap();
    let (y, t, r) = (g.output("y").unwrap(), NodeId(1), NodeId(2));
    let forward = g.nodes.len();
    let seed = g.op_typed(Op::Const(1.0), &[], g.ty(y).clone());
    let d = vjp(&mut g, y, seed, &[Leaf::Input(0)]).unwrap()[0].unwrap();
    assert_eq!(d.index(), forward + 1);
    assert_eq!(g.node(d).op, g.node(y).op);
    assert_eq!(g.node(d).args, [seed, t, r]);
    // The gradient is 1 / (1 - p) where the output is kept and 0 elsewhere.
    // Both happen.
    let env = random_env(&g, &[], 2);
    let vals = eval_nodes(&g, &env).unwrap();
    let (yv, dv) = (vals[y.index()].to_f64(), vals[d.index()].to_f64());
    for (y, d) in yv.iter().zip(&dv) {
        assert_eq!(*d, if *y != 0.0 { 1.0 / 0.6 } else { 0.0 });
    }
    let kept = dv.iter().filter(|&&d| d != 0.0).count();
    assert!(kept > 6 && kept < 22, "{kept} of 24 kept");
}

#[test]
fn binary_ops() {
    let ab = [("a", "f32[3,2]"), ("b", "f32[3,2]")];
    for op in ["add", "sub", "mul", "max", "min"] {
        check(
            op,
            &graph(&ab, &format!("%y = {op}(%a, %b) : f32[3,2]")),
            &[],
        );
    }
    check(
        "div",
        &graph(&ab, "%y = div(%a, %b) : f32[3,2]"),
        &[("b", 0.5, 2.0)],
    );
    check(
        "pow",
        &graph(&ab, "%y = pow(%a, %b) : f32[3,2]"),
        &[("a", 0.5, 2.0), ("b", -1.5, 1.5)],
    );
    // The NaN rule: max(NaN, b) is b, so b takes the gradient.
    let mut g = text::parse(&graph(&ab, "%y = max(%a, %b) : f32[3,2]")).unwrap();
    let y = g.output("y").unwrap();
    let seed = g.op_typed(Op::Const(1.0), &[], g.ty(y).clone());
    let d = vjp(&mut g, y, seed, &[Leaf::Input(0), Leaf::Input(1)]).unwrap();
    let mut env = Env::<f64>::new(&g, 0);
    let nan = f64::NAN;
    env.set(
        &g,
        "a",
        Tensor::from_f64([3, 2], &[nan, 1.0, 2.0, 2.0, 0.0, nan]),
    )
    .unwrap();
    env.set(
        &g,
        "b",
        Tensor::from_f64([3, 2], &[1.0, nan, 2.0, 3.0, -1.0, nan]),
    )
    .unwrap();
    let vals = eval_nodes(&g, &env).unwrap();
    // Each gets half on a tie. Where both are NaN, a gets it, as in PyTorch.
    assert_eq!(
        vals[d[0].unwrap().index()].to_f64(),
        [0.0, 1.0, 0.5, 0.0, 1.0, 1.0]
    );
    assert_eq!(
        vals[d[1].unwrap().index()].to_f64(),
        [1.0, 0.0, 0.5, 1.0, 0.0, 0.0]
    );
}

/// At a tie with a constant `x` gets half, on either side of the op.
#[test]
fn max_and_min_of_a_constant() {
    for (op, slope) in [("max", [0.0, 0.5, 1.0]), ("min", [1.0, 0.5, 0.0])] {
        for args in ["%x, %c", "%c, %x"] {
            let body = format!("%c = const(0.0) : f32[3]\n%y = {op}({args}) : f32[3]");
            let mut g = text::parse(&graph(&[("x", "f32[3]")], &body)).unwrap();
            let y = g.output("y").unwrap();
            let one = g.op_typed(Op::Const(1.0), &[], g.ty(y).clone());
            let d = vjp(&mut g, y, one, &[Leaf::Input(0)]).unwrap()[0].unwrap();
            let mut env = Env::<f64>::new(&g, 0);
            env.set(&g, "x", Tensor::from_f64([3], &[-1.0, 0.0, 1.0]))
                .unwrap();
            let vals = eval_nodes(&g, &env).unwrap();
            assert_eq!(vals[d.index()].to_f64(), slope, "{op}({args})");
        }
    }
}

/// `x^z` is 1 for `z` = 0 whatever `x` is, so its slope there is 0 and not
/// the NaN of `0 * 0^-1`.
#[test]
fn pow_of_zero_to_the_zero_is_flat() {
    let src = graph(
        &[("a", "f32[4]"), ("b", "f32[4]")],
        "%p = pow(%a, %b) : f32[4]\n%y = reduce_sum(%p, axes=[0]) : f32[]",
    );
    let mut g = text::parse(&src).unwrap();
    let y = g.output("y").unwrap();
    let d = grad(&mut g, y, &[Leaf::Input(0)]).unwrap()[0].unwrap();
    let mut env = Env::<f64>::new(&g, 1);
    env.set(&g, "a", Tensor::from_f64([4], &[0.0, 0.0, 2.0, 3.0]))
        .unwrap();
    env.set(&g, "b", Tensor::from_f64([4], &[0.0, 1.0, 0.0, 2.0]))
        .unwrap();
    let vals = eval_nodes(&g, &env).unwrap();
    assert_eq!(vals[d.index()].to_f64(), [0.0, 1.0, 0.0, 6.0]);
}

/// The slope of `x^z` in `z` is `x^z ln(x)`: 0 at `x` = 0 for `z` >= 0,
/// infinite for `z` < 0 and NaN for `x` < 0, as in PyTorch.
#[test]
fn pow_in_its_exponent() {
    let src = graph(
        &[("a", "f32[5]"), ("b", "f32[5]")],
        "%y = pow(%a, %b) : f32[5]",
    );
    let mut g = text::parse(&src).unwrap();
    let y = g.output("y").unwrap();
    let one = g.op_typed(Op::Const(1.0), &[], g.ty(y).clone());
    let d = vjp(&mut g, y, one, &[Leaf::Input(1)]).unwrap()[0].unwrap();
    let mut env = Env::<f64>::new(&g, 0);
    env.set(&g, "a", Tensor::from_f64([5], &[0.0, 0.0, 0.0, 1.0, -2.0]))
        .unwrap();
    env.set(&g, "b", Tensor::from_f64([5], &[0.0, 2.0, -1.0, 3.0, 2.0]))
        .unwrap();
    let d = eval_nodes(&g, &env).unwrap()[d.index()].to_f64();
    assert_eq!(d[..4], [0.0, 0.0, f64::NEG_INFINITY, 0.0]);
    assert!(d[4].is_nan());
}

#[test]
fn where_and_cast() {
    let ab = [("a", "f32[2,3]"), ("b", "f32[2,3]")];
    check(
        "where",
        &graph(
            &ab,
            "%c = lt(%a, %b) : bool[2,3]\n%y = where(%c, %a, %b) : f32[2,3]",
        ),
        &[],
    );
    check(
        "cast",
        &graph(&[("x", "f32[2,3]")], "%y = cast(%x) : f32[2,3]"),
        &[],
    );
    // Rounding to bf16 has no useful numeric derivative, so check the
    // structure: the gradient is cast back to f32.
    let src = graph(&[("x", "f32[2]")], "%y = cast(%x) : bf16[2]");
    let mut g = text::parse(&src).unwrap();
    let y = g.output("y").unwrap();
    let seed = g.op_typed(Op::Const(1.0), &[], g.ty(y).clone());
    let d = vjp(&mut g, y, seed, &[Leaf::Input(0)]).unwrap()[0].unwrap();
    assert_eq!(g.node(d).op, Op::Cast);
    assert_eq!(g.ty(d).dtype, DType::F32);
    // An integer cast passes no gradient.
    let src = "input i: i32[2]\ninput x: f32[2]\n%i = input(i) : i32[2]\n%x = input(x) : f32[2]\n\
               %f = cast(%i) : f32[2]\n%y = mul(%f, %x) : f32[2]\noutput y = %y\n";
    check("cast from i32", src, &[("i", -3.0, 3.0)]);
    // Integer add, sub and mul pass no gradient.
    let src = "input i: i32[2]\ninput x: f32[2]\n%i = input(i) : i32[2]\n%x = input(x) : f32[2]\n\
               %a = add(%i, %i) : i32[2]\n%s = sub(%a, %i) : i32[2]\n%m = mul(%s, %i) : i32[2]\n\
               %f = cast(%m) : f32[2]\n%y = mul(%f, %x) : f32[2]\noutput y = %y\n";
    check("i32 arithmetic", src, &[("i", -3.0, 3.0)]);
}

#[test]
fn views() {
    let x = [("x", "f32[2,3,4]")];
    check("reshape", &graph(&x, "%y = reshape(%x) : f32[6,4]"), &[]);
    check(
        "permute",
        &graph(&x, "%y = permute(%x, perm=[2,0,1]) : f32[4,2,3]"),
        &[],
    );
    check(
        "slice",
        &graph(
            &x,
            "%y = slice(%x, start=[1,0,1], end=[2,3,3]) : f32[1,3,2]",
        ),
        &[],
    );
    check(
        "pad",
        &graph(&[("x", "f32[2,2]")], "%y = pad(%x, start=[1,0]) : f32[4,3]"),
        &[],
    );
    // `a` appears twice, so its gradient adds two slices of `dy`.
    let ab = [("a", "f32[2,1,4]"), ("b", "f32[2,3,4]")];
    check(
        "concat",
        &graph(&ab, "%y = concat(%a, %b, %a, axis=1) : f32[2,5,4]"),
        &[],
    );
    let ab = [("a", "f32[1,3]"), ("b", "f32[2,3]")];
    check(
        "concat axis 0",
        &graph(&ab, "%y = concat(%b, %a, axis=0) : f32[3,3]"),
        &[],
    );
    for (from, to) in [
        ("f32[3]", "f32[2,3]"),
        ("f32[2,1]", "f32[2,3]"),
        ("f32[]", "f32[2,3]"),
        ("f32[1,3]", "f32[4,2,3]"),
        ("f32[2,1,3]", "f32[2,4,3]"),
        ("f32[2,3]", "f32[2,3]"),
    ] {
        check(
            &format!("broadcast {from} to {to}"),
            &graph(&[("x", from)], &format!("%y = broadcast(%x) : {to}")),
            &[],
        );
    }
}

#[test]
fn reductions() {
    let x = [("x", "f32[2,3,4]")];
    for op in ["reduce_sum", "reduce_max"] {
        for (attrs, ty) in [
            ("axes=[1]", "f32[2,4]"),
            ("axes=[2], keep", "f32[2,3,1]"),
            ("axes=[0,2], keep", "f32[1,3,1]"),
            ("axes=[0,1,2]", "f32[]"),
        ] {
            check(
                &format!("{op} {attrs}"),
                &graph(&x, &format!("%y = {op}(%x, {attrs}) : {ty}")),
                &[],
            );
        }
    }
}

#[test]
fn reduce_max_shares_the_gradient_of_a_tie() {
    let src = graph(
        &[("x", "f32[2,2,3]")],
        "%m = reduce_max(%x, axes=[2]) : f32[2,2]\n%y = reduce_max(%x, axes=[1,2], keep) : f32[2,1,1]",
    ) + "output m = %m\n";
    let mut g = text::parse(&src).unwrap();
    let mut env = Env::<f64>::new(&g, 0);
    let x = [1.0, 3.0, 3.0, 2.0, 2.0, 0.0, 4.0, 5.0, 5.0, 5.0, 4.0, 5.0];
    env.set(&g, "x", Tensor::from_f64([2, 2, 3], &x)).unwrap();
    let mut grads = Vec::new();
    for out in ["m", "y"] {
        let y = g.output(out).unwrap();
        let seed = g.op_typed(Op::Const(1.0), &[], g.ty(y).clone());
        grads.push(vjp(&mut g, y, seed, &[Leaf::Input(0)]).unwrap()[0].unwrap());
    }
    let vals = eval_nodes(&g, &env).unwrap();
    assert_eq!(
        vals[grads[0].index()].to_f64(),
        [0.0, 0.5, 0.5, 0.5, 0.5, 0.0, 0.0, 0.5, 0.5, 0.5, 0.0, 0.5]
    );
    assert_eq!(
        vals[grads[1].index()].to_f64(),
        [
            0.0, 0.5, 0.5, 0.0, 0.0, 0.0, 0.0, 0.25, 0.25, 0.25, 0.0, 0.25
        ]
    );
}

/// bf16 has no 257, so the number of equal maximums is counted in f32.
#[test]
fn a_tie_of_many_bf16_values_is_counted_exactly() {
    let src = graph(
        &[("x", "bf16[257]")],
        "%y = reduce_max(%x, axes=[0]) : bf16[]",
    );
    let mut g = text::parse(&src).unwrap();
    let mut env = Env::<f32>::new(&g, 0);
    env.set(&g, "x", Tensor::from_f64([257], &[0.0; 257]))
        .unwrap();
    let y = g.output("y").unwrap();
    let seed = g.op_typed(Op::Const(1.0), &[], g.ty(y).clone());
    let d = vjp(&mut g, y, seed, &[Leaf::Input(0)]).unwrap()[0].unwrap();
    let got = eval_nodes(&g, &env).unwrap()[d.index()].to_f64();
    // The bf16 next to 1/257 and not 1/256.
    assert_eq!(got, [0.0038909912109375; 257]);
}

#[test]
fn matmul_flags_and_batching() {
    // (a type, b type, flags, result type) covering all transpose flags, a
    // shared rank-2 operand on either side and batched operands.
    let cases = [
        ("f32[2,3]", "f32[3,4]", "", "f32[2,4]"),
        ("f32[3,2]", "f32[3,4]", ", ta", "f32[2,4]"),
        ("f32[2,3]", "f32[4,3]", ", tb", "f32[2,4]"),
        ("f32[3,2]", "f32[4,3]", ", ta, tb", "f32[2,4]"),
        ("f32[2,2,3]", "f32[2,3,4]", "", "f32[2,2,4]"),
        ("f32[2,3,2]", "f32[2,4,3]", ", ta, tb", "f32[2,2,4]"),
        ("f32[2,3]", "f32[2,2,3,4]", "", "f32[2,2,2,4]"),
        ("f32[3,2]", "f32[2,4,3]", ", ta, tb", "f32[2,2,4]"),
        ("f32[2,2,2,3]", "f32[3,4]", "", "f32[2,2,2,4]"),
        ("f32[2,2,3]", "f32[4,3]", ", tb", "f32[2,2,4]"),
        ("f32[2,3,2]", "f32[3,4]", ", ta", "f32[2,2,4]"),
        ("f32[2,3,2]", "f32[4,3]", ", ta, tb", "f32[2,2,4]"),
    ];
    for (a, b, flags, out) in cases {
        check(
            &format!("matmul {a} {b}{flags}"),
            &graph(
                &[("a", a), ("b", b)],
                &format!("%y = matmul(%a, %b{flags}) : {out}"),
            ),
            &[],
        );
    }
}

#[test]
fn gather_and_scatter_add() {
    let src = "input t: f32[5,3]\ninput i: i32[6]\n%t = input(t) : f32[5,3]\n%i = input(i) : i32[6]\n\
               %y = gather(%t, %i, axis=0) : f32[6,3]\noutput y = %y\n";
    check("gather axis=0", src, &[("i", 0.0, 5.0)]);
    let src = "input t: f32[2,4,3]\ninput i: i32[2,3]\n%t = input(t) : f32[2,4,3]\n%i = input(i) : i32[2,3]\n\
               %y = gather(%t, %i, axis=1) : f32[2,2,3,3]\noutput y = %y\n";
    check("gather axis=1", src, &[("i", 0.0, 4.0)]);
    let src = "input s: f32[6,3]\ninput i: i32[6]\n%s = input(s) : f32[6,3]\n%i = input(i) : i32[6]\n\
               %y = scatter_add(%s, %i, axis=0) : f32[4,3]\noutput y = %y\n";
    check("scatter_add", src, &[("i", 0.0, 4.0)]);
    let src = "input s: f32[6,3]\ninput i: i32[6]\ninput a: f32[4,3]\n%s = input(s) : f32[6,3]\n\
               %i = input(i) : i32[6]\n%a = input(a) : f32[4,3]\n\
               %y = scatter_add(%s, %i, %a, axis=0) : f32[4,3]\noutput y = %y\n";
    check("scatter_add into an accumulator", src, &[("i", 0.0, 4.0)]);
}

/// A table read by a gather and by a matmul, as a tied embedding is, gets
/// one gradient: the gather's scatter_add adds to the matmul's part.
#[test]
fn tied_table_gradient_is_one_scatter_add() {
    let src = "input t: f32[5,3]\ninput i: i32[4]\n%t = input(t) : f32[5,3]\n%i = input(i) : i32[4]\n\
               %e = gather(%t, %i, axis=0) : f32[4,3]\n%y = matmul(%e, %t, tb) : f32[4,5]\n\
               output y = %y\n";
    check("tied table", src, &[("i", 0.0, 5.0)]);
    let mut g = text::parse(src).unwrap();
    let y = g.output("y").unwrap();
    let seed = g.op_typed(Op::Const(1.0), &[], g.ty(y).clone());
    let d = vjp(&mut g, y, seed, &[Leaf::Input(0)]).unwrap()[0].unwrap();
    let n = g.node(d);
    assert_eq!(n.op, Op::ScatterAdd { axis: 0, acc: true });
    assert!(matches!(g.node(n.args[2]).op, Op::MatMul { .. }));
    let big = g.ty(d).clone();
    assert!(
        !g.nodes
            .iter()
            .any(|n| n.op == Op::Binary(BinaryOp::Add) && n.ty == big)
    );
}

/// The last row and column of `x` are in no window with a stride of 2.
#[test]
fn conv2d() {
    for (stride, ty) in [(1, "f32[2,3,4,3]"), (2, "f32[2,3,2,2]")] {
        let src = graph(
            &[("x", "f32[2,2,6,4]"), ("w", "f32[3,2,3,2]")],
            &format!("%y = conv2d(%x, %w, stride={stride}) : {ty}"),
        );
        check(&format!("conv2d stride {stride}"), &src, &[]);
    }
}

#[test]
fn scans() {
    let args = [
        ("a", "f32[2,5,3]"),
        ("b", "f32[2,5,3]"),
        ("x", "f32[2,5,2]"),
        ("g", "f32[2,5]"),
    ];
    for op in ["decay_mul", "decay_solve"] {
        for flag in ["", ", reverse"] {
            let body = format!("%y = {op}(%a, %b, %x, %g{flag}) : f32[2,5,2]");
            check(
                &format!("{op}{flag}"),
                &graph(&args, &body),
                &[("g", -2.0, 0.0)],
            );
        }
    }
    // One step, and a delta rule whose keys are in both scans.
    let one = [("a", "f32[1,3]"), ("x", "f32[1,2]"), ("g", "f32[1]")];
    let body = "%y = decay_solve(%a, %a, %x, %g) : f32[1,2]";
    check("one step", &graph(&one, body), &[]);
    let delta = [
        ("q", "f32[2,6,3]"),
        ("k", "f32[2,6,3]"),
        ("beta", "f32[2,6,1]"),
        ("v", "f32[2,6,4]"),
        ("g", "f32[2,6]"),
    ];
    let body = "%bk = broadcast(%beta) : f32[2,6,3]\n%w = mul(%bk, %k) : f32[2,6,3]\n\
                %e = decay_solve(%k, %w, %v, %g) : f32[2,6,4]\n\
                %y = decay_mul(%q, %w, %e, %g) : f32[2,6,4]";
    check(
        "delta rule",
        &graph(&delta, body),
        &[("g", -3.0, 0.0), ("beta", 0.0, 1.0)],
    );
}

#[test]
fn fused_ops() {
    check(
        "softmax",
        &graph(&[("x", "f32[2,3,4]")], "%y = softmax(%x) : f32[2,3,4]"),
        &[],
    );
    check(
        "causal_mask",
        &graph(
            &[("x", "f32[2,3,3]")],
            "%y = causal_mask(%x, fill=0) : f32[2,3,3]",
        ),
        &[],
    );
    check(
        "causal_mask with a window",
        &graph(
            &[("x", "f32[2,3,3]")],
            "%y = causal_mask(%x, fill=0, window=2) : f32[2,3,3]",
        ),
        &[],
    );
    check(
        "causal_mask then softmax",
        &graph(
            &[("x", "f32[2,3,3]")],
            "%m = causal_mask(%x, fill=-inf) : f32[2,3,3]\n%y = softmax(%m) : f32[2,3,3]",
        ),
        &[],
    );
    for (lt, tt, classes) in [("f32[3,5]", "i32[3]", 4), ("f32[2,2,4]", "i32[2,2]", 4)] {
        let src = format!(
            "input x: {lt}\ninput t: {tt}\n%x = input(x) : {lt}\n%t = input(t) : {tt}\n\
             %y = softmax_xent(%x, %t, classes={classes}) : f32{}\noutput y = %y\n",
            &tt[3..]
        );
        check(
            &format!("softmax_xent {lt}"),
            &src,
            &[("t", 0.0, classes as f64), ("x", -2.0, 2.0)],
        );
    }
}

#[test]
fn gradients_of_several_consumers_are_summed() {
    let src = graph(
        &[("x", "f32[2,3]"), ("w", "f32[3]")],
        "%a = mul(%x, %x) : f32[2,3]\n%s = sin(%x) : f32[2,3]\n%wb = broadcast(%w) : f32[2,3]\n\
         %b = mul(%s, %wb) : f32[2,3]\n%c = add(%a, %b) : f32[2,3]\n%y = add(%c, %x) : f32[2,3]",
    );
    check("summed", &src, &[]);
}

#[test]
fn nodes_off_the_path_are_pruned() {
    let src = "input x: f32[3]\ninput w: f32[3]\ninput u: f32[3]\n\
               %x = input(x) : f32[3]\n%w = input(w) : f32[3]\n%u = input(u) : f32[3]\n\
               %a = mul(%x, %w) : f32[3]\n%b = exp(%u) : f32[3]\n%c = add(%b, %x) : f32[3]\n\
               %l = reduce_sum(%a, axes=[0]) : f32[]\n%d = neg(%l) : f32[]\n\
               output l = %l\noutput c = %c\noutput d = %d\n";
    let mut g = text::parse(src).unwrap();
    let before = g.nodes.len();
    let l = g.output("l").unwrap();
    let d = grad(&mut g, l, &[Leaf::Input(0), Leaf::Input(1), Leaf::Input(2)]).unwrap();
    assert!(d[0].is_some() && d[1].is_some());
    assert_eq!(d[2], None, "u does not reach the loss");
    // Seed, reshape and broadcast for the sum, then one mul per operand.
    assert_eq!(g.nodes.len() - before, 5);
    let (b, c) = (NodeId(4), g.output("c").unwrap());
    assert!(
        g.nodes[before..]
            .iter()
            .all(|n| !n.args.contains(&b) && !n.args.contains(&c))
    );
    assert!(g.validate().is_ok());

    // A loss that does not depend on any leaf adds no nodes.
    let before = g.nodes.len();
    let d = grad(&mut g, l, &[Leaf::Input(2)]).unwrap();
    assert_eq!((d[0], g.nodes.len()), (None, before));
}

/// The backward ops that the rules emit are ops of their own, so each has a
/// rule. `check` differentiates them twice here: a third derivative.
#[test]
fn backward_ops() {
    let y = "%y = softmax_bwd(%p, %d) : f32[2,3,4]";
    let args = [("p", "f32[2,3,4]"), ("d", "f32[2,3,4]")];
    check("softmax_bwd", &graph(&args, y), &[]);
    for (lt, tt, classes) in [("f32[3,5]", "i32[3]", 4), ("f32[2,2,4]", "i32[2,2]", 4)] {
        let dt = &tt[3..];
        let src = format!(
            "input x: {lt}\ninput t: {tt}\ninput d: f32{dt}\n%x = input(x) : {lt}\n\
             %t = input(t) : {tt}\n%d = input(d) : f32{dt}\n\
             %y = softmax_xent_bwd(%x, %t, %d, classes={classes}) : {lt}\noutput y = %y\n"
        );
        let ranges = [("t", 0.0, classes as f64), ("x", -2.0, 2.0)];
        check(&format!("softmax_xent_bwd {lt}"), &src, &ranges);
    }
    // At stride 2 the last row of the images is under no filter.
    let (xt, wt) = ("f32[2,2,6,4]", "f32[3,2,3,2]");
    for (stride, yt) in [(1, "f32[2,3,4,3]"), (2, "f32[2,3,2,2]")] {
        for (op, arg, at, ty) in [("input", "w", wt, xt), ("weight", "x", xt, wt)] {
            let y = format!("%y = conv2d_{op}_bwd(%d, %{arg}, stride={stride}) : {ty}");
            let src = graph(&[("d", yt), (arg, at)], &y);
            check(&format!("conv2d_{op}_bwd stride {stride}"), &src, &[]);
        }
    }
}

/// At 0 the derivative of `sqrt` is 0 and not infinite. So a sum of squares
/// that is 0 has the gradient 0 and not NaN, and the first and second
/// derivatives elsewhere are the usual ones.
#[test]
fn sqrt_at_zero() {
    let src = graph(
        &[("x", "f32[3]")],
        "%s = mul(%x, %x) : f32[3]\n%y = sqrt(%s) : f32[3]",
    );
    let mut g = text::parse(&src).unwrap();
    let y = g.output("y").unwrap();
    let one = g.op_typed(Op::Const(1.0), &[], g.ty(y).clone());
    let x = [Leaf::Input(0)];
    let d = vjp(&mut g, y, one, &x).unwrap()[0].unwrap();
    let dd = vjp(&mut g, d, one, &x).unwrap()[0].unwrap();
    let mut env = Env::<f64>::new(&g, 0);
    env.set(&g, "x", Tensor::from_f64([3], &[-2.0, 0.0, 0.5]))
        .unwrap();
    let vals = eval_nodes(&g, &env).unwrap();
    assert_eq!(vals[d.index()].to_f64(), [-1.0, 0.0, 1.0]);
    assert_eq!(vals[dd.index()].to_f64(), [0.0, 0.0, 0.0]);
}

#[test]
fn errors() {
    let src = graph(
        &[("x", "f32[2,3]"), ("v", "f32[2,1]")],
        "%i = const(0) : i32[2,1]\n%y = put_along_axis(%x, %i, %v, axis=1) : f32[2,3]\n%l = reduce_sum(%y, axes=[0,1]) : f32[]\noutput l = %l",
    );
    let mut g = text::parse(&src).unwrap();
    let y = g.output("y").unwrap();
    let e = grad(&mut g, y, &[Leaf::Input(0)]).unwrap_err();
    assert_eq!(e.to_string(), "%3: the loss must be a scalar, got f32[2,3]");
    let l = g.output("l").unwrap();
    let e = grad(&mut g, l, &[Leaf::Input(0)]).unwrap_err();
    assert_eq!(e.to_string(), "%3: no VJP rule for put_along_axis");
    let e = hvp(&mut g, l, &[Leaf::Input(0)], &[]).unwrap_err();
    assert_eq!(e.to_string(), "0 vectors for 1 leaves");
    let e = hvp(&mut g, l, &[Leaf::Input(0)], &[l]).unwrap_err();
    assert_eq!(e.to_string(), "%4: the vector is f32[] but `x` is f32[2,3]");
}
