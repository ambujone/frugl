//! Second derivatives of a whole GPT, examples/tiny at a smaller size, in
//! f64: against central differences of its gradients and against PyTorch.
//!
//! `hvp_reference.py` next to this file differentiates the same models twice
//! with the same weights, vectors and tokens in PyTorch (2.16.0, float64)
//! and prints the constants at the end: for each param three of its values
//! and a weighted sum of all of them, and the largest eigenvalue of the
//! Hessian.

use frugl_autodiff::{Optimizer, build_step, build_template_step, grad, hvp, split_params, vjp};
use frugl_interp::{Env, Tensor, eval_nodes};
use frugl_ir::{BinaryOp, Graph, Leaf, NodeId, Op, ParamSource, Persistent, ReduceOp, text};

#[allow(dead_code)] // Its `main` runs as an example.
#[path = "../examples/sharpness.rs"]
mod sharpness;

const TINY: &str = include_str!("../../../examples/tiny/tiny.frugl");

const SMALL: [(&str, &str); 4] = [
    (
        "const V = 30;  const Vp = 32;  const maxT = 16;",
        "const V = 7;  const Vp = 8;  const maxT = 5;",
    ),
    ("const C = 32; ", "const C = 8; "),
    ("const NH = 4; ", "const NH = 2; "),
    (
        "const B = 8;   const T = 16;",
        "const B = 2;   const T = 5;",
    ),
];

/// RMS norm and SiLU in place of layer norm and GELU.
const RMS_SILU_EDITS: [(&str, &str); 3] = [
    ("let xc  = x - mu;", "let xc  = x;"),
    ("  let mu  = mean(x, -1, keep);\n", ""),
    (
        "0.5 * x * (1.0 + tanh(0.7978845608 * (x + 0.044715 * x * x * x)))",
        "x * (0.5 + 0.5 * tanh(0.5 * x))",
    ),
];

fn model(edits: &[(&str, &str)]) -> frugl_front::Module {
    let mut src = TINY.to_string();
    for (from, to) in SMALL.iter().chain(edits) {
        assert!(src.contains(from), "tiny.frugl no longer has `{from}`");
        src = src.replacen(from, to, 1);
    }
    frugl_front::compile(&src)
        .unwrap_or_else(|e| panic!("{}", frugl_front::render_all(&e, "tiny", &src)))
}

/// The `n` values of `fixed` in hvp_reference.py for param `k`.
fn fixed(k: usize, n: usize, [a, b, m]: [usize; 3], scale: f64) -> Vec<f64> {
    (0..n)
        .map(|i| (((i * a + k * b) % m) as f64 - (m / 2) as f64) / scale)
        .collect()
}

const WEIGHTS: ([usize; 3], f64) = ([37, 11, 101], 128.0);
const VECTOR: ([usize; 3], f64) = ([53, 7, 97], 64.0);

fn set(g: &Graph, env: &mut Env<f64>, name: &str, vals: &[f64]) {
    let ty = g.leaf_type(g.lookup(name).unwrap()).unwrap();
    env.set(g, name, Tensor::from_f64(ty.shape, vals)).unwrap();
}

/// The root param of param `p`, its number of values and where those of `p`
/// start among them.
fn place(g: &Graph, p: u32) -> (usize, usize, usize) {
    let info = &g.params[p as usize];
    match info.source {
        ParamSource::Init(_) => (p as usize, info.ty.elems(), 0),
        ParamSource::Slice { parent, index } => {
            let n = g.params[parent as usize].ty.elems();
            (parent as usize, n, index * info.ty.elems())
        }
    }
}

/// The params that nodes can read: those without split children.
fn leaves(g: &Graph) -> Vec<u32> {
    let parents: Vec<u32> = (g.params.iter())
        .filter_map(|p| match p.source {
            ParamSource::Slice { parent, .. } => Some(parent),
            ParamSource::Init(_) => None,
        })
        .collect();
    (0..g.params.len() as u32)
        .filter(|p| !parents.contains(p))
        .collect()
}

/// Declares an input `vec.P` for each param `P` in `params` and reads it.
fn vectors(g: &mut Graph, params: &[u32]) -> Vec<NodeId> {
    let add = |&p: &u32| {
        let info = g.params[p as usize].clone();
        let v = g.add_input(&format!("vec.{}", info.name), info.ty);
        g.op(Op::Input(v), &[])
    };
    params.iter().map(add).collect()
}

/// The weights moved by `eps` times the vector, the vector and the tokens.
fn env(g: &Graph, params: &[u32], eps: f64) -> Env<f64> {
    let mut env = Env::new(g, 0);
    for &p in params {
        let (k, n, at) = place(g, p);
        let info = &g.params[p as usize];
        let own = at..at + info.ty.elems();
        let v = &fixed(k, n, VECTOR.0, VECTOR.1)[own.clone()];
        let w = &fixed(k, n, WEIGHTS.0, WEIGHTS.1)[own];
        let moved: Vec<f64> = w.iter().zip(v).map(|(w, v)| w + eps * v).collect();
        set(g, &mut env, &info.name, &moved);
        set(g, &mut env, &format!("vec.{}", info.name), v);
    }
    set_tokens(g, &mut env);
    env
}

fn set_tokens(g: &Graph, env: &mut Env<f64>) {
    for (name, a, b) in [("idx", 3, 1), ("tgt", 5, 2)] {
        let vals: Vec<f64> = (0..10).map(|i| ((i * a + b) % 7) as f64).collect();
        set(g, env, name, &vals);
    }
}

fn close(what: &str, got: f64, want: f64, rtol: f64, atol: f64) {
    let err = (got - want).abs();
    assert!(
        err <= atol + rtol * want.abs(),
        "{what}: {got} and not {want}, off by {err:e}"
    );
}

/// Compares the values of `nodes`, one for each of `params`, with a table of
/// `hvp_reference.py`, which has one row for each root param.
fn compare(g: &Graph, params: &[u32], vals: &[Vec<f64>], want: &[[f64; 4]]) {
    for (k, want) in want.iter().enumerate() {
        let mut v = Vec::new();
        for (&p, vals) in params.iter().zip(vals) {
            if place(g, p).0 == k {
                assert_eq!(place(g, p).2, v.len());
                v.extend(vals);
            }
        }
        let check = |(i, x): (usize, &f64)| x * (((i * 13) % 7) as f64 - 3.0);
        let sum = v.iter().enumerate().map(check).sum();
        let got = [v[0], v[v.len() / 2], v[v.len() - 1], sum];
        for (got, want) in got.into_iter().zip(want) {
            close(&g.params[k].name, got, *want, 1e-10, 1e-13);
        }
    }
}

/// The product of the Hessian with a vector is the change of the gradient
/// along that vector, for every element of every param, and what PyTorch
/// computes.
fn check_hvp(name: &str, edits: &[(&str, &str)], reference: &[[f64; 4]]) {
    let mut g = split_params(&model(edits).graph);
    let loss = g.output("loss").unwrap();
    let params = leaves(&g);
    let wrt: Vec<Leaf> = params.iter().map(|&p| Leaf::Param(p)).collect();
    let v = vectors(&mut g, &params);
    let hv = hvp(&mut g, loss, &wrt, &v).unwrap();
    let hv: Vec<NodeId> = hv.into_iter().map(Option::unwrap).collect();
    let d: Vec<NodeId> = (grad(&mut g, loss, &wrt).unwrap().into_iter())
        .map(Option::unwrap)
        .collect();
    g.validate().unwrap();

    let at = |eps: f64, nodes: &[NodeId]| -> Vec<Vec<f64>> {
        let vals = eval_nodes(&g, &env(&g, &params, eps)).unwrap();
        nodes.iter().map(|n| vals[n.index()].to_f64()).collect()
    };
    let hv = at(0.0, &hv);
    let eps = 1e-5;
    let (hi, lo) = (at(eps, &d), at(-eps, &d));
    let mut worst = 0.0f64;
    for (k, &p) in params.iter().enumerate() {
        let max = hv[k].iter().fold(0.0f64, |m, x| m.max(x.abs()));
        assert!(max > 0.0, "{name}: no curvature for {p}");
        for (i, &got) in hv[k].iter().enumerate() {
            let want = (hi[k][i] - lo[k][i]) / (2.0 * eps);
            let what = format!("{name} {}[{i}]", g.params[p as usize].name);
            close(&what, got, want, 1e-6, 1e-6 * max);
            worst = worst.max((got - want).abs() / max);
        }
    }
    eprintln!("{name}: at most {worst:.1e} of the largest value from central differences");
    compare(&g, &params, &hv, reference);
}

#[test]
fn hvp_of_a_gpt() {
    check_hvp("layer norm and GELU", &[], &GPT);
    check_hvp("RMS norm and SiLU", &RMS_SILU_EDITS, &RMS_SILU);
}

/// The power iteration of the example `sharpness` finds the largest
/// eigenvalue of the whole Hessian that PyTorch computes, and its direction.
#[test]
fn sharpest_direction_of_a_gpt() {
    for (edits, want) in [(&[][..], GPT_LARGEST), (&RMS_SILU_EDITS, RMS_SILU_LARGEST)] {
        let hessian = sharpness::Hessian::new(&model(edits).graph);
        let g = &hessian.g;
        let mut env = Env::new(g, 0);
        for (k, p) in g.params.iter().enumerate() {
            if let ParamSource::Init(_) = p.source {
                let w = fixed(k, p.ty.elems(), WEIGHTS.0, WEIGHTS.1);
                set(g, &mut env, &p.name, &w);
            }
        }
        set_tokens(g, &mut env);
        let (got, v, products) = hessian.sharpest(&mut env, 1e-5);
        eprintln!("largest eigenvalue {got} after {products} products");
        close("largest eigenvalue", got, want, 1e-8, 0.0);
        for (hv, v) in hessian.times(&mut env, &v).iter().zip(&v) {
            close("direction", *hv, got * v, 0.0, 1e-4);
        }
    }
}

/// The training step of the model with `sum(v * new params)` as the last
/// node, and the gradient of that for the params and for `lr`.
fn meta() -> (Graph, Vec<u32>, NodeId, Vec<NodeId>) {
    let m = model(&[]);
    let mut g = build_template_step(&m.graph, "loss", &m.step.unwrap().graph)
        .unwrap()
        .graph;
    let params = leaves(&g);
    let v = vectors(&mut g, &params);
    let mut sum = None;
    for (&p, v) in params.iter().zip(v) {
        let update = |u: &&frugl_ir::Update| u.target == Persistent::Param(p);
        let new = g.updates.iter().find(update).unwrap().value;
        let prod = g.op(Op::Binary(BinaryOp::Mul), &[new, v]);
        let all = Op::Reduce {
            op: ReduceOp::Sum,
            axes: (0..g.ty(prod).rank()).collect(),
            keep: false,
        };
        let s = g.op(all, &[prod]);
        sum = Some(match sum {
            Some(t) => g.op(Op::Binary(BinaryOp::Add), &[t, s]),
            None => s,
        });
    }
    let sum = sum.unwrap();
    let mut wrt: Vec<Leaf> = params.iter().map(|&p| Leaf::Param(p)).collect();
    wrt.push(g.lookup("lr").unwrap());
    let d = grad(&mut g, sum, &wrt).unwrap();
    let d = d.into_iter().map(Option::unwrap).collect();
    g.validate().unwrap();
    (g, params, sum, d)
}

/// The gradient through an AdamW step, which has the gradient of the loss in
/// it, against PyTorch, from optimizer states that are not 0.
#[test]
fn gradient_through_an_adamw_step() {
    let (g, params, _, d) = meta();
    let mut env = env(&g, &params, 0.0);
    set(&g, &mut env, "lr", &[3e-3]);
    set(&g, &mut env, "t", &[3.0]);
    for &p in &params {
        let (k, n, at) = place(&g, p);
        let info = &g.params[p as usize];
        let own = at..at + info.ty.elems();
        let m = &fixed(k, n, [41, 5, 89], 1024.0)[own.clone()];
        let v = &fixed(k, n, [29, 3, 83], 65536.0)[own];
        let v: Vec<f64> = v.iter().map(|v| v.abs() + 1e-4).collect();
        set(&g, &mut env, &format!("m.{}", info.name), m);
        set(&g, &mut env, &format!("v.{}", info.name), &v);
    }
    let vals = eval_nodes(&g, &env).unwrap();
    let vals: Vec<_> = d.iter().map(|d| vals[d.index()].to_f64()).collect();
    let (dlr, meta) = vals.split_last().unwrap();
    compare(&g, &params, meta, &ADAMW);
    close("lr", dlr[0], ADAMW_LR, 1e-10, 0.0);
}

/// The first step starts from states of 0, and no logit of the loss reads the
/// padding row of the embedding. So the root in the update of that row is
/// taken at 0. All gradients through the step are finite there, and
/// they are the change of the sum along the vector.
#[test]
fn gradient_through_the_first_adamw_step() {
    let (g, params, sum, d) = meta();
    let at = |eps: f64, dlr: f64| {
        let mut env = env(&g, &params, eps);
        set(&g, &mut env, "lr", &[3e-3 + dlr]);
        set(&g, &mut env, "t", &[1.0]);
        eval_nodes(&g, &env).unwrap()
    };
    let vals = at(0.0, 0.0);
    let vals: Vec<_> = d.iter().map(|d| vals[d.index()].to_f64()).collect();
    let (dlr, meta) = vals.split_last().unwrap();
    assert!(meta.iter().flatten().all(|v| v.is_finite()));
    // The step only decays the padding row: `p - lr * 0.1 * p`.
    let v = fixed(0, 64, VECTOR.0, VECTOR.1);
    for (got, v) in meta[0][56..].iter().zip(&v[56..]) {
        close("padding row", *got, v * (1.0 - 3e-3 * 0.1), 1e-14, 0.0);
    }
    let mut along = 0.0;
    for (&p, d) in params.iter().zip(meta) {
        let (k, n, at) = place(&g, p);
        let v = &fixed(k, n, VECTOR.0, VECTOR.1)[at..at + d.len()];
        along += d.iter().zip(v).map(|(d, v)| d * v).sum::<f64>();
    }
    let s = |eps, dlr| at(eps, dlr)[sum.index()].data[0];
    let eps = 1e-6;
    let change = (s(eps, 0.0) - s(-eps, 0.0)) / (2.0 * eps);
    close("along the vector", along, change, 1e-6, 0.0);
    let change = (s(0.0, eps) - s(0.0, -eps)) / (2.0 * eps);
    close("lr", dlr[0], change, 1e-6, 0.0);
}

/// At a gradient of 0 from states of 0, the first AdamW step is
/// `-lr * x / (|x| + eps)` in the gradient `x`, whose derivative at 0 is
/// `-lr / eps`. The derivative 0 of the root there gives exactly that.
#[test]
fn adamw_at_a_zero_gradient() {
    let src = "param w: f32[2] = [0.5, -1]\ninput x: f32[2]\n%w = param(w) : f32[2]\n\
               %x = input(x) : f32[2]\n%p = mul(%w, %x) : f32[2]\n\
               %l = reduce_sum(%p, axes=[0]) : f32[]\noutput loss = %l\n";
    let fwd = text::parse(src).unwrap();
    let mut g = build_step(&fwd, "loss", Optimizer::adamw()).unwrap().graph;
    let update = |u: &&frugl_ir::Update| u.target == Persistent::Param(0);
    let new = g.updates.iter().find(update).unwrap().value;
    let one = g.op_typed(Op::Const(1.0), &[], g.ty(new).clone());
    let d = vjp(&mut g, new, one, &[Leaf::Input(0)]).unwrap()[0].unwrap();
    let mut env = Env::new(&g, 0);
    let x = 1e-8;
    for (name, vals) in [("x", &[0.0, x][..]), ("lr", &[0.01]), ("t", &[1.0])] {
        set(&g, &mut env, name, vals);
    }
    let d = eval_nodes(&g, &env).unwrap()[d.index()].to_f64();
    close("at 0", d[0], -0.01 / 1e-8, 1e-12, 0.0);
    close("at eps", d[1], -0.01 / 4e-8, 1e-12, 0.0);
}

#[rustfmt::skip]
const GPT: [[f64; 4]; 16] = [
    [0.09103957374078049, -0.21504805321021414, 0.0, 1.0049424802449733],
    [0.021775447211193524, -0.03398253401435376, -0.020037196283213803, -0.12542667291555065],
    [-0.000621246793662376, 0.00022622573714842112, -0.0258963207542197, 0.0021431755391819922],
    [-0.01535466373807918, 0.0031177571707122036, -0.010240378183580846, 0.021882721372853662],
    [-8.11614403509523e-06, 3.5017889127655256e-06, -0.0062855664906278546, -0.07057359084725852],
    [-0.00020171950932011521, -3.564026010075427e-05, -0.020018232959969722, 0.10001011099494689],
    [-0.02522117039901812, 0.04181385831323691, -0.00770095490215802, 0.15102005517142952],
    [-0.07272170328837885, -0.08885853308510855, -0.009867560382684049, -0.09585585888965088],
    [-0.020547598924854305, -0.015286674865026429, -0.002490685686686398, 0.024226682699070454],
    [0.03449179358707167, -0.007165760321533441, 0.016406045045478088, -0.2245245751141094],
    [0.0044758017889488105, 0.005235873410897506, 0.001734033604441085, -0.23047110064304574],
    [0.009458013615784175, 0.018436439414606, 0.010667548518278603, -0.18792183842873045],
    [-0.0022478492737525654, -0.030462692934969216, -0.003973523074943067, -0.5093944052334594],
    [-0.09159566016692897, -0.0656130691129636, -0.0002307157819059942, 0.17340842769161083],
    [0.15456374586416852, 0.044733225004876545, 0.10250860078120061, -0.7795306893476216],
    [-0.06279897083572962, 0.029784619267974044, -0.06601277545592822, 0.2615120562249917],
];

#[rustfmt::skip]
const RMS_SILU: [[f64; 4]; 16] = [
    [0.13213593816172842, -0.20654542775279022, 0.0, 0.9487275641661057],
    [0.012813213682299228, -0.023090782578278374, -0.006012558135491244, -0.019837031891202242],
    [0.0068632925972662295, 0.0006594449040166167, -0.013493293687382283, 0.05439253929201712],
    [-0.02412502729265098, 0.0034813593582025924, -0.007070978753596505, 0.05208191147238635],
    [1.69128016347781e-05, 7.408963142439791e-06, -0.007204037115689535, -0.23090622003992797],
    [-0.00042707352534520856, -3.41642351108931e-05, -0.023694448138883235, 0.16039128437908912],
    [-0.027410076176764463, 0.04558045648144398, -0.0057307552097710796, 0.008857800796276679],
    [-0.06459376798238414, -0.0786734660996925, 0.002385198555875781, -0.10461145868716713],
    [-0.017271410527004843, -0.020683433094393, 3.3695848080829774e-05, 0.03826998366053388],
    [0.026690410637748123, -0.008818725559067608, 0.011545265296661847, -0.21261445779609675],
    [0.007826571454473448, 0.002150529433007113, 0.002132902877282477, -0.17125738720138897],
    [0.009066229413218285, 0.012113055405329445, 0.0072452539110196505, -0.13867966765210715],
    [0.002028353185766141, -0.024811929376798183, -0.010398996756990376, -0.5591737128203933],
    [-0.07957411806003872, -0.05326738389991195, 0.011791427811728143, 0.13087794253312415],
    [0.1554950574141104, 0.054473037243028974, 0.10489530805508489, -0.8116315414751185],
    [-0.06565978406724676, 0.025518440357226974, -0.07044144431328389, 0.2722607553473671],
];

#[rustfmt::skip]
const ADAMW: [[f64; 4]; 16] = [
    [-0.7502390489822552, -0.014572090889658416, -0.1093421875, -3.34580431627176],
    [-0.6405139526835449, -0.7496936546340719, -0.1717672288829522, 3.7026662147016123],
    [-0.5310915407490032, 0.0312493568623557, -0.23410840880956227, -3.0458289895738777],
    [-0.4216846150201824, 0.1405472107728827, -0.12485006294794926, 1.499618618251687],
    [-0.31240617965524303, -0.4529890856814826, 0.09376008642690656, 2.8118374994331967],
    [-0.20306356411626195, -0.031240446864014396, -0.6871903745799867, 3.6546085832150155],
    [-0.09359953180687872, -0.14076991850146994, 0.4998411239829538, -0.3122208144309536],
    [0.01598734456451601, 0.5783408262990882, 0.3123754644488447, 3.0152354228234692],
    [0.12505208269850712, 0.6873003187697408, 0.42177891840148984, 1.4993133974654917],
    [0.23423007180407185, -0.7185402604928718, 0.5310394705940622, -3.045437415417431],
    [0.3436234510490543, 0.1561654934905958, 0.6560462514172057, -3.795033873382736],
    [0.4529423769020097, -0.328111031441414, -0.4217763947476657, 2.1405490281976896],
    [0.56234139308364, 0.3750506592845778, -0.6404164007104809, -4.450404551385671],
    [0.6720771960059437, -0.2808387787519779, -0.5467763922201178, -4.561374220422785],
    [-0.7345579423994587, -0.4532184952010799, 0.5151054444263302, 0.23690335786373617],
    [-0.6245079083104668, -0.3438578573184525, 0.6251114405693979, -0.09479045342501152],
];

const ADAMW_LR: f64 = 3.6534664234495953;
const GPT_LARGEST: f64 = 0.6331919453225886;
const RMS_SILU_LARGEST: f64 = 0.643261504043644;
