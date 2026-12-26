//! Gradients of the Llama examples at toy size against central differences.

use frugl_autodiff::{Optimizer, Step, build_step};
use frugl_interp::gradcheck::{self, Tolerance};
use frugl_interp::{Env, Tensor, eval_nodes};
use frugl_ir::{Graph, Leaf, Op, UnaryOp};

const LLAMA: &str = include_str!("../../frugl-train/tests/models/llama.frugl");
const GQA: &str = include_str!("../../frugl-train/tests/models/gqa.frugl");
const SMOLLM2: &str = include_str!("../../frugl-train/tests/models/smollm2.frugl");

/// The edits that give a TinyStories Llama example 2 layers, 16 channels,
/// a vocabulary of 11 and batches of 2x6 tokens.
const TOY: [(&str, &str); 6] = [
    (
        "const V = 50257;  const Vp = 50304;",
        "const V = 11;  const Vp = 12;",
    ),
    ("const C = 128;", "const C = 16;"),
    ("const L = 6; ", "const L = 2; "),
    ("const H = 352;", "const H = 20;"),
    ("const B = 16; ", "const B = 2; "),
    ("const T = 128;", "const T = 6;"),
];

/// The same for the SmolLM2 example, with 36 channels for its 9 heads.
const TOY_SMOLLM2: [(&str, &str); 6] = [
    ("const V = 49152;", "const V = 11;"),
    ("const C = 576; ", "const C = 36; "),
    ("const L = 30; ", "const L = 2; "),
    ("const H = 1536;", "const H = 20;"),
    ("const B = 4; ", "const B = 2; "),
    ("const T = 128;", "const T = 6;"),
];

/// A shipped program at toy size, after `edits`.
fn toy(name: &str, program: &str, edits: &[(&str, &str)]) -> Graph {
    let mut src = program.to_string();
    for &(from, to) in edits {
        assert!(src.contains(from), "{name} no longer has `{from}`");
        src = src.replacen(from, to, 1);
    }
    frugl_front::compile(&src)
        .unwrap_or_else(|e| panic!("{}", frugl_front::render_all(&e, name, &src)))
        .graph
}

fn bind(g: &Graph, env: &mut Env<f64>, name: &str, vals: &[f64]) {
    let ty = g.leaf_type(g.lookup(name).unwrap()).unwrap();
    env.set(g, name, Tensor::from_f64(ty.shape, vals)).unwrap();
}

/// Checks the gradients of a program with `stacked` params that have one
/// tensor per layer, besides the embedding and the final norm.
fn gradients_match_central_differences(
    name: &str,
    program: &str,
    edits: &[(&str, &str)],
    stacked: usize,
) {
    let fwd = toy(name, program, edits);
    // RoPE's angles come from positions, so they are computed once per step
    // and outside the layers.
    let rope: Vec<_> = fwd
        .nodes
        .iter()
        .filter(|n| matches!(n.op, Op::Unary(UnaryOp::Sin | UnaryOp::Cos)))
        .collect();
    assert_eq!(rope.len(), 2);
    assert!(rope.iter().all(|n| n.origin.layer.is_none()));

    let step = build_step(&fwd, "loss", Optimizer::adamw()).unwrap();
    let g = &step.graph;
    g.validate().unwrap();
    // wte stays whole, the stacked params get one child per layer.
    assert_eq!(step.grads.len(), 2 + stacked * 2);

    let mut env = Env::<f64>::new(g, 5);
    let idx: Vec<f64> = (0..12).map(|i| ((i * 7 + 3) % 11) as f64).collect();
    let tgt: Vec<f64> = (0..12).map(|i| ((i * 5 + 1) % 11) as f64).collect();
    bind(g, &mut env, "idx", &idx);
    bind(g, &mut env, "tgt", &tgt);
    bind(g, &mut env, "lr", &[1e-2]);
    bind(g, &mut env, "t", &[1.0]);
    // Norm weights start at 1. Moving them off 1 checks that their
    // gradients are not only right at the start.
    for p in &g.params {
        if p.name.contains("norm") {
            let vals: Vec<f64> = (0..p.ty.elems())
                .map(|i| 1.0 + 0.1 * ((i * 3 % 7) as f64 - 3.0))
                .collect();
            bind(g, &mut env, &p.name, &vals);
        }
    }
    assert_gradients(&step, &env);
}

/// Checks six entries of the gradient of each param of `step` with `env`
/// against central differences.
fn assert_gradients(step: &Step, env: &Env<f64>) {
    let g = &step.graph;
    let vals = eval_nodes(g, env).unwrap();
    let loss = g.output("loss").unwrap();
    let one = Tensor::from_f64([], &[1.0]);
    for &(p, d) in &step.grads {
        let analytic = vals[d.index()].to_f64();
        let n = analytic.len();
        let coords: Vec<usize> = (0..6).map(|k| (k * 7919 + p as usize) % n).collect();
        let picked: Vec<f64> = coords.iter().map(|&c| analytic[c]).collect();
        let r = gradcheck::check(
            g,
            env,
            loss,
            &one,
            Leaf::Param(p),
            &picked,
            Some(&coords),
            Tolerance::default(),
        )
        .unwrap();
        let name = &g.params[p as usize].name;
        assert!(r.passed, "{name}: {r:?}");
        assert!(picked.iter().any(|&v| v != 0.0), "{name}");
    }
}

#[test]
fn llama_gradients_match_central_differences() {
    gradients_match_central_differences("llama.frugl", LLAMA, &TOY, 6);
}

/// Grouped-query attention: each key/value head is broadcast over the 2
/// query heads of its group, so its gradient sums over them.
#[test]
fn gqa_gradients_match_central_differences() {
    gradients_match_central_differences("gqa.frugl", GQA, &TOY, 6);
}

/// SmolLM2's 9 query heads over 3 key/value heads, with separate query,
/// key, value, gate and up weights.
#[test]
fn smollm2_gradients_match_central_differences() {
    gradients_match_central_differences("smollm2.frugl", SMOLLM2, &TOY_SMOLLM2, 9);
}

/// The loss of the toy Llama with the cross-entropy of each target times
/// `weights`, over the count of `batch.mask`.
fn weighted_loss(weights: &str) -> Graph {
    let mean = "mean(cross_entropy(forward(model, batch.idx), batch.tgt, classes = V))";
    let loss = format!(
        "sum(cross_entropy(forward(model, batch.idx), batch.tgt, classes = V) * {weights}) \
         / sum(batch.mask)"
    );
    let mut edits: Vec<(&str, &str)> = TOY.to_vec();
    edits.push((mean, &loss));
    toy("llama.frugl", LLAMA, &edits)
}

/// The training step of `fwd` with the toy batch, the mask `mask` and the
/// weights `adv`, if the loss reads them, and its values.
fn weighted_step(fwd: &Graph, mask: &[f64], adv: &[f64]) -> (Step, Env<f64>, Vec<Tensor<f64>>) {
    let step = build_step(fwd, "loss", Optimizer::adamw()).unwrap();
    let g = &step.graph;
    let mut env = Env::<f64>::new(g, 5);
    let idx: Vec<f64> = (0..12).map(|i| ((i * 7 + 3) % 11) as f64).collect();
    let tgt: Vec<f64> = (0..12).map(|i| ((i * 5 + 1) % 11) as f64).collect();
    bind(g, &mut env, "idx", &idx);
    bind(g, &mut env, "tgt", &tgt);
    bind(g, &mut env, "lr", &[1e-2]);
    bind(g, &mut env, "t", &[1.0]);
    bind(g, &mut env, "mask", mask);
    if g.lookup("adv").is_some() {
        bind(g, &mut env, "adv", adv);
    }
    let vals = eval_nodes(g, &env).unwrap();
    (step, env, vals)
}

/// With `batch.adv` of 1 on every target that counts, the weighted loss
/// of GRPO is the masked loss, with the same gradients to the last bit:
/// on token files, where every target counts, and on rows where only some
/// do. Other weights scale each target's gradient, as central differences
/// confirm, with weights below zero too.
#[test]
fn adv_of_one_gives_the_masked_loss_and_gradients() {
    let (masked, weighted) = (weighted_loss("batch.mask"), weighted_loss("batch.adv"));
    let inputs = |g: &Graph| g.inputs.iter().map(|i| i.name.clone()).collect::<Vec<_>>();
    assert_eq!(inputs(&masked), ["idx", "tgt", "mask"]);
    assert_eq!(inputs(&weighted), ["idx", "tgt", "adv", "mask"]);
    let some: Vec<f64> = (0..12).map(|i| (i % 6 >= 2) as u8 as f64).collect();
    for mask in [vec![1.0; 12], some.clone()] {
        let (a, _, a_vals) = weighted_step(&masked, &mask, &[]);
        let (b, _, b_vals) = weighted_step(&weighted, &mask, &mask);
        let loss = |s: &Step, v: &[Tensor<f64>]| v[s.graph.output("loss").unwrap().index()].clone();
        assert_eq!(loss(&a, &a_vals), loss(&b, &b_vals));
        assert_eq!(a.grads.len(), b.grads.len());
        for (&(p, da), &(q, db)) in a.grads.iter().zip(&b.grads) {
            assert_eq!(p, q);
            assert_eq!(a_vals[da.index()], b_vals[db.index()], "param {p}");
        }
    }
    let adv: Vec<f64> = (0..12)
        .map(|i| some[i] * [1.5, -0.5, 0.25][i % 3])
        .collect();
    let (step, env, _) = weighted_step(&weighted, &some, &adv);
    assert_gradients(&step, &env);
}
