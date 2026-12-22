//! Whole training steps: the MLP example against its hand-written backward
//! pass, AdamW against a hand computation and a tiny GPT.

use frugl_autodiff::{Optimizer, build_step, split_params};
use frugl_interp::gradcheck::{self, Tolerance};
use frugl_interp::{Env, Tensor, eval_graph, eval_nodes};
use frugl_ir::{
    BinaryOp, DType, Graph, Init, Leaf, NodeId, Op, Origin, ParamSource, Phase, ReduceOp,
    TensorType, UnaryOp, text,
};

const MLP: &str = include_str!("../../../examples/mlp.fgir");
const MLP_FORWARD: &str = include_str!("../../../examples/mlp_forward.fgir");

fn bind(g: &Graph, env: &mut Env<f64>, name: &str, vals: &[f64]) {
    let ty = g.leaf_type(g.lookup(name).unwrap()).unwrap();
    env.set(g, name, Tensor::from_f64(ty.shape, vals)).unwrap();
}

#[test]
fn mlp_step_matches_the_hand_written_backward_pass() {
    let hand = text::parse(MLP).unwrap();
    let step = build_step(&text::parse(MLP_FORWARD).unwrap(), "loss", Optimizer::Sgd).unwrap();
    let g = &step.graph;
    assert!(g.validate().is_ok());
    let round_trip = text::parse(&text::print(g)).unwrap();
    assert_eq!(&round_trip, g);

    let mut runs = Vec::new();
    for g in [&hand, g] {
        let mut env = Env::<f64>::new(g, 0);
        bind(g, &mut env, "x", &[1.0, 2.0, 0.0, 0.0, -1.0, 1.0]);
        bind(g, &mut env, "y", &[7.0, 1.5, 1.0, 2.0]);
        bind(g, &mut env, "lr", &[0.5]);
        let vals = eval_nodes(g, &env).unwrap();
        eval_graph(g, &mut env).unwrap();
        runs.push((env, vals));
    }
    let (hand_env, hand_vals) = &runs[0];
    let (env, vals) = &runs[1];
    for (p, d) in &step.grads {
        let name = &g.params[*p as usize].name;
        let want = &hand_vals[hand.output(&format!("d{name}")).unwrap().index()];
        assert_eq!(&vals[d.index()], want, "gradient of {name}");
        let leaf = Leaf::Param(*p);
        assert_eq!(
            env.get(g, leaf),
            hand_env.get(&hand, leaf),
            "update of {name}"
        );
    }
    assert_eq!(step.grads.len(), 4);
}

#[test]
fn adamw_matches_a_hand_computation() {
    let src = "param w: f32[3] = [0.5, -1, 2]\ninput x: f32[3]\n%w = param(w) : f32[3]\n\
               %x = input(x) : f32[3]\n%p = mul(%w, %x) : f32[3]\n%l = reduce_sum(%p, axes=[0]) : f32[]\n\
               output loss = %l\n";
    let (b1, b2, eps, wd, lr) = (0.9, 0.999, 1e-8, 0.1, 0.01);
    let opt = Optimizer::AdamW {
        beta1: b1,
        beta2: b2,
        eps,
        weight_decay: wd,
    };
    let g = build_step(&text::parse(src).unwrap(), "loss", opt)
        .unwrap()
        .graph;
    assert!(g.validate().is_ok());
    let mut env = Env::<f64>::new(&g, 0);
    bind(&g, &mut env, "lr", &[lr]);

    // The gradient of sum(w * x) is x.
    let (mut w, mut m, mut v) = ([0.5, -1.0, 2.0], [0.0; 3], [0.0; 3]);
    for (t, x) in [[1.0, -2.0, 0.5], [0.5, 1.0, -1.0], [-3.0, 0.25, 2.0]]
        .iter()
        .enumerate()
    {
        let t = t as i32 + 1;
        bind(&g, &mut env, "x", x);
        bind(&g, &mut env, "t", &[t as f64]);
        eval_graph(&g, &mut env).unwrap();
        for i in 0..3 {
            m[i] = b1 * m[i] + (1.0 - b1) * x[i];
            v[i] = b2 * v[i] + (1.0 - b2) * x[i] * x[i];
            let mh = m[i] / (1.0 - b1.powi(t));
            let vh = v[i] / (1.0 - b2.powi(t));
            w[i] -= lr * (mh / (vh.sqrt() + eps) + wd * w[i]);
        }
        for (name, want) in [("w", w), ("m.w", m), ("v.w", v)] {
            let got = env.get(&g, g.lookup(name).unwrap()).unwrap().to_f64();
            for (a, b) in got.iter().zip(want) {
                assert!(
                    (a - b).abs() <= 1e-15 * b.abs().max(1.0),
                    "{name} at t={t}: {got:?} vs {want:?}"
                );
            }
        }
    }
}

const V: usize = 16;
const VP: usize = 18;
const C: usize = 8;
const T: usize = 4;
const MAX_T: usize = 6;
const B: usize = 2;
const L: usize = 2;
const NH: usize = 2;
const HS: usize = C / NH;

/// A graph under construction, with the origin given to new nodes.
struct Net {
    g: Graph,
    origin: Origin,
}

impl Net {
    fn push(&mut self, op: Op, args: &[NodeId], shape: Option<&[usize]>) -> NodeId {
        let ty = shape.map(|s| TensorType::new(DType::F32, s));
        let name = op.name();
        self.g
            .push(op, args, ty, self.origin.clone())
            .unwrap_or_else(|e| panic!("{name}: {e}"))
    }
    fn op(&mut self, op: Op, args: &[NodeId]) -> NodeId {
        self.push(op, args, None)
    }
    fn shape(&self, x: NodeId) -> Vec<usize> {
        self.g.ty(x).shape.clone()
    }
    fn konst(&mut self, v: f64, shape: &[usize]) -> NodeId {
        self.push(Op::Const(v), &[], Some(shape))
    }
    fn bin(&mut self, b: BinaryOp, x: NodeId, y: NodeId) -> NodeId {
        self.op(Op::Binary(b), &[x, y])
    }
    /// `x op k` for a constant `k`.
    fn bin_k(&mut self, b: BinaryOp, x: NodeId, k: f64) -> NodeId {
        let s = self.shape(x);
        let k = self.konst(k, &s);
        self.bin(b, x, k)
    }
    fn bcast(&mut self, x: NodeId, shape: &[usize]) -> NodeId {
        self.push(Op::Broadcast, &[x], Some(shape))
    }
    fn reshape(&mut self, x: NodeId, shape: &[usize]) -> NodeId {
        self.push(Op::Reshape, &[x], Some(shape))
    }
    fn param(&mut self, name: &str, shape: &[usize], init: Init) -> NodeId {
        let p = self
            .g
            .add_param(name, TensorType::new(DType::F32, shape), init);
        self.op(Op::Param(p), &[])
    }
    /// `stack[l]` as a static slice, the form param split looks for.
    fn layer(&mut self, stack: NodeId, l: usize) -> NodeId {
        let s = self.shape(stack);
        let mut start = vec![0; s.len()];
        let mut end = s.clone();
        (start[0], end[0]) = (l, l + 1);
        let sl = self.op(Op::Slice { start, end }, &[stack]);
        self.reshape(sl, &s[1..])
    }
    fn scope(&mut self, scope: &str, layer: Option<usize>) {
        self.origin = Origin {
            scope: scope.into(),
            layer: layer.map(|l| l as u16),
            ..Origin::default()
        };
    }
    fn mean_last(&mut self, x: NodeId) -> NodeId {
        let s = self.shape(x);
        let r = self.op(
            Op::Reduce {
                op: ReduceOp::Sum,
                axes: vec![s.len() - 1],
                keep: true,
            },
            &[x],
        );
        self.bin_k(BinaryOp::Mul, r, 1.0 / s[s.len() - 1] as f64)
    }
    fn layernorm(&mut self, x: NodeId, w: NodeId, b: NodeId) -> NodeId {
        let s = self.shape(x);
        let mu = self.mean_last(x);
        let mu = self.bcast(mu, &s);
        let xc = self.bin(BinaryOp::Sub, x, mu);
        let sq = self.bin(BinaryOp::Mul, xc, xc);
        let var = self.mean_last(sq);
        let ve = self.bin_k(BinaryOp::Add, var, 1e-5);
        let r = self.op(Op::Unary(UnaryOp::Rsqrt), &[ve]);
        let r = self.bcast(r, &s);
        let n = self.bin(BinaryOp::Mul, xc, r);
        let w = self.bcast(w, &s);
        let b = self.bcast(b, &s);
        let nw = self.bin(BinaryOp::Mul, n, w);
        self.bin(BinaryOp::Add, nw, b)
    }
    /// `x @ w.T + b` for `w: [O, I]`.
    fn linear(&mut self, x: NodeId, w: NodeId, b: NodeId) -> NodeId {
        let y = self.op(
            Op::MatMul {
                ta: false,
                tb: true,
            },
            &[x, w],
        );
        let s = self.shape(y);
        let b = self.bcast(b, &s);
        self.bin(BinaryOp::Add, y, b)
    }
    fn gelu(&mut self, x: NodeId) -> NodeId {
        let x2 = self.bin(BinaryOp::Mul, x, x);
        let x3 = self.bin(BinaryOp::Mul, x2, x);
        let k = self.bin_k(BinaryOp::Mul, x3, 0.044715);
        let inner = self.bin(BinaryOp::Add, x, k);
        let inner = self.bin_k(BinaryOp::Mul, inner, 0.7978845608);
        let th = self.op(Op::Unary(UnaryOp::Tanh), &[inner]);
        let one = self.bin_k(BinaryOp::Add, th, 1.0);
        let hx = self.bin_k(BinaryOp::Mul, x, 0.5);
        self.bin(BinaryOp::Mul, hx, one)
    }
    fn attention(&mut self, qkv: NodeId) -> NodeId {
        let mut heads = Vec::new();
        for part in 0..3 {
            let sl = self.op(
                Op::Slice {
                    start: vec![0, 0, part * C],
                    end: vec![B, T, (part + 1) * C],
                },
                &[qkv],
            );
            let r = self.reshape(sl, &[B, T, NH, HS]);
            heads.push(self.op(Op::Permute(vec![0, 2, 1, 3]), &[r]));
        }
        let att = self.op(
            Op::MatMul {
                ta: false,
                tb: true,
            },
            &[heads[0], heads[1]],
        );
        let att = self.bin_k(BinaryOp::Mul, att, 1.0 / (HS as f64).sqrt());
        let att = self.op(
            Op::CausalMask {
                fill: f64::NEG_INFINITY,
                window: None,
            },
            &[att],
        );
        let p = self.op(Op::Softmax, &[att]);
        let y = self.op(
            Op::MatMul {
                ta: false,
                tb: false,
            },
            &[p, heads[2]],
        );
        let y = self.op(Op::Permute(vec![0, 2, 1, 3]), &[y]);
        self.reshape(y, &[B, T, C])
    }
}

/// GPT-2 in miniature: tied embeddings with a padded vocabulary, learned
/// positions, `L` pre-norm blocks whose params are stacked `[L, ..]` and read
/// with static slices, and the mean cross-entropy loss.
fn tiny_gpt() -> Graph {
    let mut n = Net {
        g: Graph::default(),
        origin: Origin::default(),
    };
    let w = Init::Normal { std: 0.4 };
    let wte = n.param("wte", &[VP, C], w.clone());
    let wpe = n.param("wpe", &[MAX_T, C], w.clone());
    let ln1_w = n.param("ln1_w", &[L, C], Init::Ones);
    let ln1_b = n.param("ln1_b", &[L, C], w.clone());
    let qkv_w = n.param("qkv_w", &[L, 3 * C, C], w.clone());
    let qkv_b = n.param("qkv_b", &[L, 3 * C], w.clone());
    let attn_w = n.param("attn_w", &[L, C, C], w.clone());
    let attn_b = n.param("attn_b", &[L, C], w.clone());
    let ln2_w = n.param("ln2_w", &[L, C], Init::Ones);
    let ln2_b = n.param("ln2_b", &[L, C], w.clone());
    let fc_w = n.param("fc_w", &[L, 4 * C, C], w.clone());
    let fc_b = n.param("fc_b", &[L, 4 * C], w.clone());
    let proj_w = n.param("proj_w", &[L, C, 4 * C], w.clone());
    let proj_b = n.param("proj_b", &[L, C], w.clone());
    let lnf_w = n.param("lnf_w", &[C], Init::Ones);
    let lnf_b = n.param("lnf_b", &[C], w);
    let i32_bt = TensorType::new(DType::I32, [B, T]);
    let idx = n.g.add_input("idx", i32_bt.clone());
    let tgt = n.g.add_input("tgt", i32_bt);
    let idx = n.op(Op::Input(idx), &[]);
    let tgt = n.op(Op::Input(tgt), &[]);

    n.scope("fwd/embed", None);
    let tok = n.op(Op::Gather { axis: 0 }, &[wte, idx]);
    let pos = n.op(
        Op::Slice {
            start: vec![0, 0],
            end: vec![T, C],
        },
        &[wpe],
    );
    let pos = n.bcast(pos, &[B, T, C]);
    let mut x = n.bin(BinaryOp::Add, tok, pos);
    for l in 0..L {
        n.scope(&format!("fwd/l{l}/attn"), Some(l));
        let (w, b) = (n.layer(ln1_w, l), n.layer(ln1_b, l));
        let h = n.layernorm(x, w, b);
        let (w, b) = (n.layer(qkv_w, l), n.layer(qkv_b, l));
        let qkv = n.linear(h, w, b);
        let a = n.attention(qkv);
        let (w, b) = (n.layer(attn_w, l), n.layer(attn_b, l));
        let a = n.linear(a, w, b);
        x = n.bin(BinaryOp::Add, x, a);
        n.scope(&format!("fwd/l{l}/mlp"), Some(l));
        let (w, b) = (n.layer(ln2_w, l), n.layer(ln2_b, l));
        let h = n.layernorm(x, w, b);
        let (w, b) = (n.layer(fc_w, l), n.layer(fc_b, l));
        let f = n.linear(h, w, b);
        let f = n.gelu(f);
        let (w, b) = (n.layer(proj_w, l), n.layer(proj_b, l));
        let f = n.linear(f, w, b);
        x = n.bin(BinaryOp::Add, x, f);
    }
    n.scope("fwd/head", None);
    let x = n.layernorm(x, lnf_w, lnf_b);
    let logits = n.op(
        Op::MatMul {
            ta: false,
            tb: true,
        },
        &[x, wte],
    );
    let xe = n.op(Op::SoftmaxXent { classes: V }, &[logits, tgt]);
    let sum = n.op(
        Op::Reduce {
            op: ReduceOp::Sum,
            axes: vec![0, 1],
            keep: false,
        },
        &[xe],
    );
    let loss = n.bin_k(BinaryOp::Mul, sum, 1.0 / (B * T) as f64);
    n.g.add_output("loss", loss);
    n.g.validate().unwrap();
    n.g
}

fn gpt_env(g: &Graph) -> Env<f64> {
    let mut env = Env::<f64>::new(g, 3);
    let idx: Vec<f64> = (0..B * T).map(|i| ((i * 7 + 3) % V) as f64).collect();
    let tgt: Vec<f64> = (0..B * T).map(|i| ((i * 5 + 1) % V) as f64).collect();
    bind(g, &mut env, "idx", &idx);
    bind(g, &mut env, "tgt", &tgt);
    bind(g, &mut env, "lr", &[1e-2]);
    bind(g, &mut env, "t", &[1.0]);
    env
}

#[test]
fn tiny_gpt_split_and_gradients() {
    let fwd = tiny_gpt();
    let split = split_params(&fwd);
    assert!(split.validate().is_ok());
    // The 12 stacked params get one child per layer. wte (gathered and used
    // as the head) and wpe (sliced over a range) stay whole.
    assert_eq!(split.params.len(), 16 + 12 * L);
    assert_eq!(split.params[16].name, "ln1_w.0");
    assert_eq!(
        split.params[16 + 1].source,
        ParamSource::Slice {
            parent: 2,
            index: 1
        }
    );

    let step = build_step(&fwd, "loss", Optimizer::adamw()).unwrap();
    let g = &step.graph;
    g.validate().unwrap();
    assert_eq!(step.grads.len(), 4 + 12 * L);
    for n in &g.nodes[split.nodes.len()..] {
        let prefix = match n.origin.phase {
            Phase::Backward => "bwd/",
            Phase::Update => "update",
            p => panic!("generated node with phase {p:?}"),
        };
        assert!(n.origin.scope.starts_with(prefix), "{:?}", n.origin);
    }
    assert_eq!(g.updates.len(), 3 * step.grads.len());

    let env = gpt_env(g);
    let vals = eval_nodes(g, &env).unwrap();
    let loss = g.output("loss").unwrap();
    let one = Tensor::from_f64([], &[1.0]);
    let mut worst = 0.0f64;
    for &(p, d) in &step.grads {
        let analytic = vals[d.index()].to_f64();
        let n = analytic.len();
        let coords: Vec<usize> = (0..6).map(|k| (k * 7919 + p as usize) % n).collect();
        let picked: Vec<f64> = coords.iter().map(|&c| analytic[c]).collect();
        let r = gradcheck::check(
            g,
            &env,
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
        assert!(picked.iter().any(|&v| v != 0.0) || name == "wpe", "{name}");
        worst = worst.max(r.max_rel_err);
    }
    eprintln!(
        "tiny GPT: loss {:.4}, {} params checked, max rel err {worst:.1e}",
        vals[loss.index()].data[0],
        step.grads.len()
    );
}

#[test]
fn tiny_gpt_trains_with_adamw() {
    let step = build_step(&tiny_gpt(), "loss", Optimizer::adamw()).unwrap();
    let g = &step.graph;
    let mut env = gpt_env(g);
    let mut losses = Vec::new();
    for t in 1..=30 {
        bind(g, &mut env, "t", &[t as f64]);
        losses.push(eval_graph(g, &mut env).unwrap()[0].data[0]);
    }
    eprintln!(
        "tiny GPT AdamW losses: {:.4} -> {:.4}",
        losses[0], losses[29]
    );
    assert!(losses[29] < 0.5 * losses[0], "{losses:?}");
}

/// Only the first row of the param is read, by a slice that could split it.
/// No loop may go over its rows.
#[test]
fn a_table_with_too_many_rows_for_layers_is_not_split() {
    let graph = |rows: usize| {
        let src = format!(
            "param w: f32[{rows},2] = zeros\n%w = param(w) : f32[{rows},2]\n\
             %r = slice(%w, start=[0,0], end=[1,2]) : f32[1,2]\n\
             %l = reduce_sum(%r, axes=[0,1]) : f32[]\noutput loss = %l\n"
        );
        text::parse(&src).unwrap()
    };
    assert_eq!(split_params(&graph(100)).params.len(), 101);
    for rows in [(1 << 16) + 1, 1 << 59] {
        let g = graph(rows);
        assert_eq!(split_params(&g), g);
        let step = build_step(&g, "loss", Optimizer::adamw()).unwrap();
        assert!(step.graph.validate().is_ok());
        assert_eq!(step.grads.len(), 1);
    }
}

/// Each tensor of the forward graph is small enough, but the gradient of the
/// shared operand has a matrix for every batch before they are added up.
#[test]
fn a_gradient_too_large_for_a_tensor_is_an_error() {
    let n = 1usize << 21;
    let batched = format!("f32[{n},1,{n}]");
    let cases = [
        (
            format!("f32[{n},{n}]"),
            format!("f32[{n},{n},1]"),
            format!("matmul(%a, %b) : f32[{n},{n},1]"),
        ),
        (
            format!("f32[{n},{n},1]"),
            format!("f32[{n},{n}]"),
            format!("matmul(%a, %b, ta) : {batched}"),
        ),
    ];
    for (a, b, y) in cases {
        let g = text::parse(&format!(
            "param a: {a} = zeros\nparam b: {b} = zeros\n%a = param(a) : {a}\n\
             %b = param(b) : {b}\n%y = {y}\n%l = reduce_sum(%y, axes=[0,1,2]) : f32[]\n\
             output loss = %l\n"
        ))
        .unwrap();
        let e = build_step(&g, "loss", Optimizer::Sgd).unwrap_err();
        assert_eq!(
            e.to_string(),
            format!(
                "%2: the gradient of a matmul operand for every batch: f32[{n},{n},{n}] is \
                 too large: a tensor has at most 2^60 elements"
            )
        );
    }
}
