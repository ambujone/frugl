//! Lowering the example programs to Graph IR.

#[path = "common/graphs.rs"]
mod graphs;

use frugl_front::{Module, compile, compile_fn, parse_size};
use frugl_interp::{Env, Tensor, eval_graph};
use frugl_ir::{
    BinaryOp, DType, Graph, Init, Leaf, NodeId, Op, ParamSource, Persistent, Phase, ReduceOp,
    TensorType, UnaryOp, text,
};
use graphs::same;

const TINY: &str = include_str!("../../../examples/tiny/tiny.frugl");
const GPT2: &str = include_str!("../../../examples/gpt2-124m/gpt2.frugl");
const LLAMA: &str = include_str!("../../frugl-train/tests/models/llama.frugl");

fn tiny() -> Module {
    compile(TINY).unwrap_or_else(|e| panic!("{}", frugl_front::render_all(&e, "tiny.frugl", TINY)))
}

// ---- A hand-built tiny GPT-2, written directly with the IR builder ----

const V: usize = 30;
const VP: usize = 32;
const MAXT: usize = 16;
const C: usize = 32;
const L: usize = 2;
const NH: usize = 4;
const HS: usize = C / NH;
const B: usize = 8;
const T: usize = 16;

fn f32t(shape: &[usize]) -> TensorType {
    TensorType::new(DType::F32, shape)
}

struct Ref {
    g: Graph,
}

impl Ref {
    fn param(&mut self, name: &str) -> NodeId {
        let Some(Leaf::Param(i)) = self.g.lookup(name) else {
            panic!("{name}")
        };
        self.g.op(Op::Param(i), &[])
    }

    /// `w[l]` of a stacked `[L, ..]` param.
    fn layer(&mut self, name: &str, l: usize) -> NodeId {
        let w = self.param(name);
        let s = self.g.ty(w).shape.clone();
        let mut start = vec![0; s.len()];
        let mut end = s.clone();
        (start[0], end[0]) = (l, l + 1);
        let x = self.g.op(Op::Slice { start, end }, &[w]);
        self.g.op_typed(Op::Reshape, &[x], f32t(&s[1..]))
    }

    fn k(&mut self, v: f64, shape: &[usize]) -> NodeId {
        self.g.op_typed(Op::Const(v), &[], f32t(shape))
    }

    fn to(&mut self, x: NodeId, shape: &[usize]) -> NodeId {
        if self.g.ty(x).shape == shape {
            return x;
        }
        self.g.op_typed(Op::Broadcast, &[x], f32t(shape))
    }

    fn bin(&mut self, op: BinaryOp, x: NodeId, y: NodeId) -> NodeId {
        self.g.binary(op, x, y)
    }

    fn scaled(&mut self, v: f64, x: NodeId) -> NodeId {
        let s = self.g.ty(x).shape.clone();
        let k = self.k(v, &s);
        self.bin(BinaryOp::Mul, k, x)
    }

    fn mean_last(&mut self, x: NodeId) -> NodeId {
        let s = self.g.ty(x).shape.clone();
        let r = self.g.op(
            Op::Reduce {
                op: ReduceOp::Sum,
                axes: vec![s.len() - 1],
                keep: true,
            },
            &[x],
        );
        let rs = self.g.ty(r).shape.clone();
        let n = self.k(s[s.len() - 1] as f64, &rs);
        let m = self.bin(BinaryOp::Div, r, n);
        self.to(m, &s)
    }

    fn layernorm(&mut self, x: NodeId, w: NodeId, b: NodeId) -> NodeId {
        let s = self.g.ty(x).shape.clone();
        let mu = self.mean_last(x);
        let xc = self.bin(BinaryOp::Sub, x, mu);
        let sq = self.bin(BinaryOp::Mul, xc, xc);
        let var = self.mean_last(sq);
        let eps = self.k(1e-5, &s);
        let ve = self.bin(BinaryOp::Add, var, eps);
        let r = self.g.unary(UnaryOp::Rsqrt, ve);
        let y = self.bin(BinaryOp::Mul, xc, r);
        let w = self.to(w, &s);
        let y = self.bin(BinaryOp::Mul, y, w);
        let b = self.to(b, &s);
        self.bin(BinaryOp::Add, y, b)
    }

    fn linear(&mut self, x: NodeId, w: NodeId, b: NodeId) -> NodeId {
        let y = self.g.op(
            Op::MatMul {
                ta: false,
                tb: true,
            },
            &[x, w],
        );
        let s = self.g.ty(y).shape.clone();
        let b = self.to(b, &s);
        self.bin(BinaryOp::Add, y, b)
    }

    fn gelu(&mut self, x: NodeId) -> NodeId {
        let x2 = self.bin(BinaryOp::Mul, x, x);
        let x3 = self.bin(BinaryOp::Mul, x2, x);
        let c3 = self.scaled(0.044715, x3);
        let inner = self.bin(BinaryOp::Add, x, c3);
        let u = self.scaled(0.7978845608, inner);
        let th = self.g.unary(UnaryOp::Tanh, u);
        let s = self.g.ty(x).shape.clone();
        let one = self.k(1.0, &s);
        let p = self.bin(BinaryOp::Add, one, th);
        let hx = self.scaled(0.5, x);
        self.bin(BinaryOp::Mul, hx, p)
    }

    fn heads(&mut self, qkv: NodeId, part: usize) -> NodeId {
        let x = self.g.op(
            Op::Slice {
                start: vec![0, 0, part * C],
                end: vec![B, T, (part + 1) * C],
            },
            &[qkv],
        );
        let x = self.g.op_typed(Op::Reshape, &[x], f32t(&[B, T, NH, HS]));
        self.g.op(Op::Permute(vec![0, 2, 1, 3]), &[x])
    }

    fn attention(&mut self, qkv: NodeId) -> NodeId {
        let (q, k, v) = (self.heads(qkv, 0), self.heads(qkv, 1), self.heads(qkv, 2));
        let att = self.g.op(
            Op::MatMul {
                ta: false,
                tb: true,
            },
            &[q, k],
        );
        let att = self.scaled(1.0 / (HS as f64).sqrt(), att);
        let att = self.g.op(
            Op::CausalMask {
                fill: f64::NEG_INFINITY,
                window: None,
            },
            &[att],
        );
        let p = self.g.op(Op::Softmax, &[att]);
        let y = self.g.op(
            Op::MatMul {
                ta: false,
                tb: false,
            },
            &[p, v],
        );
        let y = self.g.op(Op::Permute(vec![0, 2, 1, 3]), &[y]);
        self.g.op_typed(Op::Reshape, &[y], f32t(&[B, T, C]))
    }
}

fn reference() -> Graph {
    let mut r = Ref {
        g: Graph::default(),
    };
    let decls: [(&str, Vec<usize>); 16] = [
        ("wte", vec![VP, C]),
        ("wpe", vec![MAXT, C]),
        ("ln1_w", vec![L, C]),
        ("ln1_b", vec![L, C]),
        ("qkv_w", vec![L, 3 * C, C]),
        ("qkv_b", vec![L, 3 * C]),
        ("attn_w", vec![L, C, C]),
        ("attn_b", vec![L, C]),
        ("ln2_w", vec![L, C]),
        ("ln2_b", vec![L, C]),
        ("fc_w", vec![L, 4 * C, C]),
        ("fc_b", vec![L, 4 * C]),
        ("proj_w", vec![L, C, 4 * C]),
        ("proj_b", vec![L, C]),
        ("lnf_w", vec![C]),
        ("lnf_b", vec![C]),
    ];
    for (n, s) in decls {
        r.g.add_param(n, f32t(&s), Init::Zeros);
    }
    let i32bt = TensorType::new(DType::I32, [B, T]);
    let idx = r.g.add_input("idx", i32bt.clone());
    let tgt = r.g.add_input("tgt", i32bt);
    let idx = r.g.op(Op::Input(idx), &[]);
    let tgt = r.g.op(Op::Input(tgt), &[]);

    let wte = r.param("wte");
    let tok = r.g.op(Op::Gather { axis: 0 }, &[wte, idx]);
    let wpe = r.param("wpe");
    let pos = r.g.op(
        Op::Slice {
            start: vec![0, 0],
            end: vec![T, C],
        },
        &[wpe],
    );
    let pos = r.to(pos, &[B, T, C]);
    let mut x = r.bin(BinaryOp::Add, tok, pos);
    for l in 0..L {
        let (w, b) = (r.layer("ln1_w", l), r.layer("ln1_b", l));
        let h = r.layernorm(x, w, b);
        let (w, b) = (r.layer("qkv_w", l), r.layer("qkv_b", l));
        let qkv = r.linear(h, w, b);
        let a = r.attention(qkv);
        let (w, b) = (r.layer("attn_w", l), r.layer("attn_b", l));
        let a = r.linear(a, w, b);
        x = r.bin(BinaryOp::Add, x, a);
        let (w, b) = (r.layer("ln2_w", l), r.layer("ln2_b", l));
        let h = r.layernorm(x, w, b);
        let (w, b) = (r.layer("fc_w", l), r.layer("fc_b", l));
        let fc = r.linear(h, w, b);
        let fc = r.gelu(fc);
        let (w, b) = (r.layer("proj_w", l), r.layer("proj_b", l));
        let m = r.linear(fc, w, b);
        x = r.bin(BinaryOp::Add, x, m);
    }
    let (w, b) = (r.param("lnf_w"), r.param("lnf_b"));
    let h = r.layernorm(x, w, b);
    let logits = r.g.op(
        Op::MatMul {
            ta: false,
            tb: true,
        },
        &[h, wte],
    );
    let xent = r.g.op(Op::SoftmaxXent { classes: V }, &[logits, tgt]);
    let sum = r.g.op(
        Op::Reduce {
            op: ReduceOp::Sum,
            axes: vec![0, 1],
            keep: false,
        },
        &[xent],
    );
    let n = r.k((B * T) as f64, &[]);
    let loss = r.bin(BinaryOp::Div, sum, n);
    r.g.add_output("loss", loss);
    r.g.validate().unwrap();
    r.g
}

/// Binds every param to values in [-1, 1] from a fixed generator, and the
/// batch to fixed tokens.
fn env(g: &Graph) -> Env<f64> {
    let mut env = Env::new(g, 0);
    let mut state = 0x2545_F491_4F6C_DD1Du64;
    let mut next = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state >> 11) as f64 / (1u64 << 52) as f64 - 1.0
    };
    for p in &g.params {
        let data: Vec<f64> = (0..p.ty.elems()).map(|_| next()).collect();
        env.set(g, &p.name, Tensor::from_f64(p.ty.shape.clone(), &data))
            .unwrap();
    }
    let tok = |k: usize| ((k * 7 + 3) % V) as f64;
    let idx: Vec<f64> = (0..B * T).map(tok).collect();
    let tgt: Vec<f64> = (1..=B * T).map(tok).collect();
    env.set(g, "idx", Tensor::from_f64([B, T], &idx)).unwrap();
    env.set(g, "tgt", Tensor::from_f64([B, T], &tgt)).unwrap();
    env
}

fn loss(g: &Graph) -> f64 {
    let outs = eval_graph(g, &mut env(g)).unwrap();
    outs[0].data[0]
}

#[test]
fn tiny_loss_matches_hand_built_graph() {
    let m = tiny();
    m.graph.validate().unwrap();
    let r = reference();
    let names = |g: &Graph| {
        g.params
            .iter()
            .map(|p| (p.name.clone(), p.ty.clone()))
            .collect::<Vec<_>>()
    };
    assert_eq!(names(&m.graph), names(&r));
    let (got, want) = (loss(&m.graph), loss(&r));
    assert!(got.is_finite() && got > 0.5, "loss {got}");
    assert!((got - want).abs() <= 1e-12, "{got} vs {want}");
}

#[test]
fn every_node_has_an_origin() {
    let m = tiny();
    let g = &m.graph;
    for (i, n) in g.nodes.iter().enumerate() {
        let o = &n.origin;
        assert!(o.span.is_some(), "%{i} has no span");
        assert_eq!(o.phase, Phase::Forward, "%{i}");
        assert!(
            o.scope == "fwd" || o.scope.starts_with("fwd/"),
            "%{i}: {}",
            o.scope
        );
        // Inside the layer loop the scope is `fwd/forward/l<i>/...`.
        let iter = o
            .scope
            .split('/')
            .nth(2)
            .and_then(|s| s.strip_prefix('l')?.parse().ok());
        assert_eq!(o.layer, iter, "%{i}: {}", o.scope);
    }
    let tanh: Vec<_> = g
        .nodes
        .iter()
        .filter(|n| n.op == Op::Unary(UnaryOp::Tanh))
        .collect();
    assert_eq!(tanh.len(), L);
    let o = &tanh[1].origin;
    assert_eq!(o.scope, "fwd/forward/l1/gelu");
    assert_eq!(o.layer, Some(1));
    let sp = o.span.unwrap();
    assert!(TINY[sp.lo as usize..sp.hi as usize].starts_with("tanh(0.7978845608"));
}

/// A math function of a number in the source is a number in the graph.
#[test]
fn math_of_numbers_folds() {
    let x = 0.75f64;
    for (call, value) in [
        ("exp", x.exp()),
        ("log", x.ln()),
        ("sqrt", x.sqrt()),
        ("rsqrt", 1.0 / x.sqrt()),
        ("recip", 1.0 / x),
        ("tanh", x.tanh()),
        ("abs", x),
        ("sin", x.sin()),
        ("cos", x.cos()),
    ] {
        let src = format!("fn f(x: f32[2]) -> f32[2] {{ return x * {call}(0.75); }}");
        let g = text::print(&compile_fn(&src, "f").unwrap().graph);
        assert!(g.contains(&format!("const({value})")), "{call}: {g}");
    }
}

#[test]
fn lowered_graph_survives_the_text_format() {
    let m = tiny();
    let printed = text::print(&m.graph);
    assert_eq!(text::parse(&printed).unwrap(), m.graph);
}

/// `state` and `step` name anything, also in an optimizer that has a state and
/// a step and next to `batch.step`. The program computes what it does with other
/// names.
#[test]
fn state_and_step_are_names() {
    let src = |state: &str, step: &str| {
        format!(
            "
model M {{ param w: f32[3, 3] = normal(0.1);  param {step}: f32[3] = zeros; }}
fn act(m: M, {state}: f32[2, 3, 3]) -> f32[2, 3, 3] {{
  var x = {state};
  for {step} in 0..2 {{ x = tanh(x @ m.w.T) + {state} * ({step} + 1); }}
  let {step} = x + m.{step};
  return {step};
}}
fn rate({step}: f32) -> f32 {{ return min({step} / 100, 1.0); }}
optimizer Own(lr: f32) {{
  state {state} = zeros;
  state {step} = zeros;
  step(p, g, t) {{
    {state} = 0.9 * {state} + g;
    {step} = {step} + g * g;
    p = p - lr * {state} / (sqrt({step}) + 1.0);
  }}
}}
train t {{
  model     M;
  data      d = tokens(\"d.bin\", 2, 3);
  loss      mean(cross_entropy(act(model, model.w[batch.idx]), batch.tgt)) * rate(batch.step);
  optimizer Own(lr = 0.1 * rate(batch.step));
}}
"
        )
    };
    let graphs = |src: &str| {
        let m = compile(src).unwrap_or_else(|e| {
            panic!("{}", frugl_front::render_all(&e, "t.frugl", src));
        });
        let act = compile_fn(src, "act").unwrap().graph;
        [m.graph, m.step.unwrap().graph, act]
    };
    let shapes = |g: &Graph| -> Vec<_> {
        let node = |n: &frugl_ir::Node| (n.op.clone(), n.args.clone(), n.ty.clone());
        g.nodes.iter().map(node).collect()
    };
    let (named, other) = (graphs(&src("state", "step")), graphs(&src("kept", "at")));
    for (a, b) in named.iter().zip(&other) {
        assert_eq!(shapes(a), shapes(b));
        // The text format reads the names back.
        assert_eq!(&text::parse(&text::print(a)).unwrap(), a);
    }
}

#[test]
fn adamw_step_matches_its_formula() {
    let m = tiny();
    let step = m.step.unwrap();
    assert_eq!(step.optimizer, "AdamW");
    assert_eq!(step.values, [("lr".to_string(), 3e-3)]);
    let g = &step.graph;
    assert_eq!(g.params.len(), 1);
    assert_eq!(g.inputs.len(), 1);
    let names: Vec<&str> = g.scalars.iter().map(|s| s.name.as_str()).collect();
    assert_eq!(names, ["t", "lr"]);
    assert!(
        g.states
            .iter()
            .all(|s| s.param == Some(0) && s.init == Init::Zeros)
    );
    assert!(
        g.nodes
            .iter()
            .all(|n| n.origin.phase == Phase::Update && n.ty.rank() == 0)
    );
    assert_eq!(g.updates.len(), 3);

    let (p, gr, m0, v0, lr, t) = (0.5, 0.1, 0.01, 0.002, 1e-3, 3.0);
    let mut env = Env::<f64>::new(g, 0);
    for (name, v) in [
        ("p", p),
        ("g", gr),
        ("m", m0),
        ("v", v0),
        ("lr", lr),
        ("t", t),
    ] {
        env.set(g, name, Tensor::from_f64([], &[v])).unwrap();
    }
    eval_graph(g, &mut env).unwrap();
    let (b1, b2, eps, wd) = (0.9f64, 0.999f64, 1e-8, 0.1);
    let m1 = b1 * m0 + (1.0 - b1) * gr;
    let v1 = b2 * v0 + (1.0 - b2) * gr * gr;
    let mh = m1 / (1.0 - b1.powf(t));
    let vh = v1 / (1.0 - b2.powf(t));
    let p1 = p - lr * (mh / (vh.sqrt() + eps) + wd * p);
    let get = |leaf| env.get(g, leaf).unwrap().data[0];
    let close = |a: f64, b: f64| (a - b).abs() <= 1e-15 * b.abs().max(1.0);
    assert!(close(get(Leaf::Param(0)), p1));
    assert!(close(get(Leaf::State(0)), m1));
    assert!(close(get(Leaf::State(1)), v1));
    let targets: Vec<Persistent> = g.updates.iter().map(|u| u.target).collect();
    assert!(targets.contains(&Persistent::Param(0)));
}

#[test]
fn optimizer_groups_pick_params_by_name() {
    let groups = "wd = 0.1) with wd = 0 for ln*, *_b with lr = 1e-3 for wte;";
    let m = frugl_front::compile(&TINY.replacen("wd = 0.1);", groups, 1)).unwrap();
    let s = m.step.unwrap();
    let names = |g: &frugl_ir::Graph| g.scalars.iter().map(|s| s.name.clone()).collect::<Vec<_>>();
    // Declaration order, each param once although `ln1_b` matches both
    // patterns.
    assert_eq!(
        s.groups[0].params,
        [
            "ln1_w", "ln1_b", "qkv_b", "attn_b", "ln2_w", "ln2_b", "fc_b", "proj_b", "lnf_w",
            "lnf_b"
        ]
    );
    assert_eq!(s.groups[1].params, ["wte"]);
    // A group that gives `lr` a value reads it from its own scalar.
    assert_eq!(names(&s.groups[0].graph), ["t", "lr"]);
    assert_eq!(names(&s.groups[1].graph), ["t", "lr.2"]);
    assert_eq!(
        s.values,
        [("lr".to_string(), 3e-3), ("lr.2".to_string(), 1e-3)]
    );
}

#[test]
fn freeze_picks_params_by_name() {
    let src = TINY.replacen("  steps", "  freeze wte, ln*, *_b;\n  steps", 1);
    let t = compile(&src).unwrap().train.unwrap();
    // Declaration order, each param once although `ln1_b` matches twice.
    assert_eq!(
        t.frozen,
        [
            "wte", "ln1_w", "ln1_b", "qkv_b", "attn_b", "ln2_w", "ln2_b", "fc_b", "proj_b",
            "lnf_w", "lnf_b"
        ]
    );
    assert!(tiny().train.unwrap().frozen.is_empty());
}

#[test]
fn train_settings_are_recorded() {
    let t = tiny().train.unwrap();
    assert_eq!(t.name, "tiny");
    assert_eq!(t.model, "GPT2");
    assert_eq!(t.checkpoint, None);
    assert_eq!(t.data[1], ("val".to_string(), "rhymes_val.txt".to_string()));
    assert_eq!(t.steps, Some(200));
    assert_eq!((t.clip_grad_norm, t.accumulate), (None, 1));
    let grads = "  clip_grad_norm 0.5 * 2;\n  accumulate 2 * 2;\n  steps";
    let src = TINY.replacen("  steps", grads, 1);
    let t = frugl_front::compile(&src).unwrap().train.unwrap();
    assert_eq!((t.clip_grad_norm, t.accumulate), (Some(1.0), 4));
    assert_eq!(t.grpo, None);
    let grpo =
        "  reward \"sh score.sh\";\n  sample tokens 50 * 4, temperature 0.5, group 8;\n  steps";
    let src = TINY.replacen("  steps", grpo, 1);
    let t = frugl_front::compile(&src).unwrap().train.unwrap();
    let want = frugl_front::Grpo {
        reward: "sh score.sh".into(),
        agent: None,
        group: 8,
        tokens: 200,
        temperature: 0.5,
    };
    assert_eq!(t.grpo, Some(want));
    assert_eq!(t.eval.as_ref().unwrap().every, 50);
    assert_eq!(t.budget, Some(64 << 20));
    // GB and the other SI units count in powers of 10.
    for (budget, bytes) in [
        ("1.5 GB", 1_500_000_000),
        ("64 MB", 64_000_000),
        ("3 KiB", 3 << 10),
        ("64MiB", 64 << 20),
        ("1.5GB", 1_500_000_000),
        ("2 * 8 MiB", 16 << 20),
        ("1e3MiB", 1000 << 20),
        ("1.5gb", 1_500_000_000),
    ] {
        let src = TINY.replace("64 MiB", budget);
        let t = compile(&src).unwrap().train.unwrap();
        assert_eq!(t.budget, Some(bytes), "{budget}");
        // `--budget` reads the same forms.
        assert_eq!(parse_size(budget), Ok(bytes), "{budget}");
        assert_eq!(parse_size(&budget.replace(' ', "")), Ok(bytes), "{budget}");
    }
    assert!(parse_size("1.5G").unwrap_err().contains("ambiguous"));
    assert_eq!(parse_size("2mib"), Ok(2 << 20));
    assert_eq!(
        parse_size("1.5"),
        Err("a size needs a unit, such as 1.5GiB".into())
    );
    assert_eq!(parse_size("0"), Err("the budget must be positive".into()));
    // An unknown unit is quoted as written.
    assert_eq!(
        parse_size("64 MiBs"),
        Err("unknown unit `MiBs`, use B, KB, MB, GB, KiB, MiB or GiB".into())
    );
    assert_eq!(
        t.allow,
        [
            (DType::BF16, "activations".to_string()),
            (DType::I8, "optimizer".to_string())
        ]
    );
    assert_eq!(t.frozen_dtype, None);
    let src = TINY.replacen("  steps", "  store q4 for frozen;\n  steps", 1);
    let t = compile(&src).unwrap().train.unwrap();
    assert_eq!(t.frozen_dtype, Some(DType::Q4));
}

#[test]
fn store_except_marks_the_params_that_are_not_quantized() {
    let with = |names: &str| {
        let clause = format!("  store q4 for frozen{names};\n  steps");
        compile(&TINY.replacen("  steps", &clause, 1))
    };
    let exact = |names: &str| -> Vec<String> {
        let g = with(names).unwrap().graph;
        // The text of a graph keeps the mark.
        let text = frugl_ir::text::print(&g);
        assert_eq!(frugl_ir::text::parse(&text).unwrap().params, g.params);
        let marked = g.params.into_iter().filter(|p| p.stored.is_some());
        marked
            .map(|p| format!("{} {}", p.name, p.stored.unwrap()))
            .collect()
    };
    assert_eq!(exact(""), [""; 0]);
    let first = with("").unwrap().graph.params[0].name.clone();
    assert_eq!(
        exact(&format!(" except {first}")),
        [format!("{first} bf16")]
    );
    assert_eq!(exact(&format!(", q8 for {first}")), [format!("{first} q8")]);
    assert_eq!(
        exact(&format!(", f32 for {first}")),
        [format!("{first} f32")]
    );
    // `fp4 for` goes with every dtype of the others, also after `except`.
    for d in ["bf16", "f16", "f32", "q8", "q4", "ternary"] {
        let clause = format!("  store {d} for frozen, fp4 for {first};\n  steps");
        let m = compile(&TINY.replacen("  steps", &clause, 1)).unwrap();
        assert_eq!(m.graph.params[0].stored, Some(DType::Fp4), "{d}");
        assert_eq!(m.train.unwrap().frozen_dtype.unwrap().name(), d);
    }
    let second = with("").unwrap().graph.params[1].name.clone();
    assert_eq!(
        exact(&format!(" except {second}, fp4 for {first}")),
        [format!("{first} fp4"), format!("{second} bf16")]
    );
    assert_eq!(
        exact(&format!(", q8 for {second}, fp4 for {first}")),
        [format!("{first} fp4"), format!("{second} q8")]
    );
    for (names, want) in [
        (" except nothing_*", "nothing_*"),
        (", q8 for nothing_*", "nothing_*"),
        (
            &format!(", {first}"),
            "expected `q8 for`, `fp4 for` or `f32 for`",
        ),
    ] {
        let e = with(names).unwrap_err();
        assert!(e[0].message.contains(want), "{}", e[0].message);
    }
}

#[test]
fn gpt2_checks_at_full_size() {
    let m = compile(GPT2)
        .unwrap_or_else(|e| panic!("{}", frugl_front::render_all(&e, "gpt2.frugl", GPT2)));
    let g = &m.graph;
    g.validate().unwrap();
    // llm.c's GPT-2 124M with the vocabulary padded to 50304.
    let elems: usize = g
        .params
        .iter()
        .filter(|p| matches!(p.source, ParamSource::Init(_)))
        .map(|p| p.ty.elems())
        .sum();
    assert_eq!(elems, 124_475_904);
    let logits = g
        .nodes
        .iter()
        .find(|n| matches!(n.op, Op::SoftmaxXent { classes: 50257 }))
        .unwrap();
    assert_eq!(g.ty(logits.args[0]), &f32t(&[4, 64, 50304]));
    assert_eq!(g.ty(g.output("loss").unwrap()), &f32t(&[]));
    let layers = g.nodes.iter().filter_map(|n| n.origin.layer).max();
    assert_eq!(layers, Some(11));
    let t = m.train.unwrap();
    assert_eq!(t.checkpoint.as_deref(), Some("gpt2_124M.bin"));
    assert_eq!(t.budget, None);
    assert_eq!(m.step.unwrap().values, [("lr".to_string(), 1e-4)]);
}

#[test]
fn llama_checks_at_full_size() {
    let m = compile(LLAMA)
        .unwrap_or_else(|e| panic!("{}", frugl_front::render_all(&e, "llama.frugl", LLAMA)));
    let g = &m.graph;
    g.validate().unwrap();
    // stories.frugl's GPT has 7,645,184.
    let elems: usize = g.params.iter().map(|p| p.ty.elems()).sum();
    assert_eq!(elems, 7_644_800);
    // RoPE's positions and frequencies.
    let iotas: Vec<&TensorType> = g
        .nodes
        .iter()
        .filter(|n| n.op == Op::Iota { axis: 0 })
        .map(|n| &n.ty)
        .collect();
    assert_eq!(iotas, [&f32t(&[128]), &f32t(&[16])]);
    assert_eq!(text::parse(&text::print(g)).unwrap(), *g);
}

#[test]
fn arange_counts_from_zero() {
    let src = "\
const V = 4;
const B = 1;
const T = 2;
model M { param w: f32[V, V] = zeros; }
optimizer SGD(lr: f32) { step(p, g, t) { p = p - lr * g; } }
train run {
  model M;
  data d = tokens(\"d.bin\", B, T);
  loss mean(cross_entropy(model.w[batch.idx] + arange(V), batch.tgt));
  optimizer SGD(lr = 0.1);
}
";
    let g = compile(src).unwrap().graph;
    let mut env = Env::<f64>::new(&g, 0);
    env.set(&g, "idx", Tensor::from_f64([1, 2], &[0.0, 0.0]))
        .unwrap();
    env.set(&g, "tgt", Tensor::from_f64([1, 2], &[3.0, 0.0]))
        .unwrap();
    // Every row of logits is [0, 1, 2, 3].
    let lse = (0..4).map(|i| (i as f64).exp()).sum::<f64>().ln();
    let loss = eval_graph(&g, &mut env).unwrap()[0].data[0];
    assert!((loss - (lse - 1.5)).abs() < 1e-12, "{loss}");
}

#[test]
fn programs_without_train_check_their_functions() {
    let src = "const C = 4;\nfn f(x: f32[2, C]) -> f32[2, C] { return x * 2.0; }\n";
    let m = compile(src).unwrap();
    assert!(m.graph.nodes.is_empty() && m.train.is_none() && m.step.is_none());
}

#[test]
fn sum_and_mean_take_several_axes() {
    let src = "\
fn f(x: f32[2, 3, 4]) -> f32[3] { return sum(x, 2, 0); }
fn g(x: f32[2, 3, 4]) -> f32[1, 3, 1] { return sum(x, 0, 2, keep); }
fn h(x: f32[2, 3]) -> f32 { return mean(x, 0, 1); }
fn r(x: f32[2, 3]) -> f32[2, 3] { return max(x, 0.0); }
";
    let sum = compile_fn(src, "f")
        .unwrap_or_else(|e| panic!("{}", frugl_front::render_all(&e, "t", src)));
    let axes: Vec<_> = sum
        .graph
        .nodes
        .iter()
        .filter_map(|n| match &n.op {
            Op::Reduce {
                op: ReduceOp::Sum,
                axes,
                keep,
            } => Some((axes.clone(), *keep)),
            _ => None,
        })
        .collect();
    assert_eq!(axes, [(vec![0, 2], false)]);
    let mut env = Env::<f64>::new(&sum.graph, 0);
    let xs: Vec<f64> = (1..=24).map(|n| n as f64).collect();
    env.set(&sum.graph, "x", Tensor::from_f64([2, 3, 4], &xs))
        .unwrap();
    let got = eval_graph(&sum.graph, &mut env).unwrap()[0].data.clone();
    // Axis 1 stays, axes 0 and 2 are summed: each of the 3 rows has 8 values.
    let want: Vec<f64> = (0..3)
        .map(|j| {
            (0..2)
                .flat_map(|i| (0..4).map(move |k| (i * 12 + j * 4 + k + 1) as f64))
                .sum()
        })
        .collect();
    assert_eq!(got, want);
    let kept = compile_fn(src, "g").unwrap();
    let out = kept.graph.outputs[0].node;
    assert_eq!(&kept.graph.ty(out).shape, &[1, 3, 1]);
    let kept_axes: Vec<_> = kept
        .graph
        .nodes
        .iter()
        .filter_map(|n| match &n.op {
            Op::Reduce { axes, keep, .. } => Some((axes.clone(), *keep)),
            _ => None,
        })
        .collect();
    assert_eq!(kept_axes, [(vec![0, 2], true)]);
    let mean = compile_fn(src, "h").unwrap();
    let divisor = mean.graph.nodes.iter().find_map(|n| match n.op {
        Op::Const(v) => Some(v),
        _ => None,
    });
    assert_eq!(divisor, Some(6.0));
    let mut env = Env::<f64>::new(&mean.graph, 0);
    env.set(
        &mean.graph,
        "x",
        Tensor::from_f64([2, 3], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]),
    )
    .unwrap();
    let got = eval_graph(&mean.graph, &mut env).unwrap()[0].data[0];
    assert!((got - 3.5).abs() < 1e-12, "{got}");
    let relu = compile_fn(src, "r").unwrap();
    let mut env = Env::<f64>::new(&relu.graph, 0);
    env.set(
        &relu.graph,
        "x",
        Tensor::from_f64([2, 3], &[-1.0, 2.0, 0.0, 3.0, -4.0, 1.0]),
    )
    .unwrap();
    let got = eval_graph(&relu.graph, &mut env).unwrap()[0].data.clone();
    assert_eq!(got, [0.0, 2.0, 0.0, 3.0, 0.0, 1.0]);
    let parsed = "fn f(x: f32[2, 3]) -> f32 { return sum(x, 0, 1); }\n";
    frugl_front::parse(parsed)
        .unwrap_or_else(|e| panic!("{}", frugl_front::render_all(&[e], "t", parsed)));
    compile_fn(parsed, "f")
        .unwrap_or_else(|e| panic!("{}", frugl_front::render_all(&e, "t", parsed)));
}

#[test]
fn max_and_min_take_a_value_or_a_named_axis() {
    let src = "\
model M { param w: f32[2, 3] = zeros; }
optimizer Clip(lr: f32) { step(p, g, t) { p = p - lr * max(min(g, 1.0), -1.0); } }
train run {
  model M;
  data d = tokens(\"d.bin\", 1, 2);
  loss sum(max(model.w, 0.0)) + 10.0 * sum(min(model.w, axis = 1))
    + 100.0 * sum(max(model.w, axis = 0, keep)) + 1000.0 * sum(min(model.w, 0.5))
    + 10000.0 * max(pi, 3);
  optimizer Clip(lr = 0.1);
}
";
    let m = compile(src).unwrap_or_else(|e| panic!("{}", frugl_front::render_all(&e, "t", src)));
    let g = &m.graph;
    let mut env = Env::<f64>::new(g, 0);
    let w = [-1.0, 2.0, 0.5, 3.0, -4.0, 1.0];
    env.set(g, "w", Tensor::from_f64([2, 3], &w)).unwrap();
    env.set(g, "idx", Tensor::from_f64([1, 2], &[0.0, 0.0]))
        .unwrap();
    env.set(g, "tgt", Tensor::from_f64([1, 2], &[0.0, 0.0]))
        .unwrap();
    let loss = eval_graph(g, &mut env).unwrap()[0].data[0];
    // 6.5 from the ReLU, -1 + -4 row minimums, 3 + 2 + 1 column maximums,
    // -3 from clamping at 0.5 and pi.
    let want = 6.5 - 50.0 + 600.0 - 3000.0 + 10000.0 * std::f64::consts::PI;
    assert!((loss - want).abs() < 1e-9, "{loss} vs {want}");
}

/// A window shorter than the scores' rows is kept. A longer one masks
/// nothing more, so it lowers to the plain causal mask.
#[test]
fn causal_mask_takes_a_window() {
    for (w, want) in [(1, Some(1)), (3, Some(3)), (4, None), (9, None)] {
        let src = format!(
            "\
model M {{ param w: f32[4, 4] = zeros; }}
optimizer SGD(lr: f32) {{ step(p, g, t) {{ p = p - lr * g; }} }}
train run {{
  model M;
  data d = tokens(\"d.bin\", 1, 2);
  loss sum(softmax(causal_mask(model.w, window = {w}), -1));
  optimizer SGD(lr = 0.1);
}}
"
        );
        let g = compile(&src).unwrap().graph;
        let masks: Vec<Option<usize>> = (g.nodes.iter())
            .filter_map(|n| match n.op {
                Op::CausalMask { window, .. } => Some(window),
                _ => None,
            })
            .collect();
        assert_eq!(masks, [want], "window = {w}");
    }
}

/// A layer index passed into a function stays a number, so `w[l]` is a
/// slice of the stacked param, as when the loop body is written inline.
#[test]
fn layer_index_arguments_slice_stacked_params() {
    let src = "\
const L = 3;
model M { param w: f32[L, 4, 4] = normal(0.02); }
fn blk(m: M, x: f32[4, 4], l: TY) -> f32[4, 4] { return tanh(x @ m.w[l].T); }
optimizer SGD(lr: f32) { step(p, g, t) { p = p - lr * g; } }
train run {
  model M;
  data d = tokens(\"d.bin\", 2, 4);
  loss mean(cross_entropy(blk(model, blk(model, model.w[0], 1), 2), batch.idx[0]));
  optimizer SGD(lr = 0.1);
}
";
    for ty in ["int", "i32"] {
        let s = src.replace("TY", ty);
        let g = compile(&s)
            .unwrap_or_else(|e| panic!("{}", frugl_front::render_all(&e, "t", &s)))
            .graph;
        let gathers = g
            .nodes
            .iter()
            .filter(|n| matches!(n.op, Op::Gather { .. }))
            .count();
        let slices = g
            .nodes
            .iter()
            .filter(|n| matches!(n.op, Op::Slice { .. }))
            .count();
        // w[0], w[1], w[2] and idx[0].
        assert_eq!((gathers, slices), (0, 4), "{ty}");
    }
}

#[test]
fn let_annotations_check_and_keep_values() {
    let src = "\
fn f[..N, D](x: f32[..N, D]) -> f32[..N, D] {
  let s: f32[..N, 1] = sum(x, -1, keep);
  let k: f32 = 2;
  var y: f32[..N, D] = x * k + s;
  return y;
}
fn g(x: f32[2, 3]) -> f32[2, 3] { return f(x); }
";
    compile(src).unwrap_or_else(|e| panic!("{}", frugl_front::render_all(&e, "t", src)));
    let printed = frugl_front::print(&frugl_front::parse(src).unwrap());
    assert!(printed.contains("  let s: f32[..N, 1] = sum(x, -1, keep);\n"));
    assert!(printed.contains("  var y: f32[..N, D] = x * k + s;\n"));
}

/// Each outermost loop iteration is a layer of its own, even across
/// sibling loops and loops that start below 0, so the planner never groups
/// unrelated code.
#[test]
fn sibling_loops_get_their_own_layers() {
    let src = "\
model M { param w: f32[4, 4] = normal(0.1); }
fn f(m: M, x: f32[2, 4]) -> f32[2, 4] {
  var y = x;
  for h in 0..2 { y = tanh(y @ m.w); }
  for l in 0..2 { y = tanh(y @ m.w.T); }
  for k in -1..1 { y = y * 2.0; }
  return y;
}
optimizer SGD(lr: f32) { step(p, g, t) { p = p - lr * g; } }
train run {
  model M;
  data d = tokens(\"d.bin\", 2, 4);
  loss mean(f(model, model.w[0:2]));
  optimizer SGD(lr = 0.1);
}
";
    let g = compile(src).unwrap().graph;
    let mut layers: Vec<u16> = g.nodes.iter().filter_map(|n| n.origin.layer).collect();
    layers.sort_unstable();
    layers.dedup();
    assert_eq!(layers, [0, 1, 2, 3, 4, 5]);
}

#[test]
fn a_local_named_keep_is_an_axis() {
    let src = "fn f(x: f32[2, 3]) -> f32[2] { let keep = 1; return sum(x, keep); }\n";
    compile(src).unwrap_or_else(|e| panic!("{}", frugl_front::render_all(&e, "t", src)));
}

/// An `int` parameter can size the parameters after it.
#[test]
fn int_parameters_size_later_parameters() {
    let src = "\
model M { param w: f32[4, 3] = zeros; }
fn rows(n: int, x: f32[n, 3]) -> f32[n] { return sum(x, keep, axis = 1)[:, 0]; }
fn f(m: M) -> f32[4] { return rows(4, m.w); }
";
    compile(src).unwrap_or_else(|e| panic!("{}", frugl_front::render_all(&e, "t", src)));
}

#[test]
fn a_train_block_may_share_a_function_name() {
    let src = TINY.replace("train tiny", "train gelu");
    assert_eq!(compile(&src).unwrap().train.unwrap().name, "gelu");
}

#[test]
fn negative_indices_count_from_the_end() {
    let src = "\
model M { param w: f32[3, 4] = zeros; }
optimizer SGD(lr: f32) { step(p, g, t) { p = p - lr * g; } }
train run {
  model M;
  data d = tokens(\"d.bin\", 1, 2);
  loss sum(model.w[-1]) + 10.0 * sum(model.w[:, -2:]) + 100.0 * sum(model.w[-3, :-3]);
  optimizer SGD(lr = 0.1);
}
";
    let g = compile(src).unwrap().graph;
    let mut env = Env::<f64>::new(&g, 0);
    let w: Vec<f64> = (0..12).map(f64::from).collect();
    env.set(&g, "w", Tensor::from_f64([3, 4], &w)).unwrap();
    env.set(&g, "idx", Tensor::from_f64([1, 2], &[0.0, 0.0]))
        .unwrap();
    env.set(&g, "tgt", Tensor::from_f64([1, 2], &[0.0, 0.0]))
        .unwrap();
    let loss = eval_graph(&g, &mut env).unwrap()[0].data[0];
    // Row 2 sums to 38, the last two columns to 2+3+6+7+10+11 = 39 and
    // row 0 without its last 3 columns is 0.
    assert_eq!(loss, 38.0 + 390.0);
}

/// Which elements of each dropout of `g`, in node order, are kept at step
/// `step` of a run with the seed `run`. The params are all ones.
fn dropout_masks(g: &Graph, step: f64, run: f64) -> Vec<Vec<bool>> {
    let mut env = Env::<f32>::new(g, 0);
    env.set(g, "idx", Tensor::from_f64([1, 2], &[0.0, 0.0]))
        .unwrap();
    env.set(g, "tgt", Tensor::from_f64([1, 2], &[0.0, 0.0]))
        .unwrap();
    env.set(g, "n", Tensor::from_f64([], &[step])).unwrap();
    env.set(g, frugl_ir::dropout::SEED, Tensor::from_f64([], &[run]))
        .unwrap();
    let vals = frugl_interp::eval_nodes(g, &env).unwrap();
    let dropouts = (0..g.nodes.len()).filter(|&i| matches!(g.nodes[i].op, Op::Dropout { .. }));
    dropouts
        .map(|i| vals[i].data.iter().map(|&v| v != 0.0).collect())
        .collect()
}

/// Every dropout that ends up in the graph has its own seed, also when one
/// call is inlined for several layers, so the layers drop different
/// elements. All of them read the step number under the optimizer's name
/// for it and the seed of the run. A dropout with probability 0 leaves no
/// node.
#[test]
fn every_dropout_site_has_its_own_seed() {
    let src = "\
model M { param w: f32[8, 64] = ones; }
fn layer(x: f32[8, 64]) -> f32[8, 64] { return dropout(x, 0.5); }
fn f(m: M) -> f32[8, 64] {
  var y = dropout(m.w, 0.0);
  for l in 0..2 { y = y + layer(m.w); }
  return y + m.w.dropout(0.25);
}
optimizer SGD(lr: f32) { step(p, g, n) { p = p - lr * g; } }
train run {
  model M;
  data d = tokens(\"d.bin\", 1, 2);
  loss mean(f(model));
  optimizer SGD(lr = 0.1);
}
";
    let m = compile(src).unwrap_or_else(|e| panic!("{}", frugl_front::render_all(&e, "t", src)));
    let g = &m.graph;
    let drops: Vec<&frugl_ir::Node> = g
        .nodes
        .iter()
        .filter(|n| matches!(n.op, Op::Dropout { .. }))
        .collect();
    let ops: Vec<Op> = drops.iter().map(|n| n.op.clone()).collect();
    let d = |p, seed| Op::Dropout { p, seed };
    assert_eq!(ops, [d(0.5, 0), d(0.5, 1), d(0.25, 2)]);
    assert_eq!(
        (drops[0].origin.layer, drops[1].origin.layer),
        (Some(0), Some(1))
    );

    // One read of the step number, named as the optimizer names it, and
    // one of the run's seed.
    assert_eq!(m.step.unwrap().graph.scalars[0].name, "n");
    let names: Vec<&str> = g.scalars.iter().map(|s| s.name.as_str()).collect();
    assert_eq!(names, ["n", frugl_ir::dropout::SEED]);
    let [_, step, run] = drops[0].args[..] else {
        panic!("{:?}", drops[0].args)
    };
    assert_eq!(g.node(step).op, Op::Scalar(0));
    assert_eq!(g.node(run).op, Op::Scalar(1));
    assert!(drops.iter().all(|n| n.args[1..] == [step, run]));

    // The two layers get the same input and drop different elements of it.
    // Each of them drops other elements at the next step and in a run
    // with another seed.
    let differ = |a: &[bool], b: &[bool]| a.iter().zip(b).filter(|(a, b)| a != b).count();
    let (now, next) = (dropout_masks(g, 1.0, 0.0), dropout_masks(g, 2.0, 0.0));
    let other = dropout_masks(g, 1.0, 1.0);
    assert_eq!(now, dropout_masks(g, 1.0, 0.0));
    let pairs = [
        (&now[0], &now[1]),
        (&now[0], &next[0]),
        (&now[1], &next[1]),
        (&now[0], &other[0]),
        (&now[1], &other[1]),
        // Layer 0 of one run does not get the mask of layer 1 of another.
        (&now[1], &other[0]),
    ];
    for (a, b) in pairs {
        let n = differ(a, b);
        assert!((200..312).contains(&n), "{n} of 512 elements differ");
    }

    // For evaluation the graph has no dropout and reads no scalar.
    let eval = g.eval_mode();
    let mut env = Env::<f32>::new(&eval, 0);
    for name in ["idx", "tgt"] {
        env.set(&eval, name, Tensor::from_f64([1, 2], &[0.0, 0.0]))
            .unwrap();
    }
    assert_eq!(eval_graph(&eval, &mut env).unwrap()[0].data, [4.0]);
}

/// A function checked on its own, with no optimizer to name the step
/// number, may use dropout, also when a parameter is named `t`.
#[test]
fn dropout_checks_without_an_optimizer() {
    let src = "fn f(t: f32[2, 3]) -> f32[2, 3] { return dropout(t, 0.1); }\n";
    compile(src).unwrap_or_else(|e| panic!("{}", frugl_front::render_all(&e, "t", src)));
}

/// A causal convolution written with `shift`, and a running sum over the
/// rows written with `decay_mul`, give the values written out by hand.
#[test]
fn shift_and_decay_mul_run_along_an_axis() {
    let src = "\
const T = 4;  const C = 2;
model M { param x: f32[T, C] = zeros; }
fn conv(x: f32[T, C]) -> f32[T, C] {
  return 2.0 * x + 0.5 * shift(x, 1, axis = 0) + shift(x, 3, axis = 0) + shift(x, 4, axis = 0);
}
fn cumsum(x: f32[T, C]) -> f32[T, C] {
  let one = 0.0 * x[:, :1] + 1.0;
  return decay_mul(one, one, x, 0.0 * x[:, 0]);
}
optimizer SGD(lr: f32) { step(p, g, t) { p = p - lr * g; } }
train run {
  model M;
  data d = tokens(\"d.bin\", 1, 2);
  loss sum(exp(conv(model.x))) + sum(exp(cumsum(model.x)));
  optimizer SGD(lr = 0.1);
}
";
    let m = compile(src).unwrap_or_else(|e| panic!("{}", frugl_front::render_all(&e, "t", src)));
    let g = &m.graph;
    let x: Vec<f64> = (0..8).map(|i| (i as f64 * 1.7).sin()).collect();
    let mut env = Env::<f64>::new(g, 0);
    env.set(g, "x", Tensor::from_f64([4, 2], &x)).unwrap();
    for name in ["idx", "tgt"] {
        env.set(g, name, Tensor::from_f64([1, 2], &[0.0, 0.0]))
            .unwrap();
    }
    let loss = eval_graph(g, &mut env).unwrap()[0].data[0];
    let at = |t: usize, c: usize| x[t * 2 + c];
    let mut want = 0.0;
    for (t, c) in (0..8).map(|i| (i / 2, i % 2)) {
        let back = |k: usize| if t >= k { at(t - k, c) } else { 0.0 };
        want += (2.0 * at(t, c) + 0.5 * back(1) + back(3)).exp();
        want += (0..=t).map(|i| at(i, c)).sum::<f64>().exp();
    }
    assert!((loss - want).abs() < 1e-12, "{loss} vs {want}");
}

/// A rotation of the two halves of each row, as RoPE does, joined with
/// `concat`, and clipped with elementwise `max` and `min`. It lowers to one
/// concat node and gives the values written out by hand.
#[test]
fn concat_joins_a_rotation() {
    let src = "\
const T = 3;  const H = 2;
model M { param w: f32[T, 2*H] = normal(0.5); }
fn rotate[D](c: f32[D], s: f32[D], x: f32[T, 2*D]) -> f32[T, 2*D] {
  let x1 = x[:, :D];
  let x2 = x[:, D:];
  return concat(x1 * c - x2 * s, x2 * c + x1 * s, axis = -1);
}
optimizer SGD(lr: f32) { step(p, g, t) { p = p - lr * g; } }
train run {
  model M;
  data d = tokens(\"d.bin\", 1, 2);
  loss sum(max(min(rotate(cos(arange(H)), sin(arange(H)), model.w), 1.0), -1.0));
  optimizer SGD(lr = 0.1);
}
";
    let m = compile(src).unwrap_or_else(|e| panic!("{}", frugl_front::render_all(&e, "t", src)));
    let g = &m.graph;
    let concats: Vec<&Op> = g
        .nodes
        .iter()
        .map(|n| &n.op)
        .filter(|op| matches!(op, Op::Concat { .. }))
        .collect();
    assert_eq!(concats, [&Op::Concat { axis: 1 }]);
    let w: Vec<f64> = (0..12).map(|i| (i as f64 - 5.5) * 0.3).collect();
    let mut env = Env::<f64>::new(g, 0);
    env.set(g, "w", Tensor::from_f64([3, 4], &w)).unwrap();
    env.set(g, "idx", Tensor::from_f64([1, 2], &[0.0, 0.0]))
        .unwrap();
    env.set(g, "tgt", Tensor::from_f64([1, 2], &[0.0, 0.0]))
        .unwrap();
    let loss = eval_graph(g, &mut env).unwrap()[0].data[0];
    let mut want = 0.0;
    for r in w.chunks(4) {
        for j in 0..2 {
            let (c, s) = ((j as f64).cos(), (j as f64).sin());
            let (x1, x2) = (r[j], r[j + 2]);
            want += (x1 * c - x2 * s).clamp(-1.0, 1.0) + (x2 * c + x1 * s).clamp(-1.0, 1.0);
        }
    }
    assert!((loss - want).abs() < 1e-12, "{loss} vs {want}");
    assert!(m.step.is_some());
}

/// A function on its own has its tensor parameters as inputs, whatever
/// their dtype, and the params of its model.
#[test]
fn one_function_compiles_without_a_train_block() {
    let src = "
const N = 3;  const C = 2;
model Table { param w: f32[4, C] = zeros from \"table.weight\";  param b: f32[C] = zeros; }
fn pick(m: Table, at: i32[N], by: f32[N, 1]) -> f32[N, C] { return m.w[at] * by + m.b; }
fn twice[..S](x: f32[..S]) -> f32[..S] { return x + x; }
fn two() { return 2; }
";
    let f = compile_fn(src, "pick").unwrap();
    let inputs: Vec<&str> = f.graph.inputs.iter().map(|i| i.name.as_str()).collect();
    assert_eq!(inputs, ["at", "by"]);
    assert_eq!(f.tensors, [("w".to_string(), "table.weight".to_string())]);
    let g = &f.graph;
    let mut env = Env::<f64>::new(g, 0);
    let w: Vec<f64> = (0..8).map(f64::from).collect();
    env.set(g, "w", Tensor::from_f64([4, 2], &w)).unwrap();
    env.set(g, "b", Tensor::from_f64([2], &[0.5, 0.25]))
        .unwrap();
    env.set(g, "at", Tensor::from_f64([3], &[3.0, 0.0, 1.0]))
        .unwrap();
    env.set(g, "by", Tensor::from_f64([3, 1], &[1.0, 2.0, 10.0]))
        .unwrap();
    assert_eq!(g.outputs[0].name, "pick");
    let out = eval_graph(g, &mut env).unwrap();
    assert_eq!(out[0].data, [6.5, 7.25, 0.5, 2.25, 20.5, 30.25]);

    for (name, want) in [
        ("other", "the program has no function `other`"),
        (
            "twice",
            "`twice` has no shapes of its own, only those of a call",
        ),
        ("two", "`two` does not return a tensor"),
    ] {
        let e = compile_fn(src, name).unwrap_err();
        assert_eq!(e[0].message, want);
    }
}

/// The fields of a batch with pictures are inputs only where the loss reads
/// them.
#[test]
fn a_batch_with_pictures_has_their_vectors_and_positions() {
    let src = |loss: &str| {
        format!(
            "
const B = 2;  const T = 3;  const C = 4;
model M {{ param w: f32[5, C] = normal(0.1); }}
fn forward(m: M, idx: i32[B, T], image: f32[B, T, C], at: f32[B, T, 3]) -> f32[B, T, 5] {{
  let x = where(idx.reshape(B, T, 1) == 4, image, m.w[idx]);
  return (x * sum(at, -1, keep)) @ m.w.T;
}}
optimizer SGD(lr: f32) {{ step(p, g, t) {{ p = p - lr * g; }} }}
train run {{
  model M;
  data d = tokens(\"d.bin\", B, T, image = C);
  loss mean(cross_entropy({loss}, batch.tgt));
  optimizer SGD(lr = 0.1);
}}
"
        )
    };
    let inputs = |loss: &str| -> Vec<(String, Vec<usize>)> {
        let m = compile(&src(loss)).unwrap();
        (m.graph.inputs.iter())
            .map(|i| (i.name.clone(), i.ty.shape.clone()))
            .collect()
    };
    let both = inputs("forward(model, batch.idx, batch.image, batch.at)");
    assert_eq!(
        both[2..],
        [
            ("image".to_string(), vec![2, 3, 4]),
            ("at".to_string(), vec![2, 3, 3])
        ]
    );
    assert_eq!(inputs("model.w[batch.idx] @ model.w.T").len(), 2);
}

#[test]
fn a_batch_with_n_grams_has_their_embeddings() {
    let src = "
const B = 2;  const T = 3;  const P = 4;
model M { param w: f32[5, P] = normal(0.1); }
fn forward(m: M, idx: i32[B, T], grams: f32[B, T, P]) -> f32[B, T, 5] {
  return (m.w[idx] + grams) @ m.w.T;
}
optimizer SGD(lr: f32) { step(p, g, t) { p = p - lr * g; } }
train run {
  model M;
  data d = tokens(\"d.bin\", B, T, grams = P, eos = 0);
  loss mean(cross_entropy(forward(model, batch.idx, batch.grams), batch.tgt));
  optimizer SGD(lr = 0.1);
}
";
    let m = compile(src).unwrap();
    let last = m.graph.inputs.last().unwrap();
    assert_eq!(
        (last.name.as_str(), &last.ty.shape[..]),
        ("grams", &[2, 3, 4][..])
    );
    assert_eq!(m.train.unwrap().eos, Some(0));
}

/// One i32 tensor index gathers along its axis. The other axes stay whole.
#[test]
fn a_tensor_index_gathers_along_any_one_axis() {
    let compiled = |src: &str| {
        compile_fn(src, "f")
            .unwrap_or_else(|e| panic!("{}", frugl_front::render_all(&e, "t.frugl", src)))
    };
    let axes = |src: &str| {
        compiled(src)
            .graph
            .nodes
            .iter()
            .filter_map(|n| match n.op {
                Op::Gather { axis } => Some(axis),
                _ => None,
            })
            .collect::<Vec<_>>()
    };
    assert_eq!(
        axes("fn f(x: f32[2, 3], idx: i32[2]) -> f32[2, 3] { return x[idx]; }\n"),
        [0]
    );
    assert_eq!(
        axes("fn f(x: f32[2, 3], idx: i32[2]) -> f32[2, 2] { return x[:, idx]; }\n"),
        [1]
    );
    assert_eq!(
        axes("fn f(x: f32[2, 3, 4], idx: i32[2]) -> f32[2, 3, 2] { return x[:, :, idx]; }\n"),
        [2]
    );
    assert_eq!(
        axes("fn f(x: f32[2, 3], idx: i32[2]) -> f32[2, 3] { return x[idx, :]; }\n"),
        [0]
    );

    let src = "fn f(x: f32[2, 3], idx: i32[2]) -> f32[2, 2] { return x[:, idx]; }\n";
    let g = compiled(src).graph;
    assert_eq!(g.ty(g.outputs[0].node).shape, [2, 2]);
    let mut env = Env::<f64>::new(&g, 0);
    env.set(
        &g,
        "x",
        Tensor::from_f64([2, 3], &[10.0, 11.0, 12.0, 20.0, 21.0, 22.0]),
    )
    .unwrap();
    env.set(&g, "idx", Tensor::from_f64([2], &[2.0, 0.0]))
        .unwrap();
    assert_eq!(
        eval_graph(&g, &mut env).unwrap()[0].data,
        [12.0, 10.0, 22.0, 20.0]
    );

    let src = "\
model M { param w: f32[3, 4] = zeros; }
optimizer SGD(lr: f32) { step(p, g, t) { p = p - lr * g; } }
train run {
  model M;
  data d = tokens(\"d.bin\", 1, 2);
  loss mean(model.w[:, batch.idx]);
  optimizer SGD(lr = 0.1);
}
";
    let m = compile(src).unwrap_or_else(|e| panic!("{}", frugl_front::render_all(&e, "t", src)));
    assert!(
        m.graph
            .nodes
            .iter()
            .any(|n| matches!(n.op, Op::Gather { axis: 1 })),
        "a loss that reads model.w[:, batch.idx] gathers axis 1"
    );
}

/// Rank-1 `@` is the graph of the same reshapes, so it has the same bits.
#[test]
fn vector_matmul_is_the_reshapes_numpy_writes() {
    same(
        "fn f(a: f32[3], b: f32[3]) -> f32[] { return a @ b; }",
        "fn f(a: f32[3], b: f32[3]) -> f32[] { return reshape(reshape(a, 1, 3) @ reshape(b, 3, 1)); }",
    );
    same(
        "fn f(a: f32[3], b: f32[3, 4]) -> f32[4] { return a @ b; }",
        "fn f(a: f32[3], b: f32[3, 4]) -> f32[4] { return reshape(reshape(a, 1, 3) @ b, 4); }",
    );
    same(
        "fn f(a: f32[4, 3], b: f32[3]) -> f32[4] { return a @ b; }",
        "fn f(a: f32[4, 3], b: f32[3]) -> f32[4] { return reshape(a @ reshape(b, 3, 1), 4); }",
    );
    same(
        "fn f(a: f32[3], b: f32[2, 3, 4]) -> f32[2, 4] { return a @ b; }",
        "fn f(a: f32[3], b: f32[2, 3, 4]) -> f32[2, 4] { return reshape(reshape(a, 1, 3) @ b, 2, 4); }",
    );
    same(
        "fn f(a: f32[2, 4, 3], b: f32[3]) -> f32[2, 4] { return a @ b; }",
        "fn f(a: f32[2, 4, 3], b: f32[3]) -> f32[2, 4] { return reshape(a @ reshape(b, 3, 1), 2, 4); }",
    );
    same(
        "fn f(a: f32[3], w: f32[4, 3]) -> f32[4] { return a @ w.T; }",
        "fn f(a: f32[3], w: f32[4, 3]) -> f32[4] { return reshape(reshape(a, 1, 3) @ w.T, 4); }",
    );
}

/// Rank 2 `@` still sets the `.T` flags and makes no reshape.
#[test]
fn matrix_matmul_keeps_its_transpose_flags() {
    let src = "fn f(a: f32[2, 3], b: f32[4, 3]) -> f32[2, 4] { return a @ b.T; }";
    let g = text::print(&compile_fn(src, "f").unwrap().graph);
    assert!(g.contains("matmul("), "{g}");
    assert!(g.contains("tb"), "{g}");
    assert!(!g.contains("reshape"), "{g}");
}

/// `+`, `-` and `*` of i32 tensors give i32 values. Comparisons still work.
#[test]
fn i32_tensors_take_add_sub_and_mul() {
    let src = "fn f(i: i32[3]) -> i32[3] {\n\
               return (i + 1) * (i - 2);\n\
               }\n";
    let f = compile_fn(src, "f")
        .unwrap_or_else(|e| panic!("{}", frugl_front::render_all(&e, "t", src)));
    let g = &f.graph;
    let mut env = Env::<f64>::new(g, 0);
    env.set(g, "i", Tensor::from_f64([3], &[0.0, 3.0, 5.0]))
        .unwrap();
    let out = eval_graph(g, &mut env).unwrap();
    assert_eq!(out[0].to_f64(), [-2.0, 4.0, 18.0]);

    let src = "fn f(i: i32[3]) -> bool[3] {\n\
               return i + 1 == 4;\n\
               }\n";
    let f = compile_fn(src, "f")
        .unwrap_or_else(|e| panic!("{}", frugl_front::render_all(&e, "t", src)));
    let g = &f.graph;
    let mut env = Env::<f64>::new(g, 0);
    env.set(g, "i", Tensor::from_f64([3], &[0.0, 3.0, 5.0]))
        .unwrap();
    let out = eval_graph(g, &mut env).unwrap();
    assert_eq!(out[0].to_f64(), [0.0, 1.0, 0.0]);
}
