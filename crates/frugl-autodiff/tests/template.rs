//! A program's own optimizer, instantiated for every parameter.

use frugl_autodiff::{
    Optimizer, StepOptions, Template, build_step, build_template_step, build_template_step_with,
};
use frugl_interp::gradcheck::{self, Tolerance};
use frugl_interp::{Env, Tensor, eval_graph, eval_nodes};
use frugl_ir::{Graph, Init, Leaf, Op, Persistent, Phase, text};

const TINY: &str = include_str!("../../../examples/tiny/tiny.frugl");

fn tiny() -> frugl_front::Module {
    frugl_front::compile(TINY)
        .unwrap_or_else(|e| panic!("{}", frugl_front::render_all(&e, "tiny.frugl", TINY)))
}

/// Runs `steps` steps on fixed batches and returns every param and state
/// by name.
fn train(g: &Graph, lr: f64, steps: usize) -> Vec<(String, Vec<f64>)> {
    let mut env = Env::<f64>::new(g, 7);
    let shape = g.inputs[0].ty.shape.clone();
    let n: usize = shape.iter().product();
    for t in 1..=steps {
        let tok = |k: usize| ((k * 7 + t * 3) % 11) as f64;
        let idx: Vec<f64> = (0..n).map(tok).collect();
        let tgt: Vec<f64> = (1..=n).map(tok).collect();
        env.set(g, "idx", Tensor::from_f64(shape.clone(), &idx))
            .unwrap();
        env.set(g, "tgt", Tensor::from_f64(shape.clone(), &tgt))
            .unwrap();
        env.set(g, "lr", Tensor::from_f64([], &[lr])).unwrap();
        env.set(g, "t", Tensor::from_f64([], &[t as f64])).unwrap();
        eval_graph(g, &mut env).unwrap();
    }
    let params = (0..g.params.len() as u32).map(Leaf::Param);
    let states = (0..g.states.len() as u32).map(Leaf::State);
    let mut out: Vec<(String, Vec<f64>)> = params
        .chain(states)
        .map(|l| {
            let name = g.leaf_name(l).unwrap().to_string();
            (name, env.get(g, l).unwrap().to_f64())
        })
        .collect();
    out.sort_by(|a, b| a.0.cmp(&b.0));
    out
}

#[test]
fn program_adamw_matches_the_built_in_adamw() {
    let m = tiny();
    let step = m.step.unwrap();
    assert_eq!(step.values, [("lr".to_string(), 3e-3)]);
    let ours = build_template_step(&m.graph, "loss", &step.graph).unwrap();
    let builtin = Optimizer::AdamW {
        beta1: 0.9,
        beta2: 0.999,
        eps: 1e-8,
        weight_decay: 0.1,
    };
    let reference = build_step(&m.graph, "loss", builtin).unwrap();
    let g = &ours.graph;
    g.validate().unwrap();
    assert_eq!(&text::parse(&text::print(g)).unwrap(), g);
    assert_eq!(ours.grads, reference.grads);

    let (got, want) = (train(g, 1e-3, 3), train(&reference.graph, 1e-3, 3));
    let names = |v: &[(String, Vec<f64>)]| v.iter().map(|x| x.0.clone()).collect::<Vec<_>>();
    assert_eq!(names(&got), names(&want));
    assert!(got.iter().any(|(n, _)| n == "m.qkv_w.1"));
    for ((name, a), (_, b)) in got.iter().zip(&want) {
        for (x, y) in a.iter().zip(b) {
            assert!((x - y).abs() <= 1e-12, "{name}: {x} vs {y}");
        }
    }
}

/// The states of every param start as the program says.
#[test]
fn states_keep_their_first_values() {
    let src = TINY.replacen("state v = zeros;", "state v = ones;", 1);
    let m = frugl_front::compile(&src).unwrap();
    let ours = build_template_step(&m.graph, "loss", &m.step.unwrap().graph).unwrap();
    assert!(ours.graph.states.len() > 2);
    for s in &ours.graph.states {
        let want = match s.name.starts_with("v.") {
            true => Init::Ones,
            false => Init::Zeros,
        };
        assert_eq!(s.init, want, "{}", s.name);
    }
}

#[test]
fn params_of_a_group_use_its_step() {
    let src = TINY.replacen("wd = 0.1);", "wd = 0.1) with wd = 0 for ln*, *_b;", 1);
    let m = frugl_front::compile(&src).unwrap();
    let step = m.step.unwrap();
    let group = &step.groups[0];
    let ours = build_template_step_with(
        &m.graph,
        "loss",
        Template::Each(&step.graph),
        &[(&group.params, Template::Each(&group.graph))],
        &StepOptions::default(),
    )
    .unwrap();
    ours.graph.validate().unwrap();
    // Each step computes its own 1 - b1 ** t and 1 - b2 ** t once.
    let pows = ours
        .graph
        .nodes
        .iter()
        .filter(|n| n.op == Op::Binary(frugl_ir::BinaryOp::Pow))
        .count();
    assert_eq!(pows, 4);
    let adamw = |weight_decay| Optimizer::AdamW {
        beta1: 0.9,
        beta2: 0.999,
        eps: 1e-8,
        weight_decay,
    };
    // After one step each param has moved by its own rule. Later steps
    // would read gradients that the other params' rules changed.
    let run = |g: &Graph| train(g, 1e-3, 1);
    let decay = run(&build_step(&m.graph, "loss", adamw(0.1)).unwrap().graph);
    let none = run(&build_step(&m.graph, "loss", adamw(0.0)).unwrap().graph);
    let got = run(&ours.graph);
    assert_eq!(got.len(), decay.len());
    let mut in_group = 0;
    for (((name, a), (_, d)), (_, n)) in got.iter().zip(&decay).zip(&none) {
        // `qkv_b.1`, `m.qkv_b.1` and `v.lnf_w` belong to the declared
        // params `qkv_b` and `lnf_w`.
        let param = name.trim_start_matches("m.").trim_start_matches("v.");
        let param = param.split('.').next().unwrap();
        let want = if group.params.iter().any(|p| p == param) {
            in_group += 1;
            n
        } else {
            d
        };
        for (x, y) in a.iter().zip(want) {
            assert!((x - y).abs() <= 1e-12, "{name}: {x} vs {y}");
        }
    }
    // 8 params split in 2 layers: the stacked param, its 2 slices and their
    // m and v. 2 params that are not split, with their m and v.
    assert_eq!(in_group, 8 * (1 + 2 + 2 * 2) + 2 * 3);
    // Decay moves the norm weights, so the test can tell the two apart.
    let lnf_w = |v: &[(String, Vec<f64>)]| v.iter().find(|x| x.0 == "lnf_w").unwrap().1.clone();
    let (a, b) = (lnf_w(&decay), lnf_w(&none));
    assert!(a.iter().zip(&b).all(|(x, y)| (x - y).abs() > 1e-7));
}

#[test]
fn values_shared_by_all_params_are_computed_once() {
    let m = tiny();
    let s = build_template_step(&m.graph, "loss", &m.step.unwrap().graph).unwrap();
    let g = &s.graph;
    let pows = g
        .nodes
        .iter()
        .filter(|n| n.op == Op::Binary(frugl_ir::BinaryOp::Pow))
        .collect::<Vec<_>>();
    // 1 - b1 ** t and 1 - b2 ** t.
    assert_eq!(pows.len(), 2);
    assert!(pows.iter().all(|n| n.ty.rank() == 0));
    let update: Vec<_> = g
        .nodes
        .iter()
        .filter(|n| n.origin.phase == Phase::Update)
        .collect();
    assert!(update.iter().all(|n| n.origin.span.is_some()));
    assert!(
        update
            .iter()
            .any(|n| n.origin.scope == "update/wte" && n.ty.shape == g.params[0].ty.shape)
    );
}

/// A state starts as the optimizer says for every param.
#[test]
fn states_keep_their_initializer() {
    let src = "optimizer Ones(lr: f32) {
  state v = ones;
  step(p, g, t) { v = 0.9 * v + 0.1 * g * g; p = p - lr * g * rsqrt(v); }
}
";
    let tiny = TINY.replace("AdamW(lr = 3e-3, wd = 0.1)", "Ones(lr = 3e-3)");
    let m = frugl_front::compile(&format!("{src}{tiny}")).unwrap();
    let g = build_template_step(&m.graph, "loss", &m.step.unwrap().graph)
        .unwrap()
        .graph;
    assert!(!g.states.is_empty());
    assert!(g.states.iter().all(|s| s.init == Init::Ones));
}

#[test]
fn steps_with_non_scalar_values_are_rejected() {
    let m = tiny();
    let mut t = m.step.unwrap().graph;
    t.nodes.iter_mut().for_each(|n| {
        if n.ty.rank() == 0 && n.op == Op::Unary(frugl_ir::UnaryOp::Sqrt) {
            n.ty.shape = vec![1];
        }
    });
    let e = build_template_step(&m.graph, "loss", &t).unwrap_err();
    assert!(e.message.contains("scalar"), "{e}");
}

/// The optimizer reads its learning rate by name.
#[test]
fn a_param_with_the_name_of_a_number_of_the_step_is_rejected() {
    let src = TINY
        .replace("param wte:", "param lr:")
        .replace("m.wte", "m.lr");
    let m = frugl_front::compile(&src).unwrap();
    let e = build_template_step(&m.graph, "loss", &m.step.unwrap().graph).unwrap_err();
    assert_eq!(
        e.message,
        "the step reads a number `lr`, so no param or input can have that name: rename it"
    );
}

/// The tiny program with a low-rank term added to the query, key and value
/// projection of each layer, as LoRA adds it, and with `freeze` on every
/// other param.
fn lora() -> frugl_front::Module {
    let mut src = TINY.to_string();
    for (from, to) in [
        (
            "  param lnf_b:  f32[C]          = zeros;\n",
            "  param lnf_b:  f32[C]          = zeros;\n  param lora_down: f32[L, 4, C] = normal(0.1);\n  param lora_up:   f32[L, 3*C, 4] = normal(0.1);\n",
        ),
        (
            "linear(attention(linear(h, m.qkv_w[l], m.qkv_b[l]))",
            "linear(attention(linear(h, m.qkv_w[l], m.qkv_b[l]) + (h @ m.lora_down[l].T) @ m.lora_up[l].T)",
        ),
        ("  steps", "  freeze wte, wpe, *_w, *_b;\n  steps"),
    ] {
        assert!(src.contains(from), "tiny.frugl no longer has `{from}`");
        src = src.replacen(from, to, 1);
    }
    frugl_front::compile(&src)
        .unwrap_or_else(|e| panic!("{}", frugl_front::render_all(&e, "lora.frugl", &src)))
}

/// Frozen params get no gradient, no update and no optimizer state, keep
/// their values, and pass gradients on to the params before them.
#[test]
fn frozen_params_keep_their_values() {
    let m = lora();
    let train_block = m.train.unwrap();
    let step = m.step.unwrap();
    let o = StepOptions {
        frozen: train_block.frozen.clone(),
        ..StepOptions::default()
    };
    let frozen =
        build_template_step_with(&m.graph, "loss", Template::Each(&step.graph), &[], &o).unwrap();
    let full = build_template_step(&m.graph, "loss", &step.graph).unwrap();
    let g = &frozen.graph;
    g.validate().unwrap();
    let name = |g: &Graph, p: u32| g.params[p as usize].name.clone();
    let trained: Vec<String> = frozen.grads.iter().map(|x| name(g, x.0)).collect();
    assert_eq!(
        trained,
        ["lora_down.0", "lora_down.1", "lora_up.0", "lora_up.1"]
    );
    let states: Vec<&str> = g.states.iter().map(|s| s.name.as_str()).collect();
    assert_eq!(
        states,
        [
            "m.lora_down.0",
            "v.lora_down.0",
            "m.lora_down.1",
            "v.lora_down.1",
            "m.lora_up.0",
            "v.lora_up.0",
            "m.lora_up.1",
            "v.lora_up.1"
        ]
    );
    for u in &g.updates {
        if let Persistent::Param(p) = u.target {
            assert!(name(g, p).starts_with("lora_"), "{}", name(g, p));
        }
    }

    // The gradients of the params that train are those of the full step.
    let bind = |g: &Graph| {
        let mut env = Env::<f64>::new(g, 7);
        let shape = g.inputs[0].ty.shape.clone();
        let n: usize = shape.iter().product();
        let tok = |k: usize| ((k * 7 + 3) % 11) as f64;
        let idx: Vec<f64> = (0..n).map(tok).collect();
        let tgt: Vec<f64> = (1..=n).map(tok).collect();
        env.set(g, "idx", Tensor::from_f64(shape.clone(), &idx))
            .unwrap();
        env.set(g, "tgt", Tensor::from_f64(shape, &tgt)).unwrap();
        for s in ["lr", "t"] {
            if g.lookup(s).is_some() {
                env.set(g, s, Tensor::from_f64([], &[1.0])).unwrap();
            }
        }
        env
    };
    let grads = |s: &frugl_autodiff::Step| {
        let vals = eval_nodes(&s.graph, &bind(&s.graph)).unwrap();
        (s.grads.iter())
            .map(|&(p, d)| (name(&s.graph, p), vals[d.index()].to_f64()))
            .collect::<Vec<_>>()
    };
    let (got, all) = (grads(&frozen), grads(&full));
    for (p, d) in &got {
        let want = &all.iter().find(|x| x.0 == *p).unwrap().1;
        for (x, y) in d.iter().zip(want) {
            assert!((x - y).abs() <= 1e-12, "{p}: {x} vs {y}");
        }
    }
    // Layer 0's gradient passes through frozen layer 1 and the frozen LM
    // head. Check it against central differences of the loss.
    let fwd = &m.graph;
    let Some(Leaf::Param(a)) = fwd.lookup("lora_down") else {
        panic!("lora_down is a param")
    };
    let analytic = &got.iter().find(|x| x.0 == "lora_down.0").unwrap().1;
    let coords = [0, 7, 33, 100];
    let picked: Vec<f64> = coords.iter().map(|&i| analytic[i]).collect();
    let loss = fwd.output("loss").unwrap();
    let r = gradcheck::check(
        fwd,
        &bind(fwd),
        loss,
        &Tensor::from_f64([], &[1.0]),
        Leaf::Param(a),
        &picked,
        Some(&coords),
        Tolerance {
            rtol: 1e-5,
            ..Tolerance::default()
        },
    )
    .unwrap();
    assert!(r.passed, "{r:?}");
    assert!(picked.iter().all(|&x| x != 0.0), "{picked:?}");

    // Training moves the low-rank params and leaves the others as they were.
    let before = Env::<f64>::new(g, 7);
    let after = train(g, 1e-2, 3);
    let roots = (0..g.params.len() as u32).filter(|&p| before.params[p as usize].is_some());
    for p in roots {
        let n = name(g, p);
        let was = before.params[p as usize].as_ref().unwrap().to_f64();
        let now = &after.iter().find(|x| x.0 == n).unwrap().1;
        assert_eq!(*now == was, !n.starts_with("lora_"), "{n}");
    }
}
