//! LoRA on the attention of mixture-of-experts models and on their experts,
//! with the model's own params frozen, on a small model of each kind that `frugl new`
//! takes: 3 layers of 32 channels, each with 8 experts of which a token
//! goes through 3. The `Qwen2MoeForCausalLM` also has a shared expert in
//! each layer and so does the `Qwen3_5MoeForConditionalGeneration`, whose
//! experts are joined in two tensors for each layer and whose first and
//! last layers have a Gated DeltaNet.
//!
//! The gradient of an update in an early layer goes back through the
//! experts of every later layer and through the shares that their routers
//! gave the picked experts. The weights come from the formula of
//! `qwen3_moe.rs`, which checks the logits of the same programs against
//! transformers, those of the first two with 2 layers. A model with a
//! sigmoid gate trains in `muse_glimmer.rs`.

use crate::common::{check_gradient, tensors, value};
use crate::small::portable;
use crate::tools;
use crate::tools::largest;
use frugl_interp::Env;
use frugl_ir::{DType, Leaf};
use frugl_plan::FitError;
use frugl_sched::Target;
use frugl_train::{
    Batch, Device, Lora, NewOptions, RunOptions, Saved, SavedData, Trainer, Tune, Weights,
    hf_program,
};
use std::path::PathBuf;

// `numbers` is for the checks against transformers.

const ROWS: usize = 2;
const CONTEXT: usize = 8;

/// The configs of the models, each with a name and the layers that LoRA
/// adapts.
fn configs() -> [(&'static str, String, &'static str); 5] {
    let layers = |config: &str| {
        let layers = ("\"num_hidden_layers\": 2", "\"num_hidden_layers\": 3");
        assert!(config.contains(layers.0));
        config.replace(layers.0, layers.1)
    };
    let (qwen3, qwen2) = (
        layers(include_str!("qwen3_moe_config.json")),
        layers(include_str!("qwen2_moe_config.json")),
    );
    let qwen3_5 = include_str!("qwen3_5_moe_config.json").into();
    [
        ("qwen3", qwen3.clone(), "q,k,v,o"),
        ("qwen2", qwen2.clone(), "q,k,v,o"),
        ("qwen3_5", qwen3_5, "q,k,v,o"),
        ("qwen3-experts", qwen3, "all"),
        ("qwen2-experts", qwen2, "all"),
    ]
}

/// The program of `config` with rank-2 LoRA on `targets`, for 2 rows of 8
/// tokens, after `edits`.
fn program(config: &str, targets: &str, edits: &[(&str, &str)]) -> frugl_front::Module {
    let o = NewOptions {
        batch: ROWS,
        context: CONTEXT,
        file: "moe.frugl".into(),
        sharded: false,
        lora: Some(Lora::new(2, Lora::targets(targets).unwrap())),
        tune: Tune::Text,
    };
    let mut src = hf_program(config.as_bytes(), &o).unwrap();
    for &(from, to) in edits {
        assert!(src.contains(from), "the program no longer has `{from}`");
        src = src.replacen(from, to, 1);
    }
    frugl_front::compile(&src)
        .unwrap_or_else(|e| panic!("{}", frugl_front::render_all(&e, "moe.frugl", &src)))
}

/// The params of `m` with the values of the formula. The second factor of
/// each update is not zero if `updates`, so that the first has a gradient.
/// Otherwise the LoRA params are left to their inits.
fn params(m: &frugl_front::Module, updates: bool) -> Vec<Saved> {
    let from = &m.train.as_ref().unwrap().tensors;
    let saved = m.graph.params.iter().filter_map(|p| {
        let data: Vec<f32> = match from.iter().find(|(name, _)| *name == p.name) {
            Some((_, from)) => {
                let (names, shape) = tensors(from, &p.ty.shape);
                let n: usize = shape.iter().product();
                let all = names
                    .iter()
                    .flat_map(|name| (0..n).map(move |i| value(name, i)));
                all.collect()
            }
            None if !updates => return None,
            None => (0..p.ty.elems()).map(|i| value(&p.name, i)).collect(),
        };
        Some(Saved {
            name: p.name.clone(),
            shape: p.ty.shape.clone(),
            data: SavedData::F32(data),
        })
    });
    saved.collect()
}

/// A batch whose targets follow from its tokens, so that it can be learned.
fn batch() -> Batch {
    let idx: Vec<f64> = (0..ROWS * CONTEXT)
        .map(|i| ((i * 7 + 3) % 32) as f64)
        .collect();
    Batch {
        tgt: idx.iter().map(|k| (k * 5.0 + 1.0) % 32.0).collect(),
        idx,
        mask: None,
        adv: None,
    }
}

/// A directory with the data files of the program, which only have to
/// exist: every run trains on [`batch`].
fn data(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("frugl-moe-lora-{name}-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let tokens: Vec<u32> = (0..64).map(|i| i % 32).collect();
    for file in ["train.bin", "val.bin"] {
        frugl_train::write_tokens(&dir.join(file), &tokens, 32).unwrap();
    }
    dir
}

/// With b1 = 0, AdamW's first moment after one step is the gradient. Each
/// gradient is checked against central differences of the forward loss in
/// f64, also when the model's own params train too. Then the router and the
/// experts have gradients of their own, which checks the two ways through a
/// mixture that the gradient of a LoRA param takes.
fn gradients_match(model: &str) {
    let b1 = ("AdamW(lr = 1e-3)", "AdamW(lr = 1e-3, b1 = 0.0)");
    let batch = batch();
    let dir = data(&format!("grads-{model}"));
    let configs = configs();
    let (_, config, targets) = configs.iter().find(|c| c.0 == model).unwrap();
    for frozen in [true, false] {
        let mut edits = vec![b1];
        if !frozen {
            edits.push(("  freeze    ", "  // not frozen: "));
        }
        let m = program(config, targets, &edits);
        let mut t = Trainer::with_weights(&m, &dir, None, Weights::F32).unwrap();
        t.fit(None).unwrap();
        let start = || RunOptions {
            from: Some(params(&m, true)),
            batch: Some(&batch),
            ..RunOptions::new(1, 0)
        };
        let run = t.run::<f64>(start(), |_| {}).unwrap();
        let env: Env<f64> = t.start_env(start()).unwrap();
        let loss = t.forward(&env, &batch).unwrap().0;
        assert!((run.losses[0] - loss).abs() < 1e-12, "{loss}");

        let g = &t.step;
        let (mut checked, mut worst) = (Vec::new(), 0.0f64);
        for (s, grad) in g.states.iter().zip(&run.env.states) {
            let Some(name) = s.name.strip_prefix("m.") else {
                continue;
            };
            let leaf = g.lookup(name).unwrap();
            assert!(matches!(leaf, Leaf::Param(_)), "{name}");
            worst = worst.max(check_gradient(&t, &batch, &env, name, &grad.data, 1e-5));
            assert!(
                grad.data.iter().any(|&x| x.abs() > 1e-6),
                "{name} has no gradient"
            );
            checked.push(name.to_string());
        }
        println!(
            "{model}, frozen {frozen}: {} gradients, largest difference {worst:.1e}",
            checked.len()
        );
        // The LoRA params train, and when nothing is frozen every param
        // of the model does too: the router, the experts and a shared
        // expert's gate among them. The step holds the params of a layer
        // apart, as `name.0` and so on.
        for p in &g.params {
            let of = |c: &String| {
                c.strip_prefix(&p.name)
                    .is_some_and(|r| r.is_empty() || r.starts_with('.'))
            };
            let trains = !frozen || p.name.contains("_lora_");
            assert_eq!(checked.iter().any(of), trains, "{model}: {}", p.name);
        }
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn qwen3_gradients_match_central_differences() {
    gradients_match("qwen3");
}

#[test]
fn qwen2_gradients_match_central_differences() {
    gradients_match("qwen2");
}

#[test]
fn qwen3_5_gradients_match_central_differences() {
    gradients_match("qwen3_5");
}

#[test]
fn qwen3_expert_gradients_match_central_differences() {
    gradients_match("qwen3-experts");
}

#[test]
fn qwen2_expert_gradients_match_central_differences() {
    gradients_match("qwen2-experts");
}

/// A step in less memory than its smallest plan reads the frozen weights from the
/// disk, an expert layer at a time, and gives the bits of the interpreter and of
/// the step with all of them in memory. So does one that has room for a part of
/// them on the disk only. The experts are also in fp4, next to other weights in
/// bf16.
#[test]
fn a_step_on_the_cpu_reads_its_weights_from_the_disk() {
    let dir = data("disk");
    let configs = configs();
    let (_, config, targets) = configs.iter().find(|c| c.0 == "qwen3_5").unwrap();
    // The part that stays in memory is a multiple of 64 KiB.
    let size = r#""moe_intermediate_size": "#;
    let config = config.replace(&format!("{size}32"), &format!("{size}128"));
    let batch = batch();
    let fp4 = "  store bf16 for frozen, fp4 for gate_up_w, down_w;\n  steps ";
    for (weights, store) in [
        (Weights::Bf16, None),
        (Weights::Q4, None),
        (Weights::Bf16, Some(fp4)),
    ] {
        let edits: Vec<_> = store.iter().map(|&s| ("  steps ", s)).collect();
        let m = program(&config, targets, &edits);
        if store.is_some() {
            let t = Trainer::with_weights(&m, &dir, None, weights).unwrap();
            let of = |d| t.step.params.iter().filter(move |p| p.ty.dtype == d);
            assert!(of(DType::Fp4).any(|p| p.name == "gate_up_w"));
            assert!(of(weights.dtype()).next().is_some());
        }
        let new = || Trainer::with_weights(&m, &dir, None, weights).unwrap();
        let e = new().plan_for(&new().step, Some(1024), Target::Cpu);
        let Err(FitError::TooBig { best, .. }) = &e else {
            panic!("the step runs in 1 KiB");
        };
        let budget = best.total_bytes() - 1;
        let mut t = new();
        t.host_memory = Some(budget);
        let f = t.fit(Some(budget)).unwrap();
        let h = f.hosted.as_ref().expect("no weights lie on the disk");
        assert!(h.disk == h.bytes && h.read >= h.disk, "{h}");
        assert!(f.outside < h.disk && f.total_bytes() <= budget, "{h}");
        assert!(h.names.iter().any(|n| n == "gate_up_w"), "{h}");
        assert!(f.describe().unwrap().contains(&h.to_string()));
        let mut in_memory = new();
        in_memory.step = f.graph.clone();
        let start = || RunOptions {
            from: Some(params(&m, true)),
            batch: Some(&batch),
            ..RunOptions::new(5, 3)
        };
        let c = |t: &Trainer| {
            let c = t.build_native(&portable(), Device::Cpu, || {}).unwrap();
            t.run_c(&c, start(), |_| {}).unwrap()
        };
        let want = t.run::<f32>(start(), |_| {}).unwrap();
        let mut some = new();
        let room = h.bytes - (50 << 10);
        (some.host_memory, some.disk) = (Some(budget), Some(room));
        let f = some.fit(Some(budget)).unwrap();
        let part = f.hosted.as_ref().expect("no weights lie on the disk");
        assert!(0 < part.disk && part.disk <= room, "{part}");
        assert!(part.read < h.read && part.bytes == h.bytes, "{part}");
        assert!(f.outside >= part.bytes - part.disk && f.total_bytes() <= budget);
        // 64 KiB at the front of the largest param stay in memory.
        assert_eq!(part.bytes - part.disk, 64 << 10);
        assert_eq!(part.names[0], "gate_up_w");
        for run in [c(&t), c(&some), c(&in_memory)] {
            assert_eq!(run.losses, want.losses);
            assert!(run.env.params == want.env.params && run.env.states == want.env.states);
        }
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

/// `fp4 for` stores the params that it names in fp4 next to others in every
/// dtype. One that cannot be quantized is in bf16 where the others are
/// quantized and like the others where they are not.
#[test]
fn fp4_is_for_the_params_that_the_clause_names() {
    let dir = data("fp4");
    let configs = configs();
    let (_, config, targets) = configs.iter().find(|c| c.0 == "qwen3").unwrap();
    for weights in [
        Weights::Bf16,
        Weights::F16,
        Weights::F32,
        Weights::Q8,
        Weights::Q4,
    ] {
        let d = weights.dtype();
        let store = format!("  store {d} for frozen, fp4 for up_w, down_w, mlp_norm;\n  steps ");
        let m = program(config, targets, &[("  steps ", &store)]);
        assert_eq!(Weights::of(&m), weights);
        let t = Trainer::with_weights(&m, &dir, None, weights).unwrap();
        let of = |name: &str| {
            let p = t.step.params.iter().find(|p| p.name == name);
            p.unwrap_or_else(|| panic!("no `{name}`")).ty.dtype
        };
        assert_eq!([of("up_w"), of("down_w")], [DType::Fp4; 2], "{d}");
        assert_eq!(of("gate_w"), d);
        let whole = if d.is_quantized() { DType::BF16 } else { d };
        assert_eq!(of("mlp_norm"), whole, "{d}");
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

/// Training moves only the LoRA params and learns the batch, the same in
/// the interpreter and in C, with the frozen params in bf16 and in q4. The
/// arena of the compiled step is the plan, and with q4 also in a budget that
/// needs recomputation.
fn trains_as_planned(model: &str) {
    let batch = batch();
    let dir = data(&format!("train-{model}"));
    let configs = configs();
    let (_, config, targets) = configs.iter().find(|c| c.0 == model).unwrap();
    let m = program(config, targets, &[]);
    for weights in [Weights::Bf16, Weights::Q4] {
        let fitted = |budget: Option<u64>| {
            let mut t = Trainer::with_weights(&m, &dir, None, weights).unwrap();
            let fit = t.fit(budget).unwrap();
            (t, fit)
        };
        let (t, plan) = fitted(None);
        let d = weights.dtype();
        for p in &t.step.params {
            let experts = ["gate_w", "up_w", "down_w", "gate_up_w", "shared_"];
            if experts.iter().any(|w| p.name.starts_with(w)) {
                assert_eq!(p.ty.dtype, d, "{}", p.name);
            }
        }
        let start = || RunOptions {
            from: Some(params(&m, false)),
            batch: Some(&batch),
            ..RunOptions::new(40, 3)
        };
        let before = (t.checkpoint(t.start_env::<f32>(start()).unwrap(), 0)).unwrap();
        let run = t.run::<f32>(start(), |_| {}).unwrap();
        let (first, last) = (run.losses[0], run.losses[39]);
        println!("{model}, {d}: loss {first:.4} to {last:.4} in 40 steps");
        assert!(last < first - 0.5, "{d}: {:?}", run.losses);
        let after = t.checkpoint(run.env.clone(), 40).unwrap();
        only_lora_moved(&before.params, &after.params);
        assert!(after.states.iter().all(|s| s.name.contains("_lora_")));

        if !tools::have_cc() {
            eprintln!("C part skipped, no `cc` found");
            continue;
        }
        let c = t.build_c(&portable()).unwrap();
        // The arena holds a 64-byte header before the planned memory.
        assert_eq!(c.step_arena_bytes as u64, plan.total_bytes() + 64);
        let native = t.run_c(&c, start(), |_| {}).unwrap();
        assert_eq!(native.losses, run.losses, "{model}, {d}");
        assert_eq!(native.env.params, run.env.params, "{model}, {d}");
        if weights != Weights::Q4 {
            continue;
        }

        let budget = plan.total_bytes() - plan.plan.layout.transient_bytes / 4;
        let (small, less) = fitted(Some(budget));
        assert!(
            less.recomputed > 0 && less.total_bytes() <= budget,
            "{model}, {d}"
        );
        let c = small.build_c(&portable()).unwrap();
        assert_eq!(c.step_arena_bytes as u64, less.total_bytes() + 64);
        let recomputed = small.run_c(&c, start(), |_| {}).unwrap();
        assert_eq!(recomputed.losses, run.losses, "{model}, {d}");
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn qwen3_lora_trains_as_planned() {
    trains_as_planned("qwen3");
}

#[test]
fn qwen2_lora_trains_as_planned() {
    trains_as_planned("qwen2");
}

#[test]
fn qwen3_5_lora_trains_as_planned() {
    trains_as_planned("qwen3_5");
}

#[test]
fn qwen3_expert_lora_trains_as_planned() {
    trains_as_planned("qwen3-experts");
}

#[test]
fn qwen2_expert_lora_trains_as_planned() {
    trains_as_planned("qwen2-experts");
}

/// A CUDA step with frozen weights in q4 takes GPU memory outside its
/// arena, where its GEMMs widen them. The most is for the LM head, in f32 for
/// an evaluation. With weights in f32 the most is for the sums over tiles of
/// the products with the head, which has 32 columns.
#[test]
fn cuda_steps_count_memory_outside_the_arena() {
    let (v, c) = (4096, 32);
    let qwen3 = include_str!("qwen3_moe_config.json");
    let m = program(
        qwen3,
        "q,k,v,o",
        &[
            ("const V = 32;", "const V = 4096;"),
            ("const T = 8;", "const T = 32;"),
        ],
    );
    let outside = |w| {
        let mut t = Trainer::for_plan(&m, w).unwrap();
        t.fit_for(None, Target::Cuda).unwrap().outside
    };
    assert_eq!(outside(Weights::F32), 2 * 4 * v * c);
    assert_eq!(outside(Weights::Q4), 4 * v * c);
}

/// `frugl export --merge-lora` adds the trained updates to the weights of
/// the attention and of each expert. The model without LoRA then computes the logits of the model
/// with it from the merged file, and other logits from its own weights.
#[test]
fn merged_updates_load_as_the_model_without_lora() {
    let batch = batch();
    let dir = data("merge");
    for (model, config, targets) in configs() {
        let m = program(&config, targets, &[]);
        let t = Trainer::with_weights(&m, &dir, None, Weights::F32).unwrap();
        let start = RunOptions {
            from: Some(params(&m, false)),
            batch: Some(&batch),
            ..RunOptions::new(10, 3)
        };
        let run = t.run::<f32>(start, |_| {}).unwrap();
        let tuned = t.checkpoint(run.env, 10).unwrap().params;
        let path = dir.join("merged.safetensors");
        let lines = t.write_merged(&tuned, &path, false).unwrap();
        // A line for each linear layer with LoRA, which has two params.
        let lora = m.graph.params.iter().filter(|p| p.name.contains("_lora_"));
        assert_eq!(lines.len(), lora.count() / 2, "{model}: {lines:?}");
        assert!(
            lines.iter().all(|l| l.contains("_w`, scale 2")),
            "{lines:?}"
        );

        let o = NewOptions {
            batch: ROWS,
            context: CONTEXT,
            file: "moe.frugl".into(),
            sharded: false,
            lora: None,
            tune: Tune::Text,
        };
        let src = hf_program(config.as_bytes(), &o).unwrap();
        let base = frugl_front::compile(&src).unwrap();
        let base = Trainer::with_weights(&base, &dir, None, Weights::F32).unwrap();
        let logits = |t: &Trainer, p: Vec<Saved>| {
            let start = RunOptions {
                from: Some(p),
                ..RunOptions::new(0, 0)
            };
            let env = t.start_env::<f64>(start).unwrap();
            t.forward(&env, &batch).unwrap().1
        };
        let apart = |a: &[f64], b: &[f64]| {
            let diff = a.iter().zip(b).map(|(a, b)| (a - b).abs());
            largest(diff)
        };
        let want = logits(&t, tuned);
        let merged = base.load_from(&path).unwrap();
        assert!(apart(&want, &logits(&base, merged)) < 1e-5, "{model}");
        assert!(
            apart(&want, &logits(&base, params(&m, false))) > 1e-3,
            "{model}"
        );
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

/// A LoRA on the experts that cannot be merged stops the export, though the
/// others can be merged.
#[test]
fn a_lora_on_experts_that_cannot_be_merged_is_an_error() {
    let dir = data("unmerged");
    let path = dir.join("merged.safetensors");
    let (_, config, targets) = &configs()[3];
    let down =
        "g @ m.down_w[l][idx].T + expert_lora(g, m.down_lora_a[l][idx], m.down_lora_b[l][idx])";
    let gate = "expert_lora(x, m.gate_lora_a[l][idx], m.gate_lora_b[l][idx])";
    let up = "expert_lora(x, m.up_lora_a[l][idx], m.up_lora_b[l][idx])";
    let all: [(&[(&str, &str)], _, _); 4] = [
        // It reads another value than the weight.
        (
            &[(
                down,
                "g @ m.down_w[l][idx].T + expert_lora(tanh(g), m.down_lora_a[l][idx], m.down_lora_b[l][idx])",
            )],
            ["down_lora_a", "down_lora_b"],
            "down_w",
        ),
        // Its matrices are those of another expert.
        (
            &[(
                down,
                "g @ m.down_w[l][idx].T + expert_lora(g, m.down_lora_a[l][(idx as f32 * 0.0) as i32], m.down_lora_b[l][(idx as f32 * 0.0) as i32])",
            )],
            ["down_lora_a", "down_lora_b"],
            "down_w",
        ),
        // It adapts the weight and not the output.
        (
            &[(
                down,
                "g @ (m.down_w[l][idx] + m.down_lora_b[l][idx] @ m.down_lora_a[l][idx]).T",
            )],
            ["down_lora_a", "down_lora_b"],
            "down_w",
        ),
        // Two layers share the matrices that one index picked.
        (
            &[
                (
                    "  let g = silu(",
                    "  let a = m.gate_lora_a[l][idx];\n  let g = silu(",
                ),
                (gate, "expert_lora(x, a, m.gate_lora_b[l][idx])"),
                (up, "expert_lora(x, a, m.up_lora_b[l][idx])"),
            ],
            ["gate_lora_a", "_lora_b"],
            "_w",
        ),
    ];
    for (edits, lora, weight) in all {
        let m = program(config, targets, edits);
        let t = Trainer::with_weights(&m, &dir, None, Weights::F32).unwrap();
        let err = t.write_merged(&params(&m, true), &path, false).unwrap_err();
        let names = lora.iter().all(|n| err.contains(&format!("{n}`")));
        let into = err.contains("cannot be merged into") && err.contains(&format!("{weight}`"));
        assert!(names && into, "{edits:?}: {err}");
        assert!(!path.exists());
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

/// Asserts that `after` holds the frozen params of `before` bit for bit
/// and that every LoRA param moved.
fn only_lora_moved(before: &[Saved], after: &[Saved]) {
    assert_eq!(before.len(), after.len());
    for (a, b) in before.iter().zip(after) {
        assert_eq!(a.name, b.name);
        let same = (a.data.to_f32().iter())
            .zip(b.data.to_f32().iter())
            .all(|(x, y)| x.to_bits() == y.to_bits());
        assert_eq!(same, !a.name.contains("_lora_"), "{}", a.name);
    }
}

/// The CUDA step and the Metal step train the model as the interpreter
/// does, with the frozen params stored as `weights`, in an arena of the
/// planned size. The backward pass reads the experts a token picked as
/// they are stored, which a CUDA kernel does for q8 and q4 too. With bf16
/// and q4 weights the CUDA step rounds the activations to f16, which moves
/// a loss by up to 7e-4 here and by 1e-7 without it. Without a GPU the CUDA
/// step is compiled as C. With `FRUGL_CUDA_NVCC=1` it is built
/// with `nvcc` and runs on the GPU.
fn gpu_steps_train(model: &str, weights: &[Weights]) {
    if !tools::have_cc() {
        eprintln!("skipped, no `cc` found");
        return;
    }
    let cuda = match std::env::var_os("FRUGL_CUDA_NVCC") {
        Some(v) if v == "1" => Device::Cuda,
        _ => Device::CudaEmulated,
    };
    let metal = tools::have_metal().then_some(Device::Metal);
    let batch = batch();
    let dir = data(&format!("gpu-{model}"));
    let configs = configs();
    let (_, config, targets) = configs.iter().find(|c| c.0 == model).unwrap();
    let m = program(config, targets, &[]);
    for &weights in weights {
        let start = || RunOptions {
            from: Some(params(&m, false)),
            batch: Some(&batch),
            ..RunOptions::new(10, 3)
        };
        let mut t = Trainer::with_weights(&m, &dir, None, weights).unwrap();
        let want = t.run::<f32>(start(), |_| {}).unwrap().losses;
        for device in [Some(cuda), metal].into_iter().flatten() {
            let plan = t.fit_for(None, device.target()).unwrap();
            let c = t.build_native(&portable(), device, || {}).unwrap();
            // The arena holds a 64-byte header before the planned memory.
            assert_eq!(
                c.step_arena_bytes as u64,
                plan.total_bytes() - plan.outside + 64
            );
            let rounds = device != Device::Metal && weights != Weights::Q8;
            let limit = if rounds { 1e-3 } else { 1e-4 };
            let run = t.run_c(&c, start(), |_| {}).unwrap();
            for (a, b) in run.losses.iter().zip(&want) {
                assert!(
                    (a - b).abs() < limit * b.abs(),
                    "{model}, {weights:?} on {device:?}: {a}, interpreter {b}"
                );
            }
            assert!(run.losses[9] < run.losses[0], "{:?}", run.losses);
        }
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn qwen3_gpu_steps_train_as_the_interpreter() {
    gpu_steps_train("qwen3", &[Weights::Bf16, Weights::Q8, Weights::Q4]);
}

// The kernels that read each dtype are the same for the other models, so
// each of those takes one.

#[test]
fn qwen2_gpu_steps_train_as_the_interpreter() {
    gpu_steps_train("qwen2", &[Weights::Q4]);
}

#[test]
fn qwen3_5_gpu_steps_train_as_the_interpreter() {
    gpu_steps_train("qwen3_5", &[Weights::Q8]);
}

#[test]
fn qwen3_expert_gpu_steps_train_as_the_interpreter() {
    gpu_steps_train("qwen3-experts", &[Weights::Q4]);
}
