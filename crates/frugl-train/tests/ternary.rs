//! A LoRA next to weights of three values on every path of the processor: the
//! step in memory and with its weights on the disk, prompts that the products
//! read row by row and packed, and texts on several rows. The compiled model with
//! the portable GEMM gives the bits of the interpreter on each. `cuda.rs`,
//! `vulkan.rs` and `resume.rs` have theirs beside those of the other types.

use crate::lora::{of_three_values, temp_dir};
use crate::small::portable;
use crate::tools::have_cc;
use frugl_ir::DType;
use frugl_plan::FitError;
use frugl_sched::Target;
use frugl_train::{
    Batch, Device, Feed, Kv, Lora, NewOptions, RunOptions, TokenSampling, Trainer, Tune, Weights,
    hf_program,
};
use std::path::Path;

const DENSE: &str = r#"{"architectures": ["Qwen3ForCausalLM"], "head_dim": 32, "hidden_size": 128,
    "intermediate_size": 256, "num_attention_heads": 4, "num_key_value_heads": 2,
    "num_hidden_layers": 3, "rms_norm_eps": 1e-06, "tie_word_embeddings": false,
    "vocab_size": 64}"#;

/// The dense model, and one whose tokens each go through 3 of 8 experts.
fn configs() -> [String; 2] {
    let experts = include_str!("qwen3_moe_config.json")
        .replace("\"hidden_size\": 32", "\"hidden_size\": 128")
        .replace("\"head_dim\": 8", "\"head_dim\": 32")
        .replace(
            "\"moe_intermediate_size\": 32",
            "\"moe_intermediate_size\": 128",
        )
        .replace("\"vocab_size\": 32", "\"vocab_size\": 64");
    [DENSE.into(), experts]
}

/// A LoRA of `config` on two rows of `context` tokens, next to `weights`.
fn trainer(dir: &Path, config: &str, context: usize, weights: Weights) -> Trainer {
    let o = NewOptions {
        batch: 2,
        context,
        file: "m.frugl".into(),
        sharded: false,
        lora: Some(Lora {
            weights: Some(weights),
            ..Lora::new(2, Lora::targets("q,k,v,o").unwrap())
        }),
        tune: Tune::Text,
    };
    let src = hf_program(config.as_bytes(), &o).unwrap();
    let m = frugl_front::compile(&src).unwrap();
    let t = Trainer::with_weights(&m, dir, None, weights).unwrap();
    if weights == Weights::Ternary {
        let stored = |name: &str| {
            let mut all = t.step.params.iter().filter(|p| p.name.starts_with(name));
            all.any(|p| p.ty.dtype == DType::Ternary)
        };
        for name in ["wte", "q_w", "up_w", "down_w", "lm_head"] {
            assert!(stored(name), "`{name}` is not ternary");
        }
    }
    t
}

fn tokens(n: usize) -> Vec<u32> {
    (0..n).map(|i| (i * i + 7 * i + 3) as u32 % 61).collect()
}

/// Five steps in memory and with the weights on the disk have the losses, the
/// params and the optimizer state of the interpreter.
#[test]
fn a_step_has_the_bits_of_the_interpreter_also_from_the_disk() {
    if !have_cc() {
        eprintln!("skipped, no `cc` found");
        return;
    }
    let dir = temp_dir("ternary-step");
    let idx: Vec<f64> = tokens(48).into_iter().map(f64::from).collect();
    let batch = Batch {
        tgt: idx.iter().map(|x| (x * 5.0 + 1.0) % 64.0).collect(),
        idx,
        mask: None,
        adv: None,
    };
    for config in configs() {
        let new = |weights| trainer(&dir, &config, 24, weights);
        let from = of_three_values(&new(Weights::F32));
        let mut disk = new(Weights::Ternary);
        let e = disk.plan_for(&disk.step, Some(1024), Target::Cpu);
        let Err(FitError::TooBig { best, .. }) = &e else {
            panic!("the step runs in 1 KiB");
        };
        let budget = best.total_bytes() - 1;
        disk.host_memory = Some(budget);
        let fit = disk.fit(Some(budget)).unwrap();
        let hosted = fit.hosted.as_ref().expect("no weights lie on the disk");
        assert!(hosted.disk == hosted.bytes && fit.total_bytes() <= budget);
        let mut memory = new(Weights::Ternary);
        memory.step = fit.graph.clone();
        let start = || RunOptions {
            from: Some(from.clone()),
            batch: Some(&batch),
            ..RunOptions::new(5, 3)
        };
        let want = disk.run::<f32>(start(), |_| {}).unwrap();
        assert!(want.losses[4] < want.losses[0], "{:?}", want.losses);
        for t in [&disk, &memory] {
            let c = t.build_native(&portable(), Device::Cpu, || {}).unwrap();
            let got = t.run_c(&c, start(), |_| {}).unwrap();
            assert_eq!(got.losses, want.losses);
            assert!(got.env.params == want.env.params && got.env.states == want.env.states);
        }
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

/// A prompt of 1, 17 and 64 tokens has the logits of the interpreter's forward
/// model, read at once and in chunks of 1, 17 and 64 rows, which the products read
/// row by row, packed and in several blocks. So do the tokens after it.
#[test]
fn prompts_of_one_to_many_rows_have_the_bits_of_the_interpreter() {
    if !have_cc() {
        eprintln!("skipped, no `cc` found");
        return;
    }
    let dir = temp_dir("ternary-prompts");
    let ids = tokens(80);
    let batch = Batch {
        idx: ids.iter().chain(&ids).map(|&x| f64::from(x)).collect(),
        tgt: vec![0.0; 160],
        mask: None,
        adv: None,
    };
    let bits = |x: &[f64]| x.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    for config in configs() {
        let from = of_three_values(&trainer(&dir, &config, 80, Weights::F32));
        let mut t = trainer(&dir, &config, 80, Weights::Ternary);
        let start = RunOptions {
            from: Some(from.clone()),
            ..RunOptions::new(0, 0)
        };
        let env = t.start_env::<f32>(start).unwrap();
        let want: Vec<f64> = (t.forward(&env, &batch).unwrap().1.into_iter())
            .map(f64::from)
            .collect();
        let width = want.len() / 160;
        let logits = t.fwd.outputs.iter().find(|o| o.name == "logits");
        let node = logits.unwrap().node;
        for chunk in [1, 17, 64] {
            t.kv = Ok(Kv::new(&t.fwd, node, chunk, DType::F32).unwrap());
            let sampler = (t.build_sampler(&portable(), Device::Cpu, Weights::Ternary, || {}))
                .unwrap_or_else(|e| panic!("chunks of {chunk}: {e}"));
            t.with_sampler(&sampler, from.clone(), 0, |m, cache| {
                assert!(cache);
                for n in [1, 17, 64] {
                    let mut got = m.logits(Feed::Window(&ids[..n], 0))?;
                    for at in n - 1..n + 2 {
                        if at >= n {
                            got = m.logits(Feed::Next(ids[at], at))?;
                        }
                        let want = &want[at * width..][..got.len()];
                        assert!(bits(&got) == bits(want), "{n} tokens by {chunk}, at {at}");
                    }
                }
                Ok(())
            })
            .unwrap();
        }
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

/// Texts that are written on several rows at once are those of the interpreter.
#[test]
fn texts_on_several_rows_are_those_of_the_interpreter() {
    if !have_cc() {
        eprintln!("skipped, no `cc` found");
        return;
    }
    let dir = temp_dir("ternary-rows");
    for config in configs() {
        let from = of_three_values(&trainer(&dir, &config, 40, Weights::F32));
        let t = trainer(&dir, &config, 40, Weights::Ternary);
        let start = RunOptions {
            from: Some(from),
            ..RunOptions::new(0, 0)
        };
        let env = t.start_env::<f32>(start).unwrap();
        let s = [1, 17, 30].map(|n| TokenSampling {
            prompt: tokens(n),
            tokens: 8,
            temperature: 0.0,
            seed: 0,
            stops: Vec::new(),
            logprob: true,
        });
        let (mut want, mut got) = (Vec::new(), Vec::new());
        t.sample_tokens(&env, &s, 3, |mut texts| {
            want.append(&mut texts);
            Ok(())
        })
        .unwrap();
        let c = t
            .build_with_rows(&portable(), Device::Cpu, 3, || {})
            .unwrap();
        t.sample_tokens_c(&c, &env, &s, |mut texts| {
            got.append(&mut texts);
            Ok(())
        })
        .unwrap();
        assert!(want.len() == 3 && want == got, "{want:?} {got:?}");
    }
    std::fs::remove_dir_all(&dir).unwrap();
}
