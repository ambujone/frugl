//! `store k4 for frozen`: weights whose blocks of 32 values are on a grid of 16
//! levels, as those of a GGUF file in Q4_K are, train and sample as they are.

use crate::lora::{CONFIGS, opts, program, temp_dir, trainer, write_base};
use crate::tools::have_cc;
use frugl_ir::DType;
use frugl_train::safetensors::{Out, SafeTensors, write};
use frugl_train::{Checkpoint, Device, Feed, RunOptions, Saved, Trainer, Weights};
use std::path::Path;

/// Puts each block of 32 values of a matrix in the file on 16 levels from its
/// lowest value to its highest.
fn on_grids(file: &Path) {
    let mut st = SafeTensors::open(file).unwrap();
    let tensors = st.tensors.clone();
    let values: Vec<Vec<f32>> = (tensors.iter())
        .map(|t| {
            let mut x = st.read(t).unwrap();
            if t.shape.len() < 2 {
                return x;
            }
            for b in x.chunks_mut(32) {
                let min = b.iter().copied().fold(f32::MAX, f32::min);
                let step = (b.iter().copied().fold(f32::MIN, f32::max) - min) / 15.0;
                b.iter_mut()
                    .for_each(|x| *x = min + step * ((*x - min) / step).round());
            }
            x
        })
        .collect();
    let out: Vec<Out> = (tensors.iter().zip(&values))
        .map(|(t, v)| Out {
            name: t.name.clone(),
            shape: t.shape.clone(),
            data: Box::new(move || Ok(v.into())),
        })
        .collect();
    write(&mut std::fs::File::create(file).unwrap(), &[], &out).unwrap();
}

#[test]
fn weights_on_a_grid_train_as_they_are() {
    let moe = include_str!("qwen3_moe_config.json");
    let moe = moe.replace("\"vocab_size\": 32", "\"vocab_size\": 64");
    for (name, config, targets) in [
        ("k4-llama", CONFIGS[0], "all"),
        ("k4-qwen2", CONFIGS[1], "all"),
        ("k4-experts", &moe[..], "all"),
    ] {
        let dir = temp_dir(name);
        let f32s = program(config, 2, targets);
        write_base(&dir, &f32s, &["_lora_"], 7);
        let base = dir.join("model.safetensors");
        on_grids(&base);
        let stored = |store: &str, weights| {
            let src = f32s.replacen("  steps ", &format!("  store {store};\n  steps "), 1);
            trainer(&dir, &src, weights)
        };
        let run = |t: &Trainer| {
            let from = RunOptions {
                from: Some(t.load_from(&base).unwrap()),
                ..RunOptions::new(6, 3)
            };
            t.run::<f32>(from, |_| {}).unwrap()
        };
        let want = run(&stored("f32 for frozen", Weights::F32)).losses;
        let far = |x: &[f64]| {
            (x.iter().zip(&want))
                .map(|(a, b)| (a - b).abs())
                .sum::<f64>()
        };
        let t = stored(
            "k4 for frozen, q8 for down_w, f32 for attn_norm",
            Weights::Q4,
        );
        let got = run(&t);
        let q4 = far(&run(&stored("q4 for frozen", Weights::Q4)).losses);
        println!(
            "{name}: k4 is off by {:.6}, q4 by {q4:.6}",
            far(&got.losses)
        );
        assert!(far(&got.losses) < q4 / 10.0, "{name}");
        let dtype = |name: &str| {
            let p = t.step.params.iter().find(|p| p.name == name);
            p.unwrap_or_else(|| panic!("no `{name}`")).ty.dtype
        };
        for (param, d) in [
            ("q_w", DType::Q4),
            ("q_w.low", DType::BF16),
            ("up_w", DType::Q4),
            ("wte.low", DType::BF16),
            ("down_w", DType::Q8),
            ("mlp_norm", DType::BF16),
            ("attn_norm", DType::F32),
        ] {
            assert_eq!(dtype(param), d, "{name}: {param}");
        }

        if !have_cc() {
            eprintln!("C part skipped, no `cc` found");
            continue;
        }
        // The C step has the bits of the interpreter.
        let c = t.build_c(&opts(&dir)).unwrap();
        let from = RunOptions {
            from: Some(t.load_from(&base).unwrap()),
            ..RunOptions::new(6, 3)
        };
        let native = t.run_c(&c, from, |_| {}).unwrap();
        assert_eq!(native.losses, got.losses, "{name}");
        assert_eq!(native.env.params, got.env.params, "{name}");

        // What a run saves goes on top of the base, also in a model with its
        // KV cache.
        let ck = t.checkpoint(native.env, 6).unwrap();
        let full = dir.join("full.ck");
        ck.write(&full).unwrap();
        let mut from = t.open_from(&base).unwrap();
        let learned = dir.join("learned.safetensors");
        let what = t.learned(&learned, Some(&mut from)).unwrap();
        t.write_learned(&ck.params, &what, &learned, 6).unwrap();
        // The base has the same values for a program that keeps it otherwise.
        let other = stored("q8 for frozen", Weights::Q8);
        assert!(other.open_from(&learned).is_ok(), "{name}");
        let logits = |file: &Path| {
            let s = t.build_sampler(&opts(&dir), Device::Cpu, Weights::Q4, || {});
            let params = t.open_from(file).unwrap();
            t.with_sampler(&s.unwrap(), params, 5, |m, _| {
                Ok(m.logits(Feed::Window(&[3, 1, 4, 1, 5], 0))?.to_vec())
            })
            .unwrap()
        };
        assert_eq!(logits(&full), logits(&learned), "{name}");

        // Merged weights are whole again, with no low values apart.
        let params = Checkpoint::read(&full).unwrap().params;
        let whole = stored("f32 for frozen", Weights::F32);
        let mut other = whole.load_from(&base).unwrap();
        other.extend(params.iter().filter(|p| p.name.contains("_lora_")).cloned());
        let merged = |t: &Trainer, params: &[Saved], file: &str| {
            t.write_merged(params, &dir.join(file), false).unwrap();
            SafeTensors::open(&dir.join(file)).unwrap()
        };
        let mut got = merged(&t, &params, "k4.safetensors");
        let mut want = merged(&whole, &other, "f32.safetensors");
        assert_eq!(got.tensors.len(), want.tensors.len(), "{name}");
        for t in want.tensors.clone() {
            let of = got.get(&t.name).unwrap().clone();
            assert_eq!(of.shape, t.shape);
            let (x, y) = (got.read(&of).unwrap(), want.read(&t).unwrap());
            let off = x.iter().zip(&y).map(|(x, y)| (x - y).abs());
            assert!(off.fold(0.0, f32::max) < 1e-3, "{name}: {}", t.name);
        }
        // Windows does not remove a library that is loaded.
        drop(c);
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
