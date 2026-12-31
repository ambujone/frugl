//! Models whose experts stay in their files while they write text: a small
//! Qwen 3.5 with Gated DeltaNet layers and 24 experts, of which a layer picks 3
//! for each token. The weights come from a formula.

use crate::common::{tensors, value};
use crate::small::{by_token, dir, from, portable};
use crate::tools;
use frugl_front::Module;
use frugl_ir::DType;
use frugl_train::safetensors::{self, Out};
use frugl_train::{
    COptions, Device, Lora, NewOptions, Rounder, Sampled, Sampler, SavedData, TokenSampling,
    Trainer, Tune, Weights, hf_program,
};
use std::borrow::Cow;
use std::path::{Path, PathBuf};

const CONFIG: &str = include_str!("qwen3_5_moe_config.json");
const T: usize = 24;

/// The model and its file with the matrices rounded to `weights`.
fn model(dir: &Path, weights: Weights) -> (Module, Trainer, PathBuf) {
    let o = NewOptions {
        batch: 1,
        context: T,
        file: "moe.frugl".into(),
        sharded: false,
        lora: Some(Lora::new(2, Lora::targets("q,k,v,o").unwrap())),
        tune: Tune::Text,
    };
    let src = hf_program(CONFIG.as_bytes(), &o).unwrap();
    let m = frugl_front::compile(&src).unwrap();
    let t = Trainer::for_model(&m, dir, None).unwrap();
    let mut file: Vec<(String, Vec<usize>, Vec<f32>)> = Vec::new();
    for (param, from) in &m.train.as_ref().unwrap().tensors {
        let p = m.graph.params.iter().find(|p| p.name == *param).unwrap();
        let (names, shape) = tensors(from, &p.ty.shape);
        let n: usize = shape.iter().product();
        for name in names {
            let data = (0..n).map(|i| value(&name, i)).collect();
            file.push((name, shape.clone(), data));
        }
    }
    let outs: Vec<Out> = (file.iter())
        .map(|(name, shape, data)| Out {
            name: name.clone(),
            shape: shape.clone(),
            data: Box::new(|| Ok(Cow::Borrowed(data))),
        })
        .collect();
    let whole = dir.join("whole.safetensors");
    let mut f = std::fs::File::create(&whole).unwrap();
    safetensors::write(&mut f, &[("format", "pt")], &outs).unwrap();
    let path = dir.join("model.safetensors");
    let r = Rounder::new(CONFIG.as_bytes(), false, weights).unwrap();
    r.file(&whole, &path).unwrap();
    (m, t, path)
}

/// The memory with room for the experts of one layer, for some more and for
/// all of them.
fn limits(t: &Trainer, weights: Weights) -> [u64; 3] {
    let plan = t.sampling_plan(weights).unwrap();
    assert_eq!(plan.slots(), 0);
    let few = plan.with_experts(0).unwrap().unwrap();
    assert_eq!(few.slots(), 8);
    [
        few.chat_bytes(),
        (few.chat_bytes() + plan.chat_bytes()) / 2,
        1 << 30,
    ]
}

fn sampler(t: &Trainer, o: &COptions, weights: Weights) -> Sampler {
    t.build_sampler(o, Device::Cpu, weights, || {}).unwrap()
}

/// C, with the portable GEMM and the one that is there, and frugl's own kernels.
fn backends() -> Vec<COptions> {
    let blas = COptions::default();
    let own = COptions {
        own_kernels: true,
        ..portable()
    };
    match tools::have_cc() {
        true => vec![portable(), blas, own],
        false => vec![own],
    }
}

/// The logits have the same bits as with every weight in memory, however few
/// experts the memory holds, and the plan stays in its limit.
#[test]
fn experts_on_the_disk_change_no_logit() {
    let dir = dir("from-disk");
    let rows: Vec<Vec<u32>> = (0..2)
        .map(|r| {
            (0..T as u32)
                .map(|i| (i * 7 + r * 5 + i * i) % 32)
                .collect()
        })
        .collect();
    let mut all: Vec<_> = backends().into_iter().map(|o| (o, Weights::Q4)).collect();
    all.push((all.last().unwrap().0.clone(), Weights::Q8));
    for (o, weights) in all {
        let (_, mut t, file) = model(&dir, weights);
        let logits = |t: &Trainer, s: &Sampler| {
            let params = t.open_from(&file).unwrap();
            t.with_sampler(s, params, 0, |m, _| {
                let twice = [by_token(m, &rows)?, by_token(m, &rows)?];
                assert_eq!(twice[0], twice[1]);
                Ok(twice)
            })
            .unwrap()
        };
        let whole = sampler(&t, &o, weights);
        assert!(whole.on_the_disk().is_none());
        let want = logits(&t, &whole);
        for (limit, held) in limits(&t, weights).into_iter().zip([8..9, 9..24, 24..25]) {
            t.sampling_memory = Some(limit);
            let s = sampler(&t, &o, weights);
            assert!(s.arena_bytes as u64 <= limit);
            assert!(held.contains(&s.on_the_disk().unwrap().held), "{held:?}");
            assert!(logits(&t, &s) == want, "{held:?}");
        }
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

/// Texts in rows are those of the interpreter on rows and of one row, for
/// prompts that are read in one call and in several.
#[test]
fn rows_share_the_experts_from_the_disk() {
    let dir = dir("from-disk-rows");
    let (m, mut t, file) = model(&dir, Weights::Q4);
    let env = {
        let mut params = t.open_from(&file).unwrap().read().unwrap();
        t.store_weights(&mut params, Weights::Q4).unwrap();
        t.start_env::<f32>(from(&params)).unwrap()
    };
    let all: Vec<TokenSampling> = [3, 9, 1, 14, 6]
        .into_iter()
        .map(|n| TokenSampling {
            prompt: (0..n).map(|i| (i * 11 + n) % 32).collect(),
            tokens: 6,
            temperature: 0.0,
            seed: 0,
            stops: Vec::new(),
            logprob: true,
        })
        .collect();
    let texts = |t: &Trainer, o: &COptions, rows: usize, longest: usize| {
        let s = t.build_row_sampler(o, Device::Cpu, Weights::Q4, rows, longest, || {});
        let mut got: Vec<Sampled> = Vec::new();
        let params = t.open_from(&file).unwrap();
        t.sample_tokens_from(&s.unwrap(), params, 0, &all, |g| {
            got.extend(g);
            Ok(())
        })
        .unwrap();
        got.into_iter()
            .map(|s| (s.tokens, s.logprob))
            .collect::<Vec<_>>()
    };
    let near = |a: &[(Vec<u32>, f64)], b: &[(Vec<u32>, f64)]| {
        let both = a.iter().zip(b);
        assert!(
            both.clone()
                .all(|(a, b)| a.0 == b.0 && (a.1 - b.1).abs() < 1e-4)
        );
    };
    for o in backends() {
        t.sampling_memory = None;
        t.set_kv(&m, 14, DType::F32).unwrap();
        let alone = texts(&t, &o, 1, 14);
        t.sampling_memory = Some(1 << 30);
        // Calls of 5 tokens change what is rounded and no more.
        for longest in [14, 5] {
            let got = texts(&t, &o, 3, longest);
            near(&got, &alone);
            if o.portable_gemm {
                assert!(longest < 14 || got == alone);
                let mut own = Vec::new();
                t.set_kv(&m, longest, DType::F32).unwrap();
                t.sample_tokens(&env, &all, 3, |g| {
                    own.extend(g.into_iter().map(|s| (s.tokens, s.logprob)));
                    Ok(())
                })
                .unwrap();
                assert_eq!(own, got);
                assert_eq!(texts(&t, &o, 1, longest), got);
            }
        }
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

/// A checkpoint of `frugl train` holds what LoRA learned, and the experts come
/// from the file of the model.
#[test]
fn a_learned_adapter_leaves_the_experts_on_the_disk() {
    let dir = dir("from-disk-lora");
    let (_, mut t, file) = model(&dir, Weights::Q4);
    let mut params = t.open_from(&file).unwrap();
    let saved = dir.join("my.ck");
    let base = t.base(&saved, &mut params).unwrap().unwrap();
    let all = params.read().unwrap();
    let env = t.start_env::<f32>(from(&all)).unwrap();
    let mut ck = t.checkpoint(env, 1).unwrap();
    for p in ck.params.iter_mut().filter(|p| p.name.contains("_lora_b")) {
        let n = p.shape.iter().product();
        p.data = SavedData::F32((0..n).map(|i| value(&p.name, i)).collect());
    }
    ck.write_on(&base, &saved).unwrap();
    let rows = [(0..T as u32).collect::<Vec<_>>()];
    let o = backends().remove(0);
    let logits = |t: &Trainer, file: &Path| {
        let s = sampler(t, &o, Weights::Q4);
        let held = s.on_the_disk().map(|e| e.held);
        let params = t.open_from(file).unwrap();
        let out = t.with_sampler(&s, params, 0, |m, _| by_token(m, &rows));
        (out.unwrap(), held)
    };
    let (want, _) = logits(&t, &saved);
    assert!(want != logits(&t, &file).0);
    t.sampling_memory = Some(limits(&t, Weights::Q4)[0]);
    assert!(logits(&t, &saved) == (want, Some(8)));
    std::fs::remove_dir_all(&dir).unwrap();
}

/// A read that fails names the expert, and the next text asks for it again. A
/// text that stops in the middle leaves nothing behind.
#[test]
fn a_file_that_gets_shorter_is_an_error_and_no_wrong_text() {
    let dir = dir("from-disk-short");
    let (_, mut t, file) = model(&dir, Weights::Q4);
    let rows = [(0..T as u32).collect::<Vec<_>>()];
    let bytes = std::fs::read(&file).unwrap();
    for o in backends() {
        t.sampling_memory = None;
        let whole = sampler(&t, &o, Weights::Q4);
        let params = t.open_from(&file).unwrap();
        let want = t.with_sampler(&whole, params, 0, |m, _| by_token(m, &rows));
        let want = want.unwrap();
        t.sampling_memory = Some(limits(&t, Weights::Q4)[0]);
        let s = sampler(&t, &o, Weights::Q4);
        let params = t.open_from(&file).unwrap();
        let got = t.with_sampler(&s, params, 0, |m, _| {
            let half = [rows[0][..T / 2].to_vec()];
            by_token(m, &half)?;
            let f = std::fs::OpenOptions::new().write(true).open(&file).unwrap();
            f.set_len(4096).unwrap();
            for _ in 0..2 {
                let e = by_token(m, &rows).unwrap_err();
                assert!(e.starts_with("cannot read expert "), "{e}");
                assert!(e.contains(" of `gate_up_w`: ") || e.contains(" of `down_w`: "));
            }
            std::fs::write(&file, &bytes).unwrap();
            by_token(m, &rows)
        });
        assert!(got.unwrap() == want);
        let params = t.open_from(&file).unwrap();
        let e = t.with_sampler(&s, params, 0, |m, _| {
            by_token(m, &rows)?;
            Err::<(), _>("stopped".to_string())
        });
        assert_eq!(e.unwrap_err(), "stopped");
    }
    std::fs::remove_dir_all(&dir).unwrap();
}
