//! examples/adapters trains several LoRA adapters in one step. Each of them
//! has to end with the params that it gets from the program that `frugl new`
//! writes for one adapter, trained alone on its rows.

#[path = "../../frugl-codegen-c/tests/support/tools.rs"]
mod tools;

use frugl_train::{COptions, Lora, NewOptions, RunOptions, Saved, SavedData, Trainer, Tune};
use std::path::{Path, PathBuf};
use tools::have_cc;

const ADAPTERS: &str = include_str!("../../../examples/adapters/adapters.frugl");

/// The learning rates of the adapters in the example.
const RATES: [&str; K] = ["1e-3", "5e-4", "2e-3", "1e-3"];

const K: usize = 4;
const L: usize = 2;
const ROWS: usize = 2;
const T: usize = 8;
const V: usize = 48;
const STEPS: u64 = 7;

/// A small model of the example's kind.
const CONFIG: &str = r#"{"architectures": ["LlamaForCausalLM"], "model_type": "llama",
    "vocab_size": 48, "hidden_size": 24, "num_hidden_layers": 2, "num_attention_heads": 3,
    "num_key_value_heads": 1, "intermediate_size": 40, "max_position_embeddings": 64,
    "rms_norm_eps": 1e-5, "rope_theta": 100000.0, "tie_word_embeddings": true,
    "hidden_act": "silu"}"#;

fn compile(mut src: String, changes: &[[&str; 2]]) -> frugl_front::Module {
    for [from, to] in changes {
        assert_eq!(src.matches(from).count(), 1, "{from}");
        src = src.replacen(from, to, 1);
    }
    frugl_front::compile(&src)
        .unwrap_or_else(|e| panic!("{}", frugl_front::render_all(&e, "program.frugl", &src)))
}

/// The example at the size of [`CONFIG`], with `changes`.
fn together(changes: &[[&str; 2]]) -> frugl_front::Module {
    let small = [
        ["V = 49152;", "V = 48;"],
        ["C = 576;", "C = 24;"],
        ["L = 30;", "L = 2;"],
        ["NH = 9;", "NH = 3;"],
        ["NKV = 3;", "NKV = 1;"],
        ["H = 1536;", "H = 40;"],
        ["ROWS = 4;", "ROWS = 2;"],
        ["T = 128;", "T = 8;"],
        ["RANK = 8;", "RANK = 2;"],
    ];
    compile(ADAPTERS.into(), &[&small, changes].concat())
}

/// The program that `frugl new` writes for one adapter, which reads the rows
/// of adapter `k` and has its learning rate.
fn alone(k: usize) -> frugl_front::Module {
    let mut lora = Lora::new(2, Lora::targets("all").unwrap());
    lora.alpha = 16.0;
    let o = NewOptions {
        batch: ROWS,
        context: T,
        file: "one.frugl".into(),
        sharded: false,
        lora: Some(lora),
        tune: Tune::Text,
    };
    let src = frugl_train::hf_program(CONFIG.as_bytes(), &o).unwrap();
    let file = format!("columns(\"{k}.safetensors\")");
    let rate = format!("AdamW(lr = {});", RATES[k]);
    let changes = [
        ["tokens(\"train.bin\", B, T)", &file],
        [
            "tokens(\"val.bin\", B, T);",
            "columns(\"val_one.safetensors\"); batch idx: i32[B, T], tgt: i32[B, T];",
        ],
        ["AdamW(lr = 1e-3);", &rate],
    ];
    compile(src, &changes)
}

fn token(k: usize, row: usize, i: usize) -> i32 {
    ((k * 131 + row * row * 17 + i * i * 5 + i * 7 * (k + 1)) % V) as i32
}

/// Writes `idx` and `tgt` for the `adapters`, `rows` rows of each.
fn write(path: &Path, shape: &[usize], adapters: &[usize]) {
    let rows = shape[0];
    let column = |shift: usize| {
        (0..rows).flat_map(move |r| {
            (adapters.iter()).flat_map(move |&k| (0..T).map(move |i| token(k, r, i + shift)))
        })
    };
    let size = 4 * shape.iter().product::<usize>();
    let head = format!(
        "{{\"idx\":{{\"dtype\":\"I32\",\"shape\":{shape:?},\"data_offsets\":[0,{size}]}},\
         \"tgt\":{{\"dtype\":\"I32\",\"shape\":{shape:?},\"data_offsets\":[{size},{}]}}}}",
        2 * size
    );
    let mut file = (head.len() as u64).to_le_bytes().to_vec();
    file.extend(head.as_bytes());
    file.extend(column(0).chain(column(1)).flat_map(i32::to_le_bytes));
    std::fs::write(path, file).unwrap();
}

/// A folder with the rows of all adapters together and of each alone. The
/// number of rows is no multiple of a batch.
fn data(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("frugl-adapters-{name}-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    write(&dir.join("train.safetensors"), &[5, K, T], &[0, 1, 2, 3]);
    for k in 0..K {
        write(&dir.join(format!("{k}.safetensors")), &[5, T], &[k]);
    }
    write(&dir.join("val.safetensors"), &[4, K, T], &[3, 2, 1, 0]);
    write(&dir.join("val_one.safetensors"), &[4, T], &[0]);
    dir
}

/// A value for element `i` of adapter `k` of param `name`, or of a param of
/// the model for `k` of 0.
fn value(name: &str, k: usize, i: usize) -> f32 {
    let n = name
        .bytes()
        .fold(k * 977, |n, b| n * 31 % 10007 + b as usize);
    (((i * i * 7 + i * 37 + n) % 101) as f32 - 50.0) / 400.0
}

/// The start of every param. The second factor of an update is 0, as in the
/// example. `k` is the adapter of a program that has one.
fn start(t: &Trainer, k: Option<usize>) -> Vec<Saved> {
    (t.fwd.params.iter())
        .map(|p| {
            let (name, n) = (p.name.as_str(), p.ty.elems());
            let size = n / L / if k.is_none() { K } else { 1 };
            let at = |i: usize| match name {
                _ if name.contains("_lora_b") => 0.0,
                _ if !name.contains("_lora_a") => value(name, 0, i),
                // [L, K, ..] of all adapters and [L, ..] of one
                _ => {
                    let (l, k) = match k {
                        Some(k) => (i / size, k),
                        None => (i / size / K, i / size % K),
                    };
                    value(name, k, l * size + i % size)
                }
            };
            let data = (0..n).map(at).collect();
            Saved {
                name: p.name.clone(),
                shape: p.ty.shape.clone(),
                data: SavedData::F32(data),
            }
        })
        .collect()
}

/// The LoRA params of `m` after training as (name, bits), in the interpreter
/// or, if `native`, in C.
fn train(
    m: &frugl_front::Module,
    dir: &Path,
    k: Option<usize>,
    native: bool,
) -> Vec<(String, Vec<u32>)> {
    let t = Trainer::new(m, dir, None).unwrap();
    let options = RunOptions {
        from: Some(start(&t, k)),
        ..RunOptions::new(STEPS, 3)
    };
    let run = if native {
        let c = COptions {
            portable_gemm: true,
            ..COptions::default()
        };
        let c = t.build_c(&c).unwrap();
        t.run_c(&c, options, |_| {}).unwrap()
    } else {
        t.run::<f32>(options, |_| {}).unwrap()
    };
    (t.fwd.params.iter().zip(&run.env.params))
        .filter(|(p, _)| p.name.contains("_lora_"))
        .map(|(p, x)| {
            let x = x.as_ref().unwrap();
            (p.name.clone(), x.data.iter().map(|x| x.to_bits()).collect())
        })
        .collect()
}

/// The adapters of `m` that end with the bits of the program for one adapter.
fn as_alone(name: &str, m: &frugl_front::Module, native: bool) -> Vec<bool> {
    let dir = data(name);
    let all = train(m, &dir, None, native);
    let same = (0..K)
        .map(|k| {
            let one = train(&alone(k), &dir, Some(k), native);
            // Both factors for 7 linear layers.
            assert_eq!((all.len(), one.len()), (14, 14));
            (all.iter().zip(&one)).all(|((name, all), (one_name, one))| {
                assert_eq!(name, one_name);
                assert_eq!(all.len(), K * one.len());
                // The param of all adapters is [L, K, ..] and that of one [L, ..].
                let size = one.len() / L;
                (0..L).all(|l| all[(l * K + k) * size..][..size] == one[l * size..][..size])
            })
        })
        .collect();
    std::fs::remove_dir_all(&dir).unwrap();
    same
}

#[test]
fn each_adapter_trains_as_if_alone() {
    assert_eq!(as_alone("interp", &together(&[]), false), [true; K]);
    if have_cc() {
        assert_eq!(as_alone("c", &together(&[]), true), [true; K]);
    }
}

/// The learning rate of the second adapter makes its params infinite.
#[test]
fn an_adapter_that_breaks_leaves_the_others_alone() {
    let m = together(&[["k == 1.0, 5e-4", "k == 1.0, 1e38"]]);
    let dir = data("breaks");
    let broken = |(_, all): &(String, Vec<u32>)| {
        // [L, K, ..]: the second of the K parts of the first layer.
        let size = all.len() / L / K;
        (all[size..2 * size].iter()).any(|x| !f32::from_bits(*x).is_finite())
    };
    assert!(train(&m, &dir, None, false).iter().any(broken));
    std::fs::remove_dir_all(&dir).unwrap();
    let others = [true, false, true, true];
    assert_eq!(as_alone("breaks-interp", &m, false), others);
    if have_cc() {
        assert_eq!(as_alone("breaks-c", &m, true), others);
    }
}
