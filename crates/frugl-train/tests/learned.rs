//! A learned file holds only the params that a run trained. Together with
//! the model the run started from it gives the logits of the full
//! checkpoint bit for bit, and with anything else it fails.

#[path = "../../frugl-codegen-c/tests/support/tools.rs"]
mod tools;

#[path = "support/lora.rs"]
mod lora;

#[path = "common/two.rs"]
mod two;

use frugl_ir::DType;
use frugl_train::json::Json;
use frugl_train::safetensors::{SafeTensors, f16_to_f32};
use frugl_train::{
    Checkpoint, Device, Feed, Lora, NewOptions, RunOptions, Saved, Trainer, Tune, Weights,
    hf_program, is_adapter,
};
use lora::{CONFIGS, compile, opts, program, temp_dir, trainer, with_reference, write_base};
use std::path::Path;
use tools::{have_cc, have_metal};

/// How the model of each config stores its frozen weights.
const WEIGHTS: [Weights; 4] = [Weights::Bf16, Weights::F32, Weights::Q8, Weights::Q4];

/// Trains the program of `t` on `device` for 3 steps from its base and
/// saves both the full checkpoint and the learned file.
fn train(t: &Trainer, dir: &Path, device: Device, learned: &Path) -> Checkpoint {
    let mut from = t.open_from(&dir.join("model.safetensors")).unwrap();
    let what = t.learned(learned, Some(&mut from)).unwrap();
    let c = t.build_native(&opts(dir), device, || {}).unwrap();
    let mut run = t
        .train_from(&c, from, RunOptions::new(3, 1), |_| {})
        .unwrap();
    let full = dir.join("full.ck");
    run.save(&full, 3).unwrap();
    run.save_learned(&what, learned, 0).unwrap();
    let ck = Checkpoint::read(&full).unwrap();
    // The file that the values in memory give is the same.
    let again = dir.join("again").join(learned.file_name().unwrap());
    std::fs::create_dir_all(again.parent().unwrap()).unwrap();
    t.write_learned(&ck.params, &what, &again, 0).unwrap();
    assert!(std::fs::read(learned).unwrap() == std::fs::read(&again).unwrap());
    ck
}

/// The bits of the logits after a few tokens with the params of `file`, in
/// the model that `frugl sample` runs with `weights`.
fn logits(src: &str, dir: &Path, file: &Path, device: Device, weights: Weights) -> Vec<u64> {
    let t = Trainer::for_model(&compile(src), dir, None).unwrap();
    let sampler = t.build_sampler(&opts(dir), device, weights, || {}).unwrap();
    let params = t.open_from(file).unwrap();
    assert_eq!(t.missing_params(&params), [""; 0]);
    t.with_sampler(&sampler, params, 5, |m, _| {
        let row = m.logits(Feed::Window(&[3, 1, 4, 1, 5], 0))?;
        Ok(row.iter().map(|x| x.to_bits()).collect())
    })
    .unwrap()
}

fn devices() -> Vec<Device> {
    let mut devices = vec![Device::Cpu, Device::CudaEmulated];
    if have_metal() {
        devices.push(Device::Metal);
    }
    devices
}

/// The learned file of a mixture of experts holds the LoRA of each expert
/// under the program's names, next to that of the attention under PEFT's.
/// PEFT would not find the experts, so no adapter is written for it.
#[test]
fn a_mixture_keeps_the_lora_of_each_expert() {
    if !have_cc() {
        eprintln!("skipped, no `cc` found");
        return;
    }
    let dir = temp_dir("experts");
    let config = include_str!("qwen3_moe_config.json");
    let config = config.replace("\"vocab_size\": 32", "\"vocab_size\": 64");
    let src = program(&config, 2, "all");
    write_base(&dir, &src, &["_lora_"], 7);
    let t = trainer(&dir, &src, Weights::Q4);
    let learned = dir.join("learned.safetensors");
    let ck = train(&t, &dir, Device::Cpu, &learned);
    let st = SafeTensors::open(&learned).unwrap();
    // q, k, v and o in 2 layers, and gate, up and down.
    assert_eq!(st.tensors.len(), 2 * 4 * 2 + 3 * 2);
    let b = st.get("down_lora_b").unwrap();
    let saved = ck.params.iter().find(|p| p.name == "down_lora_b").unwrap();
    assert_eq!(b.shape, saved.shape);
    assert!(saved.data.to_f32().iter().any(|&x| x != 0.0));
    let of = |file: &Path| logits(&src, &dir, file, Device::Cpu, Weights::Q4);
    let full = of(&dir.join("full.ck"));
    assert!(full == of(&learned));

    let mut from = t.open_from(&dir.join("model.safetensors")).unwrap();
    let adapter = dir.join("adapter_model.safetensors");
    let e = t.learned(&adapter, Some(&mut from)).unwrap_err();
    assert!(e.contains("Save to another name"), "{e}");
    std::fs::remove_dir_all(&dir).unwrap();
}

/// An adapter trains further on two devices as on one, and what the run saves
/// is the same file.
#[test]
fn an_adapter_trains_further_on_two_devices_as_on_one() {
    if !have_cc() {
        eprintln!("skipped, no `cc` found");
        return;
    }
    let dir = temp_dir("further");
    let src = program(CONFIGS[2], 2, "all").replace("  steps ", "  accumulate 2;\n  steps ");
    write_base(&dir, &src, &["_lora_"], 7);
    let new = || trainer(&dir, &src, Weights::Q4);
    let adapter = dir.join("adapter_model.safetensors");
    train(&new(), &dir, Device::Cpu, &adapter);
    assert!(is_adapter(&adapter));
    let open = |t: &Trainer| t.open_from(&adapter).unwrap();
    two::two_devices_train_as_one("an adapter", &new, &open, None);

    let device = Device::CudaEmulated;
    let saved = |name: &str, t: Trainer| {
        std::fs::create_dir_all(dir.join(name)).unwrap();
        let file = dir.join(name).join("adapter_model.safetensors");
        let what = t.learned(&file, Some(&mut open(&t))).unwrap();
        let c = t.build_native(&opts(&dir), device, || {}).unwrap();
        let run = t.train_from(&c, open(&t), RunOptions::new(2, 1), |_| {});
        run.unwrap().save_learned(&what, &file, 2).unwrap();
        std::fs::read(&file).unwrap()
    };
    let (mut one, mut copies, mut split) = (new(), new(), new());
    copies.devices = 2;
    for t in [&mut one, &mut copies] {
        t.fit_for(None, device.step_target(false)).unwrap();
    }
    split.split_for(None, device.step_target(false)).unwrap();
    let one = saved("one", one);
    assert!(one != std::fs::read(&adapter).unwrap());
    assert!(one == saved("copies", copies), "two copies");
    assert!(one == saved("split", split), "split");
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn base_and_learned_file_give_the_logits_of_the_checkpoint() {
    if !have_cc() {
        eprintln!("skipped, no `cc` found");
        return;
    }
    let dir = temp_dir("lora");
    let learned = dir.join("learned.safetensors");
    for (config, weights) in CONFIGS.iter().zip(WEIGHTS) {
        let src = program(config, 2, "all");
        write_base(&dir, &src, &["_lora_"], 7);
        let t = trainer(&dir, &src, weights);
        let ck = train(&t, &dir, Device::Cpu, &learned);

        // Only the LoRA params are in the file, under PEFT's names,
        // with their trained values.
        let mut st = SafeTensors::open(&learned).unwrap();
        assert_eq!(st.tensors.len(), 2 * 7 * 2);
        let name = "base_model.model.model.layers.1.self_attn.k_proj.lora_B.weight";
        let b = st.get(name).unwrap().clone();
        let saved = ck.params.iter().find(|p| p.name == "k_lora_b").unwrap();
        let (b_values, all) = (st.read(&b).unwrap(), saved.data.to_f32());
        assert_eq!(b.shape, saved.shape[1..]);
        assert!(b_values == all[all.len() / 2..]);
        assert!(b_values.iter().any(|&x| x != 0.0));

        let full = logits(&src, &dir, &dir.join("full.ck"), Device::Cpu, weights);
        let small = logits(&src, &dir, &learned, Device::Cpu, weights);
        assert!(full == small, "{config} {weights:?}");
        // The interpreter starts from the same values.
        let t = Trainer::for_model(&compile(&src), &dir, None).unwrap();
        let mut got = t.load_from(&learned).unwrap();
        let mut want = t.load_from(&dir.join("full.ck")).unwrap();
        t.store_weights(&mut got, weights);
        t.store_weights(&mut want, weights);
        for w in &want {
            let g = got.iter().find(|g| g.name == w.name).unwrap();
            assert!(g.data.to_f32() == w.data.to_f32(), "{} {weights:?}", w.name);
        }
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

/// So do runs and samplers on the GPU.
#[test]
fn gpu_runs_save_learned_files() {
    if !have_cc() {
        eprintln!("skipped, no `cc` found");
        return;
    }
    let dir = temp_dir("gpu");
    let src = program(CONFIGS[2], 2, "q,v");
    write_base(&dir, &src, &["_lora_"], 7);
    let learned = dir.join("learned.safetensors");
    for device in devices() {
        for weights in [Weights::Bf16, Weights::Q4] {
            train(&trainer(&dir, &src, weights), &dir, device, &learned);
            let full = logits(&src, &dir, &dir.join("full.ck"), device, weights);
            assert!(full == logits(&src, &dir, &learned, device, weights));
        }
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

/// Gemma 4 holds the weights of its layers in params of several sizes, and
/// its last layers have no keys of their own. The tensors of each LoRA param
/// still have the names of their modules.
#[test]
fn layers_of_several_sizes_keep_their_names() {
    if !have_cc() {
        eprintln!("skipped, no `cc` found");
        return;
    }
    let dir = temp_dir("sizes");
    let src = program(include_str!("gemma4_config.json"), 2, "all");
    write_base(&dir, &src, &["_lora_"], 7);
    let learned = dir.join("learned.safetensors");
    let mut want = Vec::new();
    for layer in 0..8 {
        for module in Lora::targets("all").unwrap() {
            if layer < 5 || !["k", "v"].contains(&module) {
                let part = match module {
                    "q" | "k" | "v" | "o" => "self_attn",
                    _ => "mlp",
                };
                for side in ["A", "B"] {
                    want.push(format!(
                        "base_model.model.model.layers.{layer}.{part}.{module}_proj.lora_{side}.weight"
                    ));
                }
            }
        }
    }
    want.sort();
    let t = trainer(&dir, &src, Weights::Bf16);
    train(&t, &dir, Device::Cpu, &learned);
    let st = SafeTensors::open(&learned).unwrap();
    let mut names: Vec<String> = st.tensors.iter().map(|t| t.name.clone()).collect();
    names.sort();
    assert_eq!(names, want);
    let full = logits(&src, &dir, &dir.join("full.ck"), Device::Cpu, Weights::Bf16);
    assert!(full == logits(&src, &dir, &learned, Device::Cpu, Weights::Bf16));
    std::fs::remove_dir_all(&dir).unwrap();
}

/// Optimizer state that the plan stores in int8 is not part of the file.
#[test]
fn int8_state_is_left_out() {
    if !have_cc() {
        eprintln!("skipped, no `cc` found");
        return;
    }
    let dir = temp_dir("int8");
    let src = program(CONFIGS[2], 16, "all");
    write_base(&dir, &src, &["_lora_"], 7);
    let mut t = trainer(&dir, &src, Weights::Bf16);
    t.allow = frugl_plan::Allow {
        activations: None,
        optimizer: Some(DType::I8),
    };
    let smallest = match frugl_plan::fit(&t.step, Some(1), Default::default()) {
        Err(frugl_plan::FitError::TooBig { best, .. }) => best.total_bytes(),
        r => panic!("a budget of 1 byte fits: {:?}", r.map(|f| f.total_bytes())),
    };
    t.fit(Some(smallest - 1)).unwrap();
    assert!(t.step.states.iter().any(|s| s.ty.dtype == DType::I8));
    let learned = dir.join("learned.safetensors");
    train(&t, &dir, Device::Cpu, &learned);
    let full = logits(&src, &dir, &dir.join("full.ck"), Device::Cpu, Weights::Bf16);
    let small = logits(&src, &dir, &learned, Device::Cpu, Weights::Bf16);
    assert!(full == small);
    std::fs::remove_dir_all(&dir).unwrap();
}

/// `src` of a model without LoRA that freezes the params `freeze`.
fn freezing(freeze: &str) -> String {
    let src = program(CONFIGS[0], 2, "q");
    let line = src.lines().find(|l| l.trim_start().starts_with("freeze"));
    src.replace(line.unwrap(), &format!("  freeze    {freeze};"))
}

/// Any program with a `freeze` line works, whatever its params are called.
/// A frozen param that the base does not hold is saved too, since nothing
/// else has its value.
#[test]
fn params_without_lora_keep_their_names() {
    if !have_cc() {
        eprintln!("skipped, no `cc` found");
        return;
    }
    let dir = temp_dir("freeze");
    let src =
        freezing("wte, *_norm, norm_w, q_w, k_w, v_w, o_w, gate_w, down_w, q_lora_a, q_lora_b");
    write_base(&dir, &src, &["_lora_"], 7);
    let learned = dir.join("learned.safetensors");
    let t = trainer(&dir, &src, Weights::Bf16);
    train(&t, &dir, Device::Cpu, &learned);
    let st = SafeTensors::open(&learned).unwrap();
    let names: Vec<&str> = st.tensors.iter().map(|t| t.name.as_str()).collect();
    assert_eq!(names.len(), 6, "{names:?}");
    assert!(names.contains(&"model.layers.0.mlp.up_proj.weight"));
    assert!(names.contains(&"base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight"));
    // A run that keeps the frozen params in f32 saves their exact values.
    for weights in [Weights::Bf16, Weights::F32] {
        train(&trainer(&dir, &src, weights), &dir, Device::Cpu, &learned);
        let full = logits(&src, &dir, &dir.join("full.ck"), Device::Cpu, weights);
        assert!(full == logits(&src, &dir, &learned, Device::Cpu, weights));
    }

    // PEFT would not read a file that also has other params.
    let mut from = t.open_from(&dir.join("model.safetensors")).unwrap();
    let e = (t.learned(&dir.join("adapter_model.safetensors"), Some(&mut from))).unwrap_err();
    assert!(e.contains("does not train only LoRA"), "{e}");

    // Without `freeze` the file holds the whole model and needs no base.
    let all = src.lines().filter(|l| !l.contains("freeze    "));
    let all: String = all.collect::<Vec<_>>().join("\n");
    let t = trainer(&dir, &all, Weights::Bf16);
    let ck = train(&t, &dir, Device::Cpu, &learned);
    std::fs::remove_file(dir.join("model.safetensors")).unwrap();
    let t = Trainer::for_model(&compile(&all), &dir, None).unwrap();
    let mut whole: Vec<Saved> = t.load_from(&learned).unwrap();
    whole.sort_by_key(|p| ck.params.iter().position(|c| c.name == p.name));
    assert_eq!(whole, ck.params);
    std::fs::remove_dir_all(&dir).unwrap();
}

/// A file named as PEFT names an adapter gets its config, also next to a
/// reference model.
#[test]
fn an_adapter_gets_its_config() {
    let src = program(CONFIGS[2], 2, "q,v");
    for src in [with_reference(&src), src] {
        check_adapter(&src);
    }
}

fn check_adapter(src: &str) {
    let dir = temp_dir("peft");
    write_base(&dir, src, &["_lora_"], 7);
    let t = trainer(&dir, src, Weights::Q4);
    let file = dir.join("adapter_model.safetensors");
    let mut from = t.open_from(&dir.join("model.safetensors")).unwrap();
    let learned = t.learned(&file, Some(&mut from)).unwrap();
    assert_eq!(
        learned.params,
        ["q_lora_a", "q_lora_b", "v_lora_a", "v_lora_b"]
    );
    let env = t.start_env::<f32>(RunOptions::new(0, 1)).unwrap();
    t.write_learned(&t.checkpoint(env, 0).unwrap().params, &learned, &file, 0)
        .unwrap();
    let config = std::fs::read_to_string(dir.join("adapter_config.json")).unwrap();
    frugl_train::json::Json::parse(config.as_bytes()).unwrap();
    for line in [
        "\"peft_type\": \"LORA\"",
        "\"r\": 2,",
        "\"lora_alpha\": 6,",
        "\"target_modules\": [\"q_proj\", \"v_proj\"]",
    ] {
        assert!(config.contains(line), "{config}");
    }
    // A program with another scale is refused.
    t.open_from(&file).unwrap();
    let other = src.replace("ALPHA = 6.0", "ALPHA = 3.0");
    assert!(other != src, "{src}");
    let t = trainer(&dir, &other, Weights::Q4);
    let e = t.load_from(&file).unwrap_err();
    assert!(
        e.contains("scaled LoRA by 3 and the program scales it by 1.5"),
        "{e}"
    );
    // Also under a name that gets no config.
    let named = dir.join("learned.safetensors");
    std::fs::copy(&file, &named).unwrap();
    assert!(frugl_train::is_adapter(&named));
    assert!(t.load_from(&named).is_err());
    // A file of frugl 0.5.13 does not say its scale. The error says what to do.
    let bytes = std::fs::read(&file).unwrap();
    let key = b"frugl.lora_scale";
    let at = bytes.windows(key.len()).position(|w| w == key).unwrap();
    let mut old = bytes;
    old[at..][..5].copy_from_slice(b"other");
    std::fs::write(&file, &old).unwrap();
    let e = t.load_from(&file).unwrap_err();
    assert!(e.contains("frugl 0.5.13 or older saved this LoRA"), "{e}");
    assert!(
        e.contains("pip install frugl==0.5.14") && e.contains("`--load whole.safetensors`"),
        "{e}"
    );
    std::fs::remove_dir_all(&dir).unwrap();
}

/// frugl 0.5.13 saved the LoRA params of some programs under the program's
/// own names and never their scale. The error says what to do.
#[test]
fn old_lora_params_under_their_own_names_are_refused() {
    let dir = temp_dir("ownnames");
    let src = program(CONFIGS[2], 2, "q,v");
    write_base(&dir, &src, &["_lora_"], 7);
    let t = trainer(&dir, &src, Weights::F32);
    let env = t.start_env::<f32>(RunOptions::new(0, 1)).unwrap();
    let params = t.checkpoint(env, 0).unwrap().params;
    let lora: Vec<_> = (params.iter())
        .filter(|p| p.name.contains("_lora_"))
        .map(|p| frugl_train::safetensors::Out {
            name: p.name.clone(),
            shape: p.shape.clone(),
            data: Box::new(move || Ok(p.data.to_f32())),
        })
        .collect();
    assert_eq!(lora.len(), 4);
    let old = dir.join("old.safetensors");
    let mut out = std::fs::File::create(&old).unwrap();
    frugl_train::safetensors::write(&mut out, &[("frugl.base", "0")], &lora).unwrap();
    let e = t.load_from(&old).unwrap_err();
    assert!(e.contains("frugl 0.5.13 or older saved this LoRA"), "{e}");
    std::fs::remove_dir_all(&dir).unwrap();
}

/// An adapter's config has one scale for all updates, so one with two is
/// refused under PEFT's name.
#[test]
fn an_adapter_with_two_scales_is_refused() {
    let dir = temp_dir("scales");
    let src = program(CONFIGS[2], 2, "q,v");
    let update = "lora(h, m.v_lora_a[l], m.v_lora_b[l])";
    assert!(src.contains(update), "{src}");
    let src = src.replace(update, &format!("{update} * 2.0"));
    write_base(&dir, &src, &["_lora_"], 7);
    let t = trainer(&dir, &src, Weights::Bf16);
    let file = dir.join("adapter_model.safetensors");
    let mut from = t.open_from(&dir.join("model.safetensors")).unwrap();
    let e = t.learned(&file, Some(&mut from)).unwrap_err();
    assert!(e.contains("only LoRA of one rank and scale"), "{e}");
    // Another name is fine, for a program with the same scale of each update.
    let file = dir.join("learned.safetensors");
    let learned = t.learned(&file, Some(&mut from)).unwrap();
    let env = t.start_env::<f32>(RunOptions::new(0, 1)).unwrap();
    t.write_learned(&t.checkpoint(env, 0).unwrap().params, &learned, &file, 0)
        .unwrap();
    t.load_from(&file).unwrap();
    let swapped = src.replace("ALPHA = 6.0", "ALPHA = 12.0");
    let swapped = swapped.replace("m.v_lora_b[l]) * 2.0", "m.v_lora_b[l]) * 0.5");
    let e = trainer(&dir, &swapped, Weights::Bf16).load_from(&file);
    assert!(e.unwrap_err().contains("and the program scales it by"));
    std::fs::remove_dir_all(&dir).unwrap();
}

/// A name, shape and values of a tensor.
type Tensor = (String, Vec<usize>, Vec<f32>);

/// Writes `tensors` as `dtype`, which must hold their values exactly.
fn write_as(path: &Path, dtype: &str, tensors: &[Tensor]) {
    let (mut head, mut data) = (Vec::new(), Vec::new());
    for (name, shape, values) in tensors {
        let start = data.len();
        for &v in values {
            let bits = v.to_bits();
            match dtype {
                "F32" => data.extend(v.to_le_bytes()),
                "BF16" => {
                    assert_eq!(bits as u16, 0, "{v}");
                    data.extend(((bits >> 16) as u16).to_le_bytes());
                }
                "F16" => {
                    // Rebias the exponent of a normal number.
                    let h = match v == 0.0 {
                        true => 0,
                        false => ((bits & 0x7fff_ffff) >> 13) - (112 << 10),
                    } | bits >> 31 << 15;
                    assert_eq!(f16_to_f32(h as u16), v);
                    data.extend((h as u16).to_le_bytes());
                }
                _ => panic!("{dtype}"),
            }
        }
        head.push(format!(
            "\"{name}\":{{\"dtype\":\"{dtype}\",\"shape\":{shape:?},\"data_offsets\":[{start},{}]}}",
            data.len()
        ));
    }
    let head = format!("{{{}}}", head.join(","));
    let bytes = [&(head.len() as u64).to_le_bytes(), head.as_bytes(), &data].concat();
    std::fs::write(path, bytes).unwrap();
}

/// A LoRA of the text model in a multimodal file. The two layouts of the
/// file and the text model that `frugl export` writes hold the same
/// weights, so a learned file of one works with the others.
#[test]
fn a_multimodal_model_is_a_base_too() {
    let text = CONFIGS[3].replace(r#""architectures": ["Gemma3ForCausalLM"], "#, "");
    let config = format!(
        r#"{{"architectures": ["Gemma3ForConditionalGeneration"], "model_type": "gemma3",
        "text_config": {text}}}"#
    );
    let names = ["self_attn.q_proj", "mlp.down_proj"];
    let modules = (0..2).flat_map(|l| names.map(|n| format!("{l}.{n}")));
    adapts_a_multimodal_model("gemma3", &config, "q,down", modules.collect());
}

/// So is a Qwen 3.5, whose layers do not all have the same modules.
#[test]
fn a_multimodal_model_with_two_kinds_of_layers_is_a_base_too() {
    let modules = (0..6).flat_map(|l| {
        let mixer: &[&str] = match l {
            3 | 5 => &[
                "self_attn.q_proj",
                "self_attn.k_proj",
                "self_attn.v_proj",
                "self_attn.o_proj",
            ],
            _ => &[
                "linear_attn.in_proj_qkv",
                "linear_attn.in_proj_z",
                "linear_attn.out_proj",
            ],
        };
        let mlp = ["mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"];
        (mixer.iter().chain(&mlp))
            .map(|n| format!("{l}.{n}"))
            .collect::<Vec<_>>()
    });
    let config = include_str!("qwen3_5_config.json");
    let targets = "q,k,v,o,gate,up,down,z";
    adapts_a_multimodal_model("qwen3-5", config, targets, modules.collect());
}

/// Trains LoRA on `targets` of the text model of `config` from its file in
/// each layout and checks that the adapters have PEFT's names for
/// `modules`, which start at the number of a layer, and work on any of the
/// files.
fn adapts_a_multimodal_model(name: &str, config: &str, targets: &str, mut modules: Vec<String>) {
    if !have_cc() {
        eprintln!("skipped, no `cc` found");
        return;
    }
    modules.sort();
    let mut targets_of_peft: Vec<&str> = (modules.iter())
        .map(|m| m.rsplit('.').next().unwrap())
        .collect();
    targets_of_peft.sort();
    targets_of_peft.dedup();
    let dir = temp_dir(name);
    let src = program(config, 2, targets);
    write_base(&dir, &src, &["_lora_"], 7);
    let base = dir.join("model.safetensors");
    let mut st = SafeTensors::open(&base).unwrap();
    for (file, prefix, other) in [
        ("older", "language_model.model.", ""),
        ("newer", "model.language_model.", "model."),
    ] {
        let mut tensors: Vec<Tensor> = (st.tensors.clone().into_iter())
            .map(|t| {
                // bf16 holds these values.
                let values = st.read(&t).unwrap();
                let values = values.iter().map(|v| (v * 64.0).round() / 64.0).collect();
                (t.name.replacen("model.", prefix, 1), t.shape, values)
            })
            .collect();
        for part in ["vision_tower.w", "visual.w"] {
            tensors.push((format!("{other}{part}"), vec![2], vec![1.0, 2.0]));
        }
        write_as(&dir.join(file), "BF16", &tensors);
    }
    // The program without LoRA, as `frugl export` runs it.
    let o = NewOptions {
        batch: 2,
        context: 8,
        file: "model.frugl".into(),
        sharded: false,
        lora: None,
        tune: Tune::Text,
    };
    let plain = trainer(
        &dir,
        &hf_program(config.as_bytes(), &o).unwrap(),
        Weights::F32,
    );
    let params = plain.load_from(&dir.join("older")).unwrap();
    plain
        .write_safetensors(&params, &dir.join("text"), false)
        .unwrap();

    const BASES: [&str; 3] = ["older", "newer", "text"];
    let t = trainer(&dir, &src, Weights::Bf16);
    let (mut hashes, mut full) = (Vec::new(), Vec::new());
    for from in BASES {
        std::fs::copy(dir.join(from), &base).unwrap();
        let folder = dir.join(format!("{from}-lora"));
        std::fs::create_dir_all(&folder).unwrap();
        let file = folder.join("adapter_model.safetensors");
        train(&t, &dir, Device::Cpu, &file);
        full.push(logits(
            &src,
            &dir,
            &dir.join("full.ck"),
            Device::Cpu,
            Weights::Bf16,
        ));

        // PEFT gets the names of the modules in the model that it adapts.
        let st = SafeTensors::open(&file).unwrap();
        hashes.push(st.meta("frugl.base").unwrap().to_string());
        let (model, pattern) = match from {
            "text" => ("model", None),
            _ => (
                "model.language_model",
                Some(r"(.*\.language_model\..*\.)?("),
            ),
        };
        let prefix = format!("base_model.model.{model}.layers.");
        for side in ["lora_A", "lora_B"] {
            let mut got: Vec<&str> = (st.tensors.iter())
                .filter_map(|t| t.name.strip_suffix(&format!(".{side}.weight")))
                .map(|n| n.strip_prefix(&prefix).unwrap())
                .collect();
            got.sort();
            assert_eq!(got, modules, "{from}");
        }
        assert_eq!(st.tensors.len(), 2 * modules.len());
        let config = std::fs::read(folder.join("adapter_config.json")).unwrap();
        let config = Json::parse(&config).unwrap();
        let mut got: Vec<&str> = match (config.get("target_modules").unwrap(), pattern) {
            (Json::Arr(list), None) => list.iter().map(|t| t.as_str().unwrap()).collect(),
            (Json::Str(all), Some(pattern)) => (all.strip_prefix(pattern))
                .and_then(|t| t.strip_suffix(')'))
                .unwrap()
                .split('|')
                .collect(),
            (other, _) => panic!("{from}: {other:?}"),
        };
        got.sort();
        assert_eq!(got, targets_of_peft, "{from}");
    }
    assert!(hashes.iter().all(|h| *h == hashes[0]), "{hashes:?}");
    assert!(full.iter().all(|l| *l == full[0]));
    for on in BASES {
        std::fs::copy(dir.join(on), &base).unwrap();
        for from in BASES {
            let file = dir.join(format!("{from}-lora/adapter_model.safetensors"));
            let small = logits(&src, &dir, &file, Device::Cpu, Weights::Bf16);
            assert!(small == full[0], "the LoRA of {from} on {on}");
        }
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

/// The base may come in another dtype or in several files, but one that
/// differs anywhere the hash covers is refused.
#[test]
fn the_base_is_checked_all_over_each_tensor() {
    let dir = temp_dir("base");
    let src = program(CONFIGS[2], 2, "q,v");
    write_base(&dir, &src, &["_lora_"], 7);
    let base = dir.join("model.safetensors");
    let learned = dir.join("learned.safetensors");
    let mut st = SafeTensors::open(&base).unwrap();
    // f32, f16 and bf16 all hold these values.
    let tensors: Vec<Tensor> = (st.tensors.clone().into_iter())
        .map(|t| {
            let values = st.read(&t).unwrap();
            let values = values.iter().map(|v| (v * 64.0).round() / 64.0).collect();
            (t.name, t.shape, values)
        })
        .collect();
    write_as(&base, "F32", &tensors);
    let t = trainer(&dir, &src, Weights::Bf16);
    let what = t
        .learned(&learned, Some(&mut t.open_from(&base).unwrap()))
        .unwrap();
    let env = t.start_env::<f32>(RunOptions::new(0, 1)).unwrap();
    t.write_learned(&t.checkpoint(env, 0).unwrap().params, &what, &learned, 0)
        .unwrap();

    for dtype in ["F32", "F16", "BF16"] {
        write_as(&base, dtype, &tensors);
        assert_eq!(t.open_from(&learned).unwrap().len(), t.fwd.params.len());
    }
    let (a, b) = tensors.split_at(tensors.len() / 2);
    write_as(&dir.join("a.safetensors"), "BF16", a);
    write_as(&dir.join("b.safetensors"), "F32", b);
    let map: Vec<String> = [("a", a), ("b", b)]
        .iter()
        .flat_map(|(f, ts)| (ts.iter()).map(move |t| format!("\"{}\": \"{f}.safetensors\"", t.0)))
        .collect();
    let index = format!("{{\"weight_map\": {{{}}}}}", map.join(", "));
    std::fs::write(&base, index).unwrap();
    assert_eq!(t.open_from(&learned).unwrap().len(), t.fwd.params.len());

    // The last value of a tensor, one at a place in its middle and one of a
    // tensor that is small enough to be covered whole.
    for (name, len, at) in [
        ("model.embed_tokens.weight", 2048, 2047),
        ("model.layers.1.mlp.up_proj.weight", 2048, 2047),
        ("model.layers.1.mlp.up_proj.weight", 2048, 930),
        ("model.layers.0.self_attn.k_proj.weight", 1024, 500),
    ] {
        let mut other = tensors.clone();
        let values = &mut other.iter_mut().find(|t| t.0 == name).unwrap().2;
        assert_eq!(values.len(), len);
        values[at] += 1.0;
        write_as(&base, "F32", &other);
        // The check reads the values the same way from memory.
        let params = t.load_from(&base).unwrap();
        let ck = Checkpoint {
            step: 0,
            vocab: None,
            params,
            states: Vec::new(),
        };
        for in_memory in [false, true] {
            if in_memory {
                ck.write(&base).unwrap();
            }
            let e = t.open_from(&learned).map(|p| p.len()).unwrap_err();
            assert!(e.contains("trained on other weights than those in"), "{e}");
        }
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn a_learned_file_needs_its_base_and_program() {
    if !have_cc() {
        eprintln!("skipped, no `cc` found");
        return;
    }
    let dir = temp_dir("errors");
    let src = program(CONFIGS[2], 2, "q,v");
    write_base(&dir, &src, &["_lora_"], 7);
    let base = dir.join("model.safetensors");
    let learned = dir.join("learned.safetensors");
    let t = trainer(&dir, &src, Weights::Bf16);
    train(&t, &dir, Device::Cpu, &learned);
    let open = |src: &str| {
        let t = Trainer::for_model(&compile(src), &dir, None).unwrap();
        let e = t.open_from(&learned).map(|p| p.len()).unwrap_err();
        assert!(e.contains("only the params that a run trained"), "{e}");
        e
    };

    // Another rank, other layers adapted and no LoRA at all.
    let e = open(&program(CONFIGS[2], 4, "q,v"));
    assert!(
        e.contains("is [2, 32] in the file, param `q_lora_a` needs [4, 32]"),
        "{e}"
    );
    let e = open(&program(CONFIGS[2], 2, "q"));
    assert!(e.contains("v_proj.lora_A.weight"), "{e}");
    let e = open(&program(CONFIGS[2], 2, "q,v,o"));
    assert!(e.contains("no file holds param `o_lora_a`"), "{e}");
    let e = open(&src.replace(
        "model     Qwen3 from \"model.safetensors\"",
        "model     Qwen3",
    ));
    assert!(e.contains("has no `model ... from FILE`"), "{e}");

    // The learned file as the model to start from.
    let e = open(&src.replace("\"model.safetensors\"", "\"learned.safetensors\""));
    assert!(e.contains("no model can start from it"), "{e}");
    // A run cannot resume from it or save over its base.
    let e = Checkpoint::read(&learned).unwrap_err();
    assert!(
        e.contains("no optimizer state, so no run can resume from it")
            && e.contains("write the whole model with `frugl export`"),
        "{e}"
    );
    let e = t.learned(&base, None).unwrap_err();
    assert!(
        e.contains("is the model that the program starts from"),
        "{e}"
    );
    // A resumed run may have other frozen values than the base.
    let e = t.learned(&learned, None).unwrap_err();
    assert!(e.contains("with every param cannot save only"), "{e}");
    assert!(e.contains("learned.ck"), "{e}");

    // Weights of the same shapes from another model, weights of other
    // shapes and no weights.
    let kept = std::fs::read(&base).unwrap();
    write_base(&dir, &src, &["_lora_"], 8);
    assert!(open(&src).contains("trained on other weights than those in"));
    let other = program(
        &CONFIGS[2].replace("\"hidden_size\": 32", "\"hidden_size\": 48"),
        2,
        "q,v",
    );
    write_base(&dir, &other, &["_lora_"], 7);
    let t2 = Trainer::for_model(&compile(&src), &dir, None).unwrap();
    let e = t2.open_from(&learned).map(|p| p.len()).unwrap_err();
    assert!(e.contains("in the file, param `wte` needs [64, 32]"), "{e}");
    std::fs::remove_file(&base).unwrap();
    assert!(open(&src).contains("but there is no"));

    // The same weights read through an index or from a frugl checkpoint
    // still match.
    std::fs::write(&base, kept).unwrap();
    let st = SafeTensors::open(&base).unwrap();
    let map: Vec<String> = (st.tensors.iter())
        .map(|t| format!("\"{}\": \"model.safetensors\"", t.name))
        .collect();
    let index = format!("{{\"weight_map\": {{{}}}}}", map.join(", "));
    std::fs::write(dir.join("model.safetensors.index.json"), index).unwrap();
    let sharded = src.replace("model.safetensors\"", "model.safetensors.index.json\"");
    assert_ne!(sharded, src);
    let bits = |src: &str| logits(src, &dir, &learned, Device::Cpu, Weights::Bf16);
    assert!(bits(&sharded) == bits(&src));
    let params = t2.load_from(&base).unwrap();
    let ck = Checkpoint {
        step: 0,
        vocab: None,
        params,
        states: Vec::new(),
    };
    ck.write(&base).unwrap();
    assert_eq!(t2.open_from(&learned).unwrap().len(), t2.fwd.params.len());
    std::fs::remove_dir_all(&dir).unwrap();
}

/// `models/adapters.py split` cuts the LoRA of several adapters into files
/// that the program for one adapter loads. It runs with a Python that has
/// numpy and safetensors, which `FRUGL_PYTHON` can name.
#[test]
fn a_split_adapter_loads_in_the_program_for_one() {
    let python = std::env::var_os("FRUGL_PYTHON").unwrap_or("python3".into());
    let run = |args: &[&str], dir: &Path| {
        let mut run = std::process::Command::new(&python);
        run.args(args).current_dir(dir).output()
    };
    let dir = temp_dir("split");
    let has = run(&["-c", "import numpy, safetensors"], &dir);
    if !have_cc() || !has.is_ok_and(|o| o.status.success()) {
        eprintln!("skipped: no `cc` or no Python with numpy and safetensors");
        return;
    }
    let src = program(CONFIGS[0], 2, "all");
    write_base(&dir, &src, &["_lora_"], 7);
    let t = trainer(&dir, &src, Weights::F32);
    let one = dir.join("one.safetensors");
    let ck = train(&t, &dir, Device::Cpu, &one);
    let lora: Vec<_> = (ck.params.iter().filter(|p| p.name.contains("_lora_"))).collect();
    assert_eq!(lora.len(), 14);
    // Two adapters in one file, [L, K, ..], as adapters.frugl saves them. The
    // second one has twice the values of the first.
    let both: Vec<_> = (lora.iter())
        .map(|p| {
            let layers = p.data.to_f32();
            let layer = layers.len() / p.shape[0];
            let twice = |l: &[f32]| l.iter().map(|x| 2.0 * x).collect::<Vec<_>>();
            let values: Vec<f32> = (layers.chunks(layer))
                .flat_map(|l| [l.to_vec(), twice(l)].concat())
                .collect();
            frugl_train::safetensors::Out {
                name: p.name.clone(),
                shape: [&p.shape[..1], &[2], &p.shape[1..]].concat(),
                data: Box::new(move || Ok(values.clone().into())),
            }
        })
        .collect();
    let st = SafeTensors::open(&one).unwrap();
    let meta = [
        ("format", "pt"),
        ("frugl.base", st.meta("frugl.base").unwrap()),
    ];
    let mut file = std::fs::File::create(dir.join("learned.safetensors")).unwrap();
    frugl_train::safetensors::write(&mut file, &meta, &both).unwrap();

    // The LoRA of this program is scaled by 3.
    let script = include_str!("models/adapters.py").replace("SCALE = 16 / 8", "SCALE = 3");
    std::fs::write(dir.join("adapters.py"), script).unwrap();
    let out = run(&["adapters.py", "split", "learned.safetensors"], &dir).unwrap();
    let e = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "{e}");
    for (k, by) in [(0, 1.0), (1, 2.0)] {
        let params = t.load_from(&dir.join(format!("adapter-{k}.safetensors")));
        let params = params.unwrap();
        for p in &lora {
            let got = params.iter().find(|q| q.name == p.name).unwrap();
            let want: Vec<f32> = p.data.to_f32().iter().map(|x| by * x).collect();
            assert!(got.data.to_f32()[..] == want[..], "adapter {k}, {}", p.name);
        }
    }
    std::fs::remove_dir_all(&dir).unwrap();
}
