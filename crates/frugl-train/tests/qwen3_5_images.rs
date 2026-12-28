//! Pictures with a Qwen 3.5, checked against Hugging Face transformers on a
//! small model: the vision model that frugl writes a program for, and the
//! text model that reads what it gives.
//!
//! `qwen3_5_images_reference.py` writes `qwen3_5_images_golden.json` with
//! what transformers computes for the model of `qwen3_5_images_config.json`.
//! The weights and the pictures come from formulas that the script and this
//! test share.
//!
//! The test of a model of the Hub is ignored by default. It needs a
//! directory DIR with the files of a Qwen 3.5 model and with the
//! `pictures.bin` that the script writes with `--model`. It needs a C
//! compiler and 16 GB of memory for the 0.8B.
//!
//! ```text
//! FRUGL_QWEN3_5_DIR=DIR cargo test --release -p frugl-train --test qwen3_5_images -- --ignored --nocapture
//! ```
//!
//! `gradients_on_pages_...` needs `pages.bin` there, which the script writes with
//! `--pages`.
//!
//! With `FRUGL_CUDA_NVCC=1` the compiled models are built with `nvcc` and
//! run on the GPU instead of as C on the CPU.

use frugl_ir::DType;
use frugl_train::json::Json;
use frugl_train::safetensors::{self, Out};
use frugl_train::{
    COptions, Context, Device, Draw, Feed, Logits, Lora, NewOptions, Picture, Placed, Rgb, Rng,
    RunOptions, Saved, Source, Template, Tokenizer, Trainer, Tune, Vision, Weights, check_metal,
    check_vulkan, default_cache, hf_image_program, hf_program,
};
use std::borrow::Cow;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

#[path = "../../frugl-codegen-c/tests/support/tools.rs"]
mod tools;
use tools::largest;

#[allow(dead_code)]
mod common;
use common::{numbers, value};

#[path = "common/small.rs"]
#[allow(dead_code)]
mod small;
use small::{Bytes, grads, lists, norm, with_lora};

const CONFIG: &str = include_str!("qwen3_5_images_config.json");
const GOLDEN: &str = include_str!("qwen3_5_images_golden.json");

/// The compiled text model of `config` for `context` tokens, which reads
/// pictures if `images`.
fn program(config: &str, context: usize, images: bool) -> frugl_front::Module {
    let o = NewOptions {
        batch: 1,
        context,
        file: "qwen3_5.frugl".into(),
        sharded: false,
        lora: None,
        tune: Tune::Text,
    };
    let write = if images { hf_image_program } else { hf_program };
    let src = write(config.as_bytes(), &o).unwrap();
    frugl_front::compile(&src)
        .unwrap_or_else(|e| panic!("{}", frugl_front::render_all(&e, "qwen3_5.frugl", &src)))
}

/// The text model of `config`, whose KV cache reads `chunk` tokens at once.
fn text_model(config: &str, context: usize, chunk: usize, images: bool) -> Trainer {
    let m = program(config, context, images);
    let mut t = Trainer::for_model(&m, Path::new("."), None).unwrap();
    t.set_kv(&m, chunk, DType::F32).unwrap();
    t
}

/// Where the compiled models run.
fn device() -> Device {
    match std::env::var_os("FRUGL_CUDA_NVCC") {
        Some(v) if v == "1" => Device::Cuda,
        _ => Device::Cpu,
    }
}

/// The devices that the golden model runs on here.
fn devices() -> Vec<Device> {
    if !tools::have_cc() {
        eprintln!("the compiled models are skipped, no `cc` found");
        return Vec::new();
    }
    match device() {
        Device::Cpu => {
            let mut all = vec![Device::Cpu, Device::CudaEmulated];
            if check_metal().is_ok() {
                all.push(Device::Metal);
            }
            if check_vulkan().is_ok() {
                all.push(Device::Vulkan);
            }
            all
        }
        gpu => vec![gpu],
    }
}

/// Writes the file of the golden model, with the tensors and the names of
/// the files on the Hub.
fn write_model(golden: &Json, path: &Path) {
    let Some(Json::Obj(tensors)) = golden.get("tensors") else {
        panic!("no tensors")
    };
    let file: Vec<(String, Vec<usize>, Vec<f32>)> = (tensors.iter())
        .map(|(name, shape)| {
            let shape: Vec<usize> = numbers(shape).iter().map(|&d| d as usize).collect();
            let alone = name.replace("model.language_model.", "model.");
            let n = shape.iter().product();
            let data = (0..n).map(|i| value(&alone, i)).collect();
            (name.clone(), shape, data)
        })
        .collect();
    let outs: Vec<Out> = (file.iter())
        .map(|(name, shape, data)| Out {
            name: name.clone(),
            shape: shape.clone(),
            data: Box::new(|| Ok(Cow::Borrowed(data))),
        })
        .collect();
    let mut f = std::fs::File::create(path).unwrap();
    safetensors::write(&mut f, &[("format", "pt")], &outs).unwrap();
}

/// `picture` of `qwen3_5_images_reference.py`.
fn picture(width: usize, height: usize) -> Rgb {
    let pixels = (0..height).flat_map(|y| (0..width).map(move |x| x * 7 + y * 13 + x * y));
    let data = pixels.flat_map(|v| [v as u8, (v + 50) as u8, (v + 100) as u8]);
    Rgb::new(width, height, data.collect()).unwrap()
}

/// The largest difference of two lists of numbers.
fn largest_diff(a: impl IntoIterator<Item = f64>, b: &[f64]) -> f64 {
    let a: Vec<f64> = a.into_iter().collect();
    assert_eq!(a.len(), b.len());
    largest((a.iter().zip(b)).map(|(x, y)| (x - y).abs()))
}

/// The index of the largest of `logits`.
fn top(logits: &[f64]) -> u32 {
    let first = (0, f64::NEG_INFINITY);
    (logits.iter().enumerate())
        .fold(first, |a, (i, &x)| if x > a.1 { (i, x) } else { a })
        .0 as u32
}

/// The logits after each of `tokens` and the `new` tokens that greedy
/// decoding adds, a token at a time. Then reads `tokens` in chunks up to
/// each of `ends` and gives the logits after those, and the greedy tokens
/// once more.
struct Read {
    logits: Vec<f64>,
    greedy: Vec<u32>,
    chunked: Vec<Vec<f64>>,
    again: Vec<u32>,
}

fn read(
    m: &mut Logits,
    placed: &[Placed],
    tokens: &[u32],
    ends: &[usize],
    new: usize,
) -> Result<Read, String> {
    m.show(placed)?;
    let mut out = Read {
        logits: Vec::new(),
        greedy: Vec::new(),
        chunked: Vec::new(),
        again: Vec::new(),
    };
    let mut last = Vec::new();
    for p in 0..tokens.len() {
        last = m.logits(Feed::Window(&tokens[..=p], p))?;
        out.logits.extend(&last);
    }
    let decode = |m: &mut Logits, mut last: Vec<f64>| {
        let mut ids = tokens.to_vec();
        for p in tokens.len()..tokens.len() + new {
            ids.push(top(&last));
            last = m.logits(Feed::Window(&ids, p))?;
        }
        Ok::<_, String>(ids.split_off(tokens.len()))
    };
    out.greedy = decode(m, last)?;
    let mut from = 0;
    for &end in ends {
        out.chunked
            .push(m.logits(Feed::Window(&tokens[..end], from))?);
        from = end;
    }
    let last = out.chunked.last().unwrap().clone();
    out.again = decode(m, last)?;
    Ok(out)
}

#[test]
fn pictures_give_what_transformers_computes() {
    let golden = Json::parse(GOLDEN.as_bytes()).unwrap();
    let dir = std::env::temp_dir().join(format!("frugl-qwen3-5-images-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let file = dir.join("model.safetensors");
    write_model(&golden, &file);
    let list = |name: &str| numbers(golden.get(name).unwrap());
    let ints = |name: &str| list(name).iter().map(|&k| k as u32).collect::<Vec<_>>();
    let (idx, greedy) = (ints("idx"), ints("greedy"));
    let (vision, logits) = (list("vision"), list("logits"));
    let opts = COptions {
        portable_gemm: true,
        ..COptions::default()
    };

    let v = Vision::new(CONFIG.as_bytes()).unwrap();
    let seen = |how: &str, see: &dyn Fn(&Rgb) -> Picture, most: f64| {
        let pictures = [picture(24, 16), picture(8, 24)].map(|p| see(&p));
        let got = pictures.iter().flat_map(|p| p.vectors());
        let diff = largest_diff(got.map(|&x| x.into()), &vision);
        println!("{how}: largest difference of a vector: {diff:.2e}");
        assert!(diff < most, "{how}: {diff:e}");
        pictures
    };
    let exact = |p: &Rgb| v.see_interpreted::<f64>(p, &file).unwrap();
    let pictures = seen("f64", &exact, 1e-5);
    let single = |p: &Rgb| v.see_interpreted::<f32>(p, &file).unwrap();
    seen("f32", &single, 1e-5);
    for device in devices() {
        for (weights, most) in [(Weights::F32, 1e-5), (Weights::Bf16, 0.1)] {
            let see = |p: &Rgb| v.see(p, &file, &opts, device, weights, || {}).unwrap();
            seen(&format!("{device:?}, {weights:?}"), &see, most);
        }
    }

    let image = idx.iter().position(|&k| k == 60).unwrap();
    let [a, b] = pictures.map(Arc::new);
    let placed = [(image, a), (image + 6 + 4, b)].map(|(start, picture)| Placed { start, picture });
    assert_eq!(idx[placed[1].start - 1..][..5], [61, 60, 60, 60, 62]);

    let context = idx.len() + greedy.len();
    let t = text_model(CONFIG, context, 5, true);
    let params = t.load_from(&file).unwrap();
    let width = logits.len() / idx.len();
    let check = |how: &str, m: &mut Logits, most: f64| {
        // The pictures end inside of chunks, and the second turn starts
        // after the first picture or within the second.
        for ends in [&[idx.len()][..], &[4, 11, idx.len()], &[15, idx.len()]] {
            let r = read(m, &placed, &idx, ends, greedy.len())?;
            let mut diff = largest_diff(r.logits, &logits);
            for (&end, got) in ends.iter().zip(r.chunked) {
                diff = diff.max(largest_diff(got, &logits[(end - 1) * width..end * width]));
            }
            println!("{how}: largest difference of a logit: {diff:.2e}");
            assert!(diff < most, "{how}: {diff:e}");
            assert_eq!((&r.greedy, &r.again), (&greedy, &greedy), "{how}");
        }
        Ok(())
    };
    let start = || RunOptions {
        from: Some(params.clone()),
        ..RunOptions::new(0, 0)
    };
    let env = t.start_env::<f64>(start()).unwrap();
    t.with_env(&env, |m, _| check("f64", m, 1e-4)).unwrap();
    let env = t.start_env::<f32>(start()).unwrap();
    t.with_env(&env, |m, _| check("f32", m, 1e-3)).unwrap();
    for device in devices() {
        let s = (t.build_sampler(&opts, device, Weights::F32, || {})).unwrap();
        let how = format!("{device:?}");
        t.with_sampler(&s, params.clone(), 0, |m, _| check(&how, m, 1e-3))
            .unwrap();
    }
    std::fs::remove_dir_all(&dir).unwrap();

    text_alone_is_as_without_pictures(&params, &t, context);
    saved_states_give_what_a_new_prompt_gives(&params, &opts);
}

/// Prompts that share a long start go on from the state saved at its end
/// and give the logits of a prompt that is read whole.
fn saved_states_give_what_a_new_prompt_gives(params: &[Saved], opts: &COptions) {
    let t = text_model(CONFIG, 256, 128, false);
    let rules: Vec<u32> = (0..150).map(|i| (i * 7 + 3) % 58).collect();
    let check = |how: &str, device: Device, m: &mut Logits| {
        let mut draw = Draw::new(0.0, 6);
        draw.logits = true;
        let mut reply = |ctx: &mut Context, prompt: &[u32]| {
            let kept = ctx.reuse(prompt);
            let mut rows = Vec::new();
            ctx.generate(m, true, &draw, &[], &mut Rng(0), &mut |_, row| {
                rows.extend_from_slice(row.unwrap());
                true
            })?;
            Ok::<_, String>((kept, rows))
        };
        let ask = |k: u32| [&rules[..], &[58 - k, k, 2 * k, 5]].concat();
        let mut ctx = t.context(device);
        let mut got = Vec::new();
        for k in 0..5 {
            let (kept, rows) = reply(&mut ctx, &ask(k))?;
            assert_eq!(kept, if k < 2 { 0 } else { 150 }, "{how}");
            got.push(rows);
        }
        for (k, rows) in got.into_iter().enumerate() {
            let (_, new) = reply(&mut t.context(device), &ask(k as u32))?;
            let diff = largest_diff(rows, &new);
            println!("{how}: prompt {k} differs by {diff:.2e} from a new one");
            assert!(diff < 1e-4, "{how}: {diff:e}");
        }
        Ok(())
    };
    let start = RunOptions {
        from: Some(params.to_vec()),
        ..RunOptions::new(0, 0)
    };
    let env = t.start_env::<f32>(start).unwrap();
    t.with_env(&env, |m, _| check("f32", Device::Cpu, m))
        .unwrap();
    for device in devices() {
        let s = (t.build_sampler(opts, device, Weights::F32, || {})).unwrap();
        let how = format!("{device:?}");
        t.with_sampler(&s, params.to_vec(), 0, |m, _| check(&how, device, m))
            .unwrap();
    }
}

/// Text without a picture gives the same bits as the program that cannot
/// read any.
fn text_alone_is_as_without_pictures(params: &[Saved], with: &Trainer, context: usize) {
    let tokens: Vec<u32> = (0..14).map(|i| (i * 7 + 3) % 60).collect();
    let logits = |t: &Trainer| {
        let start = RunOptions {
            from: Some(params.to_vec()),
            ..RunOptions::new(0, 0)
        };
        let env = t.start_env::<f32>(start).unwrap();
        let mut bits = Vec::new();
        t.with_env(&env, |m, _| {
            let r = read(m, &[], &tokens, &[7, 14], 5)?;
            let all = r.logits.iter().chain(r.chunked.iter().flatten());
            bits.extend(all.map(|x| x.to_bits()));
            Ok(())
        })
        .unwrap();
        bits
    };
    let without = text_model(CONFIG, context, 5, false);
    assert!(logits(with) == logits(&without));
}

/// A tokenizer of the 64 tokens of the golden model: a few characters and the
/// tokens that Qwen 3.5's template writes.
fn small_tokenizer() -> Tokenizer {
    let chars = "abcdefghijklmnopqrstuvwxyz0123456789ABCDEFGHIJKLMNOP<>/\u{120}\u{10a}";
    let vocab = chars
        .chars()
        .enumerate()
        .map(|(i, c)| format!(r#""{c}": {i}"#));
    let vocab: Vec<String> = vocab.collect();
    let added = [
        (57, "<|endoftext|>"),
        (58, "<|im_start|>"),
        (59, "<|im_end|>"),
        (60, "<|image_pad|>"),
        (61, "<|vision_start|>"),
        (62, "<|vision_end|>"),
    ]
    .map(|(id, t)| format!(r#"{{"id": {id}, "content": "{t}", "special": true}}"#));
    let json = format!(
        r#"{{"added_tokens": [{}],
           "pre_tokenizer": {{"type": "ByteLevel", "add_prefix_space": false, "use_regex": true}},
           "model": {{"type": "BPE", "vocab": {{{}}}, "merges": []}}}}"#,
        added.join(", "),
        vocab.join(", ")
    );
    Tokenizer::parse_json(json.as_bytes()).unwrap()
}

/// The trainer of a LoRA on the conversations `chats` with the golden model
/// in `dir`, whose program reads pictures if `images`.
fn page_trainer(dir: &Path, chats: &str, images: bool) -> (frugl_front::Module, Trainer) {
    let o = NewOptions {
        batch: 2,
        context: 96,
        file: "pages.frugl".into(),
        sharded: false,
        lora: Some(Lora::new(2, Lora::targets("all").unwrap())),
        tune: Tune::Chat,
    };
    let write = if images { hf_image_program } else { hf_program };
    let src = write(
        CONFIG
            .replace(r#"embeddings": 64"#, r#"embeddings": 96"#)
            .as_bytes(),
        &o,
    );
    let mut src = src.unwrap();
    let rate = if images { "lr = 2e-4" } else { "lr = 1e-3" };
    for (from, to) in [
        ("every 50 on val batches 10", "every 2 on val batches 2"),
        (rate, "lr = 1e-2"),
    ] {
        assert!(src.contains(from), "the program has no `{from}`");
        src = src.replace(from, to);
    }
    let m = frugl_front::compile(&src)
        .unwrap_or_else(|e| panic!("{}", frugl_front::render_all(&e, "pages.frugl", &src)));
    for file in ["train.jsonl", "val.jsonl"] {
        std::fs::write(dir.join(file), chats).unwrap();
    }
    // The weights of the formula are no bf16 values.
    let mut t = Trainer::with_weights(&m, dir, None, Weights::F32).unwrap();
    t.set_tokenizer(small_tokenizer()).unwrap();
    (m, t)
}

/// The golden pictures by the names of their files, as the model in `file`
/// reads them.
fn see_golden(t: &mut Trainer, file: &Path) -> Result<Vec<PathBuf>, String> {
    let v = Vision::new(CONFIG.as_bytes()).unwrap();
    let mut read = Vec::new();
    t.see_pictures(|path| {
        read.push(path.to_path_buf());
        let p = match path.file_name().unwrap().to_str() {
            Some("a.png") => picture(24, 16),
            _ => picture(8, 24),
        };
        v.see_interpreted::<f64>(&p, file).map(Arc::new)
    })?;
    t.set_template(&Template::Qwen3_5 { json: false })?;
    Ok(read)
}

/// A line of `train.jsonl`, whose user says `content`, a JSON value.
fn conversation(content: &str, reply: &str) -> String {
    format!(
        r#"{{"messages": [{{"role": "user", "content": {content}}}, {{"role": "assistant", "content": "{reply}"}}]}}"#
    )
}

/// The part of a message that shows the picture `file`.
fn image_part(file: &str) -> String {
    format!(r#"{{"type": "image_url", "image_url": {{"url": "{file}"}}}}"#)
}

/// Ten steps of a LoRA on conversations with no, one and two pictures and with
/// pictures of different sizes: the tokens and which of them count, the first
/// gradients, the loss of every step and what the steps did to the weights are
/// those of PyTorch with transformers. The generated C has the bits of the
/// interpreter.
#[test]
fn ten_steps_with_pictures_match_transformers() {
    let golden = Json::parse(GOLDEN.as_bytes()).unwrap();
    let dir = small::dir("qwen3-5-page-steps");
    let file = dir.join("model.safetensors");
    write_model(&golden, &file);
    let Some(Json::Obj(cases)) = golden.get("train") else {
        panic!("no cases")
    };
    assert_eq!(cases.len(), 4);
    for (name, case) in cases {
        let texts = |key: &str| {
            let Some(Json::Arr(a)) = case.get(key) else {
                panic!("no {key}")
            };
            let texts = a.iter().map(|x| x.as_str().unwrap().to_string());
            texts.collect::<Vec<_>>()
        };
        let part = |c: char| match c {
            '1' => image_part("a.png"),
            '2' => image_part("b.png"),
            _ => format!(r#"{{"type": "text", "text": "{c}"}}"#),
        };
        let lines = texts("users").into_iter().zip(texts("replies"));
        let lines = lines.map(|(user, reply)| {
            let content = if user.contains(['1', '2']) {
                let parts: Vec<String> = user.chars().map(part).collect();
                format!("[{}]", parts.join(", "))
            } else {
                format!("{user:?}")
            };
            conversation(&content, &reply)
        });
        let chats = lines.collect::<Vec<_>>().join("\n");
        let new = || {
            let (m, mut t) = page_trainer(&dir, &chats, true);
            see_golden(&mut t, &file).unwrap();
            (m, t)
        };
        let (m, t) = new();

        // The tokens of the rows and the targets that count.
        let Source::Chats(c) = &t.sources[0].1 else {
            panic!("no conversations")
        };
        let batch = c.rows.batch(&[0, 1], 96);
        let learned = numbers(case.get("learned").unwrap());
        for (r, row) in lists(case, "rows").iter().enumerate() {
            let n = row.len() - 1;
            let want: Vec<f64> = row.iter().map(|&k| k.into()).collect();
            let at = r * 96;
            assert_eq!(batch.idx[at..][..n], want[..n], "{name}");
            assert_eq!(batch.tgt[at..][..n], want[1..], "{name}");
            let counts = |p| f64::from(p < n && p >= n - learned[r] as usize);
            let counts: Vec<f64> = (0..96).map(counts).collect();
            assert_eq!(batch.mask()[at..][..96], counts, "{name}");
        }

        let params = with_lora(&m, t.load_from(&file).unwrap());
        let start = |steps| RunOptions {
            from: Some(params.clone()),
            ..RunOptions::new(steps, 0)
        };
        let losses = numbers(case.get("losses").unwrap());
        // The largest difference as a share of the norm of each tensor.
        let furthest = |got: HashMap<String, Vec<f64>>, key: &str| {
            let Some(Json::Obj(want)) = case.get(key) else {
                panic!("no {key}")
            };
            assert_eq!(got.len(), want.len());
            let off = want.iter().map(|(name, g)| {
                let (g, x) = (numbers(g), &got[name.as_str()]);
                let some = (0..8).map(|i| x[i * x.len() / 8]);
                let some = std::iter::once(norm(x.iter().copied())).chain(some);
                largest_diff(some, &g) / g[0]
            });
            largest(off)
        };
        // The first moment after one step is a tenth of the gradient.
        let first = |moments: HashMap<String, Vec<f64>>| {
            let ten = |v: Vec<f64>| v.iter().map(|x| x / (1.0 - 0.9)).collect();
            furthest(
                moments.into_iter().map(|(n, v)| (n, ten(v))).collect(),
                "grads",
            )
        };
        let far = |got: &[f64]| {
            let off = got.iter().zip(&losses).map(|(x, y)| ((x - y) / y).abs());
            assert_eq!(got.len(), losses.len());
            largest(off)
        };

        let one = t.run::<f64>(start(1), |_| {}).unwrap();
        let off = first(grads(&m, &t, &one.env.states));
        let ten = t.run::<f64>(start(10), |_| {}).unwrap();
        println!(
            "{name}, f64: gradients within {off:.1e} of their norm, losses within {:.1e}",
            far(&ten.losses)
        );
        assert!(off < 1e-5 && far(&ten.losses) < 1e-4, "{name}");

        let exact = t.run::<f32>(start(10), |_| {}).unwrap().losses;
        for device in devices() {
            let opts = COptions {
                portable_gemm: true,
                ..COptions::default()
            };
            let (m, mut t) = new();
            let fit = t.fit_for(None, device.target()).unwrap();
            t.add_short_steps(&m, &fit, u64::MAX).unwrap();
            let c = t.build_native(&opts, device, || {}).unwrap();
            let one = t.run_c(&c, start(1), |_| {}).unwrap();
            let off = first(grads(&m, &t, &one.env.states));
            let ten = t.run_c(&c, start(10), |_| {}).unwrap().losses;
            println!(
                "{name}, {device:?}: gradients within {off:.1e}, losses within {:.1e}",
                far(&ten)
            );
            // What f32 rounds grows with every step. The gradients of two
            // pictures are the most sensitive on every device, and Metal rounds
            // the most: 1.1e-4 there, 5.5e-5 in the emulated CUDA step and
            // 2.2e-5 on the CPU, with the same weight the furthest off.
            let most = match device {
                Device::Metal => 2e-4,
                _ => 1e-4,
            };
            assert!(off < most && far(&ten) < 1e-2, "{name}, {device:?}");
            if device == Device::Cpu {
                assert_eq!(ten, exact, "{name}");
            }
        }
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

/// The loss of a batch with pictures is that of the logits which the model
/// gives for the same tokens and pictures one at a time, and these are checked
/// against transformers above. The compiled steps learn with the same bits as
/// the interpreter.
#[test]
fn a_lora_learns_from_pictures() {
    let golden = Json::parse(GOLDEN.as_bytes()).unwrap();
    let dir = std::env::temp_dir().join(format!("frugl-qwen3-5-pages-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let file = dir.join("model.safetensors");
    write_model(&golden, &file);
    let v = Vision::new(CONFIG.as_bytes()).unwrap();
    // The second conversation has two pictures and the third none.
    let (a, b) = (image_part("a.png"), image_part("in/b.png"));
    let text = r#"{"type": "text", "text": "read it"}"#;
    let line = conversation;
    let chats = [
        line(&format!("[{a}, {text}]"), "total 12"),
        line(&format!("[{text}, {b}, {text}, {a}]"), "none"),
        line(r#""read it""#, "no page"),
        line(&format!("[{b}]"), "tax 3"),
    ]
    .join("\n");
    let (_, mut t) = page_trainer(&dir, &chats, true);
    let read = see_golden(&mut t, &file).unwrap();
    // Each file is read once for each data file.
    assert_eq!(
        read,
        ["a.png", "in/b.png"]
            .repeat(2)
            .iter()
            .map(|f| dir.join(f))
            .collect::<Vec<_>>()
    );

    let start = |steps| RunOptions {
        eval_first: true,
        ..RunOptions::new(steps, 0)
    };
    let mut first = f64::NAN;
    let run = t.run::<f64>(start(0), |l| first = l.val.unwrap()).unwrap();
    drop(run);

    // The same mean over the two batches from the model that chats.
    let Source::Chats(c) = &t.sources[0].1 else {
        panic!("no conversations")
    };
    let batches = [[0, 1], [2, 3]].map(|rows| c.rows.batch(&rows, 96));
    let pictures = [(24, 16), (8, 24)]
        .map(|(w, h)| Arc::new(v.see_interpreted::<f32>(&picture(w, h), &file).unwrap()));
    let [a, b] = &pictures;
    let of_row = [vec![a], vec![b, a], vec![], vec![b]];
    let env = t.start_env::<f64>(start(0)).unwrap();
    let mut want = 0.0;
    for (k, batch) in batches.iter().enumerate() {
        let mask = batch.mask();
        let mut sum = 0.0;
        for r in 0..2 {
            let idx: Vec<u32> = batch.idx[r * 96..][..96]
                .iter()
                .map(|&x| x as u32)
                .collect();
            let mut from = 0;
            let placed: Vec<Placed> = (of_row[k * 2 + r].iter())
                .map(|p| {
                    let start = from + idx[from..].iter().position(|&x| x == 60).unwrap();
                    from = start + p.tokens();
                    let picture = (*p).clone();
                    Placed { start, picture }
                })
                .collect();
            assert!(!idx[from..].contains(&60));
            t.with_env(&env, |m, _| {
                m.show(&placed)?;
                for p in 0..96 {
                    let row = m.logits(Feed::Window(&idx[..=p], p))?;
                    let lse = row.iter().map(|x| x.exp()).sum::<f64>().ln();
                    sum += mask[r * 96 + p] * (lse - row[batch.tgt[r * 96 + p] as usize]);
                }
                Ok(())
            })
            .unwrap();
        }
        want += sum / mask.iter().sum::<f64>() / 2.0;
    }
    assert!((first - want).abs() < 1e-9, "{first} {want}");

    let bits = |l: &frugl_train::Log| [l.loss.to_bits(), l.val.map_or(0, f64::to_bits)];
    let mut losses = Vec::new();
    t.run::<f32>(start(12), |l| losses.extend(bits(l))).unwrap();
    let [before, after] = [losses[1], losses[losses.len() - 1]].map(f64::from_bits);
    assert!(after < before - 0.1, "{before} {after}");
    let opts = COptions {
        portable_gemm: true,
        ..COptions::default()
    };
    if tools::have_cc() {
        let c = t.build_c(&opts).unwrap();
        let mut got = Vec::new();
        t.train_c(&c, start(12), |l| got.extend(bits(l))).unwrap();
        assert_eq!(got, losses);
    }

    // What is wrong names the line.
    let fails = |chats: &str, images: bool| {
        let e = see_golden(&mut page_trainer(&dir, chats, images).1, &file).unwrap_err();
        e.split_once("train.jsonl").unwrap().1.to_string()
    };
    let e = fails(&chats, false);
    assert!(
        e.starts_with(":1: the conversation has a picture and the program reads only"),
        "{e}"
    );
    std::fs::remove_dir_all(&dir).unwrap();
}

/// The next `n` values of a file, as f32.
fn f32s(r: &mut Bytes, n: usize) -> Vec<f64> {
    (r.take(4 * n).chunks(4))
        .map(|b| f32::from_le_bytes(b.try_into().unwrap()).into())
        .collect()
}

/// For each picture of `pictures.bin`: the vectors of the vision model, the
/// logits after each token that is not of the picture and the tokens of
/// greedy decoding.
#[test]
#[ignore = "needs a Qwen 3.5 model's files, see the module docs"]
fn a_model_of_the_hub_matches_transformers() {
    let dir = std::env::var_os("FRUGL_QWEN3_5_DIR").map(PathBuf::from);
    let dir = dir.expect("set FRUGL_QWEN3_5_DIR to a directory with a model and pictures.bin");
    let config = std::fs::read_to_string(dir.join("config.json")).unwrap();
    let tk = frugl_train::Tokenizer::read(&dir.join("tokenizer.json")).unwrap();
    let file = std::fs::read(dir.join("pictures.bin")).unwrap();
    let weights = dir.join("model.safetensors.index.json");
    let opts = COptions {
        portable_gemm: false,
        cache: default_cache(),
        ..COptions::default()
    };
    let vision = Vision::new(config.as_bytes()).unwrap();
    let mut r = Bytes(&file);
    let mut failed = Vec::new();
    for k in 0..r.u32() {
        let [width, height] = [r.u32(), r.u32()].map(|x| x as usize);
        let rgb = Rgb::new(width, height, r.take(width * height * 3).to_vec()).unwrap();
        let [rows, cols, channels] = [r.u32(), r.u32(), r.u32()].map(|x| x as usize);
        let want = f32s(&mut r, rows * cols * channels);
        let (tokens, at) = (r.u32s(), r.u32s());
        let v = r.u32() as usize;
        let logits = f32s(&mut r, at.len() * v);
        let greedy = r.u32s();

        let see = vision.see(&rgb, &weights, &opts, device(), Weights::F32, || {});
        let picture = see.unwrap();
        let vectors = largest_diff(picture.vectors().iter().map(|&x| x.into()), &want);
        let start = tokens
            .iter()
            .zip(0..)
            .find(|t| !at.contains(&t.1))
            .unwrap()
            .1;
        let placed = [Placed {
            start: start as usize,
            picture: Arc::new(picture),
        }];

        let t = text_model(
            &config,
            (tokens.len() + greedy.len()).next_multiple_of(256),
            256,
            true,
        );
        let s = (t.build_sampler(&opts, device(), Weights::F32, || {})).unwrap();
        let params = t.open_from(&weights).unwrap();
        let ends = [tokens.len()];
        let got = t
            .with_sampler(&s, params, 0, |m, _| {
                read(m, &placed, &tokens, &ends, greedy.len())
            })
            .unwrap();
        let row = |p: usize| &got.logits[p * v..][..v];
        let each = (at.iter().zip(logits.chunks(v)))
            .map(|(&p, want)| largest_diff(row(p as usize).iter().copied(), want));
        let worst = largest(each);
        let same_top = (at.iter().zip(logits.chunks(v)))
            .filter(|(p, want)| top(row(**p as usize)) == top(want))
            .count();
        let chunked = largest_diff(got.chunked[0].iter().copied(), &logits[logits.len() - v..]);
        println!(
            "picture {k}: {width}x{height}, {rows}x{cols} tokens of {}\n  \
             vectors: {vectors:.3e} of at most {:.2}\n  \
             logits at {} positions: {worst:.3e} of at most {:.2}, the same top token at {same_top}\n  \
             in chunks of up to 256 tokens, after the last one: {chunked:.3e}\n  greedy: {:?}",
            tokens.len(),
            largest_diff(want.iter().copied(), &vec![0.0; want.len()]),
            at.len(),
            largest_diff(logits.iter().copied(), &vec![0.0; logits.len()]),
            tk.decode(&got.greedy),
        );
        if got.greedy != greedy || got.again != greedy {
            failed.push(format!(
                "picture {k}: greedy differs: {:?}",
                tk.decode(&greedy)
            ));
        }
        if vectors > 1e-2 || worst > 1e-2 || chunked > 1e-2 {
            failed.push(format!("picture {k}: the values differ"));
        }
    }
    assert!(r.0.is_empty());
    assert!(failed.is_empty(), "{failed:#?}");
}

/// The loss and the first gradients of a LoRA of rank 16 on the batches of
/// `pages.bin` with a model of the Hub: those of transformers, each gradient as
/// a share of its norm.
#[test]
#[ignore = "needs a Qwen 3.5 model's files, see the module docs"]
fn gradients_on_pages_with_a_model_of_the_hub_match_transformers() {
    let dir = std::env::var_os("FRUGL_QWEN3_5_DIR").map(PathBuf::from);
    let dir = dir.expect("set FRUGL_QWEN3_5_DIR to a directory with a model and pages.bin");
    let config = std::fs::read_to_string(dir.join("config.json")).unwrap();
    let weights = dir.join("model.safetensors");
    let vision = Vision::new(config.as_bytes()).unwrap();
    let opts = COptions {
        portable_gemm: false,
        cache: default_cache(),
        ..COptions::default()
    };
    let file = std::fs::read(dir.join("pages.bin")).unwrap();
    let mut r = Bytes(&file);
    let mut failed = Vec::new();
    for _ in 0..r.u32() {
        let (name, lines) = (r.str(), r.str());
        let mut pictures = HashMap::new();
        for _ in 0..r.u32() {
            let path = PathBuf::from(r.str());
            let [width, height] = [r.u32(), r.u32()].map(|x| x as usize);
            let rgb = Rgb::new(width, height, r.take(width * height * 3).to_vec());
            pictures.insert(path, rgb.unwrap());
        }
        let context = r.u32() as usize;
        let o = NewOptions {
            batch: lines.lines().count(),
            context,
            file: "pages.frugl".into(),
            sharded: false,
            lora: Some(Lora::new(16, Lora::targets("all").unwrap())),
            tune: Tune::Chat,
        };
        let src = hf_image_program(config.as_bytes(), &o).unwrap();
        // The first moment after one step is then the gradient.
        let src = src.replace("AdamW(lr = 2e-4)", "AdamW(lr = 2e-4, b1 = 0.0)");
        let m = frugl_front::compile(&src).unwrap();
        let data = small::dir("qwen3-5-pages-real");
        for file in ["train.jsonl", "val.jsonl"] {
            std::fs::write(data.join(file), lines).unwrap();
        }
        let mut t = Trainer::with_weights(&m, &data, None, Weights::Bf16).unwrap();
        let tokenizer = dir.join("tokenizer.json");
        let tk = Tokenizer::read(&tokenizer).unwrap();
        let template = Template::find(&tokenizer, &tk).unwrap();
        t.set_tokenizer(tk).unwrap();
        t.see_pictures(|path| {
            let (rgb, store) = (&pictures[path], Weights::Bf16);
            let seen = vision.see(rgb, &weights, &opts, device(), store, || {});
            seen.map(Arc::new)
        })
        .unwrap();
        t.set_template(&template).unwrap();
        std::fs::remove_dir_all(&data).unwrap();
        t.fit_for(None, device().target()).unwrap();
        let start = RunOptions {
            from: Some(with_lora(&m, t.load_from(&weights).unwrap())),
            ..RunOptions::new(1, 0)
        };
        let c = t.build_native(&opts, device(), || {}).unwrap();
        let run = t.run_c(&c, start, |_| {}).unwrap();
        let got = grads(&m, &t, &run.env.states);

        let loss = f64::from_le_bytes(r.take(8).try_into().unwrap());
        let off = (run.losses[0] - loss).abs();
        let count = r.u32() as usize;
        assert_eq!(got.len(), count);
        let mut worst = (0.0, "");
        for _ in 0..count {
            let name = r.str();
            let len = r.u32() as usize;
            let want = f32s(&mut r, len);
            let diff = norm(want.iter().zip(&got[name]).map(|(x, y)| x - y));
            let share = diff / norm(want.iter().copied());
            if share > worst.0 {
                worst = (share, name);
            }
        }
        println!(
            "{name}: loss {loss:.6}, {off:.1e} away, {count} gradients within {:.1e} of their norm, {}",
            worst.0, worst.1
        );
        if off > 1e-4 || worst.0 > 1e-2 {
            failed.push(name);
        }
    }
    assert!(r.0.is_empty());
    assert!(failed.is_empty(), "{failed:?}");
}
