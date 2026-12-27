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
//! With `FRUGL_CUDA_NVCC=1` the compiled models are built with `nvcc` and
//! run on the GPU instead of as C on the CPU.

use frugl_ir::DType;
use frugl_train::json::Json;
use frugl_train::safetensors::{self, Out};
use frugl_train::{
    COptions, Context, Device, Draw, Feed, Logits, NewOptions, Picture, Placed, Rgb, Rng,
    RunOptions, Saved, Trainer, Tune, Vision, Weights, check_metal, check_vulkan, default_cache,
    hf_image_program, hf_program,
};
use std::borrow::Cow;
use std::path::{Path, PathBuf};
use std::sync::Arc;

#[path = "../../frugl-codegen-c/tests/support/tools.rs"]
mod tools;
use tools::largest;

#[allow(dead_code)]
mod common;
use common::{numbers, value};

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

/// Reads little-endian values off the front of a byte slice.
struct Bytes<'a>(&'a [u8]);

impl<'a> Bytes<'a> {
    fn take(&mut self, n: usize) -> &'a [u8] {
        let (head, rest) = self.0.split_at(n);
        self.0 = rest;
        head
    }

    fn u32(&mut self) -> u32 {
        u32::from_le_bytes(self.take(4).try_into().unwrap())
    }

    fn u32s(&mut self) -> Vec<u32> {
        let n = self.u32();
        (0..n).map(|_| self.u32()).collect()
    }

    fn f32s(&mut self, n: usize) -> Vec<f64> {
        let bytes = self.take(4 * n).chunks(4);
        bytes
            .map(|b| f32::from_le_bytes(b.try_into().unwrap()).into())
            .collect()
    }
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
        let want = r.f32s(rows * cols * channels);
        let (tokens, at) = (r.u32s(), r.u32s());
        let v = r.u32() as usize;
        let logits = r.f32s(at.len() * v);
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
