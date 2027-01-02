//! `frugl export --torch`: the `model.py` of a program computes what the
//! program computes.
//!
//! The programs are those of `examples/` and of `frugl new` for each family,
//! with fewer channels, layers and tokens. Each runs with random params. PyTorch
//! and the interpreter have to agree on the logits, the loss and the gradients
//! up to the rounding of f32. They have to agree on a batch of twice the rows
//! and fewer tokens too, for which frugl compiles the program again.
//!
//! The test needs a Python with `torch` and `safetensors`: `python3` or the one
//! that `FRUGL_PYTHON` names. Without them it passes with a note, or fails if
//! `FRUGL_REQUIRE_TORCH` is set.
//! `frugl-front/tests/torch.rs` compares a written file with a stored one and
//! needs no Python.

use frugl_autodiff::grad;
use frugl_front::Module;
use frugl_interp::{Env, Rng, Tensor, eval_nodes};
use frugl_ir::{Graph, InputInfo, Leaf, NodeId};
use frugl_train::safetensors::{Out, write};
use frugl_train::{Lora, NewOptions, Tune, hf_image_program, hf_program};
use std::borrow::Cow;
use std::path::{Path, PathBuf};
use std::process::Command;

/// Every token is below the vocabulary of each program.
const TOKENS: usize = 29;

/// Sizes that make a program small.
type Sizes = &'static [(&'static str, usize)];

const SMALL: Sizes = &[("V", 64), ("L", 2), ("H", 24), ("T", 12), ("B", 2)];
const GPT2: Sizes = &[
    ("V", 60),
    ("Vp", 64),
    ("maxT", 16),
    ("C", 24),
    ("L", 2),
    ("B", 2),
    ("T", 12),
];

#[rustfmt::skip]
const EXAMPLES: [(&str, Sizes); 32] = [
    ("examples/autoresearch/autoresearch.frugl", &[("B", 2), ("T", 12)]),
    ("examples/chat/chat.frugl", &[("C", 60)]),
    ("examples/cifar/cifar.frugl", &[("B", 2), ("C1", 4), ("C2", 4), ("C3", 8), ("H", 16)]),
    ("examples/cnn/cnn.frugl", &[("B", 2)]),
    ("examples/designs/deltanet.frugl", &[("B", 2), ("T", 12)]),
    ("examples/designs/mamba.frugl", &[("B", 2), ("T", 12)]),
    ("examples/designs/moe.frugl", &[("B", 2), ("T", 12)]),
    ("examples/designs/mtp.frugl", &[("B", 2), ("T", 12)]),
    ("examples/designs/sparse.frugl", &[("B", 2), ("T", 12)]),
    ("examples/designs/window.frugl", &[("B", 2), ("T", 12)]),
    ("examples/dpo/dpo.frugl", &[("C", 36)]),
    ("examples/gpt2-124m/gpt2.frugl", GPT2),
    ("examples/gpt2-124m/gpt2_16x256.frugl", GPT2),
    ("examples/grpo/grpo.frugl", &[("C", 36)]),
    ("examples/lora/lora.frugl", &[("C", 36)]),
    ("examples/muon/muon.frugl", &[]),
    ("examples/muon/nanogpt.frugl", &[("C", 32), ("B", 2), ("T", 12)]),
    ("examples/names/names.frugl", &[]),
    ("examples/nanogpt/nanogpt.frugl", &[("C", 32), ("B", 2), ("T", 12)]),
    ("examples/questions/questions.frugl", &[]),
    ("crates/frugl-train/tests/models/qwen2.5.frugl", &[("V", 60), ("Vp", 64), ("C", 56)]),
    ("examples/research/baseline.frugl", &[]),
    ("examples/shakespeare/shakespeare.frugl", &[]),
    ("crates/frugl-train/tests/models/smollm2.frugl", &[("C", 36)]),
    ("examples/tiny/tiny.frugl", &[]),
    ("crates/frugl-train/tests/models/gqa.frugl", &[("V", 60), ("Vp", 64), ("C", 32)]),
    ("crates/frugl-train/tests/models/llama.frugl", &[("V", 60), ("Vp", 64), ("C", 32)]),
    ("crates/frugl-train/tests/models/stories.frugl", GPT2),
    ("examples/web/words.frugl", &[]),
    ("examples/wine/wine.frugl", &[("B", 4)]),
    ("docs/teach/names.frugl", &[]),
    ("docs/teach/look.frugl", &[]),
];

/// The configs of `frugl new`. Those of whole models get [`SMALL`] sizes, so
/// `C` is given for them.
#[rustfmt::skip]
const CONFIGS: [(&str, Option<usize>); 12] = [
    ("docs/models/SmolLM2-135M.json", Some(36)),
    ("docs/models/Llama-3.2-1B.json", Some(64)),
    ("docs/models/Mistral-7B-v0.3.json", Some(64)),
    ("docs/models/Qwen2.5-0.5B.json", Some(56)),
    ("crates/frugl-train/tests/gemma3_multimodal_config.json", None),
    ("crates/frugl-train/tests/gemma4_config.json", None),
    ("crates/frugl-train/tests/muse_glimmer_config.json", None),
    ("crates/frugl-train/tests/qwen2_moe_config.json", None),
    ("crates/frugl-train/tests/qwen3_5_config.json", None),
    ("crates/frugl-train/tests/qwen3_5_images_config.json", None),
    ("crates/frugl-train/tests/qwen3_5_moe_config.json", None),
    ("crates/frugl-train/tests/qwen3_moe_config.json", None),
];

/// `src` with the constants named in `sizes` set. With `all`, each has to be
/// there.
fn resized(src: &str, sizes: &[(&str, usize)], all: bool) -> String {
    let mut src = src.to_string();
    for (name, size) in sizes {
        let start = format!("const {name} = ");
        match src.find(&start) {
            Some(at) => {
                let at = at + start.len();
                let end = at + src[at..].find(';').unwrap();
                src.replace_range(at..end, &size.to_string());
            }
            None => assert!(!all, "no constant `{name}`"),
        }
    }
    src
}

fn read(path: &str) -> String {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    std::fs::read_to_string(root.join(path)).unwrap()
}

fn compile(name: &str, src: &str) -> Module {
    frugl_front::compile(src)
        .unwrap_or_else(|e| panic!("{}", frugl_front::render_all(&e, name, src)))
}

/// A value for `input`.
fn value(input: &InputInfo, rng: &mut Rng) -> Tensor<f32> {
    let shape = input.ty.shape.clone();
    let data = (0..input.ty.elems()).map(|_| match &*input.name {
        _ if input.ty.dtype.is_int() => {
            (rng.normal().abs() * 1000.0) as usize as f32 % TOKENS as f32
        }
        "mask" => f32::from(rng.normal() < 0.7),
        _ => rng.normal() as f32,
    });
    Tensor::new(shape, data.collect())
}

/// The program with twice the rows and, unless it computes their number, half
/// of the tokens in a batch.
fn other_batch(src: &str) -> String {
    let size = |name: &&'static str| -> Option<(&'static str, usize)> {
        let rest = src.split(&format!("const {name} = ")).nth(1)?;
        Some((name, rest.split(';').next()?.parse().ok()?))
    };
    let rows = ["B", "BATCH"].iter().find_map(size).unwrap();
    let tokens = ["T", "LINE", "LOOK_BACK"].iter().find_map(size);
    let mut sizes = vec![(rows.0, 2 * rows.1)];
    sizes.extend(tokens.map(|(name, n)| (name, n / 4 * 2)));
    resized(src, &sizes, true)
}

/// The first elements of `t` along each axis, as many as `shape` says.
fn start_of(t: &Tensor<f32>, shape: &[usize]) -> Tensor<f32> {
    let mut data = Vec::new();
    for i in 0..shape.iter().product() {
        let (mut rest, mut at, mut stride) = (i, 0, 1);
        for (&n, &whole) in shape.iter().zip(&t.shape).rev() {
            at += rest % n * stride;
            rest /= n;
            stride *= whole;
        }
        data.push(t.data[at]);
    }
    Tensor::new(shape, data)
}

fn save(path: &Path, tensors: &[(String, Tensor<f32>)]) {
    let out: Vec<Out> = (tensors.iter())
        .map(|(name, t)| Out {
            name: name.clone(),
            shape: t.shape.clone(),
            data: Box::new(move || Ok(Cow::Borrowed(&t.data))),
        })
        .collect();
    let mut file = std::fs::File::create(path).unwrap();
    write(&mut file, &[], &out).unwrap();
}

/// Writes the model of `src` and what frugl computes with it to a directory in
/// `dir`. Each param gets noise on its init, so that none is zero.
fn case(dir: &Path, name: &str, src: &str) -> PathBuf {
    let m = compile(name, src);
    let model = frugl_front::torch(src, name).unwrap();
    let text = &model.text;
    let train = m.train.as_ref().unwrap();
    let rng = &mut Rng::new(7);
    let mut fields = |g: &Graph| -> Vec<(String, Tensor<f32>)> {
        (g.inputs.iter())
            .filter(|i| i.ty.rank() > 0)
            .map(|i| (i.name.clone(), value(i, rng)))
            .collect()
    };
    let batch = fields(&m.graph);
    // Without a seed the interpreter drops as in training, so a program with
    // dropout gets a graph without. Random numbers need a step and a seed, and
    // PyTorch draws others, so a program takes them times 0.
    let quiet =
        (src.replace("dropout(x, 0.5)", "x")).replace("rand(2, 3) + randn(2, 3)", "zeros(2, 3)");
    // The gradients of the params that train are further outputs of the loss.
    let graphs = |src: &str| {
        let mut loss = compile(name, src).graph;
        let trained: Vec<(String, Leaf)> = (0..)
            .zip(&loss.params)
            .filter(|(_, p)| !train.frozen.contains(&p.name))
            .map(|(i, p)| (p.name.clone(), Leaf::Param(i)))
            .collect();
        let wrt: Vec<Leaf> = trained.iter().map(|t| t.1).collect();
        let of = loss.outputs[0].node;
        let grads = grad(&mut loss, of, &wrt).unwrap();
        let grads: Vec<(String, NodeId)> = (trained.into_iter().zip(grads))
            .filter_map(|((name, _), d)| Some((name, d?)))
            .collect();
        let forward = frugl_front::compile_fn(src, "forward").unwrap().graph;
        (loss, grads, forward)
    };
    let other = graphs(&other_batch(&quiet));
    let others = fields(&other.0);
    let runs = [("want", graphs(&quiet), batch), ("other", other, others)];
    let env = Env::<f32>::new(&m.graph, 3);
    let params: Vec<(String, Tensor<f32>)> = (m.graph.params.iter())
        .map(|p| {
            let leaf = m.graph.lookup(&p.name).unwrap();
            let mut t = env.get(&m.graph, leaf).unwrap();
            t.data
                .iter_mut()
                .for_each(|v| *v += 0.1 * rng.normal() as f32);
            (p.name.clone(), t)
        })
        .collect();
    let dir = dir.join(name);
    std::fs::create_dir_all(&dir).unwrap();
    for (file, (loss, grads, forward), batch) in &runs {
        // In f64, since a long sum in f32 rounds more than PyTorch does.
        let eval = |g: &Graph, tokens: &str, of: &[NodeId]| -> Vec<Tensor<f32>> {
            let mut env = Env::<f64>::new(g, 1);
            let wide = |t: Tensor<f32>| Tensor::from_f64(t.shape.clone(), &t.to_f64());
            for (n, t) in &params {
                if let Some(leaf @ Leaf::Param(_)) = g.lookup(n) {
                    let shape = g.leaf_type(leaf).unwrap().shape;
                    env.set(g, n, wide(start_of(t, &shape))).unwrap();
                }
            }
            for (n, t) in batch {
                let n = match n.strip_prefix("batch.") {
                    // `forward` calls a column by the name of its parameter.
                    Some(column) if !g.inputs.iter().any(|i| i.name == *n) => column,
                    _ if n == "idx" => tokens,
                    _ => n,
                };
                if g.inputs.iter().any(|i| i.name == n) {
                    env.set(g, n, wide(t.clone())).unwrap();
                }
            }
            let nodes = eval_nodes(g, &env).unwrap();
            let value = |n: &NodeId| {
                let out = &nodes[n.index()];
                let data = out.data.iter().map(|&v| v as f32).collect();
                Tensor::new(out.shape.clone(), data)
            };
            of.iter().map(value).collect()
        };
        let mut want: Vec<(String, Tensor<f32>)> = (loss.inputs.iter().zip(batch))
            .map(|(input, (n, t))| {
                assert_eq!(input.name, *n);
                let int = if input.ty.dtype.is_int() { "int " } else { "" };
                (
                    format!("{int}{}", n.trim_start_matches("batch.")),
                    t.clone(),
                )
            })
            .collect();
        let mut of = vec![loss.outputs[0].node];
        of.extend(grads.iter().map(|g| g.1));
        let mut values = eval(loss, "idx", &of).into_iter();
        want.push(("loss".into(), Tensor::new([1], values.next().unwrap().data)));
        want.extend(grads.iter().zip(values).map(|((n, _), v)| {
            let new = model.renamed.iter().find(|r| r.0 == *n);
            (format!("grad {}", new.map_or(n, |r| &r.1)), v)
        }));
        let tokens = &forward.inputs[0].name;
        let logits = eval(forward, tokens, &[forward.outputs[0].node]);
        want.push(("logits".into(), logits[0].clone()));
        save(&dir.join(format!("{file}.safetensors")), &want);
    }
    let new = |n: &str| {
        let new = model.renamed.iter().find(|r| r.0 == n);
        new.map_or(n, |r| &r.1).to_string()
    };
    let named: Vec<(String, Tensor<f32>)> = params.into_iter().map(|(n, t)| (new(&n), t)).collect();
    save(&dir.join("model.safetensors"), &named);
    std::fs::write(dir.join("model.py"), text).unwrap();
    // The class and the method for the loss, as the head of the file says.
    let name = |start: &str| {
        let rest = text.split(start).nth(1).unwrap();
        rest.split('(').next().unwrap()
    };
    // And the params that do not train.
    let mut names = vec![name("    model = ").to_string()];
    names.push(name("    loss = model.").to_string());
    names.extend(train.frozen.iter().map(|n| new(n)));
    std::fs::write(dir.join("names"), names.join(" ")).unwrap();
    dir
}

/// Runs the cases in PyTorch, or not without it.
fn check(group: &str, cases: &[(String, String)]) {
    let python = std::env::var_os("FRUGL_PYTHON").unwrap_or("python3".into());
    let has = Command::new(&python)
        .args(["-c", "import torch, safetensors.torch"])
        .output();
    if !has.is_ok_and(|out| out.status.success()) {
        let required = std::env::var_os("FRUGL_REQUIRE_TORCH").is_some();
        assert!(!required, "{python:?} has no torch and safetensors");
        eprintln!("skipped: {python:?} has no torch and safetensors");
        return;
    }
    let dir = std::env::temp_dir().join(format!("frugl-to-torch-{group}-{}", std::process::id()));
    let dirs: Vec<PathBuf> = std::thread::scope(|s| {
        let all = cases
            .iter()
            .map(|(name, src)| s.spawn(|| case(&dir, name, src)));
        let all: Vec<_> = all.collect();
        all.into_iter().map(|t| t.join().unwrap()).collect()
    });
    let script = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/to_torch.py");
    let run = Command::new(&python)
        .arg(script)
        .args(&dirs)
        .output()
        .unwrap();
    let (out, err) = (
        String::from_utf8_lossy(&run.stdout),
        String::from_utf8_lossy(&run.stderr),
    );
    println!("{out}");
    assert!(run.status.success(), "in {}:\n{out}{err}", dir.display());
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn examples_agree_with_pytorch() {
    let cases = EXAMPLES.map(|(path, sizes)| {
        let name = path.trim_end_matches(".frugl").replace('/', "-");
        let mut all = sizes.to_vec();
        // The programs of large models have the names of `SMALL`.
        if sizes.iter().any(|s| s.0 == "C") && !path.contains("nanogpt") {
            all.extend(SMALL.iter().filter(|s| !sizes.iter().any(|t| t.0 == s.0)));
        }
        if path.contains("dpo") || path.contains("grpo") {
            all.retain(|s| s.0 != "B");
        }
        (name, resized(&read(path), &all, false))
    });
    check("examples", &cases);
}

/// The digits of `examples/cnn` with pools in place of strides.
#[test]
fn pools_agree_with_pytorch() {
    let mut src = resized(&read("examples/cnn/cnn.frugl"), &[("B", 2)], true);
    for (from, to) in [
        (
            "relu(conv2d(x, m.c1_w, m.c1_b, stride = 2, padding = 1));",
            "avg_pool2d(relu(conv2d(x, m.c1_w, m.c1_b, padding = 1)), 2);\n  \
             let h = max_pool2d(h, 3, stride = 1, padding = 1) + avg_pool2d(h, 3, stride = 1, padding = 1);",
        ),
        (
            "relu(conv2d(h, m.c3_w, m.c3_b, stride = 2, padding = 1));",
            "max_pool2d(relu(conv2d(h, m.c3_w, m.c3_b, padding = 1)), 2);",
        ),
    ] {
        assert!(src.contains(from));
        src = src.replace(from, to);
    }
    check("pools", &[("pools".into(), src)]);
}

#[test]
fn new_programs_agree_with_pytorch() {
    let new = |(path, channels): (&str, Option<usize>), tune: Tune, lora: bool| {
        let kind = format!("{tune:?}{}", if lora { "-lora" } else { "" });
        let o = NewOptions {
            batch: 2,
            context: 12,
            file: "model.frugl".into(),
            sharded: false,
            lora: lora.then(|| Lora {
                rank: 4,
                alpha: 8.0,
                targets: vec!["q", "v"],
                weights: None,
            }),
            tune,
        };
        let mut src = hf_program(read(path).as_bytes(), &o).unwrap();
        if let Some(c) = channels {
            src = resized(&src, &[("C", c)], true);
            src = resized(&src, SMALL, true);
        }
        let name = path.rsplit('/').next().unwrap().trim_end_matches(".json");
        (format!("{name}-{kind}"), src)
    };
    let mut cases = CONFIGS.map(|c| new(c, Tune::Text, false)).to_vec();
    cases.extend([
        new(CONFIGS[0], Tune::Chat, false),
        new(CONFIGS[0], Tune::Chat, true),
        new(CONFIGS[1], Tune::Grpo, true),
    ]);
    // Qwen 3.5 with the vectors of pictures among its tokens.
    let config = read("crates/frugl-train/tests/qwen3_5_images_config.json");
    let o = NewOptions {
        batch: 2,
        context: 12,
        file: "model.frugl".into(),
        sharded: false,
        lora: None,
        tune: Tune::Text,
    };
    cases.push((
        "pictures".into(),
        hf_image_program(config.as_bytes(), &o).unwrap(),
    ));
    check("new", &cases);
}

#[test]
fn joined_conditions_agree_with_pytorch() {
    let src = read("examples/tiny/tiny.frugl");
    let start = "  return layernorm(x, m.lnf_w, m.lnf_b)";
    assert!(src.contains(start));
    let body = "  for l in 0..L {
    x = where(l > 0 and x > 0.0, x * 1.5, x);
    x = where(not (x > 0.5 or x < -0.5) and l < 1, x * x, x);
    x = where(true and x > 0.1, x, x * 0.5);
    x = where(l + 1 < L and x > m.ln1_b[l + 1] and x < 1.0, x * 0.9, x);
    x = where(l > 0, x, x * 2.0) + 0.1 * ((x > 0.0 and x < 1.0) as f32);
  }
";
    let src = src.replace(start, &format!("{body}{start}"));
    check("joined", &[("joined".into(), src)]);
}

#[test]
fn every_builtin_agrees_with_pytorch() {
    let src = read("crates/frugl-front/tests/golden/every.frugl");
    check("every", &[("every".into(), src)]);
}

/// The names of the caller are others than those of the function. The default
/// `T` changes with the batch.
#[test]
fn default_arguments_agree_with_pytorch() {
    let mut src = read("examples/tiny/tiny.frugl");
    for (from, to) in [
        (
            "fn forward(",
            "const K = 0.5;
fn moved(x: f32[B, T, C], by: f32 = K, n: int = T, s: f32 = 2) -> f32[B, T, C] {
  return x * by * s + x * x * n;
}
fn own(y: f32[B, T, C], K: f32) -> f32[B, T, C] { return moved(y) * K + moved(y, s = K); }
fn forward(",
        ),
        (
            "  return layernorm(x, m.lnf_w, m.lnf_b)",
            "  x = x + own(x, 3.0) * 0.1;\n  return layernorm(x, m.lnf_w, m.lnf_b)",
        ),
    ] {
        assert!(src.contains(from));
        src = src.replacen(from, to, 1);
    }
    check("defaults", &[("defaults".into(), src)]);
}
