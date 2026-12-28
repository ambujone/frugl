//! Starting a run from the params of a `model ... from "file"` clause: a
//! frugl checkpoint, an llm.c GPT-2 model file or a safetensors file, and
//! writing params as safetensors.

#[path = "../../frugl-codegen-c/tests/support/tools.rs"]
mod tools;

use frugl_train::safetensors::{self, Out, SafeTensors};
use frugl_train::{
    Batch, COptions, Checkpoint, Lora, NewOptions, RunOptions, Saved, SavedData, Trainer, Weights,
    batch, hf_program,
};
use std::borrow::Cow;
use std::path::{Path, PathBuf};
use tools::{have_cc, largest};

const TINY: &str = include_str!("../../../examples/tiny/tiny.frugl");

/// maxT, V, L, NH, C and Vp of [`program`], as an llm.c header gives them.
const DIMS: [i32; 6] = [16, 30, 1, 4, 16, 32];

/// A fresh directory for one test.
fn temp_dir(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("frugl-from-{name}-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// `n` tokens below 30 in which each token gives the next.
fn pattern(n: usize) -> Vec<u16> {
    (0..n).map(|i| (i * 7 % 30) as u16).collect()
}

fn write_tokens(path: &Path, tokens: &[u16]) {
    let mut bytes: Vec<u8> = [20240520, 1, tokens.len() as i32]
        .into_iter()
        .chain([0; 253])
        .flat_map(i32::to_le_bytes)
        .collect();
    bytes.extend(tokens.iter().flat_map(|t| t.to_le_bytes()));
    std::fs::write(path, bytes).unwrap();
}

/// The tiny example made small, on token files in `dir`, or on its text
/// with `text`.
fn trainer(dir: &Path, text: bool) -> Trainer {
    trainer_of(TINY, dir, text)
}

/// As [`trainer`] for `src`, an edited tiny example.
fn trainer_of(src: &str, dir: &Path, text: bool) -> Trainer {
    let mut src = src.to_string();
    let mut edits = vec![
        ("const C = 32;", "const C = 16;"),
        ("const L = 2; ", "const L = 1; "),
        ("const B = 8; ", "const B = 4; "),
        ("const T = 16;", "const T = 8;"),
    ];
    if !text {
        edits.extend([
            ("\"rhymes.txt\"", "\"train.bin\""),
            ("\"rhymes_val.txt\"", "\"val.bin\""),
        ]);
        write_tokens(&dir.join("train.bin"), &pattern(2000));
        write_tokens(&dir.join("val.bin"), &pattern(300));
    }
    for (from, to) in edits {
        assert!(src.contains(from), "tiny.frugl no longer has `{from}`");
        src = src.replacen(from, to, 1);
    }
    let m = frugl_front::compile(&src)
        .unwrap_or_else(|e| panic!("{}", frugl_front::render_all(&e, "tiny.frugl", &src)));
    let dir = if text {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples/tiny")
    } else {
        dir.to_path_buf()
    };
    Trainer::new(&m, &dir, None).unwrap()
}

/// An llm.c GPT-2 model file of `version` with the header `dims` and the
/// values of `params`, as f32 for version 3 and bf16 otherwise.
fn write_llmc(path: &Path, version: i32, dims: [i32; 6], params: &[Saved]) {
    let mut header = [0i32; 256];
    header[..2].copy_from_slice(&[20240326, version]);
    header[2..8].copy_from_slice(&dims);
    let mut bytes: Vec<u8> = header.iter().flat_map(|w| w.to_le_bytes()).collect();
    for v in params.iter().flat_map(|p| p.data.to_f32().into_owned()) {
        if version == 3 {
            bytes.extend(v.to_le_bytes());
        } else {
            bytes.extend(((v.to_bits() >> 16) as u16).to_le_bytes());
        }
    }
    std::fs::write(path, bytes).unwrap();
}

/// Params drawn from `seed`, named as the program names them.
fn params(t: &Trainer, seed: u64) -> Vec<Saved> {
    let env = t.start_env::<f32>(RunOptions::new(0, seed)).unwrap();
    t.checkpoint(env, 0).unwrap().params
}

#[test]
fn llmc_model_files_load_in_f32_and_bf16() {
    let dir = temp_dir("llmc");
    let t = trainer(&dir, false);
    let want = params(&t, 1);
    let path = dir.join("model.bin");
    write_llmc(&path, 3, DIMS, &want);
    assert_eq!(t.load_from(&path).unwrap(), want);

    // bf16 values load as they are in the file, bit for bit.
    write_llmc(&path, 5, DIMS, &want);
    let mut bf16 = want.clone();
    for p in &mut bf16 {
        let bits = p
            .data
            .to_f32()
            .iter()
            .map(|v| (v.to_bits() >> 16) as u16)
            .collect();
        p.data = SavedData::Bf16(bits);
    }
    assert_eq!(t.load_from(&path).unwrap(), bf16);
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn bad_model_files_are_rejected() {
    let dir = temp_dir("bad");
    let t = trainer(&dir, false);
    let p = params(&t, 0);
    let path = dir.join("model.bin");
    let err = |version, dims| {
        write_llmc(&path, version, dims, &p);
        t.load_from(&path).unwrap_err()
    };

    let e = err(4, DIMS);
    assert!(
        e.ends_with("llm.c model file version 4, frugl reads versions 3 (f32) and 5 (bf16)"),
        "{e}"
    );
    let e = err(3, [16, 30, 1, 4, 8, 32]);
    assert!(
        e.ends_with(
            "llm.c's `wte` is f32[32,8] for maxT 16, L 1, C 8 and Vp 32, \
             the program's param `wte` is f32[32,16]"
        ),
        "{e}"
    );
    let e = err(3, [16, 30, 2, 4, 16, 32]);
    assert!(e.contains("llm.c's `ln1w` is f32[2,16]"), "{e}");

    write_llmc(&path, 3, DIMS, &p);
    let mut bytes = std::fs::read(&path).unwrap();
    bytes.pop();
    std::fs::write(&path, &bytes).unwrap();
    let e = t.load_from(&path).unwrap_err();
    assert!(e.ends_with("but the file has 17343 bytes"), "{e}");
    bytes.extend([0; 2]);
    std::fs::write(&path, &bytes).unwrap();
    let e = t.load_from(&path).unwrap_err();
    assert!(e.ends_with("but the file has 17345 bytes"), "{e}");

    for bytes in [&b"GPT-2 weights"[..], b"fr"] {
        std::fs::write(&path, bytes).unwrap();
        let e = t.load_from(&path).unwrap_err();
        assert!(
            e.ends_with("not a frugl checkpoint, an llm.c GPT-2 model file or a safetensors file"),
            "{e}"
        );
    }
    std::fs::write(&path, b"FRUGLP01\0\0\0\0\0\0\0\0").unwrap();
    let e = t.load_from(&path).unwrap_err();
    assert!(e.contains("saved by a generated C program"), "{e}");
    let e = Checkpoint::read(&path).unwrap_err();
    assert!(e.contains("saved by a generated C program"), "{e}");

    write_llmc(&path, 3, DIMS, &p);
    let text = trainer(&dir, true);
    let e = text.load_from(&path).unwrap_err();
    assert!(
        e.contains("the data is text of 30 distinct characters"),
        "{e}"
    );

    // A run that resumes a checkpoint needs every param.
    let env = t.start_env::<f32>(RunOptions::new(0, 0)).unwrap();
    let mut ck = t.checkpoint(env, 1).unwrap();
    ck.params.remove(1);
    let o = RunOptions {
        resume: Some(ck),
        ..RunOptions::new(2, 0)
    };
    let e = t.run::<f32>(o, |_| {}).err().unwrap();
    assert_eq!(e, "the checkpoint has no param `wpe`");
    std::fs::remove_dir_all(&dir).unwrap();
}

/// A run from loaded params starts with them and fresh optimizer state, in
/// the interpreter and in C, and both backends train the same.
#[test]
fn runs_start_from_loaded_params() {
    let dir = temp_dir("run");
    let t = trainer(&dir, false);
    let trained = t.run::<f32>(RunOptions::new(30, 5), |_| {}).unwrap();
    let ck = t.checkpoint(trained.env.clone(), 30).unwrap();
    let path = dir.join("ck.bin");
    ck.write(&path).unwrap();
    let params = t.load_from(&path).unwrap();
    assert_eq!(params, ck.params);

    let tokens = pattern(100);
    let fixed = batch(&tokens.into(), 8, &[0, 9, 20, 41]);
    let o = RunOptions {
        from: Some(params.clone()),
        batch: Some(&fixed),
        ..RunOptions::new(10, 2)
    };
    let env = t.start_env::<f32>(o.clone()).unwrap();
    assert_eq!(env.params, trained.env.params);
    assert!(env.states.iter().all(|s| s.data.iter().all(|&v| v == 0.0)));
    let (loss, logits) = t.forward(&env, &fixed).unwrap();
    assert_eq!(logits.len(), 4 * 8 * 32);

    let interp = t.run::<f32>(o.clone(), |_| {}).unwrap();
    assert_eq!(interp.losses[0], loss);
    // Every step on the same batch lowers its loss.
    let falls = interp.losses.windows(2).all(|w| w[1] < w[0]);
    assert!(falls, "{:?}", interp.losses);

    if !have_cc() {
        eprintln!("C part skipped, no `cc` found");
        return;
    }
    let opts = COptions {
        portable_gemm: true,
        ..COptions::default()
    };
    let c = t.build_c(&opts).unwrap();
    assert_eq!(t.forward_c(&c, &env, &fixed).unwrap(), (loss, logits));
    let native = t.run_c(&c, o.clone(), |_| {}).unwrap();
    assert_eq!(native.losses, interp.losses);
    assert_eq!(native.env.params, interp.env.params);
    assert_eq!(native.env.states, interp.env.states);
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn safetensors_files_round_trip_bit_exact() {
    let dir = temp_dir("st");
    let t = trainer(&dir, false);
    let want = params(&t, 1);
    let path = dir.join("model.safetensors");
    t.write_safetensors(&want, &path, false).unwrap();
    assert_eq!(t.load_from(&path).unwrap(), want);
    let st = SafeTensors::open(&path).unwrap();
    assert_eq!(st.metadata, [("format".into(), "pt".into())]);
    let e = Checkpoint::read(&path).unwrap_err();
    assert!(
        e.contains("safetensors file has params but no optimizer state"),
        "{e}"
    );

    // A model trained on text keeps its characters.
    let text = trainer(&dir, true);
    let p = params(&text, 2);
    text.write_safetensors(&p, &path, false).unwrap();
    assert_eq!(text.load_from(&path).unwrap(), p);
    let e = t.load_from(&path).unwrap_err();
    assert!(
        e.contains("trained on text of 30 distinct characters, the data is token files"),
        "{e}"
    );

    let e = t.write_safetensors(&want[1..], &path, false).unwrap_err();
    assert_eq!(e, "the checkpoint has no param `wte`");
    std::fs::remove_dir_all(&dir).unwrap();
}

/// A program that is not GPT-2 but has a tensor of its name reads the file
/// that it wrote.
#[test]
fn a_model_of_another_kind_may_name_a_tensor_wte_weight() {
    let dir = temp_dir("wte");
    write_tokens(&dir.join("t.bin"), &pattern(100));
    let src = r#"
const V = 32; const C = 4; const B = 2; const T = 4;
model M {
  param wte: f32[V, C] = normal(0.02) from "wte.weight";
  param out: f32[V, C] = normal(0.02) from "out.weight";
}
fn forward(m: M, idx: i32[B, T]) -> f32[B, T, V] { return m.wte[idx] @ m.out.T; }
optimizer SGD(lr: f32) { step(p, g, t) { p = p - lr * g; } }
train t {
  model M;
  data train = tokens("t.bin", B, T);
  loss mean(cross_entropy(forward(model, batch.idx), batch.tgt));
  optimizer SGD(lr = 0.1);
  steps 2;
}
"#;
    let t = Trainer::new(&frugl_front::compile(src).unwrap(), &dir, None).unwrap();
    let want = params(&t, 1);
    let path = dir.join("model.safetensors");
    t.write_safetensors(&want, &path, false).unwrap();
    assert_eq!(t.load_from(&path).unwrap(), want);
    std::fs::remove_dir_all(&dir).unwrap();
}

/// GPT-2 that names its embedding reads a GPT-2 file and the file that it
/// wrote with its own names.
#[test]
fn a_gpt2_program_that_names_wte_weight_reads_both_files() {
    let dir = temp_dir("hf-named");
    let param = TINY.lines().find(|l| l.contains("param wte:")).unwrap();
    let (before, _) = param.split_once(';').unwrap();
    let src = TINY.replace(before, &format!("{before} from \"wte.weight\""));
    let t = trainer_of(&src, &dir, false);
    let want = params(&t, 3);
    let path = dir.join("model.safetensors");
    write_hf(&path, &hf_tensors(&want));
    let got = t.load_from(&path).unwrap();
    assert_eq!(got[1..], want[1..]);
    t.write_safetensors(&want, &path, false).unwrap();
    assert_eq!(t.load_from(&path).unwrap(), want);
    std::fs::remove_dir_all(&dir).unwrap();
}

/// The tensors of a Hugging Face GPT-2 model with the params `p` of the
/// small program, written out by hand: per-layer tensors under `h.<l>.`,
/// linear weights transposed to `[in, out]` and `wte` without its padded
/// rows.
fn hf_tensors(p: &[Saved]) -> Vec<(String, Vec<usize>, Vec<f32>)> {
    let names = [
        "wte.weight",
        "wpe.weight",
        "ln_1.weight",
        "ln_1.bias",
        "attn.c_attn.weight",
        "attn.c_attn.bias",
        "attn.c_proj.weight",
        "attn.c_proj.bias",
        "ln_2.weight",
        "ln_2.bias",
        "mlp.c_fc.weight",
        "mlp.c_fc.bias",
        "mlp.c_proj.weight",
        "mlp.c_proj.bias",
        "ln_f.weight",
        "ln_f.bias",
    ];
    let mut out = vec![(
        names[0].to_string(),
        vec![30, 16],
        p[0].data.to_f32()[..30 * 16].to_vec(),
    )];
    out.push((
        names[1].into(),
        p[1].shape.clone(),
        p[1].data.to_f32().to_vec(),
    ));
    for (k, s) in p.iter().enumerate().take(14).skip(2) {
        // One layer: the param without its leading [1].
        let (name, data) = (format!("h.0.{}", names[k]), s.data.to_f32().to_vec());
        match s.shape[1..] {
            [o, i] => {
                let t = (0..i).flat_map(|a| (0..o).map(move |b| (a, b)));
                out.push((name, vec![i, o], t.map(|(a, b)| data[b * i + a]).collect()));
            }
            _ => out.push((name, s.shape[1..].to_vec(), data)),
        }
    }
    for k in 14..16 {
        out.push((
            names[k].into(),
            p[k].shape.clone(),
            p[k].data.to_f32().to_vec(),
        ));
    }
    out
}

fn write_hf(path: &Path, tensors: &[(String, Vec<usize>, Vec<f32>)]) {
    let outs: Vec<Out> = tensors
        .iter()
        .map(|(name, shape, data)| Out {
            name: name.clone(),
            shape: shape.clone(),
            data: Box::new(|| Ok(Cow::Borrowed(data))),
        })
        .collect();
    let mut f = std::fs::File::create(path).unwrap();
    safetensors::write(&mut f, &[("format", "pt")], &outs).unwrap();
}

#[test]
fn hugging_face_gpt2_files_map_onto_the_params() {
    let dir = temp_dir("hf");
    let t = trainer(&dir, false);
    let mut want = params(&t, 3);
    // The padded rows of `wte` load as zeros.
    let mut wte = want[0].data.to_f32().into_owned();
    wte[30 * 16..].fill(0.0);
    want[0].data = SavedData::F32(wte);
    let hf = hf_tensors(&want);
    let path = dir.join("model.safetensors");
    write_hf(&path, &hf);
    assert_eq!(t.load_from(&path).unwrap(), want);

    // Saved from GPT2LMHeadModel: `transformer.`, the tied head, the
    // attention mask buffers.
    let mut lm = hf.clone();
    for x in &mut lm {
        x.0 = format!("transformer.{}", x.0);
    }
    // In the order of the header, the head comes first.
    lm.insert(
        0,
        ("lm_head.weight".into(), hf[0].1.clone(), hf[0].2.clone()),
    );
    lm.push((
        "transformer.h.0.attn.bias".into(),
        vec![1, 1, 16, 16],
        vec![1.0; 256],
    ));
    write_hf(&path, &lm);
    assert_eq!(t.load_from(&path).unwrap(), want);

    // Export writes the same tensors and they load back.
    t.write_safetensors(&want, &path, true).unwrap();
    let mut st = SafeTensors::open(&path).unwrap();
    assert_eq!(st.metadata, [("format".into(), "pt".into())]);
    let mut got = Vec::new();
    for info in st.tensors.clone() {
        let data = st.read(&info).unwrap();
        got.push((info.name, info.shape, data));
    }
    assert_eq!(got, hf);
    assert_eq!(t.load_from(&path).unwrap(), want);

    let err = |tensors: &[(String, Vec<usize>, Vec<f32>)]| {
        write_hf(&path, tensors);
        t.load_from(&path).unwrap_err()
    };
    let mut extra = hf.clone();
    extra.push(("h.1.ln_1.weight".into(), vec![16], vec![0.0; 16]));
    let e = err(&extra);
    assert!(
        e.ends_with("`h.1.ln_1.weight` is not a tensor of a GPT-2 model with L 1"),
        "{e}"
    );
    let mut missing = hf.clone();
    missing.retain(|x| x.0 != "h.0.mlp.c_fc.bias");
    let e = err(&missing);
    assert!(e.ends_with("the file has no `h.0.mlp.c_fc.bias`"), "{e}");
    let mut untransposed = hf.clone();
    untransposed[4].1.reverse();
    let e = err(&untransposed);
    assert!(
        e.ends_with("`h.0.attn.c_attn.weight` is [48, 16] in the file, GPT-2 with L 1 and C 16 needs [16, 48]"),
        "{e}"
    );
    let mut vocab = hf.clone();
    vocab[0] = (
        "wte.weight".into(),
        vec![32, 16],
        want[0].data.to_f32().to_vec(),
    );
    let e = err(&vocab);
    assert!(
        e.ends_with("needs [30, 16] for a vocabulary of 30, the classes of the loss"),
        "{e}"
    );
    let mut untied = hf.clone();
    let mut head = hf[0].2.clone();
    head[0] += 1.0;
    untied.push(("lm_head.weight".into(), hf[0].1.clone(), head));
    let e = err(&untied);
    assert!(
        e.ends_with("`lm_head.weight` is not `wte.weight` and frugl's GPT-2 ties the two"),
        "{e}"
    );

    write_hf(&path, &hf);
    let text = trainer(&dir, true);
    let e = text.load_from(&path).unwrap_err();
    assert!(
        e.contains("the data is text of 30 distinct characters"),
        "{e}"
    );
    let e = text
        .write_safetensors(&params(&text, 0), &path, true)
        .unwrap_err();
    assert_eq!(
        e,
        "a Hugging Face GPT-2 model reads GPT-2 tokens, the data is text"
    );
    std::fs::remove_dir_all(&dir).unwrap();
}

/// A tensor of a model file: its name, shape and values.
type HfTensor = (String, Vec<usize>, Vec<f32>);

/// A model whose params name their tensors in a model file with `from`:
/// one name, one name per layer and a param without a name.
const NAMED: &str = r#"
const V = 30;  const C = 4;  const L = 2;  const B = 2;  const T = 4;
model M {
  param emb: f32[V, C]    = normal(0.1) from "tok.weight";
  param w:   f32[L, C, C] = normal(0.1) from "layers.{}.w";
  param out: f32[V, C]    = normal(0.1);
}
fn forward(m: M, idx: i32[B, T]) -> f32[B, T, V] {
  var h = m.emb[idx];
  for l in 0..L { h = h + tanh(h @ m.w[l].T); }
  return h @ m.out.T;
}
optimizer SGD(lr: f32) { step(p, g, t) { p = p - lr * g; } }
train named {
  model     M;
  data      train = tokens("train.bin", B, T);
  loss      mean(cross_entropy(forward(model, batch.idx), batch.tgt));
  optimizer SGD(lr = 0.1);
  steps     2;
}
"#;

#[test]
fn params_load_from_the_tensors_they_name() {
    let dir = temp_dir("named");
    write_tokens(&dir.join("train.bin"), &pattern(100));
    let m = frugl_front::compile(NAMED)
        .unwrap_or_else(|e| panic!("{}", frugl_front::render_all(&e, "named.frugl", NAMED)));
    let t = Trainer::new(&m, &dir, None).unwrap();
    let want = params(&t, 4);
    let [emb, w, out] = &want[..] else {
        panic!("three params")
    };
    let file = vec![
        (
            "layers.1.w".to_string(),
            vec![4, 4],
            w.data.to_f32()[16..].to_vec(),
        ),
        ("tok.weight".into(), vec![30, 4], emb.data.to_f32().to_vec()),
        ("out".into(), vec![30, 4], out.data.to_f32().to_vec()),
        (
            "layers.0.w".into(),
            vec![4, 4],
            w.data.to_f32()[..16].to_vec(),
        ),
    ];
    let path = dir.join("model.safetensors");
    write_hf(&path, &file);
    assert_eq!(t.load_from(&path).unwrap(), want);

    // Export writes the same names, one tensor per layer.
    let again = dir.join("again.safetensors");
    t.write_safetensors(&want, &again, false).unwrap();
    let st = SafeTensors::open(&again).unwrap();
    let names: Vec<&str> = st.tensors.iter().map(|t| t.name.as_str()).collect();
    assert_eq!(names, ["tok.weight", "layers.0.w", "layers.1.w", "out"]);
    assert_eq!(st.get("layers.1.w").unwrap().shape, [4, 4]);
    assert_eq!(t.load_from(&again).unwrap(), want);

    let bad = |edit: &dyn Fn(&mut Vec<HfTensor>), err: &str| {
        let mut f = file.clone();
        edit(&mut f);
        write_hf(&path, &f);
        let e = t.load_from(&path).unwrap_err();
        assert!(e.ends_with(err), "{e}");
    };
    bad(
        &|f| drop(f.remove(0)),
        "the file has no `layers.1.w`, which param `w` names",
    );
    bad(
        &|f| f[1].1 = vec![4, 30],
        "`tok.weight` is [4, 30] in the file, param `emb` needs [30, 4]",
    );
    bad(
        &|f| f.push(("layers.2.w".into(), vec![1], vec![0.0])),
        "no param of the program names the file's `layers.2.w`",
    );
    // A copy of a tensor that a param reads is let through, as the LM head
    // that Qwen3-0.6B keeps next to the embedding it is tied to. A tensor
    // of the same shape with other values is not.
    let head = |d: Vec<f32>| ("lm_head.weight".to_string(), vec![30, 4], d);
    let mut copy = file.clone();
    copy.push(head(emb.data.to_f32().to_vec()));
    write_hf(&path, &copy);
    assert_eq!(t.load_from(&path).unwrap(), want);
    bad(
        &|f| {
            let mut d = emb.data.to_f32().to_vec();
            d[7] += 1.0;
            f.push(head(d));
        },
        "no param of the program names the file's `lm_head.weight`",
    );
    std::fs::remove_dir_all(&dir).unwrap();
}

/// A param that the file does not hold starts from its init, drawn with
/// the seed of the run, and the others from the file.
#[test]
fn params_missing_from_the_file_start_from_their_init() {
    let dir = temp_dir("missing");
    write_tokens(&dir.join("train.bin"), &pattern(100));
    let m = frugl_front::compile(NAMED).unwrap();
    let t = Trainer::new(&m, &dir, None).unwrap();
    let want = params(&t, 4);
    let [emb, w, _] = &want[..] else {
        panic!("three params")
    };
    let file = vec![
        (
            "tok.weight".to_string(),
            vec![30, 4],
            emb.data.to_f32().to_vec(),
        ),
        (
            "layers.0.w".into(),
            vec![4, 4],
            w.data.to_f32()[..16].to_vec(),
        ),
        (
            "layers.1.w".into(),
            vec![4, 4],
            w.data.to_f32()[16..].to_vec(),
        ),
    ];
    let path = dir.join("model.safetensors");
    write_hf(&path, &file);
    let loaded = t.load_from(&path).unwrap();
    assert_eq!(loaded, want[..2]);
    assert_eq!(t.missing_params(&t.open_from(&path).unwrap()), ["out"]);
    assert!(t.missing_params(&want.clone().into()).is_empty());

    let start = |seed| {
        let o = RunOptions {
            from: Some(loaded.clone()),
            ..RunOptions::new(1, seed)
        };
        t.checkpoint(t.start_env::<f32>(o).unwrap(), 0)
            .unwrap()
            .params
    };
    let (a, b, c) = (start(1), start(1), start(2));
    assert_eq!(a, b);
    assert_eq!(a[..2], want[..2]);
    assert_ne!(a[2].data, c[2].data);
    // `out` is normal(0.1).
    let n = a[2].data.len() as f32;
    let std = (a[2].data.to_f32().iter().map(|x| x * x).sum::<f32>() / n).sqrt();
    assert!((0.08..0.12).contains(&std), "{std}");

    // The C backend starts from the same values.
    if have_cc() {
        let c = t
            .build_c(&COptions {
                portable_gemm: true,
                ..COptions::default()
            })
            .unwrap();
        let o = RunOptions {
            from: Some(loaded.clone()),
            ..RunOptions::new(1, 1)
        };
        let interp = t.run::<f32>(o.clone(), |_| {}).unwrap();
        let native = t.run_c(&c, o, |_| {}).unwrap();
        assert_eq!(native.losses, interp.losses);
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn split_weights_load_from_their_index() {
    let dir = temp_dir("index");
    write_tokens(&dir.join("train.bin"), &pattern(100));
    let m = frugl_front::compile(NAMED)
        .unwrap_or_else(|e| panic!("{}", frugl_front::render_all(&e, "named.frugl", NAMED)));
    let t = Trainer::new(&m, &dir, None).unwrap();
    let want = params(&t, 5);
    let [emb, w, out] = &want[..] else {
        panic!("three params")
    };
    let file = vec![
        (
            "tok.weight".to_string(),
            vec![30, 4],
            emb.data.to_f32().to_vec(),
        ),
        (
            "layers.1.w".into(),
            vec![4, 4],
            w.data.to_f32()[16..].to_vec(),
        ),
        (
            "layers.0.w".into(),
            vec![4, 4],
            w.data.to_f32()[..16].to_vec(),
        ),
        ("out".into(), vec![30, 4], out.data.to_f32().to_vec()),
    ];
    let one = dir.join("model.safetensors");
    write_hf(&one, &file);
    write_hf(&dir.join("model-1.safetensors"), &file[..2]);
    write_hf(&dir.join("model-2.safetensors"), &file[2..]);
    let index = dir.join("model.safetensors.index.json");
    let write_index = |map: &str| {
        let text = format!(
            "{{\n  \"metadata\": {{\"total_size\": 1088}},\n  \"weight_map\": {{{map}}}\n}}\n"
        );
        std::fs::write(&index, text).unwrap();
    };
    let map = r#""layers.0.w": "model-2.safetensors", "layers.1.w": "model-1.safetensors",
                 "out": "model-2.safetensors", "tok.weight": "model-1.safetensors""#;
    write_index(map);
    let bits = |p: &[Saved]| -> Vec<Vec<u32>> {
        p.iter()
            .map(|s| s.data.to_f32().iter().map(|v| v.to_bits()).collect())
            .collect()
    };
    let split = t.load_from(&index).unwrap();
    assert_eq!(split, t.load_from(&one).unwrap());
    assert_eq!(bits(&split), bits(&want));

    let mut st = SafeTensors::open_index(&index).unwrap();
    let names: Vec<&str> = st.tensors.iter().map(|t| t.name.as_str()).collect();
    assert_eq!(names, ["layers.0.w", "layers.1.w", "out", "tok.weight"]);
    assert_eq!(st.metadata, [("format".into(), "pt".into())]);
    let x = st.get("layers.1.w").unwrap().clone();
    assert_eq!(st.read(&x).unwrap(), w.data.to_f32()[16..]);
    let e = Checkpoint::read(&index).unwrap_err();
    assert!(
        e.contains("safetensors index names params but no optimizer state"),
        "{e}"
    );

    let bad = |map: &str, err: &str| {
        write_index(map);
        let e = t.load_from(&index).unwrap_err();
        assert!(e.ends_with(err), "{e}");
    };
    let missing = std::fs::metadata(index.with_file_name("model-3.safetensors")).unwrap_err();
    bad(
        &map.replace("\"out\": \"model-2", "\"out\": \"model-3"),
        &format!("model-3.safetensors: {}", frugl_train::io_message(&missing)),
    );
    bad(
        &map.replace("\"out\": \"model-2", "\"out\": \"model-1"),
        "model-1.safetensors has no `out`, which the index puts there",
    );
    bad(
        &map.replace(r#""out": "model-2.safetensors","#, ""),
        "model-2.safetensors holds `out`, which the index does not list",
    );
    // An old file may hold a tensor that is in another file now.
    write_hf(
        &dir.join("model-1.safetensors"),
        &[&file[..2], &file[3..]].concat(),
    );
    bad(
        map,
        "model-1.safetensors holds `out`, which the index does not list",
    );
    write_hf(&dir.join("model-1.safetensors"), &file[..2]);
    bad(
        &map.replace(r#""model-1.safetensors""#, "1"),
        "bad safetensors index: the file of `layers.1.w` is not a string",
    );
    for (text, err) in [
        (
            "{\"weight_map\": ",
            "bad safetensors index: bad JSON at byte 15",
        ),
        (
            "{\"metadata\": {}}",
            "bad safetensors index: no `weight_map` object",
        ),
    ] {
        std::fs::write(&index, text).unwrap();
        let e = t.load_from(&index).unwrap_err();
        assert!(e.contains(err), "{e}");
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

/// A model with rank-2 LoRA on the weights `w` of its layers, which also
/// have a bias. The scale of the update is 4 / 2. The model's own params
/// are frozen, so they are stored in bf16 and read through a cast.
const LORA: &str = r#"
const V = 30;  const C = 4;  const L = 2;  const B = 2;  const T = 4;  const R = 2;
model M {
  param emb:  f32[V, C]    = normal(0.5) from "tok.weight";
  param w:    f32[L, C, C] = normal(0.5) from "layers.{}.w";
  param bias: f32[L, C]    = normal(0.5) from "layers.{}.b";
  param out:  f32[V, C]    = normal(0.5) from "head.weight";
  param a:    f32[L, R, C] = normal(0.5);
  param b:    f32[L, C, R] = normal(0.5);
}
fn forward(m: M, idx: i32[B, T]) -> f32[B, T, V] {
  var h = m.emb[idx];
  for l in 0..L {
    h = h + tanh(h @ m.w[l].T + m.bias[l] + (h @ m.a[l].T * 4.0) @ m.b[l].T / 2.0);
  }
  return h @ m.out.T;
}
optimizer SGD(lr: f32) { step(p, g, t) { p = p - lr * g; } }
train lora {
  model     M;
  data      train = tokens("train.bin", B, T);
  loss      mean(cross_entropy(forward(model, batch.idx), batch.tgt));
  optimizer SGD(lr = 0.1);
  freeze    emb, w, bias, out;
  steps     2;
}
"#;

/// `src` with each `(from, to)` of `edits` made, compiled for token files
/// in `dir`.
fn edited(dir: &Path, src: &str, edits: &[(&str, &str)]) -> Result<Trainer, String> {
    let mut src = src.to_string();
    for (from, to) in edits {
        assert!(src.contains(from), "the program no longer has `{from}`");
        src = src.replacen(from, to, 1);
    }
    let m = frugl_front::compile(&src)
        .unwrap_or_else(|e| panic!("{}", frugl_front::render_all(&e, "lora.frugl", &src)));
    Trainer::new(&m, dir, None)
}

#[test]
fn merged_lora_loads_as_the_model_without_it() {
    let dir = temp_dir("merge");
    write_tokens(&dir.join("train.bin"), &pattern(100));
    let t = edited(&dir, LORA, &[]).unwrap();
    let p = params(&t, 2);
    let path = dir.join("merged.safetensors");
    let lines = t.write_merged(&p, &path, false).unwrap();
    assert_eq!(lines, ["`a` and `b` into `w`, scale 2, 2 updates"]);
    let st = SafeTensors::open(&path).unwrap();
    let names: Vec<&str> = st.tensors.iter().map(|t| t.name.as_str()).collect();
    assert_eq!(
        names,
        [
            "tok.weight",
            "layers.0.w",
            "layers.1.w",
            "layers.0.b",
            "layers.1.b",
            "head.weight"
        ]
    );

    // In bf16 the file has the same values, rounded.
    let small = dir.join("small.safetensors");
    t.write_merged(&p, &small, true).unwrap();
    let values = |path: &Path| -> Vec<Vec<f32>> {
        let mut st = SafeTensors::open(path).unwrap();
        let tensors = st.tensors.clone();
        tensors.iter().map(|t| st.read(t).unwrap()).collect()
    };
    let round = |v: &f32| safetensors::bf16_to_f32(frugl_interp::to_bf16(*v));
    let rounded: Vec<Vec<f32>> = (values(&path).iter())
        .map(|t| t.iter().map(round).collect())
        .collect();
    assert_eq!(values(&small), rounded);
    assert_eq!(SafeTensors::open(&small).unwrap().tensors[0].dtype, "BF16");

    // Constants on either side of the update make its scale.
    let update = "(h @ m.a[l].T * 4.0) @ m.b[l].T / 2.0";
    let other = "4.0 * ((h @ m.a[l].T) @ m.b[l].T) / 2.0";
    let same = dir.join("same.safetensors");
    let t2 = edited(&dir, LORA, &[(update, other)]).unwrap();
    t2.write_merged(&p, &same, false).unwrap();
    assert_eq!(values(&same), values(&path));

    // One tensor for all layers holds what the two hold.
    let stacked = dir.join("stacked.safetensors");
    let one = edited(&dir, LORA, &[(" from \"layers.{}.w\"", "")]).unwrap();
    one.write_merged(&p, &stacked, false).unwrap();
    let (each, all) = (values(&path), values(&stacked));
    assert_eq!(all[1], each[1..3].concat());

    // The model without LoRA, from the merged file, computes the logits
    // of the model with it.
    let base = edited(
        &dir,
        LORA,
        &[
            (" + (h @ m.a[l].T * 4.0) @ m.b[l].T / 2.0", ""),
            ("  param a:    f32[L, R, C] = normal(0.5);\n", ""),
            ("  param b:    f32[L, C, R] = normal(0.5);\n", ""),
            ("  freeze    emb, w, bias, out;\n", ""),
        ],
    )
    .unwrap();
    let merged = base.load_from(&path).unwrap();
    let tokens = [3.0, 1.0, 4.0, 1.0, 5.0, 9.0, 2.0, 6.0, 5.0];
    let batch = Batch {
        idx: tokens[..8].to_vec(),
        tgt: tokens[1..].to_vec(),
        mask: None,
        adv: None,
    };
    let logits = |t: &Trainer, p: Vec<Saved>| {
        let start = RunOptions {
            from: Some(p),
            ..RunOptions::new(0, 0)
        };
        t.forward(&t.start_env::<f64>(start).unwrap(), &batch)
            .unwrap()
            .1
    };
    let (want, got) = (logits(&t, p.clone()), logits(&base, merged));
    let diff = want.iter().zip(&got).map(|(a, b)| (a - b).abs());
    let diff = largest(diff);
    assert!(diff > 0.0 && diff < 1e-5, "{diff}");

    // The weights without the updates give other logits.
    let plain = p.iter().filter(|s| s.name != "a" && s.name != "b");
    let plain = logits(&base, plain.cloned().collect());
    let diff = want.iter().zip(&plain).map(|(a, b)| (a - b).abs());
    assert!(largest(diff) > 1e-2);
    std::fs::remove_dir_all(&dir).unwrap();
}

/// Tiny configs of the families that `frugl new` writes: Llama with
/// grouped-query attention, Qwen2 with biases and an LM head, Qwen3 with
/// heads wider than the hidden size over the heads, and Gemma 3.
const NEW_CONFIGS: [&str; 4] = [
    r#"{"architectures": ["LlamaForCausalLM"], "hidden_size": 16, "intermediate_size": 24,
        "num_attention_heads": 4, "num_key_value_heads": 2, "num_hidden_layers": 2,
        "rms_norm_eps": 1e-05, "tie_word_embeddings": true, "vocab_size": 30}"#,
    r#"{"architectures": ["Qwen2ForCausalLM"], "hidden_size": 16, "intermediate_size": 24,
        "num_attention_heads": 4, "num_key_value_heads": 2, "num_hidden_layers": 2,
        "rms_norm_eps": 1e-06, "tie_word_embeddings": false, "vocab_size": 30}"#,
    r#"{"architectures": ["Qwen3ForCausalLM"], "head_dim": 8, "hidden_size": 16,
        "intermediate_size": 24, "num_attention_heads": 4, "num_key_value_heads": 2,
        "num_hidden_layers": 2, "rms_norm_eps": 1e-06, "tie_word_embeddings": true,
        "vocab_size": 30}"#,
    r#"{"architectures": ["Gemma3ForCausalLM"], "head_dim": 8, "hidden_size": 16,
        "intermediate_size": 24, "num_attention_heads": 4, "num_key_value_heads": 1,
        "num_hidden_layers": 2, "layer_types": ["sliding_attention", "full_attention"],
        "sliding_window": 8, "vocab_size": 30}"#,
];

#[test]
fn merged_lora_of_new_gives_the_logits_of_the_lora_program() {
    let dir = temp_dir("newlora");
    write_tokens(&dir.join("train.bin"), &pattern(100));
    write_tokens(&dir.join("val.bin"), &pattern(100));
    let path = dir.join("merged.safetensors");
    let tokens = [3.0, 1.0, 4.0, 1.0, 5.0, 9.0, 2.0, 6.0, 5.0];
    let batch = Batch {
        idx: tokens[..8].to_vec(),
        tgt: tokens[1..].to_vec(),
        mask: None,
        adv: None,
    };
    let logits = |t: &Trainer, p: Vec<Saved>| {
        let start = RunOptions {
            from: Some(p),
            ..RunOptions::new(0, 0)
        };
        t.forward(&t.start_env::<f64>(start).unwrap(), &batch)
            .unwrap()
            .1
    };
    let max_diff = |a: &[f64], b: &[f64]| {
        let diff = a.iter().zip(b).map(|(a, b)| (a - b).abs());
        largest(diff)
    };
    for config in NEW_CONFIGS {
        let new = |lora: Option<Lora>| {
            let o = NewOptions {
                batch: 2,
                context: 4,
                file: "model.frugl".into(),
                sharded: false,
                lora,
                tune: frugl_train::Tune::Text,
            };
            let src = hf_program(config.as_bytes(), &o).unwrap();
            // Larger weights than a model's, and b not zero, so that each
            // update moves the logits.
            let src = src.replace("normal(0.02)", "normal(0.5)");
            let src = (src.lines())
                .map(|l| match l.contains("_lora_b:") {
                    true => l.replace("zeros", "normal(0.5)"),
                    false => l.to_string(),
                })
                .collect::<Vec<_>>()
                .join("\n");
            edited(&dir, &src, &[]).unwrap()
        };
        let lora = Lora {
            rank: 2,
            alpha: 6.0,
            targets: Lora::targets("all").unwrap(),
            weights: Default::default(),
        };
        let (t, base) = (new(Some(lora)), new(None));
        let p = params(&t, 1);
        let lines = t.write_merged(&p, &path, false).unwrap();
        let want: Vec<String> = ["q", "k", "v", "o", "gate", "up", "down"]
            .iter()
            .map(|w| format!("`{w}_lora_a` and `{w}_lora_b` into `{w}_w`, scale 3, 2 updates"))
            .collect();
        assert_eq!(lines, want, "{config}");

        // The model without LoRA, from the merged file, computes the
        // logits of the model with it, and the weights without the
        // updates give other logits.
        let want = logits(&t, p.clone());
        let merged = logits(&base, base.load_from(&path).unwrap());
        let plain = p.iter().filter(|s| !s.name.contains("_lora_"));
        let plain = logits(&base, plain.cloned().collect());
        let (diff, moved) = (max_diff(&want, &merged), max_diff(&want, &plain));
        assert!(
            diff > 0.0 && diff < 1e-5 * moved,
            "{config}: {diff} {moved}"
        );
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

/// A small Llama with a LoRA on q4 weights that starts at an update of about a
/// twentieth of a step, next to the config and tokenizer in `dir`.
fn lora_on_q4(dir: &Path) -> Trainer {
    write_tokens(&dir.join("train.bin"), &pattern(100));
    write_tokens(&dir.join("val.bin"), &pattern(100));
    let config = r#"{"architectures": ["LlamaForCausalLM"], "hidden_size": 256,
        "intermediate_size": 512, "num_attention_heads": 4, "num_key_value_heads": 2,
        "num_hidden_layers": 2, "rms_norm_eps": 1e-05, "tie_word_embeddings": true,
        "vocab_size": 30}"#;
    std::fs::write(dir.join("config.json"), config).unwrap();
    let tokenizer = r#"{
        "added_tokens": [{"id": 1, "content": "<|endoftext|>", "special": true}],
        "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": false, "use_regex": true},
        "model": {"type": "BPE", "vocab": {"a": 0}, "merges": []}}"#;
    std::fs::write(dir.join("tokenizer.json"), tokenizer).unwrap();
    let o = NewOptions {
        batch: 2,
        context: 4,
        file: "model.frugl".into(),
        sharded: false,
        lora: Some(Lora {
            rank: 4,
            alpha: 8.0,
            targets: Lora::targets("all").unwrap(),
            weights: Some(Weights::Q4),
        }),
        tune: frugl_train::Tune::Text,
    };
    let src = hf_program(config.as_bytes(), &o).unwrap();
    // An update of about a twentieth of a step.
    let src = (src.lines())
        .map(|l| match l.contains("_lora_b:") {
            true => l.replace("zeros", "normal(0.002)"),
            false => l.to_string(),
        })
        .collect::<Vec<_>>()
        .join("\n");
    edited(dir, &src, &[]).unwrap()
}

/// The bytes of a GGUF file in f16 and of a small one, with LoRA merged, are
/// those that frugl wrote when it still held the whole model in memory. The
/// params come from memory and from a file.
#[test]
fn a_gguf_file_keeps_its_bytes() {
    let dir = temp_dir("ggufbytes");
    let t = lora_on_q4(&dir);
    let mut p = params(&t, 1);
    // The same on every computer, unlike the logarithms of `normal`.
    let mut seed = 1u32;
    for s in &mut p {
        let size = if s.name.contains("_lora_b") {
            0.01
        } else {
            1.0
        };
        let value = |_| {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            size * ((seed >> 8) as f32 / (1 << 24) as f32 - 0.5)
        };
        s.data = (0..s.data.len()).map(value).collect();
    }
    let (saved, path) = (dir.join("saved.safetensors"), dir.join("model.gguf"));
    t.write_safetensors(&p, &saved, false).unwrap();
    let written = [Weights::F16, Weights::Q4].map(|weights| {
        let [memory, file] = [false, true].map(|file| {
            let mut from = match file {
                true => t.open_from(&saved).unwrap(),
                false => p.clone().into(),
            };
            t.write_gguf(&mut from, true, &dir, &path, weights, Weights::Q4)
                .unwrap();
            std::fs::read(&path).unwrap()
        });
        assert!(memory == file);
        // FNV-1a.
        let hash = |h: u64, &b: &u8| (h ^ u64::from(b)).wrapping_mul(0x100000001b3);
        (file.len(), file.iter().fold(0xcbf29ce484222325, hash))
    });
    assert_eq!(
        written,
        [
            (2382400, 1269507623075887658),
            (823136, 2160955570062289060)
        ]
    );
    std::fs::remove_dir_all(&dir).unwrap();
}

/// A small GGUF file keeps a LoRA that is a small part of a step of the q4
/// weights that it learned next to. What [`Trainer::gguf_params`] reads from
/// the file has every tensor and row in its place.
#[test]
fn a_small_gguf_file_keeps_what_lora_learned() {
    let dir = temp_dir("smallgguf");
    let t = lora_on_q4(&dir);
    let mut p = params(&t, 1);
    // As a file with only the LoRA leaves the others: not rounded to q4.
    for s in p
        .iter_mut()
        .filter(|s| s.name.ends_with("_w") && s.shape.len() == 3)
    {
        let values = s.data.to_f32();
        s.data = (0..values.len())
            .map(|i| values[i] * (1.0 + 0.3 * (i as f32).sin()))
            .collect();
    }
    let p = p;
    let path = dir.join("model.gguf");
    let gguf = t
        .write_gguf(
            &mut p.clone().into(),
            true,
            &dir,
            &path,
            Weights::Q4,
            Weights::Q4,
        )
        .unwrap();
    let held = t
        .gguf_params(p.clone().into(), true, &gguf, &path, false)
        .unwrap();
    let held = held.read().unwrap();
    // As a run holds them.
    let start = RunOptions {
        from: Some(p.clone()),
        ..RunOptions::new(0, 0)
    };
    let env = t.start_env::<f32>(start).unwrap();
    let base = t.checkpoint(env, 0).unwrap().params;
    let of = |list: &[Saved], name: &str| {
        let s = list.iter().find(|s| s.name.ends_with(name)).unwrap();
        s.data.to_f32().into_owned()
    };
    for (w, inputs) in [("q", 256), ("k", 256), ("gate", 256), ("down", 512)] {
        let part = |list: &[Saved], what: &str| of(list, &format!("{w}_{what}"));
        let (a, b) = (part(&p, "lora_a"), part(&p, "lora_b"));
        assert!(part(&held, "lora_b").iter().all(|&b| b == 0.0));
        let (base, held) = (part(&base, "w"), part(&held, "w"));
        let rows = held.len() / 2 / inputs;
        // What LoRA computes from its own inputs, and what is missing of it.
        let (mut learned, mut lost) = (0.0, 0.0);
        for (r, (base, held)) in base.chunks(inputs).zip(held.chunks(inputs)).enumerate() {
            let a = &a[r / rows * 4 * inputs..][..4 * inputs];
            let b = &b[r * 4..][..4];
            let update = |j: usize| (0..4).map(|k| 2.0 * b[k] * a[k * inputs + j]).sum::<f32>();
            for a in a.chunks(inputs) {
                let sum = |x: &dyn Fn(usize) -> f32| (0..inputs).map(|j| x(j) * a[j]).sum::<f32>();
                learned += sum(&update).powi(2);
                lost += sum(&|j| held[j] - base[j] - update(j)).powi(2);
            }
        }
        assert!(lost < 0.4 * learned, "{w}: {lost} of {learned}");
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

/// The loss of DPO also reads the model before training, with the same
/// weights and without LoRA. The logits and the merge are those of the model
/// that trains, whichever comes first in the loss.
#[test]
fn lora_merges_next_to_a_reference_model() {
    let dir = temp_dir("reference");
    write_tokens(&dir.join("train.bin"), &pattern(100));
    let path = dir.join("merged.safetensors");
    let update = " + (h @ m.a[l].T * 4.0) @ m.b[l].T / 2.0";
    let forward = &LORA[LORA.find("fn forward").unwrap()..LORA.find("optimizer").unwrap()];
    let reference = forward
        .replace("fn forward", "fn reference")
        .replace(update, "");
    let loss = |f: &str| format!("mean(cross_entropy({f}(model, batch.idx), batch.tgt))");
    let merged = |edits: &[(&str, &str)]| {
        let t = edited(&dir, LORA, edits).unwrap();
        let p = params(&t, 0);
        let lines = t.write_merged(&p, &path, false).unwrap();
        let start = RunOptions {
            from: Some(p),
            ..RunOptions::new(0, 0)
        };
        let batch = Batch {
            idx: vec![3.0, 1.0, 4.0, 1.0, 5.0, 9.0, 2.0, 6.0],
            tgt: vec![0.0; 8],
            mask: None,
            adv: None,
        };
        let env = t.start_env::<f64>(start).unwrap();
        let logits = t.forward(&env, &batch).unwrap().1;
        (lines, std::fs::read(&path).unwrap(), logits)
    };
    let want = merged(&[]);
    let (tuned, before) = (loss("forward"), loss("reference"));
    let functions = format!("{reference}optimizer SGD");
    for new in [
        format!("{tuned} - {before}"),
        format!("-{before} + {tuned}"),
    ] {
        let got = merged(&[("optimizer SGD", &functions), (&tuned, &new)]);
        assert!(got == want, "{new}");
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

/// A second head with LoRA of its own that only the loss reads is merged
/// too.
#[test]
fn lora_merges_in_a_head_that_only_the_loss_reads() {
    let dir = temp_dir("heads");
    write_tokens(&dir.join("train.bin"), &pattern(100));
    let path = dir.join("merged.safetensors");
    let edits = [
        (
            "  param a: ",
            "  param aux: f32[V, C] = normal(0.5) from \"aux.weight\";
  param x_a: f32[R, C] = normal(0.5);
  param x_b: f32[V, R] = normal(0.5);
  param a: ",
        ),
        (
            "optimizer SGD",
            "fn second(m: M, idx: i32[B, T]) -> f32[B, T, V] {
  let h = m.emb[idx];
  return h @ m.aux.T + (h @ m.x_a.T) @ m.x_b.T * 2.0;
}
optimizer SGD",
        ),
        (
            "batch.tgt));",
            "batch.tgt)) + 0.5 * mean(cross_entropy(second(model, batch.idx), batch.tgt));",
        ),
        ("bias, out;", "bias, out, aux;"),
    ];
    let t = edited(&dir, LORA, &edits).unwrap();
    let lines = t.write_merged(&params(&t, 0), &path, false).unwrap();
    assert!(
        lines
            .iter()
            .any(|l| l.contains("`x_a` and `x_b` into `aux`")),
        "{lines:?}"
    );
    std::fs::remove_dir_all(&dir).unwrap();
}

/// A LoRA update that cannot be merged stops the export, which would leave it
/// out, though others can be merged. A layer with a small hidden size next to
/// them is no LoRA.
#[test]
fn a_lora_update_that_cannot_be_merged_is_an_error() {
    let dir = temp_dir("unmerged");
    write_tokens(&dir.join("train.bin"), &pattern(100));
    let path = dir.join("merged.safetensors");
    let merge = |params_of: &str, head: &str, emb: &str| {
        let more = format!("{params_of}  param a: ");
        let edits = [
            ("  param a: ", more.as_str()),
            ("return h @ m.out.T;", head),
            ("var h = m.emb[idx];", emb),
        ];
        let t = edited(&dir, LORA, &edits).unwrap();
        t.write_merged(&params(&t, 0), &path, false)
    };
    let x = "  param x_a: f32[R, C] = normal(0.5);\n  param x_b: f32[V, R] = normal(0.5);\n";
    let e = "  param e_a: f32[V, R] = normal(0.5);\n  param e_b: f32[C, R] = normal(0.5);\n";
    let (head, emb) = ("return h @ m.out.T;", "var h = m.emb[idx];");
    let scaled = format!("  param s: f32 = ones;\n{x}");
    let turned = format!("  param t: f32[C, V] = normal(0.5);\n{x}");
    let stored = "  param y_a: f32[C, R] = normal(0.5);\n  param y_b: f32[R, V] = normal(0.5);\n";
    for (more, head, emb, names) in [
        // The scale is a param.
        (
            scaled.as_str(),
            "return h @ m.out.T + (h @ m.x_a.T) @ m.x_b.T * m.s;",
            emb,
            "`x_a` and `x_b` cannot be merged into `out`",
        ),
        // It reads another value than the weight.
        (
            x,
            "return h @ m.out.T + (tanh(h) @ m.x_a.T) @ m.x_b.T;",
            emb,
            "`x_a` and `x_b` cannot be merged into `out`",
        ),
        // The weight is stored as [in, out].
        (
            turned.as_str(),
            "return h @ m.t + (tanh(h) @ m.x_a.T) @ m.x_b.T;",
            emb,
            "`x_a` and `x_b` cannot be merged into `t`",
        ),
        // The params of the update are.
        (
            stored,
            "return h @ m.out.T + (h @ m.y_a) @ m.y_b;",
            emb,
            "`y_a` and `y_b` cannot be merged into `out`",
        ),
        (
            x,
            "return h @ (m.out + 2.0 * (m.x_b @ m.x_a)).T;",
            emb,
            "`x_a` and `x_b` cannot be merged into `out`",
        ),
        (
            e,
            head,
            "var h = m.emb[idx] + m.e_a[idx] @ m.e_b.T;",
            "`e_a` and `e_b` cannot be merged into `emb`",
        ),
    ] {
        let _ = std::fs::remove_file(&path);
        let err = merge(more, head, emb).unwrap_err();
        assert!(err.contains(names), "{head} {emb}: {err}");
        assert!(!path.exists());
    }
    // The only update of the program.
    let edits = [("(h @ m.a[l].T * 4.0)", "(tanh(h) @ m.a[l].T)")];
    let t = edited(&dir, LORA, &edits).unwrap();
    let err = t.write_merged(&params(&t, 0), &path, false).unwrap_err();
    let names = "`a` and `b` cannot be merged into `w`";
    assert!(err.contains(names), "{err}");
    let up = "  param up: f32[R, C] = normal(0.5);\n  param gate: f32[R, C] = normal(0.5);
  param o: f32[C, C] = normal(0.5);\n  param down: f32[C, R] = normal(0.5);\n";
    let mlp = "let h = h + h @ m.o.T;
  return (h + (tanh(h @ m.gate.T) * (h @ m.up.T)) @ m.down.T) @ m.out.T;";
    merge(up, mlp, emb).unwrap();
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn lora_is_not_merged_where_that_changes_the_model() {
    let dir = temp_dir("nomerge");
    write_tokens(&dir.join("train.bin"), &pattern(100));
    let path = dir.join("merged.safetensors");
    let err = |edits: &[(&str, &str)]| {
        let t = edited(&dir, LORA, edits).unwrap();
        t.write_merged(&params(&t, 0), &path, false).unwrap_err()
    };
    assert_eq!(
        err(&[(" + (h @ m.a[l].T * 4.0) @ m.b[l].T / 2.0", "")]),
        "the program has no LoRA update to merge: no sum \
         `x @ w.T + (x @ a.T) @ b.T * s` of params `w`, `a` and `b`"
    );
    assert_eq!(
        err(&[("return h @ m.out.T;", "return (h @ m.w[1].T) @ m.out.T;")]),
        "param `w` is adapted by a LoRA update and also read outside it"
    );
    assert_eq!(
        err(&[(
            "var h = m.emb[idx];",
            "var h = m.emb[idx] @ m.a[0].T @ m.b[0].T;"
        )]),
        "LoRA param `a` is also read outside a LoRA update"
    );
    // The product of x and w is also added to h, so merging would change
    // that term too.
    assert_eq!(
        err(&[(
            "h = h + tanh(h @ m.w[l].T + m.bias[l] + (h @ m.a[l].T * 4.0) @ m.b[l].T / 2.0);",
            "let q = h @ m.w[l].T;  h = h + q + tanh(q + (h @ m.a[l].T) @ m.b[l].T);",
        )]),
        "LoRA params `a` and `b` cannot be merged into `w`: write the update as \
         `x @ w.T + (x @ a.T) @ b.T * s` with the same `x` twice and a constant `s`, \
         or export a safetensors file without --merge-lora"
    );
    std::fs::remove_dir_all(&dir).unwrap();
}
