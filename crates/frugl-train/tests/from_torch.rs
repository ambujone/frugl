//! `frugl new MODEL.pt2` against PyTorch: the small model that
//! `from_torch_reference.py` exports, as a program and with its logits.
//!
//! `FRUGL_BLESS=1` writes `from_torch.frugl` again.

use crate::small::dir;
use frugl_interp::{Env, Tensor, eval_graph};
use frugl_train::Torch;
use frugl_train::json::Json;
use std::path::{Path, PathBuf};

fn here(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join(name)
}

fn open(path: &std::path::Path) -> std::fs::File {
    std::fs::File::open(path).unwrap()
}

/// Compares the program of the archive `name` with PyTorch.
fn compares(name: &str, inputs: &[(&str, &[usize])], asked: Option<(&str, [usize; 2])>) {
    let weights_name = format!("{name}.safetensors");
    let pt2 = format!("{name}.pt2");
    let model = Torch::read(open(&here(&pt2)), &pt2, &weights_name, asked).unwrap();
    let stored = here(&format!("{name}.frugl"));
    if std::env::var_os("FRUGL_BLESS").is_some() {
        std::fs::write(&stored, &model.program).unwrap();
    }
    let want = std::fs::read_to_string(&stored).unwrap();
    assert_eq!(model.program, want, "rerun with FRUGL_BLESS=1");

    let dir = dir(&format!("pt2-{name}"));
    let weights = dir.join(&weights_name);
    model.write_weights(&weights).unwrap();
    let mut file = frugl_train::safetensors::SafeTensors::open(&weights).unwrap();

    let f = frugl_front::compile_fn(&model.program, "forward").unwrap_or_else(|e| {
        panic!("{}", frugl_front::render_all(&e, "from_torch.frugl", &want));
    });
    let golden = std::fs::read(here(&format!("{name}_golden.json"))).unwrap();
    let golden = Json::parse(&golden).unwrap();
    let numbers = |name: &str| -> Vec<f64> {
        let Some(Json::Arr(all)) = golden.get(name) else {
            panic!("no {name}")
        };
        all.iter().map(|v| v.as_f64().unwrap()).collect()
    };
    let mut env = Env::<f64>::new(&f.graph, 0);
    for (name, shape) in inputs {
        env.set(&f.graph, name, Tensor::new(shape.to_vec(), numbers(name)))
            .unwrap();
    }
    for (param, from) in &f.tensors {
        let p = f.graph.params.iter().find(|p| p.name == *param).unwrap();
        let (names, _) = frugl_front::tensor_names(from, &p.ty.shape).unwrap();
        let mut data = Vec::new();
        for name in names {
            let t = file.get(&name).unwrap().clone();
            data.extend(file.read(&t).unwrap().into_iter().map(f64::from));
        }
        env.set(&f.graph, param, Tensor::new(p.ty.shape.clone(), data))
            .unwrap();
    }
    let out = eval_graph(&f.graph, &mut env).unwrap();
    let logits = &out[0].data;
    let want = numbers("logits");
    assert_eq!(logits.len(), want.len());
    let off = logits.iter().zip(&want).map(|(a, b)| (a - b).abs());
    let off = off.fold(0.0, f64::max);
    // The exact GELU is a formula that is good to the rounding of f32.
    assert!(off < 1e-6, "the logits differ by {off}");
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn the_program_gives_the_logits_of_pytorch() {
    compares("from_torch", &[("idx", &[2, 6])], None);
}

/// Convolutions, pools, batch norm, masks, tables and the place of the largest
/// token, for a model that takes images, tokens and a mask.
#[test]
fn a_model_of_images_and_texts_gives_what_pytorch_gives() {
    let inputs: [(&str, &[usize]); 3] =
        [("x", &[5, 3, 12, 12]), ("idx", &[5, 7]), ("mask", &[5, 7])];
    compares("from_torch_image", &inputs, Some(("pairs", [5, 7])));
}

#[test]
fn a_smaller_batch_and_context_cut_the_tables() {
    let path = here("from_torch_image.pt2");
    let model = Torch::read(
        open(&path),
        "OWNER/NAME",
        "w.safetensors",
        Some(("pairs", [3, 4])),
    )
    .unwrap();
    assert!(model.program.contains("const B = 3;"), "{}", model.program);
    assert!(model.program.contains("[:, 9 - T:9]"), "{}", model.program);
    frugl_front::compile(&model.program).unwrap();
    let dir = dir("pt2-cut");
    let out = dir.join("w.safetensors");
    model.write_weights(&out).unwrap();
    let file = frugl_train::safetensors::SafeTensors::open(&out).unwrap();
    assert_eq!(file.get("table_0").unwrap().shape, [4, 4]);
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn the_program_learns_what_the_model_gives() {
    let all = [
        ("dots", "batch.mask_2).T)"),
        ("tags", "label: f32[B, B]"),
        ("numbers", "y: f32[B, B]"),
    ];
    for (gives, text) in all {
        let file = open(&here("from_torch_image.pt2"));
        let asked = Some((gives, [5, 7]));
        let model = Torch::read(file, "OWNER/NAME", "w.safetensors", asked).unwrap();
        assert!(model.program.contains(text), "{}", model.program);
        frugl_front::compile(&model.program).unwrap();
    }
}

/// With `ceil_mode` the last window of a pool ends after the image. The pool of
/// this archive is one of those once it has no padding: 3 rows from 6.
#[test]
fn a_pool_that_rounds_up_keeps_its_last_window() {
    let mut bytes = std::fs::read(here("from_torch_image.pt2")).unwrap();
    let text = br#"[1,1]},"kind":1}],"outputs":[{"as_tensor":{"name":"max_pool2d"}}]"#;
    let at = bytes.windows(text.len()).position(|w| w == text).unwrap();
    bytes[at..at + 5].copy_from_slice(b"[0,0]");
    let dir = dir("pt2-ceil");
    let path = dir.join("model.pt2");
    std::fs::write(&path, bytes).unwrap();
    let asked = Some(("pairs", [5, 7]));
    let model = Torch::read(open(&path), "model.pt2", "w.safetensors", asked).unwrap();
    let pool = ", 2, -3.4028234e38), 3, 2, 3, 3)";
    assert!(model.program.contains(pool), "{}", model.program);
    frugl_front::compile_fn(&model.program, "forward").unwrap();
    std::fs::remove_dir_all(&dir).unwrap();
}

/// What `frugl new` says to the archive with `from` in place of `to` in its
/// graph. Both have the same length, so the archive stays valid.
fn changed(name: &str, from: &str, to: &str) -> String {
    assert_eq!(from.len(), to.len());
    let mut bytes = std::fs::read(here("from_torch.pt2")).unwrap();
    let at = bytes.windows(from.len()).position(|w| w == from.as_bytes());
    let at = at.unwrap_or_else(|| panic!("no {from}"));
    bytes[at..at + to.len()].copy_from_slice(to.as_bytes());
    let dir = dir(&format!("pt2-{name}"));
    let path = dir.join("model.pt2");
    std::fs::write(&path, bytes).unwrap();
    let e = Torch::read(open(&path), "model.pt2", "w.safetensors", None).map(|m| m.program);
    std::fs::remove_dir_all(&dir).unwrap();
    e.expect_err("an error")
}

#[test]
fn errors_name_the_op_and_its_place() {
    let e = changed("op", "aten.sigmoid.default", "aten.sinhoid.default");
    assert_eq!(
        e,
        "the op `sinhoid` in `blocks.0`, line 50 of from_torch_reference.py: \
         `x += self.out[\"mlp\"](F.gelu(a) * torch.sigmoid(b))`: frugl does not know it"
    );
}

#[test]
fn a_broken_archive_is_an_error() {
    let bytes = std::fs::read(here("from_torch.pt2")).unwrap();
    let dir = dir("pt2-broken");
    let path = dir.join("model.pt2");
    let read = |b: &[u8]| {
        std::fs::write(&path, b).unwrap();
        // A changed byte may also leave a model that reads.
        if let Ok(m) = Torch::read(open(&path), "model.pt2", "w.safetensors", None) {
            let _ = m.write_weights(&dir.join(format!("{}.safetensors", b.len())));
        }
    };
    for n in [0, 1, 30, 1000, bytes.len() / 2, bytes.len() - 1] {
        read(&bytes[..n]);
    }
    let mut x = 1u32;
    for _ in 0..300 {
        let mut b = bytes.clone();
        for _ in 0..3 {
            x = x.wrapping_mul(1664525).wrapping_add(1013904223);
            // Digits change the shapes, the axes and the numbers of the graph.
            let near = x as usize % b.len();
            let Some(k) = (near..b.len()).find(|&k| b[k].is_ascii_digit()) else {
                continue;
            };
            b[k] = b'0' + (x >> 24) as u8 % 10;
        }
        read(&b);
    }
    std::fs::remove_dir_all(&dir).unwrap();
}
