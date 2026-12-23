//! `frugl new MODEL.pt2` against PyTorch: the small model that
//! `from_torch_reference.py` exports, as a program and with its logits.
//!
//! `FRUGL_BLESS=1` writes `from_torch.frugl` again.

use frugl_interp::{Env, Tensor, eval_graph};
use frugl_train::Torch;
use frugl_train::json::Json;
use std::path::{Path, PathBuf};

fn here(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join(name)
}

/// A new directory for the test `name`.
fn dir(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("frugl-pt2-{name}-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

#[test]
fn the_program_gives_the_logits_of_pytorch() {
    let model = Torch::read(&here("from_torch.pt2"), "from_torch.safetensors").unwrap();
    let stored = here("from_torch.frugl");
    if std::env::var_os("FRUGL_BLESS").is_some() {
        std::fs::write(&stored, &model.program).unwrap();
    }
    let want = std::fs::read_to_string(&stored).unwrap();
    assert_eq!(model.program, want, "rerun with FRUGL_BLESS=1");

    let dir = dir("logits");
    let weights = dir.join("from_torch.safetensors");
    model.write_weights(&weights).unwrap();
    let mut file = frugl_train::safetensors::SafeTensors::open(&weights).unwrap();

    let f = frugl_front::compile_fn(&model.program, "forward").unwrap_or_else(|e| {
        panic!("{}", frugl_front::render_all(&e, "from_torch.frugl", &want));
    });
    let golden = std::fs::read(here("from_torch_golden.json")).unwrap();
    let golden = Json::parse(&golden).unwrap();
    let numbers = |name: &str| -> Vec<f64> {
        let Some(Json::Arr(all)) = golden.get(name) else {
            panic!("no {name}")
        };
        all.iter().map(|v| v.as_f64().unwrap()).collect()
    };
    let mut env = Env::<f64>::new(&f.graph, 0);
    env.set(&f.graph, "idx", Tensor::new(vec![2, 6], numbers("idx")))
        .unwrap();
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

/// What `frugl new` says to the archive with `from` in place of `to` in its
/// graph. Both have the same length, so the archive stays valid.
fn changed(name: &str, from: &str, to: &str) -> String {
    assert_eq!(from.len(), to.len());
    let mut bytes = std::fs::read(here("from_torch.pt2")).unwrap();
    let at = bytes.windows(from.len()).position(|w| w == from.as_bytes());
    let at = at.unwrap_or_else(|| panic!("no {from}"));
    bytes[at..at + to.len()].copy_from_slice(to.as_bytes());
    let dir = dir(name);
    let path = dir.join("model.pt2");
    std::fs::write(&path, bytes).unwrap();
    let e = Torch::read(&path, "w.safetensors").map(|m| m.program);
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
    let dir = dir("broken");
    let path = dir.join("model.pt2");
    let read = |b: &[u8]| {
        std::fs::write(&path, b).unwrap();
        // A changed byte may also leave a model that reads.
        if let Ok(m) = Torch::read(&path, "w.safetensors") {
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
