//! examples/wine against the same model in PyTorch.
//!
//! `wine_reference.py` next to this file trains the model of
//! examples/wine/reference.py at a small size from the same weights on the
//! same rows and prints the losses below.

#[path = "../../frugl-codegen-c/tests/support/tools.rs"]
mod tools;

use frugl_train::{COptions, RunOptions, Saved, Trainer};
use std::path::Path;
use tools::{have_cc, largest};

const WINE: &str = include_str!("../../../examples/wine/wine.frugl");

const B: usize = 4;
const F: usize = 12;

/// How close the losses are in f64.
const TOLERANCE: f64 = 1e-10;

/// The losses of the 8 steps.
const LOSSES: [f64; 8] = [
    33.41749636035339,
    33.389772751875256,
    33.36206842881415,
    33.33438863780384,
    33.30683651641421,
    33.27930082907153,
    33.251779065851906,
    33.22426958332501,
];

/// Writes the rows of the reference as 64-bit numbers.
fn write(path: &Path) {
    let x = (0..B * F).map(|i| (((i * i * 5 + i * 7 + 3) % 23) as f64 - 11.0) / 8.0);
    let y = [3.0, 5.0, 6.0, 8.0];
    let (x_end, end) = (8 * B * F, 8 * (B * F + B));
    let head = format!(
        "{{\"x\":{{\"dtype\":\"F64\",\"shape\":[{B},{F}],\"data_offsets\":[0,{x_end}]}},         \"y\":{{\"dtype\":\"F64\",\"shape\":[{B}],\"data_offsets\":[{x_end},{end}]}}}}"
    );
    let mut file = (head.len() as u64).to_le_bytes().to_vec();
    file.extend(head.as_bytes());
    file.extend(x.chain(y).flat_map(f64::to_le_bytes));
    std::fs::write(path, file).unwrap();
}

/// The largest difference to the losses of the reference, with `change` made
/// to the example: in f64 or, if `native`, in C. Every batch has all rows, in
/// an order that the mean does not depend on.
fn error(name: &str, change: [&str; 2], native: bool) -> f64 {
    let mut src = WINE.to_string();
    for [from, to] in [["B = 64;", "B = 4;"], ["H = 64;", "H = 5;"], change] {
        assert!(src.contains(from), "{from}");
        src = src.replacen(from, to, 1);
    }
    let m = frugl_front::compile(&src)
        .unwrap_or_else(|e| panic!("{}", frugl_front::render_all(&e, "wine.frugl", &src)));
    let dir = std::env::temp_dir().join(format!("frugl-wine-{name}-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    for file in ["train.safetensors", "test.safetensors"] {
        write(&dir.join(file));
    }
    let t = Trainer::new(&m, &dir, None).unwrap();
    std::fs::remove_dir_all(&dir).unwrap();
    let weights = (t.fwd.params.iter().enumerate())
        .map(|(k, p)| Saved {
            name: p.name.clone(),
            shape: p.ty.shape.clone(),
            data: (0..p.ty.shape.iter().product())
                .map(|i: usize| (((i * i * 7 + i * 37 + k * 11) % 101) as f32 - 50.0) / 256.0)
                .collect(),
        })
        .collect();
    let options = RunOptions {
        from: Some(weights),
        ..RunOptions::new(LOSSES.len() as u64, 0)
    };
    let losses = if native {
        let c = t.build_c(&COptions::default()).unwrap();
        t.run_c(&c, options, |_| {}).unwrap().losses
    } else {
        t.run::<f64>(options, |_| {}).unwrap().losses
    };
    assert_eq!(losses.len(), LOSSES.len());
    largest(losses.iter().zip(LOSSES).map(|(a, b)| (a - b).abs()))
}

#[test]
fn trains_like_pytorch() {
    let wide = error("f64", ["", ""], false);
    println!("off by {wide:e} in f64");
    assert!(wide < TOLERANCE, "f64: {wide}");
    if have_cc() {
        let native = error("c", ["", ""], true);
        println!("off by {native:e} in C");
        assert!(native < 1e-4, "C: {native}");
    }
}

/// A program with one thing not as in PyTorch ends elsewhere, so the test
/// above can fail.
#[test]
fn a_change_shows_in_the_losses() {
    for change in [
        ["wd = 0.1", "wd = 0.0"],
        ["lr = 1e-3", "lr = 1.01e-3"],
        ["max(x, 0.0)", "max(x, 0.01)"],
        ["- batch.y) ** 2", "- batch.y * 1.0001) ** 2"],
    ] {
        let e = error("change", change, false);
        println!("off by {e:e} with {change:?}");
        assert!(e > 1e-7, "{change:?}: {e}");
    }
}
