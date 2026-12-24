//! examples/designs against the PyTorch models they port.
//!
//! Each reference loaded the weights below into its model by the `from`
//! names of the program, trained it with torch.optim.Adam in float64 on the
//! batch below and printed the losses of 3 steps: those stored here.

use frugl_train::{Batch, RunOptions, Saved, Trainer};

struct Design {
    source: &'static str,
    /// Token ids of the batch are below this.
    vocab: usize,
    /// Whether the targets are the inputs, as for a diffusion model.
    same: bool,
    losses: [f64; 3],
    tolerance: f64,
}

const DESIGNS: [(&str, Design); 8] = [
    (
        "deltanet",
        Design {
            source: include_str!("../../../examples/designs/deltanet.frugl"),
            vocab: 64,
            same: false,
            losses: [4.347474013302717, 3.9660190245527316, 3.6594429189942774],
            tolerance: 2e-8,
        },
    ),
    (
        "kda",
        Design {
            source: include_str!("../../../examples/designs/kda.frugl"),
            vocab: 32,
            same: false,
            losses: [3.4772274607265827, 3.3823149219607007, 3.294934081995123],
            tolerance: 1e-8,
        },
    ),
    (
        // The loss of NemotronHForCausalLM is a float32.
        "mamba",
        Design {
            source: include_str!("../../../examples/designs/mamba.frugl"),
            vocab: 32,
            same: false,
            losses: [3.4486441612243652, 3.371551036834717, 3.2871668338775635],
            tolerance: 2e-7,
        },
    ),
    (
        "window",
        Design {
            source: include_str!("../../../examples/designs/window.frugl"),
            vocab: 32,
            same: false,
            losses: [3.480041833429035, 3.419141959695376, 3.370148246108766],
            tolerance: 1e-8,
        },
    ),
    (
        "sparse",
        Design {
            source: include_str!("../../../examples/designs/sparse.frugl"),
            vocab: 32,
            same: false,
            losses: [3.4890107145326232, 3.420389465148464, 3.3605706111106888],
            tolerance: 1e-8,
        },
    ),
    (
        "moe",
        Design {
            source: include_str!("../../../examples/designs/moe.frugl"),
            vocab: 32,
            same: false,
            losses: [3.468588780222769, 3.386835872527394, 3.31362457998496],
            tolerance: 1e-8,
        },
    ),
    (
        "mtp",
        Design {
            source: include_str!("../../../examples/designs/mtp.frugl"),
            vocab: 32,
            same: false,
            losses: [4.498600316513254, 4.399932604455103, 4.304753422844825],
            tolerance: 1e-12,
        },
    ),
    (
        // The reference masks the tokens that frugl's dropout masks.
        "diffusion",
        Design {
            source: include_str!("../../../examples/designs/diffusion.frugl"),
            vocab: 32,
            same: true,
            losses: [4.06610149224671, 3.368510389611507, 3.5716409476830724],
            tolerance: 1e-12,
        },
    ),
];

/// The losses of 3 steps of `d` at the size of its reference, in f64.
fn losses(name: &str, d: &Design) -> Vec<f64> {
    let mut src = d.source.to_string();
    for [from, to] in [
        ["const B = 8;", "const B = 2;"],
        ["const T = 32;", "const T = 8;"],
    ] {
        assert_eq!(src.matches(from).count(), 1, "{name}: {from}");
        src = src.replacen(from, to, 1);
    }
    let m = frugl_front::compile(&src)
        .unwrap_or_else(|e| panic!("{}", frugl_front::render_all(&e, name, &src)));
    let text = "abcdefghijklmnopqrstuvwxyz\n".repeat(200);
    let t = Trainer::from_texts(&m, &[text.as_str()]).unwrap();
    let weights = (t.fwd.params.iter().enumerate())
        .map(|(k, p)| Saved {
            name: p.name.clone(),
            shape: p.ty.shape.clone(),
            data: (0..p.ty.shape.iter().product())
                .map(|i: usize| ((i * 37 + k * 11) % 101) as f32 / 256.0 - 50.0 / 256.0)
                .collect(),
        })
        .collect();
    let tokens = |a: usize, b: usize| (0..16).map(|i| ((i * a + b) % d.vocab) as f64).collect();
    let idx: Vec<f64> = tokens(7, 3);
    let batch = Batch {
        tgt: if d.same { idx.clone() } else { tokens(5, 1) },
        idx,
        mask: None,
        adv: None,
    };
    let options = RunOptions {
        from: Some(weights),
        batch: Some(&batch),
        ..RunOptions::new(3, 0)
    };
    t.run::<f64>(options, |_| {}).unwrap().losses
}

#[test]
fn designs_train_like_their_references() {
    for (name, d) in &DESIGNS {
        let got = losses(name, d);
        let off = (got.iter().zip(d.losses)).fold(0.0f64, |a, (x, y)| a.max((x - y).abs()));
        println!("{name}: off by {off:e}");
        assert!(off < d.tolerance, "{name}: {got:?} against {:?}", d.losses);
    }
}
