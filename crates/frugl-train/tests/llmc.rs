//! Checks the GPT-2 124M example against llm.c's reference numbers, the way
//! llm.c's `test_gpt2.c` checks its own CPU trainer.
//!
//! llm.c's debug state holds a batch of 4 rows of 64 GPT-2 tokens and their
//! targets, and what PyTorch computes for it with the GPT-2 124M weights:
//! the logits, the loss and the gradient of every param. `test_gpt2.c`
//! also lists the losses of 10 AdamW steps on that batch. This test loads
//! the weights into `examples/gpt2-124m/gpt2.frugl` with the weight decay
//! of 0.01 that `test_gpt2.c` uses and checks all of these with the same
//! tolerances: 1e-2 for the logits and losses, 2e-2 for the gradients.
//!
//! It is ignored by default. It needs `gpt2_124M.bin` and
//! `gpt2_124M_debug_state.bin` from the llmc starter pack on Hugging Face
//! (karpathy/llmc-starter-pack), about 4 GB of memory and a C compiler:
//!
//! ```text
//! FRUGL_LLMC_DIR=DIR cargo test --release -p frugl-train --test all llmc:: -- --ignored --nocapture
//! ```
//!
//! With `FRUGL_LLMC_BACKEND=metal` the compiled steps run on the GPU
//! instead of in C.

use frugl_sched::Target;
use frugl_train::{Batch, COptions, Compiled, RunOptions, Saved, Trainer, default_cache};
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

const GPT2: &str = include_str!("../../../examples/gpt2-124m/gpt2.frugl");

/// The losses of llm.c's `test_gpt2.c`, which come from PyTorch.
const LOSSES: [f64; 10] = [
    5.270007133483887,
    4.059706687927246,
    3.3751230239868164,
    2.8007826805114746,
    2.315382242202759,
    1.8490285873413086,
    1.3946564197540283,
    0.9991465210914612,
    0.6240804195404053,
    0.37651097774505615,
];

/// True if the compiled steps run on the GPU.
fn metal() -> bool {
    match std::env::var("FRUGL_LLMC_BACKEND").as_deref() {
        Ok("metal") => true,
        Ok("c") | Err(_) => false,
        Ok(b) => panic!("FRUGL_LLMC_BACKEND must be c or metal, not `{b}`"),
    }
}

fn llmc_dir() -> PathBuf {
    let dir = std::env::var_os("FRUGL_LLMC_DIR").expect(
        "set FRUGL_LLMC_DIR to a directory with gpt2_124M.bin and gpt2_124M_debug_state.bin",
    );
    PathBuf::from(dir)
}

/// The example program with AdamW's arguments replaced by `adamw`, reading
/// its data from `dir`, with the planned step that `frugl train` runs.
fn trainer(adamw: &str, dir: &Path) -> Trainer {
    let from = "AdamW(lr = 1e-4)";
    assert!(GPT2.contains(from), "gpt2.frugl no longer has `{from}`");
    let src = GPT2.replacen(from, &format!("AdamW({adamw})"), 1);
    let m = frugl_front::compile(&src)
        .unwrap_or_else(|e| panic!("{}", frugl_front::render_all(&e, "gpt2.frugl", &src)));
    let mut t = Trainer::new(&m, dir, None).unwrap();
    let target = if metal() { Target::Metal } else { Target::Cpu };
    t.fit_for(None, target).unwrap();
    t
}

/// llm.c's debug state, without the gradients, which are read on demand.
struct State {
    path: PathBuf,
    batch: Batch,
    /// `[B, T, V]`, without padding.
    logits: Vec<f32>,
    loss: f32,
    /// Where the gradients start in the file.
    grads_at: u64,
}

fn words(file: &mut std::fs::File, n: usize) -> Vec<[u8; 4]> {
    let mut bytes = vec![0; 4 * n];
    file.read_exact(&mut bytes).unwrap();
    bytes.as_chunks().0.to_vec()
}

fn floats(file: &mut std::fs::File, n: usize) -> Vec<f32> {
    words(file, n).into_iter().map(f32::from_le_bytes).collect()
}

impl State {
    fn read(path: PathBuf, v: usize) -> State {
        let mut file = std::fs::File::open(&path).unwrap();
        let head: Vec<i32> = words(&mut file, 256)
            .into_iter()
            .map(i32::from_le_bytes)
            .collect();
        assert_eq!(
            head[..2],
            [20240327, 2],
            "not a version 2 llm.c debug state"
        );
        let bt = (head[2] * head[3]) as usize;
        let mut tokens = || -> Vec<f64> {
            words(&mut file, bt)
                .into_iter()
                .map(|w| i32::from_le_bytes(w) as f64)
                .collect()
        };
        let (idx, tgt) = (tokens(), tokens());
        let logits = floats(&mut file, bt * v);
        let loss = floats(&mut file, 1)[0];
        let grads_at = file.stream_position().unwrap();
        State {
            path,
            batch: Batch {
                idx,
                tgt,
                mask: None,
                adv: None,
            },
            logits,
            loss,
            grads_at,
        }
    }

    /// PyTorch's gradients, in the order and with the shapes of `params`.
    fn grads(&self, params: &[Saved]) -> Vec<Vec<f32>> {
        let mut file = std::fs::File::open(&self.path).unwrap();
        file.seek(SeekFrom::Start(self.grads_at)).unwrap();
        let grads = params
            .iter()
            .map(|p| floats(&mut file, p.data.len()))
            .collect();
        assert!(
            file.read(&mut [0]).unwrap() == 0,
            "the debug state is longer than expected"
        );
        grads
    }
}

/// The largest absolute difference between `[rows, v]` reference values and
/// `[rows, width]` values, whose extra columns are padding.
fn max_diff(want: &[f32], got: &[f32], v: usize, width: usize) -> f64 {
    let rows = want.len() / v;
    assert_eq!(got.len(), rows * width);
    (0..rows)
        .flat_map(|r| want[r * v..][..v].iter().zip(&got[r * width..][..v]))
        .map(|(a, b)| (a - b).abs() as f64)
        .fold(0.0, f64::max)
}

#[test]
#[ignore = "needs llm.c's GPT-2 124M files, see the module docs"]
fn gpt2_124m_matches_llmc() {
    let llmc = llmc_dir();
    let v = 50257;
    let state = State::read(llmc.join("gpt2_124M_debug_state.bin"), v);
    let [b, t] = [4, 64];
    assert_eq!(state.batch.idx.len(), b * t);

    // The data sources only have to exist: every step trains on the batch.
    let data = std::env::temp_dir().join(format!("frugl-llmc-{}", std::process::id()));
    std::fs::create_dir_all(&data).unwrap();
    let mut tokens: Vec<u8> = [20240520, 1, (b * t + 1) as i32]
        .into_iter()
        .chain([0; 253])
        .flat_map(i32::to_le_bytes)
        .collect();
    let seq = state.batch.idx.iter().chain(state.batch.tgt.last());
    tokens.extend(seq.flat_map(|&k| (k as u16).to_le_bytes()));
    for name in ["TinyStories_train.bin", "TinyStories_val.bin"] {
        std::fs::write(data.join(name), &tokens).unwrap();
    }
    let tr = trainer("lr = 1e-4, wd = 0.01", &data);
    // With b1 = 0, AdamW's first moment after one step is the gradient.
    let grads_tr = trainer("lr = 1e-4, b1 = 0.0, wd = 0.01", &data);
    std::fs::remove_dir_all(&data).unwrap();

    let params = tr.load_from(&llmc.join("gpt2_124M.bin")).unwrap();
    let opts = COptions {
        portable_gemm: false,
        cache: default_cache(),
        ..COptions::default()
    };
    let build = |t: &Trainer| -> Compiled {
        if metal() {
            t.build_metal(&opts).unwrap()
        } else {
            t.build_c(&opts).unwrap()
        }
    };
    let backend = if metal() { "Metal" } else { "C backend" };
    let c = build(&tr);
    let start = RunOptions {
        from: Some(params.clone()),
        batch: Some(&state.batch),
        ..RunOptions::new(10, 0)
    };
    let mut ok = true;

    let env = tr.start_env::<f32>(start.clone()).unwrap();
    let (c_loss, c_logits) = tr.forward_c(&c, &env, &state.batch).unwrap();
    let width = c_logits.len() / (b * t);
    let d = max_diff(&state.logits, &c_logits, v, width);
    println!("logits, {backend}: max abs diff {d:.3e}");
    ok &= d < 1e-2;
    let (i_loss, i_logits) = tr.forward(&env, &state.batch).unwrap();
    let d = max_diff(&state.logits, &i_logits, v, width);
    println!("logits, interpreter: max abs diff {d:.3e}");
    ok &= d < 1e-2;
    drop((env, c_logits, i_logits));
    let want = state.loss as f64;
    for (what, loss) in [(backend, c_loss), ("interpreter", i_loss)] {
        let d = (loss - want).abs();
        println!("loss, {what}: {loss:.6}, PyTorch {want:.6}, diff {d:.2e}");
        ok &= d < 1e-2;
    }

    println!("step  frugl     llm.c     diff");
    let run = tr.run_c(&c, start.clone(), |_| {}).unwrap();
    for (k, (got, want)) in run.losses.iter().zip(LOSSES).enumerate() {
        let d = (got - want).abs();
        println!("{k:4}  {got:.6}  {want:.6}  {d:.2e}");
        ok &= d < 1e-2;
    }
    drop((run, c));

    let c = build(&grads_tr);
    let one = RunOptions { steps: 1, ..start };
    let run = grads_tr.run_c(&c, one, |_| {}).unwrap();
    drop(c);
    // A stacked param split into one param per layer has one state per
    // layer, `m.<name>.<l>`.
    let m = |name: &str| {
        let g = &grads_tr.step;
        let i = g
            .states
            .iter()
            .position(|s| s.name == format!("m.{name}"))?;
        Some(&run.env.states[i].data)
    };
    let mut worst = 0.0f64;
    for (p, want) in params.iter().zip(state.grads(&params)) {
        let got: Vec<f32> = match m(&p.name) {
            Some(g) => g.clone(),
            None => (0..p.shape[0])
                .flat_map(|l| m(&format!("{}.{l}", p.name)).unwrap().iter().copied())
                .collect(),
        };
        let d = max_diff(&want, &got, want.len(), got.len());
        println!("grad {:7}: max abs diff {d:.3e}", p.name);
        ok &= d < 2e-2;
        worst = worst.max(d);
    }
    println!("grads: max abs diff {worst:.3e}");
    assert!(
        ok,
        "frugl does not match llm.c within test_gpt2.c's tolerances"
    );
}
