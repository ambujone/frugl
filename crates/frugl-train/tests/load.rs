//! A run of the compiled step that starts from a safetensors file takes
//! the params from the file a piece at a time, so they are never all on the
//! heap, and trains as a run from params in memory does. So does a run that
//! resumes from a checkpoint with every param.
//!
//! This file counts the heap memory of its process, so it holds one test.

#[path = "../../frugl-codegen-c/tests/support/tools.rs"]
mod tools;

#[path = "support/heap.rs"]
mod heap;

use frugl_train::{COptions, RunOptions, Saved, Trainer};
use heap::peak;
use tools::have_cc;

const TINY: &str = include_str!("../../../examples/tiny/tiny.frugl");
const RHYMES: &str = include_str!("../../../examples/tiny/rhymes.txt");
const RHYMES_VAL: &str = include_str!("../../../examples/tiny/rhymes_val.txt");

#[test]
fn a_run_from_a_file_never_holds_all_its_params() {
    if !have_cc() {
        eprintln!("skipped, no `cc` found");
        return;
    }
    let m = frugl_front::compile(TINY).unwrap();
    let t = Trainer::from_texts(&m, &[RHYMES, RHYMES_VAL]).unwrap();
    let env = t.start_env::<f32>(RunOptions::new(0, 7)).unwrap();
    let params = t.checkpoint(env, 0).unwrap().params;
    let path = std::env::temp_dir().join(format!("frugl-load-{}.safetensors", std::process::id()));
    t.write_safetensors(&params, &path, false).unwrap();
    let values = |s: &Saved| s.shape.iter().product::<usize>();
    let bytes = 4 * params.iter().map(values).sum::<usize>();
    let c = t
        .build_c(&COptions {
            portable_gemm: true,
            ..COptions::default()
        })
        .unwrap();

    let o = RunOptions::new(3, 1);
    let file = t.open_from(&path).unwrap();
    let (run, held) = peak(|| t.train_from(&c, file, o.clone(), |_| {}));
    let streamed = run.unwrap().into_run();
    std::fs::remove_file(&path).unwrap();
    let whole = RunOptions {
        from: Some(params),
        ..o
    };
    let whole = t.run_c(&c, whole, |_| {}).unwrap();
    assert_eq!(streamed.losses, whole.losses);
    assert_eq!(streamed.env.params, whole.env.params);

    eprintln!("{bytes} bytes of params, the run held {held}");
    assert!(held < bytes);

    // The checkpoint holds three times that: the params and AdamW's state.
    let ck = t.checkpoint(streamed.env, 3).unwrap();
    let path = path.with_extension("ck");
    ck.write(&path).unwrap();
    let o = RunOptions::new(2, 1);
    let (run, held) = peak(|| {
        let ck = t.open_checkpoint(&path)?;
        t.resume_from(&c, ck, o.clone(), |_| {})
    });
    let streamed = run.unwrap().into_run();
    std::fs::remove_file(&path).unwrap();
    let whole = RunOptions {
        resume: Some(ck),
        ..o
    };
    let whole = t.run_c(&c, whole, |_| {}).unwrap();
    assert_eq!(streamed.losses, whole.losses);
    assert_eq!(streamed.env.params, whole.env.params);
    assert_eq!(streamed.env.states, whole.env.states);
    eprintln!("the resumed run held {held}");
    assert!(held < bytes);
}
