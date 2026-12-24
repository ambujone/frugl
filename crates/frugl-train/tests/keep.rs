//! Saves of a run while it goes on: each holds what a run of that many steps
//! saves, and the run trains as one without them on every backend.

#[path = "../../frugl-codegen-c/tests/support/tools.rs"]
mod tools;

use frugl_sched::Target;
use frugl_train::{COptions, Device, Keep, RunOptions, Saves, Trainer};
use std::cell::RefCell;
use std::path::Path;
use std::time::Duration;
use tools::have_cc;

const TINY: &str = include_str!("../../../examples/tiny/tiny.frugl");
const RHYMES: &str = include_str!("../../../examples/tiny/rhymes.txt");

#[test]
fn saves_on_the_way_are_whole_runs() {
    let dir = std::env::temp_dir().join(format!("frugl-keep-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("a.ck");
    for device in [None, Some(Device::Cpu), Some(Device::CudaEmulated)] {
        if device.is_some() && !have_cc() {
            continue;
        }
        let m = frugl_front::compile(TINY).unwrap();
        let mut t = Trainer::from_texts(&m, &[RHYMES; 2]).unwrap();
        let target = match device {
            Some(Device::CudaEmulated) => Target::Cuda,
            _ => Target::Cpu,
        };
        // The state is in int8, which a save must not round once more.
        let fit = t.fit_for(Some(700 << 10), target).unwrap();
        assert!(fit.quantized.is_some());
        let o = COptions {
            portable_gemm: true,
            ..COptions::default()
        };
        let c = device.map(|d| t.build_native(&o, d, || {}).unwrap());
        let run = |o: RunOptions, steps: u64| match &c {
            None => {
                let run = t.run::<f32>(o, |_| {}).unwrap();
                t.save_env(run.env, &Saves::All, &path, steps).unwrap();
                run.losses
            }
            Some(c) => {
                let mut run = t.train_c(c, o, |_| {}).unwrap();
                run.save_as(&Saves::All, &path, steps).unwrap();
                run.losses.clone()
            }
        };
        // Every save, by its step.
        let saved = RefCell::new(Vec::new());
        let told = |step, result: Result<(), String>| {
            result.unwrap();
            saved
                .borrow_mut()
                .push((step, std::fs::read(&path).unwrap()));
        };
        let keep = Keep {
            path: Path::new(&path),
            saves: &Saves::All,
            every: Duration::ZERO,
            before: &|| Ok(()),
            told: &told,
        };
        let o = RunOptions {
            keep: Some(keep),
            ..RunOptions::new(12, 1)
        };
        let losses = run(o, 12);
        let last = std::fs::read(&path).unwrap();
        assert_eq!(run(RunOptions::new(12, 1), 12), losses);
        assert!(std::fs::read(&path).unwrap() == last);
        let saved = saved.into_inner();
        assert!(!saved.is_empty());
        for (step, bytes) in [&saved[0], &saved[saved.len() - 1]] {
            assert!(*step < 12);
            run(RunOptions::new(*step, 1), *step);
            assert!(std::fs::read(&path).unwrap() == *bytes, "step {step}");
        }
    }
    std::fs::remove_dir_all(&dir).unwrap();
}
