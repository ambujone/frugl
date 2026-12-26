//! What the checks of models that train on two devices share.

use frugl_train::{COptions, Device, Params, RunOptions, Trainer};

/// Asserts that the trainer which `t` makes, of a step of two batches, gives
/// the bits of one device from `params` with a copy on each of two and split
/// by layers over two, on the C step and on the CUDA step as it runs without
/// a GPU: the losses, those of the held-out text, the params and the state.
/// With `refused` a split stops before it trains with an error that says so.
pub fn two_devices_train_as_one(
    what: &str,
    t: &dyn Fn() -> Trainer,
    params: &dyn Fn(&Trainer) -> Params,
    refused: Option<&str>,
) {
    let opts = COptions {
        portable_gemm: true,
        ..COptions::default()
    };
    for device in [Device::Cpu, Device::CudaEmulated] {
        let run = |mut t: Trainer| {
            // Nothing here writes text, whose models take long to compile.
            t.write_no_text();
            let c = t.build_native(&opts, device, || {}).unwrap();
            let o = RunOptions {
                eval_first: true,
                ..RunOptions::new(3, 2)
            };
            let mut losses = Vec::new();
            let log = |l: &frugl_train::Log| {
                losses.push((l.loss.to_bits(), l.val.map(f64::to_bits)));
            };
            let run = t.train_from(&c, params(&t), o, log).unwrap().into_run();
            (losses, run.env.params, run.env.states)
        };
        let fitted = |devices: usize| {
            let mut t = t();
            t.devices = devices;
            t.fit_for(None, device.step_target(false)).unwrap();
            t
        };
        let one = run(fitted(1));
        assert!(one.0[1].0 != one.0[2].0, "{what}: the loss stays the same");
        assert!(one == run(fitted(2)), "{what}, {device:?}: two copies");
        let mut split = t();
        let cut = split.split_for(None, device.step_target(false));
        if let Some(why) = refused {
            let e = cut.map(|_| ()).unwrap_err();
            assert!(e.contains(why), "{what}: {e}");
            continue;
        }
        cut.unwrap();
        println!(
            "{what}, {device:?}: cut before layer {:?} of {}",
            split.split_at(),
            split.layers()
        );
        assert!(!split.split_rounds(), "{what}");
        assert!(one == run(split), "{what}, {device:?}: split");
    }
}
