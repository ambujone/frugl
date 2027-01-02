//! Programs that keep `state` from step to step and train in several `step`
//! blocks. C gives the bits of the interpreter, the graphics card and CUDA its
//! losses, and a run that stops and goes on gives those of one that does not.

use crate::small::{dir, portable};
use crate::table::{f32s, i32s, write};
use crate::tools::have_cc;
use frugl_codegen_wgsl::{prelude, spirv};
use frugl_interp::Env;
use frugl_sched::{Target, schedule_for};
use frugl_train::{
    COptions, Checkpoint, Device, Log, RunOptions, Session, Trainer, Weights, build_step,
    check_program, graphs,
};
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

const MODEL: &str = "
const B = 3;  const D = 4;

model Net {
  param gen_w:    f32[D, D] = uniform(0.2);
  param gen_b:    f32[D]    = zeros;
  param critic_w: f32[D, D] = normal(0.2);
}

fn make(m: Net, x: f32[B, D]) -> f32[B, D] {
  return tanh(x @ m.gen_w + m.gen_b);
}
";

/// A student that learns from the average of its past weights.
const TEACHER: &str = "
train distill {
  model     Net;
  data      d = columns(\"d.safetensors\");
  batch     x: f32[B, D];
  state     teacher = model;
  state     center: f32[D] = zeros;
  state     seen: f32[2] = zeros;
  let       got = make(model, batch.x) @ model.critic_w;
  let       want = make(teacher, batch.x);
  let       match = mean(got * want);
  let       lr = 1e-2 * batch.step;
  loss      mean((got - stop_gradient(want) + center) ** 2);
  optimizer AdamW(lr = lr);
  clip_grad_norm 0.5;
  log       match, grad_norm, lr;
  update    teacher = 0.9 * teacher + 0.1 * model;
  update    center = 0.9 * center + 0.1 * mean(want, 0);
  update    seen = seen + 1;
  steps     7;
}
";

/// A critic and a generator that it teaches, each with its own optimizer.
const TWO: &str = "
train adversarial {
  model     Net;
  data      d = columns(\"d.safetensors\");
  batch     x: f32[B, D];
  state     avg = model for gen_*;
  state     moves: f32 = zeros;
  steps     7;
  step critic every 2 from 1 {
    let       fake = make(model, batch.x) @ model.critic_w;
    let       gap = mean(fake - batch.x @ model.critic_w);
    loss      gap + mean(fake ** 2);
    optimizer AdamW(lr = 1e-2 * batch.step) for critic_*;
    clip_grad_norm 0.1;
    log       gap, grad_norm;
  }
  step gen from 2 {
    let       from = make(model, batch.x);
    loss      -mean(from @ model.critic_w);
    optimizer AdamW(lr = 1e-2) for gen_*;
    clip_grad_norm 0.1 for gen_w;
    clip_grad_norm 0.2 for gen_b;
    update    avg = 0.9 * avg + 0.1 * model;
    update    moves = moves + mean(abs(make(model, batch.x) - from));
  }
}
";

/// The trainer of `train` on a file of its own, with the edit `more`.
fn trainer(train: &str, more: (&str, &str)) -> Trainer {
    static MADE: AtomicUsize = AtomicUsize::new(0);
    let dir = dir(&format!("parts-data-{}", MADE.fetch_add(1, Relaxed)));
    let x = (0..13 * 4).map(|i| ((i * i) as f32 * 0.37).sin());
    let rows: Vec<i32> = (0..13).map(|i| i % 4).collect();
    let file = [f32s("x", &[13, 4], x), i32s("row", &rows)];
    write(&dir.join("d.safetensors"), &file);
    assert!(train.contains(more.0));
    let src = format!("{MODEL}{}", train.replacen(more.0, more.1, 1));
    let m = frugl_front::compile(&src).unwrap_or_else(|e| panic!("{}", e[0].message));
    Trainer::new(&m, &dir, None).unwrap()
}

type Ran = (Vec<Log>, Env<f32>);

fn interp(t: &Trainer, o: RunOptions) -> Ran {
    let mut logs = Vec::new();
    let run = t.run::<f32>(o, |l| logs.push(l.clone())).unwrap();
    (logs, run.env)
}

fn compiled(t: &Trainer, opts: &COptions, device: Device, o: RunOptions) -> Ran {
    let c = t.build_native(opts, device, || {}).unwrap();
    let mut logs = Vec::new();
    let run = t.run_c(&c, o, |l| logs.push(l.clone())).unwrap();
    (logs, run.env)
}

fn same(a: &Ran, b: &Ran) {
    assert_eq!(a.0, b.0);
    assert_eq!(a.1.params, b.1.params);
    assert_eq!(a.1.states, b.1.states);
}

/// Every number of the two logs is close.
fn close(a: &[Log], b: &[Log]) {
    let all = |l: &[Log]| -> Vec<f64> {
        l.iter()
            .flat_map(|l| std::iter::once(l.loss).chain(l.named.iter().map(|n| n.1)))
            .collect()
    };
    let (a, b) = (all(a), all(b));
    assert_eq!(a.len(), b.len());
    for (x, y) in a.iter().zip(&b) {
        assert!((x - y).abs() < 1e-5, "{x} against {y}");
    }
}

/// No edit.
const SAME: (&str, &str) = ("", "");

fn state<'e>(t: &Trainer, env: &'e Env<f32>, name: &str) -> &'e [f32] {
    let i = (t.step.states.iter()).position(|s| s.name == name);
    &env.states[i.unwrap()].data
}

#[test]
fn c_gives_the_bits_of_the_interpreter() {
    if !have_cc() {
        return;
    }
    for train in [TEACHER, TWO] {
        let t = trainer(train, SAME);
        let want = interp(&t, RunOptions::new(7, 3));
        same(
            &compiled(&t, &portable(), Device::Cpu, RunOptions::new(7, 3)),
            &want,
        );
        // A session steps the same way.
        let mut s = Session::<f32>::new(trainer(train, SAME), 3).unwrap();
        let logs: Vec<Log> = (0..7).map(|_| s.step().unwrap()).collect();
        assert_eq!(logs, want.0);
        let cuda = compiled(
            &t,
            &COptions::default(),
            Device::CudaEmulated,
            RunOptions::new(7, 3),
        );
        close(&cuda.0, &want.0);
    }
}

/// The updates run once in a step of several batches, so none may read one.
#[test]
fn several_batches_make_one_step() {
    let steps = ("steps     7;", "steps 7; accumulate 2;");
    let src = format!("{MODEL}{}", TEACHER.replacen(steps.0, steps.1, 1));
    let e = frugl_front::compile(&src).unwrap_err();
    assert!(e[0].message.contains("several batches"), "{}", e[0].message);
    if have_cc() {
        let center = "  update    center = 0.9 * center + 0.1 * mean(want, 0);\n";
        let train = TEACHER.replace(center, "").replacen(steps.0, steps.1, 1);
        let t = trainer(&train, SAME);
        let want = interp(&t, RunOptions::new(7, 3));
        assert_eq!(state(&t, &want.1, "seen"), [7.0; 2]);
        same(
            &compiled(&t, &portable(), Device::Cpu, RunOptions::new(7, 3)),
            &want,
        );
    }
}

/// Each `clip_grad_norm` divides by the norm of its own params, and the log has
/// the norm of all of them before that.
#[test]
fn each_clip_has_its_own_norm() {
    const SGD: &str = "
optimizer SGD(lr: f32) { step(p, g, t) { p = p - lr * g; } }
train t {
  model Net;
  data d = columns(\"d.safetensors\");
  batch x: f32[B, D];
  loss mean((make(model, batch.x) @ model.critic_w - 1.0) ** 2);
  optimizer SGD(lr = 1.0);
  log grad_norm;
  steps 1;
}
";
    let step = |clip: &str| {
        let t = trainer(SGD, ("  steps", clip));
        let run = |k| {
            let mut norm = 0.0;
            let run = t.run::<f64>(RunOptions::new(k, 3), |l| norm = l.named[0].1);
            (run.unwrap().env.params, norm)
        };
        let ((start, _), (end, norm)) = (run(0), run(1));
        let moved = start.iter().zip(&end).map(|(a, b)| {
            let (a, b) = (&a.as_ref().unwrap().data, &b.as_ref().unwrap().data);
            a.iter().zip(b).map(|(a, b)| a - b).collect::<Vec<f64>>()
        });
        (moved.collect::<Vec<_>>(), norm)
    };
    let norm = |v: &[&Vec<f64>]| -> f64 {
        let squares = v.iter().flat_map(|v| v.iter()).map(|x| x * x);
        squares.sum::<f64>().sqrt()
    };
    let (g, all) = step("  steps");
    assert!((norm(&g.iter().collect::<Vec<_>>()) - all).abs() < 1e-6);
    let (clipped, same) =
        step("  clip_grad_norm 0.01 for gen_*; clip_grad_norm 100.0 for critic_w; steps");
    assert!((all - same).abs() < 1e-12);
    let gen_norm = norm(&[&g[0], &g[1]]);
    for (i, by) in [0.01 / (gen_norm + 1e-6), 0.01 / (gen_norm + 1e-6), 1.0]
        .into_iter()
        .enumerate()
    {
        for (a, b) in clipped[i].iter().zip(&g[i]) {
            assert!((a - b * by).abs() < 1e-9, "{a} against {b} * {by}");
        }
    }
}

/// The check of frugl's own work starts each step with the states that the one
/// before it left, also with one that the next loss reads.
#[test]
fn the_self_check_knows_the_states() {
    const LEVEL: &str = "
train t {
  model     Net;
  data      d = columns(\"d.safetensors\");
  batch     x: f32[B, D];
  state     level: f32 = zeros;
  let       got = make(model, batch.x) @ model.critic_w;
  loss      mean((got - level * batch.x) ** 2);
  optimizer AdamW(lr = 1e-2);
  update    level = level + mean(batch.x ** 2);
  steps     7;
}
";
    for train in [TEACHER, TWO, LEVEL] {
        let src = format!("{MODEL}{train}");
        let m = frugl_front::compile(&src).unwrap();
        let options = frugl_train::step_options(m.train.as_ref().unwrap());
        let step = m.step.as_ref().unwrap();
        let step = build_step(&m.graph, "loss", step, &options, Weights::F32).unwrap();
        let like = frugl_plan::fit(&step, None, frugl_plan::Allow::default()).unwrap();
        let done = check_program(&src, Weights::F32, &like, None).unwrap();
        assert!(done.gradients > 0 && done.gradients == done.trained);
    }
}

/// An average follows the params as its `update` says, and a copy starts as the
/// params do.
#[test]
fn an_average_follows_the_params() {
    let t = trainer(TEACHER, SAME);
    let mut want: Vec<Vec<f32>> = Vec::new();
    for k in 0..=3 {
        let (_, env) = interp(&t, RunOptions::new(k, 3));
        let params = ["gen_w", "gen_b", "critic_w"];
        for (i, name) in params.iter().enumerate() {
            let now = &env.params[i].as_ref().unwrap().data;
            if k == 0 {
                want.push(now.clone());
            } else {
                let pairs = want[i].iter_mut().zip(now);
                pairs.for_each(|(a, p)| *a = 0.9 * *a + 0.1 * p);
            }
            let got = state(&t, &env, &format!("teacher.{name}"));
            for (a, b) in got.iter().zip(&want[i]) {
                assert!((a - b).abs() < 1e-6, "{name} at step {k}: {a} against {b}");
            }
        }
        assert_eq!(state(&t, &env, "seen"), [k as f32; 2]);
    }
}

/// Each block runs in its own steps and its optimizer counts only those.
#[test]
fn a_block_runs_in_its_steps() {
    let t = trainer(TWO, SAME);
    let (logs, env) = interp(&t, RunOptions::new(7, 3));
    for l in &logs {
        let has = |n: &str| l.named.iter().any(|x| x.0 == n);
        assert_eq!(has("critic.gap"), l.step % 2 == 1, "{l:?}");
        assert_eq!(t.has_loss(l.step), l.step % 2 == 1);
        assert_eq!(has("gen"), l.step >= 2, "{l:?}");
    }
    // `moves` compares the params before and after the step.
    assert!(state(&t, &env, "moves")[0] > 0.0);
    // Only the params of its `for` move.
    let one = interp(&t, RunOptions::new(1, 3)).1;
    let start = interp(&t, RunOptions::new(0, 3)).1;
    assert_eq!(one.params[0], start.params[0]);
    assert_ne!(one.params[2], start.params[2]);
}

#[test]
fn a_run_goes_on_with_its_states() {
    for train in [TEACHER, TWO] {
        let t = trainer(train, SAME);
        let whole = interp(&t, RunOptions::new(7, 3));
        let half = interp(&t, RunOptions::new(4, 3));
        let file = dir(&format!("parts-{}", train.len())).join("half.ck");
        t.checkpoint(half.1, 4).unwrap().write(&file).unwrap();
        let o = || RunOptions {
            resume: Some(Checkpoint::read(&file).unwrap()),
            ..RunOptions::new(3, 3)
        };
        let rest = interp(&t, o());
        // The loss of a step without one is that of a step before, which a new
        // process does not know.
        for (a, b) in rest.0.iter().zip(&whole.0[4..]) {
            assert_eq!(a.named, b.named);
            assert!(!t.has_loss(a.step) || a.loss == b.loss);
        }
        assert_eq!(rest.1.params, whole.1.params);
        assert_eq!(rest.1.states, whole.1.states);
        if have_cc() {
            let c = compiled(&t, &portable(), Device::Cpu, o());
            assert_eq!(c.1.params, whole.1.params);
            assert_eq!(c.1.states, whole.1.states);
        }
    }
}

/// A file of weights gives a state its start value, and the copy of a
/// checkpoint can go into one.
#[test]
fn states_go_to_a_file_and_back() {
    let t = trainer(TEACHER, SAME);
    let (_, env) = interp(&t, RunOptions::new(3, 3));
    let center = state(&t, &env, "center").to_vec();
    let teacher = state(&t, &env, "teacher.gen_b").to_vec();
    let dir = dir(&format!("parts-{}", TEACHER.len()));
    let (ck, out) = (dir.join("three.ck"), dir.join("three.safetensors"));
    t.checkpoint(env, 3).unwrap().write(&ck).unwrap();
    let saved = t.load_states(&ck, Some("teacher")).unwrap();
    t.write_safetensors(&saved, &out, false).unwrap();
    let from = t.load_from(&out).unwrap();
    let b = from.iter().find(|p| p.name == "gen_b").unwrap();
    assert_eq!(b.data.to_f32()[..], teacher[..]);
    let o = || RunOptions {
        from: Some(from.clone()),
        ..RunOptions::new(0, 0)
    };
    assert_eq!(state(&t, &interp(&t, o()).1, "center"), center);
    if have_cc() {
        let c = compiled(&t, &portable(), Device::Cpu, o());
        assert_eq!(state(&t, &c.1, "center"), center);
        assert_eq!(state(&t, &c.1, "teacher.gen_b"), teacher);
    }
    // A run from the checkpoint itself goes on with both.
    let avg = state(
        &t,
        &t.restore::<f32>(Checkpoint::read(&ck).unwrap()).unwrap(),
        "teacher.gen_w",
    )
    .to_vec();
    let from = t.open_from(&ck).unwrap().read_all().unwrap();
    let o = || RunOptions {
        from: Some(from.clone()),
        ..RunOptions::new(0, 0)
    };
    let (_, env) = interp(&t, o());
    assert_eq!(state(&t, &env, "center"), center);
    assert_eq!(state(&t, &env, "teacher.gen_w"), avg);
    if have_cc() {
        let c = t.build_native(&portable(), Device::Cpu, || {}).unwrap();
        let params = t.open_from(&ck).unwrap();
        let run = t
            .train_from(&c, params, RunOptions::new(0, 0), |_| ())
            .unwrap();
        assert_eq!(run.into_run().env.states, env.states);
    }
    let none = t.load_states(&ck, Some("center")).unwrap_err();
    assert!(none.contains("no copy of its params `center`"), "{none}");
}

/// The arena holds what `frugl plan` counts, and a budget holds for every graph.
#[test]
fn the_plan_counts_every_graph() {
    for train in [TEACHER, TWO] {
        let mut t = trainer(train, SAME);
        let fit = t.fit_for(None, Target::Cpu).unwrap();
        let run = t.plan_run(&fit, None, false).unwrap();
        assert!(run.part_bytes.0 > 0);
        let total = run.total_bytes();
        if have_cc() {
            let c = t.build_native(&portable(), Device::Cpu, || {}).unwrap();
            // The arena starts with 64 bytes that no plan counts.
            assert_eq!(c.arena_bytes as u64, total + 64);
        }
        let mut t = trainer(train, SAME);
        let e = t.fit_for(Some(total / 4), Target::Cpu).unwrap_err();
        assert!(e.to_string().contains("does not fit"), "{e}");
        // The budget that it names is enough for all of them.
        let frugl_plan::FitError::TooBig { best, more, .. } = e else {
            panic!("it does not fit");
        };
        assert!(more.iter().all(|m| m.0.optimizer.is_none()));
        let mut t = trainer(train, SAME);
        t.fit_for(Some(best.total_bytes()), Target::Cpu).unwrap();
    }
}

/// Metal, Vulkan and the browser get the text of every graph.
#[test]
fn every_graph_becomes_kernels() {
    let options = frugl_codegen_c::Options {
        name: "step".into(),
        emit_main: false,
        driver_scalars: Vec::new(),
        split: None,
    };
    for train in [TEACHER, TWO] {
        let m = frugl_front::compile(&format!("{MODEL}{train}")).unwrap();
        let (step, parts) = graphs(&m, Weights::F32).unwrap();
        for g in std::iter::once(&step).chain(parts.iter().map(|p| &p.graph)) {
            let p = schedule_for(g, Target::Gpu).unwrap();
            let layout = frugl_plan::plan_for(&p, Target::Gpu).layout;
            let metal = frugl_codegen_metal::emit(&p, &layout, &options).unwrap();
            assert!(metal.files.iter().any(|f| f.1.contains("kernel void")));
            let gpu = frugl_codegen_wgsl::emit(&p, &layout);
            assert!(!gpu.pipelines.is_empty());
            let slots = gpu.kernels.iter().map(|k| k.at.len()).max().unwrap();
            for text in &gpu.pipelines {
                let text = format!("{}{text}", prelude(slots));
                assert!(!spirv::compile(&text, None).is_empty());
            }
        }
    }
}

/// The norm in the log is that of the whole gradient, which the last batch has.
#[test]
fn several_batches_log_one_norm() {
    let train = "
train t {
  model Net;
  data d = columns(\"d.safetensors\");
  batch x: f32[B, D];
  loss mean((make(model, batch.x) @ model.critic_w - 1.0) ** 2);
  optimizer AdamW(lr = 0.0);
  log grad_norm;
  accumulate 3;
  steps 1;
}
";
    let t = trainer(train, SAME);
    let all = interp(&t, RunOptions::new(1, 3));
    // `m` of AdamW after one step is a tenth of the gradient.
    let m = |s: &&frugl_ir::StateInfo| s.name.starts_with("m.");
    let m = t
        .step
        .states
        .iter()
        .filter(m)
        .flat_map(|s| state(&t, &all.1, &s.name));
    let norm = m
        .map(|x| (f64::from(*x) * 10.0).powi(2))
        .sum::<f64>()
        .sqrt();
    let logged = all.0[0].named[0].1;
    assert!((logged - norm).abs() < 1e-5, "{logged} against {norm}");
    if have_cc() {
        let c = compiled(&t, &portable(), Device::Cpu, RunOptions::new(1, 3));
        assert_eq!(c.0, all.0);
    }
}

/// A later block whose params become NaN ends the run as the first one does, and
/// the look for the value finds it there.
#[test]
fn a_block_that_breaks_ends_the_run() {
    let edit = ("-mean(from @", "mean(sqrt(-abs(from)) @");
    let t = trainer(TWO, edit);
    let mut losses = Vec::new();
    let run = t.run::<f32>(RunOptions::new(7, 3), |l| losses.push(l.loss));
    assert!(t.is_broken(&run.unwrap().env) && losses.len() == 2);
    if have_cc() {
        let c = t.build_native(&portable(), Device::Cpu, || {}).unwrap();
        let mut run = t.train_c(&c, RunOptions::new(7, 3), |_| ()).unwrap();
        assert!(run.is_broken() && run.losses.len() == 2);
    }
    let src = format!("{MODEL}{}", TWO.replacen(edit.0, edit.1, 1));
    let mut env = interp(&t, RunOptions::new(1, 3)).1;
    let found = t.explain(&mut env, 3, 1, 2, &losses, &src, &|| Ok(()));
    let e = found.unwrap();
    assert!(
        e.message.starts_with("step 2: `sqrt` of -"),
        "{}",
        e.message
    );
}

/// A state with random values starts a run from a file with values of its own.
#[test]
fn a_random_state_starts_beside_given_params() {
    let t = trainer(TEACHER, ("f32[D] = zeros", "f32[D] = normal(1.0)"));
    let params = t.checkpoint(Env::<f32>::new(&t.step, 1), 0).unwrap().params;
    let o = |seed| RunOptions {
        from: Some(params.clone()),
        ..RunOptions::new(0, seed)
    };
    let center = |seed| state(&t, &interp(&t, o(seed)).1, "center").to_vec();
    assert!(center(1) == center(1) && center(1) != center(2));
    if have_cc() {
        let c = compiled(&t, &portable(), Device::Cpu, o(1));
        assert_eq!(state(&t, &c.1, "center"), center(1));
    }
}

/// A later block whose loss is NaN counts as a broken loss of the run, also if
/// its gradient stays finite. The log keeps the loss of the first block.
#[test]
fn a_block_with_a_loss_of_nan_shows_in_the_run() {
    let edit = ("-mean(from @", "log(3.5 - batch.step) * 0.0 - mean(from @");
    let t = trainer(TWO, edit);
    let mut logs = Vec::new();
    let run = t.run::<f32>(RunOptions::new(7, 3), |l| logs.push(l.clone()));
    let run = run.unwrap();
    assert!(!t.is_broken(&run.env) && logs.iter().all(|l| l.loss.is_finite()));
    let broke = run.losses.iter().position(|l| !l.is_finite());
    assert_eq!((broke, logs.len()), (Some(3), 7));
    assert!(t.has_update("avg.gen_w") && t.has_update("moves") && !t.has_update("m.gen_w"));
}

/// A value that one graph of a step only carries to the next one is in no
/// checkpoint, also one that is no f32. The run goes on with the same bits.
#[test]
fn a_carried_value_is_not_saved() {
    let train = "
train t {
  model Net;
  data d = columns(\"d.safetensors\");
  batch x: f32[B, D], row: i32[B];
  state slow = model;
  state usual: f32[D] = zeros;
  loss mean((make(model, batch.x) @ model.critic_w - 1.0) ** 2);
  optimizer AdamW(lr = 1e-2);
  update slow = where(mean(batch.x) > 0.0, 0.9 * slow + 0.1 * model, slow);
  update usual = 0.9 * usual + 0.1 * mean(model.gen_w[batch.row], 0);
  steps 7;
}
";
    let t = trainer(train, SAME);
    let carried: Vec<_> = (t.step.states.iter())
        .filter(|s| s.name.contains(".keep."))
        .map(|s| s.ty.dtype)
        .collect();
    use frugl_ir::DType;
    assert!(
        carried.contains(&DType::Bool) && carried.contains(&DType::I32),
        "{carried:?}"
    );
    let ck = dir("parts-carried").join("four.ck");
    let whole = interp(&t, RunOptions::new(7, 3));
    let (_, env) = interp(&t, RunOptions::new(4, 3));
    t.checkpoint(env, 4).unwrap().write(&ck).unwrap();
    let o = || RunOptions {
        resume: Some(Checkpoint::read(&ck).unwrap()),
        ..RunOptions::new(3, 3)
    };
    let on = |name: &str| state(&t, &whole.1, name).to_vec();
    let go = |ran: Ran| {
        assert_eq!(ran.0, whole.0[4..]);
        assert_eq!(ran.1.params, whole.1.params);
        for name in ["usual", "slow.gen_w"] {
            assert_eq!(state(&t, &ran.1, name), on(name));
        }
    };
    go(interp(&t, o()));
    if have_cc() {
        go(compiled(&t, &portable(), Device::Cpu, o()));
    }
}

/// A run that goes on waits for the first loss of a block that has an `every`.
/// Until then no loss is NaN.
#[test]
fn a_loss_that_is_not_known_yet_is_not_broken() {
    let train = "
train t {
  model Net;
  data d = columns(\"d.safetensors\");
  batch x: f32[B, D];
  steps 9;
  step gen every 5 from 1 {
    loss -mean(make(model, batch.x) @ model.critic_w);
    optimizer AdamW(lr = 1e-2) for gen_*;
  }
  step critic {
    loss mean((make(model, batch.x) @ model.critic_w) ** 2);
    optimizer AdamW(lr = 1e-2) for critic_*;
  }
}
";
    let t = trainer(train, SAME);
    let ck = dir("parts-known").join("seven.ck");
    let (_, env) = interp(&t, RunOptions::new(7, 3));
    t.checkpoint(env, 7).unwrap().write(&ck).unwrap();
    let o = || RunOptions {
        resume: Some(Checkpoint::read(&ck).unwrap()),
        ..RunOptions::new(5, 3)
    };
    let losses = t.run::<f32>(o(), |_| ()).unwrap().losses;
    assert!(losses.iter().all(|l| l.is_finite()), "{losses:?}");
    if have_cc() {
        let c = t.build_native(&portable(), Device::Cpu, || {}).unwrap();
        let losses = t.run_c(&c, o(), |_| ()).unwrap().losses;
        assert!(losses.iter().all(|l| l.is_finite()), "{losses:?}");
    }
}

/// A step that only the batch and the params before it change a state in has one
/// graph with work. Two devices refuse it all the same, and they refuse a `log`.
#[test]
fn two_devices_refuse_a_state_and_a_log() {
    let plain = "
train t {
  model Net;
  data d = columns(\"d.safetensors\");
  batch x: f32[B, D];
  let got = make(model, batch.x) @ model.critic_w;
  let size = mean(got);
  loss mean((got - 1.0) ** 2);
  optimizer AdamW(lr = 1e-2);
  MORE
  steps 7;
}
";
    for (more, error) in [
        (
            "accumulate 2; log size;",
            "a step with a `log` line trains on one device",
        ),
        (
            "accumulate 2; log grad_norm;",
            "a step with a `log` line trains on one device",
        ),
        (
            "state usual: f32[D] = zeros; let x = mean(batch.x, 0); update usual = 0.9 * usual + 0.1 * x;",
            "a step with `state` or several `step` blocks trains on one device",
        ),
    ] {
        let mut t = trainer(plain, ("MORE", more));
        t.devices = 2;
        let e = t.build_native(&portable(), Device::CudaEmulated, || {});
        assert_eq!(e.map(|_| ()).unwrap_err(), error);
    }
}
