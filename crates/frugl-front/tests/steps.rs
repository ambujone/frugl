//! The `state`, `let`, `log`, `update` and `step` lines of a `train` block.

use frugl_front::{compile, format, parse, print, render_all};

const PROGRAM: &str = "const B = 3;
const D = 4;

model Net {
  param gen_w:    f32[D, D] = uniform(0.2);
  param gen_b:    f32[D]    = zeros;
  param critic_w: f32[D, D] = normal(0.2);
}

fn make(m: Net, x: f32[B, D]) -> f32[B, D] {
  return tanh(x @ m.gen_w + m.gen_b);
}

";

const TEACHER: &str = "train t {
  model     Net;
  data      d = columns(\"d.safetensors\");
  batch     x: f32[B, D];
  state     teacher = model for gen_*;
  state     center: f32[D] = zeros;
  let       got = make(model, batch.x) @ model.critic_w;
  let       want = make(teacher, batch.x);
  let       match = mean(got * want);
  loss      mean((got - want + center) ** 2);
  optimizer AdamW(lr = 1e-2);
  clip_grad_norm 1.0;
  log       match, grad_norm;
  update    teacher = 0.9 * teacher + 0.1 * model;
  update    center = 0.9 * center + 0.1 * mean(want, 0);
  steps     7;
}
";

const TWO: &str = "train t {
  model     Net;
  data      d = columns(\"d.safetensors\");
  batch     x: f32[B, D];
  state     average = model for gen_*;
  steps     8;
  step critic {
    let       gap = mean(make(model, batch.x) @ model.critic_w);
    loss      gap ** 2;
    optimizer AdamW(lr = 1e-2) for critic_*;
    clip_grad_norm 0.1;
    log       gap;
  }
  step gen every 3 from 2 {
    loss      -mean(make(model, batch.x) @ model.critic_w);
    optimizer AdamW(lr = 1e-2) for gen_* with wd = 0 for gen_b;
    clip_grad_norm 0.1 for gen_w;
    clip_grad_norm 0.2 for gen_b;
    update    average = 0.9 * average + 0.1 * model;
  }
}
";

#[test]
fn the_formatter_and_the_printer_keep_them() {
    for train in [TEACHER, TWO] {
        let src = format!("{PROGRAM}{train}");
        assert_eq!(format(&src).unwrap(), src);
        let again = print(&parse(&src).unwrap());
        let (a, b) = (compile(&src).unwrap(), compile(&again).unwrap());
        assert_eq!(a.graph.nodes.len(), b.graph.nodes.len());
        assert!(a.warnings.is_empty(), "{:?}", a.warnings);
    }
}

/// A module has a graph for each `step` and one for what runs after it.
#[test]
fn a_program_without_them_is_one_graph() {
    let of = |train: &str| compile(&format!("{PROGRAM}{train}")).unwrap();
    let m = of(TEACHER);
    assert!(m.after.is_some() && m.start.is_some() && m.more.is_empty());
    let m = of(TWO);
    assert!(m.after.is_none() && m.start.is_some());
    assert_eq!(m.more.len(), 1);
    assert!(m.more[0].after.is_some());
    assert!([2, 5, 8].into_iter().all(|k| m.more[0].when.runs(k)));
    assert!([1, 3, 4, 6, 7].into_iter().all(|k| !m.more[0].when.runs(k)));
    let plain: String = (TEACHER.lines())
        .filter(|l| {
            !["  state", "  update", "  log"]
                .iter()
                .any(|w| l.starts_with(w))
        })
        .map(|l| l.replace("teacher", "model").replace(" + center", "") + "\n")
        .collect();
    assert!(of(&plain).one_graph());
}

/// `train` with its first `from` as `to` is an error that says `message`.
#[track_caller]
fn fails(train: &str, from: &str, to: &str, message: &str) {
    assert!(train.contains(from), "{from}");
    let src = format!("{PROGRAM}{}", train.replacen(from, to, 1));
    let e = match compile(&src) {
        Ok(_) => panic!("no error for: {to}"),
        Err(e) => render_all(&e, "t.frugl", &src),
    };
    assert!(e.contains(message), "want: {message}\ngot: {e}");
}

#[test]
fn a_mistake_in_a_state_says_what_to_write() {
    for (from, to, message) in [
        (
            "teacher = model for gen_*",
            "teacher = modl",
            "a state is a copy of the model, as in `state teacher = model;`, or has a type",
        ),
        ("for gen_*", "for w*", "no param of `Net` matches `w*`"),
        (
            "for gen_*",
            "for gen_w",
            "`teacher` has no copy of `gen_b`, add `gen_b` to the `for` of its `state` line",
        ),
        (
            "center: f32[D]",
            "center: i32[D]",
            "a state is f32, not i32, write `center as i32` where",
        ),
        (
            "state     center",
            "state gen_w: f32 = zeros; state     center",
            "`gen_w` is a param of `Net`, give the state another name",
        ),
        (
            "state     teacher",
            "ema teacher = model; state     teacher",
            "there is no train clause `ema`, write `state teacher = model;`",
        ),
        (
            "update    center",
            "update    match",
            "`match` is no state, declare it with a `state` line",
        ),
        (
            "update    teacher",
            "update    model",
            "`model` is no state, the optimizer updates the params",
        ),
        (
            "mean(want, 0);",
            "mean(want, 1);",
            "shape mismatch in `+`: f32[4] and f32[3]",
        ),
        (
            "update    center = 0.9 * center + 0.1 * mean(want, 0);",
            "update    center = mean(want);",
            "`center` is f32[4], its update is f32[]",
        ),
        (
            "  steps",
            "  update center = center; steps",
            "`center` has two updates in one step",
        ),
        (
            "  steps",
            "  accumulate 2; steps",
            "an update cannot read the batch, the params before the step",
        ),
    ] {
        fails(TEACHER, from, to, message);
    }
}

#[test]
fn a_mistake_in_a_let_or_a_log_says_what_to_write() {
    for (from, to, message) in [
        ("log       match", "log       got", "take its `mean`"),
        (
            "log       match",
            "log       loss",
            "the log has the loss already",
        ),
        (
            "log       match",
            "log       kl",
            "`log` prints the value of a `let`, write `let kl = ...;` in the block",
        ),
        (
            "log       match",
            "log       match, match",
            "the log has `match` already",
        ),
        (
            "let       match = mean(got * want)",
            "let       match = grad_norm",
            "it goes only in `log grad_norm;`",
        ),
        (
            "let       match",
            "let       batch",
            "`batch` is the data of the step, pick another name",
        ),
        (
            "lr = 1e-2",
            "lr = match",
            "an optimizer value can read `batch.step` and constants",
        ),
    ] {
        fails(TEACHER, from, to, message);
    }
    // The rate of a schedule has one place.
    let named = "let       rate = 1e-3 * batch.step;\n  let       half = rate / 2.0;\n  optimizer AdamW(lr = half)";
    let src = format!("{PROGRAM}{TEACHER}");
    let given = |lr: &str| {
        let m = compile(&src.replacen("optimizer AdamW(lr = 1e-2)", lr, 1)).unwrap();
        m.step.unwrap().graph.nodes.len()
    };
    assert_eq!(
        given(named),
        given("optimizer AdamW(lr = 1e-3 * batch.step / 2.0)")
    );
}

#[test]
fn a_mistake_in_a_step_says_what_to_write() {
    for (from, to, message) in [
        (
            "every 3",
            "every 0",
            "`every` must be a positive integer, got 0",
        ),
        ("step gen", "step critic", "there are two steps `critic`"),
        (
            "step critic {",
            "step critic every 2 {",
            "write another one first or `step critic every 2 from 1`",
        ),
        (
            "  steps     8;",
            "  steps     8; log gap;",
            "move this line into one of them, such as `critic`",
        ),
        (
            "  steps     8;",
            "  steps     8; let k = 1.0;",
            "move this line into one of them, such as `critic`",
        ),
        (
            "  steps     8;",
            "  steps     8; accumulate 2;",
            "`accumulate` needs a program with one `step`",
        ),
        (
            "    log       gap;",
            "    steps 8;",
            "`steps` is for the whole run, move it out of the `step` block",
        ),
        (
            "    optimizer AdamW(lr = 1e-2) for critic_*;\n",
            "",
            "step `critic` needs an `optimizer` clause",
        ),
        (
            "    loss      gap ** 2;\n",
            "",
            "step `critic` needs a `loss` clause",
        ),
        (
            "for gen_w;",
            "for gen_*;",
            "another `clip_grad_norm` has param `gen_b` already",
        ),
        (
            "with wd = 0 for gen_b",
            "with wd = 0 for critic_w",
            "this optimizer does not train param `critic_w`, add it to the `for` after `AdamW(...)`",
        ),
    ] {
        fails(TWO, from, to, message);
    }
}

#[test]
fn a_state_that_nothing_changes_gets_a_warning() {
    let update = "  update    center = 0.9 * center + 0.1 * mean(want, 0);\n";
    let m = compile(&format!("{PROGRAM}{}", TEACHER.replacen(update, "", 1))).unwrap();
    let says: Vec<&str> = m.warnings.iter().map(|w| &*w.message).collect();
    assert_eq!(
        says,
        ["no `update` changes `center`, so it keeps its start value"]
    );
}

#[test]
fn uniform_takes_the_largest_value() {
    let with = |init: &str| compile(&PROGRAM.replace("uniform(0.2)", init));
    assert!(with("uniform(1.0 / sqrt(D))").is_ok());
    for (init, message) in [
        (
            "uniform(-1.0, 1.0)",
            "`uniform` takes the largest value alone",
        ),
        ("uniform(-1.0)", "a is not negative, got -1"),
        (
            "uniform",
            "write `uniform(0.1)` for values from -0.1 to 0.1",
        ),
    ] {
        let e = with(init).map(|_| ()).unwrap_err();
        assert!(e[0].message.contains(message), "{}", e[0].message);
    }
}

#[test]
fn a_clause_that_could_do_nothing_or_something_else_is_an_error() {
    for (train, from, to, message) in [
        (
            TWO,
            "for gen_w;",
            "for critic_w;",
            "this `clip_grad_norm` names no param that the step trains",
        ),
        (
            TEACHER,
            "state     teacher = model for gen_*;",
            "state     teacher = model for gen_*;\n  state     m = model;",
            "`m` is a state of the optimizer, give this one another name",
        ),
        (
            TEACHER,
            "  steps     7;",
            "  allow     store int8 for optimizer;\n  steps     7;",
            "`store int8 for optimizer` works in a program without copies of the model",
        ),
        (
            TEACHER,
            "update    teacher = 0.9 * teacher + 0.1 * model;\n  update    center = 0.9 * center + 0.1 * mean(want, 0);",
            "accumulate 2;\n  let       r = randn(D);\n  update    center = center + r;",
            "or a `let` with random numbers",
        ),
    ] {
        fails(train, from, to, message);
    }
}

#[test]
fn a_name_that_the_step_uses_is_no_state() {
    let tiny = include_str!("../../../examples/tiny/tiny.frugl");
    for name in ["idx", "tgt"] {
        let src = tiny.replacen(
            "  steps ",
            &format!(
                "  state {name}: f32 = zeros;
  steps "
            ),
            1,
        );
        let Err(e) = compile(&src) else {
            panic!("no error for {name}")
        };
        let want = format!("`{name}` is the name of `batch.{name}`, give the state another name");
        assert!(e[0].message == want && e[0].span.lo > 0, "{}", e[0].message);
    }
    for (train, name, message) in [
        (
            TWO,
            "t",
            "the optimizer reads a number `t`, give the state another name",
        ),
        (
            TWO,
            "lr",
            "the optimizer reads a number `lr`, give the state another name",
        ),
    ] {
        let state = format!(
            "  data      d = columns(\"d.safetensors\");\n  state     {name}: f32 = zeros;"
        );
        fails(
            train,
            "  data      d = columns(\"d.safetensors\");",
            &state,
            message,
        );
    }
    let named = "  let       grad_norm = mean(got);\n  log       match, grad_norm;";
    fails(
        TEACHER,
        "  log       match, grad_norm;",
        named,
        "`grad_norm` is the norm of all gradients in the log, give this `let` another name",
    );
}

/// A param that the loss reads and no optimizer names keeps its start value.
#[test]
fn a_param_that_no_optimizer_trains_gets_a_warning() {
    let train = |edit: &str| {
        let m = compile(&format!("{PROGRAM}{}", edit)).unwrap();
        m.warnings
            .iter()
            .map(|w| w.message.clone())
            .collect::<Vec<_>>()
    };
    let one = "train t {
  model     Net;
  data      d = columns(\"d.safetensors\");
  batch     x: f32[B, D];
  steps     7;
  step critic { loss mean((make(model, batch.x) @ model.critic_w) ** 2); optimizer AdamW(lr = 1e-2) for critic_*; }
  step gen { loss -mean(make(model, batch.x) @ model.critic_w); optimizer AdamW(lr = 1e-2) for GEN; }
}
";
    assert_eq!(train(&one.replace("GEN", "gen_*")), [""; 0]);
    let left = train(&one.replace("GEN", "gen_w"));
    assert_eq!(left.len(), 1);
    assert!(left[0].starts_with("no optimizer trains param `gen_b`, so it keeps its start value"));
    let frozen = one
        .replace("GEN", "gen_w")
        .replace("  steps ", "  freeze gen_b;\n  steps ");
    assert_eq!(train(&frozen), [""; 0]);
}
