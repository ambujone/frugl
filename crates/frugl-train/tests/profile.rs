//! Steps whose kernels are timed: they train as the normal step does and
//! their times belong to lines of the program.

#[path = "../../frugl-codegen-c/tests/support/tools.rs"]
mod tools;

use frugl_ir::{DType, Phase, Span};
use frugl_train::{COptions, RunOptions, Trainer};
use tools::have_cc;

const TEXT: &str = "one two three four five six seven eight nine ten\n";

fn options(profile: bool) -> COptions {
    COptions {
        portable_gemm: true,
        profile,
        ..COptions::default()
    }
}

/// A timed step gives the bits of the normal one, also with steps for short
/// rows and values stored in fewer bits.
#[test]
fn timed_steps_train_like_the_normal_one() {
    if !have_cc() {
        return eprintln!("skipped, no `cc` found");
    }
    let questions = include_str!("../../../examples/questions/questions.frugl")
        .replace("const LOOK_BACK = 64;", "const LOOK_BACK = 32;")
        .replace("const BATCH = 8;", "const BATCH = 3;")
        .replace("const WIDTH = 64;", "const WIDTH = 16;");
    let pairs = "a > b\nab > c\nb > ab\nabc > cab\naab > bba\ncapital of peru > lima\n\
                 capital of france > paris\na > c\nthe number after eight > nine\nc > a\n";
    let tiny = include_str!("../../../examples/tiny/tiny.frugl");
    for (src, texts, budget) in [
        (&questions[..], &[pairs][..], None),
        (tiny, &[&TEXT.repeat(9), &TEXT.repeat(9)], Some(640 << 10)),
    ] {
        let m = frugl_front::compile(src).unwrap();
        let mut t = Trainer::from_texts(&m, texts).unwrap();
        if budget.is_some() {
            t.allow = frugl_plan::Allow {
                activations: Some(DType::BF16),
                optimizer: Some(DType::I8),
            };
        }
        let fit = t.fit(budget).unwrap();
        if budget.is_some() {
            assert!(fit.lowered.is_some() && fit.quantized.is_some());
        } else {
            assert!(t.add_short_steps(&m, &fit, u64::MAX).unwrap().len() > 1);
        }
        let run = |profile| {
            let c = t.build_c(&options(profile)).unwrap();
            t.run_c(&c, RunOptions::new(12, 3), |_| {}).unwrap()
        };
        let (want, got) = (run(false), run(true));
        assert_eq!(got.losses, want.losses);
        assert_eq!(got.env.params, want.env.params);
        assert_eq!(got.env.states, want.env.states);
    }
}

/// Each line of the model has a time in both directions. The ops of a part
/// that comes with frugl belong to the line that calls it. A sum computes
/// the ops it reads in its own loop, so its time names their lines too.
#[test]
fn times_belong_to_lines_of_the_program() {
    if !have_cc() {
        return eprintln!("skipped, no `cc` found");
    }
    let src = "const B = 2; const T = 4; const V = 32;
model M { param w: f32[V, V] = normal(0.02); param z: f32[V, V] = normal(0.02); }
fn forward(m: M, idx: i32[B, T]) -> f32[B, T, V] {
  let x = m.w[idx];
  let a = x * x;
  let y = x + sum(a, -1, keep);
  return attention(y, y, y, 2) @ m.z;
}
train t {
  model M;
  data train = tokens(\"a.txt\", B, T);
  loss mean(cross_entropy(forward(model, batch.idx), batch.tgt));
  optimizer AdamW(lr = 0.1);
  freeze z;
}
";
    let m = frugl_front::compile(src).unwrap();
    let t = Trainer::from_texts(&m, &[TEXT]).unwrap();
    let c = t.build_c(&options(true)).unwrap();
    assert!(t.step.params[1].ty.dtype != DType::F32);
    let run = t.train_c(&c, RunOptions::new(4, 3), |_| {}).unwrap();
    let spent = run.spent();
    // The time outside the kernels has no line and no direction.
    assert!(spent[0].spans.is_empty() && spent[0].phase.is_none());
    assert!(spent[1..].iter().all(|s| s.phase.is_some()));
    // The time is that of the kernels, not all outside of them.
    for phase in [Phase::Forward, Phase::Backward, Phase::Update] {
        let of = spent.iter().filter(|s| s.phase == Some(phase));
        let time: std::time::Duration = of.map(|s| s.time).sum();
        assert!(time > std::time::Duration::ZERO, "{phase:?}: {spent:?}");
    }
    // A mean of the steps after the first, so all together less than those.
    let steps: std::time::Duration = run.times[1..].iter().sum();
    let sum: std::time::Duration = spent.iter().map(|s| s.time).sum();
    assert!(sum > std::time::Duration::ZERO && sum * 3 <= steps);
    let text = |s: &Span| &src[s.lo as usize..s.hi as usize];
    let has = |phase, start: &str| {
        let mut of = spent.iter().filter(|s| s.phase == Some(phase));
        of.any(|s| s.spans.iter().any(|s| text(s).starts_with(start)))
    };
    assert!(has(Phase::Forward, "attention(y, y, y, 2)"));
    assert!(has(Phase::Backward, "attention(y, y, y, 2)"));
    assert!(has(Phase::Update, "AdamW"));
    // The frozen `z` is kept in bf16. Reading it is part of the product.
    let product = "attention(y, y, y, 2) @ m.z";
    assert!(spent.iter().any(|s| s.spans.iter().map(text).eq([product])));
    let joined = |s: &frugl_train::Spent| s.spans.iter().map(text).collect::<Vec<_>>();
    let rows: Vec<Vec<&str>> = spent.iter().map(joined).collect();
    assert!(
        rows.contains(&vec!["x * x", "sum(a, -1, keep)"]),
        "{rows:?}"
    );

    let plain = t.build_c(&options(false)).unwrap();
    let run = t.train_c(&plain, RunOptions::new(1, 3), |_| {}).unwrap();
    assert!(run.spent().is_empty());
}
