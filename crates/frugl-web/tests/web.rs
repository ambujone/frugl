//! The web session, driven through the C ABI the page calls, against the
//! native training loop.

use frugl_train::{RunOptions, Sampling, Trainer};
use frugl_web::abi::*;
use std::path::Path;

const TINY: &str = include_str!("../../../examples/tiny/tiny.frugl");
const RHYMES: &str = include_str!("../../../examples/tiny/rhymes.txt");
const VAL: &str = include_str!("../../../examples/tiny/rhymes_val.txt");

/// The shipped program with one layer, 16 channels and smaller batches,
/// evaluated every 5 steps, so that the test stays fast in debug builds.
fn program() -> String {
    let mut src = TINY.to_string();
    for (from, to) in [
        ("const C = 32;", "const C = 16;"),
        ("const L = 2; ", "const L = 1; "),
        ("const B = 8; ", "const B = 4; "),
        ("const T = 16;", "const T = 8;"),
        ("eval      every 50 on val", "eval      every 5 on val"),
    ] {
        assert!(src.contains(from), "tiny.frugl no longer has `{from}`");
        src = src.replacen(from, to, 1);
    }
    src
}

fn text() -> String {
    let s = unsafe { std::slice::from_raw_parts(frugl_text_ptr(), frugl_text_len()) };
    String::from_utf8(s.to_vec()).unwrap()
}

fn new(src: &str, data: &str, seed: u32) -> *mut frugl_web::Web {
    unsafe { frugl_new(src.as_ptr(), src.len(), data.as_ptr(), data.len(), seed) }
}

#[test]
fn steps_match_the_native_interpreter() {
    let src = program();
    let m = frugl_front::compile(&src).unwrap();
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples/tiny");
    let t = Trainer::new(&m, &dir, None).unwrap();
    let mut logs = Vec::new();
    let run = t
        .run::<f32>(&RunOptions::new(12, 3), |l| logs.push((l.loss, l.val)))
        .unwrap();

    let w = new(&src, &format!("{RHYMES}\0{VAL}"), 3);
    assert!(!w.is_null(), "{}", text());
    for (k, &(loss, val)) in logs.iter().enumerate() {
        assert_eq!(unsafe { frugl_step(w) }, 0, "{}", text());
        assert_eq!(frugl_loss(), loss, "step {}", k + 1);
        assert_eq!(val.unwrap_or(f64::NAN).to_bits(), frugl_val().to_bits());
    }

    let s = Sampling {
        prompt: "mary ".into(),
        tokens: 40,
        temperature: 0.8,
        seed: 5,
    };
    let p = s.prompt.as_bytes();
    assert_eq!(
        unsafe { frugl_sample(w, p.as_ptr(), p.len(), 40, 0.8, 5) },
        0
    );
    assert_eq!(text(), t.sample(&run.env, &s).unwrap());

    unsafe { frugl_info(w) };
    assert_eq!(
        text(),
        r#"{"params":4080,"vocab":30,"batch":[4,8],"tokens":3594,"steps":200,"eval_every":5}"#
    );
    unsafe { frugl_drop(w) };
}

fn plan(src: &str, data: &str, budget: &str) -> (i32, String) {
    let status = unsafe {
        frugl_plan(
            src.as_ptr(),
            src.len(),
            data.as_ptr(),
            data.len(),
            budget.as_ptr(),
            budget.len(),
        )
    };
    (status, text())
}

/// The page's plan is the report that `frugl plan` prints for the shipped
/// program: one that fits, and the one that says why 100 KB is too small.
#[test]
fn plan_reports_the_budget() {
    let data = format!("{RHYMES}\0{VAL}");
    let (status, report) = plan(TINY, &data, "");
    assert_eq!(status, 0, "{report}");
    for line in [
        "training step with AdamW\n",
        "param and optimizer state updates: 84 of 84 written in place\n",
        "total planned          1.66 MiB  (1742208 bytes)\n",
        "budget 64.00 MiB: fits, 62.34 MiB to spare\n",
    ] {
        assert!(report.contains(line), "no `{line}` in {report}");
    }

    let (status, report) = plan(TINY, &data, "1 MiB");
    assert_eq!(status, 0, "{report}");
    assert!(
        report.contains("budget 1.00 MiB: fits, 30.62 KiB to spare\n"),
        "{report}"
    );
    assert!(
        report.contains("recomputed in the backward pass: cheap ops in layers 0-1\n"),
        "{report}"
    );

    let (status, report) = plan(TINY, &data, "100KB");
    assert_eq!(status, 0, "{report}");
    assert!(
        report.contains(
            "training step does not fit: budget 97.66 KiB, smallest plan 580.38 KiB, \
             over by 482.72 KiB"
        ),
        "{report}"
    );
    let (status, report) = plan(TINY, &data, "594304");
    assert_eq!(status, 0, "{report}");
    assert!(
        report.contains("budget 580.38 KiB: fits, 0 B to spare\n"),
        "{report}"
    );

    assert_eq!(
        plan(TINY, &data, "2G"),
        (
            1,
            "bad budget `2G`: unit `G` is ambiguous, use GiB (binary) or GB (SI)".into()
        )
    );
    let (status, error) = plan("model {", &data, "");
    assert_eq!(status, 1);
    assert!(error.contains("program.frugl:1:"), "{error}");
}

#[test]
fn errors_come_back_as_text() {
    let w = new("model {", "", 0);
    assert!(w.is_null());
    assert!(text().contains("program.frugl:1:"), "{}", text());

    let w = new(&program(), RHYMES, 0);
    assert!(w.is_null());
    assert_eq!(text(), "the train block has 2 data sources, got 1 texts");

    let w = new(&program(), &format!("{RHYMES}\0{VAL}"), 0);
    let p = "MARY";
    assert_eq!(
        unsafe { frugl_sample(w, p.as_ptr(), p.len(), 4, 1.0, 0) },
        1
    );
    assert_eq!(text(), "the prompt has 'M', which is not in the vocabulary");
    unsafe { frugl_drop(w) };
}
