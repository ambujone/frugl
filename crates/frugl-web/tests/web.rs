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
        .run::<f32>(RunOptions::new(12, 3), |l| logs.push((l.loss, l.val)))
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

fn plans(src: &str) -> *mut frugl_web::Plans {
    unsafe { frugl_plans_new(src.as_ptr(), src.len()) }
}

fn plan(p: *mut frugl_web::Plans, budget: &str, add: u32) -> (i32, String) {
    let status = unsafe { frugl_plans_plan(p, budget.as_ptr(), budget.len(), add) };
    (status, text())
}

/// The report in the page's plan, a JSON string, with its escapes undone.
fn report(json: &str) -> String {
    let (_, r) = json.split_once(r#""report":""#).expect(json);
    r.strip_suffix("\"}")
        .unwrap()
        .replace("\\n", "\n")
        .replace("\\\"", "\"")
}

/// The page's plan has the report that `frugl plan` prints for the shipped
/// program: one that fits and the one that says why 100 KB is too small.
/// The same planner plans every budget.
#[test]
fn plan_reports_the_budget() {
    let p = plans(TINY);
    assert!(!p.is_null(), "{}", text());
    let (status, json) = plan(p, "", 0);
    assert_eq!(status, 0, "{json}");
    assert!(
        json.starts_with(r#"{"budget":67108864,"layers":2,"#),
        "{json}"
    );
    assert!(
        json.contains(r#""fits":true,"plan":{"total":1742208,"#),
        "{json}"
    );
    let r = report(&json);
    for line in [
        "training step with AdamW\n",
        "param and optimizer state updates: 84 of 84 written in place\n",
        "total planned          1.66 MiB  (1742208 bytes)\n",
        "budget 64.00 MiB: fits, 62.34 MiB to spare\n",
    ] {
        assert!(r.contains(line), "no `{line}` in {r}");
    }

    let (status, json) = plan(p, "1 MiB", 0);
    assert_eq!(status, 0, "{json}");
    assert!(json.contains(r#""cheap":[0,1],"all":[]"#), "{json}");
    let r = report(&json);
    assert!(
        r.contains("budget 1.00 MiB: fits, 30.62 KiB to spare\n"),
        "{r}"
    );
    assert!(
        r.contains("recomputed in the backward pass: cheap ops in layers 0-1\n"),
        "{r}"
    );

    let (status, json) = plan(p, "100KB", 0);
    assert_eq!(status, 0, "{json}");
    assert!(
        json.contains(r#""fits":false,"plan":{"total":594304,"#),
        "{json}"
    );
    assert!(
        report(&json).contains(
            "error: training step does not fit: budget 97.66 KiB, smallest plan 580.38 KiB, \
             over by 482.72 KiB"
        ),
        "{json}"
    );
    let (status, json) = plan(p, "594304", 0);
    assert_eq!(status, 0, "{json}");
    assert!(
        report(&json).contains("budget 580.38 KiB: fits, 0 B to spare\n"),
        "{json}"
    );

    assert_eq!(
        plan(p, "2G", 0),
        (
            1,
            "bad budget `2G`: unit `G` is ambiguous, use GiB (binary) or GB (SI)".into()
        )
    );
    unsafe { frugl_plans_drop(p) };
    assert!(plans("model {").is_null());
    assert!(text().contains("program.frugl:1:"), "{}", text());
}

/// The page plans GPT-2 124M without its weights or data.
#[test]
fn plans_gpt2_without_its_files() {
    let p = plans(include_str!("../../../examples/gpt2-124m/gpt2.frugl"));
    assert!(!p.is_null(), "{}", text());
    let (status, json) = plan(p, "2GiB", 0);
    assert_eq!(status, 0, "{json}");
    assert!(json.contains(r#""layers":12,"#), "{json}");
    assert!(
        report(&json).contains("budget 2.00 GiB: fits, 72.94 MiB to spare\n"),
        "{json}"
    );
    unsafe { frugl_plans_drop(p) };
}

/// An `allow` item the page adds lets a budget fit that does not fit
/// without it. The report without it says what it would give.
#[test]
fn added_allow_items_are_used() {
    let line = "  allow     store bf16 for activations, store int8 for optimizer;\n";
    assert!(TINY.contains(line), "tiny.frugl no longer has `{line}`");
    let p = plans(&TINY.replace(line, ""));
    let (status, json) = plan(p, "700KiB", 0);
    assert_eq!(status, 0, "{json}");
    assert!(json.contains(r#""fits":false,"#), "{json}");
    assert!(
        json.contains(r#"{"allow":"allow store int8 for optimizer","fits":true,"#),
        "{json}"
    );
    let (status, json) = plan(p, "700KiB", frugl_web::ADD_INT8);
    assert_eq!(status, 0, "{json}");
    assert!(json.contains(r#""fits":true,"#), "{json}");
    assert!(
        json.contains(r#""allow":"allow store int8 for optimizer","#),
        "{json}"
    );
    unsafe { frugl_plans_drop(p) };
}

/// The page plans a Hugging Face model from its config.json, as `frugl new`
/// writes it and `frugl plan` plans it. SmolLM2-360M has 4.04 GiB of params
/// and optimizer state, more than a 32-bit `usize` counts.
#[test]
fn plans_a_model_from_its_config() {
    let config = include_str!("../../../docs/models/SmolLM2-360M.json");
    let p = unsafe { frugl_plans_new_hf(config.as_ptr(), config.len(), 1, 256) };
    assert!(!p.is_null(), "{}", text());
    let o = frugl_train::NewOptions {
        batch: 1,
        context: 256,
        file: "model.frugl".into(),
        sharded: false,
        lora: None,
    };
    assert_eq!(
        text(),
        frugl_train::hf_program(config.as_bytes(), &o).unwrap()
    );

    let (status, json) = plan(p, "", 0);
    assert_eq!(status, 0, "{json}");
    assert!(json.contains(r#""persistent":4341853440,"#), "{json}");
    let r = report(&json);
    assert!(
        r.contains("total planned          5.11 GiB  (5486836224 bytes)\n"),
        "{r}"
    );

    let both = frugl_web::ADD_BF16 | frugl_web::ADD_INT8;
    let (status, json) = plan(p, "2GiB", both);
    assert_eq!(status, 0, "{json}");
    assert!(
        json.contains(r#""fits":false,"plan":{"total":2439537664,"#),
        "{json}"
    );
    assert!(
        report(&json).contains("the smallest budget that fits is 2.27 GiB (2439537664 bytes)"),
        "{json}"
    );
    let (status, json) = plan(p, "2439537664", both);
    assert_eq!(status, 0, "{json}");
    assert!(json.contains(r#""fits":true,"#), "{json}");
    unsafe { frugl_plans_drop(p) };

    let p = unsafe { frugl_plans_new_hf(config.as_ptr(), 10, 1, 256) };
    assert!(p.is_null());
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
