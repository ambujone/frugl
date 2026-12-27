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
    // SAFETY: no call of the module comes before the text is copied.
    let s = unsafe { std::slice::from_raw_parts(frugl_text_ptr(), frugl_text_len()) };
    String::from_utf8(s.to_vec()).unwrap()
}

fn new(src: &str, data: &str, seed: u32) -> *mut frugl_web::Web {
    // SAFETY: the pointers and lengths are those of live strings.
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
        // SAFETY: the session is live.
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
        // SAFETY: the session is live and `p` is a live string.
        unsafe { frugl_sample(w, p.as_ptr(), p.len(), 40, 0.8, 5) },
        0
    );
    assert_eq!(text(), t.sample(&run.env, &s).unwrap());

    // SAFETY: the session is live.
    unsafe { frugl_info(w) };
    assert_eq!(
        text(),
        r#"{"params":4080,"vocab":30,"batch":[4,8],"tokens":3594,"steps":200,"eval_every":5}"#
    );
    // SAFETY: the session is live and not used again.
    unsafe { frugl_drop(w) };
}

fn plans(src: &str) -> *mut frugl_web::Plans {
    // SAFETY: the pointers and lengths are those of live strings.
    unsafe { frugl_plans_new(src.as_ptr(), src.len()) }
}

/// The planner of a Hugging Face config, with LoRA of `rank` on `targets`
/// if `rank` is above 0.
fn hf_plans(
    config: &str,
    batch: u32,
    context: u32,
    (rank, targets): (u32, &str),
) -> *mut frugl_web::Plans {
    // SAFETY: the pointers and lengths are those of live strings.
    unsafe {
        frugl_plans_new_hf(
            config.as_ptr(),
            config.len(),
            batch,
            context,
            rank,
            targets.as_ptr(),
            targets.len(),
        )
    }
}

fn plan(p: *mut frugl_web::Plans, budget: &str, add: u32) -> (i32, String) {
    // SAFETY: the planner is live and `budget` is a live string.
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
        json.contains(r#""fits":true,"plan":{"total":1283456,"#),
        "{json}"
    );
    let r = report(&json);
    for line in [
        "training step with AdamW\n",
        "param and optimizer state updates: 84 of 84 written in place\n",
        "total planned          1.22 MiB  (1283456 bytes)\n",
        "budget 64.00 MiB: fits, 62.78 MiB to spare\n",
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
        json.contains(r#""fits":false,"plan":{"total":509056,"#),
        "{json}"
    );
    assert!(
        report(&json).contains(
            "error: training step does not fit: budget 97.66 KiB, smallest plan 497.12 KiB, \
             over by 399.47 KiB"
        ),
        "{json}"
    );
    let (status, json) = plan(p, "509056", 0);
    assert_eq!(status, 0, "{json}");
    assert!(
        report(&json).contains("budget 497.12 KiB: fits, 0 B to spare\n"),
        "{json}"
    );

    assert_eq!(
        plan(p, "2G", 0),
        (
            1,
            "bad budget `2G`: unit `G` is ambiguous, use GiB (binary) or GB (SI)".into()
        )
    );
    // SAFETY: the planner is live and not used again.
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
        report(&json).contains("budget 2.00 GiB: fits, 199.69 MiB to spare\n"),
        "{json}"
    );
    // SAFETY: the planner is live and not used again.
    unsafe { frugl_plans_drop(p) };
}

/// The page shows these answers for GPT-2 until the compiler has loaded,
/// one for each choice of allow items. Set FRUGL_WRITE_PLANS=1 to write
/// them again when the planner changes.
#[test]
fn saved_plans_are_current() {
    let p = plans(include_str!("../../../examples/gpt2-124m/gpt2.frugl"));
    assert!(!p.is_null(), "{}", text());
    let answers: Vec<String> = (0..4)
        .map(|add| {
            let (status, json) = plan(p, "1536MiB", add);
            assert_eq!(status, 0, "{json}");
            json
        })
        .collect();
    // SAFETY: the planner is live and not used again.
    unsafe { frugl_plans_drop(p) };
    let want = format!(
        "// The compiler's answers for GPT-2 124M in 1536 MiB, by the allow items added: none,\n\
         // bf16, int8 and both. Written by the test saved_plans_are_current in crates/frugl-web.\n\
         const SAVED_PLANS = [\n{},\n];\n",
        answers.join(",\n")
    );
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../docs/gpt2/plans.js");
    if std::env::var_os("FRUGL_WRITE_PLANS").is_some() {
        std::fs::write(&path, &want).unwrap();
    }
    assert!(
        std::fs::read_to_string(&path).is_ok_and(|s| s == want),
        "docs/gpt2/plans.js is out of date, run this test with FRUGL_WRITE_PLANS=1"
    );
}

/// The page starts with Llama 3.2 1B at batch 1x1024 in 16 GiB and shows
/// these answers, as written and in the budget, until the compiler has
/// loaded. FRUGL_WRITE_PLANS=1 writes them again, as above.
#[test]
fn saved_fit_is_current() {
    let config = include_str!("../../../docs/models/Llama-3.2-1B.json");
    let p = hf_plans(config, 1, 1024, (0, ""));
    assert!(!p.is_null(), "{}", text());
    let (status, written) = plan(p, "", 0);
    assert_eq!(status, 0, "{written}");
    let both = frugl_web::ADD_BF16 | frugl_web::ADD_INT8;
    let (status, fits) = plan(p, "16GiB", both);
    assert_eq!(status, 0, "{fits}");
    // SAFETY: the planner is live and not used again.
    unsafe { frugl_plans_drop(p) };
    let want = format!(r#"const SAVED_FIT = {{"written":{written},"plan":{fits}}};"#);
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../docs/frugl.js");
    let mut js = std::fs::read_to_string(&path).unwrap();
    let line = js
        .lines()
        .find(|l| l.starts_with("const SAVED_FIT = "))
        .expect("docs/frugl.js has no SAVED_FIT")
        .to_string();
    if line != want && std::env::var_os("FRUGL_WRITE_PLANS").is_some() {
        js = js.replace(&line, &want);
        std::fs::write(&path, &js).unwrap();
    }
    assert!(
        js.lines().any(|l| l == want),
        "SAVED_FIT in docs/frugl.js is out of date, run this test with FRUGL_WRITE_PLANS=1"
    );
}

/// An `allow` item the page adds lets a budget fit that does not fit
/// without it. The report without it says what it would give.
#[test]
fn added_allow_items_are_used() {
    let line = "  allow     store bf16 for activations, store int8 for optimizer;\n";
    assert!(TINY.contains(line), "tiny.frugl no longer has `{line}`");
    let p = plans(&TINY.replace(line, ""));
    let (status, json) = plan(p, "680KiB", 0);
    assert_eq!(status, 0, "{json}");
    assert!(json.contains(r#""fits":false,"#), "{json}");
    assert!(
        json.contains(r#"{"allow":"allow store int8 for optimizer","fits":true,"#),
        "{json}"
    );
    let (status, json) = plan(p, "680KiB", frugl_web::ADD_INT8);
    assert_eq!(status, 0, "{json}");
    assert!(json.contains(r#""fits":true,"#), "{json}");
    assert!(
        json.contains(r#""allow":"allow store int8 for optimizer","#),
        "{json}"
    );
    // SAFETY: the planner is live and not used again.
    unsafe { frugl_plans_drop(p) };
}

/// The page plans a Hugging Face model from its config.json, as `frugl new`
/// writes it and `frugl plan` plans it. SmolLM2-360M has 4.04 GiB of params
/// and optimizer state, more than a 32-bit `usize` counts.
#[test]
fn plans_a_model_from_its_config() {
    let config = include_str!("../../../docs/models/SmolLM2-360M.json");
    let p = hf_plans(config, 1, 256, (0, ""));
    assert!(!p.is_null(), "{}", text());
    let o = frugl_train::NewOptions {
        batch: 1,
        context: 256,
        file: "model.frugl".into(),
        sharded: false,
        lora: None,
        tune: frugl_train::Tune::Text,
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
        r.contains("total planned          4.89 GiB  (5255166464 bytes)\n"),
        "{r}"
    );

    let both = frugl_web::ADD_BF16 | frugl_web::ADD_INT8;
    let (status, json) = plan(p, "2GiB", both);
    assert_eq!(status, 0, "{json}");
    assert!(
        json.contains(r#""fits":false,"plan":{"total":2420173824,"#),
        "{json}"
    );
    assert!(
        report(&json).contains("the smallest budget that fits is 2.25 GiB (2420173824 bytes)"),
        "{json}"
    );
    let (status, json) = plan(p, "2439537664", both);
    assert_eq!(status, 0, "{json}");
    assert!(json.contains(r#""fits":true,"#), "{json}");
    // SAFETY: the planner is live and not used again.
    unsafe { frugl_plans_drop(p) };

    let p = hf_plans(&config[..10], 1, 256, (0, ""));
    assert!(p.is_null());
}

/// The page plans LoRA as `frugl new --lora RANK --lora-targets LIST`
/// writes it and `frugl plan` plans it, with the model's own params frozen
/// in bf16. The total is the one that the command prints.
#[test]
fn plans_lora_from_a_config() {
    let config = include_str!("../../../docs/models/SmolLM2-360M.json");
    let p = hf_plans(config, 1, 256, (16, "q,v"));
    assert!(!p.is_null(), "{}", text());
    let o = frugl_train::NewOptions {
        batch: 1,
        context: 256,
        file: "model.frugl".into(),
        sharded: false,
        lora: Some(frugl_train::Lora::new(16, vec!["q", "v"])),
        tune: frugl_train::Tune::Text,
    };
    assert_eq!(
        text(),
        frugl_train::hf_program(config.as_bytes(), &o).unwrap()
    );
    let (status, json) = plan(p, "", 0);
    assert_eq!(status, 0, "{json}");
    assert!(json.contains(r#""persistent":743303040,"#), "{json}");
    let r = report(&json);
    assert!(
        r.contains("total planned          1.23 GiB  (1319169152 bytes)\n"),
        "{r}"
    );
    // SAFETY: the planner is live and not used again.
    unsafe { frugl_plans_drop(p) };

    let p = hf_plans(config, 1, 256, (16, "q,mlp"));
    assert!(p.is_null());
    assert!(
        text().starts_with("bad LoRA layers `q,mlp`: no linear layer `mlp`"),
        "{}",
        text()
    );
}

/// `refusal` in docs/frugl.js finds these words in the errors and says them
/// more plainly.
#[test]
fn refusals_have_the_words_the_page_looks_for() {
    let config = include_str!("../../../docs/models/SmolLM2-360M.json");
    let edited = |field: &str| config.replacen('{', &format!("{{ {field},"), 1);
    let refused = |config: &str| {
        let p = hf_plans(config, 1, 256, (0, ""));
        assert!(p.is_null(), "{config}");
        text()
    };
    for field in ["quantization_config", "quantization"] {
        let e = refused(&edited(&format!(r#""{field}": {{"bits": 4}}"#)));
        assert!(e.starts_with(&format!("`{field}` is set")), "{e}");
    }
    let e = refused(&config.replace(
        r#""rope_scaling": null"#,
        r#""rope_scaling": {"rope_type": "yarn"}"#,
    ));
    assert!(
        e.starts_with("`rope_scaling.rope_type` is yarn without `factor`, which"),
        "{e}"
    );
    let wide = config.replace(
        r#""intermediate_size": 2560"#,
        r#""intermediate_size": 2560000"#,
    );
    assert_ne!(wide, config);
    let e = refused(&wide);
    assert!(
        e.contains(" has a tensor f32[32,2560000,960], too large for this page"),
        "{e}"
    );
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
        // SAFETY: the session is live and `p` is a live string.
        unsafe { frugl_sample(w, p.as_ptr(), p.len(), 4, 1.0, 0) },
        1
    );
    assert_eq!(text(), "the prompt has 'M', which is not in the vocabulary");
    // SAFETY: the session is live and not used again.
    unsafe { frugl_drop(w) };
}

fn generation(config: &str, context: u32, weights: &str) -> *mut frugl_web::Generation {
    // SAFETY: the pointers and lengths are those of live strings.
    unsafe {
        frugl_generation_new_hf(
            config.as_ptr(),
            config.len(),
            context,
            weights.as_ptr(),
            weights.len(),
        )
    }
}

fn generation_plan(g: *mut frugl_web::Generation, budget: &str) -> String {
    // SAFETY: the plan is live and `budget` is a live string.
    let status = unsafe { frugl_generation_plan(g, budget.as_ptr(), budget.len()) };
    assert_eq!(status, 0, "{}", text());
    text()
}

/// A number in the page's JSON.
fn field(json: &str, name: &str) -> u64 {
    let (_, rest) = json.split_once(&format!(r#""{name}":"#)).expect(json);
    rest[..rest.find([',', '}']).unwrap()].parse().unwrap()
}

/// The page plans generating text with a Hugging Face model as `frugl new
/// --batch 1 --context T` writes the program and `frugl plan --sample`
/// plans it, with the same report. The totals are those that the command
/// line printed, and the weights, KV cache and the rest add up to them.
#[test]
fn plans_generating_text_from_a_config() {
    let smol = include_str!("../../../docs/models/SmolLM2-135M.json");
    let llama = include_str!("../../../docs/models/Llama-3.2-1B.json");
    for (config, context, weights, total) in [
        (smol, 1024, "bf16", 398930752),
        (smol, 4096, "bf16", 770138944),
        (smol, 8192, "f32", 1224846784),
        (llama, 1024, "bf16", 2829463744),
        (llama, 2048, "f32", 6197895360),
        (llama, 4096, "bf16", 3839254720),
        (llama, 8192, "bf16", 4097087680),
        (llama, 32768, "q4", 5004039360),
    ] {
        let g = generation(config, context, weights);
        assert!(!g.is_null(), "{}", text());
        let o = frugl_train::NewOptions {
            batch: 1,
            context: context as usize,
            file: "model.frugl".into(),
            sharded: false,
            lora: None,
            tune: frugl_train::Tune::Text,
        };
        let src = frugl_train::hf_program(config.as_bytes(), &o).unwrap();
        assert_eq!(text(), src);
        let m = frugl_front::compile(&src).unwrap();
        let w = frugl_train::Weights::parse(weights).unwrap();
        let native = frugl_train::plan_sampling(&m, frugl_sched::Target::Cpu, w).unwrap();

        let json = generation_plan(g, "16GiB");
        assert_eq!(report(&json), native.text(Some(16 << 30)).unwrap());
        assert_eq!(field(&json, "total"), total, "{context} {weights}");
        let parts = ["weights", "kv", "padding", "transient"].map(|f| field(&json, f));
        assert_eq!(parts.iter().sum::<u64>(), total, "{json}");
        assert_eq!(field(&json, "context"), context as u64);

        let json = generation_plan(g, &total.to_string());
        assert!(json.contains(r#""fits":true,"#), "{json}");
        let json = generation_plan(g, &(total - 1).to_string());
        assert!(json.contains(r#""fits":false,"#), "{json}");
        assert_eq!(
            report(&json),
            native.text(Some(total - 1)).unwrap_err(),
            "{json}"
        );
        // SAFETY: the plan is live and not used again.
        unsafe { frugl_generation_drop(g) };
    }

    // With 64 heads, as Llama 3.1 70B has, the prefill's attention scores
    // at 131072 tokens have 2^31 values, more than 32-bit WebAssembly
    // counts.
    let heads = llama.replace(
        r#""num_attention_heads": 32"#,
        r#""num_attention_heads": 64"#,
    );
    assert_ne!(heads, llama);
    assert!(generation(&heads, 131072, "bf16").is_null());
    assert_eq!(
        text(),
        "at 131072 tokens the model has a tensor f32[1,8,8,256,131072], too large \
         for this page. frugl plan --sample on the command line plans it"
    );
    assert!(generation(smol, 1024, "q2").is_null());
    assert_eq!(text(), "unknown weights `q2`");
}
