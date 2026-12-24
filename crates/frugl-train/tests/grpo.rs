//! GRPO runs whose groups of replies share the work on their prompt and
//! train in the shortest step that holds them. They draw the replies and
//! make the params of a run that does neither.
#![cfg(unix)]

#[path = "common/chatml.rs"]
mod chatml;
#[path = "../../frugl-codegen-c/tests/support/tools.rs"]
mod tools;

use chatml::tokenizer_json;
use frugl_front::Module;
use frugl_train::{
    COptions, Log, NewOptions, Replies, Run, RunOptions, Template, Tokenizer, Trainer, Tune,
    hf_program,
};
use std::path::PathBuf;
use tools::have_cc;

const PROMPTS: &str = r#"{"prompt": "hi"}
{"prompt": "Who are you, and what is the other thing?"}
{"prompt": "the end"}
"#;

/// Scores the replies by the length of the request, so that a run that draws
/// another reply trains on other rewards.
const SCORE: &str = "export LC_ALL=C\n\
    while read -r l; do n=${#l}; \
    echo \"{\\\"rewards\\\": [$((n % 3)), 1, $((n % 5)), 0]}\"; done\n";

/// The program that `frugl new --grpo` writes for a tiny Llama, with groups
/// of 4 replies of up to 32 tokens, 3 prompts a step and `edits`.
fn program(edits: &[(&str, &str)]) -> Module {
    let config = r#"{"architectures": ["LlamaForCausalLM"], "hidden_size": 16,
        "intermediate_size": 32, "num_attention_heads": 2, "num_key_value_heads": 1,
        "num_hidden_layers": 2, "rms_norm_eps": 1e-05, "rope_theta": 10000,
        "tie_word_embeddings": true, "vocab_size": 263, "hidden_act": "silu"}"#;
    let o = NewOptions {
        batch: 4,
        context: 128,
        file: "tiny.frugl".into(),
        sharded: false,
        lora: None,
        tune: Tune::Grpo,
    };
    let mut src = hf_program(config.as_bytes(), &o).unwrap();
    let own = [
        ("python3 reward.py", "sh score.sh"),
        ("tokens T / 2", "tokens 32"),
        ("accumulate 4", "accumulate 3"),
        (" from \"model.safetensors\"", ""),
    ];
    for (from, to) in own.iter().chain(edits) {
        assert!(src.contains(from), "the program no longer has `{from}`");
        src = src.replacen(from, to, 1);
    }
    frugl_front::compile(&src)
        .unwrap_or_else(|e| panic!("{}", frugl_front::render_all(&e, "", &src)))
}

/// A trainer of `m`, whose files are in a directory for `name`, with the
/// steps for short groups that pay in a run of `steps` steps, and the
/// lengths of its steps.
fn trainer(name: &str, m: &Module, steps: u64) -> (Trainer, Vec<usize>, PathBuf) {
    let dir = std::env::temp_dir().join(format!("frugl-grpo-{name}-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("train.jsonl"), PROMPTS).unwrap();
    std::fs::write(dir.join("val.jsonl"), PROMPTS).unwrap();
    std::fs::write(dir.join("score.sh"), SCORE).unwrap();
    let mut t = Trainer::new(m, &dir, None).unwrap();
    t.set_tokenizer(Tokenizer::parse_json(tokenizer_json(&[]).as_bytes()).unwrap())
        .unwrap();
    t.set_template(&Template::ChatMl { system: None }).unwrap();
    let fit = t.fit(None).unwrap();
    let lengths = t.add_short_steps(m, &fit, steps).unwrap();
    (t, lengths, dir)
}

/// The log of a run without the tokens that its steps read.
fn told(logs: &[Log]) -> Vec<Log> {
    let untold = |l: &Log| Log {
        tokens: 0,
        ..l.clone()
    };
    logs.iter().map(untold).collect()
}

fn interp(t: &Trainer) -> (Vec<Log>, Run<f32>) {
    let mut logs = Vec::new();
    let run = t.run::<f32>(RunOptions::new(5, 3), |l| logs.push(l.clone()));
    (logs, run.unwrap())
}

#[test]
fn groups_train_in_the_shortest_step_that_holds_them() {
    let m = program(&[]);
    let (short, lengths, a) = trainer("short", &m, u64::MAX);
    let (long, whole, b) = trainer("long", &m, 0);
    assert_eq!(whole, [128]);
    assert!(lengths.len() > 2, "{lengths:?}");
    let ((logs, x), (want, y)) = (interp(&short), interp(&long));
    assert_eq!(told(&logs), told(&want));
    assert!(logs.iter().all(|l| l.tokens < 3 * 4 * 128));
    assert_eq!(x.env.params, y.env.params);
    assert_eq!(x.env.states, y.env.states);

    // The C run reads each prompt once for its group and has the bits of
    // the interpreter, which reads it for each reply, for any number of
    // replies at once.
    if !have_cc() {
        eprintln!("skipped the C step, no `cc` found");
        return;
    }
    let opts = COptions {
        portable_gemm: true,
        ..COptions::default()
    };
    let of = |prompts, each| Replies { prompts, each };
    for replies in [of(3, 4), of(2, 4), of(1, 4), of(1, 2), of(1, 1)] {
        let c = (short.build_with_rows(&opts, frugl_train::Device::Cpu, replies, || {})).unwrap();
        let mut got = Vec::new();
        let run = short.run_c(&c, RunOptions::new(5, 3), |l| got.push(l.clone()));
        let run = run.unwrap();
        assert_eq!(got, logs, "{replies:?}");
        assert_eq!(run.env.params, x.env.params, "{replies:?}");
        assert_eq!(run.env.states, x.env.states, "{replies:?}");
    }
    for dir in [a, b] {
        std::fs::remove_dir_all(dir).unwrap();
    }
}

/// A loss that counts a target outside the replies, here with a term that
/// `batch.adv` does not multiply, keeps the step of `T` tokens.
#[test]
fn a_loss_on_the_padding_keeps_whole_rows() {
    let sum = "/ sum(batch.mask);";
    let all =
        "/ sum(batch.mask) + 1e-3 * mean(cross_entropy(forward(model, batch.idx), batch.tgt));";
    let (_, lengths, dir) = trainer("whole", &program(&[(sum, all)]), u64::MAX);
    assert_eq!(lengths, [128]);
    std::fs::remove_dir_all(dir).unwrap();
}
