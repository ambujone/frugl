//! GRPO runs whose groups of replies share the work on their prompt, train
//! in the shortest step that holds them and only have their targets counted
//! if they teach nothing. They draw the replies and make the params of a run
//! that does none of this.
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
/// another reply trains on other rewards. About half of the groups tie.
const SCORE: &str = "export LC_ALL=C\n\
    while read -r l; do n=${#l}; t=$((n / 7 % 2)); \
    echo \"{\\\"rewards\\\": [$((n % 3 * t)), $t, $((n % 5 * t)), 0]}\"; done\n";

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

/// A trainer of `m`, whose files are in a directory for `name`. With `cut` it
/// has every step for groups that need less than the step of `T` tokens. Also
/// gives the lengths of its steps.
fn trainer(name: &str, m: &Module, cut: bool) -> (Trainer, Vec<usize>, PathBuf) {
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
    let lengths = match cut {
        true => t.add_short_steps(m, &fit, u64::MAX).unwrap(),
        false => vec![t.shape[1]],
    };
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
    let run = t.run::<f32>(RunOptions::new(6, 3), |l| logs.push(l.clone()));
    (logs, run.unwrap())
}

#[test]
fn groups_train_in_the_shortest_step_that_holds_them() {
    let m = program(&[]);
    let (short, lengths, a) = trainer("short", &m, true);
    let (long, _, b) = trainer("long", &m, false);
    assert!(lengths.len() > 2, "{lengths:?}");
    let ((logs, x), (want, y)) = (interp(&short), interp(&long));
    assert_eq!(told(&logs), told(&want));
    assert!(logs.iter().all(|l| l.tokens < 3 * 4 * 128));
    let tied = |n: usize| {
        logs.iter()
            .any(|l| l.grpo.as_ref().unwrap().tied.len() == n)
    };
    assert!((0..=2).all(tied), "{logs:?}");
    // Of two groups that tie and one that does not, only that one trains.
    for l in logs
        .iter()
        .filter(|l| l.grpo.as_ref().unwrap().tied.len() == 2)
    {
        assert!(lengths.iter().any(|s| l.tokens == 4 * s), "{l:?}");
    }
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
        let run = short.run_c(&c, RunOptions::new(6, 3), |l| got.push(l.clone()));
        let run = run.unwrap();
        assert_eq!(got, logs, "{replies:?}");
        assert_eq!(run.env.params, x.env.params, "{replies:?}");
        assert_eq!(run.env.states, x.env.states, "{replies:?}");
    }
    for dir in [a, b] {
        std::fs::remove_dir_all(dir).unwrap();
    }
}

/// With one prompt a step no step only counts targets. The shortest step then
/// trains and its tokens count for the speed. Replies of up to 4 tokens let the
/// short prompts run in it.
#[test]
fn the_shortest_step_counts_its_tokens() {
    let m = program(&[("accumulate 3", "accumulate 1"), ("tokens 32", "tokens 4")]);
    let (t, lengths, dir) = trainer("speed", &m, true);
    let mut logs = Vec::new();
    let run = t.run::<f32>(RunOptions::new(12, 3), |l| logs.push(l.clone()));
    run.unwrap();
    let steps = || logs.iter().map(|l| l.tokens);
    assert!(steps().all(|n| n > 0), "{logs:?}");
    // One of them ran in the shortest step.
    assert_eq!(steps().min(), lengths.iter().min().map(|s| 4 * s));
    std::fs::remove_dir_all(dir).unwrap();
}

/// A group that ties adds nothing but its targets to what the loss divides by,
/// for a loss that divides by them, by their number or by none of the batch,
/// and with clipped gradients.
#[test]
fn tied_groups_add_only_their_targets() {
    let sum = "/ sum(batch.mask);";
    let programs = [
        [
            (sum, "/ (sum(batch.mask) + 1e-3);"),
            ("accumulate 3", "accumulate 2"),
        ],
        [(sum, "/ 100.0;"), ("accumulate 3", "accumulate 4")],
        [
            (sum, "/ max(sum(batch.mask), 1.0);"),
            ("  steps ", "  clip_grad_norm 0.01;\n  steps "),
        ],
    ];
    for (i, edits) in programs.iter().enumerate() {
        let m = program(edits);
        let (cut, _, a) = trainer(&format!("tied{i}"), &m, true);
        let (all, _, b) = trainer(&format!("untied{i}"), &m, false);
        let ((logs, x), (want, y)) = (interp(&cut), interp(&all));
        assert!(
            logs.iter()
                .any(|l| l.tokens > 0 && !l.grpo.as_ref().unwrap().tied.is_empty())
        );
        assert_eq!(told(&logs), told(&want), "{edits:?}");
        assert_eq!(x.env.params, y.env.params, "{edits:?}");
        assert_eq!(x.env.states, y.env.states, "{edits:?}");
        for dir in [a, b] {
            std::fs::remove_dir_all(dir).unwrap();
        }
    }
}

/// A loss that counts a target outside the replies, here with a term that
/// `batch.adv` does not multiply, keeps the step of `T` tokens and trains on
/// tied groups too.
#[test]
fn a_loss_on_the_padding_keeps_whole_rows() {
    let sum = "/ sum(batch.mask);";
    let all =
        "/ sum(batch.mask) + 1e-3 * mean(cross_entropy(forward(model, batch.idx), batch.tgt));";
    let m = program(&[(sum, all)]);
    let (cut, lengths, a) = trainer("whole", &m, true);
    assert_eq!(lengths, [128]);
    let (all, _, b) = trainer("own", &m, false);
    let ((logs, x), (want, y)) = (interp(&cut), interp(&all));
    let tied = |l: &Log| !l.grpo.as_ref().unwrap().tied.is_empty();
    assert!(logs.iter().any(tied));
    assert_eq!(logs, want);
    assert_eq!(x.env.params, y.env.params);
    for dir in [a, b] {
        std::fs::remove_dir_all(dir).unwrap();
    }
}

/// A step that stores activations in bf16 has other ones than a shorter step
/// would, so every group runs in the step of `T` tokens.
#[test]
fn activations_in_bf16_keep_whole_rows() {
    let allow = ("  steps ", "  allow store bf16 for activations;\n  steps ");
    let m = program(&[allow]);
    let (mut t, _, dir) = trainer("bf16", &m, false);
    let step = t.step.clone();
    let mut budget = t.fit(None).unwrap().total_bytes();
    let fit = loop {
        budget -= 1024;
        t.step = step.clone();
        let fit = t.fit(Some(budget)).unwrap();
        if fit.lowered.is_some() {
            break fit;
        }
    };
    assert_eq!(t.add_short_steps(&m, &fit, u64::MAX).unwrap(), [128]);
    std::fs::remove_dir_all(dir).unwrap();
}
