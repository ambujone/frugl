//! Fine-tuning on conversations and talking to the result: a loss that
//! counts only the replies, the C step on conversations and a dialog that
//! keeps its KV cache from turn to turn.

#[path = "../../frugl-codegen-c/tests/support/tools.rs"]
mod tools;

use frugl_train::{
    COptions, Device, End, Feed, Log, Message, NewOptions, Role, RunOptions, Source, Template,
    Tokenizer, Trainer, Weights, hf_program,
};
use std::path::PathBuf;
use tools::{have_cc, have_metal};

#[path = "common/chatml.rs"]
mod chatml;
use chatml::tokenizer_json;

/// A fresh directory for one test.
fn temp_dir(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("frugl-chat-{name}-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

const MERGES: [(&str, &str); 3] = [("h", "i"), ("Ġ", "t"), ("e", "r")];

/// A tiny Llama with 263 classes.
const LLAMA: &str = r#"{"architectures": ["LlamaForCausalLM"], "hidden_size": 16,
    "intermediate_size": 32, "num_attention_heads": 2, "num_key_value_heads": 1,
    "num_hidden_layers": 2, "rms_norm_eps": 1e-05, "rope_theta": 10000,
    "tie_word_embeddings": true, "vocab_size": 263, "hidden_act": "silu"}"#;

/// The program that `frugl new` writes for [`LLAMA`], whose loss
/// counts only the targets of `batch.mask` and which trains on the
/// conversations of `train.jsonl` and evaluates on `val.jsonl`.
fn program(t: usize) -> frugl_front::Module {
    program_with(LLAMA, t, "batch.mask")
}

/// [`program`] for the model of `config`, with the cross-entropy of each
/// target times `weights` in its loss, over the count of `batch.mask`.
fn program_with(config: &str, t: usize, weights: &str) -> frugl_front::Module {
    let o = NewOptions {
        batch: 2,
        context: t,
        file: "tiny.frugl".into(),
        sharded: false,
        lora: None,
        tune: frugl_train::Tune::Chat,
    };
    let src = hf_program(config.as_bytes(), &o)
        .unwrap()
        .replace("every 50 on val batches 10", "every 2 on val batches 2")
        .replace("lr = 1e-5", "lr = 1e-2");
    let masked = "batch.tgt) * batch.mask)";
    assert!(src.contains(masked), "the loss no longer reads `{masked}`");
    let src = src.replacen(masked, &format!("batch.tgt) * {weights})"), 1);
    frugl_front::compile(&src).unwrap()
}

const CHATS: &str = r#"{"messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hi there"}]}
{"messages": [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Who are you?"}, {"role": "assistant", "content": "A tiny model."}]}
{"messages": [{"role": "user", "content": "the end"}, {"role": "assistant", "content": "ter"}, {"role": "user", "content": "more"}, {"role": "assistant", "content": "the other"}]}
"#;

/// A trainer of `program(t)` on `CHATS`, with its tokenizer and ChatML.
fn trainer(name: &str, t: usize) -> Trainer {
    trainer_of(name, &program(t))
}

/// A trainer of `module` on `CHATS`, as [`trainer`].
fn trainer_of(name: &str, module: &frugl_front::Module) -> Trainer {
    let dir = temp_dir(name);
    std::fs::write(dir.join("train.jsonl"), CHATS).unwrap();
    std::fs::write(dir.join("val.jsonl"), CHATS).unwrap();
    let mut tr = Trainer::new(module, &dir, None).unwrap();
    std::fs::remove_dir_all(&dir).unwrap();
    assert!(tr.has_chats());
    let e = tr.run::<f64>(RunOptions::new(1, 0), |_| {}).err().unwrap();
    assert!(e.contains("holds conversations"), "{e}");
    tr.set_tokenizer(Tokenizer::parse_json(tokenizer_json(&MERGES).as_bytes()).unwrap())
        .unwrap();
    tr.set_template(&Template::ChatMl { system: None }).unwrap();
    tr
}

/// The loss is the mean cross-entropy of the targets that the mask
/// counts: those of the replies and of the token that ends each.
#[test]
fn the_loss_counts_only_the_replies() {
    let t = trainer("loss", 64);
    let Source::Chats(c) = &t.sources[0].1 else {
        panic!("no conversations")
    };
    assert!(c.cut.is_empty() && c.dropped.is_empty());
    assert_eq!(c.rows.counts(), (150, 31));
    let batch = c.rows.batch(&[0, 1], 64);
    let mask = batch.mask.clone().unwrap();
    let env = t.start_env::<f64>(RunOptions::new(0, 3)).unwrap();
    let (loss, logits) = t.forward(&env, &batch).unwrap();
    let mut sum = 0.0;
    for (i, row) in logits.chunks(263).enumerate() {
        let max = row.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let lse = max + row.iter().map(|&x| (x - max).exp()).sum::<f64>().ln();
        sum += mask[i] * (lse - row[batch.tgt[i] as usize]);
    }
    let counted = mask.iter().sum::<f64>();
    // "hi there" is 5 tokens and "A tiny model." 12, each with its end.
    assert_eq!(counted, 6.0 + 13.0);
    assert!(
        (loss - sum / counted).abs() < 1e-12,
        "{loss} {}",
        sum / counted
    );
    // Without a mask every target counts.
    let all = frugl_train::Batch {
        mask: None,
        ..batch
    };
    let (mean, _) = t.forward(&env, &all).unwrap();
    assert!((mean - loss).abs() > 1e-3);

    let mut logs = Vec::new();
    let o = RunOptions {
        eval_first: true,
        ..RunOptions::new(4, 1)
    };
    let run = t.run::<f64>(o, |l| logs.push(l.clone())).unwrap();
    assert_eq!(run.losses.len(), 4);
    let steps: Vec<_> = logs.iter().map(|l| (l.step, l.val.is_some())).collect();
    assert_eq!(
        steps,
        [(0, true), (1, false), (2, true), (3, false), (4, true)]
    );
    assert!(logs[0].loss.is_nan());
    assert!(logs[4].val < logs[0].val, "{logs:?}");
}

/// With the portable GEMM the C step trains on conversations exactly as
/// the f32 interpreter does, so it reads the mask as the interpreter does.
#[test]
fn c_step_matches_the_interpreter_on_conversations() {
    if !have_cc() {
        eprintln!("skipped, no `cc` found");
        return;
    }
    let t = trainer("c", 32);
    let (mut want, mut got) = (Vec::new(), Vec::new());
    let interp = t
        .run::<f32>(RunOptions::new(6, 2), |l| want.push(l.clone()))
        .unwrap();
    let opts = COptions {
        portable_gemm: true,
        ..COptions::default()
    };
    let c = t.build_c(&opts).unwrap();
    let native = t
        .run_c(&c, RunOptions::new(6, 2), |l| got.push(l.clone()))
        .unwrap();
    assert_eq!(got, want);
    assert!(got.iter().any(|l| l.val.is_some()));
    assert_eq!(native.env.params, interp.env.params);
}

/// Conversations of about the same length share a batch, which runs in a
/// step for fewer tokens. With RoPE and grouped-query attention too it
/// gives the losses that the step for `T` tokens gives for the same batches.
/// The C step has the bits of the interpreter and the emulated CUDA step comes
/// close to it.
#[test]
fn short_conversations_take_a_shorter_step() {
    takes_a_shorter_step("short", LLAMA);
}

/// So do those of a Qwen 3.5, whose layers with a Gated DeltaNet decay their
/// state and shift the tokens for a convolution.
#[test]
fn short_conversations_of_a_qwen3_5_take_a_shorter_step() {
    let config = include_str!("qwen3_5_config.json");
    let vocab = "\"vocab_size\": 263";
    let config = config.replacen("\"vocab_size\": 64", vocab, 1);
    assert!(config.contains(vocab));
    takes_a_shorter_step("short-qwen3_5", &config);
}

fn takes_a_shorter_step(name: &str, config: &str) {
    let program = program_with(config, 128, "batch.mask");
    let of = |steps: u64, device: Device| {
        let mut t = trainer_of(&format!("{name}{steps}{device:?}"), &program);
        let fit = t.fit_for(None, device.target()).unwrap();
        let lengths = t.add_short_steps(&program, &fit, steps).unwrap();
        assert_eq!(lengths.len() > 1, steps > 0, "{lengths:?}");
        t
    };
    let (short, long) = (of(u64::MAX, Device::Cpu), of(0, Device::Cpu));
    let run = |t: &Trainer| t.run::<f64>(RunOptions::new(6, 2), |_| {}).unwrap().losses;
    for (a, b) in run(&short).iter().zip(run(&long)) {
        assert!((a - b).abs() < 1e-12, "{a} {b}");
    }
    if !have_cc() {
        eprintln!("skipped the C step, no `cc` found");
        return;
    }
    let opts = COptions {
        portable_gemm: true,
        ..COptions::default()
    };
    let logs = |t: &Trainer, device: Device| {
        let (mut want, mut got) = (Vec::new(), Vec::new());
        let o = || RunOptions::new(6, 2);
        let interp = t.run::<f32>(o(), |l| want.push(l.clone())).unwrap();
        let c = t.build_native(&opts, device, || {}).unwrap();
        let native = t.run_c(&c, o(), |l| got.push(l.clone())).unwrap();
        assert!(got.iter().all(|l| l.tokens < 2 * 128));
        ((want, interp), (got, native))
    };
    let ((want, interp), (got, native)) = logs(&short, Device::Cpu);
    assert_eq!(got, want);
    assert_eq!(native.env.params, interp.env.params);
    let cuda = of(u64::MAX, Device::CudaEmulated);
    let ((want, _), (got, _)) = logs(&cuda, Device::CudaEmulated);
    assert_eq!(got.len(), want.len());
    for (a, b) in got.iter().zip(&want) {
        assert!((a.loss - b.loss).abs() < 1e-4, "{} {}", a.loss, b.loss);
    }
}

/// The evaluation computes only the tokens of the held-out rows and the
/// logits that count. It gives the bits that all `T` tokens give, in the
/// interpreter and in C.
#[test]
fn short_held_out_rows_take_a_shorter_evaluation() {
    let whole = trainer("whole", 128);
    let mut cut = trainer("cut", 128);
    let fit = cut.fit(None).unwrap();
    cut.add_short_steps(&program(128), &fit, 0).unwrap();
    let e = whole.eval.as_ref().unwrap();
    let tokens = |t: &Trainer| t.eval_batches(e)[0].idx.len();
    assert!(tokens(&cut) < tokens(&whole));
    let vals = |t: &Trainer, opts: Option<&COptions>| {
        let (mut vals, o) = (Vec::new(), RunOptions::new(4, 2));
        let log = |l: &Log| vals.extend(l.val.map(f64::to_bits));
        match opts {
            None => drop(t.run::<f32>(o, log).unwrap()),
            Some(opts) => drop(t.run_c(&t.build_c(opts).unwrap(), o, log).unwrap()),
        }
        vals
    };
    let want = vals(&whole, None);
    assert!(!want.is_empty());
    assert_eq!(vals(&cut, None), want);
    if !have_cc() {
        eprintln!("skipped the C evaluation, no `cc` found");
        return;
    }
    let opts = COptions {
        portable_gemm: true,
        ..COptions::default()
    };
    assert_eq!(vals(&cut, Some(&opts)), want);
}

/// A loss that weighs each target by `batch.adv` reads the weights of the
/// batch: weights equal to the mask give the masked loss and the same
/// training step to the last bit, and twice or minus the mask give twice or
/// minus the loss. Without weights every target has 1. The C step reads
/// the weights as the interpreter does.
#[test]
fn the_loss_reads_the_weights_of_the_batch() {
    let (masked, weighted) = (
        trainer("masked", 32),
        trainer_of("adv", &program_with(LLAMA, 32, "batch.adv")),
    );
    let Source::Chats(c) = &weighted.sources[0].1 else {
        panic!("no conversations")
    };
    let batch = c.rows.batch(&[0, 1], 32);
    let mask = batch.mask.clone().unwrap();
    let with = |adv: Option<Vec<f64>>| frugl_train::Batch {
        adv,
        ..batch.clone()
    };
    let env = weighted.start_env::<f64>(RunOptions::new(0, 3)).unwrap();
    let loss = |t: &Trainer, b: &frugl_train::Batch| t.forward(&env, b).unwrap().0;
    let want = loss(&masked, &batch);
    assert_eq!(loss(&weighted, &with(Some(mask.clone()))), want);
    let times = |k: f64| Some(mask.iter().map(|m| k * m).collect());
    assert_eq!(loss(&weighted, &with(times(2.0))), 2.0 * want);
    assert_eq!(loss(&weighted, &with(times(-1.0))), -want);
    // Without weights the prompts count too.
    assert!(loss(&weighted, &with(None)) > want + 1e-3);
    let e = weighted
        .forward(&env, &with(Some(vec![1.0; 3])))
        .unwrap_err();
    assert!(e.contains("weights in `batch.adv`"), "{e}");

    let same = with(Some(mask.clone()));
    let step = |t: &Trainer, b: &frugl_train::Batch| {
        let o = RunOptions {
            batch: Some(b),
            ..RunOptions::new(2, 3)
        };
        t.run::<f64>(o, |_| {}).unwrap()
    };
    let (a, b) = (step(&masked, &batch), step(&weighted, &same));
    assert_eq!(a.losses, b.losses);
    assert_eq!(a.env.params, b.env.params);

    if !have_cc() {
        eprintln!("skipped the C step, no `cc` found");
        return;
    }
    let adv: Vec<f64> = (mask.iter().enumerate())
        .map(|(i, m)| m * [1.5, -0.5][i % 2])
        .collect();
    let b = with(Some(adv));
    let o = || RunOptions {
        batch: Some(&b),
        ..RunOptions::new(2, 3)
    };
    let interp = weighted.run::<f32>(o(), |_| {}).unwrap();
    let opts = COptions {
        portable_gemm: true,
        ..COptions::default()
    };
    let c = weighted.build_c(&opts).unwrap();
    let native = weighted.run_c(&c, o(), |_| {}).unwrap();
    assert_eq!(native.losses, interp.losses);
    assert_eq!(native.env.params, interp.env.params);
    let unweighted = weighted.run::<f32>(
        RunOptions {
            batch: Some(&batch),
            ..RunOptions::new(2, 3)
        },
        |_| {},
    );
    assert_ne!(unweighted.unwrap().losses, interp.losses);
}

/// A dialog feeds the model the tokens of the conversation as the chat
/// template writes them, one turn at a time with the KV cache, and
/// replies as it does when the model reads the whole conversation again
/// for every token. When the conversation no longer fits, it leaves out
/// the oldest exchange.
#[test]
fn a_dialog_keeps_the_cache_between_turns() {
    let t = trainer("dialog", 64);
    let template = Template::ChatMl {
        system: Some("Be brief.".into()),
    };
    let env = t.start_env::<f64>(RunOptions::new(0, 5)).unwrap();
    let say = ["hi", "who are you?", "the end", "more"];
    let talk = |cache: bool| {
        t.with_env(&env, |logits, kv| {
            assert!(kv);
            let mut d = t.dialog(&template, None, 0.0, 0, 6, Device::Cpu).unwrap();
            // The tokens the model has read, by position.
            let mut read: Vec<u32> = Vec::new();
            let mut replies = Vec::new();
            for s in say {
                let mut feed = |f: Feed| {
                    match f {
                        Feed::Window(w, from) => {
                            assert_eq!(read[..from], w[..from]);
                            read = w.to_vec()
                        }
                        Feed::Next(k, pos) => {
                            assert!(pos <= read.len());
                            read.truncate(pos);
                            read.push(k);
                        }
                    }
                    logits.logits(f)
                };
                let mut streamed = String::new();
                let r = d.say(s, &mut feed, cache, &mut |x| streamed += x).unwrap();
                assert_eq!(streamed, r.text);
                replies.push((r.text, r.tokens, r.end, r.dropped, read.clone()));
            }
            Ok(replies)
        })
        .unwrap()
    };
    let (cached, full) = (talk(true), talk(false));
    assert_eq!(cached, full);
    let tk = t.tokenizer().unwrap();
    let system = Message::new(Role::System, "Be brief.");
    let (mut conversation, mut messages) = (Vec::new(), Vec::new());
    for (k, (s, (reply, tokens, end, dropped, read))) in say.iter().zip(&cached).enumerate() {
        let user = Message::new(Role::User, s);
        messages.push(user.clone());
        if *dropped > 0 {
            // The rest of the conversation, written again.
            messages.drain(..*dropped);
            let all: Vec<Message> = [system.clone()]
                .into_iter()
                .chain(messages.clone())
                .collect();
            conversation = template.tokens(tk, &all, &[], true).unwrap().0;
        } else {
            let mut text = match k {
                0 => template.start(None, &[]),
                _ => template.close().to_string(),
            };
            text.extend(template.message(&user).into_iter().map(|p| p.0));
            text += template.reply();
            conversation.extend(tk.encoder().encode(&text).unwrap());
        }
        // The model read the conversation and the reply but the token
        // that ended it, and but its last token if no token follows it.
        let fed = tokens.len() - usize::from(*end != End::Stop);
        assert_eq!(
            *read,
            [&conversation[..], &tokens[..fed]].concat(),
            "turn {k}"
        );
        assert_eq!(tk.decode(tokens), *reply);
        conversation.extend(tokens);
        messages.push(Message::new(Role::Assistant, reply));
    }
    // Four exchanges of up to 6 tokens each do not fit in 64.
    assert!(cached.iter().any(|r| r.3 > 0), "{cached:?}");
}

/// On Metal a dialog at temperature 0 queues the step of the next token
/// while the GPU runs the current one. It keeps its KV cache from turn to
/// turn and replies as when every step waits, also after a reply that took
/// all its tokens, whose last token the next turn feeds, and when the
/// conversation no longer fits and is read again.
#[test]
fn a_dialog_runs_steps_ahead_on_metal() {
    if !have_cc() || !have_metal() {
        eprintln!("skipped, needs `cc` and a Metal device");
        return;
    }
    let t = trainer("ahead", 64);
    let template = Template::ChatMl { system: None };
    let mut sampler = t
        .build_sampler(&COptions::default(), Device::Metal, Weights::Bf16, || {})
        .unwrap();
    assert!(sampler.overlap);
    let mut talk = |overlap: bool, max: usize| {
        sampler.overlap = overlap;
        t.with_sampler(&sampler, Vec::new(), 5, |logits, cache| {
            assert!(cache);
            let mut d = t
                .dialog(&template, None, 0.0, 0, max, Device::Metal)
                .unwrap();
            let mut replies = Vec::new();
            for s in ["hi", "who are you?", "the end", "more", "and more"] {
                let mut streamed = String::new();
                let r = d.say(s, logits, cache, &mut |x| streamed += x).unwrap();
                assert_eq!(streamed, r.text);
                replies.push((r.tokens, r.end, r.dropped));
            }
            Ok(replies)
        })
        .unwrap()
    };
    for max in [1, 2, 6, 40] {
        let (ahead, waited) = (talk(true, max), talk(false, max));
        assert_eq!(ahead, waited, "replies of at most {max} tokens");
        assert!(ahead.iter().any(|r| r.1 == End::Length && r.0.len() == max));
        assert!(ahead.iter().any(|r| r.2 > 0));
        assert!(max < 6 || ahead.iter().any(|r| r.1 == End::Context));
    }
}
