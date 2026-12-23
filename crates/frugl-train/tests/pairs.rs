//! Preference pairs: a `.jsonl` file of chosen and rejected replies puts
//! each pair in rows 2i and 2i + 1 of a batch, and a DPO loss on a LoRA
//! program learns to prefer the chosen replies.

#[path = "../../frugl-codegen-c/tests/support/tools.rs"]
mod tools;

use frugl_train::{
    COptions, Lora, NewOptions, RunOptions, Source, Template, Tokenizer, Trainer, hf_program,
};
use std::path::PathBuf;
use tools::have_cc;

/// A fresh directory for one test.
fn temp_dir(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("frugl-pairs-{name}-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// A byte-level `tokenizer.json` with a token for every byte and the added
/// tokens of ChatML: 259 tokens.
fn tokenizer_json() -> String {
    let prints = |b: u8| matches!(b, 33..=126 | 161..=172 | 174..=255);
    let mut next = 0x100;
    let chars: Vec<char> = (0..=255u8)
        .map(|b| match prints(b) {
            true => b as char,
            false => {
                next += 1;
                char::from_u32(next - 1).unwrap()
            }
        })
        .collect();
    let quote = |s: String| format!("\"{}\"", s.replace('\\', "\\\\").replace('"', "\\\""));
    let vocab: Vec<String> = (chars.iter().enumerate())
        .map(|(i, c)| format!("{}: {i}", quote(c.to_string())))
        .collect();
    let added: Vec<String> = (["<|endoftext|>", "<|im_start|>", "<|im_end|>"].iter())
        .enumerate()
        .map(|(i, t)| {
            format!(
                r#"{{"id": {}, "content": "{t}", "special": true}}"#,
                256 + i
            )
        })
        .collect();
    format!(
        r#"{{"added_tokens": [{}],
           "pre_tokenizer": {{"type": "ByteLevel", "add_prefix_space": false, "use_regex": true}},
           "model": {{"type": "BPE", "vocab": {{{}}}, "merges": []}}}}"#,
        added.join(", "),
        vocab.join(", ")
    )
}

/// What `docs/guide.md` adds to a program of `frugl new --lora` for DPO:
/// the forward pass without LoRA as the reference model and the loss.
const DPO: &str = "
const BETA = 0.5;

fn softplus[..S](x: f32[..S]) -> f32[..S] {
  return 0.5 * (x + abs(x)) + log(1.0 + exp(-abs(x)));
}

fn replies(logits: f32[B, T, V], tgt: i32[B, T], mask: f32[B, T]) -> f32[B / 2, 2] {
  return (-sum(cross_entropy(logits, tgt) * mask, 1)).reshape(B / 2, 2);
}

fn dpo(m: Llama, idx: i32[B, T], tgt: i32[B, T], mask: f32[B, T]) -> f32 {
  let d = replies(forward(m, idx), tgt, mask) - replies(reference(m, idx), tgt, mask);
  return mean(softplus(BETA * (d[:, 1] - d[:, 0])));
}
";

/// A tiny Llama with rank-4 LoRA on every linear layer and a batch of `b`
/// rows, written by `frugl new` and made into a DPO program as the guide
/// says.
fn program(b: usize) -> frugl_front::Module {
    frugl_front::compile(&source(b, true)).unwrap()
}

/// The text of [`program`], or with `dpo` false the program as `frugl new`
/// writes it.
fn source(b: usize, dpo: bool) -> String {
    let config = r#"{"architectures": ["LlamaForCausalLM"], "hidden_size": 16,
        "intermediate_size": 32, "num_attention_heads": 2, "num_key_value_heads": 1,
        "num_hidden_layers": 2, "rms_norm_eps": 1e-05, "rope_theta": 10000,
        "tie_word_embeddings": true, "vocab_size": 259, "hidden_act": "silu"}"#;
    let o = NewOptions {
        batch: b,
        context: T,
        file: "tiny.frugl".into(),
        sharded: false,
        lora: Some(Lora::new(4, Lora::targets("all").unwrap())),
        tune: frugl_train::Tune::Chat,
    };
    let src = hf_program(config.as_bytes(), &o)
        .unwrap()
        .replace("every 50 on val batches 10", "every 5 on val batches 2")
        .replace("lr = 1e-3", "lr = 2e-2");
    // sed -e '/^fn forward/,/^}/!d' -e 's/fn forward/fn reference/' -e 's/ + lora([^)]*)//g'
    let at = src.find("fn forward").unwrap();
    let forward = &src[at..at + src[at..].find("\n}\n").unwrap() + 3];
    let mut reference = forward.replacen("fn forward", "fn reference", 1);
    while let Some(i) = reference.find(" + lora(") {
        let end = i + reference[i..].find(')').unwrap() + 1;
        reference.replace_range(i..end, "");
    }
    if !dpo {
        return src;
    }
    let masked =
        "sum(cross_entropy(forward(model, batch.idx), batch.tgt) * batch.mask) / sum(batch.mask)";
    assert!(src.contains(masked), "the loss is no longer `{masked}`");
    let src = src.replacen(masked, "dpo(model, batch.idx, batch.tgt, batch.mask)", 1);
    format!("{src}\n{reference}{DPO}")
}

/// The tokens of a row.
const T: usize = 64;

/// Three preference pairs, one in each format that frugl reads.
const PAIRS: &str = r#"{"input": {"messages": [{"role": "user", "content": "hi"}]}, "preferred_output": [{"role": "assistant", "content": "hello there"}], "non_preferred_output": [{"role": "assistant", "content": "go away"}]}
{"chosen": [{"role": "user", "content": "2+2?"}, {"role": "assistant", "content": "4"}], "rejected": [{"role": "user", "content": "2+2?"}, {"role": "assistant", "content": "22"}]}
{"prompt": [{"role": "user", "content": "sky?"}], "chosen": [{"role": "assistant", "content": "blue"}], "rejected": [{"role": "assistant", "content": "green cheese"}]}
"#;

/// A trainer of `module` on `train` and `val`, with the tokenizer and ChatML,
/// or the error of reading them.
fn trainer(name: &str, module: &frugl_front::Module, val: &str) -> Result<Trainer, String> {
    let dir = temp_dir(name);
    std::fs::write(dir.join("train.jsonl"), PAIRS).unwrap();
    std::fs::write(dir.join("val.jsonl"), val).unwrap();
    let tr = Trainer::new(module, &dir, None);
    std::fs::remove_dir_all(&dir).unwrap();
    let mut tr = tr?;
    tr.set_tokenizer(Tokenizer::parse_json(tokenizer_json().as_bytes()).unwrap())?;
    tr.set_template(&Template::ChatMl { system: None })?;
    Ok(tr)
}

/// Each pair takes rows 2i and 2i + 1: the conversation with the chosen
/// reply and then the one with the rejected reply, tokenized as plain
/// conversations would be.
#[test]
fn a_pair_takes_two_rows_in_order() {
    let t = trainer("rows", &program(2), PAIRS).unwrap();
    let Source::Chats(c) = &t.sources[0].1 else {
        panic!("no conversations")
    };
    assert!(c.paired && c.cut.is_empty() && c.dropped.is_empty());
    assert_eq!((c.conversations.len(), c.rows.len()), (6, 6));
    let tk = Tokenizer::parse_json(tokenizer_json().as_bytes()).unwrap();
    let template = Template::ChatMl { system: None };
    let text = |i: usize| {
        let (tokens, _) = template
            .tokens(&tk, &c.conversations[i].messages, &[], false)
            .unwrap();
        tk.decode(&tokens)
    };
    for (i, reply) in ["hello there", "go away", "4", "22", "blue", "green cheese"]
        .iter()
        .enumerate()
    {
        assert!(
            text(i).contains(&format!("assistant\n{reply}<|im_end|>")),
            "{}",
            text(i)
        );
    }
    let e = frugl_front::Eval {
        every: 1,
        on: "val".into(),
        batches: 3,
    };
    for (j, b) in t.eval_batches(&e).iter().enumerate() {
        let row = |r: usize| {
            b.idx[r * T..][..T]
                .iter()
                .map(|&x| x as u32)
                .collect::<Vec<_>>()
        };
        let (chosen, rejected) = (tk.decode(&row(0)), tk.decode(&row(1)));
        assert!(
            chosen.starts_with(&text(2 * j)[..text(2 * j).len() - 1]),
            "{chosen}"
        );
        assert!(
            rejected.starts_with(&text(2 * j + 1)[..text(2 * j + 1).len() - 1]),
            "{rejected}"
        );
    }
}

/// A batch of an odd number of rows cannot hold whole pairs, and pairs do
/// not mix with conversations.
#[test]
fn pairs_need_an_even_batch_and_pairs_everywhere() {
    let odd = frugl_front::compile(&source(3, false)).unwrap();
    let e = trainer("odd", &odd, PAIRS).err().unwrap();
    assert!(e.ends_with("holds preference pairs, which take two rows of a batch each, so the batch size 3 must be even"), "{e}");
    let chats = r#"{"messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}]}"#;
    let e = trainer("mixed", &program(2), chats).err().unwrap();
    assert!(
        e.ends_with("holds preference pairs and the other data sources must too"),
        "{e}"
    );
}

/// Before training LoRA adds nothing, so the model is its reference, every
/// margin is 0 and the loss is ln 2. Training makes the chosen replies more
/// likely than the rejected ones, so the loss falls. The C step gives the
/// interpreter's losses and params bit for bit.
#[test]
fn dpo_learns_the_chosen_replies() {
    let t = trainer("dpo", &program(2), PAIRS).unwrap();
    let mut logs = Vec::new();
    let o = RunOptions {
        eval_first: true,
        ..RunOptions::new(30, 1)
    };
    let run = t.run::<f64>(o, |l| logs.push(l.clone())).unwrap();
    let ln2 = std::f64::consts::LN_2;
    assert!((logs[0].val.unwrap() - ln2).abs() < 1e-12, "{:?}", logs[0]);
    assert!((run.losses[0] - ln2).abs() < 1e-12, "{:?}", run.losses);
    let last = logs.last().unwrap().val.unwrap();
    assert!(last < 0.5, "{logs:?}");

    if !have_cc() {
        eprintln!("skipped the C step, no `cc` found");
        return;
    }
    let (mut want, mut got) = (Vec::new(), Vec::new());
    let interp = t
        .run::<f32>(RunOptions::new(8, 1), |l| want.push(l.clone()))
        .unwrap();
    let opts = COptions {
        portable_gemm: true,
        ..COptions::default()
    };
    let c = t.build_c(&opts).unwrap();
    let native = t
        .run_c(&c, RunOptions::new(8, 1), |l| got.push(l.clone()))
        .unwrap();
    assert_eq!(got, want);
    assert_eq!(native.env.params, interp.env.params);
}
