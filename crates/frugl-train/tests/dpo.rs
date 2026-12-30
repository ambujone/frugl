//! examples/dpo is the program that the DPO section of docs/preferences.md builds,
//! and its loss is the one that the log-probability of each reply alone
//! gives.

use frugl_autodiff::grad;
use frugl_front::Module;
use frugl_interp::{Env, Tensor, eval_nodes};
use frugl_ir::{Graph, Leaf};
use frugl_train::{Lora, NewOptions, Tune, hf_program, parse_pairs};

const DPO: &str = include_str!("../../../examples/dpo/dpo.frugl");
const GUIDE: &str = include_str!("../../../docs/preferences.md");
const T: usize = 24;
const SMALL: [(&str, &str); 5] = [
    ("const V = 49152;", "const V = 13;"),
    (
        "const C = 576;  const L = 30;",
        "const C = 36;  const L = 2;",
    ),
    ("const H = 1536;", "const H = 16;"),
    (
        "const B = 4;  const T = 128;",
        "const B = 4;  const T = 24;",
    ),
    ("const RANK = 16;", "const RANK = 2;"),
];

fn module(src: &str, edits: &[(&str, &str)]) -> Module {
    let mut src = src.to_string();
    for (from, to) in edits {
        assert!(src.contains(from), "the program no longer has `{from}`");
        src = src.replacen(from, to, 1);
    }
    frugl_front::compile(&src)
        .unwrap_or_else(|e| panic!("{}", frugl_front::render_all(&e, "", &src)))
}

/// What `frugl new HuggingFaceTB/SmolLM2-135M-Instruct --chat --lora 16`
/// writes.
fn new_program() -> String {
    let config = r#"{"architectures": ["LlamaForCausalLM"], "hidden_size": 576,
        "intermediate_size": 1536, "num_attention_heads": 9, "num_key_value_heads": 3,
        "num_hidden_layers": 30, "rms_norm_eps": 1e-05, "rope_theta": 100000,
        "tie_word_embeddings": true, "vocab_size": 49152, "hidden_act": "silu"}"#;
    let o = NewOptions {
        batch: 4,
        context: 128,
        file: "dpo.frugl".into(),
        sharded: false,
        lora: Some(Lora::new(16, Lora::targets("all").unwrap())),
        tune: Tune::Chat,
    };
    hf_program(config.as_bytes(), &o).unwrap()
}

/// The steps of the guide give the example: the function `reference` that
/// its `sed` command makes, the loss it shows, the steps and the rate.
#[test]
fn the_example_is_the_program_of_the_guide() {
    let new = new_program();
    let at = new.find("fn forward").unwrap();
    let forward = &new[at..at + new[at..].find("\n}\n").unwrap() + 3];
    let mut reference = forward.replacen("fn forward", "fn reference", 1);
    while let Some(i) = reference.find(" + lora(") {
        let end = i + reference[i..].find(')').unwrap() + 1;
        reference.replace_range(i..end, "");
    }
    let section = GUIDE.split("\n## Training on preferences (DPO)\n").nth(1);
    let section = section.unwrap().split("\n## ").next().unwrap();
    let block = |start: &str| {
        let at = section.find(&format!("```\n{start}")).unwrap() + 4;
        section[at..].split("```").next().unwrap()
    };
    let guide = module(
        &format!("{new}\n{reference}\n{}", block("const BETA")),
        &[
            (
                "  loss      sum(cross_entropy(forward(model, batch.idx), batch.tgt) * batch.mask) / sum(batch.mask);\n",
                block("  loss"),
            ),
            ("lr = 1e-3", "lr = 1e-4"),
            ("steps     200;", "steps     50;"),
        ],
    );
    let example = module(DPO, &[]);
    let graphs = |m: &Module| {
        let step = &m.step.as_ref().unwrap().graph;
        let text = frugl_ir::text::print(&m.graph) + &frugl_ir::text::print(step);
        let lines = text.lines().map(|l| l.split(", span=").next().unwrap());
        lines.collect::<Vec<_>>().join("\n")
    };
    assert!(graphs(&example) == graphs(&guide), "the graphs differ");
    let (a, b) = (example.train.unwrap(), guide.train.unwrap());
    assert_eq!(
        (&a.checkpoint, &a.tensors, &a.data, &a.frozen, a.steps),
        (&b.checkpoint, &b.tensors, &b.data, &b.frozen, b.steps)
    );
}

/// The example trains on 100 pairs and holds out 20 others.
#[test]
fn the_pairs_of_the_example() {
    let read = |text: &str| -> Vec<String> {
        let pairs = parse_pairs(text.as_bytes()).unwrap();
        (pairs.chunks(2))
            .map(|p| p[0].messages[0].content.clone())
            .collect()
    };
    let train = read(include_str!("../../../examples/dpo/train.jsonl"));
    let val = read(include_str!("../../../examples/dpo/val.jsonl"));
    assert_eq!((train.len(), val.len()), (100, 20));
    assert!(val.iter().all(|q| !train.contains(q)));
}

type Rows = [(Vec<u32>, Vec<bool>)];

/// `params` and `rows`, each the tokens and whether each is learned.
fn batch(g: &Graph, params: &Env<f64>, rows: &Rows) -> Env<f64> {
    let mut env = Env::<f64>::new(g, 0);
    env.params.clone_from(&params.params);
    let (mut idx, mut tgt, mut mask) = (Vec::new(), Vec::new(), Vec::new());
    for (tokens, learned) in rows {
        for i in 0..T {
            let at = |i: usize| f64::from(*tokens.get(i).unwrap_or(&2));
            idx.push(at(i));
            tgt.push(at(i + 1));
            mask.push(f64::from(u8::from(learned.get(i + 1) == Some(&true))));
        }
    }
    for (name, data) in [("idx", idx), ("tgt", tgt), ("mask", mask)] {
        let t = Tensor::from_f64([rows.len(), T], &data);
        env.set(g, name, t).unwrap();
    }
    env
}

fn loss(m: &Module, params: &Env<f64>, rows: &Rows) -> f64 {
    let g = &m.graph;
    let env = batch(g, params, rows);
    eval_nodes(g, &env).unwrap()[g.output("loss").unwrap().index()].data[0]
}

/// `prompt` and then `reply`, as the ChatML template writes them: 1 starts a
/// message and 2 ends it, 3 is the role of a reply and 4 a new line.
fn row(prompt: &[u32], reply: &[u32]) -> (Vec<u32>, Vec<bool>) {
    let tokens = [prompt, &[1, 3, 4], reply, &[2, 4]].concat();
    let start = prompt.len() + 3;
    let learned = (0..tokens.len()).map(|i| i >= start && i + 1 < tokens.len());
    let learned = learned.collect();
    assert!(tokens.len() <= T + 1);
    (tokens, learned)
}

/// The program without DPO gives the log-probability of each reply alone,
/// before training and with the LoRA updates. The loss follows from them,
/// for a pair with a system message and for one without.
#[test]
fn the_loss_is_that_of_each_reply_alone() {
    let dpo = module(DPO, &SMALL);
    let mut alone = SMALL.to_vec();
    alone.push(("const B = 4;", "const B = 1;"));
    alone.push((" * batch.mask) / sum(batch.mask);", " * batch.mask);"));
    let alone = module(&new_program(), &alone);
    let names =
        |m: &Module| -> Vec<String> { (m.graph.params.iter()).map(|p| p.name.clone()).collect() };
    assert_eq!(names(&dpo), names(&alone));

    let before = Env::<f64>::new(&alone.graph, 7);
    let mut tuned = before.clone();
    for (p, t) in alone.graph.params.iter().zip(&mut tuned.params) {
        if p.name.ends_with("_lora_b") {
            let values = t.as_mut().unwrap().data.iter_mut().enumerate();
            values.for_each(|(i, x)| *x = 10.0 * (i as f64 + 1.0).sin());
        }
    }

    type Pair = (&'static [u32], [&'static [u32]; 2]);
    let pairs: [Pair; 2] = [
        (
            &[1, 5, 4, 8, 2, 4, 1, 6, 4, 9, 2, 4],
            [&[7], &[10, 11, 7, 12]],
        ),
        (&[1, 6, 4, 9, 12, 2, 4], [&[7, 8, 10], &[11]]),
    ];
    let mut want = 0.0;
    for (prompt, replies) in &pairs {
        // How much more likely training made each reply, as a logarithm.
        let [chosen, rejected] = replies.map(|r| {
            let row = [row(prompt, r)];
            loss(&alone, &before, &row) - loss(&alone, &tuned, &row)
        });
        assert!((chosen - rejected).abs() > 0.1, "{chosen} {rejected}");
        want += (1.0 + (-0.1 * (chosen - rejected)).exp()).ln() / 2.0;
    }
    let rows: Vec<_> = (pairs.iter())
        .flat_map(|(prompt, replies)| replies.map(|r| row(prompt, r)))
        .collect();
    let got = loss(&dpo, &tuned, &rows);
    assert!((got - want).abs() < 1e-12, "{got} {want}");
    let start = loss(&dpo, &before, &rows);
    assert!((start - 2f64.ln()).abs() < 1e-15, "{start}");
}

/// Every margin is 0 at the first step, where the parts of a softplus have
/// kinks. The gradient there is still that of finite differences.
#[test]
fn the_first_gradient_is_right() {
    let dpo = module(DPO, &SMALL);
    let mut start = Env::<f64>::new(&dpo.graph, 7);
    let prompt = [1, 6, 4, 9, 12, 2, 4];
    let rows = [[7, 8], [11, 5], [10, 7], [8, 12]].map(|r| row(&prompt, &r));
    let mut params = dpo.graph.params.iter();
    let p = params.position(|p| p.name == "v_lora_b").unwrap();
    let mut g = dpo.graph.clone();
    let l = g.output("loss").unwrap();
    let d = grad(&mut g, l, &[Leaf::Param(p as u32)]).unwrap()[0].unwrap();
    let got = eval_nodes(&g, &batch(&g, &start, &rows)).unwrap()[d.index()].clone();
    for (i, &got) in got.data.iter().enumerate() {
        let mut at = |x: f64| {
            start.params[p].as_mut().unwrap().data[i] = x;
            loss(&dpo, &start, &rows)
        };
        let want = (at(1e-4) - at(-1e-4)) / 2e-4;
        at(0.0);
        assert!(
            (got - want).abs() < 1e-6 * (1e-3 + want.abs()),
            "{got} {want}"
        );
    }
    assert!(got.data.iter().any(|x| x.abs() > 1e-4), "{:?}", got.data);
}
