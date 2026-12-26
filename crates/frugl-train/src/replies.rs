//! Steps that compute the logits only where the loss counts.
//!
//! The loss of `lines` data and of conversations counts only the answers
//! and the replies, which are often a small part of a batch. The logits of
//! a language model are its largest matmul, with a column for every token
//! of the vocabulary, and the loss reads them only through
//! `cross_entropy(...) * batch.mask`, which is 0 where the mask is.
//!
//! [`counted`] gives a graph that reads the positions where the mask is not
//! 0 as the input [`COUNTED`], `n` indices into the batch's `B * T`
//! positions. It gathers the rows of the logits' left operand at those
//! positions, multiplies only them and puts their losses back where they
//! were, with 0 at the other positions. The mask multiplies those by 0 as
//! before. So the values that the mask keeps are those of the old graph,
//! and every reduction adds them in the same places. A batch with fewer
//! than `n` such positions fills the rest of [`COUNTED`] with a position
//! whose mask is 0 (see [`positions`]).
//!
//! The elementwise ops between the matmul and the loss, such as the soft
//! cap of Gemma 4 and Muse Glimmer, run on the gathered rows too.

use crate::{Batch, MASK, Rows};
use frugl_ir::{BinaryOp, DType, Graph, NodeId, Op, TensorType};

/// The name of the input that holds the positions whose loss counts.
pub(crate) const COUNTED: &str = "counted";

/// The rows of the logits are a multiple of this. A GPU multiplies a
/// matrix of fewer rows another way, which adds in another order.
const ROWS: usize = 16;

/// The graph `g` that computes the logits of its losses only at the `n`
/// positions of the input [`COUNTED`] (see the module docs), or `None` if
/// it has no such loss or `n` saves nothing. A loss qualifies if its
/// logits are a matmul of `[B, T, C]` activations, maybe followed by
/// elementwise ops with constants such as a soft cap, which nothing else
/// reads, and every reader of the loss multiplies it by the mask or by another
/// of the inputs `zero`, which are 0 wherever the mask is.
pub(crate) fn counted(g: &Graph, n: usize, zero: &[&str]) -> Option<Graph> {
    let mask = g.inputs.iter().find(|i| i.name == MASK)?;
    let (b, t) = (*mask.ty.shape.first()?, *mask.ty.shape.get(1)?);
    if n >= b * t || !n.is_multiple_of(ROWS) || g.lookup(COUNTED).is_some() {
        return None;
    }
    let uses = g.use_counts();
    let mut readers = vec![Vec::new(); g.nodes.len()];
    for (i, node) in g.nodes.iter().enumerate() {
        for a in &node.args {
            readers[a.index()].push(i);
        }
    }
    let output = |i: usize| g.outputs.iter().any(|o| o.node.index() == i);
    let masked = |i: usize| {
        let node = &g.nodes[i];
        let is_zero = |&a: &NodeId| zero_where_masked(g, a, zero);
        matches!(node.op, Op::Binary(BinaryOp::Mul)) && node.args.iter().any(is_zero)
    };
    // The losses to cut, each with its logits: the matmul and the ops on
    // its result up to the loss.
    let losses: Vec<(usize, Vec<usize>)> = (g.nodes.iter().enumerate())
        .filter(|(_, node)| matches!(node.op, Op::SoftmaxXent { .. }))
        .filter_map(|(i, node)| {
            let logits = head(g, &uses, node.args[0])?;
            let mm = &g.nodes[logits[0]];
            let x = &g.ty(mm.args[0]).shape;
            let ok = x.len() == 3
                && x[..2] == [b, t]
                && g.ty(mm.args[1]).rank() == 2
                && !output(i)
                && readers[i].iter().all(|&r| masked(r));
            ok.then_some((i, logits))
        })
        .collect();
    if losses.is_empty() {
        return None;
    }
    // Nodes of the logits and the constants that only they read.
    let cut = |i: usize| {
        let constant = matches!(g.nodes[i].op, Op::Const(_)) && uses[i] == 1;
        losses
            .iter()
            .flat_map(|l| &l.1)
            .any(|&l| l == i || constant && g.nodes[l].args.iter().any(|a| a.index() == i))
    };

    let mut out = Graph {
        params: g.params.clone(),
        states: g.states.clone(),
        inputs: g.inputs.clone(),
        scalars: g.scalars.clone(),
        ..Graph::default()
    };
    let at = out.add_input(COUNTED, TensorType::new(DType::I32, [n]));
    let mut map = vec![NodeId(0); g.nodes.len()];
    let mut rows = None;
    for (i, node) in g.nodes.iter().enumerate() {
        if cut(i) {
            continue;
        }
        let args: Vec<NodeId> = node.args.iter().map(|a| map[a.index()]).collect();
        let o = node.origin.clone();
        map[i] = match losses.iter().find(|l| l.0 == i) {
            None => {
                let declared = node.op.is_declared().then(|| node.ty.clone());
                out.push(node.op.clone(), &args, declared, o).ok()?
            }
            Some((_, logits)) => {
                let rows = match rows {
                    Some(r) => r,
                    None => *rows.insert(out.push(Op::Input(at), &[], None, o.clone()).ok()?),
                };
                let mm = &g.nodes[logits[0]];
                let x = map[mm.args[0].index()];
                let w = map[mm.args[1].index()];
                let x_ty = out.ty(x).clone();
                let flat = x_ty.with_shape([b * t, x_ty.shape[2]]);
                let x = out.push(Op::Reshape, &[x], Some(flat), o.clone()).ok()?;
                let x = out
                    .push(Op::Gather { axis: 0 }, &[x, rows], None, o.clone())
                    .ok()?;
                let mut y = out
                    .push(mm.op.clone(), &[x, w], None, mm.origin.clone())
                    .ok()?;
                for &l in &logits[1..] {
                    let node = &g.nodes[l];
                    let mut args = Vec::new();
                    for a in &node.args {
                        args.push(match g.node(*a).op {
                            Op::Const(v) => {
                                let ty = out.ty(y).clone();
                                out.push(Op::Const(v), &[], Some(ty), node.origin.clone())
                                    .ok()?
                            }
                            _ => y,
                        });
                    }
                    y = out
                        .push(node.op.clone(), &args, None, node.origin.clone())
                        .ok()?;
                }
                let tgt_ty = out.ty(args[1]).with_shape([b * t]);
                let tgt = out
                    .push(Op::Reshape, &[args[1]], Some(tgt_ty), o.clone())
                    .ok()?;
                let tgt = out
                    .push(Op::Gather { axis: 0 }, &[tgt, rows], None, o.clone())
                    .ok()?;
                let loss = out.push(node.op.clone(), &[y, tgt], None, o.clone()).ok()?;
                let put = Op::ScatterAdd {
                    axis: 0,
                    acc: false,
                };
                let all = node.ty.with_shape([b * t]);
                let loss = out.push(put, &[loss, rows], Some(all), o.clone()).ok()?;
                out.push(Op::Reshape, &[loss], Some(node.ty.clone()), o)
                    .ok()?
            }
        };
    }
    for o in &g.outputs {
        out.add_output(&o.name, map[o.node.index()]);
    }
    for u in &g.updates {
        out.add_update(u.target, map[u.value.index()]);
    }
    out.validate().ok()?;
    Some(out)
}

/// The nodes of the logits that the loss reads as `x`, which nothing else
/// reads: a matmul and then elementwise ops on its result, each with
/// constants as its other args. `None` if `x` is not such logits.
fn head(g: &Graph, uses: &[usize], mut x: NodeId) -> Option<Vec<usize>> {
    let mut logits = Vec::new();
    loop {
        let node = g.node(x);
        if uses[x.index()] != 1 {
            return None;
        }
        logits.push(x.index());
        let from = |&a: &NodeId| !matches!(g.node(a).op, Op::Const(_));
        x = match node.op {
            Op::MatMul { ta: false, .. } => break,
            Op::Unary(_) => node.args[0],
            Op::Binary(_) => match node.args.iter().filter(|a| from(a)).collect::<Vec<_>>()[..] {
                [&a] => a,
                _ => return None,
            },
            _ => return None,
        };
    }
    logits.reverse();
    Some(logits)
}

/// Whether node `x` is 0 wherever the mask is, as the inputs `zero` are.
fn zero_where_masked(g: &Graph, x: NodeId, zero: &[&str]) -> bool {
    let n = g.node(x);
    match n.op {
        Op::Input(i) => zero.contains(&&g.inputs[i as usize].name[..]),
        Op::Binary(BinaryOp::Mul) => n.args.iter().any(|&a| zero_where_masked(g, a, zero)),
        _ => false,
    }
}

/// The positions of a batch whose loss can count for the step that
/// [`counted`] makes with `n` positions: the indices of the elements of
/// `mask` that are not 0 and then the first index where it is 0, until
/// there are `n`. `None` if there are more than `n`, or fewer and none
/// is 0.
pub(crate) fn positions(mask: &[f64], n: usize) -> Option<Vec<i32>> {
    let mut at: Vec<i32> = (0..mask.len() as i32)
        .filter(|&i| mask[i as usize] != 0.0)
        .collect();
    if at.len() < n {
        let zero = mask.iter().position(|&m| m == 0.0)? as i32;
        at.resize(n, zero);
    }
    (at.len() == n).then_some(at)
}

/// The positions of `batch` that `g` reads as [`COUNTED`], or none if it
/// does not read them.
pub(crate) fn of_batch(g: &Graph, batch: &Batch) -> Result<Vec<i32>, String> {
    let Some(i) = g.inputs.iter().find(|i| i.name == COUNTED) else {
        return Ok(Vec::new());
    };
    positions(&batch.mask(), i.ty.shape[0]).ok_or_else(|| {
        format!(
            "internal error: the loss of a batch counts more than the {} positions of its step",
            i.ty.shape[0]
        )
    })
}

/// The most positions whose loss counts in a batch of `b` rows of `rows`
/// that fit in `s` tokens, as a multiple of [`ROWS`]. A batch may take a
/// row twice, so it is `b` times the most of one row.
pub(crate) fn most(rows: &Rows, b: usize, s: usize) -> usize {
    let counts = (0..rows.len()).filter(|&r| rows.end(r) <= s);
    let one = counts
        .map(|r| {
            rows.rows[r]
                .1
                .iter()
                .skip(1)
                .take(s)
                .filter(|&&m| m)
                .count()
        })
        .max()
        .unwrap_or(0);
    positions_of(b, one)
}

/// The positions of a step for batches of `b` rows in which the loss counts
/// at most `one` times each, as a multiple of [`ROWS`].
pub(crate) fn positions_of(b: usize, one: usize) -> usize {
    (b * one).max(1).next_multiple_of(ROWS)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Trainer, set_scalar, step_options};
    use frugl_autodiff::build_template_step_with;
    use frugl_front::Module;
    use frugl_interp::{Env, eval_graph};

    const QUESTIONS: &str = include_str!("../../../examples/questions/questions.frugl");

    const LOSS: &str = "mean(cross_entropy(forward(model, batch.idx), batch.tgt))";
    const HEAD: &str = "return norm(x, m.n3) @ m.head.T;";
    /// The logits with a soft cap, as Gemma 4 and Muse Glimmer have.
    const CAPPED: (&str, &str) = (HEAD, "return 3.0 * tanh((norm(x, m.n3) @ m.head.T) / 3.0);");

    /// questions.frugl with `from` replaced by `to`, if given.
    fn module(edit: Option<(&str, &str)>) -> Module {
        let mut src = QUESTIONS.to_string();
        if let Some((from, to)) = edit {
            assert!(src.contains(from), "questions.frugl no longer has `{from}`");
            src = src.replacen(from, to, 1);
        }
        frugl_front::compile(&src)
            .unwrap_or_else(|e| panic!("{}", frugl_front::render_all(&e, "", &src)))
    }

    fn step(m: &Module, fwd: &Graph) -> Graph {
        let (train, opt) = (m.train.as_ref().unwrap(), m.step.as_ref().unwrap());
        let (template, groups) = crate::templates(opt);
        build_template_step_with(fwd, "loss", template, &groups, &step_options(train))
            .unwrap()
            .graph
    }

    /// One step that computes the logits only where the loss counts gives
    /// the loss and the params of the step that computes all of them, to
    /// the bit, also with a soft cap on the logits.
    #[test]
    fn a_step_keeps_the_bits_of_its_loss_and_params() {
        for edit in [None, Some(CAPPED)] {
            keeps_the_bits(&module(edit));
        }
    }

    fn keeps_the_bits(m: &Module) {
        let text: String = (1..=40)
            .map(|n| format!("{} > ab\n", "c".repeat(n)))
            .collect();
        let t = Trainer::from_texts(m, &[&text]).unwrap();
        let crate::Source::Lines(rows) = &t.sources[0].1 else {
            panic!("questions.frugl reads lines")
        };
        let [b, s] = t.shape;
        let n = most(rows, b, s);
        assert!(n < b * s / 4);
        let cut = counted(&m.graph, n, &[MASK]).unwrap();
        let (old, new) = (step(m, &m.graph), step(m, &cut));
        let mut at = t.batches(3, 0);
        let (mut x, mut y) = (Env::<f32>::new(&old, 3), Env::<f32>::new(&new, 3));
        for _ in 0..3 {
            let batch = t.next_batch(&mut at);
            let mut losses = Vec::new();
            for (g, env) in [(&old, &mut x), (&new, &mut y)] {
                t.set_values(env, 3).unwrap();
                set_scalar(g, env, &t.t, 1.0).unwrap();
                t.set_inputs(g, env, &batch).unwrap();
                losses.push(eval_graph(g, env).unwrap()[t.loss].data[0].to_bits());
            }
            assert_eq!(losses[0], losses[1]);
        }
        let bits = |e: &Env<f32>| -> Vec<Vec<u32>> {
            let params = e.params.iter().flatten();
            params
                .map(|p| p.data.iter().map(|x| x.to_bits()).collect())
                .collect()
        };
        assert_eq!(bits(&x), bits(&y));
    }

    /// Only a loss that the mask multiplies and only logits that nothing
    /// else reads are cut, and only to fewer rows than the batch has.
    #[test]
    fn only_logits_that_only_the_counted_loss_reads_are_cut() {
        let g = module(None).graph;
        assert!(counted(&g, 64, &[MASK]).is_some());
        let [b, t] = g.inputs[0].ty.shape[..] else {
            panic!()
        };
        assert!(counted(&g, b * t, &[MASK]).is_none());
        assert!(counted(&g, 40, &[MASK]).is_none());
        let all = "sum(cross_entropy(forward(model, batch.idx), batch.tgt)) / sum(batch.mask)";
        assert!(counted(&module(Some((LOSS, all))).graph, 64, &[MASK]).is_none());
        // Logits that are not a matmul and constants of their own.
        let added = (HEAD, "return norm(x, m.n3) @ m.head.T + x @ m.head.T;");
        assert!(counted(&module(Some(added)).graph, 64, &[MASK]).is_none());
        // The forward graph of evaluation gives all logits.
        let mut g = g;
        let logits = g
            .nodes
            .iter()
            .find(|n| matches!(n.op, Op::SoftmaxXent { .. }));
        let logits = logits.unwrap().args[0];
        g.add_output("logits", logits);
        assert!(counted(&g, 64, &[MASK]).is_none());
    }

    /// A long run gets a step of `T` tokens that computes only the logits
    /// that count, and so do its steps for short rows. A short run computes
    /// no other step.
    #[test]
    fn a_long_run_computes_only_the_logits_that_count() {
        let m = module(None);
        // Rows of 59 characters fill all `T` tokens.
        let lengths = (1..=40).chain([59; 8]);
        let text: String = lengths
            .map(|n| format!("{} > ab\n", "c".repeat(n)))
            .collect();
        for steps in [0, u64::MAX] {
            let mut t = Trainer::from_texts(&m, &[&text]).unwrap();
            let fit = t.fit(None).unwrap();
            let lengths = t.add_short_steps(&m, &fit, steps).unwrap();
            let [_, all] = t.shape;
            assert_eq!(lengths.iter().filter(|&&s| s == all).count(), 1);
            let last = t.short.last().map(|s| s.0);
            assert_eq!(last, (steps > 0).then_some(all), "{lengths:?}");
            assert!(t.short.iter().all(|s| s.1.lookup(COUNTED).is_some()));
        }
    }

    /// The chat programs of every family that `frugl new` writes compute
    /// only the logits that count, also those with a soft cap.
    #[test]
    fn every_family_computes_only_the_logits_that_count() {
        let small = r#""hidden_size": 32, "intermediate_size": 64, "num_attention_heads": 4,
            "num_key_value_heads": 2, "num_hidden_layers": 2, "rms_norm_eps": 1e-06,
            "vocab_size": 64"#;
        let configs = [
            format!(r#"{{"architectures": ["LlamaForCausalLM"], {small}}}"#),
            format!(r#"{{"architectures": ["MistralForCausalLM"], {small}}}"#),
            format!(r#"{{"architectures": ["Qwen2ForCausalLM"], {small}}}"#),
            format!(r#"{{"architectures": ["Qwen3ForCausalLM"], "head_dim": 16, {small}}}"#),
            include_str!("../tests/qwen3_moe_config.json").into(),
            include_str!("../tests/qwen2_moe_config.json").into(),
            include_str!("../tests/gemma3_multimodal_config.json").into(),
            include_str!("../tests/gemma4_config.json").into(),
            include_str!("../tests/qwen3_5_config.json").into(),
            include_str!("../tests/qwen3_5_moe_config.json").into(),
            include_str!("../tests/muse_glimmer_config.json").into(),
        ];
        let o = crate::NewOptions {
            batch: 2,
            context: 16,
            file: "model.frugl".into(),
            sharded: false,
            lora: None,
            tune: crate::Tune::Chat,
        };
        let families = include_bytes!("../tests/families_golden.json");
        let families = crate::json::Json::parse(families).unwrap();
        let families = ["granite", "smollm3", "olmo2"]
            .map(|f| families.get(f).unwrap().get("config").unwrap().tojson());
        let pictures = include_str!("../tests/qwen3_5_images_config.json");
        let pictures = crate::hf_image_program(pictures.as_bytes(), &o).unwrap();
        let programs = configs
            .iter()
            .chain(&families)
            .map(|c| crate::hf_program(c.as_bytes(), &o).unwrap());
        for src in programs.chain([pictures]) {
            let m = frugl_front::compile(&src)
                .unwrap_or_else(|e| panic!("{}", frugl_front::render_all(&e, "", &src)));
            assert!(counted(&m.graph, 16, &[MASK]).is_some(), "{}", &src[..200]);
        }
    }

    #[test]
    fn positions_fill_up_with_one_that_does_not_count() {
        let mask = [0.0, 1.0, 1.0, 0.0, 1.0];
        assert_eq!(positions(&mask, 3), Some(vec![1, 2, 4]));
        assert_eq!(positions(&mask, 5), Some(vec![1, 2, 4, 0, 0]));
        assert_eq!(positions(&mask, 2), None);
        assert_eq!(positions(&[1.0; 4], 6), None);
    }

    /// A batch may take the row with the longest answer twice.
    #[test]
    fn most_is_twice_the_longest_answer_of_rows_that_fit() {
        let row = |ends: usize, counts: usize| {
            let marks = (0..=ends).map(|i| i > ends - counts).collect();
            (vec![0; ends + 1], marks)
        };
        let rows = Rows {
            rows: vec![row(10, 3), row(20, 12), row(100, 50)],
            pictures: Vec::new(),
            pad: 0,
            paired: false,
        };
        assert_eq!(most(&rows, 2, 20), 32);
        assert_eq!(most(&rows, 2, 10), 16);
        assert_eq!(most(&rows, 4, 100), 208);
    }
}
