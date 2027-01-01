//! The rewrites of whole graphs, on every model of a small family: training
//! steps and the graphs that write text.

use crate::kernels::other_place;
use crate::run::{self, After};
use crate::term::{self, Rules, Sym, cast, leaf};
use crate::{B, How, Rule, joined, program, shapes};
use frugl_autodiff::{MICRO, StepOptions, count_of_batch, is_sum, sums_of_batch, update_of_sums};
use frugl_interp::{Float, persistents};
use frugl_ir::{
    BinaryOp, CROSS, DType, Graph, Init, Node, NodeId, Op, Persistent, Phase, ReduceOp, TensorType,
    UnaryOp, text,
};
use frugl_plan::{
    Allow, Fit, FitError, fit_for, plan_for, prepare, prepare_waiting, rewrite, rows_of,
    store_params, tokens_of, update_in_place,
};
use frugl_sched::{
    Iota, KernelBody, KernelProgram, Layout, Part, SIDE, Target, fuse_attention, schedule_for,
};
use frugl_train::{Kv, Replies, Weights, step_options};
use std::sync::Arc;

/// The sizes of a small model and what is special about it.
#[derive(Clone, Copy, Debug)]
struct Model {
    batch: usize,
    context: usize,
    /// The values of a token, C.
    width: usize,
    heads: usize,
    layers: usize,
    /// Its head is its embedding.
    tied: bool,
    /// Only LoRA matrices train.
    lora: bool,
    /// A mask weighs the tokens.
    masked: bool,
    accumulate: usize,
    clip: bool,
    /// A reward weighs the tokens, as in GRPO.
    graded: bool,
    /// The attention reads the last two tokens only.
    window: bool,
    /// The keys pick which of them the attention reads, for all heads at once.
    sparse: bool,
    /// More statements of a layer, on `x` and its norm `h`.
    more: &'static str,
    /// The scores before the mask and what the weights multiply, of the
    /// queries `q`, the keys `k` and the weights `p`.
    attention: [&'static str; 2],
}

/// The smallest one.
const SMALL: Model = Model {
    batch: 1,
    context: 1,
    width: 2,
    heads: 1,
    layers: 1,
    tied: false,
    lora: false,
    masked: false,
    accumulate: 1,
    clip: false,
    graded: false,
    window: false,
    sparse: false,
    more: "",
    attention: ["q @ k.T", "p @ k"],
};

impl Model {
    fn source(&self) -> String {
        let Model {
            batch,
            context,
            width,
            heads,
            layers,
            more: extra,
            attention: [scores, values],
            ..
        } = *self;
        let or = |b: bool, yes: &'static str, no: &'static str| if b { yes } else { no };
        let head = or(self.tied, "", "param head: f32[V, C] = normal(0.5);");
        let read = or(self.tied, "wte", "head");
        let more = "param la: f32[L, 1, C] = normal(0.5); param lb: f32[L, C, 1] = zeros;";
        let lora = or(self.lora, more, "");
        let add = or(self.lora, "+ (h @ m.la[l].T) @ m.lb[l].T", "");
        let window = or(self.window, ", window = 2", "");
        let pick = or(
            self.sparse,
            "let few = where(causal_mask(k @ k.T) > 0.1, 1.0, 0.0);
    let few = sum(few, 1, keep) > 0.5;",
            "",
        );
        let [some, low] = match self.sparse {
            true => ["where(few, ", ", -1e39)"],
            false => [""; 2],
        };
        let places = match extra {
            _ if extra.contains("m.at") => "param at: f32[C, T + 1] = normal(0.5);",
            _ if extra.contains("m.gap") => "param gap: f32[3, C] = normal(0.5);",
            _ => "",
        };
        let mask = match (self.graded, self.masked) {
            (true, _) => " * batch.adv) / sum(batch.mask",
            (_, true) => " * batch.mask) / sum(batch.mask",
            _ => ") / (B * T",
        };
        let grade = or(
            self.graded,
            "reward \"python3 reward.py\"; sample group 2, tokens 1, temperature 1.0;",
            "",
        );
        let clip = or(self.clip, "clip_grad_norm 1.0;", "");
        let freeze = match (self.lora, self.tied) {
            (false, _) => "",
            (true, true) => "freeze wte, wpe, w, fc, out;",
            (true, false) => "freeze wte, wpe, w, fc, out, head;",
        };
        let accumulate = match self.accumulate {
            1 => String::new(),
            n => format!("accumulate {n};"),
        };
        format!(
            "const B = {batch}; const T = {context}; const L = {layers}; const NH = {heads};
const C = {width}; const V = 3; const HS = C / NH;
model M {{
  param wte: f32[V, C] = normal(0.5);
  param wpe: f32[T, C] = normal(0.5);
  param w: f32[L, C, C] = normal(0.5);
  param fc: f32[L, 3, C] = normal(0.5);
  param out: f32[L, C, 3] = normal(0.5);
  {places}
  {head}
  {lora}
}}
fn norm[..N, D](x: f32[..N, D]) -> f32[..N, D] {{
  return x * rsqrt(mean(x * x, -1, keep) + 1e-5);
}}
fn heads(x: f32[B, T, C]) -> f32[B, NH, T, HS] {{
  return x.reshape(B, T, NH, HS).permute(0, 2, 1, 3);
}}
fn forward(m: M, idx: i32[B, T]) -> f32[B, T, V] {{
  var x = m.wte[idx] + m.wpe;
  for l in 0..L {{
    let h = norm(x);
    let q = heads(h @ m.w[l].T {add});
    let k = heads(h);
    {pick}
    let p = softmax(causal_mask({some}({scores}) * (1.0 / sqrt(HS)){low}{window}), -1);
    x = x + ({values}).permute(0, 2, 1, 3).reshape(B, T, C);
    {extra}
    let h = norm(x) @ m.fc[l].T;
    x = x + (h * (1.0 + tanh(h))) @ m.out[l].T;
  }}
  return x @ m.{read}.T;
}}
optimizer Momentum(lr: f32, b: f32 = 0.9) {{
  state m = zeros;
  step(p, g, t) {{
    m = b * m + g;
    p = p - lr * m;
  }}
}}
train t {{
  model M;
  data train = {data};
  loss sum(cross_entropy(forward(model, batch.idx), batch.tgt){mask});
  optimizer Momentum(lr = 1e-2);
  {accumulate} {clip} {freeze} {grade}
  steps 4;
}}",
            data = match (self.graded, self.masked) {
                (true, _) => "tokens(\"train.jsonl\", B, T)",
                (_, true) => "lines(\"train.txt\", B, T, answer_after = \" > \")",
                _ => "tokens(\"train.bin\", B, T)",
            },
        )
    }

    fn module(&self) -> frugl_front::Module {
        let src = self.source();
        frugl_front::compile(&src)
            .unwrap_or_else(|e| panic!("{}", frugl_front::render_all(&e, "model.frugl", &src)))
    }

    /// Its training step.
    fn step(&self) -> Graph {
        self.step_with(Weights::F32)
    }

    /// Its training step with its frozen weights stored as `weights`.
    fn step_with(&self, weights: Weights) -> Graph {
        let m = self.module();
        let o = step_options(m.train.as_ref().unwrap());
        frugl_train::build_step(&m.graph, "loss", m.step.as_ref().unwrap(), &o, weights)
            .unwrap_or_else(|e| panic!("{self:?}: {e:?}"))
    }

    /// Its forward pass with the logits.
    fn forward(&self) -> (Graph, NodeId) {
        let mut g = self.module().graph;
        let loss = |n: &frugl_ir::Node| matches!(n.op, Op::SoftmaxXent { .. });
        let x = g.nodes.iter().find(|n| loss(n)).unwrap().args[0];
        g.outputs.push(frugl_ir::Output {
            name: "logits".into(),
            node: x,
        });
        (g, x)
    }
}

/// Every model of the family that `keep` keeps.
fn models(keep: impl Fn(&Model) -> bool) -> Vec<Model> {
    let mut all = Vec::new();
    for (context, n) in (1..=3).flat_map(|t| (0..1 << 8).map(move |n| (t, n))) {
        let bit = |k: usize| n >> k & 1;
        all.push(Model {
            batch: bit(0) + 1,
            context,
            width: 2,
            heads: bit(1) + 1,
            layers: bit(2) + 1,
            tied: bit(3) == 1,
            lora: bit(4) == 1,
            masked: bit(5) == 1,
            accumulate: 1 + 2 * bit(6),
            clip: bit(7) == 1,
            ..SMALL
        });
    }
    all.retain(keep);
    all
}

/// Models that draw random numbers in a layer, one of them with values that
/// the gradient does not pass.
fn noisy() -> Vec<Model> {
    let more = [
        "x = x * (1.0 + 0.1 * randn(B, T, C));",
        "x = where(rand(B, T, 1) < 0.5, x, stop_gradient(x) * rand(B, T, C));",
    ];
    let all = more.map(|more| {
        [false, true].map(|lora| Model {
            context: 2,
            layers: 2,
            lora,
            more,
            ..SMALL
        })
    });
    all.concat()
}

/// `n` random models that are larger than those of [`models`], each as
/// `special` changes it.
fn larger_models(n: u64, special: impl Fn(Model) -> Model) -> impl Iterator<Item = Model> {
    (0..n).map(move |seed| {
        let pick = |k, n| term::mix(seed, k) as usize % n;
        let heads = pick(0, 3) + 1;
        special(Model {
            batch: pick(1, 3) + 1,
            context: pick(2, 3) + 4,
            width: heads * (pick(3, 2) + 2),
            heads,
            layers: pick(4, 3) + 1,
            tied: pick(5, 2) == 1,
            lora: pick(6, 2) == 1,
            masked: pick(7, 2) == 1,
            accumulate: pick(8, 4) + 1,
            clip: pick(9, 2) == 1,
            ..SMALL
        })
    })
}

/// The value `name` of `all`.
fn value<'a>(all: &'a After, name: &str) -> &'a Vec<Sym> {
    let of = |x: &&(String, Vec<Sym>)| x.0 == name;
    &all.iter().find(of).unwrap_or_else(|| panic!("no {name}")).1
}

/// Fails unless `got` has the values that `want` has under the same names.
fn same(g: &Graph, how: &How, want: &After, got: &After) -> Result<(), String> {
    assert!(!got.is_empty());
    let want = got.iter().map(|x| (x.0.clone(), value(want, &x.0).clone()));
    how.same(g, &want.collect(), got)
}

/// The outputs of `g` and what it updates.
fn made(g: &Graph, mut all: After) -> After {
    let updated = |name: &str| {
        g.updates.iter().any(|u| match u.target {
            Persistent::Param(i) => g.params[i as usize].name == name,
            Persistent::State(i) => g.states[i as usize].name == name,
        })
    };
    all.retain(|x| g.output(&x.0).is_some() || updated(&x.0));
    all
}

/// The rules that a target keeps: the bits, or the real numbers.
fn rules(target: Target) -> Rules {
    match target.cuda() {
        true => Rules::Real,
        false => Rules::Bits,
    }
}

const TARGETS: [Target; 3] = [Target::Cpu, Target::Gpu, Target::Cuda];

/// The values of the leaves of a step: tokens below 3 and in batch `micro`.
fn batch(micro: usize, rules: Rules) -> How {
    How {
        ints: 3,
        known: vec![(MICRO.into(), vec![micro as f64])],
        ..How::new(rules)
    }
}

/// A step that computes values again, and moves its updates up, gives the
/// same bits: with marks on random nodes, and as the planner fits budgets.
// Slow: runs each program on symbols, whole steps of a model for each target.
#[test]
fn compute_again() {
    let mut rule = Rule::new("compute-again");
    let again = |g: &Graph| g.nodes.iter().any(|n| n.origin.phase == Phase::Recompute);
    let keep = |m: &Model| m.context == 2 && m.batch == 1 && m.accumulate == 1;
    let larger = larger_models(8, |m| Model { accumulate: 1, ..m });
    let all = models(keep).into_iter().chain(larger).chain(noisy());
    for (i, m) in all.enumerate() {
        let g = m.step();
        for t in TARGETS {
            let how = move || batch(1, rules(t));
            for round in 0..3u64 {
                let g = g.clone();
                rule.checks.push(Box::new(move |plant| {
                    let share = [10, 3, 1][round as usize];
                    let mark = |k| term::mix(i as u64 * 3 + round, k as u64).is_multiple_of(share);
                    let marks: Vec<bool> = (0..g.nodes.len()).map(mark).collect();
                    let mut new = rewrite(&g, &marks, t);
                    if plant {
                        // A value that is computed again reads another one.
                        let ty = |n: NodeId| new.ty(n).clone();
                        let place = new.nodes.iter().enumerate().find_map(|(k, n)| {
                            let a = *n.args.first()?;
                            let id = |b: usize| NodeId(b as u32);
                            let other = |&b: &usize| b != a.index() && ty(id(b)) == ty(a);
                            let again = n.origin.phase == Phase::Recompute;
                            again
                                .then(|| (0..k).find(other))
                                .flatten()
                                .map(|b| (k, id(b)))
                        });
                        let Some((k, b)) = place else {
                            return Ok(false);
                        };
                        new.nodes[k].args[0] = b;
                    }
                    let mut p = schedule_for(&new, t).map_err(|e| e.to_string())?;
                    update_in_place(&mut p);
                    (how().kernels(&g, &p, &plan_for(&p, t).layout))
                        .map_err(|e| format!("{t:?} {m:?}: {e}"))?;
                    Ok(plant || again(&new))
                }));
            }
            let g = g.clone();
            rule.checks.push(Box::new(move |plant| {
                if plant {
                    return Ok(false);
                }
                let fit = |b| fit_for(&g, b, Allow::default(), t);
                let base = fit(None).map_err(|e| e.to_string())?;
                let mut acts = false;
                for k in (5..=8).rev() {
                    let f = match fit(Some(base.total_bytes() * k / 8)) {
                        Ok(f) => f,
                        Err(FitError::TooBig { best, .. }) => *best,
                        Err(e) => return Err(e.to_string()),
                    };
                    (how().kernels(&g, &f.program, &f.plan.layout))
                        .map_err(|e| format!("{t:?} {m:?} in {k}/8: {e}"))?;
                    acts |= again(&f.graph);
                }
                Ok(acts)
            }));
        }
    }
    rule.end();
}

/// The parts of a step that adds up the gradients of several batches.
#[test]
fn update_of_the_sums() {
    let mut rule = Rule::new("update-of-sums");
    let larger = larger_models(8, |m| Model {
        accumulate: m.accumulate + 1,
        ..m
    });
    let small = models(|m| m.accumulate > 1 && m.batch == 1);
    let noisy = noisy().into_iter().map(|m| Model { accumulate: 2, ..m });
    for m in small.into_iter().chain(larger).chain(noisy) {
        let g = m.step();
        rule.checks.push(Box::new(move |plant| {
            term::start(Rules::Bits);
            let sums = sums_of_batch(&g)?;
            for micro in 1..=m.accumulate {
                let how = batch(micro, Rules::Bits);
                let whole = run::eval(&g, &how.known)?;
                let part = made(&sums, run::eval(&sums, &how.known)?);
                same(&g, &how, &whole, &part)?;
                if micro < m.accumulate {
                    continue;
                }
                // The update reads the sums that are there now.
                let given = |name: &str, ty: &TensorType| {
                    let state = g.states.iter().find(|s| s.name == name);
                    match state.is_some_and(is_sum) && !plant {
                        true => value(&part, name).clone(),
                        false => run::given(name, ty, &how.known),
                    }
                };
                let update = update_of_sums(&g)?;
                let new = made(&update, run::eval_on(&update, &given)?);
                same(&g, &how, &whole, &new).map_err(|e| format!("{m:?}: {e}"))?;
            }
            Ok(true)
        }));
        if m.clip {
            continue;
        }
        // The batch of a reply whose reward is that of the others: each token
        // weighs 0, over real numbers.
        let m = Model {
            graded: true,
            masked: false,
            batch: 2,
            ..m
        };
        let g = m.step();
        let count = count_of_batch(&g).unwrap().unwrap();
        rule.checks.push(Box::new(move |plant| {
            for micro in 1..m.accumulate {
                let mut how = batch(micro, Rules::Real);
                let adv = g.inputs.iter().find(|i| i.name == "adv").unwrap();
                let weight = if plant { 1.0 } else { 0.0 };
                how.known.push(("adv".into(), vec![weight; adv.ty.elems()]));
                term::start(Rules::Real);
                let whole = run::eval(&g, &how.known)?;
                let mut part = made(&count, run::eval(&count, &how.known)?);
                // It gives no loss.
                part.retain(|x| g.output(&x.0).is_none());
                same(&g, &how, &whole, &part).map_err(|e| format!("{m:?}: {e}"))?;
            }
            Ok(true)
        }));
    }
    rule.end();
}

/// The norm of a gradient of `n` elements is the root of the sum of all their
/// squares, however they are grouped to add them up.
// Slow: runs each program on symbols, whole steps of a model for each target.
#[test]
fn sums_in_two_levels() {
    let mut rule = Rule::new("sums-in-two-levels");
    let small = SMALL.module();
    let step = small.step.unwrap();
    let few = (1..=70)
        .chain(4090..4110)
        .chain([5040, 8192, 10_007, 16_384])
        .chain((0..8).map(|k| 4096 + term::mix(k, 0) as usize % 20_000));
    for n in few.chain((1..12).map(|k| 4096 + 97 * k * k)) {
        let mut b = B::default();
        let [w, z] = [b.param("w", &[n]), b.input("z", DType::F32, &[n])];
        let y = b.op(Op::Binary(BinaryOp::Mul), &[w, z]);
        let (axes, keep) = (vec![0], false);
        let op = ReduceOp::Sum;
        let loss = b.op(Op::Reduce { op, axes, keep }, &[y]);
        b.g.add_output("loss", loss);
        let o = StepOptions {
            clip_grad_norm: Some(1.0),
            ..StepOptions::default()
        };
        let g = frugl_train::build_step(&b.g, "loss", &step, &o, Weights::F32).unwrap();
        rule.checks.push(Box::new(move |plant| {
            term::start(Rules::Real);
            let got = run::eval(&g, &[])?;
            // The step by hand, with one sum.
            let all = |name: &str| -> Vec<Sym> { (0..n).map(|i| leaf(name, i)).collect() };
            let (w, m, z, lr) = (all("w"), all("m.w"), all("z"), leaf("lr", 0));
            let first = plant as usize;
            let squares = z[first..].iter().fold(Sym::ZERO, |s, &z| s + z * z);
            let norm = squares.sqrt();
            let scale = Float::min(term::konst(1.0) / (norm + konst32(1e-6)), Sym::ONE);
            let m: Vec<Sym> = (0..n).map(|i| konst32(0.9) * m[i] + z[i] * scale).collect();
            let w: Vec<Sym> = (0..n).map(|i| w[i] - lr * m[i]).collect();
            let how = How::new(Rules::Real);
            let want = vec![("w".to_string(), w), ("m.w".to_string(), m)];
            let got = want
                .iter()
                .map(|x| (x.0.clone(), value(&got, &x.0).clone()));
            how.same(&g, &want, &got.collect())
                .map_err(|e| format!("{n}: {e}"))?;
            Ok(n > 4096)
        }));
    }
    rule.end();
}

/// `v` as a constant of a graph in f32.
fn konst32(v: f32) -> Sym {
    term::konst(v as f64)
}

/// Two cards compute what one does.
#[test]
fn two_cards() {
    let mut rule = Rule::new("two-cards");
    // No layer reads the second row of `gap`.
    let gap = Model {
        layers: 2,
        more: "x = x + m.gap[2 * l];",
        ..SMALL
    };
    let all = models(|m| m.layers == 2 && m.batch == 1);
    let larger = larger_models(8, |m| Model {
        layers: m.layers + 1,
        ..m
    });
    for m in all.into_iter().chain([gap]).chain(larger) {
        let g = m.step();
        rule.checks.push(Box::new(move |plant| {
            let mut cards = frugl_autodiff::cut(&g, 1, None)?;
            if plant {
                // Another value of its type crosses.
                let a = &cards.graphs[0];
                let place = a.outputs.iter().enumerate().find_map(|(k, o)| {
                    let other = |n: &NodeId| *n != o.node && a.ty(*n) == a.ty(o.node);
                    let other = (0..o.node.0).rev().map(NodeId).find(other);
                    other.filter(|_| o.name.starts_with(CROSS)).map(|n| (k, n))
                });
                let Some((k, n)) = place else {
                    return Ok(false);
                };
                cards.graphs[0].outputs[k].node = n;
            }
            term::start(Rules::Bits);
            let how = batch(m.accumulate, Rules::Bits);
            let whole = run::eval(&g, &how.known)?;
            // What a card holds of the params and states of the graph.
            let part = |all: Vec<Sym>, card: usize, name: &str| {
                let c = &cards.graphs[card];
                let at = persistents(c).position(|(p, ..)| match p {
                    Persistent::Param(i) => c.params[i as usize].name == name,
                    Persistent::State(i) => c.states[i as usize].name == name,
                });
                let held = &cards.held[card][at.unwrap()];
                let ty = match held.of {
                    Persistent::Param(i) => &g.params[i as usize].ty,
                    Persistent::State(i) => &g.states[i as usize].ty,
                };
                let row = all.len() / ty.shape.first().copied().unwrap_or(1).max(1);
                match &held.rows {
                    Some(r) => all[r.start * row..r.end * row].to_vec(),
                    None => all,
                }
            };
            let full = |name: &str| {
                let l = g.lookup(name).unwrap();
                g.leaf_type(l).unwrap()
            };
            let is_input = |name: &str| {
                g.inputs.iter().any(|i| i.name == name) || g.scalars.iter().any(|s| s.name == name)
            };
            // Each round one more value may have crossed.
            let mut crossed: After = Vec::new();
            let mut after = [Vec::new(), Vec::new()];
            for _ in 0..12 {
                for card in 0..2 {
                    let given = |name: &str, ty: &TensorType| {
                        if name.starts_with(CROSS) {
                            let there = crossed.iter().find(|x| x.0 == name);
                            return match there {
                                Some(x) => x.1.clone(),
                                None => (0..ty.elems()).map(|_| term::junk()).collect(),
                            };
                        }
                        let all = run::given(name, &full(name), &how.known);
                        match is_input(name) {
                            true => all,
                            false => part(all, card, name),
                        }
                    };
                    after[card] = run::eval_on(&cards.graphs[card], &given)?;
                }
                let cross = after.iter().flatten().filter(|x| x.0.starts_with(CROSS));
                let cross: After = cross.cloned().collect();
                if cross == crossed {
                    break;
                }
                crossed = cross;
            }
            let mut n = 0;
            for (card, got) in after.iter().enumerate() {
                let got: After = got
                    .iter()
                    .filter(|x| !x.0.starts_with(CROSS))
                    .cloned()
                    .collect();
                let want = got.iter().map(|(name, _)| {
                    let all = value(&whole, name).clone();
                    let out = g.output(name).is_some();
                    (name.clone(), if out { all } else { part(all, card, name) })
                });
                let want = want.collect();
                how.same(&g, &want, &got)
                    .map_err(|e| format!("card {card} of {m:?}: {e}"))?;
                n += got.len();
            }
            for (p, ty, _) in persistents(&g) {
                let rows = ty.shape.first().copied().unwrap_or(1);
                let has = |i: usize| {
                    let mut held = cards.held.iter().flatten().filter(|h| h.of == p);
                    held.any(|h| h.rows.as_ref().is_none_or(|r| r.contains(&i)))
                };
                if let Some(i) = (0..rows).find(|&i| !has(i)) {
                    return Err(format!("{m:?}: no card has row {i} of {p:?}"));
                }
            }
            // Together they have every output, param and state.
            let whole_n = g.outputs.len() + persistents(&g).count();
            (n >= whole_n)
                .then_some(true)
                .ok_or(format!("{m:?} loses a value"))
        }));
    }
    rule.end();
}

/// A step reads frozen weights in bf16 as if they were rounded before it, and
/// one that also rounds what its backward pass reads computes the same
/// formulas.
// Slow: runs each program on symbols, whole steps of a model for each target.
#[test]
fn weights_in_bf16() {
    let mut rule = Rule::new("weights-in-bf16");
    // Memory comes in blocks of 64 bytes, so a step only gets smaller by
    // rounding values that are larger than that.
    // With as many heads as tokens a view that trades both keeps the shape.
    let mut rounds = 0;
    for heads in [1, 4] {
        let m = Model {
            context: 4,
            width: 8,
            heads,
            ..SMALL
        };
        let g = m.step();
        let allow = Allow {
            activations: Some(DType::BF16),
            ..Allow::default()
        };
        let base = fit_for(&g, None, allow, Target::Cpu).unwrap();
        for k in 6..8 {
            let f = match fit_for(&g, Some(base.total_bytes() * k / 8), allow, Target::Cpu) {
                Ok(f) => f,
                Err(FitError::TooBig { best, .. }) => *best,
                Err(e) => panic!("{e}"),
            };
            rounds += f.lowered.is_some() as usize;
            let g = g.clone();
            rule.checks.push(Box::new(move |plant| {
                if plant {
                    return Ok(false);
                }
                (batch(1, Rules::Real).kernels(&g, &f.program, &f.plan.layout))
                    .map_err(|e| format!("{m:?} in {k}/8: {e}"))?;
                Ok(f.lowered.is_some())
            }));
        }
    }
    assert!(rounds > 0, "no step rounds what its backward pass reads");
    let small = models(|m| m.context == 2 && m.batch == 1 && m.accumulate == 1);
    let larger = larger_models(8, |m| Model { accumulate: 1, ..m });
    for m in small.into_iter().chain(larger) {
        let g = m.step();
        let stored = store_params(&g, |_| DType::BF16);
        for t in TARGETS {
            let (g, stored) = (g.clone(), stored.clone());
            rule.checks.push(Box::new(move |plant| {
                term::start(rules(t));
                let how = batch(1, rules(t));
                let small = |name: &str| {
                    let p = stored.params.iter().find(|p| p.name == name);
                    p.is_some_and(|p| p.ty.dtype == DType::BF16)
                };
                let given = |name: &str, ty: &TensorType| {
                    let round = small(name) && !plant;
                    let ty = if round {
                        &ty.with_dtype(DType::BF16)
                    } else {
                        ty
                    };
                    run::given(name, ty, &how.known)
                };
                let mut want = run::eval_on(&g, &given)?;
                if plant && t.cuda() {
                    return Ok(false);
                }
                let p = schedule_for(&stored, t).map_err(|e| e.to_string())?;
                let got = run::run(&stored, &p, &plan_for(&p, t).layout, &how.known)?;
                want.retain(|x| got.iter().any(|y| y.0 == x.0));
                // A param that trains is rounded again where the step stores it.
                for (_, new) in want.iter_mut().filter(|x| small(&x.0) && !plant) {
                    for x in new {
                        *x = term::cast(DType::F32, DType::BF16, *x);
                    }
                }
                how.same(&g, &want, &got)
                    .map_err(|e| format!("{t:?} {m:?}: {e}"))?;
                Ok(g.params.iter().any(|p| small(&p.name)))
            }));
        }
        rule.checks.push(Box::new(move |plant| {
            if plant {
                return Ok(false);
            }
            let allow = Allow {
                activations: Some(DType::BF16),
                ..Allow::default()
            };
            let base = fit_for(&g, None, allow, Target::Cpu).map_err(|e| e.to_string())?;
            let mut acts = false;
            for k in 5..8 {
                let f = match fit_for(&g, Some(base.total_bytes() * k / 8), allow, Target::Cpu) {
                    Ok(f) => f,
                    Err(FitError::TooBig { best, .. }) => *best,
                    Err(e) => return Err(e.to_string()),
                };
                (batch(1, Rules::Real).kernels(&g, &f.program, &f.plan.layout))
                    .map_err(|e| format!("{m:?}: {e}"))?;
                acts |= f.lowered.is_some();
            }
            Ok(acts)
        }));
    }
    rule.end();
}

/// Fails unless the kernels of `after`, whose values wait in main memory,
/// leave the bits that those of `before` do, also with copies that start
/// early and land late.
fn moved(how: &How, g: &Graph, before: &Fit, after: &Fit) -> Result<(), String> {
    term::start(how.rules);
    let want = run::run(g, &before.program, &before.plan.layout, &how.known)?;
    let same = |p: &KernelProgram, layout: &Layout| {
        how.same(g, &want, &run::run(g, p, layout, &how.known)?)
    };
    same(&after.program, &after.plan.layout)?;
    let names = frugl_plan::waiting(&after.program);
    let early = prepare_waiting(&after.graph, Target::Cuda, &names, 1 << 30);
    let (p, _, plan) = early.map_err(|e| e.to_string())?;
    same(&p, &plan.layout).map_err(|e| format!("early: {e}"))
}

/// A step that computes its attention for a few rows of queries at a time is
/// the same in real numbers, under a causal mask and under a window. It leaves
/// out products with weights of exactly 0, so the bits differ only where a sum
/// is -0 or a value is not finite.
// Slow: runs each program on symbols, whole steps of a model twice.
#[test]
fn attention_in_rows() {
    let mut rule = Rule::new("attention-in-rows");
    let keep = |m: &Model| m.context >= 2 && m.accumulate == 1 && !m.clip && !m.masked;
    let small = models(keep).into_iter();
    let larger = larger_models(8, |m| Model { accumulate: 1, ..m });
    let all: Vec<Model> = small.chain(larger).collect();
    let all = all.iter().flat_map(|&m| [m, Model { window: true, ..m }]);
    for m in all {
        let g = m.step();
        for rows in [1, 2] {
            let Some((cut, _)) = rows_of(&g, |_, _| rows) else {
                continue;
            };
            let g = g.clone();
            rule.checks.push(Box::new(move |plant| {
                let mut new = cut.clone();
                if plant {
                    // A piece starts the sums of the keys again.
                    let sum = |n: &Node| matches!(n.op, Op::MatMulAdd { .. });
                    let Some(k) = new.nodes.iter().position(sum) else {
                        return Ok(false);
                    };
                    let Op::MatMulAdd { ta, tb } = new.nodes[k].op else {
                        unreachable!()
                    };
                    new.nodes[k].op = Op::MatMul { ta, tb };
                    new.nodes[k].args.truncate(2);
                }
                let how = batch(1, Rules::Real);
                term::start(Rules::Real);
                let want = made(&g, run::eval(&g, &how.known)?);
                let got = made(&new, run::eval(&new, &how.known)?);
                let wrong = |e| format!("{m:?} in rows of {rows}: {e}");
                same(&g, &how, &want, &got).map_err(wrong)?;
                Ok(true)
            }));
        }
    }
    rule.end();
}

/// A step that computes the widest values of its layers for a few rows of tokens at
/// a time gives the same bits, as each gradient goes on with the sum of the rows
/// before.
// Slow: runs each program on symbols, whole steps of a model twice.
#[test]
fn layers_in_rows() {
    let mut rule = Rule::new("layers-in-rows");
    let keep = |m: &Model| m.batch * m.context >= 2 && m.accumulate == 1 && !m.clip && !m.masked;
    let small = models(keep).into_iter();
    let larger = larger_models(8, |m| Model { accumulate: 1, ..m });
    for m in small.chain(larger) {
        let g = m.step();
        for rows in [1, 2] {
            let Some((cut, _)) = tokens_of(&g, |_, _| rows) else {
                continue;
            };
            let g = g.clone();
            rule.checks.push(Box::new(move |plant| {
                let mut new = cut.clone();
                if plant {
                    // A piece starts the sum of a gradient again.
                    let sum = |n: &Node| matches!(n.op, Op::MatMulAdd { .. });
                    let Some(k) = new.nodes.iter().position(sum) else {
                        return Ok(false);
                    };
                    let Op::MatMulAdd { ta, tb } = new.nodes[k].op else {
                        unreachable!()
                    };
                    new.nodes[k].op = Op::MatMul { ta, tb };
                    new.nodes[k].args.truncate(2);
                }
                let how = batch(1, Rules::Bits);
                term::start(Rules::Bits);
                let want = made(&g, run::eval(&g, &how.known)?);
                let got = made(&new, run::eval(&new, &how.known)?);
                let wrong = |e| format!("{m:?} in rows of {rows}: {e}");
                same(&g, &how, &want, &got).map_err(wrong)?;
                Ok(true)
            }));
        }
    }
    rule.end();
}

/// Frozen weights that wait in host memory are those that the kernels read.
// Slow: runs each program on symbols, whole steps of a model for each target.
#[test]
fn values_in_main_memory() {
    let mut rule = Rule::new("values-in-main-memory");
    // Two gathers of one table: by two inputs, in one op, by a part of an
    // input, and after something that reads all of it.
    for (kind, k) in (0..4).flat_map(|kind| [1, 3].map(|k| (kind, k))) {
        let mut b = B::default();
        let ty = TensorType::new(DType::BF16, [9, 32]);
        let w = b.g.add_param("w", ty, Init::Zeros);
        let w = b.op(Op::Param(w), &[]);
        let w = b.cast(w, DType::F32);
        let [i, j] = ["i", "j"].map(|name| b.input(name, DType::I32, &[k + 1]));
        let part = |b: &mut B, i: NodeId, at: usize| {
            let (start, end) = (vec![at], vec![at + k]);
            b.op(Op::Slice { start, end }, &[i])
        };
        let gather = |b: &mut B, i: NodeId| b.op(Op::Gather { axis: 0 }, &[w, i]);
        match kind {
            0 => {
                let ys = [i, j].map(|i| gather(&mut b, i));
                ys.into_iter().for_each(|y| b.out(y));
            }
            1 => {
                let ys = [i, j].map(|i| gather(&mut b, i));
                let y = b.op(Op::Binary(BinaryOp::Sub), &ys);
                b.out(y);
            }
            2 => {
                let i = part(&mut b, i, 1);
                let y = gather(&mut b, i);
                b.out(y);
            }
            _ => {
                let y = b.op(Op::Unary(UnaryOp::Neg), &[w]);
                b.out(y);
                let y = gather(&mut b, i);
                b.out(y);
            }
        }
        let g = b.g;
        rule.checks.push(Box::new(move |plant| {
            let f = fit_for(&g, None, Allow::default(), Target::Cuda);
            let before = f.map_err(|e| e.to_string())?;
            let Some(f) = before.all_waiting().map_err(|e| e.to_string())? else {
                return Ok(false);
            };
            if plant {
                return Ok(false);
            }
            for seed in 0..3 {
                let mut how = How::new(Rules::Bits);
                for (at, i) in g.inputs.iter().enumerate() {
                    let pick = |k| (term::mix(seed * 2 + at as u64, k) % 9) as f64;
                    let v = (0..i.ty.elems() as u64).map(pick).collect();
                    how.known.push((i.name.clone(), v));
                }
                moved(&how, &g, &before, &f).map_err(|e| format!("{e}\n{}", text::print(&g)))?;
            }
            Ok(true)
        }));
    }
    let all = models(|m| m.lora && m.accumulate == 1 && !m.clip);
    // The copies are of whole blocks of 32 values, so of one layer and of the
    // rows of the tokens only in a wider model.
    let few = |m: &&Model| m.batch * m.context <= 2 && m.heads == 1 && !m.masked;
    let wide = all.iter().filter(few).map(|m| Model { width: 32, ..*m });
    let larger = larger_models(8, |m| Model {
        lora: true,
        accumulate: 1,
        ..m
    });
    let all: Vec<Model> = all.iter().copied().chain(wide).chain(larger).collect();
    for m in all {
        let g = m.step_with(Weights::Bf16);
        rule.checks.push(Box::new(move |plant| {
            let f = fit_for(&g, None, Allow::default(), Target::Cuda);
            let before = f.map_err(|e| e.to_string())?;
            let Some(mut f) = before.all_waiting().map_err(|e| e.to_string())? else {
                return Ok(false);
            };
            if plant {
                // The copy of another layer.
                let fetch =
                    f.program
                        .kernels
                        .iter_mut()
                        .find_map(|k| match &mut Arc::make_mut(k).body {
                            KernelBody::Fetch(f) if f.first > 0 => Some(f),
                            _ => None,
                        });
                let Some(fetch) = fetch else {
                    return Ok(false);
                };
                fetch.first = 0;
            }
            // The tokens are known: a copy takes the rows that they pick.
            for seed in 0..3 {
                let mut how = batch(1, Rules::Bits);
                for i in g.inputs.iter().filter(|i| i.ty.dtype == DType::I32) {
                    let pick = |k| (term::mix(seed, k) % 3) as f64;
                    let v = (0..i.ty.elems() as u64).map(pick).collect();
                    how.known.push((i.name.clone(), v));
                }
                moved(&how, &g, &before, &f).map_err(|e| format!("{m:?}: {e}"))?;
            }
            Ok(true)
        }));
    }
    rule.end();
}

/// Statements of a layer whose state in a cache is no list of keys: scans,
/// the tokens before and a table that starts with another place. A scan keeps
/// all of its state or nothing after each token, since a reading of real
/// numbers does not know that `exp(a + b)` is `exp(a) * exp(b)`.
const RECURRENT: [&str; 5] = [
    "x = x + decay_mul(h, h, h, where(h[:, :, 0] > 0.0, 0.0, -1.0 / 0.0));",
    "x = x + decay_solve(h, h, h, where(h[:, :, 0] > 0.0, 0.0, -1.0 / 0.0));",
    "x = x + shift(h, 1, axis = 1);",
    "x = x + shift(h, 1, axis = 1) + tanh(shift(h, 2, axis = 1));",
    "x = x + m.at[:, 1:T + 1].T;",
];

/// Models that write text with each of [`RECURRENT`].
fn recurrent() -> Vec<Model> {
    let sizes = (3..=4).flat_map(|context| [1, 2].map(|heads| (context, heads)));
    let all = sizes.flat_map(|(context, heads)| {
        RECURRENT.map(|more| Model {
            context,
            heads,
            more,
            ..SMALL
        })
    });
    all.collect()
}

/// The models that write text: up to 4 tokens, with and without a window.
fn writers() -> Vec<Model> {
    let mut all = models(|m| m.accumulate == 1 && !m.clip && !m.masked && !m.lora && m.context > 1);
    let window = |m: &Model| Model { window: true, ..*m };
    all.extend(all.clone().iter().filter(|m| m.context > 2).map(window));
    all
}

/// `n` random models that write text and are larger than [`writers`].
fn larger_writers(n: u64) -> impl Iterator<Item = Model> {
    larger_models(n, |m| Model {
        batch: 1,
        window: m.masked,
        masked: false,
        lora: false,
        accumulate: 1,
        clip: false,
        ..m
    })
}

/// Fails unless the numbers of `want` and `got` are close for one random
/// value of each leaf.
fn close(want: &[Sym], got: &[Sym]) -> Result<(), String> {
    let vals = term::numbers(&|name, i| {
        let h = name.bytes().fold(i as u64, |h, b| term::mix(h, b as u64));
        if name == "idx" {
            (h % 3) as f32
        } else {
            (h % 2000) as f32 / 1000.0 - 1.0
        }
    });
    for (a, b) in want.iter().zip(got) {
        let [a, b] = [a, b].map(|s| vals[s.0 as usize]);
        if (a - b).abs() > 1e-4 || a.is_nan() || b.is_nan() {
            return Err(format!("{b} and not {a}"));
        }
    }
    Ok(())
}

/// Every way to read tokens into the cache gives the logits of the forward
/// pass, with a prefill of `chunk` tokens, whatever the tokens are.
// Slow: runs each program on symbols, whole steps of a model for each target.
#[test]
fn kv_cache() {
    let mut rule = Rule::new("kv-cache");
    // In a longer context a window needs a cache of the last positions only.
    let long = Model {
        context: 72,
        window: true,
        ..SMALL
    };
    let all = writers().into_iter().chain(recurrent());
    for m in all.chain([long]).chain(larger_writers(8)) {
        let (g, logits) = m.forward();
        for chunk in 1..=m.context.min(4) {
            let kv = Kv::new(&g, logits, chunk, DType::F32);
            let kv = kv.unwrap_or_else(|e| panic!("{m:?}: {e}"));
            let g = g.clone();
            rule.checks.push(Box::new(move |plant| {
                // The mask multiplies the tokens to come by 0, which takes
                // finite ones.
                let real = m.context > 9 || m.more.contains("decay");
                let rules = if real { Rules::Real } else { Rules::Finite };
                term::start(rules);
                let how = batch(1, rules);
                let want = run::eval(&g, &how.known)?;
                let want = value(&want, "logits");
                let width = want.len() / (m.batch * m.context);
                // The first `n` tokens by the prefill, the others by steps.
                for n in (0..=m.context).filter(|n| m.context < 9 || n % 36 == 0) {
                    let mut state: After = (kv.step.states.iter())
                        .map(|s| (s.name.clone(), vec![Sym::ZERO; s.ty.elems()]))
                        .collect();
                    let recurrent = kv.prefill.lookup("from").map(|_| m.context);
                    let reads = Kv::reads(kv.chunk, None, recurrent, 0, n).into_iter();
                    let steps = (n..m.context).map(|p| (1, p, p));
                    let by = |wide| {
                        if wide == kv.chunk {
                            &kv.prefill
                        } else {
                            &kv.step
                        }
                    };
                    let calls = reads
                        .map(|r| (by(r.0), r))
                        .chain(steps.map(|r| (&kv.step, r)));
                    for (call, (wide, start, pos)) in calls {
                        let given = |name: &str, ty: &TensorType| match name {
                            // What follows the last token is junk.
                            "idx" => (start..start + wide)
                                .map(|p| {
                                    if p <= pos {
                                        leaf("idx", p)
                                    } else {
                                        term::konst(0.0)
                                    }
                                })
                                .collect(),
                            "pos" => vec![term::konst(pos as f64)],
                            "from" => vec![term::konst(start as f64)],
                            _ => match state.iter().find(|s| s.0 == name) {
                                Some(s) => s.1.clone(),
                                None => run::given(name, ty, &[]),
                            },
                        };
                        let after = run::eval_on(call, &given)?;
                        let got = after[0].1.clone();
                        let at = if plant { 0 } else { pos };
                        let want = want[at * width..][..width].to_vec();
                        let one = |v| vec![("logits".to_string(), v)];
                        // The slot of a position is a rounded quotient, which
                        // the laws of real numbers do not give.
                        let same = match m.context > 9 {
                            true => close(&want, &got),
                            false => how.same(&g, &one(want), &one(got)),
                        };
                        same.map_err(|e| format!("{m:?}, prefill {chunk}, {n}, {pos}: {e}"))?;
                        for s in &mut state {
                            s.1 = value(&after, &s.0).clone();
                        }
                    }
                }
                Ok(m.context > 1)
            }));
        }
    }
    rule.end();
}

/// Each of several rows does what a graph of one row does with the same
/// tokens, position and cache, whatever these are.
// Slow: runs each program on symbols, whole steps of a model for each target.
#[test]
fn rows_of_several_prompts() {
    let mut rule = Rule::new("rows-of-several-prompts");
    // The state of a scan or a shift takes one row.
    let table = recurrent().into_iter().filter(|m| m.more.contains("m.at"));
    let all = writers().into_iter().chain(table).chain(larger_writers(4));
    for m in all.filter(|m| m.batch == 1) {
        let (g, logits) = m.forward();
        for (prompts, each) in [(1, 1), (2, 1), (3, 1), (1, 2), (2, 2)] {
            let kv = Kv::new(&g, logits, 2, DType::F32).unwrap();
            let rows = kv.rows(Replies { prompts, each }).unwrap();
            let all = m.context.pow(prompts as u32);
            for (one, many, step) in [
                (kv.step, rows.step, true),
                (kv.prefill, rows.prefill, false),
            ] {
                let replies = if step { 1 } else { each };
                let n = if step { prompts * each } else { prompts };
                rule.checks.push(Box::new(move |plant| {
                    for at in 0..all {
                        // Every choice of a position for each prompt.
                        let pos = |r: usize| at / m.context.pow((r % prompts) as u32) % m.context;
                        let last = (0..n).map(pos).max().unwrap();
                        term::start(Rules::Bits);
                        let how = batch(1, Rules::Bits);
                        let row = |r: usize| {
                            let given = |name: &str, ty: &TensorType| {
                                let k = ty.elems();
                                match name {
                                    "pos" => vec![term::konst(pos(r) as f64)],
                                    "idx" => (0..k).map(|i| leaf("idx", r * k + i)).collect(),
                                    _ if kv_state(&one, name) => {
                                        let x =
                                            |i| cast(DType::F32, ty.dtype, leaf(name, r * k + i));
                                        (0..k).map(x).collect()
                                    }
                                    _ => run::given(name, ty, &[]),
                                }
                            };
                            run::eval_on(&one, &given)
                        };
                        let alone: Vec<After> = (0..n).map(row).collect::<Result<_, _>>()?;
                        let given = |name: &str, ty: &TensorType| match name {
                            "pos" => (0..n).map(|r| term::konst(pos(r) as f64)).collect(),
                            "last" => vec![term::konst(last as f64)],
                            _ if kv_state(&many, name) => {
                                // The replies to a prompt start with one cache.
                                let k = ty.elems() / (n * replies);
                                let x = |i| leaf(name, i / (k * replies) * k + i % k);
                                (0..ty.elems()).map(x).collect()
                            }
                            _ => run::given(name, ty, &[]),
                        };
                        let got = run::eval_on(&many, &given)?;
                        for (name, got) in &got {
                            let copies = if kv_state(&many, name) { replies } else { 1 };
                            let first = |r: usize| if plant { 0 } else { r };
                            let want = (0..n).flat_map(|r| {
                                let one = value(&alone[first(r)], name);
                                (0..copies).flat_map(move |_| one.clone())
                            });
                            let want = vec![(name.clone(), want.collect::<Vec<_>>())];
                            // A param is there once.
                            if persistents(&many).any(|(p, ..)| match p {
                                Persistent::Param(i) => many.params[i as usize].name == *name,
                                Persistent::State(_) => false,
                            }) {
                                continue;
                            }
                            (how.same(&one, &want, &vec![(name.clone(), got.clone())]))
                                .map_err(|e| format!("{m:?} on {prompts} x {each}, {at}: {e}"))?;
                        }
                    }
                    Ok(n * replies > 1)
                }));
            }
        }
    }
    rule.end();
}

/// Small kernels next to each other, that read what the one before stores in
/// another order or reduce several rows, reads of parts of an iota, and
/// random programs.
fn small() -> Vec<Graph> {
    let mut all = Vec::new();
    for s in shapes(2) {
        let mut b = B::default();
        let x = b.param("x", &s);
        let y = b.op(Op::Unary(UnaryOp::Exp), &[x]);
        b.out(y);
        let v = b.op(Op::Permute(vec![1, 0]), &[y]);
        let y = b.op(Op::Unary(UnaryOp::Neg), &[v]);
        b.out(y);
        all.push(b.g);
        let mut b = B::default();
        for name in ["x", "z"] {
            let x = b.param(name, &s);
            let y = b.op(Op::Softmax, &[x]);
            b.out(y);
        }
        all.push(b.g);
        for axis in 0..2 {
            for read in 0..6 {
                let mut b = B::default();
                let ty = TensorType::new(DType::I32, s.clone());
                let i = b.push(Op::Iota { axis }, &[], Some(ty));
                let v = match read {
                    0 => b.to(Op::Reshape, &[i], &[s[0] * s[1]]),
                    1 => b.op(Op::Permute(vec![1, 0]), &[i]),
                    k => {
                        // All but the first along an axis, or only that.
                        let (mut start, mut end) = (vec![0; 2], s.clone());
                        match k {
                            2 | 3 => start[k - 2] = (s[k - 2] - 1).min(1),
                            _ => end[k - 4] = 1,
                        }
                        b.op(Op::Slice { start, end }, &[i])
                    }
                };
                let x = b.input("x", DType::F32, &b.shape(v));
                let f = b.cast(v, DType::F32);
                let y = b.op(Op::Binary(BinaryOp::Mul), &[x, f]);
                b.out(y);
                let w = b.param("w", &[3, 2]);
                let y = b.op(Op::Gather { axis: 0 }, &[w, v]);
                b.out(y);
                all.push(b.g);
            }
        }
    }
    let random = (0..200).map(|seed| program::generate(seed).graph);
    all.extend(random.filter(|g| {
        // Metal has no conv.
        let conv = |n: &Node| n.op.name().starts_with("conv2d");
        g.nodes.iter().map(|n| n.ty.elems()).sum::<usize>() <= 3000 && !g.nodes.iter().any(conv)
    }));
    all
}

/// A GPU runs several kernels as one, in another order and with the iotas
/// folded into what reads them.
fn on_a_gpu(rule: &mut Rule, acts: fn(&KernelProgram, &KernelProgram) -> bool) {
    let mut check = |g: Graph, how: fn(Rules) -> How| {
        for t in [Target::Gpu, Target::Cuda] {
            let g = g.clone();
            rule.checks.push(Box::new(move |plant| {
                let (p, _, plan) = prepare(&g, t).map_err(|e| e.to_string())?;
                let Some(mut new) = joined(&p, &plan.layout, t) else {
                    return Ok(false);
                };
                if plant && !(acts(&p, &new) && other_place(&mut new)) {
                    return Ok(false);
                }
                (how(rules(t)).kernels(&g, &new, &plan.layout))
                    .map_err(|e| format!("{t:?}: {e}\n{}", text::print(&g)))?;
                Ok(plant || acts(&p, &new))
            }));
        }
    };
    let all = models(|m| m.batch == 1 && m.context < 3);
    for m in all.into_iter().chain(noisy()) {
        check(m.step(), |rules| batch(1, rules));
    }
    for g in small() {
        check(g, |rules| How {
            ints: 2,
            ..How::new(rules)
        });
    }
    for m in writers() {
        let (g, logits) = m.forward();
        let kv = Kv::new(&g, logits, 2, DType::F32).unwrap();
        for g in [kv.step, kv.prefill] {
            check(g, |rules| How {
                known: vec![("pos".into(), vec![1.0])],
                // A limit leaves out keys that a mask multiplies by 0.
                ..batch(
                    1,
                    if rules == Rules::Bits {
                        Rules::Finite
                    } else {
                        rules
                    },
                )
            });
        }
    }
}

// Slow: runs each program on symbols, whole steps of a model for each target.
#[test]
fn kernels_in_one_launch() {
    let mut rule = Rule::new("kernels-in-one-launch");
    on_a_gpu(&mut rule, |p, new| new.kernels.len() < p.kernels.len());
    rule.end();
}

// Slow: runs each program on symbols, whole steps of a model for each target.
#[test]
fn iota_in_its_readers() {
    let mut rule = Rule::new("iota-in-its-readers");
    on_a_gpu(&mut rule, |p, new| {
        let n = |p: &KernelProgram| {
            (p.kernels.iter())
                .filter(|k| Iota::of(p, k).is_some())
                .count()
        };
        n(new) < n(p)
    });
    rule.end();
}

/// The attention of a prompt that is read into a cache in f16 is one kernel.
// Slow: runs each program on symbols, whole steps of a model for each target.
#[test]
fn attention_in_one_kernel() {
    let mut rule = Rule::new("attention-in-one-kernel");
    let all = writers()
        .into_iter()
        .filter(|m| m.context == 2 && m.batch == 1);
    // Products with a scale and scores of two parts.
    let more = [
        ["(q * 0.5) @ k.T", "p @ k"],
        ["q @ k.T + k @ k.T", "p @ k"],
        ["(q * 0.5) @ k.T + k @ k.T", "p @ k"],
    ];
    let more = more.map(|attention| Model {
        context: 2,
        // The last layer computes one row only.
        layers: 2,
        attention,
        ..SMALL
    });
    // Two masks.
    let sparse = Model {
        context: 2,
        heads: 2,
        layers: 2,
        sparse: true,
        ..SMALL
    };
    let all = all.chain(more).chain([sparse]);
    for (m, context) in all.flat_map(|m| [(m, 9), (m, 10)]) {
        // The kernel reads eight values of a head at a time.
        let width = 8 * m.heads;
        let m = Model {
            context,
            width,
            ..m
        };
        let (g, logits) = m.forward();
        let kv = Kv::new(&g, logits, context, DType::F16).unwrap();
        for rows in [None, Some(2)].into_iter().take(3 - m.heads) {
            let (kv, n) = match rows {
                Some(n) => (kv.rows(n).unwrap(), n),
                None => (kv.clone(), 1),
            };
            for pos in [0, context / 2, context - 1] {
                let g = kv.prefill.clone();
                rule.checks.push(Box::new(move |plant| {
                    let mut p = schedule_for(&g, Target::Cuda).map_err(|e| e.to_string())?;
                    update_in_place(&mut p);
                    let acts = fuse_attention(&mut p);
                    let two = p
                        .kernels
                        .iter()
                        .any(|k| matches!(&k.body, KernelBody::Attention(a) if a.masks.len() == 2));
                    if m.sparse != two {
                        return Err(format!("{m:?} has not the masks it should have"));
                    }
                    if plant {
                        let scale =
                            p.kernels
                                .iter_mut()
                                .find_map(|k| match &mut Arc::make_mut(k).body {
                                    KernelBody::Attention(a) => Some(&mut a.scale),
                                    _ => None,
                                });
                        let Some(scale) = scale else { return Ok(false) };
                        *scale *= 2.0;
                    }
                    let mut how = batch(1, Rules::Real);
                    // The other row is one token behind.
                    let at = (0..n).map(|r| pos.max(1) as f64 - r as f64).collect();
                    how.known.push(("pos".into(), at));
                    if rows.is_some() {
                        how.known.push(("last".into(), vec![pos.max(1) as f64]));
                    }
                    (how.kernels(&g, &p, &plan_for(&p, Target::Cuda).layout))
                        .map_err(|e| format!("{m:?} at {pos}: {e}"))?;
                    Ok(acts)
                }));
            }
        }
    }
    rule.end();
}

/// An attention that learns with a mask of its own runs by tiles and passes
/// the ones that the mask empties. Its scale is a power of two, by which a GEMM
/// multiplies.
// Slow: runs an attention of 128 tokens on symbols, each pair of them.
#[test]
fn masked_attention_by_tiles() {
    let mut rule = Rule::new("masked-attention-by-tiles");
    let (t, target) = (2 * SIDE, Target::CudaF16 { least: 0 });
    let src = format!(
        "model M {{
           param q: f32[{t}, 16] = normal(0.5); param k: f32[{t}, 16] = normal(0.5);
           param v: f32[{t}, 16] = normal(0.5);
         }}
         fn forward(m: M, seq: i32[{t}], id: i32[{t}]) -> f32 {{
           let see = where(seq.reshape({t}, 1) == seq.reshape(1, {t}), 1.0, 0.0);
           let see = where(id.reshape({t}, 1) == id.reshape(1, {t}), 0.0, see) > 0.0;
           let q = (m.q + 1.0).reshape({t}, 2, 8).permute(1, 0, 2);
           let k = (m.k + 1.0).reshape({t}, 2, 8).permute(1, 0, 2);
           let v = (m.v + 1.0).reshape({t}, 2, 8).permute(1, 0, 2);
           let o = softmax(where(see, q @ k.T * 0.25, -1e39), -1) @ v;
           return sum(o * o * o);
         }}
         optimizer Sgd(lr: f32) {{ step(p, g, t) {{ p = p - lr * g; }} }}
         train t {{
           model M;
           data train = columns(\"train.safetensors\");
           batch seq: i32[{t}], id: i32[{t}];
           loss forward(model, batch.seq, batch.id);
           optimizer Sgd(lr = 1e-2);
           steps 4;
         }}",
    );
    let m = frugl_front::compile(&src)
        .unwrap_or_else(|e| panic!("{}", frugl_front::render_all(&e, "", &src)));
    let (update, o) = (m.step.as_ref(), step_options(m.train.as_ref().unwrap()));
    let g = frugl_train::build_step(&m.graph, "loss", update.unwrap(), &o, Weights::F32);
    let g = g.unwrap();
    let mut how = How::new(Rules::Real);
    // The sequence of each tile.
    let seq = (0..t).map(|i| (i / SIDE) as f64).collect();
    how.known.push(("batch.seq".into(), seq));
    let id = (0..t).map(|i| (i * i % 11) as f64).collect();
    how.known.push(("batch.id".into(), id));
    let masked = |k: &Arc<frugl_sched::Kernel>| matches!(k.body, KernelBody::Masked(_));
    let acts = move |_: &Graph, p: &KernelProgram| p.kernels.iter().any(masked);
    rule.kernels(&g, target, how, acts, |p| {
        let mut all = p.kernels.iter_mut();
        let found = all.find_map(|k| match &mut Arc::make_mut(k).body {
            KernelBody::Masked(a) if a.part == Part::Keys => Some(a),
            _ => None,
        });
        found.map(|a| a.scale *= 2.0).is_some()
    });
    rule.end();
}

/// Whether `name` is a state of `g`.
fn kv_state(g: &Graph, name: &str) -> bool {
    g.states.iter().any(|s| s.name == name)
}
