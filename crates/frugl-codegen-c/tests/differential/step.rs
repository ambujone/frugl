//! The training step of a random program.

use crate::program::Program;
use crate::run::Failure;
use crate::support::Rng;
use frugl_autodiff::{Optimizer, StepOptions, Template, build_step, build_template_step_with};
use frugl_ir::{DType, Graph, Op, text};
use std::sync::OnceLock;

/// The step of a program with an optimizer that `rng` picks: SGD, AdamW or
/// one with frozen params, clipped gradients and gradients of two batches.
pub fn train(p: &Program, rng: &mut Rng, how: &mut String) -> Result<Graph, Failure> {
    const SGD: &str = "param p: f32[] = zeros\ninput g: f32[]\nscalar lr\n\
        %p = param(p) : f32[]\n%g = input(g) : f32[]\n%lr = scalar(lr) : f32[]\n\
        %d = mul(%lr, %g) : f32[]\n%q = sub(%p, %d) : f32[]\nupdate p = %q\n";
    static TEMPLATES: OnceLock<[Graph; 2]> = OnceLock::new();
    let bad = |e: frugl_autodiff::AdError| Failure {
        kind: "autodiff",
        detail: e.to_string(),
    };
    // Only a param that no update writes may be stored in bf16 or f16.
    let mut frozen: Vec<String> = (p.graph.params.iter())
        .filter(|q| matches!(q.ty.dtype, DType::BF16 | DType::F16))
        .map(|q| q.name.clone())
        .collect();
    let choice = match (p.exact, frozen.is_empty()) {
        (true, _) => 0,
        (_, true) => rng.pick(4),
        (_, false) => rng.pick(2),
    };
    let step = match choice {
        2 | 3 => {
            let optimizer = [Optimizer::Sgd, Optimizer::adamw()][choice - 2];
            *how += &format!("{optimizer:?}, ");
            build_step(&p.graph, "loss", optimizer)
        }
        k => {
            let templates = TEMPLATES.get_or_init(|| {
                let src = include_str!("../../../../examples/tiny/tiny.frugl");
                let adamw = frugl_front::compile(src).unwrap().step.unwrap().graph;
                [text::parse(SGD).unwrap(), adamw]
            });
            if rng.one_in(3) {
                frozen.extend(p.graph.params.first().map(|q| q.name.clone()));
            }
            let mut o = StepOptions {
                frozen,
                clip_grad_norm: (!p.exact && rng.one_in(2)).then_some(0.5),
                accumulate: 1 + rng.pick(2) as u64,
                rest: rng.one_in(3),
                ..StepOptions::default()
            };
            let template = Template::Each(&templates[k]);
            let build =
                |o: &StepOptions| build_template_step_with(&p.graph, "loss", template, &[], o);
            let mut step = build(&o);
            // `accumulate` refuses a loss that divides by most numbers of the
            // batch. Such a program trains on one batch.
            if matches!(&step, Err(e) if e.to_string().contains("with `accumulate`, ")) {
                o.accumulate = 1;
                step = build(&o);
            }
            *how += &format!("{} with {o:?}, ", ["SGD", "AdamW"][k]);
            step
        }
    };
    let mut g = step.map_err(bad)?.graph;
    // A gradient that is wrong shows here before Adam scales it away.
    if choice == 2 {
        for u in g.updates.clone() {
            if let Op::Param(_) = g
                .node(g.node(u.value).args.first().copied().unwrap_or(u.value))
                .op
            {
                let name = format!("new{}", g.outputs.len());
                g.add_output(&name, u.value);
            }
        }
    }
    Ok(g)
}
