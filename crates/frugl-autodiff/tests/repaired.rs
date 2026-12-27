//! The line that `frugl check` writes for a call of PyTorch has the gradient
//! of that call, also where `exp` is infinite and at 0.

use frugl_autodiff::grad;
use frugl_front::compile;
use frugl_interp::{Env, Tensor, eval_nodes};
use frugl_ir::Leaf;

const X: [f32; 6] = [-100.0, -89.0, -1.0, 0.0, 1.0, 100.0];

/// The gradient of the sum of `F.name(x)` by `x`, as repaired.
fn slope(name: &str) -> Vec<f64> {
    let src = |line: &str| {
        format!(
            "model M {{ param x: f32[6] = zeros; }}\n\
             fn f(m: M, idx: i32[1, 1]) -> f32 {{\n  let x = m.x;\n  {line}\n  \
             return sum(y);\n}}\n\
             train t {{\n  model M;\n  data d = tokens(\"d\", 1, 1);\n  \
             loss f(model, batch.idx);\n  optimizer AdamW(lr = 1e-3);\n}}\n"
        )
    };
    let call = src(&format!("let y = F.{name}(x);"));
    let line = compile(&call).unwrap_err()[0].repaired(&call).unwrap();
    let mut g = compile(&src(&line)).unwrap().graph;
    let loss = g.output("loss").unwrap();
    let dx = grad(&mut g, loss, &[Leaf::Param(0)]).unwrap()[0].unwrap();
    let mut env = Env::<f32>::new(&g, 0);
    env.set(&g, "x", Tensor::new(vec![6], X.to_vec())).unwrap();
    for t in ["idx", "tgt"] {
        env.set(&g, t, Tensor::from_f64(vec![1, 1], &[0.0]))
            .unwrap();
    }
    eval_nodes(&g, &env).unwrap()[dx.index()].to_f64()
}

#[test]
fn a_repaired_call_has_the_gradient_of_the_call() {
    // From PyTorch in f32.
    let sigmoid = [0.0, 0.0, 0.196_611_9, 0.25, 0.196_611_9, 0.0];
    let silu = [0.0, 0.0, 0.072_329_5, 0.5, 0.927_670_5, 1.0];
    let elu = [0.0, 0.0, 0.367_879_4, 1.0, 1.0, 1.0];
    let softplus = [0.0, 0.0, 0.268_941_4, 0.5, 0.731_058_6, 1.0];
    for (name, want) in [
        ("sigmoid", sigmoid),
        ("silu", silu),
        ("swish", silu),
        ("elu", elu),
        ("softplus", softplus),
    ] {
        let got = slope(name);
        let near = (got.iter().zip(want)).all(|(g, w): (&f64, f64)| (g - w).abs() < 1e-6);
        assert!(near, "{name}: {got:?}, not {want:?}");
    }
}
