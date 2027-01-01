//! Gradients of `max_pool2d` and `avg_pool2d` against central differences.

use frugl_autodiff::grad;
use frugl_interp::gradcheck::{self, Tolerance};
use frugl_interp::{Env, Tensor};
use frugl_ir::Leaf;

fn check(name: &str, body: &str) {
    let src = format!("fn f(x: f32[2, 2, 5, 6]) -> f32 {{\n  return sum({body});\n}}");
    let mut g = frugl_front::compile_fn(&src, "f")
        .unwrap_or_else(|e| panic!("{name}: {}", frugl_front::render_all(&e, "t.frugl", &src)))
        .graph;
    let y = g.outputs[0].node;
    let grads = grad(&mut g, y, &[Leaf::Input(0)]).unwrap();
    let d = grads[0].unwrap_or_else(|| panic!("{name}: no gradient"));
    let mut env = Env::<f64>::new(&g, 1);
    let vals: Vec<f64> = (0..2 * 2 * 5 * 6).map(|i| i as f64 * 0.07 - 1.3).collect();
    env.set(&g, "x", Tensor::from_f64([2, 2, 5, 6], &vals))
        .unwrap();
    let one = Tensor::from_f64([], &[1.0]);
    let analytic = frugl_interp::eval_nodes(&g, &env).unwrap()[d.index()].to_f64();
    let r = gradcheck::check(
        &g,
        &env,
        y,
        &one,
        Leaf::Input(0),
        &analytic,
        None,
        Tolerance::default(),
    )
    .unwrap();
    assert!(r.passed, "{name}: {r:?}");
}

#[test]
fn max_pool_gradients_match_central_differences() {
    check("max_pool2d", "max_pool2d(x, 2)");
    check(
        "max_pool2d stride",
        "max_pool2d(x, 3, stride = 2, padding = 1)",
    );
}

#[test]
fn avg_pool_gradients_match_central_differences() {
    check("avg_pool2d", "avg_pool2d(x, 2)");
    check(
        "avg_pool2d pad",
        "avg_pool2d(x, 3, stride = 1, padding = 1)",
    );
}
