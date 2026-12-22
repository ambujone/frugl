//! `conv2d` and its gradients against PyTorch, on the random sizes that
//! conv2d_reference.py wrote to conv2d.txt.

use frugl_autodiff::grad;
use frugl_interp::{Env, Tensor, eval_nodes};
use frugl_ir::Leaf;

#[test]
fn matches_pytorch() {
    let mut lines = include_str!("conv2d.txt").lines().map(|l| {
        let numbers = l.split(' ').map(|v| v.parse::<f64>().unwrap());
        numbers.collect::<Vec<_>>()
    });
    let mut cases = 0;
    while let Some(sizes) = lines.next() {
        let sizes: Vec<usize> = sizes.iter().map(|&v| v as usize).collect();
        let [n, c, h, w, o, kh, kw, stride, pad] = sizes[..] else {
            panic!("a case starts with 9 sizes, got {sizes:?}")
        };
        let (oh, ow) = (
            (h + 2 * pad - kh) / stride + 1,
            (w + 2 * pad - kw) / stride + 1,
        );
        let src = format!(
            "fn f(x: f32[{n},{c},{h},{w}], w: f32[{o},{c},{kh},{kw}], b: f32[{o}], \
             g: f32[{n},{o},{oh},{ow}]) -> f32 {{\n\
               let y = conv2d(x, w, b, stride = {stride}, padding = {pad});\n\
               return sum(y * g);\n}}"
        );
        let mut graph = frugl_front::compile_fn(&src, "f").unwrap().graph;
        let mut env = Env::<f64>::new(&graph, 0);
        for i in 0..4 {
            let (name, shape) = (graph.inputs[i].name.clone(), &graph.inputs[i].ty.shape);
            let t = Tensor::from_f64(shape.clone(), &lines.next().unwrap());
            env.set(&graph, &name, t).unwrap();
        }
        // The loss multiplies the result of `conv2d`, its first argument.
        let loss = graph.outputs[0].node;
        let product = graph.node(loss).args[0];
        let y = graph.node(product).args[0];
        let grads = grad(&mut graph, loss, &[0, 1, 2].map(Leaf::Input)).unwrap();
        let vals = eval_nodes(&graph, &env).unwrap();
        let got = [y].into_iter().chain(grads.into_iter().map(|d| d.unwrap()));
        for (what, node) in ["y", "dx", "dw", "db"].into_iter().zip(got) {
            let want = lines.next().unwrap();
            assert_eq!(vals[node.index()].to_f64(), want, "{what} of {src}");
        }
        cases += 1;
    }
    assert_eq!(cases, 16);
}
