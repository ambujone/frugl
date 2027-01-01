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

/// A grouped convolution and the same split by hand give the same values
/// and the same gradients of the images, the filters and the bias.
#[test]
fn groups_match_a_split_convolution() {
    let grouped = "\
fn f(x: f32[2,4,5,4], w: f32[6,2,3,2], b: f32[6], g: f32[2,6,5,5]) -> f32 {
  let y = conv2d(x, w, b, padding = 1, groups = 2);
  return sum(y * g);
}";
    let split = "\
fn f(x: f32[2,4,5,4], w: f32[6,2,3,2], b: f32[6], g: f32[2,6,5,5]) -> f32 {
  let y = concat(conv2d(x[:, :2], w[:3], padding = 1), conv2d(x[:, 2:], w[3:], padding = 1), axis = 1);
  let y = y + b.reshape(6, 1, 1);
  return sum(y * g);
}";
    let run = |src: &str| {
        let mut graph = frugl_front::compile_fn(src, "f").unwrap().graph;
        let mut env = Env::<f64>::new(&graph, 0);
        let fill = |n: usize, s: f64| {
            (0..n)
                .map(|i| ((i as f64 + 1.0) * s).sin())
                .collect::<Vec<_>>()
        };
        for (name, shape) in [
            ("x", vec![2, 4, 5, 4]),
            ("w", vec![6, 2, 3, 2]),
            ("b", vec![6]),
            ("g", vec![2, 6, 5, 5]),
        ] {
            let n: usize = shape.iter().product();
            env.set(&graph, name, Tensor::from_f64(shape, &fill(n, 0.17)))
                .unwrap();
        }
        let loss = graph.outputs[0].node;
        let product = graph.node(loss).args[0];
        let y = graph.node(product).args[0];
        let grads = grad(&mut graph, loss, &[0, 1, 2].map(Leaf::Input)).unwrap();
        let vals = eval_nodes(&graph, &env).unwrap();
        let mut out = vec![vals[y.index()].to_f64()];
        out.extend(grads.into_iter().map(|d| vals[d.unwrap().index()].to_f64()));
        out
    };
    assert_eq!(run(grouped), run(split));
}
