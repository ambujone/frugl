//! A seeded generator of programs that take several sums and maxima of one
//! matrix product or of an input, the kernels that the C backend computes in
//! chunks, in lanes, side by side and on threads.

use crate::program::{Feed, Program, STEPS};
use crate::support::Rng;
use frugl_ir::text;

fn ty(shape: &[usize]) -> String {
    let dims: Vec<String> = shape.iter().map(|d| d.to_string()).collect();
    format!("f32[{}]", dims.join(","))
}

/// A product with a long or a short last axis and a few sums and maxima of
/// it, of values that fuse with it or of an input of its shape, over
/// different axes. Also returns
/// what the program computes in a few words.
pub fn generate(seed: u64) -> (Program, String) {
    let mut rng = Rng::seeded(seed);
    let shape = loop {
        let mut s = Vec::new();
        for _ in 0..rng.pick(3) {
            s.push(rng.of(&[1, 2, 3, 4, 8, 16]));
        }
        s.push(rng.of(&[1, 2, 3, 5, 8, 16, 17, 33, 64, 96, 128, 257]));
        s.push(rng.of(&[
            1, 2, 3, 7, 8, 15, 16, 17, 31, 32, 33, 63, 64, 65, 100, 128, 129, 200, 256, 512, 513,
            768, 1000,
        ]));
        let n: usize = s.iter().product();
        if n <= 300_000 && (n >= 20_000 || rng.one_in(3)) {
            break s;
        }
    };
    let rank = shape.len();
    let (n, k) = (shape[rank - 1], rng.of(&[1, 3, 8, 16, 33]));
    let mut xs = shape.clone();
    xs[rank - 1] = k;
    let tb = rng.one_in(2);
    let ws = if tb { vec![n, k] } else { vec![k, n] };
    let t = ty(&shape);
    let mut src = format!(
        "param w: {w} = normal(0.5)\ninput x: {x}\ninput y: {t}\n\n\
         %w = param(w) : {w}\n%x = input(x) : {x}\n%y = input(y) : {t}\n\
         %p = matmul(%x, %w{tb}) : {t}\n",
        w = ty(&ws),
        x = ty(&xs),
        tb = if tb { ", tb" } else { "" },
    );
    let mut what = format!("{t} k={k}");
    let mut outs = Vec::new();
    let mut id = 0;
    for _ in 0..2 + rng.pick(4) {
        id += 1;
        // The value that is summed.
        let v = match rng.pick(8) {
            0 => {
                src += &format!("%v{id} = mul(%p, %p) : {t}\n");
                "sq"
            }
            1 => {
                src += &format!("%v{id} = mul(%p, %y) : {t}\n");
                "py"
            }
            2 => {
                src += &format!("%v{id} = sub(%p, %y) : {t}\n");
                "p-y"
            }
            3 => {
                src += &format!("%v{id} = tanh(%p) : {t}\n");
                "tanh"
            }
            4 => {
                src += &format!("%v{id} = mul(%y, %y) : {t}\n");
                "yy"
            }
            _ => "p",
        };
        let v_is_p = v == "p";
        let val = if v_is_p {
            "%p".to_string()
        } else {
            format!("%v{id}")
        };
        let mut axes: Vec<usize> = (0..rank).filter(|_| rng.one_in(2)).collect();
        if axes.is_empty() {
            axes.push(rng.pick(rank));
        }
        let keep = rng.one_in(2);
        let out: Vec<usize> = (0..rank)
            .filter_map(|a| match (axes.contains(&a), keep) {
                (true, true) => Some(1),
                (true, false) => None,
                _ => Some(shape[a]),
            })
            .collect();
        let ax: Vec<String> = axes.iter().map(|a| a.to_string()).collect();
        let attrs = format!(
            "axes=[{}]{}",
            ax.join(","),
            if keep { ", keep" } else { "" }
        );
        let last: Vec<usize> = [&shape[..rank - 1], &[1]].concat();
        match rng.pick(7) {
            0 | 1 => {
                src += &format!("%o{id} = reduce_sum({val}, {attrs}) : {}\n", ty(&out));
                what += &format!(", sum({v}, [{}])", ax.join(","));
            }
            2 => {
                src += &format!("%o{id} = reduce_max({val}, {attrs}) : {}\n", ty(&out));
                what += &format!(", max({v}, [{}])", ax.join(","));
            }
            3 => {
                // A maximum next to a sum, as in the loss of a row.
                src += &format!(
                    "%m{id} = reduce_max({val}, axes=[{l}], keep) : {lt}\n\
                     %b{id} = broadcast(%m{id}) : {t}\n%d{id} = sub({val}, %b{id}) : {t}\n\
                     %e{id} = exp(%d{id}) : {t}\n\
                     %o{id} = reduce_sum(%e{id}, axes=[{l}], keep) : {lt}\n",
                    l = rank - 1,
                    lt = ty(&last),
                );
                what += &format!(", sum(exp({v} - max))");
            }
            4 => {
                // A mean and the sum of squares around it, as in a norm.
                src += &format!(
                    "%m{id} = reduce_sum({val}, axes=[{l}], keep) : {lt}\n\
                     %c{id} = const({inv}) : {lt}\n%mu{id} = mul(%m{id}, %c{id}) : {lt}\n\
                     %b{id} = broadcast(%mu{id}) : {t}\n%d{id} = sub({val}, %b{id}) : {t}\n\
                     %q{id} = mul(%d{id}, %d{id}) : {t}\n\
                     %o{id} = reduce_sum(%q{id}, axes=[{l}], keep) : {lt}\n",
                    l = rank - 1,
                    lt = ty(&last),
                    inv = 1.0 / n as f64,
                );
                what += &format!(", var({v})");
            }
            5 => {
                src += &format!("%o{id} = softmax({val}) : {t}\n");
                what += &format!(", softmax({v})");
            }
            _ => {
                // A sum and a maximum over the same axes.
                src += &format!(
                    "%s{id} = reduce_sum({val}, {attrs}) : {o}\n\
                     %m{id} = reduce_max({val}, {attrs}) : {o}\n\
                     %o{id} = add(%s{id}, %m{id}) : {o}\n",
                    o = ty(&out),
                );
                what += &format!(", sum+max({v}, [{}])", ax.join(","));
            }
        }
        outs.push(id);
    }
    src += "\n";
    for id in outs {
        src += &format!("output o{id} = %o{id}\n");
    }
    let graph = text::parse(&src).unwrap_or_else(|e| panic!("seed {seed}: {e}\n{src}"));
    let mut feeds = vec![Feed::new(); STEPS];
    for f in &mut feeds {
        for i in &graph.inputs {
            let vals = (0..i.ty.elems()).map(|_| rng.uniform() * 1.5).collect();
            f.insert(i.name.clone(), vals);
        }
    }
    let p = Program {
        seed,
        graph,
        feeds,
        trains: false,
        exact: false,
        scalars: Vec::new(),
    };
    (p, what)
}
