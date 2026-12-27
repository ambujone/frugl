//! A small copy of a program with the same structure, to check the compiler
//! on before a run.

use crate::ast::{ExprKind, Item, Program};
use crate::{Module, compile_program, line_col, parse};
use frugl_ir::{Graph, Node, Op};
use std::collections::BTreeSet;

/// The least that a size goes down to, so that no dim gets trivial.
const LEAST: i64 = 4;

/// The module of `src` with smaller numbers in its `const` lines, so that one
/// pass of its forward graph takes about `work` operations, if that keeps the
/// structure of the graph. A program that is small enough keeps its sizes.
///
/// First each number that gives a loop fewer turns, such as the number of
/// layers, goes down to the least one that leaves every kind of node in the
/// graph, where a kind is an op with its flags, its dtype, the kinds of its
/// args and which of its dims are 1. So a model with a first, a middle and a
/// last layer keeps all three. Then the other numbers go down in turn, each to
/// about half, until the graph is small.
///
/// The params of the small copy name no tensors of a model file.
///
/// Sizes that are written out in the types stay, so the copy may take more than
/// `work` operations. Gives `None` if `src` does not compile or `go_on`, which
/// it asks before each attempt, gives false.
pub fn shrink(src: &str, work: u64, go_on: impl Fn() -> bool) -> Option<Module> {
    let mut prog = parse(src).ok()?;
    // The names of tensors in a model file may number the layers.
    for item in &mut prog.items {
        if let Item::Model(m) = item {
            m.params.iter_mut().for_each(|p| p.from = None);
        }
    }
    let mut best = compile_program(src, prog.clone()).ok()?;
    let kinds = kinds(&best.graph);
    let mut numbers: Vec<usize> = (prog.items.iter().enumerate())
        .filter(|(_, item)| literal(item).is_some_and(|v| v > 1))
        .map(|(i, _)| i)
        .collect();
    // The end of a loop first: every later attempt is faster with fewer turns.
    numbers.sort_by_key(|&i| !src.contains(&format!("..{}", prog.items[i].name().name)));
    // Compiles `prog` if it has the same structure.
    let same = |prog: &Program| {
        (compile_program(src, prog.clone()).ok()).filter(|m| self::kinds(&m.graph) == kinds)
    };
    for &i in &numbers {
        let now = literal(&prog.items[i])?;
        let fewer = |m: &Module, best: &Module| m.graph.nodes.len() < best.graph.nodes.len();
        for value in 1..now.min(9) {
            if !go_on() {
                return None;
            }
            set(&mut prog, i, value);
            let Some(m) = same(&prog) else {
                set(&mut prog, i, now);
                continue;
            };
            if fewer(&m, &best) {
                best = m;
            } else {
                set(&mut prog, i, now);
            }
            break;
        }
    }
    let mut stuck = 0;
    // How often each number could not go down. A second try is for one that
    // another number held up. More would only take time.
    let mut missed = vec![0; prog.items.len()];
    for &i in numbers.iter().cycle() {
        let left = self::work(&best.graph) / work.max(1);
        if self::work(&best.graph) <= work || stuck == numbers.len() {
            break;
        }
        stuck += 1;
        if missed[i] == 2 {
            continue;
        }
        missed[i] += 1;
        let now = literal(&prog.items[i])?;
        // A number may have to divide another one or be divided by it. A step
        // that is far too large takes larger strides.
        let far = if left > 64 { now / 8 } else { 0 };
        for value in [far, now / 2, now / 3, now / 5, now - now / 4, now - 1] {
            if value < LEAST.min(now) || value >= now {
                continue;
            }
            if !go_on() {
                return None;
            }
            // Numbers that are equal may have to stay so, such as the length
            // of the text and that of the table of its positions.
            let equal = (numbers.iter().copied())
                .filter(|&j| literal(&prog.items[j]) == Some(now))
                .collect::<Vec<_>>();
            let found = [&[i][..], &equal].into_iter().find_map(|group| {
                let old = prog.clone();
                group.iter().for_each(|&j| set(&mut prog, j, value));
                // One that saves nothing by itself, such as the classes of
                // the loss, may be what holds another one up.
                let new = same(&prog).filter(|m| self::work(&m.graph) <= self::work(&best.graph));
                if new.is_none() {
                    prog = old;
                }
                new
            });
            if let Some(m) = found {
                (best, stuck, missed[i]) = (m, 0, 0);
                break;
            }
        }
    }
    Some(best)
}

/// A `const` line of a program that is a whole number.
#[derive(Clone, PartialEq, Debug)]
pub struct Number {
    pub name: String,
    pub value: i64,
    /// Its line, counted from 1.
    pub line: usize,
    item: usize,
}

/// The `const` lines of the program `src` that are whole numbers.
pub fn numbers(src: &str) -> Vec<Number> {
    let items = parse(src).map(|p| p.items).unwrap_or_default();
    let number = |(item, i): (usize, &Item)| {
        let name = i.name();
        Some(Number {
            value: literal(i)?,
            name: name.name.clone(),
            line: line_col(src, name.span.lo as usize).0,
            item,
        })
    };
    items.iter().enumerate().filter_map(number).collect()
}

/// The module of `src` with other values in some of its `const` lines, if it
/// compiles.
pub fn with_numbers(src: &str, values: &[(&Number, i64)]) -> Option<Module> {
    let mut prog = parse(src).ok()?;
    for (n, value) in values {
        set(&mut prog, n.item, *value);
    }
    compile_program(src, prog).ok()
}

/// The number of a `const` line that is a whole number.
fn literal(item: &Item) -> Option<i64> {
    match item {
        Item::Const(c) => match c.value.kind {
            ExprKind::Int(v) => Some(v),
            _ => None,
        },
        _ => None,
    }
}

/// Puts `value` in the `const` line `i`.
fn set(prog: &mut Program, i: usize, value: i64) {
    if let Item::Const(c) = &mut prog.items[i] {
        c.value.kind = ExprKind::Int(value);
    }
}

/// About how many operations one pass of `g` takes.
pub fn work(g: &Graph) -> u64 {
    let one = |n: &Node| {
        let per = match n.op {
            Op::MatMul { ta, .. } | Op::MatMulAdd { ta, .. } => {
                let a = &g.ty(n.args[0]).shape;
                a[a.len() - if ta { 2 } else { 1 }]
            }
            // A scan keeps a state of K values for each value of the result.
            Op::DecayMul { .. } | Op::DecaySolve { .. } => {
                g.ty(n.args[0]).shape.last().copied().unwrap_or(1)
            }
            // The interpreter takes about 4 times as long for each product.
            Op::Conv2d { .. } => 4 * g.ty(n.args[1]).shape[1..].iter().product::<usize>(),
            _ => 1,
        };
        (n.ty.elems() as u64).saturating_mul(per as u64)
    };
    g.nodes.iter().map(one).fold(0, u64::saturating_add)
}

/// The kinds of nodes in `g`, as [`shrink`] tells them apart.
fn kinds(g: &Graph) -> BTreeSet<String> {
    let of = |n: &Node| {
        let ones: String = (n.ty.shape.iter())
            .map(|&d| if d == 1 { '1' } else { 'n' })
            .collect();
        let op = match &n.op {
            Op::Param(_) | Op::Input(_) | Op::Scalar(_) | Op::Const(_) => n.op.name().to_string(),
            Op::Slice { start, end } => {
                let dims = &g.ty(n.args[0]).shape;
                let cut = |i: usize| (start[i] > 0, end[i] < dims[i]);
                format!("slice{:?}", (0..start.len()).map(cut).collect::<Vec<_>>())
            }
            Op::Pad { start } => {
                let dims = &g.ty(n.args[0]).shape;
                let cut = |i: usize| (start[i] > 0, start[i] + dims[i] < n.ty.shape[i]);
                format!("pad{:?}", (0..start.len()).map(cut).collect::<Vec<_>>())
            }
            Op::CausalMask { window, .. } => format!("mask{}", window.is_some()),
            Op::SoftmaxXent { classes } => {
                let all = g.ty(n.args[0]).shape.last() == Some(classes);
                format!("xent{all}")
            }
            Op::Dropout { p, .. } => format!("dropout{p}"),
            op => format!("{op:?}"),
        };
        format!("{op}:{}[{ones}]", n.ty.dtype)
    };
    (g.nodes.iter())
        .map(|n| {
            let args: Vec<String> = n.args.iter().map(|a| of(g.node(*a))).collect();
            format!("{}({})", of(n), args.join(","))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    const GPT2: &str = include_str!("../../../examples/gpt2-124m/gpt2.frugl");

    #[test]
    fn a_small_copy_has_the_same_kinds_of_nodes() {
        let whole = crate::compile(GPT2).unwrap().graph;
        let small = shrink(GPT2, 1_000_000, || true).unwrap().graph;
        assert!(work(&whole) > 1_000_000_000 && work(&small) <= 1_000_000);
        // Three layers are left: the first, one between and the last.
        let layers = |g: &Graph| g.nodes.iter().filter_map(|n| n.origin.layer).max();
        assert_eq!((layers(&whole), layers(&small)), (Some(11), Some(2)));
        assert_eq!(kinds(&whole), kinds(&small));
        let names = |g: &Graph| g.params.iter().map(|p| p.name.clone()).collect::<Vec<_>>();
        assert_eq!(names(&whole), names(&small));
    }

    #[test]
    fn numbers_of_layers_in_a_model_file_do_not_hold_the_layers() {
        let src = include_str!("../../../examples/nemotron/cascade-3.frugl");
        let whole = crate::compile(src).unwrap().graph;
        let small = shrink(src, 300_000, || true).unwrap().graph;
        assert_eq!(kinds(&whole), kinds(&small));
        assert!(small.nodes.len() * 5 < whole.nodes.len());
    }

    #[test]
    fn a_small_program_keeps_its_sizes() {
        let whole = crate::compile(GPT2).unwrap().graph;
        let same = shrink(GPT2, u64::MAX, || true).unwrap().graph;
        // Only the layers that repeat are left out.
        let shape = |g: &Graph| g.output("loss").map(|n| g.ty(n).clone());
        assert_eq!(shape(&whole), shape(&same));
        let wte = |g: &Graph| g.params[0].ty.clone();
        assert_eq!(wte(&whole), wte(&same));
        assert!(shrink("model M {", 1, || true).is_none());
        assert!(shrink(GPT2, 1, || false).is_none());
    }
}
