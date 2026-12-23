//! The proof that held-out data cannot train a model, on whole training
//! steps: forward, backward and AdamW with its state. Each forward graph
//! reads the training batch `x` and a held-out input `val` and lets `val`
//! reach the loss by one route.

use frugl_autodiff::{Optimizer, build_step};
use frugl_ir::{Graph, Persistent, leak, text};

const HEAD: &str = "
param w: f32[4] = [0.5, -1, 2, 1]
param table: f32[3,4] = normal(0.02)
input x: f32[4]
input val: f32[4]
input vi: i32[2]
%w = param(w) : f32[4]
%t = param(table) : f32[3,4]
%x = input(x) : f32[4]
%v = input(val) : f32[4]
%vi = input(vi) : i32[2]
%p = mul(%w, %x) : f32[4]
%l = reduce_sum(%p, axes=[0]) : f32[]
";

/// The training step of `HEAD` followed by `body`, which defines the loss
/// `%loss`.
fn step(body: &str) -> Graph {
    let src = format!("{HEAD}{body}\noutput loss = %loss\n");
    let fwd = text::parse(&src).unwrap_or_else(|e| panic!("{e}\n{src}"));
    build_step(&fwd, "loss", Optimizer::adamw()).unwrap().graph
}

/// The ops of the chain from held-out data to an update, if one leaks.
fn leaks(g: &Graph) -> Option<(Vec<String>, String)> {
    let held_out = ["val", "vi"].map(|n| g.lookup(n).unwrap());
    let l = leak(g, &held_out)?;
    let target = match l.target {
        Persistent::Param(p) => g.params[p as usize].name.clone(),
        Persistent::State(s) => g.states[s as usize].name.clone(),
    };
    let ops = l.path.iter().map(|&n| g.node(n).op.name().to_string());
    Some((ops.collect(), target))
}

#[test]
fn held_out_data_that_only_scores_does_not_leak() {
    // An output that reads val, as an evaluation does.
    let g = step("%e = mul(%v, %v) : f32[4]\noutput eval = %e\n%loss = add(%l, %l) : f32[]");
    assert!(g.output("eval").is_some());
    assert_eq!(leaks(&g), None);
}

#[test]
fn through_the_loss() {
    // The model also fits val: its gradient reads val.
    let (ops, target) = leaks(&step(
        "%q = mul(%w, %v) : f32[4]\n%s = reduce_sum(%q, axes=[0]) : f32[]\n\
         %loss = add(%l, %s) : f32[]",
    ))
    .unwrap();
    assert_eq!(ops[0], "input");
    assert_eq!(target, "m.w", "{ops:?}");
}

#[test]
fn a_constant_term_of_the_loss_trains_nothing() {
    // val adds a number to the loss that no param moves, so no gradient
    // reads it. The proof follows the step and not the loss.
    let body = "%s = reduce_sum(%v, axes=[0]) : f32[]\n%loss = add(%l, %s) : f32[]";
    assert_eq!(leaks(&step(body)), None);
}

#[test]
fn through_a_gradient_scale() {
    // val only scales the loss, so it scales every gradient.
    let body = "%s = reduce_sum(%v, axes=[0]) : f32[]\n%loss = mul(%l, %s) : f32[]";
    let (ops, target) = leaks(&step(body)).unwrap();
    assert!(ops.iter().any(|o| o == "mul"), "{ops:?}");
    assert_eq!(target, "m.w");
}

#[test]
fn through_an_index() {
    // Held-out tokens pick the rows of a table that the loss reads. The
    // gradient of the table scatters into the rows that they name.
    let body = "%g = gather(%t, %vi, axis=0) : f32[2,4]\n\
                %s = reduce_sum(%g, axes=[0,1]) : f32[]\n%loss = add(%l, %s) : f32[]";
    let (ops, target) = leaks(&step(body)).unwrap();
    assert!(ops.iter().any(|o| o == "scatter_add"), "{ops:?}");
    assert_eq!(target, "m.table");
}

#[test]
fn through_a_choice() {
    // frugl has no branches. `where` is how a value picks another, here
    // which of two losses trains.
    let body = "%z = const(0.0) : f32[]\n%s = reduce_sum(%v, axes=[0]) : f32[]\n\
                %c = gt(%s, %z) : bool[]\n%l2 = mul(%l, %l) : f32[]\n\
                %loss = where(%c, %l, %l2) : f32[]";
    let (ops, target) = leaks(&step(body)).unwrap();
    assert!(ops.iter().any(|o| o == "gt"), "{ops:?}");
    assert_eq!(target, "m.w");
}

#[test]
fn through_a_mask_that_zeroes_it() {
    // val * 0 moves no number, but it is a dependence of the ops as
    // written, so the proof refuses it. That is the price of exactness on
    // the graph rather than on the numbers.
    let body = "%z = const(0.0) : f32[4]\n%vz = mul(%v, %z) : f32[4]\n\
                %q = mul(%w, %vz) : f32[4]\n%s = reduce_sum(%q, axes=[0]) : f32[]\n\
                %loss = add(%l, %s) : f32[]";
    assert!(leaks(&step(body)).is_some());
}

#[test]
fn through_a_shape_change() {
    // A reshape keeps every element: the chain goes on through it.
    let body = "%r = reshape(%v) : f32[2,2]\n%s = reduce_sum(%r, axes=[0,1]) : f32[]\n\
                %loss = mul(%l, %s) : f32[]";
    let (ops, _) = leaks(&step(body)).unwrap();
    assert!(ops.iter().any(|o| o == "reshape"), "{ops:?}");
}

#[test]
fn the_training_batch_reaches_the_params() {
    // The same proof with the training batch sealed finds the chain that
    // every working step has, so it is not vacuous.
    let g = step("%loss = add(%l, %l) : f32[]");
    let l = leak(&g, &[g.lookup("x").unwrap()]).unwrap();
    assert_eq!(g.node(l.path[0]).op.name(), "input");
}
