use frugl_ir::{Graph, Op, text};

/// A forward graph with two dropouts in a row, one of them read twice, a
/// step computed from the scalar `t`, and a node nothing reads.
const TRAIN: &str = r#"
param w: f32[3] = ones
input x: f32[2,3]
scalar t
scalar r
%x = input(x) : f32[2,3]
%w = param(w) : f32[3]
%t = scalar(t) : f32[]
%r = scalar(r) : f32[]
%one = const(1.0) : f32[]
%t1 = add(%t, %one) : f32[]
%d1 = dropout(%x, %t, %r, p=0.5, seed=1) : f32[2,3]
%d2 = dropout(%d1, %t1, %r, p=0.25, seed=2) : f32[2,3]
%wb = broadcast(%w) : f32[2,3]
%unused = neg(%wb) : f32[2,3]
%y = mul(%d2, %wb) : f32[2,3]
%z = add(%y, %d2) : f32[2,3]
output z = %z
output d = %d1
update w = %w
"#;

const EVAL: &str = r#"
param w: f32[3] = ones
input x: f32[2,3]
scalar t
scalar r
%x = input(x) : f32[2,3]
%w = param(w) : f32[3]
%wb = broadcast(%w) : f32[2,3]
%unused = neg(%wb) : f32[2,3]
%y = mul(%x, %wb) : f32[2,3]
%z = add(%y, %x) : f32[2,3]
output z = %z
output d = %x
update w = %w
"#;

fn dropouts(g: &Graph) -> usize {
    let is = |n: &&frugl_ir::Node| matches!(n.op, Op::Dropout { .. });
    g.nodes.iter().filter(is).count()
}

/// Evaluation reads the operand of each dropout, and the nodes that only
/// gave a dropout its step or its run seed are gone, the reads of the two
/// scalars included.
#[test]
fn eval_mode_removes_dropouts_and_their_steps() {
    let g = text::parse(TRAIN).unwrap();
    assert_eq!(dropouts(&g), 2);
    let e = g.eval_mode();
    e.validate().unwrap();
    assert_eq!(e, text::parse(EVAL).unwrap());
    for s in ["t", "r"] {
        assert!(e.nodes.iter().all(|n| n.op.leaf() != g.lookup(s)));
    }
}

#[test]
fn eval_mode_keeps_a_graph_without_dropout() {
    let g = text::parse(EVAL).unwrap();
    assert_eq!(g.eval_mode(), g);
    let mlp = text::parse(include_str!("../../../examples/mlp.fgir")).unwrap();
    assert_eq!(mlp.eval_mode(), mlp);
}

/// A step that something else reads stays.
#[test]
fn eval_mode_keeps_a_step_with_other_readers() {
    let src = "input x: f32[2]\nscalar t\nscalar r\n\
        %x = input(x) : f32[2]\n%t = scalar(t) : f32[]\n%r = scalar(r) : f32[]\n\
        %d = dropout(%x, %t, %r, p=0.5, seed=0) : f32[2]\n\
        output d = %d\noutput t = %t\n";
    let e = text::parse(src).unwrap().eval_mode();
    e.validate().unwrap();
    assert_eq!(dropouts(&e), 0);
    assert_eq!(e.nodes.len(), 2);
    assert_eq!(e.output("d"), Some(frugl_ir::NodeId(0)));
    assert_eq!(e.output("t"), Some(frugl_ir::NodeId(1)));
}
