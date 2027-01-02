use frugl_ir::{
    BinaryOp, DType, Graph, Init, Op, Origin, Phase, Span, TensorType, sum_bytes, text,
};

const ALL_OPS: &str = include_str!("all_ops.fgir");
const MLP: &str = include_str!("../../../docs/compiler/mlp.fgir");

fn round_trip(src: &str) -> Graph {
    let g = text::parse(src).unwrap_or_else(|e| panic!("{e}"));
    let printed = text::print(&g);
    let g2 = text::parse(&printed).unwrap_or_else(|e| panic!("{e}\n{printed}"));
    assert_eq!(g, g2);
    assert_eq!(printed, text::print(&g2));
    g
}

#[test]
fn every_op_round_trips() {
    let g = round_trip(ALL_OPS);
    let mut names: Vec<&str> = g.nodes.iter().map(|n| n.op.name()).collect();
    names.sort();
    names.dedup();
    // 4 leaves, const, iota, 10 unary, 13 binary and 25 others.
    assert_eq!(names.len(), 4 + 2 + 10 + 13 + 25);
    assert_eq!(
        g.nodes.last().unwrap().op,
        Op::Dropout {
            p: 0.1,
            seed: u32::MAX
        }
    );
    let c = &g.nodes[6];
    assert_eq!(c.op, Op::Const(f64::NEG_INFINITY));
    assert_eq!(
        c.origin,
        Origin {
            span: Some(Span {
                file: 0,
                lo: 12,
                hi: 40
            }),
            scope: "fwd/consts".into(),
            layer: Some(1),
            phase: Phase::Recompute,
        }
    );
}

#[test]
fn mlp_round_trips() {
    let g = round_trip(MLP);
    assert_eq!(
        g.params[1].source,
        frugl_ir::ParamSource::Init(Init::Values(vec![0.25, -1.0, 0.5, 0.0]))
    );
}

#[test]
fn built_graph_round_trips() {
    let mut g = Graph::default();
    g.add_param(
        "w",
        TensorType::new(DType::F32, [3, 2]),
        Init::Normal { std: 1e-5 },
    );
    g.add_param(
        "u",
        TensorType::new(DType::F32, [3]),
        Init::Uniform { most: 0.25 },
    );
    g.add_input("x", TensorType::new(DType::F32, [4, 2]));
    let w = g.op(Op::Param(0), &[]);
    let x = g.op(Op::Input(0), &[]);
    let y = g.op(
        Op::MatMul {
            ta: false,
            tb: true,
        },
        &[x, w],
    );
    let scope = Origin {
        scope: "a \"quoted\" \\ scope".into(),
        ..Origin::default()
    };
    let t = g
        .push(
            Op::Reshape,
            &[y],
            Some(TensorType::new(DType::F32, [12])),
            scope,
        )
        .unwrap();
    g.add_output("y", t);
    assert!(g.validate().is_ok());
    assert_eq!(text::parse(&text::print(&g)).unwrap(), g);
}

fn parse_err(src: &str) -> String {
    match text::parse(src) {
        Ok(_) => panic!("expected an error for:\n{src}"),
        Err(e) => e.to_string(),
    }
}

#[test]
fn errors_name_the_line() {
    let e =
        parse_err("input x: f32[2,3]\n%a = input(x) : f32[2,3]\n%b = matmul(%a, %a) : f32[2,2]\n");
    assert_eq!(
        e,
        "3:1: matmul contracting dims differ: K=3 in f32[2,3], K=2 in f32[2,3]"
    );
    let e = parse_err("input x: f32[2]\n%a = exp(%b) : f32[2]\n");
    assert_eq!(e, "2:10: `%b` is not defined");
    let e = parse_err("input x: f32[2]\n%a = input(x) : f32[3]\n");
    assert!(e.starts_with("2:1: declared type f32[3]"), "{e}");
}

#[test]
fn rejects_bad_graphs() {
    let cases = [
        ("input x: f32[2]\ninput x: f32[2]\n", "duplicate name `x`"),
        (
            "input x: f32[2,3]\n%a = input(x) : f32[2,3]\n%b = broadcast(%a) : f32[3,3]\n",
            "cannot broadcast",
        ),
        (
            "input x: f32[2,3]\n%a = input(x) : f32[2,3]\n%b = slice(%a, start=[0,2], end=[2,4]) : f32[2,2]\n",
            "slice axis 1",
        ),
        (
            "input x: f32[2,3]\n%a = input(x) : f32[2,3]\n%b = concat(%a, axis=0) : f32[2,3]\n",
            "concat takes at least 2 operands, got 1",
        ),
        (
            "input x: f32[2,3]\n%a = input(x) : f32[2,3]\n%b = concat(%a, %a, axis=2) : f32[2,6]\n",
            "concat axis 2 out of range for rank 2",
        ),
        (
            "input x: f32[2,3]\ninput y: f32[3,3]\n%a = input(x) : f32[2,3]\n%b = input(y) : f32[3,3]\n%c = concat(%a, %b, axis=1) : f32[2,6]\n",
            "cannot concat f32[2,3] and f32[3,3] on axis 1",
        ),
        (
            "input x: f32[2,3]\ninput y: i32[2,3]\n%a = input(x) : f32[2,3]\n%b = input(y) : i32[2,3]\n%c = concat(%a, %b, axis=1) : f32[2,6]\n",
            "cannot concat f32[2,3] and i32[2,3] on axis 1",
        ),
        (
            "input x: f32[2,3]\n%a = input(x) : f32[2,3]\n%b = reduce_sum(%a, axes=[1,0]) : f32[]\n",
            "increasing",
        ),
        (
            "input x: f32[2,3]\n%a = input(x) : f32[2,3]\n%b = where(%a, %a, %a) : f32[2,3]\n",
            "where condition",
        ),
        (
            "input x: i32[2]\n%a = input(x) : i32[2]\n%b = div(%a, %a) : i32[2]\n",
            "needs a float operand",
        ),
        (
            "input x: f32[2,3]\n%a = input(x) : f32[2,3]\n%b = permute(%a, perm=[0,0]) : f32[2,2]\n",
            "not a permutation",
        ),
        (
            "input x: f32[2,3]\n%a = input(x) : f32[2,3]\n%b = causal_mask(%a, fill=0) : f32[2,3]\n",
            "[.., T, T]",
        ),
        (
            "input x: f32[3,3]\n%a = input(x) : f32[3,3]\n%b = causal_mask(%a, fill=0, window=0) : f32[3,3]\n",
            "a window of at least 1",
        ),
        (
            "input x: f32[2,3]\ninput t: i32[2]\n%a = input(x) : f32[2,3]\n%t = input(t) : i32[2]\n%b = softmax_xent(%a, %t, classes=4) : f32[2]\n",
            "classes = 4",
        ),
        (
            "input x: f32[4]\n%a = input(x) : f32[4]\n%b = const(0.5) : i32[4]\n",
            "not representable",
        ),
        (
            "param p: f32[2] = zeros\n%a = param(p) : f32[2]\n%b = neg(%a) : f32[2]\nupdate p = %a\nupdate p = %b\n",
            "updated twice",
        ),
        (
            "param p: f32[2] = zeros\ninput x: f32[3]\n%a = input(x) : f32[3]\nupdate p = %a\n",
            "value is f32[3]",
        ),
        (
            "param p: f32[2,3] = zeros\nparam p.0: f32[3] = p[0]\n%a = param(p) : f32[2,3]\n",
            "split children",
        ),
        (
            "param p: f32[2,3] = zeros\nparam p.0: f32[2] = p[0]\n",
            "not a valid slice",
        ),
        ("param p: f32[2] = [1, 2, 3]\n", "3 initial values"),
        ("input x: f32[2,0]\n", "zero-sized"),
        (
            "input x: f32[2]\nscalar t\n%a = input(x) : f32[2]\n%t = scalar(t) : f32[]\n%b = dropout(%a, %t, %t, p=1.0, seed=0) : f32[2]\n",
            "dropout p = 1 must be at least 0 and below 1",
        ),
        (
            "input x: f32[2]\nscalar t\n%a = input(x) : f32[2]\n%t = scalar(t) : f32[]\n%b = dropout(%a, %a, %t, p=0.5, seed=0) : f32[2]\n",
            "dropout step must be f32[]",
        ),
        (
            "input x: f32[2]\nscalar t\n%a = input(x) : f32[2]\n%t = scalar(t) : f32[]\n%b = dropout(%a, %t, %a, p=0.5, seed=0) : f32[2]\n",
            "dropout run seed must be f32[]",
        ),
        (
            "input x: i32[2]\nscalar t\n%a = input(x) : i32[2]\n%t = scalar(t) : f32[]\n%b = dropout(%a, %t, %t, p=0.5, seed=0) : i32[2]\n",
            "needs a float operand",
        ),
        (
            "input x: f32[2]\nscalar t\n%a = input(x) : f32[2]\n%t = scalar(t) : f32[]\n%b = dropout(%a, %t, %t, p=0.5) : f32[2]\n",
            "dropout needs `seed=`",
        ),
        (
            "input x: f32[2]\nscalar t\n%a = input(x) : f32[2]\n%t = scalar(t) : f32[]\n%b = dropout(%a, %t, %t, seed=1) : f32[2]\n",
            "dropout needs `p=`",
        ),
        (
            "input x: f32[2]\nscalar t\n%a = input(x) : f32[2]\n%t = scalar(t) : f32[]\n%b = dropout(%a, %t, %t, p=0.5, seed=4294967296) : f32[2]\n",
            "does not fit in 32 bits",
        ),
        (
            "param w: q4[2,32] = zeros\n%a = param(w) : q4[2,32]\n%b = neg(%a) : q4[2,32]\n",
            "neg cannot read q4[2,32]: only a cast reads it",
        ),
        (
            "param w: f32[2,32] = zeros\n%a = param(w) : f32[2,32]\n%b = cast(%a) : q8[2,32]\n",
            "only params are quantized",
        ),
        (
            "param w: q8[32,24] = zeros\n",
            "last dim is not a multiple of 32",
        ),
        (
            "input x: q8[2,32]\n",
            "`x` is q8[2,32]: only params are quantized",
        ),
        (
            "param w: q8[2,32] = zeros\n%a = param(w) : q8[2,32]\nupdate w = %a\n",
            "cannot be updated",
        ),
        (
            "%a = const(2147483648) : i32[]\n",
            "const 2147483648 is not representable in i32",
        ),
        (
            "%a = const(-2147483649) : i32[]\n",
            "const -2147483649 is not representable in i32",
        ),
        (
            "%a = const(-129) : i8[]\n",
            "const -129 is not representable in i8",
        ),
        ("%a = frob() : f32[]\n", "unknown op `frob`"),
        (
            "param w: f32[2] = normal(1e999)\n",
            "`w` starts from normal(inf), use a finite number",
        ),
        (
            "input x: f32[2]\n%a = input(x) : f32[2]\n%b = exp(%a, keep) : f32[2]\n",
            "does not take `keep`",
        ),
    ];
    for (src, want) in cases {
        let e = parse_err(src);
        assert!(e.contains(want), "for\n{src}\nexpected `{want}`, got `{e}`");
    }
}

#[test]
fn shape_rules() {
    use frugl_ir::infer_type;
    let f = |s: &[usize]| TensorType::new(DType::F32, s);
    let i = |s: &[usize]| TensorType::new(DType::I32, s);
    let mm = |ta, tb, a: &[usize], b: &[usize]| {
        infer_type(&Op::MatMul { ta, tb }, &[&f(a), &f(b)], None)
    };
    assert_eq!(mm(false, false, &[2, 3], &[3, 4]), Ok(f(&[2, 4])));
    assert_eq!(mm(true, true, &[3, 2], &[4, 3]), Ok(f(&[2, 4])));
    assert_eq!(mm(false, true, &[5, 2, 3], &[4, 3]), Ok(f(&[5, 2, 4])));
    assert_eq!(mm(false, false, &[2, 3], &[5, 3, 4]), Ok(f(&[5, 2, 4])));
    assert!(mm(false, false, &[5, 2, 3], &[6, 3, 4]).is_err());
    let add = |acc: &[usize]| {
        let op = Op::MatMulAdd {
            ta: false,
            tb: true,
        };
        infer_type(&op, &[&f(&[2, 3]), &f(&[4, 3]), &f(acc)], None)
    };
    assert_eq!(add(&[2, 4]), Ok(f(&[2, 4])));
    assert_eq!(
        infer_type(&Op::Binary(BinaryOp::Add), &[&i(&[2]), &i(&[2])], None),
        Ok(i(&[2]))
    );
    assert!(infer_type(&Op::Binary(BinaryOp::Div), &[&i(&[2]), &i(&[2])], None).is_err());
    assert_eq!(
        add(&[4, 2]).unwrap_err().to_string(),
        "matmul_add accumulator f32[4,2] does not match the product f32[2,4]"
    );
    assert!(mm(false, false, &[5, 2, 3], &[1, 3, 4]).is_err());
    let g =
        |axis, t: &[usize], ix: &[usize]| infer_type(&Op::Gather { axis }, &[&f(t), &i(ix)], None);
    assert_eq!(g(0, &[10, 4], &[2, 3]), Ok(f(&[2, 3, 4])));
    assert_eq!(g(1, &[10, 4], &[2, 3]), Ok(f(&[10, 2, 3])));
    let conv = |stride, x: &[usize], w: &[usize]| {
        infer_type(&Op::Conv2d { stride }, &[&f(x), &f(w)], None)
    };
    assert_eq!(conv(1, &[2, 3, 8, 6], &[4, 3, 3, 1]), Ok(f(&[2, 4, 6, 6])));
    assert_eq!(conv(2, &[2, 3, 8, 6], &[4, 3, 3, 2]), Ok(f(&[2, 4, 3, 3])));
    assert!(conv(0, &[2, 3, 8, 6], &[4, 3, 3, 3]).is_err());
    assert!(conv(1, &[2, 3, 8, 6], &[4, 2, 3, 3]).is_err());
    assert!(conv(1, &[2, 3, 2, 6], &[4, 3, 3, 3]).is_err());
    assert!(conv(1, &[3, 8, 6], &[4, 3, 3, 3]).is_err());
    // Every tensor is small enough but the products are not.
    let side = 1 << 20;
    assert!(conv(1, &[1, 1, side, side], &[4, 1, 1 << 10, 1 << 10]).is_err());
    let bwd = |dy: &[usize], x: &[usize]| {
        let op = Op::Conv2dInputBwd { stride: 2 };
        infer_type(&op, &[&f(dy), &f(&[4, 3, 3, 2])], Some(&f(x)))
    };
    assert!(bwd(&[2, 4, 3, 3], &[2, 3, 8, 6]).is_ok());
    assert!(bwd(&[2, 4, 3, 3], &[2, 3, 9, 6]).is_err());
    let red = |axes: Vec<usize>, keep| {
        infer_type(
            &Op::Reduce {
                op: frugl_ir::ReduceOp::Max,
                axes,
                keep,
            },
            &[&f(&[2, 3, 4])],
            None,
        )
    };
    assert_eq!(red(vec![1], false), Ok(f(&[2, 4])));
    assert_eq!(red(vec![0, 2], true), Ok(f(&[1, 3, 1])));
    assert_eq!(red(vec![0, 1, 2], false), Ok(f(&[])));
    let bc = |x: &[usize], to: &[usize]| infer_type(&Op::Broadcast, &[&f(x)], Some(&f(to)));
    assert!(bc(&[4], &[2, 3, 4]).is_ok());
    assert!(bc(&[3, 1], &[2, 3, 4]).is_ok());
    assert!(bc(&[], &[2]).is_ok());
    assert!(bc(&[2, 3], &[3]).is_err());
    assert!(bc(&[3], &[3, 1]).is_err());
    assert_eq!(
        infer_type(&Op::Permute(vec![1, 2, 0]), &[&f(&[2, 3, 4])], None),
        Ok(f(&[3, 4, 2]))
    );
    assert!(infer_type(&Op::Reshape, &[&f(&[2, 3])], None).is_err());
}

#[test]
fn a_cut_file_never_panics() {
    let e = parse_err("param w: f32[2] =");
    assert_eq!(e, "1:18: expected a name, found end of input");
    let e = parse_err("scalar a\n%a = scalar(a) : f32[] loc(");
    assert_eq!(e, "2:28: expected a scope string, found end of input");
    let e = parse_err("scalar a\n%a = scalar(a) : f32[] loc(\"s\", span=0:1");
    assert_eq!(e, "2:41: expected `..` in span");
    // Cuts at every character are also cuts at every token.
    for src in [ALL_OPS, MLP] {
        let lines = src.lines().count() as u32;
        for (end, _) in src.char_indices() {
            if let Err(e) = text::parse(&src[..end]) {
                assert!((1..=lines).contains(&e.line), "cut at {end}: {e}");
            }
        }
    }
}

#[test]
fn huge_shapes_get_an_error_with_the_line() {
    let big = 1usize << 60;
    let max = usize::MAX;
    let too_many = "is too large: a tensor has at most 2^60 elements";
    let cases = [
        (
            format!("scalar t\ninput x: f32[{big},16]\n"),
            format!("2:10: f32[{big},16] {too_many}"),
        ),
        (
            format!("scalar t\nparam w: f32[{max},2] = [1]\n"),
            format!("2:10: f32[{max},2] {too_many}"),
        ),
        (
            format!("scalar t\nstate s: q8[{max},32] = zeros\n"),
            format!("2:10: q8[{max},32] {too_many}"),
        ),
        (
            format!("input x: f32[2]\n%a = input(x) : f32[2]\n%b = reshape(%a) : f32[{max},4]\n"),
            format!("3:20: f32[{max},4] {too_many}"),
        ),
        (
            "input x: f32[99999999999999999999]\n".into(),
            "1:14: `99999999999999999999` is too large".into(),
        ),
        (
            format!(
                "input x: f32[2]\n%a = input(x) : f32[2]\n%b = pad(%a, start=[{max}]) : f32[4]\n"
            ),
            format!("3:1: cannot pad f32[2] at [{max}] into f32[4]"),
        ),
        (
            format!(
                "input x: f32[{big}]\n%a = input(x) : f32[{big}]\n%b = concat({}, axis=0) : f32[1]\n",
                ["%a"; 16].join(", ")
            ),
            "3:1: the sizes of the concat operands on axis 0 add up to too much".into(),
        ),
        (
            format!(
                "input x: f32[{big},1]\n%a = input(x) : f32[{big},1]\n%b = matmul(%a, %a, tb) : f32[1]\n"
            ),
            format!("3:1: f32[{big},{big}] {too_many}"),
        ),
        (
            "scalar a\n%a = scalar(a) : f32[] loc(\"s\", span=4294967296:0..1)\n".into(),
            "2:38: span out of range".into(),
        ),
    ];
    let mut wrong = String::new();
    for (src, want) in cases {
        let got = std::panic::catch_unwind(|| text::parse(&src).map_err(|e| e.to_string()));
        if !matches!(&got, Ok(Err(e)) if *e == want) {
            wrong += &format!("{src}want {want}\ngot  {got:?}\n\n");
        }
    }
    assert!(wrong.is_empty(), "{wrong}");
}

#[test]
fn sizes_add_up_to_what_a_computer_can_address() {
    let most = i64::MAX as u64;
    assert_eq!(sum_bytes([]), Ok(0));
    assert_eq!(sum_bytes([most - 1, 1]), Ok(most));
    for too_many in [&[most, 1][..], &[1 << 62; 2], &[1 << 62; 4], &[u64::MAX, 1]] {
        assert_eq!(
            sum_bytes(too_many.iter().copied()).unwrap_err(),
            "the program needs more memory than a computer can address"
        );
    }
}

#[test]
fn a_built_graph_with_a_huge_shape_is_invalid() {
    let mut g = Graph::default();
    let ty = TensorType::new(DType::F32, [usize::MAX, 2]);
    g.add_param("w", ty, Init::Values(vec![1.0]));
    let errs = g.validate().unwrap_err();
    assert!(errs[0].message.starts_with("`w`: f32["), "{}", errs[0]);
}

/// Replaces each token of a graph that uses every op with others that fit
/// in few places, among them the largest sizes.
#[test]
fn a_changed_token_never_panics() {
    let words: Vec<&str> = ALL_OPS
        .split_inclusive([' ', ',', '[', ']', '(', ')', '=', '\n'])
        .collect();
    let others = [
        "",
        "0",
        "1",
        "18446744073709551615",
        "1152921504606846976",
        "%w",
        "[",
        "]",
        ")",
        "=",
        "keep",
    ];
    for k in 0..words.len() {
        let (word, end) = words[k].split_at(words[k].len() - 1);
        for other in others.into_iter().filter(|o| *o != word) {
            let (before, after) = (words[..k].concat(), words[k + 1..].concat());
            let _ = text::parse(&format!("{before}{other}{end}{after}"));
        }
    }
}
