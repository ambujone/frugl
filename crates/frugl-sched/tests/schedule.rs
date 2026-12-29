use frugl_ir::{DType, text};
use frugl_sched::{
    Arena, BufKind, Inst, Kernel, KernelBody, Layout, Target, gather, never_in_parts, schedule,
    schedule_for, split,
};
use std::sync::Arc;

const GRAPH: &str = r#"
param w: f32[4,3] = zeros
input x: f32[2,3]
input y: f32[2,3,4]
input v: f32[3]
%w = param(w) : f32[4,3]
%x = input(x) : f32[2,3]
%y = input(y) : f32[2,3,4]
%v = input(v) : f32[3]
%wt = permute(%w, perm=[1,0]) : f32[3,4]
%a = matmul(%x, %wt) : f32[2,4]
%xb = broadcast(%x) : f32[2,2,3]
%b = matmul(%xb, %y) : f32[2,2,4]
%vb = broadcast(%v) : f32[2,3]
%c = matmul(%vb, %w, tb) : f32[2,4]
%e = exp(%a) : f32[2,4]
output a = %a
output b = %b
output c = %c
output e = %e
output w = %w
update w = %w
"#;

fn gemms(p: &frugl_sched::KernelProgram) -> Vec<&frugl_sched::Gemm> {
    p.kernels
        .iter()
        .filter_map(|k| match &k.body {
            KernelBody::Gemm(g) => Some(g),
            KernelBody::Loop(_)
            | KernelBody::Conv(_)
            | KernelBody::Fetch(_)
            | KernelBody::Attention(_)
            | KernelBody::Masked(_) => None,
        })
        .collect()
}

#[test]
fn views_fold_into_gemm_flags_or_get_copied() {
    let g = text::parse(GRAPH).unwrap();
    let p = schedule(&g).unwrap();
    let gs = gemms(&p);
    // A transposed param view becomes a `tb` GEMM on the param itself.
    assert!(gs[0].tb && !gs[0].ta);
    assert_eq!(p.buffer(gs[0].b.buf).kind, BufKind::Param);
    assert_eq!(gs[0].b.ld, 3);
    // A broadcast batch dim is a shared operand with batch stride 0.
    assert_eq!(gs[1].batch, 2);
    assert_eq!(gs[1].a.batch_stride, 0);
    assert_eq!(p.buffer(gs[1].a.buf).kind, BufKind::Input);
    // Rows broadcast with stride 0 are no matrix, so they are copied first.
    assert_eq!(p.buffer(gs[2].a.buf).kind, BufKind::Temp);
    assert_eq!(p.kernels[2].label, "copy f32[2,3] for matmul");
}

#[test]
fn batches_over_a_shared_matrix_fold_into_rows() {
    let g = text::parse(
        r#"
param w: f32[5,4] = zeros
input x: f32[2,3,4]
%w = param(w) : f32[5,4]
%x = input(x) : f32[2,3,4]
%wb = broadcast(%w) : f32[2,5,4]
%y = matmul(%x, %wb, tb) : f32[2,3,5]
%z = matmul(%x, %y, ta) : f32[2,4,5]
output y = %y
output z = %z
"#,
    )
    .unwrap();
    let p = schedule(&g).unwrap();
    let gs = gemms(&p);
    // `x @ w.T` is one product of 6 rows.
    assert_eq!((gs[0].batch, gs[0].m, gs[0].n, gs[0].k), (1, 6, 5, 4));
    // Both operands of `x.T @ y` change with the batch.
    assert_eq!((gs[1].batch, gs[1].m), (2, 4));
}

#[test]
fn outputs_and_updates_get_their_own_buffers() {
    let g = text::parse(GRAPH).unwrap();
    let p = schedule(&g).unwrap();
    // `e` and `a` are whole temps, `w` is a param view and is copied, and
    // the identity update is copied to a temp before being written back.
    let labels: Vec<&str> = p.kernels.iter().map(|k| k.label.as_str()).collect();
    assert_eq!(
        labels,
        [
            "matmul f32[2,4]",
            "matmul f32[2,2,4]",
            "copy f32[2,3] for matmul",
            "matmul f32[2,4]",
            "exp f32[2,4]",
            "copy f32[4,3] for output w",
            "copy f32[4,3] for update w",
            "update w",
        ]
    );
    for (_, b) in &p.outputs {
        assert_eq!(p.buffer(*b).kind, BufKind::Temp);
    }
    let last = p.kernels.last().unwrap();
    assert_eq!(p.buffer(last.writes()[0]).kind, BufKind::Param);
    assert_eq!(last.reads(), [p.kernels[6].writes()[0]]);
}

#[test]
fn no_reuse_layout_separates_arenas() {
    let g = text::parse(GRAPH).unwrap();
    let p = schedule(&g).unwrap();
    let l = Layout::no_reuse(&p);
    assert_eq!(l.of(p.persistent[0]), (Arena::Persistent, 0));
    assert_eq!(l.persistent_bytes, 64);
    let mut ranges: Vec<(u64, u64)> = p
        .buffers
        .iter()
        .enumerate()
        .filter(|(_, b)| !b.kind.is_persistent())
        .map(|(i, b)| {
            let (a, off) = l.place[i];
            assert_eq!(a, Arena::Transient);
            (off, off + b.bytes())
        })
        .collect();
    ranges.sort();
    assert!(ranges.windows(2).all(|w| w[0].1 <= w[1].0));
    assert!(ranges.last().unwrap().1 <= l.transient_bytes);
}

#[test]
fn unsupported_storage_is_rejected() {
    let g = text::parse("input x: bf16[2]\n%x = input(x) : bf16[2]\noutput x = %x\n").unwrap();
    let e = schedule(&g).unwrap_err();
    assert!(e.0.contains("bf16 storage is not supported"), "{e}");
}

/// bf16 values may be stored and viewed but not computed on: a store is
/// what rounds them, so a cast to bf16 is never fused into its reader.
#[test]
fn bf16_is_only_stored() {
    let add = "input x: f32[2]\n%x = input(x) : f32[2]\n%b = cast(%x) : bf16[2]\n\
               %c = add(%b, %b) : bf16[2]\n%y = cast(%c) : f32[2]\noutput y = %y\n";
    let e = schedule(&text::parse(add).unwrap()).unwrap_err();
    assert!(e.0.contains("node %2 (add)"), "{e}");
    let store = "input x: f32[2]\n%x = input(x) : f32[2]\n%b = cast(%x) : bf16[2]\n\
                 %y = cast(%b) : f32[2]\noutput y = %y\n";
    let p = schedule(&text::parse(store).unwrap()).unwrap();
    assert_eq!(p.kernels.len(), 2);
    assert!(p.buffers.iter().any(|b| b.dtype == DType::BF16));
}

/// Optimizer state may be stored as i8, as int8 optimizer state stores its
/// codes, but params and inputs may not.
#[test]
fn i8_is_only_stored_in_state() {
    let state = "param p: f32[2] = zeros\nstate s: i8[2] = zeros for p\ninput x: f32[2]\n\
                 %x = input(x) : f32[2]\n%s = state(s) : i8[2]\n%f = cast(%s) : f32[2]\n\
                 %y = add(%f, %x) : f32[2]\n%c = cast(%y) : i8[2]\n\
                 output y = %f\nupdate s = %c\n";
    let p = schedule(&text::parse(state).unwrap()).unwrap();
    let i8s: Vec<BufKind> = p
        .buffers
        .iter()
        .filter(|b| b.dtype == DType::I8)
        .map(|b| b.kind)
        .collect();
    assert_eq!(i8s, [BufKind::State, BufKind::Temp]);
    let input = "input x: i8[2]\n%x = input(x) : i8[2]\n%y = cast(%x) : f32[2]\noutput y = %y\n";
    let e = schedule(&text::parse(input).unwrap()).unwrap_err();
    assert!(e.0.contains("i8 storage is not supported"), "{e}");
}

/// A scatter_add adds to its accumulator in place when it is the only
/// reader of a value its own node computed, and starts from a copy
/// otherwise, on either target.
#[test]
fn scatter_add_accumulates_in_place_when_it_can() {
    let g = text::parse(include_str!(
        "../../frugl-codegen-c/tests/graphs/scatter_acc.fgir"
    ))
    .unwrap();
    for target in [Target::Cpu, Target::Gpu] {
        let p = schedule_for(&g, target).unwrap();
        let ops = |op: &str| -> Vec<&Arc<Kernel>> {
            p.kernels
                .iter()
                .filter(|k| k.label.starts_with(op))
                .collect()
        };
        let passes = |k: &Kernel| match &k.body {
            KernelBody::Loop(l) => l.passes.len(),
            KernelBody::Gemm(_)
            | KernelBody::Conv(_)
            | KernelBody::Fetch(_)
            | KernelBody::Attention(_)
            | KernelBody::Masked(_) => unreachable!(),
        };
        let (scatters, matmuls) = (ops("scatter_add"), ops("matmul"));
        // `sa` adds to the buffer of the matmul before it.
        assert_eq!(passes(scatters[0]), 1, "{target:?}");
        assert_eq!(scatters[0].writes(), matmuls[0].writes(), "{target:?}");
        // `sa1`, `sa2` and `sa3` copy their accumulator first. `sa3` reads
        // a view of a matmul result that is also an output.
        for k in &scatters[1..] {
            assert_eq!(passes(k), 2, "{target:?}");
        }
        assert_ne!(scatters[3].writes(), matmuls[1].writes(), "{target:?}");
    }
}

/// A value read more than once is fused when every use ends up in the same
/// kernel, which then computes it once. A value that two kernels read
/// keeps its buffer.
#[test]
fn values_used_twice_in_one_kernel_are_fused() {
    let g = text::parse(
        r#"
input x: f32[2,3]
%x = input(x) : f32[2,3]
%t = tanh(%x) : f32[2,3]
%s = mul(%t, %t) : f32[2,3]
%u = add(%s, %t) : f32[2,3]
%e = exp(%u) : f32[2,3]
%m = reduce_sum(%u, axes=[1]) : f32[2]
output e = %e
output m = %m
"#,
    )
    .unwrap();
    let p = schedule(&g).unwrap();
    // `t` and `s` are computed in the kernel of `u`, which exp and the sum
    // both read.
    let labels: Vec<&str> = p.kernels.iter().map(|k| k.label.as_str()).collect();
    assert_eq!(labels[0], "tanh+mul+add f32[2,3]");
    assert_eq!(p.kernels.len(), 3);
    let temps = p.buffers.iter().filter(|b| b.kind == BufKind::Temp);
    assert_eq!(temps.count(), 3);
    let KernelBody::Loop(l) = &p.kernels[0].body else {
        panic!("a loop kernel")
    };
    let tanhs = l.passes[0]
        .insts
        .iter()
        .filter(|(_, i)| matches!(i, frugl_sched::Inst::Unary(frugl_ir::UnaryOp::Tanh, _)));
    assert_eq!(tanhs.count(), 1);
    assert_eq!(l.passes[0].stores.len(), 1);
    assert_eq!(p.kernels[0].nodes.len(), 3);
}

/// A dropout is one kernel that reads its operand, the step and the run's
/// seed and writes its output. Its mask comes from the element's row-major
/// index, so no buffer holds it. The `exp` only it reads is computed in
/// its loop.
#[test]
fn dropout_has_no_mask_buffer() {
    let g = text::parse(
        "input x: f32[4,6]\nscalar t\nscalar r\n\
         %x = input(x) : f32[4,6]\n%t = scalar(t) : f32[]\n%r = scalar(r) : f32[]\n\
         %e = exp(%x) : f32[4,6]\n\
         %y = dropout(%e, %t, %r, p=0.5, seed=9) : f32[4,6]\n\
         output y = %y\n",
    )
    .unwrap();
    for target in [Target::Cpu, Target::Gpu] {
        let p = schedule_for(&g, target).unwrap();
        let kinds: Vec<BufKind> = p.buffers.iter().map(|b| b.kind).collect();
        assert_eq!(
            kinds,
            [
                BufKind::Input,
                BufKind::Scalar,
                BufKind::Scalar,
                BufKind::Temp
            ]
        );
        let [k] = &p.kernels[..] else {
            panic!("{} kernels", p.kernels.len())
        };
        assert_eq!(k.reads(), [p.inputs[0], p.scalars[0], p.scalars[1]]);
        assert_eq!(k.writes(), [p.outputs[0].1]);
        let KernelBody::Loop(l) = &k.body else {
            unreachable!()
        };
        let random: Vec<&Inst> = l.passes[0]
            .insts
            .iter()
            .map(|(_, i)| i)
            .filter(|i| matches!(i, Inst::Random { .. }))
            .collect();
        let [Inst::Random { seed, strides, .. }] = random[..] else {
            panic!("{random:?}")
        };
        assert_eq!((*seed, &strides[..]), (9, &[6, 1][..]));
    }
}

/// A concat is one kernel with a pass for each operand, which writes into
/// its part of the output. The elementwise ops that only the concat reads,
/// here the two halves of a rotation, are computed in its passes and get
/// no buffer.
#[test]
fn concat_computes_its_operands_in_place() {
    let g = text::parse(
        "input x: f32[4,6]\ninput c: f32[4,3]\n\
         %x = input(x) : f32[4,6]\n%c = input(c) : f32[4,3]\n\
         %x1 = slice(%x, start=[0,0], end=[4,3]) : f32[4,3]\n\
         %x2 = slice(%x, start=[0,3], end=[4,6]) : f32[4,3]\n\
         %a = mul(%x1, %c) : f32[4,3]\n%b = mul(%x2, %c) : f32[4,3]\n\
         %d = sub(%a, %b) : f32[4,3]\n%s = add(%b, %a) : f32[4,3]\n\
         %y = concat(%d, %s, axis=1) : f32[4,6]\n\
         output y = %y\n",
    )
    .unwrap();
    for target in [Target::Cpu, Target::Gpu] {
        let p = schedule_for(&g, target).unwrap();
        let kinds: Vec<BufKind> = p.buffers.iter().map(|b| b.kind).collect();
        assert_eq!(kinds, [BufKind::Input, BufKind::Input, BufKind::Temp]);
        let [k] = &p.kernels[..] else {
            panic!("{} kernels", p.kernels.len())
        };
        assert_eq!(k.writes(), [p.outputs[0].1]);
        let KernelBody::Loop(l) = &k.body else {
            unreachable!()
        };
        assert_eq!(
            (&l.outer[..], l.parallel, l.passes.len()),
            (&[4][..], true, 2)
        );
        for (pass, off) in l.passes.iter().zip([0, 3]) {
            assert_eq!(pass.inner, [3]);
            let [s] = &pass.stores[..] else {
                unreachable!()
            };
            assert_eq!(s.access.offset, off);
        }
    }
}

/// A pad computes the elementwise op that only it reads in its own
/// kernel.
#[test]
fn pad_computes_its_operand_in_place() {
    let g = text::parse(
        "input x: f32[4,3]\ninput c: f32[4,3]\n\
         %x = input(x) : f32[4,3]\n%c = input(c) : f32[4,3]\n\
         %a = mul(%x, %c) : f32[4,3]\n\
         %p = pad(%a, start=[0,3]) : f32[4,6]\n\
         %s = reduce_sum(%p, axes=[1]) : f32[4]\n\
         output s = %s\n",
    )
    .unwrap();
    for target in [Target::Cpu, Target::Gpu] {
        let p = schedule_for(&g, target).unwrap();
        let labels: Vec<&str> = p.kernels.iter().map(|k| &k.label[..]).collect();
        assert_eq!(labels, ["pad f32[4,6]", "reduce_sum f32[4]"], "{target:?}");
    }
}

/// The gradient of the halves that RoPE turns adds a pad of each half's
/// gradient. The add computes the pads in its own kernel. It has a pass
/// for each half that reads both gradients of that half and adds the
/// zeros of the other pads. No pad and no product gets a kernel or a
/// buffer.
#[test]
fn adds_compute_the_pads_they_read_in_place() {
    let g = text::parse(
        "input a: f32[4,3]\ninput b: f32[4,3]\ninput c: f32[4,3]\n\
         %a = input(a) : f32[4,3]\n%b = input(b) : f32[4,3]\n%c = input(c) : f32[4,3]\n\
         %a1 = mul(%a, %c) : f32[4,3]\n%b1 = mul(%b, %c) : f32[4,3]\n\
         %a2 = neg(%a) : f32[4,3]\n\
         %p1 = pad(%a1, start=[0,0]) : f32[4,6]\n%p2 = pad(%a2, start=[0,3]) : f32[4,6]\n\
         %p3 = pad(%b, start=[0,3]) : f32[4,6]\n%p4 = pad(%b1, start=[0,0]) : f32[4,6]\n\
         %s1 = add(%p1, %p2) : f32[4,6]\n%s2 = add(%s1, %p3) : f32[4,6]\n\
         %s = add(%s2, %p4) : f32[4,6]\n\
         output s = %s\n",
    )
    .unwrap();
    for target in [Target::Cpu, Target::Gpu] {
        let p = schedule_for(&g, target).unwrap();
        let kinds: Vec<BufKind> = p.buffers.iter().map(|b| b.kind).collect();
        assert_eq!(
            kinds,
            [
                BufKind::Input,
                BufKind::Input,
                BufKind::Input,
                BufKind::Temp
            ]
        );
        let [k] = &p.kernels[..] else {
            panic!("{} kernels", p.kernels.len())
        };
        assert_eq!(k.nodes.len(), 10);
        let KernelBody::Loop(l) = &k.body else {
            unreachable!()
        };
        assert_eq!((&l.outer[..], l.parallel), (&[4][..], true));
        let loads = |pass: &frugl_sched::Pass| {
            (pass.insts.iter())
                .filter_map(|(_, i)| match i {
                    Inst::Load(a) => Some(a.buf.0),
                    _ => None,
                })
                .collect::<Vec<_>>()
        };
        let zeros = |pass: &frugl_sched::Pass| {
            (pass.insts.iter())
                .filter(|(_, i)| *i == Inst::Const(0.0))
                .count()
        };
        let [lo, hi] = &l.passes[..] else {
            panic!("{} passes", l.passes.len())
        };
        assert_eq!((&lo.inner[..], &hi.inner[..]), (&[3][..], &[3][..]));
        assert_eq!(
            (lo.stores[0].access.offset, hi.stores[0].access.offset),
            (0, 3)
        );
        assert_eq!((loads(lo), zeros(lo)), (vec![0, 2, 1, 2], 2));
        assert_eq!((loads(hi), zeros(hi)), (vec![0, 1], 2));
    }
}

/// Pads cut an elementwise kernel on every axis where one starts or ends.
/// A pad of `[2,3]` at `[1,2]` in `[4,6]` and one at `[0,0]` give the
/// rows 0, 1, 2 and 3 and the columns 0..2, 2, 3..5 and 5: 16 boxes.
#[test]
fn pads_cut_a_kernel_on_each_axis() {
    let g = text::parse(
        "input y: f32[2,3]\n%y = input(y) : f32[2,3]\n\
         %a = pad(%y, start=[1,2]) : f32[4,6]\n%b = pad(%y, start=[0,0]) : f32[4,6]\n\
         %u = add(%a, %b) : f32[4,6]\n\
         output u = %u\n",
    )
    .unwrap();
    let p = schedule_for(&g, Target::Gpu).unwrap();
    let [k] = &p.kernels[..] else {
        panic!("{} kernels", p.kernels.len())
    };
    let KernelBody::Loop(l) = &k.body else {
        unreachable!()
    };
    assert!(l.outer.is_empty());
    let boxes: Vec<(isize, &[usize])> = (l.passes.iter())
        .map(|pass| (pass.stores[0].access.offset, &pass.inner[..]))
        .collect();
    let mut want = Vec::new();
    for (r, h) in [(0, 1), (1, 1), (2, 1), (3, 1)] {
        for (c, w) in [(0, 2), (2, 1), (3, 2), (5, 1)] {
            want.push(((r * 6 + c) as isize, vec![h, w]));
        }
    }
    let want: Vec<(isize, &[usize])> = want.iter().map(|(o, s)| (*o, &s[..])).collect();
    assert_eq!(boxes, want);
}

/// A pad that an update reads keeps its kernel: only a kernel with one
/// pass over the whole update can write it in place.
#[test]
fn updates_keep_their_pads() {
    let g = text::parse(
        "param w: f32[4,6] = zeros\ninput y: f32[4,3]\n\
         %w = param(w) : f32[4,6]\n%y = input(y) : f32[4,3]\n\
         %p = pad(%y, start=[0,3]) : f32[4,6]\n%u = sub(%w, %p) : f32[4,6]\n\
         update w = %u\n",
    )
    .unwrap();
    for target in [Target::Cpu, Target::Gpu] {
        let p = schedule_for(&g, target).unwrap();
        let labels: Vec<&str> = p.kernels.iter().map(|k| &k.label[..]).collect();
        assert_eq!(labels[..2], ["pad f32[4,6]", "sub f32[4,6]"], "{target:?}");
    }
}

/// The step of a model with a KV cache puts the key and value of its
/// position into the cache in place, one slot of it, instead of storing
/// the whole cache again.
#[test]
fn kv_cache_writes_only_the_slot_at_pos() {
    let g = text::parse(include_str!(
        "../../frugl-codegen-c/tests/graphs/kv_attention.fgir"
    ))
    .unwrap();
    for target in [Target::Cpu, Target::Gpu] {
        let p = schedule_for(&g, target).unwrap();
        let states: Vec<_> = (0..p.buffers.len())
            .map(|i| frugl_sched::BufferId(i as u32))
            .filter(|&b| p.buffer(b).kind == BufKind::State)
            .collect();
        assert_eq!(states.len(), 2);
        for s in states {
            let writers: Vec<&Arc<Kernel>> = p
                .kernels
                .iter()
                .filter(|k| k.writes().contains(&s))
                .collect();
            assert_eq!(writers.len(), 1, "{target:?}");
            let KernelBody::Loop(l) = &writers[0].body else {
                panic!("{target:?}: a GEMM writes the cache");
            };
            // One iteration per element of the slot: 2 heads of 4.
            assert_eq!(l.outer.iter().product::<usize>(), 8, "{target:?}");
            let store = &l.passes[0].stores[0];
            assert!(store.access.index.is_some(), "{target:?}");
        }
    }
}

/// The scaling and the mask of attention scores are computed in the loops
/// of the softmax that reads them, so they get no kernel and no buffer.
#[test]
fn softmax_computes_its_operand_in_place() {
    let g = text::parse(include_str!(
        "../../frugl-codegen-c/tests/graphs/kv_attention.fgir"
    ))
    .unwrap();
    for target in [Target::Cpu, Target::Gpu] {
        let p = schedule_for(&g, target).unwrap();
        let softmax: Vec<&Arc<Kernel>> = (p.kernels.iter())
            .filter(|k| k.label.contains("softmax"))
            .collect();
        let [k] = softmax[..] else {
            panic!("{target:?}: {} softmax kernels", softmax.len())
        };
        // It reads both halves of the scores as the GEMMs wrote them.
        let scores: Vec<_> = (gemms(&p).iter())
            .filter(|g| g.n == 8)
            .map(|g| g.c.buf)
            .collect();
        assert_eq!(scores.len(), 2, "{target:?}");
        assert!(scores.iter().all(|s| k.reads().contains(s)), "{target:?}");
        let KernelBody::Loop(l) = &k.body else {
            unreachable!()
        };
        let selects = |pass: &frugl_sched::Pass| {
            let is = |i: &Inst| matches!(i, Inst::Select(..));
            pass.insts.iter().filter(|(_, i)| is(i)).count()
        };
        let selects: Vec<usize> = l.passes.iter().map(selects).collect();
        assert_eq!(selects, [1, 1, 0], "{target:?}");
        // Each of its passes may stop at `pos`.
        let pos = p.inputs[3];
        for pass in &l.passes {
            assert_eq!(pass.limit.map(|l| (l.buf, l.offset)), Some((pos, 0)));
        }
        assert!(k.reads().contains(&pos), "{target:?}");
    }
}

/// The gradient of a cross entropy computes each exp once: the pass that
/// sums them keeps them in the output and the next pass divides them.
#[test]
fn cross_entropy_gradient_computes_each_exp_once() {
    let g = text::parse(include_str!("../../frugl-codegen-c/tests/graphs/xent.fgir")).unwrap();
    let p = schedule(&g).unwrap();
    let grads: Vec<&Arc<Kernel>> = (p.kernels.iter())
        .filter(|k| k.label.contains("softmax_xent_bwd"))
        .collect();
    assert!(!grads.is_empty());
    for k in grads {
        let KernelBody::Loop(l) = &k.body else {
            unreachable!()
        };
        let exps = |pass: &frugl_sched::Pass| {
            let is = |i: &Inst| matches!(i, Inst::Unary(frugl_ir::UnaryOp::Exp, _));
            pass.insts.iter().filter(|(_, i)| is(i)).count()
        };
        let exps: Vec<usize> = l.passes.iter().map(exps).collect();
        assert_eq!(exps.iter().sum::<usize>(), 1, "{}: {exps:?}", k.label);
    }
}

/// The exps that the gradient of a cross entropy keeps in its output are
/// never rounded there: the output is f32 with logits stored in f16 or
/// bf16, a gradient typed f16 or bf16 is rejected and the f16 operands of
/// CUDA get a copy, since the kernel reads its own output.
#[test]
fn cross_entropy_gradient_keeps_its_exps_in_f32() {
    let out_dtype = |p: &frugl_sched::KernelProgram| {
        let k = (p.kernels.iter())
            .find(|k| k.label.contains("softmax_xent_bwd"))
            .unwrap();
        let KernelBody::Loop(l) = &k.body else {
            unreachable!()
        };
        let stores: Vec<_> = l.passes.iter().flat_map(|pass| &pass.stores).collect();
        assert!(stores.len() >= 2);
        let buf = stores[0].access.buf;
        assert!(stores.iter().all(|s| s.access.buf == buf), "{}", k.label);
        p.buffer(buf).dtype
    };
    let graph = |logits: &str, grad: &str| {
        let src = format!(
            "param l: {logits}[16,6] = zeros\nparam w: f32[12,6] = zeros\n\
             input t: i32[16]\ninput d: f32[16]\n\
             %l = param(l) : {logits}[16,6]\n%f = cast(%l) : f32[16,6]\n\
             %t = input(t) : i32[16]\n%d = input(d) : f32[16]\n\
             %g = softmax_xent_bwd(%f, %t, %d, classes=6) : {grad}[16,6]\n\
             %w = param(w) : f32[12,6]\n%y = matmul(%g, %w, tb) : f32[16,12]\n\
             output y = %y\n"
        );
        text::parse(&src)
    };
    for logits in ["f16", "bf16"] {
        let g = graph(logits, "f32").unwrap();
        assert_eq!(out_dtype(&schedule(&g).unwrap()), DType::F32, "{logits}");
        // Every GEMM counts as large here, so this one reads f16 operands.
        let p = schedule_for(&g, Target::CudaF16 { least: 0 }).unwrap();
        assert_eq!(out_dtype(&p), DType::F32, "{logits}");
        assert!(p.buffers.iter().any(|b| b.name.ends_with(" in f16")));
        // The type checker of the IR or the scheduler refuses a gradient
        // that is stored narrow.
        let narrow = graph("f32", logits).map(|g| schedule(&g).is_err());
        assert!(narrow.unwrap_or(true), "{logits}");
    }
}

/// The loss keeps the maximum and the sum of the exps of a row, so the gradient
/// of the logits is one pass over them for CUDA, also if a budget computes them
/// again. Frozen weights of the head read it in f16, which that pass stores.
#[test]
fn the_gradient_of_the_logits_is_one_pass() {
    let graph = |logits: &str, head: &str, more: &str| {
        let src = format!(
            "param x: f32[16,32] = zeros\nparam w: {head}[6,32] = zeros\n\
             input t: i32[16]\ninput d: f32[16]\n\
             %x = param(x) : f32[16,32]\n%n = param(w) : {head}[6,32]\n\
             %w = cast(%n) : f32[6,32]\n\
             %t = input(t) : i32[16]\n%d = input(d) : f32[16]\n\
             %l = matmul(%x, %w, tb) : f32[16,6]\n\
             %o = softmax_xent(%l, %t, classes=6) : f32[16]\n\
             %again = matmul(%x, %w, tb) : f32[16,6] loc(\"\", phase=recompute)\n\
             %other = neg(%l) : f32[16,6] loc(\"\", phase=bwd)\n\
             %g = softmax_xent_bwd({logits}, %t, %d, classes=6) : f32[16,6] loc(\"\", phase=bwd)\n\
             %y = matmul(%g, %w) : f32[16,32] loc(\"\", phase=bwd)\n\
             output o = %o\noutput y = %y\n{more}"
        );
        text::parse(&src).unwrap()
    };
    // The passes over the classes and the dtype of the gradient.
    let grad = |g: &frugl_ir::Graph, target| {
        let p = schedule_for(g, target).unwrap();
        let k = (p.kernels.iter())
            .find(|k| k.label.contains("softmax_xent_bwd"))
            .unwrap();
        let KernelBody::Loop(l) = &k.body else {
            panic!("the gradient is a loop")
        };
        let passes = l.passes.iter().filter(|p| !p.inner.is_empty()).count();
        let store = l.passes.iter().flat_map(|p| &p.stores).next().unwrap();
        (passes, p.buffer(store.access.buf).dtype)
    };
    let cuda = Target::Cuda;
    for logits in ["%l", "%again"] {
        let of = |head| grad(&graph(logits, head, ""), cuda);
        assert_eq!(of("f16"), (1, DType::F16), "{logits}");
        assert_eq!(of("q4"), (1, DType::F16), "{logits}");
        assert_eq!(of("q8"), (1, DType::F32), "{logits}");
    }
    let of = |logits, more| grad(&graph(logits, "f16", more), cuda);
    // Another reader needs it in f32.
    assert_eq!(of("%l", "output g = %g\n"), (1, DType::F32));
    // The loss is of other logits.
    assert!(of("%other", "").0 > 1);
    assert!(grad(&graph("%l", "f16", ""), Target::Cpu).0 > 1);
}

/// A LoRA step stores what the matmuls of its heads multiply in f16 once no
/// kernel changes it any more. So a product that is added to such a value goes
/// into a copy, also if the matmul has its kernel by then.
#[test]
fn a_value_that_heads_read_in_f16_is_not_added_to() {
    let src = include_str!("add_to_half.fgir");
    let p = schedule_for(&text::parse(src).unwrap(), Target::Cuda).unwrap();
    let half = |b: &frugl_sched::BufferId| {
        let b = p.buffer(*b);
        b.kind == BufKind::Temp && b.dtype == DType::F16
    };
    let mut made = Vec::new();
    let mut read = 0;
    for k in &p.kernels {
        for b in k.reads().into_iter().filter(half) {
            assert!(made.contains(&b), "{} is read too early", p.buffer(b).name);
            read += 1;
        }
        made.extend(k.writes());
    }
    // Both products, with two values each that they read in f16.
    assert!(read >= 4, "{read}");
}

/// The weights that a GEMM of many rows unpacks get a copy in f16 while there
/// is room. A GEMM of few rows reads them as stored.
#[test]
fn weights_are_unpacked_once_into_the_room_there_is() {
    let g = |rows: usize| {
        let src = format!(
            "param v: q4[64,32] = zeros\nparam w: bf16[32,64] = zeros\n\
             input x: f32[{rows},32]\n%x = input(x) : f32[{rows},32]\n\
             %v = param(v) : q4[64,32]\n%vf = cast(%v) : f32[64,32]\n\
             %w = param(w) : bf16[32,64]\n%wf = cast(%w) : f32[32,64]\n\
             %y = matmul(%x, %vf, tb) : f32[{rows},64]\n\
             %z = matmul(%y, %wf, tb) : f32[{rows},32]\noutput z = %z\n"
        );
        schedule_for(&text::parse(&src).unwrap(), Target::Cuda).unwrap()
    };
    let bytes = 2 * 64 * 32;
    for (rows, room, copies) in [(9, 2 * bytes, 2), (9, 2 * bytes - 1, 1), (8, 1 << 20, 0)] {
        let mut p = g(rows);
        assert_eq!(frugl_sched::unpack(&mut p, room, 64), copies * bytes);
        let read = p.kernels.iter().filter(|k| match &k.body {
            KernelBody::Gemm(g) => p.buffer(g.b.buf).kind == BufKind::Copy,
            _ => false,
        });
        assert_eq!(
            (read.count() as u64, p.refresh.len() as u64),
            (copies, copies)
        );
    }
}

/// A copy of a weight holds it with its LoRA update added, whose two GEMMs go
/// away. They stay without room for the copy and where something else reads
/// what the first of them computes.
#[test]
fn a_copy_of_a_weight_has_its_lora_update_added() {
    let src = "param w: q4[2,64,32] = zeros\nparam a: f32[2,4,32] = zeros\n\
        param b: f32[2,64,4] = zeros\ninput x: f32[9,32]\n%x = input(x) : f32[9,32]\n\
        %w = param(w) : q4[2,64,32]\n%wf = cast(%w) : f32[2,64,32]\n\
        %a = param(a) : f32[2,4,32]\n%b = param(b) : f32[2,64,4]\n\
        %w1 = slice(%wf, start=[1,0,0], end=[2,64,32]) : f32[1,64,32]\n\
        %a1 = slice(%a, start=[1,0,0], end=[2,4,32]) : f32[1,4,32]\n\
        %b1 = slice(%b, start=[1,0,0], end=[2,64,4]) : f32[1,64,4]\n\
        %wm = reshape(%w1) : f32[64,32]\n%am = reshape(%a1) : f32[4,32]\n\
        %bm = reshape(%b1) : f32[64,4]\n%y = matmul(%x, %wm, tb) : f32[9,64]\n\
        %t = matmul(%x, %am, tb) : f32[9,4]\n%u = matmul(%t, %bm, tb) : f32[9,64]\n\
        %two = const(2.0) : f32[9,64]\n%s = mul(%u, %two) : f32[9,64]\n\
        %z = add(%y, %s) : f32[9,64]\noutput z = %z\n";
    let read = format!("{src}output t = %t\n");
    // One matrix of the two that `w` holds.
    let bytes = 2 * 64 * 32;
    let cases = [(src, bytes, 1), (src, bytes - 1, 3), (&read, bytes, 3)];
    for (src, room, left) in cases {
        let mut p = schedule_for(&text::parse(src).unwrap(), Target::Cuda).unwrap();
        assert_eq!(gemms(&p).len(), 3);
        let taken = frugl_sched::unpack(&mut p, room, 64);
        assert_eq!((taken == bytes, gemms(&p).len()), (room == bytes, left));
    }
}

/// For CUDA a matmul that only an add reads, as it is or times a constant,
/// adds its products to the other operand where a GEMM stored it. A CPU
/// keeps the add, whose rounding the interpreter has, and so does Metal.
#[test]
fn a_gemm_adds_its_products_to_a_stored_sum() {
    let g = text::parse(
        r#"
param w: f32[5,4] = zeros
param a: f32[2,4] = zeros
param b: f32[5,2] = zeros
input x: f32[3,4]
input r: f32[3,5]
%w = param(w) : f32[5,4]
%a = param(a) : f32[2,4]
%b = param(b) : f32[5,2]
%x = input(x) : f32[3,4]
%r = input(r) : f32[3,5]
%base = matmul(%x, %w, tb) : f32[3,5]
%down = matmul(%x, %a, tb) : f32[3,2]
%up = matmul(%down, %b, tb) : f32[3,5]
%two = const(2.0) : f32[3,5]
%scaled = mul(%up, %two) : f32[3,5]
%y = add(%base, %scaled) : f32[3,5]
%more = matmul(%x, %w, tb) : f32[3,5]
%z = add(%more, %y) : f32[3,5]
%s = add(%z, %r) : f32[3,5]
%kept = matmul(%x, %w, tb) : f32[3,5]
%last = matmul(%x, %w, tb) : f32[3,5]
%t = add(%s, %last) : f32[3,5]
%u = add(%kept, %t) : f32[3,5]
output u = %u
output kept = %kept
"#,
    )
    .unwrap();
    let scales = |p: &frugl_sched::KernelProgram| -> Vec<(f32, f32)> {
        gemms(p).iter().map(|g| (g.alpha, g.beta)).collect()
    };
    let adds = |p: &frugl_sched::KernelProgram| {
        let add = |k: &&Arc<Kernel>| k.label.starts_with("add");
        p.kernels.iter().filter(add).count()
    };
    let cpu = schedule(&g).unwrap();
    assert_eq!(scales(&cpu), [(1.0, 0.0); 6]);
    let metal = schedule_for(&g, Target::Gpu).unwrap();
    assert_eq!(scales(&metal), [(1.0, 0.0); 6]);
    assert_eq!(
        (adds(&metal), metal.kernels.len()),
        (adds(&cpu), cpu.kernels.len())
    );

    let p = schedule_for(&g, Target::Cuda).unwrap();
    let gs = gemms(&p);
    // `base` and `down`, then `up` and `more` add to `base`.
    assert_eq!(
        scales(&p)[..4],
        [(1.0, 0.0), (1.0, 0.0), (2.0, 1.0), (1.0, 1.0)]
    );
    assert_eq!(gs[2].c.buf, gs[0].c.buf);
    assert_eq!(gs[3].c.buf, gs[0].c.buf);
    // `s` adds an input. `t` adds `last` to `s`, which no GEMM stored, and
    // `u` adds to `kept`, which is also an output.
    assert_eq!(scales(&p)[4..], [(1.0, 0.0); 2]);
    assert_eq!(adds(&p), 1);
    assert!(p.kernels.iter().all(|k| !k.label.starts_with("mul")));
}

/// For CUDA a value times a constant that only matmuls read is not
/// stored: their GEMMs read the value and scale their products. A CPU and
/// Metal store it.
#[test]
fn gemms_scale_their_products_by_a_constant_of_an_operand() {
    let g = text::parse(
        r#"
param a: f32[2,4] = zeros
input x: f32[3,4]
input h: f32[3,2]
%a = param(a) : f32[2,4]
%x = input(x) : f32[3,4]
%h = input(h) : f32[3,2]
%two = const(2.0) : f32[3,4]
%g = mul(%two, %x) : f32[3,4]
%down = matmul(%g, %a, tb) : f32[3,2]
%grad = matmul(%h, %g, ta) : f32[2,4]
%half = const(0.5) : f32[3,2]
%e = mul(%h, %half) : f32[3,2]
%both = matmul(%e, %g, ta) : f32[2,4]
%f = exp(%e) : f32[3,2]
output down = %down
output grad = %grad
output both = %both
output f = %f
"#,
    )
    .unwrap();
    let muls = |p: &frugl_sched::KernelProgram| {
        let mul = |k: &&Arc<Kernel>| k.label.starts_with("mul");
        p.kernels.iter().filter(mul).count()
    };
    let cpu = schedule(&g).unwrap();
    assert!(gemms(&cpu).iter().all(|g| g.alpha == 1.0));
    assert_eq!(muls(&cpu), 2);
    let metal = schedule_for(&g, Target::Gpu).unwrap();
    assert!(gemms(&metal).iter().all(|g| g.alpha == 1.0));
    assert_eq!((muls(&metal), metal.kernels.len()), (2, cpu.kernels.len()));

    let p = schedule_for(&g, Target::Cuda).unwrap();
    let gs = gemms(&p);
    // `g` is `x` times 2 for each GEMM. `e` is stored, since `f` reads it.
    assert_eq!(gs.iter().map(|g| g.alpha).collect::<Vec<_>>(), [2.0; 3]);
    assert_eq!(p.buffer(gs[0].a.buf).kind, BufKind::Input);
    assert_eq!(p.buffer(gs[1].b.buf).kind, BufKind::Input);
    assert_eq!(p.buffer(gs[2].a.buf).kind, BufKind::Temp);
    assert_eq!(muls(&p), 1);
}

/// With values in f16 the loop that makes a forward value stores it so, if
/// only matmuls read it. Both matmuls that read a gradient read one copy of
/// it, with one scale. A step without a matmul that large is the step of
/// `Target::Cuda`.
#[test]
fn large_gemms_share_their_operands_in_f16() {
    let g = text::parse(
        r#"
param w: f32[12,32] = zeros
input x: f32[16,32]
%w = param(w) : f32[12,32]
%x = input(x) : f32[16,32]
%h = exp(%x) : f32[16,32]
%y = matmul(%h, %w, tb) : f32[16,12]
%d = tanh(%y) : f32[16,12] loc("", phase=bwd)
%gx = matmul(%d, %w) : f32[16,32] loc("", phase=bwd)
%gw = matmul(%d, %h, ta) : f32[12,32] loc("", phase=bwd)
output gx = %gx
output gw = %gw
"#,
    )
    .unwrap();
    let cuda = schedule_for(&g, Target::Cuda).unwrap();
    let products = 16 * 12 * 32;
    let least = |n| schedule_for(&g, Target::CudaF16 { least: n }).unwrap();
    assert_eq!(least(products + 1), cuda);
    let p = least(products);
    let gs = gemms(&p);
    let [y, gx, gw] = &gs[..] else {
        panic!("{} GEMMs", gs.len())
    };
    for g in &gs {
        assert_eq!(
            [g.a.dtype, g.b.dtype, g.c.dtype],
            [DType::F16, DType::F16, DType::F32]
        );
    }
    // The kernel of `h` stores the buffer that it stored in f32.
    assert_eq!(y.a.buf, gemms(&cuda)[0].a.buf);
    assert_eq!((gw.b.buf, p.buffer(y.a.buf).dtype), (y.a.buf, DType::F16));
    // `d` has a copy, whose scale the factors of both GEMMs make up for.
    assert_eq!((gx.a.buf, gx.factors), (gw.a.buf, gw.factors));
    assert_ne!(gx.factors, y.factors);
    let d = gemms(&cuda)[1].a.buf;
    assert_eq!(
        [d, gx.a.buf].map(|b| p.buffer(b).dtype),
        [DType::F32, DType::F16]
    );
    // The kernel that makes `d` runs one thread per element as before.
    let maker = |p: &frugl_sched::KernelProgram| {
        let k = p.kernels.iter().find(|k| k.writes().contains(&d));
        k.unwrap().body.clone()
    };
    assert_eq!(maker(&p), maker(&cuda));
    let checked = p.kernels.iter().flat_map(|k| match &k.body {
        KernelBody::Loop(l) => l.passes.iter().flat_map(|pass| &pass.stores).collect(),
        KernelBody::Gemm(_)
        | KernelBody::Conv(_)
        | KernelBody::Fetch(_)
        | KernelBody::Attention(_)
        | KernelBody::Masked(_) => Vec::new(),
    });
    for s in checked {
        let half = p.buffer(s.access.buf).dtype == DType::F16;
        assert_eq!(s.checked, half);
    }
}

/// A sum over the leading axes of a product, as the gradient of a norm's
/// weight is, reads the product's operands in memory order and adds each
/// element into its column, as it does for a stored value.
#[test]
fn column_sums_of_fused_values_read_memory_in_order() {
    let g = text::parse(
        "input x: f32[4,3,5]\ninput w: f32[5]\n%x = input(x) : f32[4,3,5]\n\
         %w = input(w) : f32[5]\n%b = broadcast(%w) : f32[4,3,5]\n\
         %m = mul(%x, %b) : f32[4,3,5]\n%s = reduce_sum(%m, axes=[0,1]) : f32[5]\n\
         output s = %s\n",
    )
    .unwrap();
    let p = schedule(&g).unwrap();
    assert_eq!(labels(&p), ["reduce_sum f32[5]"]);
    let KernelBody::Loop(l) = &p.kernels[0].body else {
        panic!("a loop kernel")
    };
    assert!(l.outer.is_empty());
    assert_eq!(l.passes[1].inner, [4, 3, 5]);
    assert!(l.passes[1].stores[0].accumulate);
}

/// With several kept axes such a sum stays a parallel loop over its outputs,
/// which the C backend computes side by side.
#[test]
fn sums_of_fused_planes_stay_parallel() {
    let g = text::parse(
        "input x: f32[4,3,5]\n%x = input(x) : f32[4,3,5]\n%m = mul(%x, %x) : f32[4,3,5]\n\
         %s = reduce_sum(%m, axes=[0]) : f32[3,5]\noutput s = %s\n",
    )
    .unwrap();
    let p = schedule(&g).unwrap();
    let KernelBody::Loop(l) = &p.kernels[0].body else {
        panic!("a loop kernel")
    };
    assert_eq!(l.outer, [3, 5]);
    assert!(l.parallel);
}

/// A sum over the last axis of a value that reads one number for each row,
/// as the sum of squares around a row's mean does, stays a loop over the
/// rows. Summing it by columns would stride through the rows.
#[test]
fn row_sums_with_a_value_of_each_row_stay_parallel() {
    let g = text::parse(
        "input x: f32[4,5]\ninput m: f32[4,1]\n%x = input(x) : f32[4,5]\n\
         %m = input(m) : f32[4,1]\n%b = broadcast(%m) : f32[4,5]\n\
         %d = sub(%x, %b) : f32[4,5]\n%q = mul(%d, %d) : f32[4,5]\n\
         %s = reduce_sum(%q, axes=[1], keep) : f32[4,1]\noutput s = %s\n",
    )
    .unwrap();
    let p = schedule(&g).unwrap();
    let KernelBody::Loop(l) = &p.kernels[0].body else {
        panic!("a loop kernel")
    };
    assert_eq!(l.outer, [4]);
    assert_eq!(l.passes[0].inner, [5]);
    assert!(l.parallel);
}

/// A sum over the first axis of a product of a column and a row goes by
/// columns: each output adds its values next to those of the others. One
/// over the last axis goes by rows on all threads.
#[test]
fn sums_of_a_broadcast_product_follow_the_last_axis() {
    let sum = |axis: usize, n: usize| {
        let g = text::parse(&format!(
            "input a: f32[4,1]\ninput b: f32[1,5]\n%a = input(a) : f32[4,1]\n\
             %b = input(b) : f32[1,5]\n%c = broadcast(%a) : f32[4,5]\n\
             %d = broadcast(%b) : f32[4,5]\n%q = mul(%c, %d) : f32[4,5]\n\
             %s = reduce_sum(%q, axes=[{axis}]) : f32[{n}]\noutput s = %s\n"
        ))
        .unwrap();
        let p = schedule(&g).unwrap();
        let KernelBody::Loop(l) = &p.kernels[0].body else {
            panic!("a loop kernel")
        };
        (l.passes.last().unwrap().inner.clone(), l.parallel)
    };
    assert_eq!(sum(0, 5), (vec![4, 5], false));
    assert_eq!(sum(1, 4), (vec![], true));
}

fn labels(p: &frugl_sched::KernelProgram) -> Vec<&str> {
    p.kernels.iter().map(|k| &k.label[..]).collect()
}

/// On a GPU the groups of query heads that read one value head share it in
/// a matmul whose A has to be copied: the copy of A has the rows of a group
/// next to each other. A CPU copies B for each group.
#[test]
fn groups_share_b_when_a_is_copied() {
    let g = text::parse(
        "input o: f32[2,3,2,2,4]\ninput v: f32[2,2,1,5,4]\n\
         %o = input(o) : f32[2,3,2,2,4]\n%v = input(v) : f32[2,2,1,5,4]\n\
         %a = permute(%o, perm=[0,2,3,1,4]) : f32[2,2,2,3,4]\n\
         %b = broadcast(%v) : f32[2,2,2,5,4]\n\
         %s = matmul(%a, %b, tb) : f32[2,2,2,3,5]\noutput s = %s\n",
    )
    .unwrap();
    let cpu = schedule(&g).unwrap();
    let copy = "copy f32[2,2,2,3,4] for matmul";
    let both = [copy, "copy f32[2,2,2,5,4] for matmul"];
    assert_eq!(labels(&cpu)[..2], both);
    assert_eq!((gemms(&cpu)[0].batch, gemms(&cpu)[0].m), (8, 3));

    for target in [Target::Gpu, Target::Cuda] {
        let p = schedule_for(&g, target).unwrap();
        assert_eq!(labels(&p), [copy, "matmul f32[2,2,2,3,5]"]);
        let gemm = gemms(&p)[0];
        assert_eq!((gemm.batch, gemm.m), (4, 6));
        assert_eq!(p.buffer(gemm.b.buf).kind, BufKind::Input);
    }
}

/// Two matmuls that read the same heads of a value copy them once on a GPU.
/// They copy them twice if something else reads the value after the first
/// copy, since the copy would then take memory besides it for longer.
#[test]
fn a_copy_is_made_once() {
    let graph = |last: &str| {
        text::parse(&format!(
            "input x: f32[6,8]\ninput w: f32[8,8]\ninput p: f32[2,2,3,3]\n\
             %x = input(x) : f32[6,8]\n%w = input(w) : f32[8,8]\n\
             %p = input(p) : f32[2,2,3,3]\n%y = matmul(%x, %w) : f32[6,8]\n\
             %r = reshape(%y) : f32[2,3,2,4]\n\
             %h = permute(%r, perm=[0,2,1,3]) : f32[2,2,3,4]\n\
             %s = matmul(%h, %h, tb) : f32[2,2,3,3]\n\
             %o = matmul(%p, %h, ta) : f32[2,2,3,4]\n{last}\
             output s = %s\noutput o = %o\n"
        ))
        .unwrap()
    };
    let copies = |g, target| {
        let p = schedule_for(g, target).unwrap();
        labels(&p).iter().filter(|l| l.starts_with("copy")).count()
    };
    let (g, kept) = (graph(""), graph("%e = exp(%y) : f32[6,8]\noutput e = %e\n"));
    let output = graph("output h = %h\n");
    assert_eq!(copies(&g, Target::Cpu), 3);
    for target in [Target::Gpu, Target::Cuda] {
        assert_eq!(copies(&g, target), 1);
        let p = schedule_for(&g, target).unwrap();
        let gs = gemms(&p);
        assert_eq!((gs[1].a.buf, gs[2].b.buf), (gs[1].b.buf, gs[1].b.buf));
        assert_eq!(copies(&kept, target), 3);
        // The caller reads the copy of an output, so it stays.
        let p = schedule_for(&output, target).unwrap();
        for (name, b) in &p.outputs {
            assert!(p.kernels.iter().any(|k| k.writes().contains(b)), "{name}");
        }
    }
}

/// On a GPU a loop kernel stores a value where the only reader of it, a
/// copy in another order, would put it. A value with another reader is
/// stored as it is, as is one whose loops do not walk the axes that the
/// copy puts in another order.
#[test]
fn a_kernel_stores_in_the_order_of_a_copy() {
    let graph = |flat: bool, last: &str| {
        let e = match flat {
            true => "%f = reshape(%x) : f32[24]\n%g = exp(%f) : f32[24]\n%e = reshape(%g)",
            false => "%e = exp(%x)",
        };
        text::parse(&format!(
            "input x: f32[2,3,4]\ninput w: f32[8,2]\n%x = input(x) : f32[2,3,4]\n\
             %w = input(w) : f32[8,2]\n{e} : f32[2,3,4]\n\
             %t = permute(%e, perm=[1,0,2]) : f32[3,2,4]\n%r = reshape(%t) : f32[3,8]\n\
             %y = matmul(%r, %w) : f32[3,2]\n{last}output y = %y\n"
        ))
        .unwrap()
    };
    let copy = "copy f32[3,2,4] for reshape";
    let g = graph(false, "");
    let cpu = schedule(&g).unwrap();
    assert_eq!(labels(&cpu), ["exp f32[2,3,4]", copy, "matmul f32[3,2]"]);
    for target in [Target::Gpu, Target::Cuda] {
        let p = schedule_for(&g, target).unwrap();
        assert_eq!(labels(&p), ["exp f32[2,3,4]", "matmul f32[3,2]"]);
        let KernelBody::Loop(l) = &p.kernels[0].body else {
            unreachable!()
        };
        let store = &l.passes[0].stores[0].access;
        assert_eq!((store.offset, &store.strides[..]), (0, &[4, 8, 1][..]));
        assert_eq!(store.buf, gemms(&p)[0].a.buf);

        for g in [graph(false, "output e = %e\n"), graph(true, "")] {
            let p = schedule_for(&g, target).unwrap();
            assert!(labels(&p).contains(&copy));
        }
    }
}

/// On a GPU the mask and the scale of attention scores are computed in the
/// softmax and those of its gradient in the kernel of the gradient, which
/// sums over each row first. A CPU runs a kernel for each op that is not
/// elementwise.
#[test]
fn a_softmax_and_its_gradient_compute_their_masks() {
    let graph = |first: &str, last: &str| {
        text::parse(&format!(
            "input s: f32[2,4,4]\ninput dy: f32[2,4,4]\n%s = input(s) : f32[2,4,4]\n\
             %dy = input(dy) : f32[2,4,4]\n%c = const(0.3) : f32[2,4,4]\n\
             {first}%e = mul(%s, %c) : f32[2,4,4]\n\
             %m = causal_mask(%e, fill=-inf) : f32[2,4,4]\n\
             %y = softmax(%m) : f32[2,4,4]\n\
             %g = softmax_bwd(%y, %dy) : f32[2,4,4]\n\
             %h = causal_mask(%g, fill=0.0) : f32[2,4,4]\n\
             {last}output y = %y\noutput o = %o\n"
        ))
        .unwrap()
    };
    let ty = "f32[2,4,4]";
    let g = graph("", "%o = mul(%h, %c) : f32[2,4,4]\n");
    let cpu = schedule(&g).unwrap();
    let ops = [
        "causal_mask",
        "softmax",
        "softmax_bwd",
        "causal_mask",
        "mul",
    ];
    assert_eq!(labels(&cpu), ops.map(|op| format!("{op} {ty}")));
    for target in [Target::Gpu, Target::Cuda] {
        let p = schedule_for(&g, target).unwrap();
        assert_eq!(
            labels(&p),
            ["softmax", "softmax_bwd+causal_mask+mul"].map(|op| format!("{op} {ty}"))
        );
        let KernelBody::Loop(l) = &p.kernels[1].body else {
            unreachable!()
        };
        assert_eq!((&l.outer[..], l.passes.len()), (&[2, 4][..], 2));
        assert_eq!(l.passes[0].reductions.len(), 1);
        assert_eq!((l.passes[0].stores.len(), l.passes[1].stores.len()), (0, 1));

        // A mask that is read last has the kernel.
        let p = schedule_for(&graph("", "%o = reshape(%h) : f32[2,4,4]\n"), target).unwrap();
        assert_eq!(labels(&p)[1], format!("softmax_bwd+causal_mask {ty}"));

        // Two kernels read this gradient, so it is stored.
        let two = "%o = mul(%h, %c) : f32[2,4,4]\n%z = reduce_sum(%g, axes=[0]) : f32[4,4]\n\
               output z = %z\n";
        let p = schedule_for(&graph("", two), target).unwrap();
        assert_eq!(labels(&p)[1], format!("softmax_bwd {ty}"));

        // The passes of a kernel with a pad do not cover whole rows, whether
        // the pad comes before the mask or after it.
        let pad = "%b = slice(%s, start=[0,0,0], end=[2,4,2]) : f32[2,4,2]\n\
               %q = pad(%b, start=[0,0,1]) : f32[2,4,4]\n";
        let add = "%o = add(%h, %q) : f32[2,4,4]\n";
        // A gradient that no mask reads and a mask without a gradient.
        let own = "%u = softmax_bwd(%y, %dy) : f32[2,4,4]\n";
        let mask = "%u = causal_mask(%dy, fill=0.0) : f32[2,4,4]\n";
        let sum = "%o = add(%u, %q) : f32[2,4,4]\n";
        for (first, last) in [
            (pad, add.to_string()),
            ("", [pad, add].concat()),
            (pad, [own, sum].concat()),
            (pad, [mask, sum].concat()),
            ("", [own, pad, sum].concat()),
        ] {
            let p = schedule_for(&graph(first, &last), target).unwrap();
            let rows = |l: &str| l.contains("mask") || l.contains("softmax_bwd");
            let fused = |l: &&str| l.contains("pad") && rows(l);
            assert_eq!(labels(&p).iter().filter(|l| fused(l)).count(), 0);
        }
    }
}

/// A gather whose matrices a matmul reads in place is stored if it is an
/// output too.
#[test]
fn picked_matrices_that_are_an_output_are_stored() {
    let g = text::parse(
        "input t: f32[3,2,2]\ninput i: i32[2]\ninput x: f32[2,1,2]\n\
         %t = input(t) : f32[3,2,2]\n%i = input(i) : i32[2]\n%x = input(x) : f32[2,1,2]\n\
         %g = gather(%t, %i, axis=0) : f32[2,2,2]\n%y = matmul(%x, %g) : f32[2,1,2]\n\
         output y = %y\noutput g = %g\n",
    )
    .unwrap();
    let p = schedule(&g).unwrap();
    assert_eq!(labels(&p), ["gather f32[2,2,2]", "matmul f32[2,1,2]"]);
}

/// On a GPU a sum over a few stored elements is added up in the one
/// elementwise kernel that reads it, also as a view with other dims of
/// size 1. A longer sum, one of computed values and one that two kernels
/// read keep their kernels.
#[test]
fn short_sums_are_computed_where_they_are_read() {
    let graph = |n: usize, x: &str, last: &str| {
        text::parse(&format!(
            "input a: f32[3,{n},5]\ninput b: f32[3,1,5]\n%a = input(a) : f32[3,{n},5]\n\
             %b = input(b) : f32[3,1,5]\n%x = {x} : f32[3,{n},5]\n\
             %s = reduce_sum(%x, axes=[1]) : f32[3,5]\n\
             %r = reshape(%s) : f32[3,1,5]\n%y = mul(%r, %b) : f32[3,1,5]\n\
             {last}output y = %y\n"
        ))
        .unwrap()
    };
    let view = |n| format!("slice(%a, start=[0,0,0], end=[3,{n},5])");
    let g = graph(2, &view(2), "");
    let sum = "reduce_sum f32[3,5]";
    let cpu = schedule(&g).unwrap();
    assert_eq!(labels(&cpu), [sum, "mul f32[3,1,5]"]);
    for target in [Target::Gpu, Target::Cuda] {
        let p = schedule_for(&g, target).unwrap();
        assert_eq!(labels(&p), ["reduce_sum+mul f32[3,1,5]"]);
        let KernelBody::Loop(l) = &p.kernels[0].body else {
            unreachable!()
        };
        let loads: Vec<(u32, isize)> = (l.passes[0].insts.iter())
            .filter_map(|(_, i)| match i {
                Inst::Load(a) => Some((a.buf.0, a.offset)),
                _ => None,
            })
            .collect();
        assert_eq!(loads, [(0, 0), (0, 5), (1, 0)]);

        for g in [
            graph(9, &view(9), ""),
            graph(2, "exp(%a)", ""),
            graph(2, &view(2), "output s = %s\n"),
        ] {
            let p = schedule_for(&g, target).unwrap();
            assert!(
                labels(&p).iter().any(|l| l.ends_with(sum)),
                "{:?}",
                labels(&p)
            );
        }
    }
}

/// Two adapters that read the same value and their backward pass (see the
/// graph). For an NVIDIA GPU the two products with their first matrices
/// are one GEMM with the matrices copied one below the other, and so are
/// the two gradients of those matrices and the two parts of the gradient
/// of the value, which that GEMM adds to the part that another GEMM
/// stored. The two gradients of the products are stored side by side by
/// their own GEMMs. Other targets keep a GEMM for each matmul.
#[test]
fn matmuls_of_one_value_with_trained_matrices_are_joined_for_cuda() {
    let g = text::parse(include_str!(
        "../../frugl-codegen-cuda/tests/graphs/joined_matmuls.fgir"
    ))
    .unwrap();
    for target in [Target::Cpu, Target::Gpu] {
        let p = schedule_for(&g, target).unwrap();
        assert_eq!(gemms(&p).len(), 12, "{target:?}");
    }
    let p = schedule_for(&g, Target::Cuda).unwrap();
    let labels: Vec<&str> = p.kernels.iter().map(|k| k.label.as_str()).collect();
    assert_eq!(
        labels[..11],
        [
            "copy f32[2,8] for matmul",
            "copy f32[3,8] for matmul",
            "matmul f32[2,4,5]",
            "matmul f32[2,4,5]",
            "matmul f32[2,4,5]",
            "matmul f32[2,4,3]",
            "matmul f32[5,3]",
            "matmul f32[2,4,2]",
            "matmul f32[5,8]",
            "matmul f32[2,4,8]",
            "matmul f32[2,4,8]",
        ],
    );
    assert!(labels[11..].iter().all(|l| !l.starts_with("matmul")));
    assert!(labels.iter().all(|l| !l.ends_with("for reshape")));
    let gs = gemms(&p);
    let name = |b: frugl_sched::BufferId| p.buffer(b).name.as_str();
    // x @ [a1; a2].T: 8 rows of x and the 5 rows of both matrices.
    let down = gs[0];
    assert_eq!((down.m, down.n, down.k, down.tb), (8, 5, 8, true));
    assert_eq!(
        (name(down.b.buf), name(down.c.buf)),
        ("join0.matrices", "join0.down")
    );
    // Each second product reads its columns of the joined result.
    for (up, at, k) in [(gs[1], 0, 2), (gs[2], 2, 3)] {
        assert_eq!(name(up.a.buf), "join0.down");
        assert_eq!((up.a.offset, up.a.ld, up.k), (at, 5, k));
    }
    // The gradients of the products are the columns of one buffer.
    for (dy, at, n) in [(gs[3], 2, 3), (gs[5], 0, 2)] {
        assert_eq!(name(dy.c.buf), "join0.grads");
        assert_eq!((dy.c.offset, dy.c.ld, dy.n, dy.m), (at, 5, n, 8));
    }
    // db2 reads the columns of y2 with their leading dims folded.
    assert_eq!(
        (name(gs[4].b.buf), gs[4].b.offset, gs[4].b.ld),
        ("join0.down", 2, 5)
    );
    // [dy1 dy2].T @ x, whose rows are da1 and da2.
    let weight = gs[6];
    assert_eq!((weight.m, weight.n, weight.k, weight.ta), (5, 8, 8, true));
    assert_eq!(
        (name(weight.a.buf), name(weight.c.buf)),
        ("join0.grads", "join0.weight")
    );
    // [dy1 dy2] @ [a1; a2], the sum of dx1 and dx2, added to dx0 where
    // its GEMM stored it.
    let (part, input) = (gs[7], gs[8]);
    assert_eq!((part.beta, input.beta), (0.0, 1.0));
    assert_eq!(input.c.buf, part.c.buf);
    assert_eq!((input.m, input.n, input.k), (8, 8, 5));
    assert_eq!(
        (name(input.a.buf), name(input.b.buf)),
        ("join0.grads", "join0.matrices")
    );
    assert!(!input.ta && !input.tb);
}

/// The parts of the gradient of the value are one GEMM only if nothing but
/// their sum reads them, and the gradients of the matrices only if every
/// reader comes after the last of them. Matrices with more rows together
/// than columns are not joined at all.
#[test]
fn matmuls_are_joined_only_where_the_results_stay_the_same() {
    let src = include_str!("../../frugl-codegen-cuda/tests/graphs/joined_matmuls.fgir");
    let count = |src: &str| {
        let g = text::parse(src).unwrap();
        g.validate().unwrap();
        gemms(&schedule_for(&g, Target::Cuda).unwrap()).len()
    };
    assert_eq!(count(src), 9);
    // dx2 has a reader other than the sum.
    let read = src.replace("output u1 = %u1", "output u1 = %u1\noutput dx2 = %dx2");
    assert_eq!(count(&read), 10);
    // da2 is read before da1 is computed.
    let (scale, scaled) = (
        "%s2 = const(0.25) : f32[3,8]\n",
        "%e2 = mul(%da2, %s2) : f32[3,8]\n",
    );
    let early = src
        .replace(scale, "")
        .replace(scaled, "")
        .replace("%dy1 = matmul", &format!("{scale}{scaled}%dy1 = matmul"));
    assert_eq!(count(&early), 11);
    // Two products read dy1, which has one place.
    let twice = src.replace(
        "%w = param(w)",
        "%dz = matmul(%d1, %x1, ta) : f32[2,8]\n%w = param(w)",
    );
    let twice = twice.replace("output da1 = %da1", "output da1 = %da1\noutput dz = %dz");
    assert_eq!(count(&twice), 12);
    // Matrices of 6 and 3 rows have more rows than their 8 columns.
    let tall = src
        .replace("f32[2,8]", "f32[6,8]")
        .replace("f32[5,2]", "f32[5,6]")
        .replace("f32[2,4,2]", "f32[2,4,6]")
        .replace("f32[8,2]", "f32[8,6]");
    assert_eq!(count(&tall), 12);
}

/// Each tensor is within its own limit but not all of them together.
#[test]
fn buffers_that_no_computer_can_address_are_an_error() {
    let n = 1usize << 60;
    let graph = |names: &[&str]| {
        let mut src = String::new();
        for p in names {
            src += &format!("param {p}: f32[{n}] = zeros\n%{p} = param({p}) : f32[{n}]\n");
            src += &format!("%s{p} = reduce_sum(%{p}, axes=[0]) : f32[]\noutput {p} = %s{p}\n");
        }
        text::parse(&src).unwrap()
    };
    let targets = [
        Target::Cpu,
        Target::Gpu,
        Target::Cuda,
        Target::CudaF16 { least: 1 },
    ];
    for target in targets {
        // Four wrap around to 0 in 64 bits.
        for names in [&["a", "b"][..], &["a", "b", "c", "d"]] {
            assert_eq!(
                schedule_for(&graph(names), target).unwrap_err().0,
                "the program needs more memory than a computer can address"
            );
        }
        let p = schedule_for(&graph(&["a"]), target).unwrap();
        assert_eq!(Layout::no_reuse(&p).persistent_bytes, 1 << 62);
    }
}

/// Metal says so instead of running kernels that no one has tested there.
#[test]
fn metal_refuses_conv2d() {
    let g = text::parse(
        "input x: f32[1,1,4,4]\ninput w: f32[1,1,3,3]\n\
         %x = input(x) : f32[1,1,4,4]\n%w = input(w) : f32[1,1,3,3]\n\
         %y = conv2d(%x, %w, stride=1) : f32[1,1,2,2]\noutput y = %y\n",
    )
    .unwrap();
    assert!(schedule_for(&g, Target::Cuda).is_ok());
    let e = schedule_for(&g, Target::Gpu).unwrap_err();
    assert_eq!(
        e.0,
        "`conv2d` does not run on Metal and Vulkan yet: use `--backend c`"
    );
}

/// A value of more than 16 MiB between two kernels is computed in parts in a
/// training step for CUDA, but not if one of them sums columns: the backend
/// picks the order of such a sum by the number of columns.
#[test]
fn sums_of_columns_are_not_split_on_cuda() {
    let src = "input x: f32[2,4194336]\n\
               %x = input(x) : f32[2,4194336]\n\
               %s = reduce_sum(%x, axes=[0]) : f32[4194336]\n\
               %a = exp(%s) : f32[4194336]\n\
               %b = tanh(%s) : f32[4194336] loc(\"\", phase=bwd)\n\
               output a = %a\n\
               output b = %b\n";
    let g = text::parse(src).unwrap();
    let mut p = schedule_for(&g, Target::Cuda).unwrap();
    assert!(!split(&mut p, &g));
}

/// On CUDA a kernel that reads what one before it reads moves next to it, so
/// that one launch runs both. It stays where it is if a kernel between them
/// makes what it reads.
#[test]
fn kernels_that_read_the_same_values_are_neighbors_on_cuda() {
    let src = |of: &str| {
        format!(
            "param w: f32[32,32] = zeros\n\
             input x: f32[16,32]\n\
             %w = param(w) : f32[32,32]\n\
             %x = input(x) : f32[16,32]\n\
             %y = matmul(%x, %w) : f32[16,32]\n\
             %a = exp(%y) : f32[16,32]\n\
             %am = matmul(%a, %w) : f32[16,32]\n\
             %b = {of} : f32[16,32]\n\
             %bm = matmul(%b, %w) : f32[16,32]\n\
             output am = %am\n\
             output bm = %bm\n"
        )
    };
    let gemms = |of: &str, moved| -> Vec<bool> {
        let mut p = schedule_for(&text::parse(&src(of)).unwrap(), Target::Cuda).unwrap();
        assert_eq!(gather(&mut p), moved);
        let gemm = |k: &Arc<Kernel>| matches!(k.body, KernelBody::Gemm(_));
        p.kernels.iter().map(gemm).collect()
    };
    let neighbors = [true, false, false, true, true];
    assert_eq!(gemms("tanh(%y)", true), neighbors);
    let apart = [true, false, true, false, true];
    assert_eq!(gemms("mul(%y, %am)", false), apart);
}

/// The heads of one sequence run in parts too. The kernel that computes the
/// values between the matmuls has its loop over the heads inside the one over
/// the sequences. Each part has buffers of its own, so that they do not live
/// through all parts.
#[test]
fn the_heads_of_one_sequence_are_split_on_cuda() {
    let src = "input q: f32[1,4,2048,8]\n\
               input v: f32[1,4,2048,8]\n\
               %q = input(q) : f32[1,4,2048,8]\n\
               %v = input(v) : f32[1,4,2048,8]\n\
               %s = matmul(%q, %q, tb) : f32[1,4,2048,2048] loc(\"\", phase=bwd)\n\
               %t = tanh(%v) : f32[1,4,2048,8] loc(\"\", phase=bwd)\n\
               %y = matmul(%s, %t) : f32[1,4,2048,8] loc(\"\", phase=bwd)\n\
               output y = %y\n";
    let g = text::parse(src).unwrap();
    let mut p = schedule_for(&g, Target::Cuda).unwrap();
    assert!(split(&mut p, &g));
    let scores = p.buffers.iter().filter(|b| b.elems == 2 * 2048 * 2048);
    assert_eq!(scores.count(), 2);
    assert!(p.buffers.iter().all(|b| b.elems <= 2 * 2048 * 2048));
}

/// Two runs of kernels that overlap may each split but not together: here `w`
/// is stored in the order of the tokens in one and read by head in the other.
/// One of them then runs in parts.
#[test]
fn one_of_two_runs_that_do_not_split_together_is_split_on_cuda() {
    let src = "input q: f32[4,2048,8]\n\
               input r: f32[4,2048,8]\n\
               %q = input(q) : f32[4,2048,8]\n\
               %r = input(r) : f32[4,2048,8]\n\
               %s = matmul(%q, %q, tb) : f32[4,2048,2048] loc(\"\", phase=bwd)\n\
               %y = matmul(%s, %q) : f32[4,2048,8] loc(\"\", phase=bwd)\n\
               %w = tanh(%y) : f32[4,2048,8] loc(\"\", phase=bwd)\n\
               %wp = permute(%w, perm=[1,0,2]) : f32[2048,4,8] loc(\"\", phase=bwd)\n\
               %wr = reshape(%wp) : f32[2048,32] loc(\"\", phase=bwd)\n\
               %s2 = matmul(%r, %r, tb) : f32[4,2048,2048] loc(\"\", phase=bwd)\n\
               %y1 = matmul(%s, %r) : f32[4,2048,8] loc(\"\", phase=bwd)\n\
               %wb = reshape(%wr) : f32[2048,4,8] loc(\"\", phase=bwd)\n\
               %wh = permute(%wb, perm=[1,0,2]) : f32[4,2048,8] loc(\"\", phase=bwd)\n\
               %z = mul(%wh, %y1) : f32[4,2048,8] loc(\"\", phase=bwd)\n\
               %y2 = matmul(%s2, %z) : f32[4,2048,8] loc(\"\", phase=bwd)\n\
               output y1 = %y1\n\
               output y2 = %y2\n";
    let g = text::parse(src).unwrap();
    let mut p = schedule_for(&g, Target::Cuda).unwrap();
    assert!(split(&mut p, &g));
}

/// A kernel that reads the first head of `t` for every head moves next to the
/// one that makes `t`, between the kernels of an attention, which then has no
/// parts. As scheduled it has some, so the planner must not count its scores
/// as whole.
#[test]
fn scores_that_run_in_parts_in_one_order_may_run_in_parts() {
    let src = "input q: f32[4,2048,8]\n\
               input r: f32[4,2048,8]\n\
               input w: f32[8,8]\n\
               input h: f32[2048,8,4]\n\
               %q = input(q) : f32[4,2048,8]\n\
               %r = input(r) : f32[4,2048,8]\n\
               %w = input(w) : f32[8,8]\n\
               %h = input(h) : f32[2048,8,4]\n\
               %hp = permute(%h, perm=[2,0,1]) : f32[4,2048,8] loc(\"\", phase=bwd)\n\
               %v = matmul(%r, %w) : f32[4,2048,8] loc(\"\", phase=bwd)\n\
               %s = matmul(%q, %q, tb) : f32[4,2048,2048] loc(\"\", phase=bwd)\n\
               %t = mul(%v, %hp) : f32[4,2048,8] loc(\"\", phase=bwd)\n\
               %y = matmul(%s, %t) : f32[4,2048,8] loc(\"\", phase=bwd)\n\
               %t0 = slice(%t, start=[0,0,0], end=[1,2048,8]) : f32[1,2048,8] loc(\"\", phase=bwd)\n\
               %first = broadcast(%t0) : f32[4,2048,8] loc(\"\", phase=bwd)\n\
               %u = mul(%v, %first) : f32[4,2048,8] loc(\"\", phase=bwd)\n\
               output y = %y\n\
               output u = %u\n";
    let g = text::parse(src).unwrap();
    let mut p = schedule_for(&g, Target::Cuda).unwrap();
    let mut moved = p.clone();
    assert!(gather(&mut moved) && !split(&mut moved, &g));
    assert!(split(&mut p, &g));
    assert!(!never_in_parts(&g, Target::Cuda).contains(&true));
}
