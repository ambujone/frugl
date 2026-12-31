//! Plans every test graph and checks the layouts with the verifier, and
//! shows that the verifier rejects broken layouts.

use frugl_autodiff::{Optimizer, build_step, build_template_step};
use frugl_ir::text;
use frugl_plan::{
    GPU_GAP, GPU_SMALL, InPlace, Report, Waiting, cache_tables, liveness, plan, plan_for, prepare,
    prepare_waiting, update_in_place, verify, verify_order,
};
use frugl_sched::{
    ALIGN, Access, Arena, BufKind, BufferId, Gemm, Indexed, Inst, Kernel, KernelBody,
    KernelProgram, Layout, Limit, LoopNest, Pass, Pick, Reg, Target, schedule, schedule_for,
};
use std::sync::Arc;

const GRAPHS: &[(&str, &str)] = &[
    ("mlp", include_str!("../../../docs/compiler/mlp.fgir")),
    (
        "big",
        include_str!("../../frugl-codegen-c/tests/graphs/big.fgir"),
    ),
    (
        "elementwise",
        include_str!("../../frugl-codegen-c/tests/graphs/elementwise.fgir"),
    ),
    (
        "gather",
        include_str!("../../frugl-codegen-c/tests/graphs/gather.fgir"),
    ),
    (
        "matmul",
        include_str!("../../frugl-codegen-c/tests/graphs/matmul.fgir"),
    ),
    (
        "reduce",
        include_str!("../../frugl-codegen-c/tests/graphs/reduce.fgir"),
    ),
    (
        "softmax",
        include_str!("../../frugl-codegen-c/tests/graphs/softmax.fgir"),
    ),
    (
        "split_momentum",
        include_str!("../../frugl-codegen-c/tests/graphs/split_momentum.fgir"),
    ),
    (
        "views",
        include_str!("../../frugl-codegen-c/tests/graphs/views.fgir"),
    ),
    (
        "xent",
        include_str!("../../frugl-codegen-c/tests/graphs/xent.fgir"),
    ),
    (
        "late_read",
        include_str!("../../frugl-codegen-c/tests/graphs/late_read.fgir"),
    ),
    (
        "dropout",
        include_str!("../../frugl-codegen-c/tests/graphs/dropout.fgir"),
    ),
    (
        "half_read",
        include_str!("../../frugl-codegen-c/tests/graphs/half_read.fgir"),
    ),
];

/// The training step of a `.frugl` program, with its own optimizer or with
/// the built-in `opt`.
fn frugl_step(src: &str, opt: Option<Optimizer>) -> KernelProgram {
    let m = frugl_front::compile(src).unwrap();
    let step = match opt {
        Some(opt) => build_step(&m.graph, "loss", opt),
        None => build_template_step(&m.graph, "loss", &m.step.unwrap().graph),
    };
    schedule(&step.unwrap().graph).unwrap()
}

fn tiny_gpt() -> KernelProgram {
    frugl_step(include_str!("../../../examples/tiny/tiny.frugl"), None)
}

/// Every test program as scheduled, then with updates in place.
fn programs() -> Vec<(String, KernelProgram)> {
    let mut v: Vec<(String, KernelProgram)> = scheduled()
        .into_iter()
        .map(|(n, p)| (n.to_string(), p))
        .collect();
    for (name, from) in scheduled() {
        let mut p = from.clone();
        update_in_place(&mut p);
        verify_order(&p, &from).unwrap_or_else(|e| panic!("{name} in place: {e}"));
        v.push((format!("{name} in place"), p));
    }
    v
}

fn scheduled() -> Vec<(&'static str, KernelProgram)> {
    let mut v: Vec<_> = GRAPHS
        .iter()
        .map(|(n, src)| (*n, schedule(&text::parse(src).unwrap()).unwrap()))
        .collect();
    v.push(("tiny_gpt", tiny_gpt()));
    v.push((
        "tiny_gpt_sgd",
        frugl_step(
            include_str!("../../../examples/tiny/tiny.frugl"),
            Some(Optimizer::Sgd),
        ),
    ));
    v
}

#[test]
fn every_planned_layout_verifies() {
    for (name, p) in programs() {
        let no_reuse = Layout::no_reuse(&p);
        verify(&p, &no_reuse).unwrap_or_else(|e| panic!("{name} no_reuse: {e}"));
        let plan = plan(&p);
        verify(&p, &plan.layout).unwrap_or_else(|e| panic!("{name} planned: {e}"));
        let r = Report::new(&p, &plan);
        assert_eq!(plan.layout.persistent_bytes, no_reuse.persistent_bytes);
        assert!(
            r.peak.bytes <= plan.layout.transient_bytes
                && plan.layout.transient_bytes <= no_reuse.transient_bytes,
            "{name}: peak {} planned {} no reuse {}",
            r.peak.bytes,
            plan.layout.transient_bytes,
            no_reuse.transient_bytes
        );
    }
}

/// On a GPU, a small transient buffer does not take bytes that another
/// buffer used in the last `GPU_GAP` kernels, apart from the buffers whose
/// memory it takes over in place. The layout still verifies.
#[test]
fn gpu_plans_leave_small_buffers_alone_for_a_while() {
    for (name, p) in programs() {
        let plan = plan_for(&p, Target::Gpu);
        verify(&p, &plan.layout).unwrap_or_else(|e| panic!("{name} planned for a GPU: {e}"));
        let lv = &plan.liveness;
        let root = |mut b: usize| {
            while let Some(a) = lv.takes[b] {
                b = a.index();
            }
            b
        };
        let bufs: Vec<(usize, u64, u64)> = (0..p.buffers.len())
            .filter(|&b| lv.live[b].is_some())
            .map(|b| {
                let (_, off) = plan.layout.place[b];
                (b, off, off + p.buffers[b].bytes())
            })
            .collect();
        for &(a, alo, ahi) in &bufs {
            for &(b, blo, bhi) in &bufs {
                let (ia, ib) = (lv.live[a].unwrap(), lv.live[b].unwrap());
                if root(a) == root(b) || !(alo < bhi && blo < ahi) || ia.first >= ib.first {
                    continue;
                }
                let small = p.buffers[a].bytes().div_ceil(ALIGN) * ALIGN <= GPU_SMALL;
                let gap = if small { GPU_GAP } else { 0 };
                assert!(
                    ib.first > ia.last + gap,
                    "{name}: buffer {b} reuses the bytes of buffer {a} too soon"
                );
            }
        }
    }
}

/// The buffers listed as live at the peak are the ones the peak counts:
/// their sizes, each rounded up to the alignment, add up to the peak.
#[test]
fn the_buffers_live_at_the_peak_add_up_to_it() {
    for (name, p) in programs() {
        let plan = plan(&p);
        let peak = plan.liveness.peak(&p);
        let sum: u64 = peak
            .live
            .iter()
            .map(|&b| p.buffer(b).bytes().div_ceil(ALIGN) * ALIGN)
            .sum();
        assert_eq!(sum, peak.bytes, "{name}");
    }
}

/// The lines under `largest live at the peak:` add up to the peak. The
/// buffers of the MLP are smaller than the alignment, so the padding gets
/// its own line.
#[test]
fn the_summary_of_the_peak_adds_up() {
    let mut p = schedule(&text::parse(GRAPHS[0].1).unwrap()).unwrap();
    update_in_place(&mut p);
    let plan = plan(&p);
    let r = Report::new(&p, &plan);
    let s = r.summary(5);
    let (_, items) = s.split_once("largest live at the peak:\n").unwrap();
    let bytes = |l: &str| -> u64 {
        let (n, rest) = l.trim_start().split_once(' ').unwrap();
        assert!(rest.starts_with("B  "), "{l}");
        n.parse().unwrap()
    };
    assert_eq!(items.lines().map(bytes).sum::<u64>(), r.peak.bytes, "{s}");
    assert!(s.ends_with("         408 B  alignment padding\n"), "{s}");
}

/// The program that computes `%y` from `%h` in one kernel, with the lines
/// `body`, and reads it in the next one, planned with `%y` at the memory of
/// `%h`. Gives also the two buffers.
fn over_its_operand(body: &str) -> (KernelProgram, Layout, BufferId, BufferId) {
    let src = format!(
        "input x: f32[8,8]\n%x = input(x) : f32[8,8]\n\
         %h = matmul(%x, %x) : f32[8,8]\n{body}\
         %z = matmul(%y, %x) : f32[8,8]\noutput z = %z\n"
    );
    let p = schedule(&text::parse(&src).unwrap()).unwrap();
    let [h, y] = [0, 1].map(|k| p.kernels[k].writes()[0]);
    assert!(p.kernels[1].reads().contains(&h), "{body}");
    let mut layout = Layout::no_reuse(&p);
    layout.place[y.index()] = layout.place[h.index()];
    (p, layout, h, y)
}

/// The loops of kernel `k`.
fn loops(p: &mut KernelProgram, k: usize) -> &mut LoopNest {
    match &mut p.kernel_mut(k).body {
        KernelBody::Loop(l) => l,
        _ => panic!("k{k} is no loop"),
    }
}

/// Changes each load of the first pass of kernel 1.
fn loads(p: &mut KernelProgram, change: impl Fn(&mut Access)) {
    for (_, inst) in &mut loops(p, 1).passes[0].insts {
        if let Inst::Load(a) = inst {
            change(a);
        }
    }
}

/// A kernel may write its result over an operand only if it loads each
/// element before it stores there, whatever the planner says.
#[test]
fn verifier_rejects_a_kernel_that_reads_what_it_wrote_over() {
    let (p, layout, h, y) = over_its_operand("%y = exp(%h) : f32[8,8]\n");
    verify(&p, &layout).unwrap();
    for body in [
        // An iteration reads the element of the next one, or of another row.
        "%s = slice(%h, start=[0,1], end=[8,8]) : f32[8,7]\n\
         %c = slice(%x, start=[0,0], end=[8,1]) : f32[8,1]\n\
         %y = concat(%s, %c, axis=1) : f32[8,8]\n",
        "%t = permute(%h, perm=[1,0]) : f32[8,8]\n%y = exp(%t) : f32[8,8]\n",
        // No matmul may write over its operand.
        "%y = matmul(%h, %x) : f32[8,8]\n",
    ] {
        let (p, layout, ..) = over_its_operand(body);
        rejects(&p, &layout, "overlaps");
    }

    // All iterations of a row load and store the same element.
    let mut q = p.clone();
    loads(&mut q, |a| a.strides[1] = 0);
    loops(&mut q, 1).passes[0].stores[0].access.strides[1] = 0;
    rejects(&q, &layout, "overlaps");
    // The load and the store each take one of two elements by an index, which
    // need not be the same.
    let index = Indexed {
        reg: Reg(0),
        stride: 1,
        bound: 2,
    };
    let pair = |a: &mut Access| {
        a.strides[1] = 2;
        a.index = Some(index.clone());
    };
    let mut q = p.clone();
    loads(&mut q, pair);
    let pass = &mut loops(&mut q, 1).passes[0];
    pass.inner = vec![4];
    pair(&mut pass.stores[0].access);
    rejects(&q, &layout, "overlaps");

    // The same exp with a pass that only loads, first before the store, then
    // with the row after its own and then after the store.
    let only_loads = Pass {
        stores: Vec::new(),
        ..loops(&mut p.clone(), 1).passes[0].clone()
    };
    let mut q = p.clone();
    loops(&mut q, 1).passes.insert(0, only_loads.clone());
    verify(&q, &layout).unwrap();
    let mut next = q.clone();
    loads(&mut next, |a| a.offset += 8);
    rejects(&next, &layout, "overlaps");
    // The loop goes back into the row before.
    let mut before = q.clone();
    loads(&mut before, |a| {
        a.offset += 3;
        a.strides[1] = -1;
    });
    rejects(&before, &layout, "overlaps");
    // An index may reach the next row.
    let mut next = q.clone();
    loads(&mut next, |a| {
        a.index = Some(Indexed {
            stride: 8,
            ..index.clone()
        })
    });
    rejects(&next, &layout, "overlaps");
    // Every row loads the first one.
    loads(&mut q, |a| a.strides[0] = 0);
    rejects(&q, &layout, "overlaps");
    let mut q = p.clone();
    loops(&mut q, 1).passes.push(only_loads);
    rejects(&q, &layout, "overlaps");

    // A pass that takes its length from the operand.
    let mut q = p.clone();
    loops(&mut q, 1).passes[0].limit = Some(Limit { buf: h, offset: 0 });
    rejects(&q, &layout, "overlaps");

    // Two results over one operand, of which only the second is read.
    let mut q = p.clone();
    let twin = BufferId(q.buffers.len() as u32);
    q.buffers.push(p.buffer(y).clone());
    let mut store = loops(&mut q, 1).passes[0].stores[0].clone();
    store.access.buf = twin;
    loops(&mut q, 1).passes[0].stores.push(store);
    let KernelBody::Gemm(g) = &mut q.kernel_mut(2).body else {
        panic!("a matmul is a GEMM")
    };
    g.a.buf = twin;
    let mut both = layout.clone();
    both.place.push(layout.of(y));
    rejects(&q, &both, "overlaps");
}

/// No later kernel may use a buffer that another one was written over, nor
/// may the caller.
#[test]
fn verifier_rejects_uses_of_a_buffer_that_was_written_over() {
    let (p, layout, h, y) = over_its_operand("%y = exp(%h) : f32[8,8]\n");
    let limit = Limit { buf: h, offset: 0 };
    let pick = Pick {
        buf: h,
        offset: 0,
        stride: 0,
        bound: 1,
        among: 1,
    };
    let uses: [fn(&mut Gemm, Limit, Pick); 5] = [
        |g, l, _| g.a.buf = l.buf,
        |g, l, _| g.n_limit = Some(l),
        |g, l, _| g.k_limit = Some(l),
        |g, _, p| g.pick = Some(p),
        |g, l, _| g.factors = Some(l.buf),
    ];
    for set in uses {
        let mut q = p.clone();
        let KernelBody::Gemm(g) = &mut q.kernel_mut(2).body else {
            panic!("a matmul is a GEMM")
        };
        set(g, limit, pick);
        rejects(&q, &layout, "which k1 writes before k2 uses");
    }

    // A loop that takes its length from the operand after that.
    let mut q = p.clone();
    loads(&mut q, |a| a.buf = y);
    let mut again = q.kernels.remove(1);
    let KernelBody::Loop(l) = &mut Arc::make_mut(&mut again).body else {
        panic!("an exp is a loop")
    };
    l.passes[0].limit = Some(limit);
    q.kernels.insert(1, p.kernels[1].clone());
    q.kernels.insert(2, again);
    rejects(&q, &layout, "which k1 writes before k2 uses");

    // A kernel that writes the operand again would leave it half old.
    let mut q = p.clone();
    q.kernels.insert(2, p.kernels[0].clone());
    assert_eq!(q.kernels[2].writes(), [h]);
    rejects(&q, &layout, "which k1 writes before k2 uses");

    let mut q = p.clone();
    q.outputs.push(("h".into(), h));
    rejects(&q, &layout, "which k1 writes before the caller uses");

    // The room of a convolution is written too.
    let conv = "input x: f32[1,2,6,6]\ninput w: f32[3,2,3,3]\n\
                %x = input(x) : f32[1,2,6,6]\n%w = input(w) : f32[3,2,3,3]\n\
                %c = conv2d(%x, %w, stride=1) : f32[1,3,4,4]\noutput c = %c\n";
    let p = schedule(&text::parse(conv).unwrap()).unwrap();
    let KernelBody::Conv(c) = &p.kernels[0].body else {
        panic!("a conv2d is a convolution")
    };
    let mut layout = Layout::no_reuse(&p);
    verify(&p, &layout).unwrap();
    layout.place[c.args[1].0.index()] = layout.place[c.room.unwrap().index()];
    rejects(&p, &layout, "overlaps");
}

/// An input keeps its bytes until its last use and a write takes those of
/// every buffer it reaches.
#[test]
fn verifier_rejects_a_write_over_an_input_and_over_two_buffers() {
    let src = "input x: f32[8,8]\ninput v: f32[4,8]\n%x = input(x) : f32[8,8]\n\
               %v = input(v) : f32[4,8]\n%a = matmul(%v, %x) : f32[4,8]\n\
               %b = matmul(%x, %x) : f32[8,8]\n%c = matmul(%a, %b) : f32[4,8]\n\
               output c = %c\n";
    let p = schedule(&text::parse(src).unwrap()).unwrap();
    let none = Layout::no_reuse(&p);
    let [x, v] = [0, 1].map(|i| p.inputs[i].index());
    let [a, b] = [0, 1].map(|k| p.kernels[k].writes()[0].index());
    let mut layout = none.clone();
    layout.place[v] = layout.place[x];
    rejects(&p, &layout, "which the caller writes before k0 uses");

    // The result of k1 covers v, which nothing reads any more, and a.
    let at = none.place[b].1;
    for (dead, live) in [(at, at + 128), (at + 128, at)] {
        let mut layout = none.clone();
        layout.place[v].1 = dead;
        verify(&p, &layout).unwrap();
        layout.place[a].1 = live;
        rejects(&p, &layout, "which k1 writes before k2 uses");
    }
}

/// A sum into a buffer that nothing has filled starts from stale bytes.
#[test]
fn verifier_rejects_a_sum_into_a_buffer_that_nothing_filled() {
    let mut p = tiny_gpt();
    let sum = |k: &Kernel, b: BufferId| match &k.body {
        KernelBody::Loop(l) => {
            let mut stores = l.passes.iter().flat_map(|pass| &pass.stores);
            stores.all(|s| s.access.buf != b || s.accumulate)
        }
        _ => false,
    };
    let filled = |p: &KernelProgram, i: usize, b: BufferId| {
        p.kernels[..i].iter().position(|k| k.writes().contains(&b))
    };
    let first = (p.kernels.iter().enumerate())
        .find_map(|(i, k)| {
            let mut writes = k.writes().into_iter();
            writes.find_map(|b| {
                let temp = p.buffer(b).kind == BufKind::Temp;
                (temp && sum(k, b)).then(|| filled(&p, i, b)).flatten()
            })
        })
        .unwrap();
    p.kernels.remove(first);
    rejects(&p, &Layout::no_reuse(&p), "before any kernel writes it");

    // A GEMM that adds to its result.
    let (mut p, layout, ..) = over_its_operand("%y = exp(%h) : f32[8,8]\n");
    let KernelBody::Gemm(g) = &mut p.kernel_mut(2).body else {
        panic!("a matmul is a GEMM")
    };
    g.beta = 1.0;
    rejects(&p, &layout, "before any kernel writes it");
}

/// Every access of a transient buffer lies in its interval, inputs and
/// scalars are live from the entry and outputs until the exit.
#[test]
fn intervals_cover_every_access() {
    for (name, p) in programs() {
        let l = liveness(&p);
        let covers = |b: BufferId, t: usize| {
            let iv = l.live[b.index()].unwrap_or_else(|| panic!("{name}: {b} has no interval"));
            assert!(
                iv.first <= t && t <= iv.last,
                "{name}: {b} {iv:?} misses {t}"
            );
        };
        for (i, k) in p.kernels.iter().enumerate() {
            for b in k.reads().into_iter().chain(k.writes()) {
                if !p.buffer(b).kind.is_persistent() {
                    covers(b, i + 1);
                }
            }
        }
        for &b in p.inputs.iter().chain(&p.scalars) {
            assert_eq!(l.live[b.index()].unwrap().first, 0, "{name}: {b}");
        }
        for (_, b) in &p.outputs {
            if !p.buffer(*b).kind.is_persistent() {
                covers(*b, l.exit);
            }
        }
        for (b, buf) in p.buffers.iter().enumerate() {
            if buf.kind.is_persistent() {
                assert_eq!(l.live[b], None);
            }
        }
    }
}

/// A buffer that a kernel accumulates into (the scatter of the embedding
/// gradient) is read by that kernel, so it is live up to it even when no
/// later kernel reads it.
#[test]
fn accumulating_stores_keep_their_buffer_live() {
    let p = tiny_gpt();
    let l = liveness(&p);
    let mut seen = 0;
    for (i, k) in p.kernels.iter().enumerate() {
        let KernelBody::Loop(nest) = &k.body else {
            continue;
        };
        for s in nest.passes.iter().flat_map(|p| &p.stores) {
            let b = s.access.buf;
            if s.accumulate && !p.buffer(b).kind.is_persistent() {
                assert!(k.reads().contains(&b));
                let iv = l.live[b.index()].unwrap();
                assert!(iv.first <= i + 1 && i < iv.last);
                seen += 1;
            }
        }
    }
    assert!(seen > 0, "the tiny GPT step has no accumulating store");
}

#[test]
fn reuse_shrinks_the_tiny_gpt_arena() {
    let p = tiny_gpt();
    let plan = plan(&p);
    let r = Report::new(&p, &plan);
    // Packing stays within 25% of the lower bound and reuse saves more
    // than half of the transient memory.
    assert!(plan.layout.transient_bytes * 4 <= r.peak.bytes * 5);
    assert!(plan.layout.transient_bytes * 2 <= r.no_reuse_bytes);
}

#[test]
fn gpt2_124m_plan_verifies() {
    let mut p = frugl_step(include_str!("../../../examples/gpt2-124m/gpt2.frugl"), None);
    let before = plan(&p).layout.transient_bytes;
    let updates = update_in_place(&mut p);
    let plan = plan(&p);
    verify(&p, &plan.layout).unwrap();
    // Every param, m and v of AdamW is updated in place, which removes the
    // new values of all params and states from the end of the step.
    assert_eq!(
        updates,
        InPlace {
            done: 444,
            total: 444
        }
    );
    assert!(plan.layout.transient_bytes * 3 < before * 2);
}

/// The bytes of the GPT-2 124M step's plan, for the CPU and for a GPU, as
/// (persistent, planned transient, peak). Memory is what frugl plans for,
/// so a change in any of them should be on purpose.
#[test]
fn gpt2_124m_plan_bytes() {
    let src = include_str!("../../../examples/gpt2-124m/gpt2.frugl");
    let m = frugl_front::compile(src).unwrap();
    let step = build_template_step(&m.graph, "loss", &m.step.unwrap().graph).unwrap();
    let bytes = |target| {
        let mut p = schedule_for(&step.graph, target).unwrap();
        update_in_place(&mut p);
        let plan = plan_for(&p, target);
        let r = Report::new(&p, &plan);
        (
            plan.layout.persistent_bytes,
            plan.layout.transient_bytes,
            r.peak.bytes,
        )
    };
    assert_eq!(
        [bytes(Target::Cpu), bytes(Target::Gpu)],
        [
            (1493710848, 577678528, 577293504),
            (1493710848, 577680576, 577293504)
        ]
    );
}

/// The update of `w` is read late and stays a copy. `v` is updated in
/// place, its temp buffer is gone and the node that read it reads `v`.
#[test]
fn only_updates_whose_old_value_is_dead_are_in_place() {
    let g = text::parse(include_str!(
        "../../frugl-codegen-c/tests/graphs/late_read.fgir"
    ))
    .unwrap();
    let before = schedule(&g).unwrap();
    let mut p = before.clone();
    assert_eq!(update_in_place(&mut p), InPlace { done: 1, total: 2 });
    assert_eq!(p.kernels.len(), before.kernels.len() - 1);
    assert_eq!(p.buffers.len(), before.buffers.len() - 1);
    let v = p.persistent[1];
    assert_eq!(p.buffer(v).name, "v");
    let writes_v: Vec<_> = p
        .kernels
        .iter()
        .filter(|k| k.writes().contains(&v))
        .collect();
    let reads_v = p.kernels.iter().filter(|k| k.reads().contains(&v)).count();
    assert_eq!(writes_v.len(), 1);
    assert!(
        writes_v[0].label.ends_with("sub f32[3]"),
        "{}",
        writes_v[0].label
    );
    // The sub that writes v and the broadcast add that reads the new v.
    assert_eq!(reads_v, 2);
    verify(&p, &plan(&p).layout).unwrap();
}

/// A softmax reads its input in two passes and stores to its output from
/// the second on, so the output takes over the memory of an input that
/// dies in it. It cannot when it reads the input transposed, since one row
/// would then write over what another still reads.
#[test]
fn softmax_takes_over_an_input_that_dies() {
    for (arg, over) in [("%h", true), ("%t", false)] {
        let src = format!(
            "input x: f32[64,64]\n%x = input(x) : f32[64,64]\n\
             %h = matmul(%x, %x) : f32[64,64]\n\
             %t = permute(%h, perm=[1,0]) : f32[64,64]\n\
             %p = softmax({arg}) : f32[64,64]\n\
             %y = matmul(%p, %x) : f32[64,64]\n\
             output y = %y\n"
        );
        let p = schedule(&text::parse(&src).unwrap()).unwrap();
        let k = (p.kernels.iter().find(|k| k.label.starts_with("softmax"))).unwrap();
        let (h, s) = (p.kernels[0].writes()[0], k.writes()[0]);
        assert!(k.reads().contains(&h), "{arg}");
        assert_eq!(liveness(&p).takes[s.index()], over.then_some(h), "{arg}");
        let layout = plan(&p).layout;
        verify(&p, &layout).unwrap();
        assert_eq!(layout.of(s) == layout.of(h), over, "{arg}");
    }
}

/// Rows moved by a column do not take over the memory they are read from: a
/// store would write over an element that is still to be read. Rows that stay
/// in place do.
#[test]
fn moved_rows_do_not_take_over_their_input() {
    for (start, end, over) in [(0, 63, true), (1, 64, false)] {
        let src = format!(
            "input x: f32[64,64]\n%x = input(x) : f32[64,64]\n\
             %h = matmul(%x, %x) : f32[64,64]\n\
             %s = slice(%h, start=[0,{start}], end=[64,{end}]) : f32[64,63]\n\
             %l = slice(%x, start=[0,0], end=[64,1]) : f32[64,1]\n\
             %c = concat(%s, %l, axis=1) : f32[64,64]\n\
             %y = matmul(%c, %x) : f32[64,64]\n\
             output y = %y\n"
        );
        let p = schedule(&text::parse(&src).unwrap()).unwrap();
        let (h, c) = (p.kernels[0].writes()[0], p.kernels[1].writes()[0]);
        assert!(p.kernels[1].label.starts_with("concat"), "{start}");
        assert_eq!(liveness(&p).takes[c.index()], over.then_some(h), "{start}");
    }
}

/// The gradient of a cross entropy takes over the memory of logits that
/// die in it, also when the last columns are padding that takes no part in
/// the loss. It cannot when a later node reads the logits or when it reads
/// them transposed.
#[test]
fn the_gradient_of_a_cross_entropy_takes_over_its_logits() {
    for (logits, classes, after, over) in [
        ("%h", 64, "%g", true),
        ("%h", 50, "%g", true),
        ("%h", 64, "%h", false),
        ("%t", 64, "%g", false),
    ] {
        let case = format!("{logits}, {classes} classes, then {after}");
        let src = format!(
            "input x: f32[64,64]\ninput tgt: i32[64]\ninput dl: f32[64]\n\
             %x = input(x) : f32[64,64]\n%tgt = input(tgt) : i32[64]\n\
             %dl = input(dl) : f32[64]\n\
             %h = matmul(%x, %x) : f32[64,64]\n\
             %t = permute(%h, perm=[1,0]) : f32[64,64]\n\
             %g = softmax_xent_bwd({logits}, %tgt, %dl, classes={classes}) : f32[64,64]\n\
             %y = matmul(%g, {after}) : f32[64,64]\n\
             output y = %y\n"
        );
        for target in [Target::Cpu, Target::Gpu, Target::Cuda] {
            let p = schedule_for(&text::parse(&src).unwrap(), target).unwrap();
            let (h, g) = (p.kernels[0].writes()[0], p.kernels[1].writes()[0]);
            assert!(p.kernels[1].label.starts_with("softmax_xent_bwd"), "{case}");
            let plan = plan_for(&p, target);
            verify(&p, &plan.layout).unwrap();
            let takes = plan.liveness.takes[g.index()];
            assert_eq!(takes, over.then_some(h), "{case}");
            assert_eq!(plan.layout.of(g) == plan.layout.of(h), over, "{case}");
        }
    }
}

/// Two losses read the same logits, one of them masked and with padding,
/// and a penalty reads other logits after the gradient of their loss. Only
/// the last gradient that reads the shared logits takes over their memory.
#[test]
fn only_the_last_reader_of_the_logits_writes_over_them() {
    let src = include_str!("../../frugl-codegen-c/tests/graphs/losses.fgir");
    let step = build_step(&text::parse(src).unwrap(), "loss", Optimizer::Sgd).unwrap();
    let p = schedule(&step.graph).unwrap();
    let plan = plan(&p);
    verify(&p, &plan.layout).unwrap();
    let bwd: Vec<_> = (p.kernels.iter())
        .filter(|k| k.label.starts_with("softmax_xent_bwd"))
        .collect();
    assert_eq!(bwd.len(), 3);
    for (i, k) in bwd.iter().enumerate() {
        // The kernel that reads the logits next, if one does.
        let logits = k.reads().into_iter().find(|&b| p.buffer(b).elems == 240);
        let logits = logits.unwrap();
        let at = p.kernels.iter().position(|o| o == *k).unwrap();
        let later = (p.kernels[at + 1..].iter()).any(|o| o.reads().contains(&logits));
        let takes = plan.liveness.takes[k.writes()[0].index()];
        assert_eq!(takes, (!later).then_some(logits), "gradient {i}");
    }
}

/// A dropout adds one buffer, its output, and that takes over the memory
/// of an operand that dies in it. The planned step needs no more
/// transient memory than the same step without the dropout.
#[test]
fn dropout_adds_no_memory_when_its_operand_dies() {
    let with = "input x: f32[64,64]\nscalar t\nscalar r\n\
        %x = input(x) : f32[64,64]\n%t = scalar(t) : f32[]\n%r = scalar(r) : f32[]\n\
        %h = matmul(%x, %x) : f32[64,64]\n\
        %d = dropout(%h, %t, %r, p=0.1, seed=1) : f32[64,64]\n\
        %y = matmul(%d, %x) : f32[64,64]\n\
        output y = %y\n";
    let p = schedule(&text::parse(with).unwrap()).unwrap();
    let temps = |p: &KernelProgram| p.buffers.iter().filter(|b| b.kind == BufKind::Temp).count();
    let (h, d) = (p.kernels[0].writes()[0], p.kernels[1].writes()[0]);
    assert_eq!(p.kernels[1].label, "dropout f32[64,64]");
    assert_eq!(liveness(&p).takes[d.index()], Some(h));
    let layout = plan(&p).layout;
    verify(&p, &layout).unwrap();
    assert_eq!(layout.of(d), layout.of(h));

    let dropout = "%d = dropout(%h, %t, %r, p=0.1, seed=1) : f32[64,64]\n";
    let without = with
        .replace(dropout, "")
        .replace("matmul(%d,", "matmul(%h,");
    assert_ne!(without.len(), with.len());
    let q = schedule(&text::parse(&without).unwrap()).unwrap();
    assert_eq!(temps(&p), temps(&q) + 1);
    assert_eq!(layout.transient_bytes, plan(&q).layout.transient_bytes);
}

/// The two largest buffers live at the peak.
fn live_pair(p: &KernelProgram) -> (usize, usize) {
    let live = liveness(p).peak(p).live;
    (live[0].index(), live[1].index())
}

fn rejects(p: &KernelProgram, layout: &Layout, what: &str) {
    let e = verify(p, layout).expect_err("the verifier accepted a broken layout");
    assert!(e.0.contains(what), "unexpected error: {e}");
}

#[test]
fn verifier_rejects_overlapping_live_buffers() {
    let p = tiny_gpt();
    let mut layout = plan(&p).layout;
    let (a, b) = live_pair(&p);
    layout.place[b] = layout.place[a];
    rejects(&p, &layout, "overlaps");

    // Moving one buffer so that only its last aligned slot meets the other
    // is also caught.
    let mut layout = plan(&p).layout;
    let size = p.buffers[b].bytes().div_ceil(ALIGN) * ALIGN;
    let (_, off) = layout.place[a];
    layout.place[b] = (Arena::Transient, off.saturating_sub(size - ALIGN));
    rejects(&p, &layout, "overlaps");
}

#[test]
fn verifier_rejects_overlapping_persistent_buffers() {
    let p = tiny_gpt();
    let mut layout = plan(&p).layout;
    let ps = &p.persistent;
    layout.place[ps[1].index()] = layout.place[ps[0].index()];
    rejects(&p, &layout, "overlaps");
}

#[test]
fn verifier_rejects_bad_offsets_and_arenas() {
    let p = tiny_gpt();
    let good = plan(&p).layout;
    let (a, _) = live_pair(&p);

    let mut layout = good.clone();
    layout.place[a].1 += 4;
    rejects(&p, &layout, "not aligned");

    let mut layout = good.clone();
    layout.transient_bytes -= ALIGN;
    rejects(&p, &layout, "past the end");

    let mut layout = good.clone();
    layout.place[a].0 = Arena::Persistent;
    rejects(&p, &layout, "arena");

    let mut layout = good.clone();
    layout.place.pop();
    rejects(&p, &layout, "buffers");
}

/// Dropping the only kernel that writes a temp makes its readers read
/// stale bytes.
#[test]
fn verifier_rejects_reads_before_writes() {
    let mut p = tiny_gpt();
    let writers = |p: &KernelProgram, b: BufferId| {
        p.kernels.iter().filter(|k| k.writes().contains(&b)).count()
    };
    let k = p
        .kernels
        .iter()
        .position(|k| {
            k.writes().iter().any(|&b| {
                p.buffer(b).kind == BufKind::Temp
                    && writers(&p, b) == 1
                    && !k.reads().contains(&b)
                    && p.kernels.iter().any(|r| r.reads().contains(&b))
            })
        })
        .unwrap();
    p.kernels.remove(k);
    rejects(&p, &Layout::no_reuse(&p), "before any kernel writes it");
}

/// The verifier takes a step whose frozen weight waits in host memory and
/// refuses it if a matmul reads the weight there or a copy goes past its end.
#[test]
fn only_copies_read_host_memory() {
    let src = "param w: bf16[2,64,64] = zeros\ninput x: f32[32,64]\n\
               %w = param(w) : bf16[2,64,64]\n%x = input(x) : f32[32,64]\n\
               %a = slice(%w, start=[1,0,0], end=[2,64,64]) : bf16[1,64,64]\n\
               %b = reshape(%a) : bf16[64,64]\n%c = cast(%b) : f32[64,64]\n\
               %y = matmul(%x, %c) : f32[32,64]\noutput y = %y\n";
    let g = text::parse(src).unwrap();
    let (p, _, plan) =
        prepare_waiting(&g, Target::Cuda, &Waiting::in_memory(vec!["w".into()]), 0).unwrap();
    let copy = (p.kernels.iter())
        .position(|k| matches!(k.body, KernelBody::Fetch(_)))
        .unwrap();

    let mut past = p.clone();
    let KernelBody::Fetch(f) = &mut past.kernel_mut(copy).body else {
        unreachable!()
    };
    let window = f.to;
    f.first += 64;
    let e = verify(&past, &plan.layout).unwrap_err();
    assert!(e.0.contains("copies what") && e.0.contains("`w`"), "{e}");

    let mut direct = p.clone();
    let w = p.host[0];
    for k in &mut direct.kernels[copy + 1..] {
        Arc::make_mut(k).rename(window, w);
    }
    let e = verify(&direct, &plan.layout).unwrap_err();
    assert!(e.0.contains("waits on the host"), "{e}");
}

/// The verifier takes a cache with a slot for each matrix that a matmul
/// picks at once and no more than there are, of tables with as many matrices
/// that nothing else reads.
#[test]
fn a_cache_holds_what_a_matmul_picks() {
    let src = "param w: bf16[8,32,64] = zeros\nparam v: bf16[4,32,64] = zeros\n\
               input i: i32[3]\ninput x: f32[3,1,64]\n\
               %w = param(w) : bf16[8,32,64]\n%v = param(v) : bf16[4,32,64]\n\
               %c = cast(%w) : f32[8,32,64]\n%e = cast(%v) : f32[4,32,64]\n\
               %i = input(i) : i32[3]\n%x = input(x) : f32[3,1,64]\n\
               %g = gather(%c, %i, axis=0) : f32[3,32,64]\n\
               %h = gather(%e, %i, axis=0) : f32[3,32,64]\n\
               %y = matmul(%x, %g, tb) : f32[3,1,32]\n%z = matmul(%x, %h, tb) : f32[3,1,32]\n\
               output y = %y\noutput z = %z\n";
    let g = text::parse(src).unwrap();
    let (p, _, whole) = prepare(&g, Target::Cuda).unwrap();
    // Only the tables with as many matrices as the largest.
    let found = frugl_plan::tables(&p);
    assert_eq!(found.len(), 1);
    assert_eq!((found[0].count, found[0].picks), (8, 3));
    let cache = |slots| {
        let mut p = p.clone();
        let plan = cache_tables(&mut p, Target::Cuda, &["w".into()], slots);
        plan.map(|plan| (p, plan))
    };
    for slots in [2, 9] {
        let e = cache(slots).unwrap_err().to_string();
        assert!(
            e.contains(&format!("the cache holds {slots} of 8 matrices")),
            "{e}"
        );
    }
    let (few, plan) = cache(3).unwrap();
    // Three matrices and the slots of three picks, each at a multiple of 64.
    assert_eq!(few.cache_bytes(), 3 * 32 * 64 * 2 + 64);
    let bytes = |p, plan| Report::new(p, plan).total_bytes();
    assert_eq!(bytes(&p, &whole) - bytes(&few, &plan), 5 * 32 * 64 * 2 - 64);

    let mut both = few.clone();
    both.host.push(p.persistent[1]);
    let e = verify(&both, &frugl_plan::plan(&both).layout).unwrap_err();
    assert!(e.0.contains("no tables of as many matrices"), "{e}");
}

/// Runs kernel `from` of `p` at place `to`. No kernel then reads memory that
/// was not written, but one reads another value.
fn misordered(p: &KernelProgram, schedule: &KernelProgram, from: usize, to: usize) {
    verify_order(p, schedule).unwrap();
    let mut q = p.clone();
    let k = q.kernels.remove(from);
    q.kernels.insert(to, k);
    verify(&q, &Layout::no_reuse(&q)).unwrap();
    let e = verify_order(&q, schedule).expect_err("the check accepted a wrong order");
    assert!(
        e.0.contains("reads other values than in the schedule"),
        "{e}"
    );
}

/// The first kernel from `at` on that reads or writes `b`.
fn next(p: &KernelProgram, at: usize, b: BufferId, writes: bool) -> usize {
    let mut kernels = p.kernels.iter().enumerate().skip(at);
    let uses = |k: &Kernel| if writes { k.writes() } else { k.reads() };
    kernels.find(|(_, k)| uses(k).contains(&b)).unwrap().0
}

/// The memory is right in each of these orders, but a kernel reads a param
/// after its update, a param before it or a sum before all is added.
#[test]
fn an_order_with_other_values_than_the_schedule_is_refused() {
    let late_read = include_str!("../../frugl-codegen-c/tests/graphs/late_read.fgir");
    let from = schedule(&text::parse(late_read).unwrap()).unwrap();
    let mut p = from.clone();
    update_in_place(&mut p);
    let [w, v] = [0, 1].map(|i| p.persistent[i]);
    let update = next(&p, 0, w, true);
    let last_read = (0..update)
        .rev()
        .find(|&i| p.kernels[i].reads().contains(&w));
    misordered(&p, &from, update, last_read.unwrap());
    let update = next(&p, 0, v, true);
    misordered(&p, &from, next(&p, update + 1, v, false), update);

    let sum = "input x: f32[8,8]\n%x = input(x) : f32[8,8]\n%a = matmul(%x, %x) : f32[8,8]\n\
               %b = matmul_add(%x, %x, %a) : f32[8,8]\n%c = exp(%b) : f32[8,8]\n\
               output c = %c\n";
    let p = schedule(&text::parse(sum).unwrap()).unwrap();
    let read = p.kernels.len() - 1;
    misordered(&p, &p, read, read - 1);
}

/// The state of a scan decays, is read by a matmul and takes a product, all in
/// its own buffer. A reader after the product needs the value before it, so
/// then the product is added to a copy.
#[test]
fn a_state_takes_a_product_in_its_own_buffer() {
    let step = |late: &str| {
        let src = format!(
            "state s: f32[2,8,8] = zeros\ninput b: f32[2,1,8]\ninput d: f32[2,8,8]\n\
             %s = state(s) : f32[2,8,8]\n%b = input(b) : f32[2,1,8]\n\
             %d = input(d) : f32[2,8,8]\n%left = mul(%s, %d) : f32[2,8,8]\n\
             %read = matmul(%b, %left) : f32[2,1,8]\n\
             %new = matmul_add(%b, %read, %left, ta) : f32[2,8,8]\n{late}\
             output y = %y\nupdate s = %new\n"
        );
        let from = schedule(&text::parse(&src).unwrap()).unwrap();
        let mut p = from.clone();
        let done = update_in_place(&mut p).done;
        verify_order(&p, &from).unwrap();
        (done, p.kernels.len())
    };
    let before = "%y = matmul(%b, %new) : f32[2,1,8]\n";
    let after = "%y = matmul(%b, %left) : f32[2,1,8]\n";
    assert_eq!(step(before), (1, 4));
    assert_eq!(step(after), (1, 5));
}

/// Of a table in host memory the step copies the rows that the batch picks and
/// reads them in order. That is the schedule's value, but not with a row of
/// another size, the row after, the rows of another input or a late copy.
#[test]
fn rows_copied_from_host_memory_are_those_of_the_schedule() {
    let src = "param e: bf16[40,64] = normal(0.5)\ninput idx: i32[3,5]\ninput other: i32[3,5]\n\
               %e = param(e) : bf16[40,64]\n%idx = input(idx) : i32[3,5]\n\
               %o = input(other) : i32[3,5]\n%o1 = cast(%o) : f32[3,5]\n\
               %e1 = cast(%e) : f32[40,64]\n%x = gather(%e1, %idx, axis=0) : f32[3,5,64]\n\
               output x = %x\noutput o = %o1\n";
    let g = text::parse(src).unwrap();
    let (from, ..) = prepare(&g, Target::Cuda).unwrap();
    let (p, ..) =
        prepare_waiting(&g, Target::Cuda, &Waiting::in_memory(vec!["e".into()]), 0).unwrap();
    verify_order(&p, &from).unwrap();
    let copy = |k: &Arc<Kernel>| matches!(&k.body, KernelBody::Fetch(f) if f.rows.is_some());
    let at = p.kernels.iter().position(copy).unwrap();
    let KernelBody::Fetch(fetch) = &p.kernels[at].body else {
        unreachable!()
    };
    let (to, rows) = (fetch.to, fetch.rows.unwrap());
    let refused = |what: &str, change: &dyn Fn(&mut KernelProgram)| {
        let mut q = p.clone();
        change(&mut q);
        assert!(verify_order(&q, &from).is_err(), "{what}");
    };
    let with = |change: &dyn Fn(&mut frugl_sched::Rows)| {
        let mut r = rows;
        change(&mut r);
        move |q: &mut KernelProgram| {
            let KernelBody::Fetch(f) = &mut q.kernel_mut(at).body else {
                unreachable!()
            };
            f.rows = Some(r);
        }
    };
    refused("a row of another size", &with(&|r| r.bound /= 2));
    let other = |b: &&BufferId| **b != rows.at;
    let other = *p.inputs.iter().find(other).unwrap();
    refused("the rows of another input", &with(&|r| r.at = other));
    let reader = next(&p, at, to, false);
    refused("the row after", &|q| {
        let KernelBody::Loop(l) = &mut q.kernel_mut(reader).body else {
            unreachable!()
        };
        let mut reads = l.passes.iter_mut().flat_map(Pass::accesses_mut);
        reads.find(|a| a.buf == to).unwrap().offset += 64;
    });
    refused("a copy after its reader", &|q| q.kernels.swap(at, reader));
}

/// An update in place can leave a copy of a state to itself.
#[test]
fn a_state_that_keeps_its_value_is_taken() {
    let src = "param p: f32[4] = zeros\nstate s: f32[4] = zeros\n%p = param(p) : f32[4]\n\
               %s = state(s) : f32[4]\n%q = add(%p, %s) : f32[4]\noutput q = %q\n\
               update p = %q\nupdate s = %s\n";
    let from = schedule(&text::parse(src).unwrap()).unwrap();
    let mut p = from.clone();
    update_in_place(&mut p);
    let own = |k: &Arc<Kernel>| !k.reads().is_empty() && k.reads() == k.writes();
    assert!(p.kernels.iter().any(own));
    verify_order(&p, &from).unwrap();
}

/// A softmax stores its exps in its result and then divides them. In place
/// they are in the state, whose old value it never loads.
#[test]
fn an_update_that_loads_what_it_stored_is_taken() {
    let src = "input x: f32[4]\nstate s: f32[4] = zeros\n%x = input(x) : f32[4]\n\
               %y = softmax(%x) : f32[4]\nupdate s = %y\n";
    let g = text::parse(src).unwrap();
    for target in [Target::Cpu, Target::Gpu, Target::Cuda] {
        let (_, in_place, _) = prepare(&g, target).unwrap();
        assert_eq!(in_place, InPlace { done: 1, total: 1 });
    }
}

/// The same kernel must not load the old value of the state after its first
/// pass has stored there.
#[test]
fn an_update_that_loads_the_old_value_too_late_is_refused() {
    let src = "input x: f32[4]\nstate s: f32[4] = zeros\n%x = input(x) : f32[4]\n\
               %y = softmax(%x) : f32[4]\nupdate s = %y\n";
    let mut from = schedule(&text::parse(src).unwrap()).unwrap();
    let s = from.persistent[0];
    let KernelBody::Loop(l) = &mut from.kernel_mut(0).body else {
        panic!("a softmax is a loop")
    };
    // The last pass loads the state in place of the exps.
    let load = l.passes[2]
        .insts
        .iter_mut()
        .find_map(|(_, inst)| match inst {
            Inst::Load(a) => Some(a),
            _ => None,
        });
    load.unwrap().buf = s;
    let mut p = from.clone();
    let y = p.kernels[0].writes()[0];
    p.kernel_mut(0).rename(y, s);
    p.kernels.truncate(1);
    let e = verify_order(&p, &from).unwrap_err();
    assert!(e.0.contains("k0 `softmax"), "{e}");
}

/// Two stores of a kernel that had a buffer each must not both go to the
/// state: the later pass overwrites elements that it still has to load, or
/// that an earlier pass of a later iteration stores again.
#[test]
fn two_stores_in_one_state_are_refused() {
    let src = "input x: f32[4,4]\nstate s: f32[4,4] = zeros\n%x = input(x) : f32[4,4]\n\
               %y = softmax(%x) : f32[4,4]\nupdate s = %y\n";
    let mut from = schedule(&text::parse(src).unwrap()).unwrap();
    let s = from.persistent[0];
    let t = BufferId(from.buffers.len() as u32);
    let y = from.kernels[0].writes()[0];
    from.buffers.push(from.buffer(y).clone());
    let KernelBody::Loop(l) = &mut from.kernel_mut(0).body else {
        panic!("a softmax is a loop")
    };
    // The exps have a buffer of their own and the result is stored in
    // reverse order.
    l.passes[1].stores[0].access.buf = t;
    let last = &mut l.passes[2];
    let store = &mut last.stores[0].access;
    store.offset += 15;
    store.strides.iter_mut().for_each(|s| *s = -*s);
    for (_, inst) in &mut last.insts {
        if let Inst::Load(a) = inst {
            a.buf = t;
        }
    }
    for loads in [true, false] {
        if !loads {
            let KernelBody::Loop(l) = &mut from.kernel_mut(0).body else {
                unreachable!()
            };
            for (_, inst) in &mut l.passes[2].insts {
                if let Inst::Load(_) = inst {
                    *inst = Inst::Const(1.0);
                }
            }
        }
        let mut p = from.clone();
        p.kernel_mut(0).rename(y, s);
        p.kernels.truncate(1);
        verify_order(&p, &from).unwrap();
        p.kernel_mut(0).rename(t, s);
        let e = verify_order(&p, &from).unwrap_err();
        assert!(e.0.contains("k0 `softmax"), "loads: {loads}, {e}");
    }
}

/// Kernels that share nothing may run in any order.
#[test]
fn an_order_with_the_same_values_is_taken() {
    let src = "input x: f32[8,8]\n%x = input(x) : f32[8,8]\n%a = exp(%x) : f32[8,8]\n\
               %b = tanh(%x) : f32[8,8]\noutput a = %a\noutput b = %b\n";
    let p = schedule(&text::parse(src).unwrap()).unwrap();
    let mut q = p.clone();
    q.kernels.swap(0, 1);
    assert_ne!(p, q);
    verify_order(&q, &p).unwrap();
}
