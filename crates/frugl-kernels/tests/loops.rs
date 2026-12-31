//! Loops whose order matters, written by hand. Each result is that of one
//! element after the other, whatever a chunk or a thread would like to do.

use frugl_ir::{BinaryOp, DType, Origin, ReduceOp};
use frugl_kernels::Step;
use frugl_sched::*;
use std::sync::Arc;

fn at(buf: u32, offset: usize, strides: &[isize]) -> Access {
    Access {
        buf: BufferId(buf),
        offset: offset as _,
        strides: strides.to_vec(),
        index: None,
    }
}

fn load(buf: u32, strides: &[isize]) -> Inst {
    Inst::Load(at(buf, 0, strides))
}

fn store(access: Access, value: u32) -> Store {
    Store {
        access,
        value: Reg(value),
        accumulate: false,
        checked: false,
    }
}

fn pass(inner: &[usize], insts: Vec<(u32, Inst)>, stores: Vec<Store>) -> Pass {
    Pass {
        inner: inner.to_vec(),
        insts: insts.into_iter().map(|(r, i)| (Reg(r), i)).collect(),
        stores,
        ..Pass::default()
    }
}

fn nest(outer: &[usize], parallel: bool, regs: usize, passes: Vec<Pass>) -> LoopNest {
    LoopNest {
        outer: outer.to_vec(),
        parallel,
        ordered: 0,
        regs: vec![DType::F32; regs],
        passes,
    }
}

/// Runs `nest` on `threads` threads on buffers that start as `data`, which
/// it gives back.
fn run(nest: LoopNest, threads: usize, data: &[Vec<f32>]) -> Vec<Vec<f32>> {
    let size = data
        .iter()
        .map(Vec::len)
        .max()
        .unwrap()
        .next_multiple_of(16);
    let buffer = |d: &Vec<f32>| Buffer {
        name: String::new(),
        dtype: DType::F32,
        elems: d.len(),
        kind: BufKind::Temp,
        init: None,
        origin: Origin::default(),
    };
    let program = KernelProgram {
        buffers: data.iter().map(buffer).collect(),
        kernels: vec![Arc::new(Kernel {
            body: KernelBody::Loop(nest),
            label: String::new(),
            origin: Origin::default(),
            nodes: Vec::new(),
        })],
        inputs: Vec::new(),
        scalars: Vec::new(),
        outputs: Vec::new(),
        persistent: Vec::new(),
        refresh: Vec::new(),
        host: vec![],
        disk: 0,
        kept: 0,
        cache: 0,
    };
    let addr: Vec<u64> = (0..data.len()).map(|k| (4 * size * k) as u64).collect();
    let step = Step::new(&program, &addr, threads, None);
    let mut arena = vec![[0f32; 16]; size / 16 * data.len() + 4];
    let arena = arena.as_flattened_mut();
    let start = arena.as_ptr().align_offset(64);
    let arena = &mut arena[start..];
    for (k, d) in data.iter().enumerate() {
        arena[k * size..][..d.len()].copy_from_slice(d);
    }
    // SAFETY: the arena is aligned to 64 bytes and holds each buffer at its
    // address. The program has no inputs and no scalars.
    unsafe { step.run(arena.as_mut_ptr().cast(), &[], &[]) }.unwrap();
    (data.iter().enumerate())
        .map(|(k, d)| arena[k * size..][..d.len()].to_vec())
        .collect()
}

fn count(n: usize) -> Vec<f32> {
    (1..=n).map(|x| x as f32).collect()
}

#[test]
fn two_passes_read_the_same_sum() {
    let mul = |x, y| Inst::Binary(BinaryOp::Mul, Reg(x), Reg(y));
    let mut sum = pass(&[4], vec![(0, load(0, &[4, 1]))], vec![]);
    sum.reductions.push(Reduction {
        acc: Reg(1),
        op: ReduceOp::Sum,
        value: Reg(0),
        wide: false,
    });
    let first = vec![
        (2, load(0, &[4, 1])),
        (3, load(1, &[0, 0])),
        (4, mul(2, 1)),
        (5, mul(4, 3)),
    ];
    let first = pass(&[4], first, vec![store(at(2, 0, &[4, 1]), 5)]);
    let then = vec![(6, load(0, &[4, 1])), (7, mul(6, 1))];
    let then = pass(&[4], then, vec![store(at(3, 0, &[4, 1]), 7)]);
    let nest = nest(&[2], true, 8, vec![sum, first, then]);
    let got = run(nest, 1, &[count(8), vec![10.0], vec![0.0; 8], vec![0.0; 8]]);
    let want: Vec<f32> = [1., 2., 3., 4., 5., 6., 7., 8.]
        .iter()
        .zip([10., 10., 10., 10., 26., 26., 26., 26.])
        .map(|(x, sum)| x * sum)
        .collect();
    assert_eq!(got[2], want.iter().map(|x| x * 10.0).collect::<Vec<_>>());
    assert_eq!(got[3], want);
}

#[test]
fn a_store_does_not_change_what_was_read() {
    let read = vec![(0, load(0, &[1])), (1, load(1, &[1]))];
    let swap = vec![store(at(0, 0, &[1]), 1), store(at(1, 0, &[1]), 0)];
    let nest = nest(&[], false, 2, vec![pass(&[40], read, swap)]);
    let (x, y) = (count(40), vec![0.5; 40]);
    assert_eq!(run(nest, 1, &[x.clone(), y.clone()]), [y, x]);
}

#[test]
fn an_element_reads_what_the_one_before_stored() {
    let read = vec![(0, load(0, &[1]))];
    let next = pass(&[40], read, vec![store(at(0, 1, &[1]), 0)]);
    let got = run(nest(&[], false, 1, vec![next]), 1, &[count(41)]);
    assert_eq!(got[0], [1.0; 41]);
}

/// Each row of `rows` copies the one before.
fn rows_in_order(rows: usize, len: usize, threads: usize) {
    let strides = [len as isize, 1];
    let same = |op, x| Inst::Binary(op, Reg(x), Reg(x));
    let copy = vec![
        (0, load(0, &strides)),
        (1, same(BinaryOp::Max, 0)),
        (2, same(BinaryOp::Min, 1)),
    ];
    let next = pass(&[len], copy, vec![store(at(0, len, &strides), 2)]);
    let nest = nest(&[rows], false, 3, vec![next]);
    let got = run(nest, threads, &[count(len * (rows + 1))]);
    let first = count(len);
    for row in got[0].chunks(len) {
        assert!(row == first, "{rows} rows of {len} on {threads} threads");
    }
}

#[test]
fn a_row_reads_what_the_one_before_stored() {
    rows_in_order(20, 4, 1);
}

#[test]
fn threads_leave_rows_that_need_each_other_in_order() {
    rows_in_order(256, 1500, 4);
}

/// `steps` are those of the four loops in the place of a store. The third
/// loop is short, so frugl would like to run the second one inside it.
fn last_store_stays(from: [isize; 4], to: [isize; 4]) {
    let dims = [2, 9, 3, 4];
    let copy = vec![(0, load(0, &from))];
    let copy = pass(&dims[3..], copy, vec![store(at(1, 0, &to), 0)]);
    let (x, mut want) = (count(1000), vec![0.0; 1000]);
    for k in 0..2 * 9 * 3 * 4 {
        let i = [k / 108, k / 12 % 9, k / 4 % 3, k % 4];
        let at = |steps: [isize; 4]| (0..4).map(|d| i[d] * steps[d] as usize).sum::<usize>();
        want[at(to)] = x[at(from)];
    }
    let copy = nest(&dims[..3], false, 1, vec![copy]);
    assert_eq!(run(copy, 1, &[x, vec![0.0; 1000]])[1], want);
}

#[test]
fn the_last_of_several_stores_to_a_place_stays() {
    last_store_stays([108, 12, 4, 1], [64, 4, 4, 1]);
    last_store_stays([250, 25, 6, 1], [64, 4, 4, 1]);
    last_store_stays([250, 25, 6, 1], [64, 0, 4, 1]);
}
