//! Convolutions and their gradients against sums in the order of
//! `Op::Conv2d`, bit for bit. It needs no C compiler, so it runs on every
//! processor that has kernels of its own.

use frugl_ir::{DType, Origin};
use frugl_kernels::Step;
use frugl_sched::{BufKind, Buffer, BufferId, Conv, ConvOf, Kernel, KernelBody, KernelProgram};
use std::sync::Arc;

/// The result of `c`, one product after the other.
fn plain(c: &Conv, a: &[f32], b: &[f32]) -> Vec<f32> {
    let ([images, chans, h, w], [filters, _, kh, kw], [_, _, oh, ow]) = (c.x, c.w, c.y());
    let mut out = vec![0f32; c.elems()[2]];
    for n in 0..images {
        for o in 0..filters {
            for ch in 0..chans {
                for (p, q) in (0..kh).flat_map(|p| (0..kw).map(move |q| (p, q))) {
                    for (i, j) in (0..oh).flat_map(|i| (0..ow).map(move |j| (i, j))) {
                        let x = ((n * chans + ch) * h + i * c.stride + p) * w + j * c.stride + q;
                        let f = ((o * chans + ch) * kh + p) * kw + q;
                        let y = ((n * filters + o) * oh + i) * ow + j;
                        match c.of {
                            ConvOf::Output => out[y] += a[x] * b[f],
                            ConvOf::Input => out[x] += a[y] * b[f],
                            ConvOf::Weight => out[f] += a[y] * b[x],
                        }
                    }
                }
            }
        }
    }
    out
}

fn run(c: &Conv, a: &[f32], b: &[f32], threads: usize) -> Vec<f32> {
    let elems = c.elems();
    let buffer = |elems: usize| Buffer {
        name: String::new(),
        dtype: DType::F32,
        elems,
        kind: BufKind::Temp,
        init: None,
        origin: Origin::default(),
    };
    let elems = [elems[0], elems[1], c.room_elems(), elems[2]];
    let program = KernelProgram {
        buffers: elems.into_iter().map(buffer).collect(),
        kernels: vec![Arc::new(Kernel {
            body: KernelBody::Conv(c.clone()),
            label: String::new(),
            origin: Origin::default(),
            nodes: Vec::new(),
        })],
        ..KernelProgram::default()
    };
    let [a_len, b_len, room, out] = elems.map(|n| n.next_multiple_of(16));
    let out_at = a_len + b_len + room;
    let addr = [0, a_len, a_len + b_len, out_at].map(|n| 4 * n as u64);
    let step = Step::new_split(&program, &addr, threads, None);
    // What a kernel must not touch or read is NaN.
    let mut arena = vec![[f32::NAN; 4]; (out_at + out) / 4 + 1];
    let numbers = arena.as_flattened_mut();
    numbers[..a.len()].copy_from_slice(a);
    numbers[a_len..][..b.len()].copy_from_slice(b);
    // SAFETY: the arena has room for the buffers. The program has no inputs
    // and no scalars.
    unsafe { step.run(numbers.as_mut_ptr().cast(), &[], &[]) }.unwrap();
    assert!(numbers[out_at + elems[3]..].iter().all(|x| x.is_nan()));
    numbers[out_at..][..elems[3]].to_vec()
}

/// Calls `test` with convolutions of many sizes, with numbers below `n` for
/// it.
fn each(mut test: impl FnMut(&Conv, &mut dyn FnMut(usize) -> usize)) {
    let mut seed = 1u64;
    let mut below = move |n: usize| {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        (seed >> 11) as usize % n
    };
    for k in 0..240 {
        let of = [ConvOf::Output, ConvOf::Input, ConvOf::Weight][k % 3];
        let (kh, kw) = (1 + below(4), 1 + below(4));
        let most = if k % 20 < 3 { 40 } else { 9 };
        let x = [
            1 + below(3),
            1 + below(20),
            kh + below(most),
            kw + below(most),
        ];
        let conv = Conv {
            of,
            x,
            w: [1 + below(36), x[1], kh, kw],
            stride: 1 + below(3),
            args: [(BufferId(0), 0), (BufferId(1), 0)],
            out: BufferId(3),
            room: Some(BufferId(2)),
        };
        test(&conv, &mut below);
    }
}

fn check(c: &Conv, got: &[f32], want: &[f32]) {
    for (i, (x, y)) in got.iter().zip(want).enumerate() {
        let same = x.to_bits() == y.to_bits() || x.is_nan() && y.is_nan();
        assert!(same, "element {i} is {x} and not {y}: {c:?}");
    }
}

#[test]
fn convolutions_have_the_bits_of_plain_sums() {
    each(|c, below| {
        let mut data =
            |n: usize| -> Vec<f32> { (0..n).map(|_| below(1 << 20) as f32 / 3e5 - 1.7).collect() };
        let (a, mut b) = (data(c.elems()[0]), data(c.elems()[1]));
        let threads = 1 + below(4);
        check(c, &run(c, &a, &b, threads), &plain(c, &a, &b));
        // Only the elements that a number belongs to may see that it is not
        // finite.
        let bad = below(b.len());
        b[bad] = [f32::INFINITY, f32::NAN][below(2)];
        check(c, &run(c, &a, &b, threads), &plain(c, &a, &b));
    });
}
