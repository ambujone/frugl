//! Convolutions and their gradients.

use frugl_sched::{Conv, ConvOf};

/// The parts of a convolution that threads may split: its images, or its
/// filters for the gradient of these.
pub fn parts(c: &Conv) -> usize {
    match c.of {
        ConvOf::Weight => c.w[0],
        ConvOf::Output | ConvOf::Input => c.x[0],
    }
}

/// Computes the parts `lo..hi` of `c`. The products of each element are
/// added in the order of `Op::Conv2d` and its gradients.
///
/// # Safety
///
/// `args` and `out` are where the elements of the args and of the result of
/// `c` start, and no other thread uses these parts of the result.
pub unsafe fn run(c: &Conv, args: [*const f32; 2], out: *mut f32, lo: usize, hi: usize) {
    let ([images, chans, h, w], [filters, _, kh, kw], [_, _, oh, ow]) = (c.x, c.w, c.y());
    let (images, filters) = match c.of {
        ConvOf::Weight => (0..images, lo..hi),
        ConvOf::Output | ConvOf::Input => (lo..hi, 0..filters),
    };
    let (part, all) = (c.elems()[2] / parts(c), c.stride);
    // SAFETY: the result has `part` elements in each part. Each index below
    // is one of a place in the shapes of the convolution.
    unsafe {
        std::slice::from_raw_parts_mut(out.add(lo * part), (hi - lo) * part).fill(0.0);
        for n in images {
            for o in filters.clone() {
                for ch in 0..chans {
                    let filter = (o * chans + ch) * kh * kw;
                    let plane = (n * chans + ch) * h * w;
                    let y = (n * c.w[0] + o) * oh * ow;
                    for pq in 0..kh * kw {
                        let (p, q, f) = (pq / kw, pq % kw, filter + pq);
                        for i in 0..oh {
                            let x = plane + (i * all + p) * w + q;
                            let y = y + i * ow;
                            line(c.of, all, ow, args, out, [x, f, y]);
                        }
                    }
                }
            }
        }
    }
}

/// Adds the products of one element of a filter with a line of `n` places,
/// where the elements of the input, the filter and the output start at `at`.
#[inline(always)]
unsafe fn line(
    of: ConvOf,
    stride: usize,
    n: usize,
    [a, b]: [*const f32; 2],
    out: *mut f32,
    at: [usize; 3],
) {
    let [x, f, y] = at;
    // SAFETY: as in `run`.
    unsafe {
        match of {
            ConvOf::Output => {
                let f = *b.add(f);
                for j in 0..n {
                    *out.add(y + j) += *a.add(x + j * stride) * f;
                }
            }
            ConvOf::Input => {
                let f = *b.add(f);
                for j in 0..n {
                    *out.add(x + j * stride) += *a.add(y + j) * f;
                }
            }
            ConvOf::Weight => {
                let mut sum = *out.add(f);
                for j in 0..n {
                    sum += *a.add(y + j) * *b.add(x + j * stride);
                }
                *out.add(f) = sum;
            }
        }
    }
}
