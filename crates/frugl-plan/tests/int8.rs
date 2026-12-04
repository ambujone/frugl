//! The int8 codes of optimizer state: the step stores the codes and scales
//! that `Int8State::quantize` gives, reads back the values that
//! `Int8State::dequantize` gives, and storing read values again changes
//! nothing.

use frugl_interp::{Env, Tensor, eval_graph};
use frugl_ir::{DType, text};
use frugl_plan::{Allow, FitError, fit};

/// A param of 3 blocks whose state takes the value of the input `x` each
/// step, and an output that reads the state.
const STEP: &str = "param p: f32[3,256] = zeros\n\
                    state m.p: f32[3,256] = zeros for p\n\
                    input x: f32[3,256]\n\
                    %x = input(x) : f32[3,256]\n\
                    %m = state(m.p) : f32[3,256]\n\
                    %z = const(0.0) : f32[3,256]\n\
                    %y = add(%m, %z) : f32[3,256]\n\
                    output y = %y\n\
                    update m.p = %x\n";

/// Values over 12 orders of magnitude, of both signs, with zeros, and a
/// block of zeros.
fn values() -> Vec<f32> {
    let mut seed = 7u64;
    let mut x: Vec<f32> = (0..768)
        .map(|i| {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let u = (seed >> 11) as f64 / (1u64 << 53) as f64;
            let v = 10f64.powf(-12.0 * u) as f32;
            match i % 7 {
                0 => 0.0,
                1 | 4 => -v,
                _ => v,
            }
        })
        .collect();
    x[256..512].fill(0.0);
    x
}

#[test]
fn codes_match_the_step() {
    let g = text::parse(STEP).unwrap();
    let allow = Allow {
        activations: None,
        optimizer: Some(DType::I8),
    };
    let Err(FitError::TooBig { best, .. }) = fit(&g, Some(1), Allow::default()) else {
        panic!("a budget of 1 byte fits")
    };
    let f = fit(&g, Some(best.total_bytes() as u64 - 1), allow).unwrap();
    let q = &f.quantized.as_ref().unwrap().states[0];
    assert_eq!((q.block, q.shape.as_slice()), (256, &[3, 256][..]));
    let g = &f.graph;
    let mut env = Env::<f32>::new(g, 0);
    let x = values();
    let (codes, scales) = q.quantize(&x);
    assert_eq!(scales[1], 0.0);
    for (&c, &v) in codes.iter().zip(&x) {
        assert_eq!(c == 0, v == 0.0, "{v} gets code {c}");
        assert_eq!(c < 0, v < 0.0);
    }

    // Step 1 stores the codes of x. Step 2 reads them back.
    for step in 0..2 {
        let t = Tensor::new([3, 256], x.clone());
        env.set(g, "x", t).unwrap();
        let y = eval_graph(g, &mut env).unwrap().remove(0).data;
        let got: Vec<i8> = env.states[q.codes as usize]
            .data
            .iter()
            .map(|&c| c as i8)
            .collect();
        assert_eq!(got, codes);
        assert_eq!(env.states[q.scales as usize].data, scales);
        if step == 1 {
            let want = q.dequantize(&codes, &scales);
            let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
            assert_eq!(bits(&y), bits(&want));
            assert_eq!(q.quantize(&want), (codes.clone(), scales.clone()));
            // The largest value of each block is its scale, exactly.
            for (b, &s) in want.chunks(256).zip(&scales) {
                assert_eq!(b.iter().fold(0f32, |m, v| m.max(v.abs())), s);
            }
        }
    }
}
