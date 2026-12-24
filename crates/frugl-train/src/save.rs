//! What a run saves of its model and whether that is worth a file.

use crate::{Engine, Trainer};
use frugl_interp::{Env, Float};
use frugl_ir::{DType, Graph, Leaf, Persistent};

/// Whether the params are broken after the `k`th step of a run, which had
/// this loss, so that no later step can repair the model. A step computes its
/// loss before it writes the params, so the loss alone does not tell. While it
/// is finite the run looks only after the steps 1, 2, 4, 8 and so on.
pub(crate) fn is_broken_after(engine: &mut impl Engine, k: u64, loss: f64) -> bool {
    (!loss.is_finite() || k.is_power_of_two()) && engine.is_broken()
}

/// The params that the updates of `g` write.
pub(crate) fn trained(g: &Graph) -> impl Iterator<Item = u32> {
    g.updates.iter().filter_map(|u| match u.target {
        Persistent::Param(p) => Some(p),
        Persistent::State(_) => None,
    })
}

/// Whether the `dtype` values in `bytes` are all finite. Those that are no
/// floats always are.
pub(crate) fn all_finite(bytes: &[u8], dtype: DType) -> bool {
    // An exponent of all ones is an infinity or a NaN. The largest value
    // without its sign tells, which compilers find with vectors.
    let below = |infinity: u16| {
        let values = bytes.as_chunks::<2>().0.iter();
        let max = values.fold(0, |m, b| m.max(u16::from_ne_bytes(*b) & 0x7fff));
        max < infinity
    };
    match dtype {
        DType::F32 => {
            let values = bytes.as_chunks::<4>().0.iter();
            let max = values.fold(0, |m, b| m.max(u32::from_ne_bytes(*b) & 0x7fff_ffff));
            max < 0x7f80_0000
        }
        DType::BF16 => below(0x7f80),
        DType::F16 => below(0x7c00),
        _ => true,
    }
}

impl Trainer {
    /// Whether a param that trains is NaN or infinite in f32, as a file holds
    /// it. The optimizer state does not count, since an infinity there can
    /// leave the params as they should be.
    pub fn is_broken<F: Float>(&self, env: &Env<F>) -> bool {
        let g = &self.step;
        trained(g).any(|p| {
            env.get(g, Leaf::Param(p))
                .is_ok_and(|v| v.data.iter().any(|v| !(v.to_f64() as f32).is_finite()))
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn finds_nan_and_infinity_in_every_float_type() {
        let finite = |bits: &[u16], d| {
            let bytes: Vec<u8> = bits.iter().flat_map(|b| b.to_ne_bytes()).collect();
            all_finite(&bytes, d)
        };
        assert!(finite(&[0, 0xff7f, 0x7f7f], DType::BF16));
        assert!(!finite(&[0, 0xff80, 0], DType::BF16));
        assert!(finite(&[0xfbff, 0x7bff], DType::F16));
        assert!(!finite(&[0x7c01, 0], DType::F16));
        for (v, want) in [
            (f32::MIN, true),
            (f32::NAN, false),
            (f32::NEG_INFINITY, false),
        ] {
            let bytes = [1f32, v, 0.0].map(f32::to_ne_bytes).concat();
            assert_eq!(all_finite(&bytes, DType::F32), want, "{v}");
        }
        assert!(all_finite(&[0xff; 8], DType::I32));
    }
}
