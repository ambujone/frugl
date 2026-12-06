//! The random bits of [`Op::Dropout`](crate::Op::Dropout).
//!
//! A dropout mask is a pure function of the op's seed, the step number and
//! the element index. It is computed with a counter-based generator, so no
//! state is carried from one element or step to the next. The interpreter
//! calls these functions, and the C and Metal backends emit the same
//! integer arithmetic, so all of them drop the same elements.

/// Philox2x32 with 10 rounds (Salmon, Moraes, Dror and Shaw, "Parallel
/// random numbers: as easy as 1, 2, 3", 2011).
pub fn philox2x32(counter: [u32; 2], key: u32) -> [u32; 2] {
    let [mut x0, mut x1] = counter;
    let mut k = key;
    for _ in 0..10 {
        let m = x0 as u64 * 0xD256_D193;
        x0 = (m >> 32) as u32 ^ k ^ x1;
        x1 = m as u32;
        k = k.wrapping_add(0x9E37_79B9);
    }
    [x0, x1]
}

/// 24 random bits for element `index` of the dropout with `seed` at step
/// `step`: the top bits of Philox2x32 with the counter `(index, step)` and
/// the key `seed`.
pub fn bits(seed: u32, step: i32, index: u32) -> u32 {
    philox2x32([index, step as u32], seed)[0] >> 8
}

/// The smallest value of [`bits`] that keeps an element when the drop
/// probability is `p`: `p * 2^24`, rounded to nearest. An element is
/// dropped with probability `threshold(p) / 2^24`.
pub fn threshold(p: f64) -> u32 {
    (p * (1u32 << 24) as f64).round() as u32
}

/// The factor `1 / (1 - p)` that kept elements are multiplied by.
pub fn scale(p: f64) -> f64 {
    1.0 / (1.0 - p)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The known answers of the Random123 library for philox2x32 with 10
    /// rounds.
    #[test]
    fn philox_matches_the_known_answers() {
        assert_eq!(philox2x32([0, 0], 0), [0xff1d_ae59, 0x6cd1_0df2]);
        assert_eq!(
            philox2x32([0xffff_ffff, 0xffff_ffff], 0xffff_ffff),
            [0x2c3f_628b, 0xab4f_d7ad]
        );
        assert_eq!(
            philox2x32([0x243f_6a88, 0x85a3_08d3], 0x1319_8a2e),
            [0xdd7c_e038, 0xf62a_4c12]
        );
    }

    #[test]
    fn threshold_covers_the_range() {
        assert_eq!(threshold(0.0), 0);
        assert_eq!(threshold(0.5), 1 << 23);
        assert_eq!(threshold(0.1), 1_677_722);
        assert!(threshold(0.999_999_999) == 1 << 24);
    }
}
