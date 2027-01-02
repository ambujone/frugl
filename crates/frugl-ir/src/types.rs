use std::fmt;

/// Element type of a tensor or buffer.
///
/// All arithmetic is computed in f32. `BF16`, `F16` and `I8` are storage
/// formats: a load converts to f32 (or to i32 for `I8`). A store to `BF16`
/// or `F16` rounds to nearest, ties to even, and a store to `I8` truncates
/// toward zero and saturates, with NaN becoming 0, as Rust's `as` does.
/// `I32` is used for gather indices, cross-entropy targets, `iota`,
/// comparisons and `add`, `sub` and `mul`. `Bool` is only produced by
/// comparisons and consumed by `where` and `cast`.
///
/// `Q8`, `Q4` and `Fp4` store weights quantized in blocks of [`QBLOCK`] values
/// that follow each other in row-major order, so the last dim of a
/// quantized tensor is a multiple of `QBLOCK`. Each block has one bf16
/// scale `s`, which for `Q8` and `Q4` is 0 or at least [`TINY`] in
/// magnitude. Value `i` of a block is `code[i] * s`, computed in f32, with an
/// integer code from -127 to 127 for `Q8` and from -8 to 7 for `Q4`. A
/// tensor's bytes are its codes, one byte each for `Q8` and two per byte for
/// `Q4`, then its scales. In each block of `Q4`, byte `j` holds code `j` in
/// its low 4 bits and code `j + 16` in its high 4 bits, each plus 8. Only a
/// param may be quantized, and only a cast reads it.
///
/// `Ternary` stores weights that are `-s`, 0 or `s` exactly, with an f16
/// scale `s` for each 128 values (see [`DType::block`]). Its codes are -1, 0
/// and 1. Byte `j` holds codes `4 * j` to `4 * j + 3`, each plus 1 in 2 bits,
/// the first in the lowest.
///
/// `Fp4` has the bytes of `Q4` with another meaning of the 4 bits of a
/// code: the high one is the sign and the others pick the magnitude from
/// [`FP4`]. Those are the values of MXFP4 (OCP E2M1) times 2, so a block of
/// MXFP4 is held exactly with half its scale. There is one zero: a code
/// with only the sign gives +0.
#[derive(Copy, Clone, PartialEq, Eq, Hash, Debug)]
pub enum DType {
    F32,
    BF16,
    F16,
    I32,
    I8,
    Bool,
    Q8,
    Q4,
    Ternary,
    Fp4,
}

/// Values per block of `Q8` and `Q4`, which share one scale.
pub const QBLOCK: usize = 32;

/// 2^-100. A decay, a state after it and the scale of a quantized block are 0
/// below this. Many processors compute far slower with subnormal numbers,
/// those below 2^-126. The product of what is left with any number from
/// 2^-26 on is none.
pub const TINY: f32 = f32::from_bits(27 << 23);

/// The magnitudes of the codes of [`DType::Fp4`], by their low 3 bits.
pub const FP4: [i32; 8] = [0, 1, 2, 3, 4, 6, 8, 12];

/// The number that the 4 bits `n` stand for in [`DType::Fp4`]. It has no
/// branch and no load, so the compiler takes several at a time.
#[inline(always)]
pub const fn fp4_code(n: u8) -> i32 {
    /// The magnitudes, 4 bits each.
    const ALL: u32 = 0xC864_3210;
    let v = (ALL >> (4 * (n & 7) as u32) & 15) as i32;
    let sign = -((n >> 3 & 1) as i32);
    (v ^ sign) - sign
}

impl DType {
    pub const ALL: [DType; 10] = [
        DType::F32,
        DType::BF16,
        DType::F16,
        DType::I32,
        DType::I8,
        DType::Bool,
        DType::Q8,
        DType::Q4,
        DType::Ternary,
        DType::Fp4,
    ];

    /// Name used in the text format and in diagnostics.
    pub fn name(self) -> &'static str {
        match self {
            DType::F32 => "f32",
            DType::BF16 => "bf16",
            DType::F16 => "f16",
            DType::I32 => "i32",
            DType::I8 => "i8",
            DType::Bool => "bool",
            DType::Q8 => "q8",
            DType::Q4 => "q4",
            DType::Ternary => "ternary",
            DType::Fp4 => "fp4",
        }
    }

    pub fn from_name(s: &str) -> Option<DType> {
        DType::ALL.into_iter().find(|d| d.name() == s)
    }

    /// Storage size of one element in bytes. A quantized dtype has none:
    /// see [`DType::bytes`].
    pub fn size(self) -> usize {
        match self {
            DType::F32 | DType::I32 => 4,
            DType::BF16 | DType::F16 => 2,
            DType::I8 | DType::Bool => 1,
            DType::Q8 | DType::Q4 | DType::Ternary | DType::Fp4 => {
                panic!("{self} has no size per element")
            }
        }
    }

    /// Storage size of `elems` elements in bytes, with the scales of a
    /// quantized dtype.
    pub fn bytes(self, elems: usize) -> u64 {
        match self {
            d if d.is_quantized() => {
                d.code_bytes(elems) + d.scale_bytes(elems.next_multiple_of(d.block()))
            }
            d => elems as u64 * d.size() as u64,
        }
    }

    /// The values that share a scale in a quantized dtype. The blocks of the
    /// others are of no meaning and as long as those of `Q8`.
    pub fn block(self) -> usize {
        match self {
            DType::Ternary => 128,
            _ => QBLOCK,
        }
    }

    /// The bytes of the scales of the first `elems` elements of a quantized
    /// dtype, whole blocks.
    pub fn scale_bytes(self, elems: usize) -> u64 {
        2 * (elems / self.block()) as u64
    }

    /// The bytes of the codes of `elems` elements of a quantized dtype,
    /// which come before its scales.
    pub fn code_bytes(self, elems: usize) -> u64 {
        match self {
            DType::Q8 => elems as u64,
            DType::Q4 | DType::Fp4 => elems.div_ceil(2) as u64,
            DType::Ternary => elems.div_ceil(4) as u64,
            d => panic!("{d} is not quantized"),
        }
    }

    pub fn is_quantized(self) -> bool {
        matches!(self, DType::Q8 | DType::Q4 | DType::Ternary | DType::Fp4)
    }

    pub fn is_float(self) -> bool {
        matches!(self, DType::F32 | DType::BF16 | DType::F16)
    }

    pub fn is_int(self) -> bool {
        matches!(self, DType::I32 | DType::I8)
    }
}

impl fmt::Display for DType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

/// A statically shaped tensor type. Layout is row-major (the last axis is
/// contiguous). Every dimension is at least 1 and rank 0 is a scalar.
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub struct TensorType {
    pub dtype: DType,
    pub shape: Vec<usize>,
}

impl TensorType {
    pub fn new(dtype: DType, shape: impl Into<Vec<usize>>) -> TensorType {
        TensorType {
            dtype,
            shape: shape.into(),
        }
    }

    pub fn scalar(dtype: DType) -> TensorType {
        TensorType::new(dtype, [])
    }

    pub fn rank(&self) -> usize {
        self.shape.len()
    }

    /// Checks that the type has at most 2^60 elements, so that its size in
    /// bytes and its strides fit in 64 bits. [`TensorType::elems`] and
    /// [`TensorType::bytes`] are safe to call after this. The limit is the
    /// same on every target.
    pub fn check_size(&self) -> Result<(), String> {
        let elems = self
            .shape
            .iter()
            .try_fold(1u64, |n, &d| n.checked_mul(d as u64));
        match elems {
            Some(n) if n <= 1 << 60 => Ok(()),
            _ => Err(format!(
                "{self} is too large: a tensor has at most 2^60 elements"
            )),
        }
    }

    /// Number of elements (1 for a scalar).
    pub fn elems(&self) -> usize {
        self.shape.iter().product()
    }

    /// Size in bytes. Sizes are 64-bit on every target, so that a step is
    /// planned the same way in 32-bit WebAssembly.
    pub fn bytes(&self) -> u64 {
        self.dtype.bytes(self.elems())
    }

    pub fn with_dtype(&self, dtype: DType) -> TensorType {
        TensorType::new(dtype, self.shape.clone())
    }

    pub fn with_shape(&self, shape: impl Into<Vec<usize>>) -> TensorType {
        TensorType::new(self.dtype, shape)
    }
}

impl fmt::Display for TensorType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}[", self.dtype)?;
        for (i, d) in self.shape.iter().enumerate() {
            if i > 0 {
                f.write_str(",")?;
            }
            write!(f, "{d}")?;
        }
        f.write_str("]")
    }
}

/// Adds up sizes in bytes. Fails if the sum is above `i64::MAX`, the most
/// that one allocation can have on a 64-bit computer. The limit is the same
/// on every target. Each size fits in 64 bits, as that of a type that passes
/// [`TensorType::check_size`] does.
pub fn sum_bytes(sizes: impl IntoIterator<Item = u64>) -> Result<u64, String> {
    sizes
        .into_iter()
        .try_fold(0u64, |sum, n| sum.checked_add(n))
        .filter(|&sum| sum <= i64::MAX as u64)
        .ok_or_else(|| "the program needs more memory than a computer can address".into())
}

/// Row-major strides, in elements, for `shape`.
pub fn contiguous_strides(shape: &[usize]) -> Vec<usize> {
    let mut strides = vec![1; shape.len()];
    for i in (0..shape.len().saturating_sub(1)).rev() {
        strides[i] = strides[i + 1] * shape[i + 1];
    }
    strides
}

/// A byte range `lo..hi` in source file `file`. File numbers are assigned by
/// the front end's source map.
#[derive(Copy, Clone, PartialEq, Eq, Hash, Debug)]
pub struct Span {
    pub file: u32,
    pub lo: u32,
    pub hi: u32,
}

/// Which part of the training step a node or kernel belongs to.
#[derive(Copy, Clone, PartialEq, Eq, Hash, Debug, Default)]
pub enum Phase {
    #[default]
    Forward,
    Backward,
    /// Optimizer update of a persistent buffer.
    Update,
    /// A forward value recomputed during the backward pass.
    Recompute,
}

impl Phase {
    pub const ALL: [Phase; 4] = [
        Phase::Forward,
        Phase::Backward,
        Phase::Update,
        Phase::Recompute,
    ];

    pub fn name(self) -> &'static str {
        match self {
            Phase::Forward => "fwd",
            Phase::Backward => "bwd",
            Phase::Update => "update",
            Phase::Recompute => "recompute",
        }
    }

    pub fn from_name(s: &str) -> Option<Phase> {
        Phase::ALL.into_iter().find(|p| p.name() == s)
    }
}

/// Where a node or kernel came from. Reports, `explain` and debugging map
/// generated code back to source through this.
#[derive(Clone, PartialEq, Eq, Hash, Debug, Default)]
pub struct Origin {
    pub span: Option<Span>,
    /// Slash-separated scope path, for example `fwd/l7/mlp/gelu`.
    pub scope: String,
    /// Index of the unrolled layer, if the node belongs to one.
    pub layer: Option<u16>,
    pub phase: Phase,
}

impl Origin {
    pub fn scope(scope: impl Into<String>) -> Origin {
        Origin {
            scope: scope.into(),
            ..Origin::default()
        }
    }

    pub fn is_default(&self) -> bool {
        *self == Origin::default()
    }
}
