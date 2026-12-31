//! Scheduling of Graph IR into Kernel IR.
//!
//! [`schedule`] lowers a validated [`frugl_ir::Graph`] to a [`KernelProgram`]
//! with one kernel per computing op, except that an elementwise op read only
//! once, by another elementwise op, a reduction, a softmax, a causal mask,
//! a dropout, a concat or a pad, is fused into its reader's loop, and so is
//! a pad read by an elementwise op. Views (reshape, permute, broadcast,
//! slice) become strides of the consuming kernel's accesses. A copy is made
//! only where a GEMM operand, a reshape, an output or an update needs a
//! contiguous buffer. For [`Target::Cuda`], a matmul that only an add reads
//! adds its products to the other operand where a GEMM stored it, and the
//! products of one value with several small matrices that the step trains run
//! as one GEMM. For a GPU ([`Target::gpu`]) the ops around a softmax and
//! short sums are fused into their readers too, and copies that another
//! kernel can stand in for are dropped.
//! [`Layout::no_reuse`] gives every buffer its own arena range and
//! `frugl-plan` makes layouts that reuse memory.

mod attention;
mod copies;
mod experts;
mod half;
mod heads;
mod iota;
mod join;
mod kir;
mod layout;
mod masked;
mod merge;
mod near;
mod parts;
mod rows;
mod schedule;
mod shared;
mod spans;

pub use attention::{Attention, fuse_attention};
pub use experts::{Cache, Keep, Waits, through_cache};
pub use half::{F16_PRODUCTS, unpack};
pub use iota::Iota;
pub use join::joined_gradients;
pub use kir::{
    Access, BufKind, Buffer, BufferId, Conv, ConvOf, Crossing, Fetch, Gemm, Indexed, Inst, Kernel,
    KernelBody, KernelProgram, Limit, LoopNest, Matrix, Pass, Pick, Reduction, Reg, Rows, Store,
    Table, Touch, Way, one_to_one,
};
pub use layout::{ALIGN, Arena, DISK_ALIGN, Layout};
pub use masked::{Masked, Part, SIDE};
pub use merge::merge;
pub use near::{REACH, gather};
pub use parts::{PART, in_parts, never_in_parts, scores, split};
pub use rows::{RowLaunch, rows};
pub use schedule::{
    SchedError, Target, Values, compute_dtype, fusing_readers, is_view, schedule, schedule_for,
    values,
};
pub use shared::{by_frozen, in_f16, may_be_f16};
pub use spans::{DiskPart, Move, bytes_on_disk, most_in_memory, moves, parts_on_disk, span, spans};
