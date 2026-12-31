//! Memory planning for Kernel IR.
//!
//! [`plan`] places the buffers of a [`KernelProgram`](frugl_sched::KernelProgram)
//! so that transient buffers whose lifetimes do not overlap share memory:
//!
//! 1. [`liveness`] gives every transient buffer a live interval over the
//!    kernel order, from its first access to its last. Inputs and scalars
//!    are live from the step's entry, where the caller's values are copied
//!    in, and outputs until after the last kernel, where the caller reads
//!    them. A kernel that reads and writes the same buffer, including an
//!    accumulating store or a GEMM with `beta != 0`, is simply an access at
//!    that kernel, so the buffer is live across it.
//! 2. [`plan`] packs the transient buffers with greedy by size and best fit
//!    (the "greedy by size" offset planner of Pisarchyk and Lee, "Efficient
//!    Memory Management for Deep Neural Net Inference", 2020, also used by
//!    TensorFlow Lite). Persistent buffers (params and optimizer state) keep
//!    their own arena, laid out as in [`Layout::no_reuse`](frugl_sched::Layout::no_reuse).
//!
//! [`update_in_place`] runs before planning. It makes kernels write the new
//! values of params and optimizer state straight into their persistent
//! buffers where no later kernel needs the old values, so those values take
//! no transient memory.
//!
//! [`verify`] checks any layout against the program, without the code that
//! made it, and [`verify_order`] checks the kernels against the schedule that
//! they come from. [`Report`] sums up a plan and compares it with a byte budget.

mod bound;
mod cut;
mod fit;
mod host;
mod inline;
mod inplace;
mod live;
mod lower;
mod order;
mod pack;
mod pieces;
mod quant;
mod remat;
mod report;
mod rows;
mod runs;
mod tokens;
mod verify;

pub use cut::{Tier, choose};
pub use fit::{
    Allow, Cost, Fit, FitError, Lowered, Planner, Quantized, Recompute, cache_tables, each, fit,
    fit_for, fit_like, fmt_flops, prepare, prepare_waiting, worth,
};
pub use host::{Hosted, STAGES, Waiting, tables, waiting, waits};
pub use inline::inline;
pub use inplace::{InPlace, update_in_place};
pub use live::{Interval, Liveness, Peak, liveness};
pub use lower::{HALF_VALUES, halve, quantizable, store_params};
pub use order::verify_order;
pub use pack::{GPU_GAP, GPU_SMALL, Plan, plan, plan_for};
pub use pieces::{Pieces, pieces, pieces_of};
pub use quant::{BLOCK, Int8State, quantize};
pub use remat::{flops, node_flops, rewrite};
pub use report::{Report, fmt_bytes};
pub use rows::{Rows, rows, rows_of};
pub use tokens::{Tokens, narrow, tokens, tokens_of};
pub use verify::{VerifyError, verify, verify_for};
