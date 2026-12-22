//! Steps that compute the logits only where the loss counts.
//!
//! The loss of `lines` data and of conversations counts only the answers
//! and the replies, which are often a small part of a batch. The logits of
//! a language model are its largest matmul, with a column for every token
//! of the vocabulary, and the loss reads them only through
//! `cross_entropy(...) * batch.mask`, which is 0 where the mask is.
//!
//! [`counted`] gives a graph that reads the positions where the mask is not
//! 0 as the input [`COUNTED`], `n` indices into the batch's `B * T`
//! positions. It gathers the rows of the logits' left operand at those
//! positions, multiplies only them and puts their losses back where they
//! were, with 0 at the other positions. The mask multiplies those by 0 as
//! before. So the values that the mask keeps are those of the old graph,
//! and every reduction adds them in the same places. A batch with fewer
//! than `n` such positions fills the rest of [`COUNTED`] with a position
//! whose mask is 0 (see [`positions`]).

use crate::Batch;
use frugl_ir::Graph;

/// The name of the input that holds the positions whose loss counts.
pub(crate) const COUNTED: &str = "counted";

/// The positions of a batch whose loss can count for the step that
/// [`counted`] makes with `n` positions: the indices of the elements of
/// `mask` that are not 0 and then the first index where it is 0, until
/// there are `n`. `None` if there are more than `n`, or fewer and none
/// is 0.
pub(crate) fn positions(mask: &[f64], n: usize) -> Option<Vec<i32>> {
    let mut at: Vec<i32> = (0..mask.len() as i32)
        .filter(|&i| mask[i as usize] != 0.0)
        .collect();
    if at.len() < n {
        let zero = mask.iter().position(|&m| m == 0.0)? as i32;
        at.resize(n, zero);
    }
    (at.len() == n).then_some(at)
}

/// The positions of `batch` that `g` reads as [`COUNTED`], or none if it
/// does not read them.
pub(crate) fn of_batch(g: &Graph, batch: &Batch) -> Result<Vec<i32>, String> {
    let Some(i) = g.inputs.iter().find(|i| i.name == COUNTED) else {
        return Ok(Vec::new());
    };
    positions(&batch.mask(), i.ty.shape[0]).ok_or_else(|| {
        format!(
            "internal error: the loss of a batch counts more than the {} positions of its step",
            i.ty.shape[0]
        )
    })
}
