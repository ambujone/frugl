//! The C ABI the web page calls.
//!
//! Strings go in as a pointer and a length in bytes of UTF-8, in memory the
//! caller gets from [`frugl_alloc`] and returns with [`frugl_free`]. A
//! pointer is never null, also with a length of 0. Text
//! coming out (an error, a sample, a plan or the model info) is kept in one
//! buffer read with [`frugl_text_ptr`] and [`frugl_text_len`], valid until
//! the next call. Functions that can fail return 0 on success and 1 on
//! failure, with the error in the text buffer. In WebAssembly, a panic also
//! leaves its message there, starting with `internal error: `, before the
//! module traps.
//!
//! A session, a planner or a plan is live from the call that returned it,
//! which gives null instead if it fails, until the call that frees it. Only
//! one call at a time may use it.

use crate::{Generation, Plans, Web};
use frugl_train::Lora;
use std::cell::{Cell, RefCell};

thread_local! {
    static TEXT: RefCell<String> = const { RefCell::new(String::new()) };
    /// The loss and evaluation loss of the last step.
    static LOG: Cell<(f64, f64)> = const { Cell::new((f64::NAN, f64::NAN)) };
}

fn put(s: String) {
    TEXT.with(|t| {
        if let Ok(mut t) = t.try_borrow_mut() {
            *t = s;
        }
    });
}

/// Makes a panic leave its message in the text buffer.
fn report_panics() {
    #[cfg(target_family = "wasm")]
    std::panic::set_hook(Box::new(|info| put(format!("internal error: {info}"))));
}

fn status(r: Result<String, String>) -> i32 {
    match r {
        Ok(s) => {
            put(s);
            0
        }
        Err(e) => {
            put(e);
            1
        }
    }
}

/// # Safety
/// `p` must not be null and must point to `len` readable bytes that nothing
/// writes or frees while the result is in use.
unsafe fn text<'a>(p: *const u8, len: usize) -> Result<&'a str, String> {
    // SAFETY: the caller gives `len` readable bytes that stay as they are.
    let bytes = unsafe { std::slice::from_raw_parts(p, len) };
    std::str::from_utf8(bytes).map_err(|e| format!("text is not UTF-8: {e}"))
}

/// Allocates `len` zeroed bytes for the caller to write a string into.
#[unsafe(no_mangle)]
pub extern "C" fn frugl_alloc(len: usize) -> *mut u8 {
    // A boxed slice has exactly `len` bytes. A `Vec` may have more. Then
    // `len` is not enough to free it.
    Box::into_raw(vec![0u8; len].into_boxed_slice()).cast()
}

/// Frees memory from [`frugl_alloc`].
///
/// # Safety
/// `p` and `len` must come from one call of [`frugl_alloc`] and `p` must not
/// be used again.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn frugl_free(p: *mut u8, len: usize) {
    let bytes = std::ptr::slice_from_raw_parts_mut(p, len);
    // SAFETY: `frugl_alloc` made these `len` bytes as a boxed slice and the
    // caller gives them back once.
    drop(unsafe { Box::from_raw(bytes) });
}

#[unsafe(no_mangle)]
pub extern "C" fn frugl_text_ptr() -> *const u8 {
    TEXT.with(|t| t.borrow().as_ptr())
}

#[unsafe(no_mangle)]
pub extern "C" fn frugl_text_len() -> usize {
    TEXT.with(|t| t.borrow().len())
}

/// Compiles the program `src` and starts training it. `data` holds the
/// texts of the `train` block's data sources in order, separated by NUL
/// characters. Returns the session, or null with the error in the text
/// buffer.
///
/// # Safety
/// The pointers must point to that many readable bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn frugl_new(
    src: *const u8,
    src_len: usize,
    data: *const u8,
    data_len: usize,
    seed: u32,
) -> *mut Web {
    report_panics();
    let web = (|| {
        // SAFETY: the caller gives readable bytes, which stay for the call.
        let src = unsafe { text(src, src_len)? };
        // SAFETY: as for `src`.
        let data = unsafe { text(data, data_len)? };
        let texts: Vec<&str> = data.split('\0').collect();
        Web::new(src, &texts, seed.into())
    })();
    match web {
        Ok(w) => Box::into_raw(Box::new(w)),
        Err(e) => {
            put(e);
            std::ptr::null_mut()
        }
    }
}

/// Compiles the program `src` and builds its training step for planning.
/// Returns the planner, or null with the error in the text buffer.
///
/// # Safety
/// `src` must point to `src_len` readable bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn frugl_plans_new(src: *const u8, src_len: usize) -> *mut Plans {
    report_panics();
    // SAFETY: the caller gives readable bytes, which stay for the call.
    match unsafe { text(src, src_len) }.and_then(Plans::new) {
        Ok(p) => Box::into_raw(Box::new(p)),
        Err(e) => {
            put(e);
            std::ptr::null_mut()
        }
    }
}

/// Writes the program that `frugl new` writes for the Hugging Face config
/// `config` at batch `batch` x `context`, then builds its training step for
/// planning. `config` holds the bytes of a `config.json`. A `lora_rank`
/// above 0 adds LoRA of that rank to the linear layers that `targets`
/// names, as `frugl new --lora RANK --lora-targets LIST` does. Returns the
/// planner with the program's source in the text buffer, or null with the
/// error there.
///
/// # Safety
/// The pointers must point to that many readable bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn frugl_plans_new_hf(
    config: *const u8,
    config_len: usize,
    batch: u32,
    context: u32,
    lora_rank: u32,
    targets: *const u8,
    targets_len: usize,
) -> *mut Plans {
    report_panics();
    // SAFETY: the caller gives readable bytes, which stay for the call.
    let config = unsafe { std::slice::from_raw_parts(config, config_len) };
    let made = (|| {
        let lora = match lora_rank {
            0 => None,
            rank => {
                // SAFETY: as for `config`.
                let list = unsafe { text(targets, targets_len)? };
                let targets =
                    Lora::targets(list).map_err(|e| format!("bad LoRA layers `{list}`: {e}"))?;
                Some(Lora::new(rank as usize, targets))
            }
        };
        Plans::from_config(config, batch as usize, context as usize, lora)
    })();
    match made {
        Ok((p, src)) => {
            put(src);
            Box::into_raw(Box::new(p))
        }
        Err(e) => {
            put(e);
            std::ptr::null_mut()
        }
    }
}

/// Writes the memory plan of the step as JSON to the text buffer (see
/// [`Plans::plan`]). `budget` is a size as `--budget` takes it, or empty
/// for the program's own budget. `add` adds [`crate::ADD_BF16`] and
/// [`crate::ADD_INT8`] to the program's `allow` line. A step that does not
/// fit its budget is not a failure: the JSON then has the report that
/// says why.
///
/// # Safety
/// `p` must be a live planner and `budget` must point to `budget_len`
/// readable bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn frugl_plans_plan(
    p: *mut Plans,
    budget: *const u8,
    budget_len: usize,
    add: u32,
) -> i32 {
    // SAFETY: the planner is live and nothing else uses it during the call.
    let p = unsafe { &mut *p };
    // SAFETY: the caller gives readable bytes, which stay for the call.
    let budget = unsafe { text(budget, budget_len) };
    status(budget.and_then(|b| p.plan(b, add)))
}

/// Makes one plan that a later [`frugl_plans_plan`] may need. Returns 2 if
/// there are more to make, 0 when there are none and 1 on failure, with
/// the error in the text buffer.
///
/// # Safety
/// `p` must be a live planner.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn frugl_plans_warm(p: *mut Plans) -> i32 {
    // SAFETY: the planner is live and nothing else uses it during the call.
    match unsafe { &mut *p }.warm() {
        Ok(true) => 2,
        Ok(false) => 0,
        Err(e) => {
            put(e);
            1
        }
    }
}

/// Frees a planner.
///
/// # Safety
/// `p` must be a live planner and not be used again.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn frugl_plans_drop(p: *mut Plans) {
    // SAFETY: a live planner is a box that was turned into a pointer and the
    // caller gives it back once.
    drop(unsafe { Box::from_raw(p) });
}

/// Writes the program that `frugl new --batch 1 --context CONTEXT` writes
/// for the Hugging Face config `config` and plans generating text with it,
/// with the params stored as `weights`, a name that `--weights` takes.
/// Returns the plan with the program's source in the text buffer, or null
/// with the error there.
///
/// # Safety
/// The pointers must point to that many readable bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn frugl_generation_new_hf(
    config: *const u8,
    config_len: usize,
    context: u32,
    weights: *const u8,
    weights_len: usize,
) -> *mut Generation {
    report_panics();
    // SAFETY: the caller gives readable bytes, which stay for the call.
    let config = unsafe { std::slice::from_raw_parts(config, config_len) };
    // SAFETY: as for `config`.
    let made = unsafe { text(weights, weights_len) }
        .and_then(|w| Generation::from_config(config, context as usize, w));
    match made {
        Ok((g, src)) => {
            put(src);
            Box::into_raw(Box::new(g))
        }
        Err(e) => {
            put(e);
            std::ptr::null_mut()
        }
    }
}

/// Writes the plan of generating text as JSON to the text buffer (see
/// [`Generation::plan`]). `budget` is a size as `--budget` takes it, or
/// empty for none. A plan that does not fit is not a failure.
///
/// # Safety
/// `g` must be a live plan and `budget` must point to `budget_len`
/// readable bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn frugl_generation_plan(
    g: *const Generation,
    budget: *const u8,
    budget_len: usize,
) -> i32 {
    // SAFETY: the plan is live and nothing changes or frees it during the
    // call.
    let g = unsafe { &*g };
    // SAFETY: the caller gives readable bytes, which stay for the call.
    let budget = unsafe { text(budget, budget_len) };
    status(budget.and_then(|b| g.plan(b)))
}

/// Frees a plan of generating text.
///
/// # Safety
/// `g` must be a live plan and not be used again.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn frugl_generation_drop(g: *mut Generation) {
    // SAFETY: a live plan is a box that was turned into a pointer and the
    // caller gives it back once.
    drop(unsafe { Box::from_raw(g) });
}

/// Frees a session.
///
/// # Safety
/// `w` must be a live session and not be used again.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn frugl_drop(w: *mut Web) {
    // SAFETY: a live session is a box that was turned into a pointer and the
    // caller gives it back once.
    drop(unsafe { Box::from_raw(w) });
}

/// Writes the model info as JSON to the text buffer.
///
/// # Safety
/// `w` must be a live session.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn frugl_info(w: *const Web) {
    // SAFETY: the session is live and nothing changes or frees it during the
    // call.
    put(unsafe { &*w }.info());
}

/// Runs one training step. Its loss and evaluation loss are then read with
/// [`frugl_loss`] and [`frugl_val`].
///
/// # Safety
/// `w` must be a live session.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn frugl_step(w: *mut Web) -> i32 {
    // SAFETY: the session is live and nothing else uses it during the call.
    match unsafe { &mut *w }.step() {
        Ok(log) => {
            LOG.set((log.loss, log.val.unwrap_or(f64::NAN)));
            0
        }
        Err(e) => {
            put(e);
            1
        }
    }
}

/// The loss of the last step.
#[unsafe(no_mangle)]
pub extern "C" fn frugl_loss() -> f64 {
    LOG.get().0
}

/// The evaluation loss after the last step, or NaN if it was not evaluated.
#[unsafe(no_mangle)]
pub extern "C" fn frugl_val() -> f64 {
    LOG.get().1
}

/// Generates `tokens` characters after the prompt into the text buffer.
///
/// # Safety
/// `w` must be a live session and `prompt` must point to `prompt_len`
/// readable bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn frugl_sample(
    w: *const Web,
    prompt: *const u8,
    prompt_len: usize,
    tokens: usize,
    temperature: f64,
    seed: u32,
) -> i32 {
    // SAFETY: the session is live and nothing changes or frees it during the
    // call.
    let w = unsafe { &*w };
    // SAFETY: the caller gives readable bytes, which stay for the call.
    let prompt = unsafe { text(prompt, prompt_len) };
    status(prompt.and_then(|p| w.sample(p, tokens, temperature, seed.into())))
}
