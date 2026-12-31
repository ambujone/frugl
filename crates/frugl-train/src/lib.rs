//! Training a `.frugl` program in the reference interpreter or with the
//! generated C step.
//!
//! [`Trainer::new`] builds the training step from a compiled [`Module`]: the
//! forward graph, its gradients and the program's own optimizer step for
//! every parameter. It reads the `train` block's data sources as text, one
//! token per character, or as llm.c token files. [`Trainer::run`] then
//! trains for a number of steps on random windows of the first source and
//! evaluates on the source named in the `eval` clause. [`Trainer::build_c`]
//! and [`Trainer::run_c`] run the same loop with the step compiled to C. A
//! run can start from a [`Checkpoint`] and its result can be saved as one.
//! [`Trainer::sample`] and [`Trainer::sample_c`] generate text with the
//! trained params when the data is text, or when it is GPT-2 tokens and
//! the trainer has llm.c's [`Tokenizer`]. [`Trainer::sample_from`] does
//! it with the params of a checkpoint and the compiled models of a
//! [`Sampler`], which need no memory for training. [`Session`] trains in the
//! interpreter one step at a time, for callers that cannot block for a
//! whole run, such as a web page.

// The unit tests use the helpers of the integration tests.
#[cfg(test)]
extern crate self as frugl_train;

mod adapter;
mod agent;
mod answers;
mod blocks;
mod broke;
mod chat;
mod checkpoint;
mod columns;
mod data;
mod draw;
mod encoder;
mod generate;
mod grams;
mod grpo;
mod guide;
mod hf;
pub mod jinja;
pub mod json;
mod kernels;
mod kv;
mod learned;
mod learns;
mod limits;
mod lora;
mod modelfile;
mod native;
mod nfc;
mod nvrtc;
mod original;
mod own;
mod passed;
mod peek;
mod pictures;
mod places;
mod probe;
mod profile;
mod pt2;
mod quantized;
mod replies;
mod reward;
mod rounded;
mod rows;
pub mod safetensors;
mod sample;
mod save;
mod schema;
mod selfcheck;
mod shelf;
mod short;
mod sys;
mod tokenizer;
mod vulkan;
mod weights;

pub use adapter::{Adapter, adapter_base, is_adapter};
pub use agent::{AgentCalls, AgentEnd, AgentProcess, AgentRow, AgentRun, Agents};
pub use answers::{Answers, SEPARATORS};
pub use chat::{
    ALL_CONTEXT, Chats, Conversation, Dialog, End, Lead, Message, PREFERENCE, Prompt, Reply, Role,
    Template, ToolCall, Utf8, last_learned, message_of, other_format, parse_chats, parse_pairs,
    parse_prompts, parse_shown_chats, read_chats, read_conversations, read_prompts, template_text,
    tools_of,
};
use checkpoint::Start;
pub use checkpoint::{
    Checkpoint, Gguf, PIECE, Params, Piece, Resume, Saved, SavedData, characters, check_drawn,
    reads_tokens, saved_step, steps_of,
};
pub use columns::Columns;
pub use data::{
    Batch, Data, Ids, Lines, Prompts, Rng, Rows, Scored, Source, Tokens, Vocab, batch,
    question_and_answer, read_data, write_tokens,
};
pub use frugl_codegen_c::{BLAS_VAR, GemmLib};
pub use frugl_codegen_cuda::RESERVED as CUDA_RESERVED;
pub use frugl_codegen_metal::GemmKernel;
pub use frugl_image::Rgb;
pub use generate::{Context, Draw, Read};
pub use grpo::GrpoLog;
pub use guide::{Guide, Pieces};
pub use hf::{
    Kept, Lora, NewOptions, Tune, Vision, beside_gguf, gguf_files, gguf_in, grouped, hf_config_of,
    hf_config_of_floats, hf_image_program, hf_is_mixture, hf_knows, hf_longest, hf_lora_targets,
    hf_program, hf_text_config, hf_unseen, import_gguf, keep_norms, kept, store_as_gguf,
};
pub use kv::{Kv, prefill_chunk};
pub use learned::{Base, Learned, PEFT_CONFIG, PEFT_FILE, same_file};
pub use learns::{Chat, ChatModel, Fault, Look, View};
pub use modelfile::{modelfile, runs_in_ollama};
pub use native::{
    COptions, Compiled, Device, HOME, Link, MapLarge, NativeRun, PAIR_VERSION, Pair, RowModels,
    RunPlan, Sampler, Widths, check_cuda, check_metal, check_vulkan, compilers, cuda_compiler,
    cuda_memory, default_cache, exchange_bytes, layers_on, metal_max_buffer,
};
pub use original::compare;
pub use peek::{peek, peek_proof};
pub use pictures::{Picture, Placed};
pub use profile::Spent;
pub use pt2::Torch;
#[cfg(unix)]
pub use reward::end_commands;
pub use reward::{Reward, Scores};
pub use rounded::Rounder;
pub use rows::Replies;
pub use safetensors::Files;
use sample::{Each, Next};
pub use sample::{
    Feed, Feeds, Logits, NO_TEXT, OnTheDisk, Predict, RowLogits, SamplePlan, Sampled, Sampling,
    Stop, TokenSampling, Weights, check_numbers, log_softmax, plan_sampling, plan_sampling_by,
    sampling_models,
};
use save::Keeper;
pub use save::{Keep, Saves, States, check_save};
pub use schema::{Choice, Shape};
pub use selfcheck::{Checked, Checking, Wrong, check_program, check_step};
pub use shelf::{Held, Shelf};
pub use tokenizer::{Encoder, Tokenizer};

pub use sys::{free_bytes, steady_heap, trim_heap};
pub use weights::kept_bytes;

use frugl_autodiff::{
    AdError, LOSS_SUM, MICRO, StepOptions, Template as StepTemplate, build_template_step_with,
};
use frugl_front::{Eval, Module, Step, Train};
use frugl_interp::{Env, Float, Tensor, eval_graph};
use frugl_ir::{DType, Graph, Leaf, NodeId, Op, Output, SCALE, ScalarInfo, TensorType, dropout};
use frugl_plan::{Planner, Waiting, quantizable, store_params};
use frugl_sched::{SchedError, Target, schedule_for};
use pictures::Shown;
use std::borrow::Cow;
use std::cell::Cell;
use std::collections::HashMap;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
#[cfg(unix)]
use std::sync::atomic::{AtomicI32, AtomicPtr};
use std::sync::mpsc::{self, RecvTimeoutError};
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant};

/// A program ready to train.
pub struct Trainer {
    /// The forward graph, with the outputs `loss` and `logits`, the
    /// logits the loss reads.
    pub fwd: Graph,
    /// The training step: forward, backward and update.
    pub step: Graph,
    /// The characters of text data, or `None` for token files.
    pub vocab: Option<Vocab>,
    /// Turns the tokens of token files into text.
    tokenizer: Option<Tokenizer>,
    /// The batch shape `[B, T]`, or `[B, 1]` for data in columns.
    pub shape: [usize; 2],
    /// The inputs that read the columns of a batch, with their types. Empty
    /// for data of tokens.
    columns: Vec<(String, TensorType)>,
    /// Steps for batches of fewer than `T` tokens a row, as the length of
    /// their rows and the graph, the shortest first, and last a step of `T`
    /// tokens that computes only the logits that count, if there is one
    /// (see [`Trainer::add_short_steps`]). For GRPO the first one can have a
    /// length of 0: it counts the targets of a group that teaches nothing.
    short: Vec<(usize, Graph)>,
    /// The most tokens of a row in each group of rows of about the same
    /// length, the shortest first. A batch takes rows of one group. Empty
    /// if it takes any rows.
    groups: Vec<usize>,
    /// The forward graph that evaluates and the tokens of its rows, if the
    /// held-out rows need less than `fwd` computes (see
    /// [`Trainer::add_short_steps`]).
    held: Option<(usize, Graph)>,
    /// The batches of one optimizer step.
    pub accumulate: usize,
    /// Name and data of each data source, the training source first.
    /// Empty tokens for files that were not read.
    pub sources: Vec<(String, Source)>,
    /// Whether every data source was read, so the trainer can train.
    has_data: bool,
    /// Whether the trainer takes params trained on any text, since it does
    /// not know the program's data.
    any_text: bool,
    pub eval: Option<Eval>,
    /// The runtime scalar holding the 1-based step number.
    t: String,
    /// Values of the other runtime scalars, such as `lr`.
    values: Vec<(String, f64)>,
    loss: usize,
    /// The number of classes of the loss.
    classes: usize,
    /// The graphs that generate text with a KV cache, or why the forward
    /// graph has none, in which case sampling runs the whole forward graph
    /// for every token.
    pub kv: Result<Kv, String>,
    /// The tokens of a block that the model guesses at once, for a program
    /// with a `draft` clause. It generates text by blocks (see [`blocks`]).
    pub draft: Option<usize>,
    /// See [`Trainer::write_no_text`].
    no_text: bool,
    /// The forward graph before [`kv::exact`], if [`Trainer::score_finite`]
    /// changed it. This one can be cut in pieces.
    inexact: Option<Graph>,
    /// The names that params give their tensors in a model file with
    /// `from`, as `(param, name)`.
    pub tensors: Vec<(String, String)>,
    /// The params that the train block freezes.
    frozen: Vec<String>,
    /// Where the files of that model come from that are not here.
    pub files: Option<Arc<dyn Files>>,
    /// The file that the program's model starts from, if it names one.
    base: Option<PathBuf>,
    /// The token that ends a text in the n-grams of the model, if it reads
    /// any and the table of their embeddings once something reads it.
    eos: Option<u32>,
    grams: OnceLock<Result<grams::Table, String>>,
    /// What the train block lets the planner store in lower precision.
    pub allow: frugl_plan::Allow,
    /// Whether a CUDA training step rounds both operands of its large
    /// matmuls to f16, which the tensor cores of a GPU multiply several
    /// times as fast as f32. Weights, gradients and optimizer state stay
    /// in f32, and the other models of the program round nothing more.
    /// Set it before [`Trainer::fit_for`] counts the memory that the
    /// rounded copies take.
    pub f16_matmuls: bool,
    /// Whether a CUDA training step that multiplies by frozen weights in f16
    /// keeps its large values in f32 and not in f16 (see
    /// [`frugl_plan::halve`]). Set it before [`Trainer::fit_for`].
    pub f32_values: bool,
    /// How many experts a CUDA GPU holds at once while the models of a
    /// [`Sampler`] run and all of them wait in the computer's memory, as
    /// [`SamplePlan::slots`] says. 0 keeps every weight on the GPU.
    pub experts: usize,
    /// The bytes that the models of a [`Sampler`] may take on the CPU. The
    /// weights of the experts then stay in the files of the model, and the
    /// memory holds as many as there is room for (see
    /// [`SamplePlan::with_experts`]). `None` loads every weight.
    pub sampling_memory: Option<u64>,
    /// The devices that a compiled step trains on at once: 1, or for a step
    /// that accumulates gradients up to as many as it reads batches. Each
    /// device runs one batch at a time with its own copy of the params and
    /// the optimizer state. The sums of the gradients of the batches are
    /// added in the order of the batches, so the run has the bits of one
    /// device, unless that rounds its gradients to f16 (see
    /// [`frugl_plan::halve`]). Every device then makes the same update. Set it
    /// before [`Trainer::fit_for`].
    pub devices: usize,
    /// Whether a compiled step sums its batches in two parts, which two
    /// computers can compute (see [`Pair`]). Each part is rounded to bf16 before
    /// they are added, so the run has the same bits on one computer and on two,
    /// but not those of a step that is not cut. Set it before
    /// [`Trainer::fit_for`].
    pub two_parts: bool,
    /// How the step is split over two devices, if [`Trainer::split_for`] did
    /// that. [`Trainer::devices`] is then 1.
    split: Option<native::Split>,
    /// The optimizer whose `step` declares its param's type, as Muon's
    /// does, if one does. The Metal backend does not run such a step yet.
    typed: Option<String>,
    /// Optimizer states that the planned step stores in int8.
    stored: Vec<frugl_plan::Int8State>,
    /// Where the train block's `optimizer` clause is.
    optimizer_at: Option<frugl_front::Span>,
    /// The target the step was fitted to a budget for, if it was.
    fitted: Option<Target>,
    /// That step, its program and its plan, for [`Trainer::build_native`],
    /// which plans again if `step` is another one by then.
    planned: Option<(Graph, frugl_sched::KernelProgram, frugl_plan::Plan)>,
    /// The frozen weights that wait in host memory for the budget and the
    /// transient bytes of that plan.
    waiting: (Waiting, u64),
    /// The most bytes of this computer's memory that a CUDA step keeps in use,
    /// if it may lay frozen weights on the disk for that (see
    /// [`Planner::host_memory`]).
    pub host_memory: Option<u64>,
    /// The most bytes of it that a CUDA step may keep in use only to be faster
    /// (see [`Planner::spare`]).
    pub spare: Option<u64>,
    /// The most bytes of the disk that they take in a step for the CPU (see
    /// [`Planner::disk`]).
    pub disk: Option<u64>,
    /// How GRPO trains, if the train block has a `reward` clause.
    pub grpo: Option<frugl_front::Grpo>,
    /// The tokens that end a reply: the line break of `lines` data, or
    /// those that [`Trainer::set_template`] sets for GRPO.
    stops: Vec<u32>,
    /// The text between a question and its answer in `lines` data.
    answer_after: Option<String>,
    /// The directory that the program's files are relative to, where the
    /// reward command runs.
    dir: PathBuf,
}

/// What a call of a prefill graph on rows reads: the tokens of each row and the
/// positions of the first and the last of them.
pub(crate) struct RowsRead {
    pub idx: Vec<i32>,
    pub from: Vec<i32>,
    pub pos: Vec<i32>,
}

/// What each call of a prefill graph on rows reads that reads
/// `width` tokens of each row at once and reads the windows `w`, one for
/// each row, after the tokens that the row's cache holds. Each row reads
/// its window in chunks, as one row does (see [`Kv::reads`]), with zeros
/// after the tokens of a short chunk. A row with fewer chunks than
/// another reads its last one again, which writes the same values into
/// the same slots of its cache and gives the same logits.
///
/// A `recurrent` model reads no token twice after position 0, where its state
/// starts anew. So the first chunk of its windows, which start there, is the
/// short one, and a row reads that again until the others have as many left.
pub(crate) fn row_chunks(width: usize, recurrent: bool, w: &[(&[u32], usize)]) -> Vec<RowsRead> {
    let chunks: Vec<Vec<_>> = (w.iter())
        .map(|&(w, from)| match recurrent {
            false => Kv::reads(width, None, None, from, w.len()),
            true => {
                let n = w.len();
                let first = n - (n.div_ceil(width) - 1) * width;
                let ends = (first..=n).step_by(width);
                ends.map(|end| (width, end.saturating_sub(width), end - 1))
                    .collect()
            }
        })
        .collect();
    let calls = chunks.iter().map(Vec::len).max().unwrap_or(0);
    (0..calls)
        .map(|k| {
            let mut read = RowsRead {
                idx: vec![0; w.len() * width],
                from: Vec::new(),
                pos: Vec::new(),
            };
            for ((row, (w, _)), c) in read.idx.chunks_mut(width).zip(w).zip(&chunks) {
                let (_, start, end) = match recurrent {
                    false => c[k.min(c.len() - 1)],
                    true => c[(k + c.len()).saturating_sub(calls)],
                };
                for (d, &t) in row.iter_mut().zip(&w[start..=end]) {
                    *d = t as i32;
                }
                read.from.push(start as i32);
                read.pos.push(end as i32);
            }
            read
        })
        .collect()
}

/// The forward graph that evaluation and sampling run: that of `module`
/// without dropout, with the logits that its loss reads as the output [`LOGITS`].
/// Also gives the number of classes of the loss and the graphs of [`Kv`],
/// or why there are none. A program that reads columns has no logits, no
/// classes and none of those graphs. The prefill reads `chunk` tokens at once, or
/// [`prefill_chunk`] of the context, and the cache stores its values as
/// `cache`.
fn forward_model(
    module: &Module,
    chunk: Option<usize>,
    cache: DType,
) -> Result<(Graph, usize, Result<Kv, String>), String> {
    let mut fwd = module.graph.eval_mode();
    if (module.train.as_ref()).is_some_and(|t| !t.columns.is_empty()) {
        return Ok((fwd, 0, Err(NO_TEXT.into())));
    }
    let [b, t] = sample::context(&fwd);
    // Of the losses with the fewest classes, the first that reads the logits
    // of every token, as sampling does, of a model that trains. The logits
    // of a reference model, as in DPO, read only frozen params.
    let frozen = module.train.as_ref().map_or(&[][..], |t| &t.frozen);
    let trains = |logits: NodeId| {
        let trained = |op: &Op| match *op {
            Op::Param(p) => !frozen.contains(&fwd.params[p as usize].name),
            _ => false,
        };
        let needed = kv::needed(&fwd, [logits]);
        (fwd.nodes.iter().zip(needed)).any(|(n, needed)| needed && trained(&n.op))
    };
    let draft = module.train.as_ref().and_then(|t| t.draft);
    let guesses = draft_logits(&fwd);
    let (logits, classes) = fwd
        .nodes
        .iter()
        .filter_map(|n| match n.op {
            Op::SoftmaxXent { classes } => Some((n.args[0], classes)),
            _ => None,
        })
        .filter(|&(n, _)| draft.is_none() || guesses != Some(n))
        .min_by_key(|&(n, classes)| (classes, sample::rows(fwd.ty(n)) != b * t, !trains(n)))
        .ok_or(
            "the loss has no cross_entropy, so its vocabulary is unknown. To look at one value of a \
             function add `+ 0.0 * mean(cross_entropy(zeros(B, T, 256), batch.tgt))` to it",
        )?;
    if fwd.outputs.iter().any(|o| o.name == LOGITS) {
        return Err(format!(
            "the forward graph already has an output `{LOGITS}`"
        ));
    }
    fwd.outputs.push(Output {
        name: LOGITS.into(),
        node: logits,
    });
    if let Some(n) = draft {
        let guesses = guesses.filter(|&g| sample::rows(fwd.ty(g)) == b * t).ok_or(format!(
            "`draft {n}` needs a loss that guesses each token of `batch.idx` in its own row, as \
             `cross_entropy(guesses, batch.idx)` with guesses of shape [B, T, V]"
        ))?;
        if t % n as usize != 0 || t < 2 * n as usize {
            return Err(format!(
                "`draft {n}` cuts the {t} tokens of a row into blocks and keeps the text before \
                 a block in view, so T must be a multiple of {n} and at least {}",
                2 * n
            ));
        }
        if places::stride(&fwd, guesses, [b, t]).is_none() {
            return Err(format!(
                "`draft {n}` reads the guesses of `cross_entropy(guesses, batch.idx)`, which are \
                 not in the order of the {b} x {t} tokens of a batch"
            ));
        }
        fwd.outputs.push(Output {
            name: DRAFTS.into(),
            node: guesses,
        });
    }
    let kv = match draft {
        Some(n) => Err(format!(
            "`draft {n}` generates by blocks, with the whole forward model"
        )),
        None => {
            let chunk = chunk.unwrap_or_else(|| prefill_chunk(t));
            deep_kv(&fwd, logits, chunk, cache)
        }
    };
    if let (Some(_), Err(e)) = (pictures::channels(&fwd), &kv) {
        return Err(format!(
            "a program that reads pictures needs a KV cache: {e}"
        ));
    }
    Ok((fwd, classes, kv))
}

/// [`Kv::new`] on a deep stack, as it nests as deep as the model has layers.
fn deep_kv(fwd: &Graph, logits: NodeId, chunk: usize, cache: DType) -> Result<Kv, String> {
    let make = || Kv::new(fwd, logits, chunk, cache);
    // A page has no threads.
    std::thread::scope(|s| {
        let thread = std::thread::Builder::new().stack_size(frugl_front::STACK);
        thread
            .spawn_scoped(s, make)
            .map_or_else(|_| make(), native::joined)
    })
}

/// The logits that a loss reads to guess each token of the batch in its own
/// row: those of the first `cross_entropy` against `batch.idx`.
fn draft_logits(fwd: &Graph) -> Option<NodeId> {
    let Some(Leaf::Input(idx)) = fwd.lookup("idx") else {
        return None;
    };
    let is_idx = |n: NodeId| matches!(fwd.nodes[n.index()].op, Op::Input(i) if i == idx);
    fwd.nodes.iter().find_map(|n| match n.op {
        Op::SoftmaxXent { .. } if is_idx(n.args[1]) => Some(n.args[0]),
        _ => None,
    })
}

/// The script in `dir` that downloads a program's data, such as an
/// example's `fetch.sh`, if there is one.
fn fetch_script(dir: &Path) -> Option<PathBuf> {
    let dir = if dir.as_os_str().is_empty() {
        Path::new(".")
    } else {
        dir
    };
    let mut found: Vec<_> = std::fs::read_dir(dir)
        .ok()?
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .filter(|p| {
            p.file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n.starts_with("fetch") && n.ends_with(".sh"))
        })
        .collect();
    found.sort();
    found.into_iter().next()
}

/// The path of data source `k`, named `file` in a program in `dir`.
/// `data` replaces the first source.
pub fn data_path(dir: &Path, data: Option<&Path>, k: usize, file: &str) -> PathBuf {
    match data {
        Some(p) if k == 0 => p.to_path_buf(),
        _ => dir.join(file),
    }
}

/// A file that a program reads and that does not exist.
#[derive(Clone, PartialEq, Debug)]
pub struct Missing {
    pub path: PathBuf,
    /// The index of the data source it is, or `None` for the checkpoint
    /// of `model M from FILE`.
    pub source: Option<usize>,
}

/// The files that `module` reads and that do not exist: its data files,
/// as [`Trainer::new`] finds them, and with `from` the checkpoint its
/// model starts from.
pub fn missing_files(module: &Module, dir: &Path, data: Option<&Path>, from: bool) -> Vec<Missing> {
    let Some(train) = &module.train else {
        return Vec::new();
    };
    let mut missing: Vec<Missing> = train
        .data
        .iter()
        .enumerate()
        .map(|(k, (_, file))| Missing {
            path: data_path(dir, data, k, file),
            source: Some(k),
        })
        .collect();
    if let Some(file) = train.checkpoint.as_ref().filter(|_| from) {
        missing.push(Missing {
            path: dir.join(file),
            source: None,
        });
    }
    missing.retain(|m| !m.path.exists());
    missing
}

/// How to get the missing `files` of `module`, a program in `dir`: its fetch
/// script, the Python line that writes columns,
/// `frugl encode` for token files, or the guide for a Hugging Face model's
/// files and llm.c's `.bin` files.
pub fn missing_hint(module: &Module, dir: &Path, files: &[&Missing]) -> Option<String> {
    let (it, they) = match files {
        [] => return None,
        [_] => ("it", "It comes"),
        _ => ("them", "They come"),
    };
    if let Some(f) = fetch_script(dir) {
        return Some(format!("Run {} to download {it}", f.display()));
    }
    let columns = module.train.as_ref().map_or(&[][..], |t| &t.columns);
    if let Some(f) = files.iter().find(|f| f.source.is_some())
        && !columns.is_empty()
    {
        let names = columns.iter().map(|c| c.0.as_str());
        return Some(columns::how_to_write(names, &f.path));
    }
    let bins_of_a_text = files
        .iter()
        .all(|f| f.source.is_some() && f.path.extension().is_some_and(|e| e == "bin"));
    let files: Vec<&Path> = files.iter().map(|f| f.path.as_path()).collect();
    let any = |ext: &str| {
        files
            .iter()
            .any(|f| f.extension().is_some_and(|e| e == ext))
    };
    let model = "The .safetensors file is in the folder that `frugl download MODEL` prints";
    let chats = "For chats `frugl new CHATS.jsonl --job answers -o FOLDER` writes a folder that has them all";
    match (any("safetensors"), any("jsonl")) {
        (true, true) => {
            return Some(format!(
                "{model} and the .jsonl files are your examples. {chats}"
            ));
        }
        (false, true) => {
            return Some(format!(
                "The .jsonl files are your examples, some to learn and some to test. If you \
                 moved them, put them back. {chats}"
            ));
        }
        (true, false) if files.len() == 1 => return Some(model.into()),
        _ => {}
    }
    if any("safetensors") {
        return Some(format!(
            "{they} from a Hugging Face model and a text that `frugl encode` turns into \
             tokens, and docs/use-a-model-from-hugging-face.md shows how to get {it}"
        ));
    }
    let tokenizer = dir.join("tokenizer.json");
    if let Some(f) = (files.iter())
        .find(|f| f.extension().is_some_and(|e| e == "bin"))
        .filter(|_| tokenizer.exists())
    {
        return Some(format!(
            "`frugl encode TEXT.txt --tokenizer {} -o {}` writes {} from a text file",
            tokenizer.display(),
            f.display(),
            if files.len() == 1 { "it" } else { "the first" }
        ));
    }
    if bins_of_a_text {
        return Some(format!(
            "`frugl encode TEXT.txt --tokenizer TOKENIZER.json -o {}` writes {} from a text file \
             with the tokenizer of your model, and docs/train-from-scratch.md shows how to get the files of \
             the examples",
            files[0].display(),
            if files.len() == 1 { "it" } else { "the first" }
        ));
    }
    any("bin").then(|| {
        format!(
            "{they} from llm.c (its dev/data scripts write the token files), \
             and docs/train-from-scratch.md shows how to get {it}"
        )
    })
}

/// The [`SCALE`] that a run starts with. A gradient of a mean loss is far below
/// 1, so it still fits f16 and most of its small values do too.
const FIRST_SCALE: u64 = 1 << 16;

/// How to get a C compiler on this system.
pub const CC_HINT: &str = if cfg!(target_os = "macos") {
    "To install one, run `xcode-select --install`"
} else if cfg!(windows) {
    "To install a C compiler, run `winget install MartinStorsjo.LLVM-MinGW.UCRT` and then open a new terminal"
} else {
    "To install one on Debian or Ubuntu, run `sudo apt install build-essential`"
};

/// The most bytes that frugl reads from a weights file at once. Network
/// disks read small pieces many times slower than large ones.
pub(crate) const READ: usize = 16 << 20;

/// The mark that Notepad and Excel may write at the start of a UTF-8 file.
const MARK: &str = "\u{feff}";

/// The name that iconv has for the encoding of `bytes` if they are text in
/// UTF-16. Without a mark at the start English in UTF-16 is also UTF-8, with a
/// zero byte beside each letter. Other scripts have those beside the spaces
/// and the line ends.
pub fn utf16(bytes: &[u8]) -> Option<&'static str> {
    if bytes.starts_with(b"\xff\xfe") || bytes.starts_with(b"\xfe\xff") {
        return Some("UTF-16");
    }
    let start = &bytes[..bytes.len().min(1 << 16)];
    let zeros = |side: usize| {
        start
            .iter()
            .skip(side)
            .step_by(2)
            .filter(|&&b| b == 0)
            .count()
    };
    // A few letters such as U+0100 have their zero on the other side.
    let many = |n: usize, other: usize| n > 0 && n >= start.len() / 20 && other <= n / 8;
    match (zeros(0), zeros(1)) {
        (other, n) if many(n, other) => Some("UTF-16LE"),
        (n, other) if many(n, other) => Some("UTF-16BE"),
        _ => None,
    }
}

/// What std says of a file that is not UTF-8.
const NOT_UTF8: &str = "stream did not contain valid UTF-8";

/// The text of the data file `path` without a [`MARK`], which a model would
/// learn as a character that nobody types.
pub fn read_text(path: &Path) -> std::io::Result<String> {
    let bytes = std::fs::read(path)?;
    let wrong = |e: String| std::io::Error::new(std::io::ErrorKind::InvalidData, e);
    // Before the check for UTF-8, whose message is about other encodings.
    if let Some(name) = utf16(&bytes) {
        return Err(wrong(format!(
            "this is text in UTF-16. Change it with `iconv -f {name} -t UTF-8`"
        )));
    }
    let mut text = String::from_utf8(bytes).map_err(|_| wrong(NOT_UTF8.into()))?;
    if text.starts_with(MARK) {
        text.drain(..MARK.len());
    }
    Ok(text)
}

/// The bytes of the JSONL file `path` without a [`MARK`].
pub(crate) fn read_jsonl(path: &Path) -> std::io::Result<Vec<u8>> {
    let mut bytes = std::fs::read(path)?;
    if bytes.starts_with(MARK.as_bytes()) {
        bytes.drain(..MARK.len());
    }
    Ok(bytes)
}

/// Writes `line` to stderr. A run goes on without it when nobody reads that
/// any more, as after its terminal has closed. The signal of a closed pipe
/// would end frugl.
pub fn tell(line: &str) -> std::io::Result<()> {
    use std::io::Write;
    let line = printable(line);
    reward::os::without_sigpipe(|| writeln!(std::io::stderr(), "{line}"))
}

/// `text` for a terminal: lines and tabs stay, `\r` is left out and any other
/// control character is written as its escape, such as `\u{1b}`.
pub fn printable(text: impl std::fmt::Display) -> String {
    let mut out = String::new();
    for c in text.to_string().chars() {
        match c {
            '\r' => {}
            c if c.is_control() && !matches!(c, '\n' | '\t') => out.extend(c.escape_unicode()),
            c => out.push(c),
        }
    }
    out
}

/// The message of `e` without the OS error code that std adds to it, nor
/// the period that Windows ends its messages with. Text that is not UTF-8
/// gets the way to make it so.
pub fn io_message(e: &std::io::Error) -> String {
    let s = e.to_string();
    if s == NOT_UTF8 {
        return "this is not UTF-8 text. Save it as UTF-8 or change it with \
                `iconv -f WINDOWS-1252 -t UTF-8`, or with `iconv -f UTF-16 -t UTF-8` if it is \
                what Excel calls Unicode Text"
            .into();
    }
    match e.raw_os_error() {
        Some(code) => s
            .trim_end_matches(&format!(" (os error {code})"))
            .trim_end_matches('.')
            .to_string(),
        None => s,
    }
}

/// Runs `write`, which writes to `file`, and flushes what it has written to
/// the disk meanwhile. A disk takes far longer than a write into memory, so
/// a large file then waits less at its end.
fn flushing<R>(file: &File, write: impl FnOnce() -> R) -> std::io::Result<R> {
    const EVERY: Duration = Duration::from_millis(50);
    std::thread::scope(|s| {
        let (done, wait) = mpsc::channel::<()>();
        let flush = s.spawn(move || {
            while wait.recv_timeout(EVERY) == Err(RecvTimeoutError::Timeout) {
                file.sync_data()?;
            }
            Ok(())
        });
        let written = write();
        drop(done);
        let flushed = flush
            .join()
            .unwrap_or_else(|e| std::panic::resume_unwind(e));
        flushed.map(|()| written)
    })
}

/// The file that `path` names once every link is followed, which need not
/// exist yet.
pub fn followed(path: &Path) -> std::io::Result<PathBuf> {
    let mut file = path.to_path_buf();
    // As many links in a row as Linux follows.
    for _ in 0..40 {
        match std::fs::read_link(&file) {
            Ok(to) => file = file.parent().unwrap_or(Path::new("")).join(to),
            Err(_) => return Ok(file),
        }
    }
    Err(std::io::Error::other("too many symbolic links"))
}

/// Opens the file at `path` with `options` or fails if a link has that name.
pub fn open_itself(path: &Path, options: &mut std::fs::OpenOptions) -> std::io::Result<File> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        // O_NOFOLLOW, which has another number on some processors.
        let arm = cfg!(any(
            target_arch = "aarch64",
            target_arch = "arm",
            target_arch = "powerpc",
            target_arch = "powerpc64"
        ));
        let flag = match cfg!(any(target_os = "linux", target_os = "android")) {
            true if arm => 0o100000,
            true => 0o400000,
            false => 0x100,
        };
        options.custom_flags(flag).open(path)
    }
    #[cfg(windows)]
    {
        use std::os::windows::fs::OpenOptionsExt;
        // FILE_FLAG_OPEN_REPARSE_POINT opens a link and not its file.
        let file = options.custom_flags(0x0020_0000).open(path)?;
        match file.metadata()?.is_symlink() {
            true => Err(std::io::Error::other("it is a symbolic link")),
            false => Ok(file),
        }
    }
    #[cfg(not(any(unix, windows)))]
    options.open(path)
}

/// Creates the file `path`, whose name frugl picks, or empties the one that is
/// there. A link, a pipe or a second name of another file gives way to a new
/// file. Windows does not say here which file has a second name.
pub fn create(path: &Path) -> std::io::Result<File> {
    if let Ok(there) = path.symlink_metadata()
        && !there.is_dir()
        && (cfg!(windows) || !there.is_file() || has_second_name(path))
    {
        std::fs::remove_file(path)?;
    }
    let mut options = File::options();
    open_itself(path, options.write(true).create(true).truncate(true))
}

/// Creates a file with the name of `path`, `end` and a number, which is that of
/// this process or the first after it that no file has.
pub(crate) fn new_beside(path: &Path, end: &str) -> std::io::Result<(PathBuf, File)> {
    let mut more = 0;
    loop {
        let mut tmp = path.as_os_str().to_owned();
        tmp.push(format!("{end}{}", std::process::id().wrapping_add(more)));
        if more == 0 {
            // What a killed process with this number left, which can be a model.
            let _ = std::fs::remove_file(&tmp);
        }
        match File::create_new(&tmp) {
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists && more < 15 => more += 1,
            made => return made.map(|file| (PathBuf::from(tmp), file)),
        }
    }
}

/// Writes the file at `path`, or the one that a link there names, with
/// `write`. The bytes go to a temporary file next to it, which then
/// replaces it and has its mode, so a failed or interrupted write leaves the
/// old file as it was. The temporary file is removed when the write fails.
/// A file that replaces another is on the disk before the rename, so a crash
/// never loses both. A new file is left to the system to write out, as
/// `torch.save` does. That takes seconds for a large model, and a crash then
/// loses no file that was there. A device or a pipe, such as /dev/null,
/// takes the bytes itself.
pub fn write_file(
    path: &Path,
    write: impl FnOnce(&mut BufWriter<&File>) -> Result<(), String>,
) -> Result<(), String> {
    write_new(path, write, &Cell::new(None), true)
}

/// Writes `bytes` to the file at `path` as [`write_file`] does. A file that no
/// new one can replace takes the bytes itself, as one in a folder that takes
/// no new files or one that is mounted in a container. One with a second name
/// does not, since that may be the file of another model.
pub fn write_bytes(path: &Path, bytes: &[u8]) -> Result<(), String> {
    write_whole(path, bytes, true)
}

/// [`write_bytes`] for a name that frugl picks. A link there gives way to the
/// file.
pub fn write_own(path: &Path, bytes: &[u8]) -> Result<(), String> {
    write_whole(path, bytes, false)
}

fn write_whole(path: &Path, bytes: &[u8], follow: bool) -> Result<(), String> {
    use std::io::ErrorKind::{PermissionDenied, ReadOnlyFilesystem, ResourceBusy};
    let (shown, kind) = (path.display(), Cell::new(None));
    let io = |e: std::io::Error| format!("{shown}: {}", io_message(&e));
    let write = |f: &mut BufWriter<&File>| f.write_all(bytes).map_err(io);
    write_new(path, write, &kind, follow).or_else(|e| match kind.get() {
        Some(PermissionDenied | ReadOnlyFilesystem | ResourceBusy)
            if path.is_file() && !has_second_name(path) =>
        {
            let mut options = File::options();
            let options = options.write(true).truncate(true);
            match follow {
                true => options.open(path),
                false => open_itself(path, options),
            }
            .and_then(|mut file| file.write_all(bytes))
            .map_err(io)
        }
        _ => Err(e),
    })
}

/// Whether another path names the file at `path` too, as far as the system
/// says.
pub fn has_second_name(path: &Path) -> bool {
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        path.metadata().is_ok_and(|m| m.nlink() > 1)
    }
    #[cfg(not(unix))]
    {
        let _ = path;
        false
    }
}

/// The name of the temporary file that a [`write_file`] writes now, or null.
/// Who takes it out owns it.
#[cfg(unix)]
static HALF: AtomicPtr<std::ffi::c_char> = AtomicPtr::new(std::ptr::null_mut());

/// Whether a [`write_file`] makes its temporary file now, which is on the disk
/// before its name is in [`HALF`].
#[cfg(unix)]
static MAKES: AtomicBool = AtomicBool::new(false);

/// The signal that ends the process, or 0. See [`remove_half`].
#[cfg(unix)]
static ENDING: AtomicI32 = AtomicI32::new(0);

/// Puts the name `tmp` in [`HALF`], or null, and frees the one that was there.
#[cfg(unix)]
fn half(tmp: Option<&Path>) {
    use std::{ffi::CString, os::unix::ffi::OsStrExt};
    let name = tmp.and_then(|t| CString::new(t.as_os_str().as_bytes()).ok());
    let old = HALF.swap(
        name.map_or(std::ptr::null_mut(), CString::into_raw),
        Ordering::AcqRel,
    );
    if !old.is_null() {
        // SAFETY: only this function puts pointers there, from `into_raw`.
        drop(unsafe { CString::from_raw(old) });
    }
}

/// Makes the temporary file for `path` and puts its name in [`HALF`]. A signal
/// that came in between comes again, now that the file has a name.
fn new_half(path: &Path) -> std::io::Result<(PathBuf, File)> {
    #[cfg(unix)]
    MAKES.store(true, Ordering::SeqCst);
    let made = new_beside(path, ".tmp-");
    #[cfg(unix)]
    {
        unsafe extern "C" {
            fn raise(sig: i32) -> i32;
        }
        if let Ok((tmp, _)) = &made {
            half(Some(tmp));
        }
        MAKES.store(false, Ordering::SeqCst);
        let sig = ENDING.load(Ordering::SeqCst);
        if sig != 0 {
            // SAFETY: `raise` is the C library's.
            unsafe { raise(sig) };
        }
    }
    made
}

/// Removes the file that a write has only begun, as the process is about to
/// end by `sig`. False if that file is being made. The process then has to go
/// on, and the write raises `sig` again once it can be removed. A signal
/// handler may call this.
#[cfg(unix)]
pub fn remove_half(sig: i32) -> bool {
    unsafe extern "C" {
        fn unlink(path: *const std::ffi::c_char) -> std::ffi::c_int;
    }
    // The write clears MAKES before it looks at ENDING, so one of the two
    // sees the other.
    ENDING.store(sig, Ordering::SeqCst);
    if MAKES.load(Ordering::SeqCst) {
        return false;
    }
    let tmp = HALF.swap(std::ptr::null_mut(), Ordering::AcqRel);
    if !tmp.is_null() {
        // SAFETY: the name ends with a 0 and nobody frees it any more.
        unsafe { unlink(tmp) };
    }
    true
}

/// [`write_file`], which puts the kind of an error of the system in `kind`.
/// A link at `path` gives way to the file unless `follow` is set.
fn write_new(
    path: &Path,
    write: impl FnOnce(&mut BufWriter<&File>) -> Result<(), String>,
    kind: &Cell<Option<std::io::ErrorKind>>,
    follow: bool,
) -> Result<(), String> {
    // An error names the file as the caller does, not where a link leads.
    let shown = path.display();
    let io = |e: std::io::Error| {
        kind.set(Some(e.kind()));
        format!("{shown}: {}", io_message(&e))
    };
    if follow && (path.metadata()).is_ok_and(|m| !m.is_file() && !m.is_dir()) {
        let file = File::create(path).map_err(io)?;
        let mut out = BufWriter::new(&file);
        write(&mut out)?;
        return out.flush().map_err(io);
    }
    let path = &match follow {
        true => followed(path).map_err(io)?,
        false => path.to_path_buf(),
    };
    let (tmp, file) = new_half(path).map_err(io)?;
    let replaces = path.exists();
    let written = (|| {
        // Not every file system has modes, so this may fail.
        #[cfg(unix)]
        if let Ok(old) = path.symlink_metadata()
            && old.is_file()
        {
            let _ = file.set_permissions(old.permissions());
        }
        let mut out = BufWriter::new(&file);
        if replaces {
            flushing(&file, || write(&mut out)).map_err(io)??;
        } else {
            write(&mut out)?;
        }
        out.flush().map_err(io)?;
        if replaces {
            file.sync_all().map_err(io)?;
        }
        replace(&tmp, path).map_err(io)
    })();
    if written.is_err() {
        let _ = std::fs::remove_file(&tmp);
    }
    #[cfg(unix)]
    half(None);
    written
}

/// Gives the file `from` the name `to`, also where that is another file. Some
/// network file systems refuse to rename over a file. There the old one gets
/// the name `from` with [`OLD`] until the new one has its place, and
/// [`finish_replacing`] does the rest after a kill in between.
pub fn replace(from: &Path, to: &Path) -> std::io::Result<()> {
    let Err(e) = std::fs::rename(from, to) else {
        return Ok(());
    };
    let mut old = from.as_os_str().to_owned();
    old.push(OLD);
    let old = Path::new(&old);
    if !to.is_file() {
        return Err(e);
    }
    // One that a kill left. The file `to` is there, so nothing needs it.
    let _ = std::fs::remove_file(old);
    if std::fs::rename(to, old).is_err() {
        return Err(e);
    }
    if let Err(e) = std::fs::rename(from, to) {
        // Unless another command finished it in this moment.
        if from.exists() || !to.is_file() {
            let _ = std::fs::rename(old, to);
            return Err(e);
        }
    }
    let _ = std::fs::remove_file(old);
    Ok(())
}

/// Gives the files in `dir` their names that a kill in [`replace`] left without
/// one. The new file is whole, since the old one moves only after that.
pub fn finish_replacing(dir: &Path) {
    for old in std::fs::read_dir(dir).into_iter().flatten().flatten() {
        let name = old.file_name();
        let new = name.to_str().and_then(|n| n.strip_suffix(OLD));
        let Some((new, (to, pid))) = new.and_then(|n| Some((n, n.rsplit_once(".tmp-")?))) else {
            continue;
        };
        let (new, to) = (dir.join(new), dir.join(to));
        if pid.parse::<u32>().is_ok()
            && new.is_file()
            && !to.exists()
            && std::fs::rename(new, to).is_ok()
        {
            let _ = std::fs::remove_file(old.path());
        }
    }
}

/// The end of the name that [`replace`] gives the old file for a moment.
pub const OLD: &str = ".old";

/// The frozen weights that wait in host memory in the plan `fit` and its
/// transient bytes.
fn waiting(fit: &frugl_plan::Fit) -> (Waiting, u64) {
    let waiting = frugl_plan::waiting(&fit.program);
    (waiting, fit.plan.layout.transient_bytes)
}

/// How the gradients of `train` reach its optimizer step.
pub fn step_options(train: &Train) -> StepOptions {
    StepOptions {
        frozen: train.frozen.clone(),
        clip_grad_norm: train.clip_grad_norm,
        accumulate: train.accumulate,
        rest: train.params_bf16,
    }
}

/// The step of the train block's optimizer and those of its groups, as
/// [`build_template_step_with`] takes them.
pub fn templates(opt: &Step) -> (StepTemplate<'_>, Vec<(&[String], StepTemplate<'_>)>) {
    fn one<'a>(name: &'a str, graph: &'a Graph, at: &'a [Graph]) -> StepTemplate<'a> {
        match at {
            [] => StepTemplate::Each(graph),
            steps => StepTemplate::At { name, steps },
        }
    }
    let groups = (opt.groups.iter())
        .map(|g| (&g.params[..], one(&g.optimizer, &g.graph, &g.at)))
        .collect();
    (one(&opt.optimizer, &opt.graph, &opt.at), groups)
}

/// The training step of a program: the gradient of the output `loss` of
/// `fwd` and the update of each param by the step of `opt` or of its group.
/// The params that `o` freezes are stored as `weights` and the others in bf16
/// if `o` keeps their rest.
pub fn build_step(
    fwd: &Graph,
    loss: &str,
    opt: &Step,
    o: &StepOptions,
    weights: Weights,
) -> Result<Graph, AdError> {
    let (template, groups) = templates(opt);
    let step = build_template_step_with(fwd, loss, template, &groups, o)?.graph;
    let dtypes = dtypes(&[&step], o, weights);
    Ok(store(step, &dtypes))
}

/// The dtype that each param is stored in, in `graphs`, which read the same
/// params, if it is not f32: that of `weights` for those that `o` freezes. q8
/// and q4 quantize the frozen params that every graph can read quantized,
/// forward and backward (see [`frugl_plan::quantizable`]), and store the
/// others in bf16, and ternary does so with the others in f32.
fn dtypes(graphs: &[&Graph], o: &StepOptions, weights: Weights) -> HashMap<String, DType> {
    let d = weights.dtype();
    let mut dtypes: HashMap<String, DType> = match o.rest {
        true => (graphs[0].params.iter())
            .map(|p| (p.name.clone(), DType::BF16))
            .collect(),
        false => HashMap::new(),
    };
    dtypes.extend(o.frozen.iter().map(|n| (n.clone(), d)));
    for p in (graphs[0].params.iter()).filter(|p| p.stored == Some(DType::F32)) {
        dtypes.remove(&p.name);
    }
    if d.is_quantized() {
        for g in graphs {
            for (p, q) in g.params.iter().zip(quantizable(g, d, true)) {
                let mine = if q { p.stored } else { Some(weights.others()) };
                if let (Some(mine), Some(d)) = (mine, dtypes.get_mut(&p.name)) {
                    *d = mine;
                }
            }
        }
    }
    dtypes
}

/// `g` with each param that `dtypes` names, and its slices, stored in that
/// dtype. Every op still computes in f32.
fn store(g: Graph, dtypes: &HashMap<String, DType>) -> Graph {
    if dtypes.values().all(|&d| d == DType::F32) {
        return g;
    }
    store_params(&g, |p| {
        dtypes.get(&g.params[p].name).copied().unwrap_or(DType::F32)
    })
}

/// The loss after one training step, and the evaluation loss and sample
/// if the step was evaluated. Step 0 is the evaluation before training,
/// which has no loss of its own, so `loss` is NaN.
#[derive(Clone, PartialEq, Debug)]
pub struct Log {
    pub step: u64,
    pub loss: f64,
    /// The tokens that the step read, with padding, or for data in columns
    /// the rows.
    pub tokens: usize,
    /// The evaluation loss, or for GRPO the mean reward on the evaluation
    /// prompts.
    pub val: Option<f64>,
    pub sample: Option<String>,
    /// The rewards of a GRPO step.
    pub grpo: Option<GrpoLog>,
}

/// How to train.
#[derive(Clone, Default, Debug)]
pub struct RunOptions<'a> {
    pub steps: u64,
    /// Seeds the initial params, the batches and the dropout masks.
    pub seed: u64,
    /// Start from these params, optimizer state and step instead of the
    /// initial params. The batches continue where that run stopped, so in
    /// f32, training `n` steps and resuming for `m` trains the same as
    /// `n + m`. Checkpoints hold f32, so an f64 run resumes rounded. The
    /// run takes the values and their memory goes back as they are used.
    pub resume: Option<Checkpoint>,
    /// Start from these params, as [`Trainer::load_from`] reads them, with
    /// fresh optimizer state at step 0. A param they do not hold starts
    /// from its init, drawn with `seed`. [`Trainer::missing_params`] names
    /// them. Not used with `resume`. The run takes the params as it does
    /// those of `resume`.
    pub from: Option<Vec<Saved>>,
    /// Train on this batch at every step instead of on random windows. A
    /// program that accumulates gradients over `n` batches takes the rows
    /// of all `n` here, in order.
    pub batch: Option<&'a Batch>,
    /// Generate text at every evaluation.
    pub sample: Option<&'a Sampling>,
    /// Evaluate before the first step too, if the `eval` clause asks for
    /// evaluations and the run does not resume. The log gives it as step 0.
    pub eval_first: bool,
    /// End the run after the step in which this becomes true, as if `steps`
    /// had been the number of that step. Every run takes at least one step.
    /// A run also ends when a param that trains is NaN or infinite, which
    /// [`Trainer::is_broken`] tells.
    pub stop: Option<&'a AtomicBool>,
    /// Save the run while it goes on.
    pub keep: Option<Keep<'a>>,
    /// Save its state every few steps too.
    pub states: Option<States<'a>>,
    /// Runs the agent of an `agent` clause.
    pub agents: Option<Agents<'a>>,
    /// The batches of each part of a step with [`Trainer::two_parts`]. If this
    /// is not given they are halves, or with a [`Pair`] as the speed of both
    /// computers says.
    pub parts: Option<[usize; 2]>,
    /// The other computer, which computes one of the two parts.
    pub pair: Option<Pair>,
}

impl RunOptions<'_> {
    pub fn new(steps: u64, seed: u64) -> RunOptions<'static> {
        RunOptions {
            steps,
            seed,
            ..RunOptions::default()
        }
    }

    /// The number of steps trained before the run: those of the checkpoint
    /// it resumes.
    pub fn done(&self) -> u64 {
        self.resume.as_ref().map_or(0, |ck| ck.step)
    }

    /// Whether the run was asked to end.
    fn stopped(&self) -> bool {
        self.stop.is_some_and(|s| s.load(Ordering::Relaxed))
    }
}

/// The result of [`Trainer::run`].
pub struct Run<F> {
    pub losses: Vec<f64>,
    /// The trained params and optimizer state.
    pub env: Env<F>,
    /// Time spent in each training step, without evaluation.
    pub times: Vec<Duration>,
    /// Why the rewards of a GRPO run failed, which ended it after the steps
    /// in `losses`.
    pub failed: Option<String>,
}

/// The loss and the time of each step of a run, and the error of its rewards
/// if that ended it.
type Steps = (Vec<f64>, Vec<Duration>, Option<String>);

impl Trainer {
    /// Prepares `module` for training. Data paths are relative to `dir`.
    /// `data` replaces the first data source. The params that the train
    /// block freezes are stored as it says, in bf16 by default.
    pub fn new(module: &Module, dir: &Path, data: Option<&Path>) -> Result<Trainer, String> {
        Trainer::with_weights(module, dir, data, Weights::of(module))
    }

    /// As [`Trainer::new`], with the frozen params stored as `weights`.
    pub fn with_weights(
        module: &Module,
        dir: &Path,
        data: Option<&Path>,
        weights: Weights,
    ) -> Result<Trainer, String> {
        let prompts = module.train.as_ref().is_some_and(|t| t.grpo.is_some());
        let types = module.train.as_ref().map_or(&[][..], |t| &t.columns);
        let columns = columns::columns(&module.graph, types);
        let mut first = None;
        let mut t = Trainer::build(module, weights, |k, file| {
            let path = data_path(dir, data, k, file);
            let d = match types.is_empty() {
                true => read_data(&path, prompts)?,
                false => {
                    let d = Columns::read(&path, &columns)?;
                    columns::check_kept_back(first.get_or_insert_with(|| path.clone()), &path, k)?;
                    Data::Columns(d)
                }
            };
            Ok((path.display().to_string(), Some(d)))
        })?;
        t.set_dir(module, dir);
        Ok(t)
    }

    /// Prepares `module` for planning, such as with [`Trainer::plan_run`],
    /// with the frozen params stored as `weights`. It reads no data, so the
    /// trainer cannot train, and [`Trainer::open_from`] takes a checkpoint
    /// of a model trained on any text.
    pub fn for_plan(module: &Module, weights: Weights) -> Result<Trainer, String> {
        let mut t = Trainer::build(module, weights, |_, file| Ok((file.to_string(), None)))?;
        t.any_text = true;
        Ok(t)
    }

    /// Prepares `module` for sampling and export, which need no tokens: a
    /// token file that does not exist and a file of conversations or columns
    /// are not read and the trainer cannot train. Text files are read, since they
    /// give the vocabulary. The params stay f32, and the models that sample
    /// store them as they ask.
    pub fn for_model(module: &Module, dir: &Path, data: Option<&Path>) -> Result<Trainer, String> {
        let columns = (module.train.as_ref()).is_some_and(|t| !t.columns.is_empty());
        let mut t = Trainer::build(module, Weights::F32, |k, file| {
            let path = data_path(dir, data, k, file);
            // Sampling needs no conversations either.
            let ext = path.extension().and_then(|e| e.to_str());
            let skip = columns || ext == Some("jsonl") || !path.exists() && ext == Some("bin");
            let d = if skip {
                None
            } else {
                Some(read_data(&path, false)?)
            };
            Ok((path.display().to_string(), d))
        })?;
        t.set_dir(module, dir);
        Ok(t)
    }

    /// Sets the directory that the files of `module` are relative to.
    fn set_dir(&mut self, module: &Module, dir: &Path) {
        self.dir = dir.to_path_buf();
        let file = module.train.as_ref().and_then(|t| t.checkpoint.as_ref());
        self.base = file.map(|f| dir.join(f));
    }

    /// Leaves out what only writes text: the models of [`Kv`], which take as
    /// long to compile as the step, and whole logits in an evaluation that
    /// does not fit with them.
    pub fn write_no_text(&mut self) {
        self.kv = Err("the run writes no text".into());
        self.no_text = true;
    }

    /// Makes the prefill of a trainer that [`Trainer::for_model`] made of
    /// `module` read `chunk` tokens at once and the KV cache store its
    /// values as `cache`, as [`plan_sampling_by`] plans it. The logits do
    /// not depend on the chunk.
    pub fn set_kv(&mut self, module: &Module, chunk: usize, cache: DType) -> Result<(), String> {
        self.kv = forward_model(module, Some(chunk), cache)?.2;
        Ok(())
    }

    /// Prepares `module` for training on texts in memory, one for each data
    /// source of the `train` block, in order, with the frozen params
    /// stored as the train block says.
    pub fn from_texts(module: &Module, texts: &[&str]) -> Result<Trainer, String> {
        if (module.train.as_ref()).is_some_and(|t| !t.columns.is_empty()) {
            return Err("the program reads `columns`, which do not come from a text".into());
        }
        let n = module.train.as_ref().map_or(0, |t| t.data.len());
        if module.train.is_some() && texts.len() != n {
            return Err(format!(
                "the train block has {n} data sources, got {} texts",
                texts.len()
            ));
        }
        Trainer::build(module, Weights::of(module), |k, file| {
            Ok((file.to_string(), Some(Data::Text(texts[k].to_string()))))
        })
    }

    /// Prepares `module` for training, with the frozen params stored as
    /// `weights` in the step and in the models that evaluate and sample,
    /// which read the step's params. `read` gives a label for errors and
    /// the data of the `k`th data source, named `file` in the program, or
    /// `None` if it was not read.
    fn build(
        module: &Module,
        weights: Weights,
        mut read: impl FnMut(usize, &str) -> Result<(String, Option<Data>), String>,
    ) -> Result<Trainer, String> {
        let train = module
            .train
            .as_ref()
            .ok_or("the program has no train block")?;
        let opt = module
            .step
            .as_ref()
            .ok_or("the train block selects no optimizer")?;
        let options = step_options(train);
        let (template, groups) = templates(opt);
        let step = build_template_step_with(&module.graph, "loss", template, &groups, &options)
            .map_err(|e| format!("cannot build the training step: {e}"))?
            .graph;
        let loss = step.outputs.iter().position(|o| o.name == "loss").unwrap();
        let t = opt.graph.scalars[0].name.clone();
        for s in &step.scalars {
            let set = s.name == t || s.name == dropout::SEED || s.name == MICRO;
            if !set && !opt.values.iter().any(|(n, _)| *n == s.name) {
                return Err(format!("no value for the runtime scalar `{}`", s.name));
            }
        }
        // What an agent sends next is short, as its last reply is in the
        // cache, and in a wider prefill every row reads as much.
        let agent = (module.train.as_ref().and_then(|t| t.grpo.as_ref()))
            .is_some_and(|g| g.agent.is_some());
        let chunk = agent.then_some(kv::SHORT);
        let (fwd, classes, kv) = forward_model(module, chunk, DType::F32)?;
        // The models that evaluate and sample read the step's params, so
        // every graph stores each frozen param in the same dtype.
        let mut graphs = vec![&step, &fwd];
        if let Ok(kv) = &kv {
            graphs.extend([&kv.prefill, &kv.step]);
            graphs.extend(&kv.greedy);
            graphs.extend(&kv.draw);
            graphs.extend(&kv.sorted);
            graphs.extend(&kv.short);
        }
        let dtypes = dtypes(&graphs, &options, weights);
        let step = store(step, &dtypes);
        let fwd = store(fwd, &dtypes);
        let kv = kv.map(|kv| Kv {
            prefill: store(kv.prefill, &dtypes),
            step: store(kv.step, &dtypes),
            greedy: (kv.greedy).map(|g| store(g, &dtypes)),
            draw: (kv.draw).map(|g| store(g, &dtypes)),
            sorted: (kv.sorted).map(|g| store(g, &dtypes)),
            short: (kv.short).map(|g| store(g, &dtypes)),
            chunk: kv.chunk,
            recurrent: kv.recurrent,
            window: kv.window,
        });
        let columns: Vec<_> = match train.columns.is_empty() {
            true => Vec::new(),
            false => (fwd.inputs.iter())
                .map(|i| (i.name.clone(), i.ty.clone()))
                .collect(),
        };
        let [b, bt] = match columns.first() {
            Some((_, ty)) => [ty.shape[0], 1],
            None => sample::context(&fwd),
        };

        let mut data = Vec::new();
        for (k, (name, file)) in train.data.iter().enumerate() {
            let (label, d) = read(k, file)?;
            let d = match (&train.answer_after, d) {
                (Some(after), Some(Data::Text(text))) => {
                    let lines = Lines::cut(&text, after, bt);
                    Some(Data::Lines(lines.map_err(|e| format!("{label}:{e}"))?))
                }
                (Some(_), Some(_)) => {
                    return Err(format!(
                        "{label}: `lines` reads a .txt file with a question and its answer on each line"
                    ));
                }
                (_, d) => d,
            };
            data.push((name.clone(), label, d));
        }
        let texts: Vec<&str> = data
            .iter()
            .filter_map(|x| match &x.2 {
                Some(Data::Text(text) | Data::Lines(Lines { text, .. })) => Some(text.as_str()),
                _ => None,
            })
            .collect();
        let chats = data
            .iter()
            .filter(|x| {
                matches!(
                    x.2,
                    Some(Data::Chats(_) | Data::Pairs(_) | Data::Prompts(_))
                )
            })
            .count();
        let pairs = data.iter().filter(|x| matches!(x.2, Some(Data::Pairs(_))));
        if let Some((_, label, _)) = pairs.clone().next() {
            if pairs.count() != data.iter().filter(|x| x.2.is_some()).count() {
                return Err(format!(
                    "{label} holds preference pairs and the other data sources must too"
                ));
            }
            if b % 2 == 1 {
                return Err(format!(
                    "{label} holds preference pairs, which take two rows of a batch each, so the \
                     batch size {b} must be even"
                ));
            }
        }
        if let Some((_, label, _)) = (train.grpo.as_ref()).and_then(|_| {
            data.iter()
                .find(|x| matches!(x.2, Some(Data::Text(_) | Data::Lines(_) | Data::Tokens(_))))
        }) {
            return Err(format!(
                "{label}: a `reward` clause reads prompts from .jsonl files"
            ));
        }
        let prompts = data.iter().any(|x| matches!(x.2, Some(Data::Prompts(_))));
        if prompts && train.grpo.as_ref().is_some_and(|g| g.group < 2) {
            return Err(
                "`sample group 1` draws one reply to each prompt, and GRPO learns from how much \
                 better a reply is than the others in its group. Set the group to 2 or more. \
                 Without an `agent` line it is the batch size B"
                    .into(),
            );
        }
        // An agent can do other things in each run, even with a model that does not.
        let same = |g: &frugl_front::Grpo| g.agent.is_none() && g.temperature == 0.0;
        if prompts && train.grpo.as_ref().is_some_and(same) {
            return Err(
                "`sample` at temperature 0 draws the same reply again for the whole group, and \
                 GRPO learns from how the replies to a prompt differ. Set a temperature above 0, \
                 such as 1.0"
                    .into(),
            );
        }
        if chats > 0 && chats != data.iter().filter(|x| x.2.is_some()).count() {
            return Err("the data sources mix .jsonl conversations and other files".into());
        }
        let vocab = match texts.len() {
            0 => None,
            n if n == data.len() => Some(Vocab::new(texts)),
            _ => return Err("the data sources mix .txt text and .bin token files".into()),
        };
        if let Some(v) = &vocab {
            if v.len() > 1 << 16 {
                return Err(format!(
                    "the data has {} distinct characters, frugl supports at most 65536",
                    v.len()
                ));
            }
            if v.len() > classes {
                return Err(format!(
                    "the data has {0} distinct characters, but the last axis of the logits has room for {classes}, make it at least {0}",
                    v.len()
                ));
            }
        }
        let mut sources = Vec::new();
        let mut stops = Vec::new();
        let mut has_data = true;
        for (name, label, d) in data {
            let (tokens, what) = match d {
                Some(Data::Text(text)) => {
                    // At most 65,536 characters, so 16 bits hold each one.
                    let tokens = vocab.as_ref().unwrap().encode(&text).unwrap();
                    let short: Vec<u16> = tokens.into_iter().map(|k| k as u16).collect();
                    (short.into(), "characters")
                }
                Some(Data::Lines(lines)) => {
                    let vocab = vocab.as_ref().unwrap();
                    stops = vocab.id('\n').into_iter().collect();
                    sources.push((name, Source::Lines(lines.rows(vocab))));
                    continue;
                }
                Some(Data::Tokens(tokens)) => (tokens, "tokens"),
                // Their tokens come with the tokenizer.
                Some(Data::Chats(c)) => {
                    sources.push((name, Source::Chats(Chats::new(label, c))));
                    continue;
                }
                Some(Data::Pairs(c)) => {
                    sources.push((name, Source::Chats(Chats::pairs(label, c))));
                    continue;
                }
                Some(Data::Prompts(p)) => {
                    sources.push((name, Source::Prompts(Prompts::new(label, p))));
                    continue;
                }
                Some(Data::Columns(c)) => {
                    sources.push((name, Source::Columns(c)));
                    continue;
                }
                None => {
                    has_data = false;
                    sources.push((name, Source::Tokens(Vec::<u16>::new().into())));
                    continue;
                }
            };
            let bad = tokens.first_at_least(classes);
            if let Some(i) = bad.map_err(|e| format!("{label}: {e}"))? {
                return Err(format!(
                    "{label}: token {} at position {i}, but the loss has {classes} classes",
                    tokens.get(i)
                ));
            }
            if tokens.len() <= bt {
                return Err(format!(
                    "{label}: {} {what}, need more than T = {bt}: use a longer text or a smaller T",
                    tokens.len()
                ));
            }
            sources.push((name, Source::Tokens(tokens)));
        }
        Ok(Trainer {
            fwd,
            step,
            vocab,
            tokenizer: None,
            shape: [b, bt],
            columns,
            short: Vec::new(),
            groups: Vec::new(),
            held: None,
            accumulate: train.accumulate as usize,
            sources,
            has_data,
            any_text: false,
            eval: train.eval.clone(),
            t,
            values: opt.values.clone(),
            loss,
            classes,
            kv,
            draft: train.draft.map(|n| n as usize),
            tensors: train.tensors.clone(),
            frozen: train.frozen.clone(),
            base: None,
            files: None,
            eos: train.eos,
            grams: OnceLock::new(),
            allow: frugl_plan::Allow::of(&train.allow).0,
            f16_matmuls: false,
            f32_values: false,
            experts: 0,
            sampling_memory: None,
            no_text: false,
            inexact: None,
            devices: 1,
            two_parts: false,
            split: None,
            typed: std::iter::once((&opt.optimizer, &opt.at))
                .chain(opt.groups.iter().map(|g| (&g.optimizer, &g.at)))
                .find(|(_, at)| !at.is_empty())
                .map(|(o, _)| o.clone()),
            stored: Vec::new(),
            optimizer_at: module.optimizer_at,
            fitted: None,
            planned: None,
            waiting: (Waiting::default(), 0),
            host_memory: None,
            spare: None,
            disk: None,
            grpo: train.grpo.clone(),
            stops,
            answer_after: train.answer_after.clone(),
            dir: PathBuf::new(),
        })
    }

    /// Plans the training step within `budget` bytes, if given, and makes
    /// both backends run the planned step: with its updates moved up and
    /// with the recomputation the budget needs, which gives the same
    /// results, and with the lower-precision storage it needs if
    /// [`Trainer::allow`] permits it. Checkpoints hold optimizer state in
    /// f32 either way. Fails with an itemised report if no plan fits.
    /// The budget is checked for the C step: [`Trainer::fit_for`] checks
    /// it for the step of another target.
    pub fn fit(&mut self, budget: Option<u64>) -> Result<frugl_plan::Fit, String> {
        self.fit_for(budget, Target::Cpu).map_err(|e| e.to_string())
    }

    /// As [`Trainer::fit`], with the budget checked for the step scheduled
    /// for `target`: [`Target::Gpu`] for [`Trainer::build_metal`] and
    /// [`Target::Cuda`] for a CUDA step. Only a step built for the same
    /// target is then built. A CUDA step also takes GPU memory outside its
    /// arena, which the budget counts too.
    pub fn fit_for(
        &mut self,
        budget: Option<u64>,
        target: Target,
    ) -> Result<frugl_plan::Fit, frugl_plan::FitError> {
        let halved = self.halve_cache(target);
        halved.map_err(frugl_plan::FitError::Schedule)?;
        let fit = self.plan_for(&self.step, budget, target)?;
        self.use_plan(&fit, target);
        Ok(fit)
    }

    /// Stores the KV cache of a run with a reward in f16 on CUDA, as a server
    /// does on a GPU (see [`Device::kv_cache`]). The caches of the replies that
    /// a GRPO step draws at once are most of what drawing takes, and with half
    /// of them there is room for more weights in f16 (see `unpack` in
    /// `native.rs`). [`Trainer::fit_for`] does it too. Call it before
    /// [`Trainer::plan_for`] on a trainer that no fit has seen.
    pub fn halve_cache(&mut self, target: Target) -> Result<(), String> {
        if self.grpo.is_some()
            && target.cuda()
            && let (Ok(kv), Some(logits)) = (&self.kv, self.fwd.output(LOGITS))
        {
            self.kv = Ok(deep_kv(&self.fwd, logits, kv.chunk, DType::F16)?);
        }
        Ok(())
    }

    /// Trains with a plan that [`Trainer::plan_for`] made for `target`.
    pub fn use_plan(&mut self, fit: &frugl_plan::Fit, target: Target) {
        self.fitted = Some(target);
        self.waiting = waiting(fit);
        self.planned = Some((fit.graph.clone(), fit.program.clone(), fit.plan.clone()));
        self.step = fit.graph.clone();
        if self.step.scalars.iter().any(|s| s.name == SCALE) {
            self.values.push((SCALE.into(), FIRST_SCALE as f64));
        }
        if let Some(q) = &fit.quantized {
            self.stored.extend(q.states.iter().cloned());
        }
    }

    /// The plan that [`Trainer::fit_for`] makes for `step`, the training step
    /// as it was before any fit, without training it so.
    ///
    /// On several devices only a part of the step runs for each batch. Its
    /// kernels are fused and laid out anew, so it can take a little more than
    /// the step, and the budget holds for it too.
    pub fn plan_for(
        &self,
        step: &Graph,
        budget: Option<u64>,
        target: Target,
    ) -> Result<frugl_plan::Fit, frugl_plan::FitError> {
        use frugl_plan::{Fit, FitError};
        let step = &*self.halved(Cow::Borrowed(step), target, self.shape[1]);
        let most = budget.unwrap_or(u64::MAX);
        // `fit` with what runs for a batch counted, if that is in the budget.
        let within = |mut fit: Fit| {
            // The plan was chosen with the other models of a run whose frozen
            // weights all wait in host memory. They take less if some do not.
            if fit.hosted.is_some() && fit.others > fit.plan.layout.transient_bytes {
                let least = self.least_beside(&fit).map_err(FitError::Schedule)?;
                fit.others = least.0;
            }
            if let Some((p, plan)) = self.batch_of(&fit).map_err(FitError::Schedule)? {
                let outside = self.outside(target);
                let outside = outside.map_err(|e| FitError::Schedule(e.0))?;
                fit.others = fit.others.max(plan.layout.transient_bytes);
                fit.outside = fit.outside.max(outside(&p));
            }
            match fit.total_bytes() <= most {
                true => Ok(fit),
                false => Err(FitError::TooBig {
                    budget: most,
                    best: Box::new(fit),
                    more: Vec::new(),
                }),
            }
        };
        let mut room = budget;
        loop {
            let (fit, more) = match self.plan_step(step, room, target) {
                Err(FitError::TooBig { best, more, .. }) => (*best, Some(more)),
                fit => (fit?, None),
            };
            let own = fit.total_bytes();
            match (within(fit), more) {
                (Err(FitError::TooBig { budget, best, .. }), Some(more)) => {
                    let more = more.into_iter().map(|(a, fit)| (a, fit.and_then(within)));
                    let more = more.collect();
                    return Err(FitError::TooBig { budget, best, more });
                }
                (Err(FitError::TooBig { best, .. }), None) => {
                    room = Some(own.saturating_sub(best.total_bytes() - most));
                }
                (fit, _) => return fit,
            }
        }
    }

    /// `step`, a training step on rows of `tokens` tokens, with its large values
    /// in f16 if a step for `target` keeps them so. A step for shorter rows
    /// rounds the same values as the program's step. The backward pass on several
    /// devices stays in f32: a device cannot run its batch again, with a smaller
    /// scale of the gradients, while the others wait for its sums.
    fn halved<'a>(&self, step: Cow<'a, Graph>, target: Target, tokens: usize) -> Cow<'a, Graph> {
        // `--matmul f16` stores the values that its GEMMs read in f16 itself.
        if target != Target::Cuda || self.f32_values {
            return step;
        }
        let least = frugl_plan::HALF_VALUES * tokens / self.shape[1].max(1);
        let one = self.devices == 1 && !self.two_parts;
        Cow::Owned(frugl_plan::halve(&step, least, one))
    }

    /// The plan of `step` alone for [`Trainer::plan_for`], beside the other
    /// models of the run.
    fn plan_step(
        &self,
        step: &Graph,
        budget: Option<u64>,
        target: Target,
    ) -> Result<frugl_plan::Fit, frugl_plan::FitError> {
        let error = |e: SchedError| frugl_plan::FitError::Schedule(e.0);
        let outside = &self.outside(target).map_err(error)?;
        // Steps for short rows run in the memory of this step. With only that
        // of a piece outside the arena, they would run in pieces too, which
        // is slower. So a step that may get them leaves room for whole
        // logits if it fits so with every weight on the GPU, as a copy of
        // weights in each step is slower than pieces.
        let short = target.cuda() && self.fwd.inputs.iter().any(|i| i.name == MASK);
        let whole = || match short {
            true => Ok(outside(&schedule_for(step, target).map_err(error)?)),
            false => Ok(0),
        };
        let plan = || {
            let mut planner = Planner::new(Cow::Borrowed(step), target)
                .counting(outside)
                .host_memory(self.host_memory)
                .spare(self.spare)
                .disk(self.disk);
            let fit = planner.fit(None, self.allow)?;
            Ok((planner, fit))
        };
        // Each takes about as long as the other.
        let mut both = frugl_plan::each(&[true, false], |&first| match first {
            true => plan().map(|made| (Some(made), 0)),
            false => whole().map(|whole| (None, whole)),
        });
        let whole = both.pop().expect("one of each")?.1;
        let made = both.pop().expect("one of each")?.0;
        let (mut planner, mut fit) = made.expect("the first makes a plan");
        planner.leave_with(whole, &mut fit);
        let Some(b) = budget else {
            return Ok(fit);
        };
        // The budget is for the whole run. No plan of the step makes its
        // other models smaller, so each plan counts them.
        let (others, wide) = (self.least_beside(&fit)).map_err(frugl_plan::FitError::Schedule)?;
        fit.others = others;
        fit.outside = fit.outside.max(wide);
        if fit.total_bytes() <= b {
            return Ok(fit);
        }
        planner.beside(others, others);
        if short {
            planner.leave(whole.max(wide));
            if let Ok(Some(fit)) = planner.first(budget, self.allow) {
                return Ok(fit);
            }
        }
        planner.leave(wide);
        if let Some(fit) = planner.first(budget, self.allow)? {
            return Ok(fit);
        }
        // Weights wait in host memory only if no other plan fits.
        if let Some(fit) = fit.all_waiting()? {
            let waiting = self.least_beside(&fit);
            let waiting = waiting.map_err(frugl_plan::FitError::Schedule)?.0;
            planner.beside(others, waiting);
        }
        let fit = planner.fit(budget, self.allow)?;
        if fit.hosted.is_none() {
            return Ok(fit);
        }
        // Writing text may need more than a step with weights in host memory.
        // More of them wait if that makes room for it. One or two tries do in
        // most cases. Text is no reason for a plan of last resort.
        let mut more = fit.clone();
        for _ in 0..40 {
            let run = self.plan_run(&more, None, true);
            let run = run.map_err(frugl_plan::FitError::Schedule)?;
            let over = run.total_bytes().saturating_sub(b);
            if over == 0 {
                return Ok(more);
            }
            let room = more.total_bytes().saturating_sub(over);
            match planner.fit_as_allowed(Some(room), self.allow) {
                Ok(next) if !next.last_resort() || fit.last_resort() => {
                    more = next;
                }
                _ => break,
            }
        }
        Ok(fit)
    }

    /// Trains in the interpreter for `o.steps` steps from the params of
    /// [`Trainer::start_env`], calling `log` after every step. Batches are
    /// `o.batch` or random windows of the training text, drawn from a
    /// generator seeded with `o.seed`.
    pub fn run<F: Float>(
        &self,
        mut o: RunOptions,
        mut log: impl FnMut(&Log),
    ) -> Result<Run<F>, String> {
        let done = o.done();
        let mut env = self.take_env(&mut o)?;
        self.set_values(&mut env, o.seed)?;
        let mut engine = Interp {
            t: self,
            env: &mut env,
            seed: o.seed,
        };
        let (losses, times, failed) = self.train(&mut engine, &o, done, &mut log)?;
        Ok(Run {
            losses,
            env,
            times,
            failed,
        })
    }

    /// The params and optimizer state a run with `o` starts from: those of
    /// the checkpoint it resumes, the params of `o.from` with fresh
    /// optimizer state, or values drawn from `o.seed`.
    pub fn start_env<F: Float>(&self, mut o: RunOptions) -> Result<Env<F>, String> {
        self.take_env(&mut o)
    }

    fn take_env<F: Float>(&self, o: &mut RunOptions) -> Result<Env<F>, String> {
        match self.take_start(o)? {
            Some(start) => self.start_env_of(start),
            None => {
                check_drawn(&self.step)?;
                Env::try_new(&self.step, o.seed).map_err(|e| e.0)
            }
        }
    }

    /// Takes the params and optimizer state that a run with `o` starts
    /// from, if `o` gives them.
    fn take_start(&self, o: &mut RunOptions) -> Result<Option<Start>, String> {
        Ok(match (o.resume.take(), o.from.take()) {
            (Some(ck), _) => Some(self.resume_start(ck.into())?),
            (None, Some(params)) => Some(Start::from(params.into(), o.seed, self.stored.len())),
            (None, None) => None,
        })
    }

    /// Binds the runtime scalars that keep one value for the whole run:
    /// those of the optimizer and the seed that dropout reads in a run
    /// with `seed`.
    fn set_values<F: Float>(&self, env: &mut Env<F>, seed: u64) -> Result<(), String> {
        for (name, v) in &self.values {
            set_scalar(&self.step, env, name, *v)?;
        }
        let run = dropout::run_seed(seed);
        set_scalar(&self.step, env, dropout::SEED, run.into())
    }

    /// The training loop shared by every engine: the same windows, step
    /// numbers and evaluations for a given seed, after `done` steps.
    fn train(
        &self,
        engine: &mut dyn Engine,
        o: &RunOptions,
        done: u64,
        log: &mut dyn FnMut(&Log),
    ) -> Result<Steps, String> {
        self.need_data()?;
        if let Some(g) = &self.grpo {
            return self.train_grpo(engine, o, done, g, log);
        }
        let mut batches = self.batches(o.seed, done);
        let mut losses = Vec::new();
        let mut times = Vec::new();
        if let Some(b) = o.batch {
            self.check_batch(b, self.accumulate)?;
        }
        let rows = self.shape[0] * self.shape[1];
        let mut keeper = Keeper::new(o, done);
        if o.eval_first
            && done == 0
            && let Some(e) = &self.eval
        {
            let val = self.eval_on(engine, e, 0)?;
            log(&Log {
                step: 0,
                loss: f64::NAN,
                tokens: 0,
                val: Some(val),
                sample: None,
                grpo: None,
            });
        }
        for k in done + 1..=done + o.steps {
            let (mut time, mut tokens) = (Duration::ZERO, 0);
            let mut batch = |j: usize, at: &mut Batches| {
                let part = |v: &[f64]| v[(j - 1) * rows..j * rows].to_vec();
                let batch = match o.batch {
                    Some(b) => Inputs::text(Batch {
                        idx: part(&b.idx),
                        tgt: part(&b.tgt),
                        mask: b.mask.as_deref().map(part),
                        adv: b.adv.as_ref().map(|w| Scored {
                            adv: part(&w.adv),
                            reward: part(&w.reward),
                        }),
                    }),
                    None => self.next_batch(at),
                };
                tokens += self.read_by(&batch);
                batch
            };
            let loss = if engine.devices() > 1 {
                // The devices run the batches of a step at once.
                let all: Vec<Inputs> = (1..=self.accumulate)
                    .map(|j| batch(j, &mut batches))
                    .collect();
                let start = Instant::now();
                let loss = engine.step_all(k, &all);
                time = start.elapsed();
                loss.map_err(|(j, e)| {
                    if j == 0 {
                        return e;
                    }
                    // Batch `j` is not the one that was drawn last.
                    let mut at = self.batches(o.seed, k - 1);
                    (0..j).for_each(|_| _ = self.next_batch(&mut at));
                    self.name_rows(e, k, &at)
                })
            } else {
                self.step_on(self.accumulate, |j, micro| {
                    let batch = batch(j, &mut batches);
                    let start = Instant::now();
                    let loss = engine.step(k, j, micro, &batch);
                    let loss = loss.map_err(|e| self.name_rows(e, k, &batches));
                    time += start.elapsed();
                    loss
                })
            };
            // NaN params can pick an expert that does not exist, so a step
            // fails after one that broke them with a finite loss. After any
            // other error the params may be on a GPU that nothing can read.
            let picked = |e: &String| e.contains("out of range");
            if loss.as_ref().is_err_and(picked) && engine.is_broken() {
                break;
            }
            let loss = loss?;
            times.push(time);
            losses.push(loss);
            let (val, sample) = self.evaluate(engine, k, o.sample)?;
            log(&Log {
                step: k,
                loss,
                tokens,
                val,
                sample,
                grpo: None,
            });
            if o.stopped() || keeper.ends(engine, k, loss) {
                break;
            }
        }
        Ok((losses, times, None))
    }

    /// The graph that runs `batch`, batch `j` of step `k` of a run with
    /// `seed`, with the step number, the seed, [`MICRO`] and the batch bound
    /// in `env`.
    fn bind<'g, F: Float>(
        &'g self,
        env: &mut Env<F>,
        seed: u64,
        k: u64,
        (j, micro): (usize, f64),
        batch: &Inputs,
    ) -> Result<&'g Graph, String> {
        let cut = match batch {
            Inputs::Tokens(b, _) => self.cut_of(b, micro),
            Inputs::Columns(_) => None,
        };
        let g = cut.map_or(&self.step, |i| &self.short[i].1);
        set_scalar(g, env, &self.t, k as f64)?;
        if self.accumulate > 1 {
            set_scalar(g, env, MICRO, micro)?;
            let seed = Trainer::batch_seed(seed, j);
            set_scalar(g, env, dropout::SEED, seed.into())?;
        }
        self.set_inputs(g, env, batch)?;
        Ok(g)
    }

    /// The error `e` of step `k` with the rows of columns that `at` drew last.
    fn name_rows(&self, e: String, k: u64, at: &Batches) -> String {
        let (name, source) = &self.sources[0];
        let Source::Columns(all) = source else {
            return e;
        };
        let b = self.shape[0];
        let i = (at.drawn as usize - 1) % all.len().div_ceil(b);
        let rows = &at.order[i * b..][..b];
        format!("step {k} on {}", rows_of(rows, name, &e))
    }

    /// Runs one optimizer step on `n` batches: `run` for each of them,
    /// numbered from 1, with its [`MICRO`]. The step starts its sums at 1 and
    /// updates the params at `accumulate`, so between them there may be any
    /// number of batches. Returns the loss of all of them: the last one that
    /// `run` returns if the step sums the losses itself and their mean if not.
    fn step_on(
        &self,
        n: usize,
        mut run: impl FnMut(usize, f64) -> Result<f64, String>,
    ) -> Result<f64, String> {
        let micro = |j: usize| match n == self.accumulate {
            true => j as f64,
            false if j == 1 => 1.0,
            false if j == n => self.accumulate as f64,
            false => 1.5,
        };
        let losses = (1..=n)
            .map(|j| run(j, micro(j)))
            .collect::<Result<Vec<_>, _>>()?;
        Ok(match self.sums_losses() {
            true => losses[losses.len() - 1],
            false => self.mean_loss(&losses),
        })
    }

    /// The replies that a GRPO step draws at once: a group to each of its
    /// prompts.
    pub fn rows_at_once(&self) -> Replies {
        let all = Replies {
            prompts: self.accumulate,
            each: (self.grpo.as_ref()).map_or(self.shape[0], |g| g.group as usize),
        };
        // Each run of an agent has messages of its own, so no two rows share
        // a prompt.
        match self.runs_agent() {
            true => all.rows().into(),
            false => all,
        }
    }

    /// Whether GRPO trains on the runs of an agent.
    pub fn runs_agent(&self) -> bool {
        self.grpo.as_ref().is_some_and(|g| g.agent.is_some())
    }

    /// Whether the step sums the losses of its batches itself (see
    /// [`LOSS_SUM`]), so that the loss of its last batch is that of the
    /// optimizer step.
    pub(crate) fn sums_losses(&self) -> bool {
        self.step.states.iter().any(|s| s.name == LOSS_SUM)
    }

    /// The loss of an optimizer step whose batches had `losses`, when the
    /// step does not sum them itself.
    pub(crate) fn mean_loss(&self, losses: &[f64]) -> f64 {
        losses.iter().fold(0.0, |sum, l| sum + l) / self.accumulate as f64
    }

    /// The value of the run seed scalar for batch `j` of an optimizer step
    /// in a run with `seed`. The batches of a step share its step number,
    /// so each gets its own seed and with it its own dropout masks.
    fn batch_seed(seed: u64, j: usize) -> f32 {
        dropout::run_seed(seed.wrapping_add((j as u64 - 1).wrapping_mul(0x9E_3779)))
    }

    /// The draws of the training batches of a run with `seed`, after `done`
    /// steps.
    fn batches(&self, seed: u64, done: u64) -> Batches {
        let seed = seed ^ 0x6A09_E667_F3BC_C908;
        let drawn = done * self.accumulate as u64;
        let mut rng = Rng(seed);
        for _ in 0..drawn * self.shape[0] as u64 {
            rng.next_u64();
        }
        Batches {
            rng,
            seed,
            drawn,
            order: Vec::new(),
        }
    }

    /// Fails unless `b` has the rows of `batches` batches.
    fn check_batch(&self, b: &Batch, batches: usize) -> Result<(), String> {
        if !self.columns.is_empty() {
            return Err("the program reads `columns`, not a batch of tokens".into());
        }
        let [rows, t] = self.shape;
        let rows = rows * batches;
        let mask = b.mask.as_ref().map_or(rows * t, Vec::len);
        let adv = (b.adv.as_ref()).map_or([rows * t; 2], |w| [w.adv.len(), w.reward.len()]);
        if b.idx.len() != rows * t || b.tgt.len() != rows * t || mask != rows * t {
            return Err(format!(
                "a batch of {rows}x{t} tokens needs {} tokens and targets, got {} and {}",
                rows * t,
                b.idx.len(),
                b.tgt.len()
            ));
        }
        if adv != [rows * t; 2] {
            return Err(format!(
                "a batch of {rows}x{t} tokens needs {} weights in `batch.adv` and rewards, got {} and {}",
                rows * t,
                adv[0],
                adv[1]
            ));
        }
        Ok(())
    }

    /// Fails unless every data source was read, and conversations made
    /// into tokens.
    fn need_data(&self) -> Result<(), String> {
        if !self.has_data {
            return Err("training needs the data files, which were not read".into());
        }
        for (_, s) in &self.sources {
            let (file, what) = match s {
                Source::Chats(c) if !c.ready() => (&c.file, "conversations"),
                Source::Prompts(p) if !p.ready() => (&p.file, "prompts"),
                _ => continue,
            };
            return Err(format!(
                "{file} holds {what}, which need the tokenizer.json of an instruct model \
                 and its chat template to become tokens"
            ));
        }
        Ok(())
    }

    /// Whether the data sources hold conversations or prompts, which a
    /// chat template makes into tokens.
    pub fn has_chats(&self) -> bool {
        (self.sources.iter()).any(|s| matches!(s.1, Source::Chats(_) | Source::Prompts(_)))
    }

    /// Whether a conversation of the data sources has a picture.
    pub fn reads_pictures(&self) -> bool {
        self.sources.iter().any(|(_, s)| match s {
            Source::Chats(c) => (c.conversations.iter())
                .flat_map(|c| &c.messages)
                .any(|m| !m.pictures.is_empty()),
            _ => false,
        })
    }

    /// Reads each picture of the conversations of the data sources with `see`,
    /// which gives what the model reads for a picture file. This comes before
    /// [`Trainer::set_template`]. The vectors stay in memory for the run.
    pub fn see_pictures(
        &mut self,
        mut see: impl FnMut(&Path) -> Result<Arc<Picture>, String>,
    ) -> Result<(), String> {
        let channels = pictures::channels(&self.fwd);
        for (_, s) in &mut self.sources {
            let Source::Chats(c) = s else { continue };
            let dir = Path::new(&c.file).parent().unwrap_or(Path::new(""));
            for conversation in &c.conversations {
                let err = |e: String| format!("{}:{}: {e}", c.file, conversation.line);
                for (_, file) in conversation.messages.iter().flat_map(|m| &m.pictures) {
                    let channels = channels.ok_or_else(|| {
                        err(
                            "the conversation has a picture and the program reads only text. \
                             Write the program again with `frugl new --chat --images`"
                                .into(),
                        )
                    })?;
                    if !c.seen.contains_key(file) {
                        let picture = see(&dir.join(file)).map_err(err)?;
                        picture.check(channels).map_err(err)?;
                        c.seen.insert(file.clone(), picture);
                    }
                }
            }
        }
        Ok(())
    }

    /// Makes the conversations of the data sources into tokens with the
    /// trainer's tokenizer and its chat `template`. Each batch row is one
    /// conversation, cut at `T + 1` tokens.
    pub fn set_template(&mut self, template: &Template) -> Result<(), String> {
        let tk =
            (self.tokenizer.as_ref()).ok_or("conversations need a tokenizer to become tokens")?;
        let t = self.shape[1];
        for (_, s) in &mut self.sources {
            match s {
                Source::Chats(c) => c.tokenize(tk, template, t, self.classes)?,
                Source::Prompts(p) => p.tokenize(tk, template, t)?,
                Source::Tokens(_) | Source::Lines(_) | Source::Columns(_) => {}
            }
        }
        if self.grpo.is_some() {
            self.stops = template.stops(tk)?;
        }
        Ok(())
    }

    /// The next batch of the training source: random windows of its
    /// tokens or the next lines, conversations or rows of columns of a pass
    /// over them all.
    fn next_batch(&self, at: &mut Batches) -> Inputs {
        let [b, t] = self.shape;
        Inputs::text(match &self.sources[0].1 {
            Source::Tokens(train) => {
                let starts: Vec<usize> = (0..b).map(|_| at.rng.below(train.len() - t)).collect();
                batch(train, t, &starts)
            }
            Source::Lines(all) | Source::Chats(Chats { rows: all, .. }) => {
                // A preference pair moves as one unit of two rows.
                let unit = if all.paired { 2 } else { 1 };
                let rows = self.next_rows(at, all.len(), unit, |r| all.end(r));
                let end = rows.iter().map(|&r| all.end(r)).max().unwrap_or(0);
                return Inputs::Tokens(all.batch(rows, self.padded(end)), all.placed(rows));
            }
            Source::Columns(all) => {
                let rows = self.next_rows(at, all.len(), 1, |_| 0);
                return Inputs::Columns(all.batch(rows));
            }
            Source::Prompts(_) => unreachable!("GRPO makes its own batches"),
        })
    }

    /// The tokens that the rows of a batch whose longest one has `end` are
    /// padded to: those of the shortest step that holds it.
    fn padded(&self, end: usize) -> usize {
        let fits = self.short.iter().find(|s| s.0 >= end);
        fits.map_or(self.shape[1], |s| s.0)
    }

    /// The rows of the next batch of a source of `n` rows (see
    /// [`Trainer::pass`]).
    fn next_rows<'b>(
        &self,
        at: &'b mut Batches,
        n: usize,
        unit: usize,
        end: impl Fn(usize) -> usize,
    ) -> &'b [usize] {
        let b = self.shape[0];
        let batches = n.div_ceil(b) as u64;
        let (pass, i) = (at.drawn / batches, (at.drawn % batches) as usize);
        if i == 0 || at.order.is_empty() {
            at.order = self.pass(n, unit, end, at.seed, pass);
        }
        at.drawn += 1;
        &at.order[i * b..][..b]
    }

    /// The rows of the batches of pass `pass` over `n` rows in a run with
    /// `seed`. `unit` rows in a row move as one and row `r` has `end(r)`
    /// tokens. Each row comes once, in a new random order for each pass. The
    /// batches are made inside the groups of rows of about the same length
    /// and come in a random order too. The rows left over in a group go with
    /// those of the next longer one. If the last of them do not fill a
    /// batch, it ends the pass and other rows of the same pass fill it.
    fn pass(
        &self,
        n: usize,
        unit: usize,
        end: impl Fn(usize) -> usize,
        seed: u64,
        pass: u64,
    ) -> Vec<usize> {
        let (b, units) = (self.shape[0] / unit, n / unit);
        let end = |u: usize| (u * unit..(u + 1) * unit).map(&end).max();
        let mut rng = Rng(Rng(seed ^ pass.wrapping_mul(0xC2B2_AE3D_27D4_EB4F)).next_u64());
        let mut rows: Vec<usize> = (0..units).collect();
        rng.shuffle(&mut rows);
        let drawn = rows.clone();
        rows.sort_by_key(|&u| self.groups.iter().position(|&g| Some(g) >= end(u)));
        let (full, rest) = rows.split_at(units / b * b);
        let mut batches: Vec<&[usize]> = full.chunks(b).collect();
        rng.shuffle(&mut batches);
        let mut order = batches.concat();
        if !rest.is_empty() {
            // Only a file with fewer rows than a batch has none but `rest`.
            let others = drawn.iter().filter(|u| !rest.contains(u));
            let fill = others.chain(drawn.iter().cycle());
            order.extend(rest.iter().chain(fill).take(b));
        }
        (order.into_iter())
            .flat_map(|u| u * unit..(u + 1) * unit)
            .collect()
    }

    /// What a step reads as `batch`, for its speed: tokens, or rows of
    /// columns.
    fn read_by(&self, batch: &Inputs) -> usize {
        match batch {
            Inputs::Tokens(b, _) => b.idx.len(),
            Inputs::Columns(_) => self.shape[0],
        }
    }

    /// The step of [`Trainer::short`] that runs `batch` with [`MICRO`] at
    /// `micro`, or `None` for the step of the program. The last batch updates
    /// the params, so it never runs in the one that only counts.
    fn cut_of(&self, batch: &Batch, micro: f64) -> Option<usize> {
        let mut row = batch.idx.len() / self.shape[0];
        let counts = self.counts_ties() && micro < self.accumulate as f64 && row == self.shape[1];
        if counts && batch.teaches_nothing() {
            row = 0;
        }
        self.short.iter().position(|s| s.0 == row)
    }

    /// Whether `batch` with [`MICRO`] at `micro` only has its targets counted,
    /// so no model reads its tokens.
    fn only_counts(&self, batch: &Batch, micro: f64) -> bool {
        self.cut_of(batch, micro)
            .is_some_and(|i| self.short[i].0 == 0)
    }

    /// Whether a group whose replies all score the same only has its targets
    /// counted.
    fn counts_ties(&self) -> bool {
        self.short.first().is_some_and(|s| s.0 == 0)
    }

    /// Makes the evaluation hold for a model that [`peek_proof`] passed: no
    /// infinite value of a later token shows in a guess and no large logit
    /// swallows the loss. A model whose values are finite and whose logits stay
    /// below 1024 scores the same bits as before.
    pub fn score_finite(&mut self) -> Result<(), String> {
        let need = kv::needed(&self.fwd, self.fwd.output("loss"));
        let mut guesses = (self.fwd.nodes.iter().zip(need))
            .filter(|(n, need)| *need && matches!(n.op, Op::SoftmaxXent { .. }));
        let (guess, _) = guesses.next().ok_or("the loss has no cross_entropy")?;
        let finite = kv::finite(&self.fwd, guess.args[0])?;
        self.fwd = kv::exact(&finite)?;
        self.inexact = Some(finite);
        Ok(())
    }

    /// The evaluation loss after step `k`, and a sample if `s` is given,
    /// when the `eval` clause asks for an evaluation at that step.
    fn evaluate(
        &self,
        engine: &mut dyn Engine,
        k: u64,
        s: Option<&Sampling>,
    ) -> Result<(Option<f64>, Option<String>), String> {
        Ok(match &self.eval {
            Some(e) if k.is_multiple_of(e.every) => (
                Some(self.eval_on(engine, e, k)?),
                s.map(|s| engine.sample(s)).transpose()?,
            ),
            _ => (None, None),
        })
    }

    /// The loss on what `e` evaluates on after step `k`. An error names the
    /// rows of columns.
    fn eval_on(&self, engine: &mut dyn Engine, e: &Eval, k: u64) -> Result<f64, String> {
        let batches = self.eval_inputs(e);
        engine.eval(k, &batches).map_err(|x| {
            let source = self.sources.iter().find(|s| s.0 == e.on);
            let Some((name, Source::Columns(all))) = source else {
                return x;
            };
            let bad = |b: &Inputs| engine.eval(k, std::slice::from_ref(b)).is_err();
            let j = batches.iter().position(bad).unwrap_or(0);
            let rows = self.eval_rows(e, all.len(), j);
            format!("eval on {}", rows_of(&rows, name, &x))
        })
    }

    /// The rows of batch `j` of the evaluation `e` on columns of `n` rows.
    fn eval_rows(&self, e: &Eval, n: usize, j: usize) -> Vec<usize> {
        let b = self.shape[0];
        let rows = e.batches as usize * b;
        // Rows that come more than once go to different batches, since a loss
        // may compare the rows of a batch with each other.
        let at = |r: usize| if rows > n { r % n } else { r * n / rows };
        (j * b..(j + 1) * b).map(at).collect()
    }

    /// What `e` evaluates on: [`Trainer::eval_batches`], or as many batches
    /// of rows of columns, spread evenly in the same way.
    fn eval_inputs(&self, e: &Eval) -> Vec<Inputs> {
        let source = self.sources.iter().find(|s| s.0 == e.on);
        let Some((_, Source::Columns(all))) = source else {
            return self.eval_tokens(e);
        };
        (0..e.batches as usize)
            .map(|j| Inputs::Columns(all.batch(&self.eval_rows(e, all.len(), j))))
            .collect()
    }

    /// The forward graph that evaluates [`Trainer::eval_batches`].
    fn evaluates(&self) -> &Graph {
        self.held.as_ref().map_or(&self.fwd, |h| &h.1)
    }

    /// `e.batches` batches of windows, lines or conversations spread evenly
    /// over the source `e.on`. With as many rows as lines or conversations,
    /// each one is in one batch. After [`Trainer::add_short_steps`] their rows
    /// may have fewer than `T` tokens.
    pub fn eval_batches(&self, e: &Eval) -> Vec<Batch> {
        let tokens = |x| match x {
            Inputs::Tokens(b, _) => b,
            Inputs::Columns(_) => unreachable!("columns make no batch of tokens"),
        };
        self.eval_tokens(e).into_iter().map(tokens).collect()
    }

    /// The batches of [`Trainer::eval_batches`] with their pictures.
    fn eval_tokens(&self, e: &Eval) -> Vec<Inputs> {
        let [b, t] = self.shape;
        let t = self.held.as_ref().map_or(t, |h| h.0);
        let source = &self.sources.iter().find(|s| s.0 == e.on).unwrap().1;
        let rows = e.batches as usize * b;
        (0..e.batches as usize)
            .map(|j| {
                let spread = |n: usize| (0..b).map(move |r| (j * b + r) * n / rows);
                match source {
                    Source::Tokens(tokens) => {
                        let starts: Vec<usize> = spread(tokens.len() - t - 1).collect();
                        Inputs::text(batch(tokens, t, &starts))
                    }
                    Source::Lines(all) | Source::Chats(Chats { rows: all, .. }) => {
                        let unit = if all.paired { 2 } else { 1 };
                        let units = (j * b / unit..(j + 1) * b / unit)
                            .map(|u| u * (all.len() / unit) / (rows / unit));
                        let picked: Vec<usize> =
                            units.flat_map(|u| u * unit..(u + 1) * unit).collect();
                        Inputs::Tokens(all.batch(&picked, t), all.placed(&picked))
                    }
                    Source::Prompts(_) => unreachable!("GRPO evaluates with its reward"),
                    Source::Columns(_) => unreachable!("columns make no batch of tokens"),
                }
            })
            .collect()
    }

    /// Binds the inputs of `g`, the step or the forward graph, to `batch`.
    fn set_inputs<F: Float>(
        &self,
        g: &Graph,
        env: &mut Env<F>,
        batch: &Inputs,
    ) -> Result<(), String> {
        match batch {
            Inputs::Tokens(b, placed) => {
                let shape = vec![self.shape[0], b.idx.len() / self.shape[0]];
                set_batch(g, env, shape, b, &self.beside(&b.idx, placed)?)
            }
            Inputs::Columns(values) => (self.columns.iter().zip(values))
                .try_for_each(|((name, ty), v)| set(g, env, name, ty.shape.clone(), &v.to_f64())),
        }
    }

    /// The table that the model reads its n-gram embeddings from, or `None`
    /// for a model without them.
    fn grams(&self) -> Result<Option<&grams::Table>, String> {
        let Some(input) = self.fwd.inputs.iter().find(|i| i.name == grams::INPUT) else {
            return Ok(None);
        };
        let table = self.grams.get_or_init(|| {
            let base = self.base.as_ref().ok_or(
                "`batch.grams` reads a table in the model's file: write `model M from \"FILE\"` \
                 with that file",
            )?;
            let eos = self.eos.ok_or("internal error: n-grams without `eos`")?;
            grams::Table::open(base, input.ty.shape[2], eos)
        });
        table.as_ref().map(Some).map_err(Clone::clone)
    }

    /// What the model reads next to the tokens `idx` of a batch, whose rows
    /// have the pictures `placed`, or none if that is empty.
    fn beside(&self, idx: &[f64], placed: &[Vec<Placed>]) -> Result<Beside, String> {
        let rows = self.shape[0];
        let mut beside = Beside::default();
        if let Some(table) = self.grams()? {
            beside.grams = table.batch(idx, rows)?;
        }
        if let Some(mut shown) = Shown::of(&self.fwd) {
            for r in 0..rows {
                shown.set(placed.get(r).map_or(&[], Vec::as_slice))?;
                shown.fill(0, idx.len() / rows);
                beside.image.extend_from_slice(&shown.image);
                beside.at.extend_from_slice(&shown.at);
            }
        }
        Ok(beside)
    }

    /// As [`Trainer::beside`] for what a step reads.
    fn input_beside(&self, inputs: &Inputs) -> Result<Beside, String> {
        match inputs {
            Inputs::Tokens(b, placed) => self.beside(&b.idx, placed),
            Inputs::Columns(_) => Ok(Beside::default()),
        }
    }

    /// The forward graph's environment with the trained params of `env`.
    /// Root params have the same index in the forward and step graphs. A
    /// model that reads the step number or random numbers reads step 0 and
    /// the seed 0, as the C model does, until an evaluation sets them.
    fn forward_env<F: Float>(&self, env: &Env<F>) -> Env<F> {
        let n = self.fwd.params.len();
        let at_start =
            |s: &ScalarInfo| (s.name == self.t || s.name == dropout::SEED).then_some(F::ZERO);
        Env {
            params: env.params[..n].to_vec(),
            states: Vec::new(),
            inputs: vec![None; self.fwd.inputs.len()],
            scalars: self.fwd.scalars.iter().map(at_start).collect(),
        }
    }

    /// Whether source `k` holds the text or the tokens of `file`, the bytes of
    /// a data file.
    pub fn holds(&self, k: usize, file: &[u8]) -> bool {
        let Source::Tokens(tokens) = &self.sources[k].1 else {
            return false;
        };
        let Some(v) = &self.vocab else {
            return tokens.are_of(file);
        };
        std::str::from_utf8(file).is_ok_and(|text| {
            let text = text.strip_prefix(MARK).unwrap_or(text);
            v.encode(text).is_ok_and(|ids| *tokens == ids.into())
        })
    }

    /// The tokens of `path`, a text or a token file that no source of the
    /// program names, as the model reads them.
    pub fn read_held_out(&self, path: &Path) -> Result<Tokens, String> {
        let err = |e: String| format!("{}: {e}", path.display());
        let tokens: Tokens = if let Some(v) = &self.vocab {
            let text = read_text(path).map_err(|e| err(io_message(&e)))?;
            let ids = v.encode(&text).map_err(|c| {
                let line = text.split(c).next().unwrap().matches('\n').count() + 1;
                err(format!(
                    "line {line}: the model never saw {c:?} in the text it learned from, so it \
                     cannot read this text. Take it out of the text"
                ))
            })?;
            ids.into()
        } else if let Data::Tokens(tokens) = read_data(path, false)? {
            let bad = tokens.first_at_least(self.classes).map_err(err)?;
            if let Some(i) = bad {
                return Err(err(format!(
                    "token {} at position {i}, but the loss has {} classes",
                    tokens.get(i),
                    self.classes
                )));
            }
            tokens
        } else {
            return Err(err("the program reads .bin token files, give one".into()));
        };
        let context = self.shape[1];
        match tokens.len() < context + 2 {
            true => Err(err(format!(
                "{} characters or tokens, need at least {}. Give a longer text",
                tokens.len(),
                context + 2
            ))),
            false => Ok(tokens),
        }
    }

    /// Sets the tokenizer that turns the tokens of token files into text.
    /// It may have fewer tokens than the loss has classes, as Qwen2.5's
    /// 151,665 tokens are padded to 151,936 rows. Sampling never draws the
    /// classes past its tokens.
    pub fn set_tokenizer(&mut self, tk: Tokenizer) -> Result<(), String> {
        if self.vocab.is_some() {
            return Err("a tokenizer is for .bin token files, the data is text".into());
        }
        self.tokenizer = Some(tk);
        Ok(())
    }

    /// A conversation with the model, written as `template` writes it,
    /// that starts with the `system` message, or else the template's own.
    /// A reply takes at most `max` tokens, drawn at `temperature` from a
    /// generator seeded with `seed`. The model runs on `device`.
    pub fn dialog<'t>(
        &'t self,
        template: &'t Template,
        system: Option<String>,
        temperature: f64,
        seed: u64,
        max: usize,
        device: Device,
    ) -> Result<Dialog<'t>, String> {
        let tk = (self.tokenizer.as_ref())
            .ok_or("a chat needs the tokenizer.json of an instruct model")?;
        let context = self.context(device);
        Dialog::new(tk, template, system, context, temperature, seed, max)
    }

    /// An empty [`Context`] for generating with this model on `device`: it
    /// sees `T` tokens, reads the chunks of its prefill and draws from the classes
    /// that the vocabulary or the tokenizer has tokens for. It also reads with the
    /// short prefill, if the model has one.
    pub fn context(&self, device: Device) -> Context {
        let classes = self.draws().0;
        let t = self.shape[1];
        let chunk = self.kv.as_ref().map_or(t, |kv| kv.chunk);
        let mut context = Context::new(t, chunk, classes, device);
        if let Ok(kv) = &self.kv {
            if kv.short.is_some() {
                context = context.with_short(kv::SHORT, device);
            }
            if kv.recurrent {
                context = context.recurrent();
            }
            if kv.window {
                context = context.window();
            }
        }
        context
    }

    /// The tokenizer that turns the tokens of token files into text.
    pub fn tokenizer(&self) -> Option<&Tokenizer> {
        self.tokenizer.as_ref()
    }

    /// The number of classes that the model predicts, one for each token,
    /// without the padded classes of its logits.
    pub fn classes(&self) -> usize {
        self.classes
    }

    /// Whether the model's tokens can be turned into text.
    pub fn can_sample(&self) -> bool {
        self.vocab.is_some() || self.tokenizer.is_some()
    }

    /// The loss and the logits of the forward model on `batch` in the
    /// interpreter, with the params of `env`, the environment of the
    /// training step or of the forward graph. The logits are row-major
    /// `[B, T, classes]`, with the padded classes if the model has them.
    pub fn forward<F: Float>(&self, env: &Env<F>, batch: &Batch) -> Result<(f64, Vec<F>), String> {
        self.check_batch(batch, 1)?;
        let g = &self.fwd;
        let shape = self.shape.to_vec();
        let mut fenv = self.forward_env(env);
        set_batch(g, &mut fenv, shape, batch, &self.beside(&batch.idx, &[])?)?;
        let mut outs = eval_graph(g, &mut fenv).map_err(|e| e.0)?;
        let out = g.outputs.iter().position(|o| o.name == LOGITS).unwrap();
        Ok((
            outs[0].data[0].to_f64(),
            std::mem::take(&mut outs[out].data),
        ))
    }

    /// Generates text in the interpreter with the trained params of `env`,
    /// the environment of the training step or of the forward graph.
    pub fn sample<F: Float>(&self, env: &Env<F>, s: &Sampling) -> Result<String, String> {
        self.with_env(env, |logits, cache| self.decode(s, cache, logits))
    }

    /// Generates text in the interpreter for every `Sampling` of `s`, up
    /// to `rows` of them at once, each with its own KV cache (see
    /// [`Kv::rows`]). A row ends when its context is full. Fails for a
    /// model without a KV cache.
    pub fn sample_rows<F: Float>(
        &self,
        env: &Env<F>,
        s: &[Sampling],
        rows: usize,
    ) -> Result<Vec<String>, String> {
        self.texts(s, |s, each| self.sample_tokens(env, s, rows, each))
    }

    /// As [`Trainer::sample_rows`], with prompts of tokens: gives `each`
    /// the tokens that each row generated and why it ended, a group of
    /// `rows` rows at a time as soon as the group is done, in the order of
    /// `s`. An error from `each` stops sampling.
    pub fn sample_tokens<F: Float>(
        &self,
        env: &Env<F>,
        s: &[TokenSampling],
        rows: usize,
        mut each: impl FnMut(Vec<Sampled>) -> Result<(), String>,
    ) -> Result<(), String> {
        if self.in_turn() {
            return self.with_env(env, |logits, cache| {
                self.decode_in_turn(s, cache, logits, &mut each)
            });
        }
        self.with_rows_env(env, rows, |logits| {
            self.decode_rows(s, rows, &mut |f, _| logits(f).map(Next::Logits), &mut each)
        })
    }

    /// Runs `f` with a model of `rows` rows at once in the interpreter,
    /// each row with its own KV cache, with the params of `env`. Each
    /// call of the model gives the logits of every row, one row after
    /// another (see [`Feeds`]). Fails for a model without a KV cache.
    pub fn with_rows_env<F: Float, R>(
        &self,
        env: &Env<F>,
        rows: usize,
        f: impl FnOnce(&mut RowLogits) -> Result<R, String>,
    ) -> Result<R, String> {
        let kv = self.row_graphs(rows)?;
        let mut kenv = self.forward_env(env);
        // Rows add the input `last` to each graph that masks at `pos`.
        let inputs = (kv.short.iter().chain([&kv.step, &kv.prefill])).map(|g| g.inputs.len());
        kenv.inputs = vec![None; inputs.max().unwrap_or(0)];
        let zero = F::from_f64(0.0);
        kenv.states = (kv.step.states.iter())
            .map(|st| Tensor::full(st.ty.shape.clone(), zero))
            .collect();
        let mut run = |g: &Graph, idx: &[i32], from: &[i32], pos: &[i32]| {
            let f64s = |v: &[i32]| v.iter().map(|&x| x as f64).collect::<Vec<_>>();
            let width = idx.len() / rows;
            set(g, &mut kenv, "idx", vec![rows, 1, width], &f64s(idx))?;
            set(g, &mut kenv, "pos", vec![rows, 1], &f64s(pos))?;
            if g.lookup("from").is_some() {
                set(g, &mut kenv, "from", vec![rows, 1], &f64s(from))?;
            }
            if g.lookup(crate::rows::LAST).is_some() {
                let last = pos.iter().copied().max().unwrap_or(0);
                set(g, &mut kenv, crate::rows::LAST, vec![1], &[last as f64])?;
            }
            let outs = eval_graph(g, &mut kenv).map_err(|e| e.0)?;
            Ok::<_, String>(outs[0].data.iter().map(|v| v.to_f64()).collect())
        };
        let mut logits = |feeds: Feeds| match feeds {
            Feeds::Windows(w) => {
                let mut out = Vec::new();
                for r in row_chunks(kv.chunk, kv.recurrent, w) {
                    out = run(&kv.prefill, &r.idx, &r.from, &r.pos)?;
                }
                Ok(out)
            }
            Feeds::Next(n) => {
                let idx: Vec<i32> = n.iter().map(|x| x.0 as i32).collect();
                let pos: Vec<i32> = n.iter().map(|x| x.1 as i32).collect();
                run(&kv.step, &idx, &pos, &pos)
            }
            Feeds::Live(l) => {
                let last = l.iter().map(|x| x.2 as i32).max().unwrap_or(0);
                let (mut idx, mut pos) = (vec![0; rows], vec![last; rows]);
                for &(r, token, at) in l {
                    (idx[r], pos[r]) = (token as i32, at as i32);
                }
                let out = run(&kv.step, &idx, &pos, &pos)?;
                let width = out.len() / rows;
                let of = |&(r, ..): &(usize, u32, usize)| &out[r * width..][..width];
                Ok(l.iter().flat_map(of).copied().collect())
            }
        };
        f(&mut logits)
    }

    /// Whether the model samples one text after another, where others
    /// sample several in rows: it is [`Kv::recurrent`]. If its experts stay on
    /// the disk it samples in rows too, which share what they read.
    pub fn one_row(&self) -> bool {
        self.kv.as_ref().is_ok_and(|kv| kv.recurrent) && self.sampling_memory.is_none()
    }

    /// Whether [`Trainer::sample_tokens`] writes one text after another: the
    /// model is [`Trainer::one_row`] or has no KV cache.
    pub fn in_turn(&self) -> bool {
        self.kv.is_err() || self.one_row()
    }

    /// Whether the KV cache of the model can go back only a few tokens: it
    /// is [`Kv::window`].
    pub fn has_window(&self) -> bool {
        self.kv.as_ref().is_ok_and(|kv| kv.window)
    }

    /// Whether the model can run `rows` rows at once, each with its own KV
    /// cache, as [`Trainer::with_rows_env`] and
    /// [`Trainer::with_row_sampler`] run it.
    pub fn runs_rows(&self, rows: usize) -> bool {
        self.kv.as_ref().is_ok_and(|kv| !kv.recurrent) && self.row_graphs(rows).is_ok()
    }

    /// The graphs of [`Kv`] on `rows` rows at once.
    pub(crate) fn row_graphs(&self, rows: impl Into<Replies>) -> Result<Kv, String> {
        let rows = rows.into();
        if rows.rows() == 0 {
            return Err("sampling needs at least one row".into());
        }
        let kv = (self.kv.as_ref())
            .map_err(|e| format!("sampling several rows at once needs a KV cache: {e}"))?;
        self.on_rows(kv, rows)
    }

    /// [`Kv::rows`] of `kv`, the graphs of this model.
    fn on_rows(&self, kv: &Kv, rows: Replies) -> Result<Kv, String> {
        if self.one_row() {
            return Err(
                "this model cannot sample several rows at once: its recurrent state takes \
                        one row for now"
                    .into(),
            );
        }
        kv.rows(rows)
            .map_err(|e| format!("this model cannot sample several rows at once: {e}"))
    }

    /// The graphs of `rows` rows that read prompts of up to `longest` tokens
    /// each in one call. If the experts are on the disk, one call reads most of
    /// them however short the prompts are, and each reply reads its own prompt.
    pub(crate) fn prompt_graphs(
        &self,
        rows: impl Into<Replies>,
        longest: usize,
    ) -> Result<Kv, String> {
        let rows = rows.into();
        if self.sampling_memory.is_none() {
            return self.row_graphs(rows);
        }
        let logits = self.fwd.output(LOGITS).expect("it gives its logits");
        let chunk = longest.clamp(1, kv::prefill_chunk(self.shape[1]));
        let kv = deep_kv(&self.fwd, logits, chunk, DType::F32)?;
        self.on_rows(&kv, rows.rows().into())
    }

    /// Calls `f` with the logits that the interpreter gives with the params
    /// of `env`, as [`Trainer::sample`] takes them, and whether it keeps a
    /// KV cache.
    pub fn with_env<F: Float, R>(
        &self,
        env: &Env<F>,
        f: impl FnOnce(&mut Logits, bool) -> Result<R, String>,
    ) -> Result<R, String> {
        match &self.kv {
            Ok(kv) => self.with_kv(kv, env, f),
            Err(_) => self.with_full(env, f),
        }
    }

    /// As [`Trainer::with_env`], with the KV-cache graphs. Both graphs have
    /// the same params and states, so they share one environment.
    fn with_kv<F: Float, R>(
        &self,
        kv: &Kv,
        env: &Env<F>,
        f: impl FnOnce(&mut Logits, bool) -> Result<R, String>,
    ) -> Result<R, String> {
        let mut kenv = self.forward_env(env);
        kenv.inputs = vec![None; kv.step.inputs.len()];
        let zero = F::from_f64(0.0);
        kenv.states = kv
            .step
            .states
            .iter()
            .map(|st| Tensor::full(st.ty.shape.clone(), zero))
            .collect();
        let mut model = Cached {
            kv,
            env: kenv,
            recurrent: kv.recurrent.then_some(self.shape[1]),
            saved: Vec::new(),
            shown: Shown::of(&kv.step),
            grams: self.grams()?.map(grams::Reader::new),
        };
        f(&mut model, true)
    }

    /// As [`Trainer::with_env`], running the whole forward graph for every
    /// token.
    fn with_full<F: Float, R>(
        &self,
        env: &Env<F>,
        f: impl FnOnce(&mut Logits, bool) -> Result<R, String>,
    ) -> Result<R, String> {
        sample::stride(&self.fwd)?;
        let shape = self.shape.to_vec();
        let mut model = Full {
            t: self,
            env: self.forward_env(env),
            batch: Batch {
                idx: vec![0.0; shape[0] * shape[1]],
                tgt: vec![0.0; shape[0] * shape[1]],
                mask: None,
                adv: None,
            },
        };
        f(&mut model, false)
    }
}

/// The whole forward graph of a [`Trainer`] in the interpreter.
struct Full<'a, F> {
    t: &'a Trainer,
    env: Env<F>,
    batch: Batch,
}

impl<F: Float> Full<'_, F> {
    /// The outputs of the forward graph on the tokens `ctx` from position 0.
    fn run(&mut self, ctx: &[u32]) -> Result<Vec<Tensor<F>>, String> {
        for (d, &k) in self.batch.idx.iter_mut().zip(ctx) {
            *d = k as f64;
        }
        let (g, shape) = (&self.t.fwd, self.t.shape.to_vec());
        let beside = self.t.beside(&self.batch.idx, &[])?;
        set_batch(g, &mut self.env, shape, &self.batch, &beside)?;
        eval_graph(g, &mut self.env).map_err(|e| e.0)
    }
}

impl<F: Float> Predict for Full<'_, F> {
    fn logits(&mut self, feed: Feed) -> Result<Vec<f64>, String> {
        let Feed::Window(ctx, _) = feed else {
            unreachable!("the forward graph keeps no cache")
        };
        let stride = sample::stride(&self.t.fwd)?;
        let out = self.t.fwd.outputs.iter().position(|o| o.name == LOGITS);
        let outs = self.run(ctx)?;
        let out = &outs[out.unwrap()];
        let width = *out.shape.last().unwrap();
        let row = &out.data[(ctx.len() - 1) * stride * width..][..width];
        Ok(row.iter().map(|v| v.to_f64()).collect())
    }

    fn window(&mut self, tokens: &[u32]) -> Result<blocks::Rows, String> {
        let outs = self.run(tokens)?;
        let rows = |name: &str| {
            let g = &self.t.fwd;
            let o = g.outputs.iter().position(|o| o.name == name).unwrap();
            let stride = places::stride(g, g.outputs[o].node, self.t.shape).unwrap();
            let width = *outs[o].shape.last().unwrap();
            let data: Vec<f64> = outs[o].data.iter().map(|v| v.to_f64()).collect();
            (blocks::rows(&data, width, stride, self.t.shape[1]), width)
        };
        let (next, width) = rows(LOGITS);
        Ok(blocks::Rows {
            next,
            guesses: rows(DRAFTS).0,
            width,
        })
    }
}

/// The graphs of [`Kv`] in the interpreter. They share the params and the
/// states of one environment.
struct Cached<'a, F> {
    kv: &'a Kv,
    env: Env<F>,
    /// The context of a [`Kv::recurrent`] model.
    recurrent: Option<usize>,
    /// The states that [`Predict::save`] copied, by slot, each with its
    /// number.
    saved: Vec<Vec<(usize, Tensor<F>)>>,
    /// The pictures among the tokens, if the model reads any.
    shown: Option<Shown>,
    /// The n-grams of the tokens, if the model reads them.
    grams: Option<grams::Reader<'a>>,
}

impl<F: Float> Cached<'_, F> {
    /// The logits after the token at `pos`, with `g` reading the tokens
    /// `idx` from position `from`.
    fn run(&mut self, g: &Graph, idx: &[f64], pos: usize, from: usize) -> Result<Vec<f64>, String> {
        let env = &mut self.env;
        env.inputs = vec![None; g.inputs.len()];
        set(g, env, "idx", vec![1, idx.len()], idx)?;
        set(g, env, "pos", vec![1], &[pos as f64])?;
        if g.lookup("from").is_some() {
            set(g, env, "from", vec![1], &[from as f64])?;
        }
        if let Some(shown) = &mut self.shown {
            shown.fill(from, idx.len());
            for (name, values) in pictures::INPUTS.into_iter().zip([&shown.image, &shown.at]) {
                if let Some(i) = g.inputs.iter().find(|i| i.name == name) {
                    let values: Vec<f64> = values.iter().map(|&x| x.into()).collect();
                    set(g, env, name, i.ty.shape.clone(), &values)?;
                }
            }
        }
        if let Some(grams) = &mut self.grams {
            grams.fill(from, idx.len())?;
            set_channels(g, env, grams::INPUT, &[1, idx.len()], &grams.values)?;
        }
        let outs = eval_graph(g, env).map_err(|e| e.0)?;
        Ok(outs[0].data.iter().map(|v| v.to_f64()).collect())
    }
}

impl<F: Float> Predict for Cached<'_, F> {
    fn logits(&mut self, feed: Feed) -> Result<Vec<f64>, String> {
        let kv = self.kv;
        match feed {
            Feed::Window(ctx, from) => {
                if let Some(grams) = &mut self.grams {
                    grams.window(ctx, from);
                }
                let mut row = Vec::new();
                let short = kv.short.as_ref().map(|_| kv::SHORT);
                for (width, start, pos) in
                    Kv::reads(kv.chunk, short, self.recurrent, from, ctx.len())
                {
                    let mut idx = vec![0.0; width];
                    for (d, &k) in idx.iter_mut().zip(&ctx[start..]) {
                        *d = k as f64;
                    }
                    let g = match &kv.short {
                        _ if width == 1 => &kv.step,
                        Some(g) if width < kv.chunk => g,
                        _ => &kv.prefill,
                    };
                    row = self.run(g, &idx, pos, start)?;
                }
                Ok(row)
            }
            Feed::Next(k, pos) => {
                if let Some(grams) = &mut self.grams {
                    grams.next(k, pos);
                }
                self.run(&kv.step, &[k as f64], pos, pos)
            }
        }
    }

    fn save(&mut self, slot: usize) -> Result<bool, String> {
        let states = self.kv.step.states.iter().zip(&self.env.states);
        let copy: Vec<_> = (states.enumerate())
            .filter(|(_, (s, _))| kv::saved(&s.name))
            .map(|(i, (_, t))| (i, t.clone()))
            .collect();
        if copy.is_empty() {
            return Ok(false);
        }
        if self.saved.len() <= slot {
            self.saved.resize_with(slot + 1, Vec::new);
        }
        self.saved[slot] = copy;
        if let Some(grams) = &mut self.grams {
            grams.save(slot);
        }
        Ok(true)
    }

    fn keep_saves(&mut self, slots: &[usize]) {
        sample::free_others(&mut self.saved, slots);
        if let Some(grams) = &mut self.grams {
            grams.keep_saves(slots);
        }
    }

    fn restore(&mut self, slot: usize) -> Result<(), String> {
        for (i, t) in &self.saved[slot] {
            self.env.states[*i] = t.clone();
        }
        if let Some(grams) = &mut self.grams {
            grams.restore(slot);
        }
        Ok(())
    }

    fn show(&mut self, placed: &[Placed]) -> Result<(), String> {
        pictures::show(&mut self.shown, placed)
    }
}

/// The name of the forward graph's logits output.
const LOGITS: &str = "logits";
/// The output of the forward graph with the logits of the guessed blocks of a
/// program with a `draft` clause.
const DRAFTS: &str = "drafts";

/// Where a run is in its training data.
#[derive(Clone)]
struct Batches {
    /// Draws the windows of a source of tokens.
    rng: Rng,
    /// Seeds the order of each pass over lines or conversations.
    seed: u64,
    /// The number of batches drawn so far.
    drawn: u64,
    /// The rows of the batches of the current pass (see [`Trainer::pass`]).
    order: Vec<usize>,
}

/// The error `e` of a batch of the rows `rows` of the columns `name`.
fn rows_of(rows: &[usize], name: &str, e: &str) -> String {
    let (first, rest) = rows.split_at(rows.len().min(64));
    let more = match rest.len() {
        0 => String::new(),
        n => format!(" and {n} more"),
    };
    let advice = match e.contains("out of range") {
        true => {
            ". A number that picks a row of a table or a class has to be at least 0 and less than \
             their number"
        }
        false => "",
    };
    format!("the rows {first:?}{more} of `{name}`, counted from 0: {e}{advice}")
}

/// What one run of the step or of the forward graph reads.
enum Inputs {
    /// A batch and the pictures of each of its rows, or nothing if it has
    /// none.
    Tokens(Batch, Vec<Vec<Placed>>),
    /// The values of [`Trainer::columns`], in order.
    Columns(Vec<encoder::Values>),
}

impl Inputs {
    /// A batch without pictures.
    fn text(batch: Batch) -> Inputs {
        Inputs::Tokens(batch, Vec::new())
    }
}

/// What a model reads next to the tokens of a batch, each empty for a model
/// that does not read it.
#[derive(Default)]
struct Beside {
    /// The n-gram embeddings.
    grams: Vec<f32>,
    /// The [`pictures::INPUTS`].
    image: Vec<f32>,
    at: Vec<f32>,
}

/// What reads and writes with a model of several rows.
type OnRows<'a> = dyn FnMut((usize, Widths), &mut RowLogits) -> Result<(), String> + 'a;

/// Runs training steps and evaluations for [`Trainer::train`].
trait Engine {
    /// Runs the step graph on `batch`, batch `j` (1-based) of optimizer
    /// step `k` (1-based), and returns its loss. The step reads `micro` as
    /// [`MICRO`]: 1 for the first batch, `accumulate` for the last one and a
    /// number between them for the others.
    fn step(&mut self, k: u64, j: usize, micro: f64, batch: &Inputs) -> Result<f64, String>;
    /// The mean forward loss over `batches` with the current params after
    /// step `k`. A loss that reads the step number or random numbers reads
    /// those of step `k`.
    fn eval(&mut self, k: u64, batches: &[Inputs]) -> Result<f64, String>;
    /// Text generated with the current params.
    fn sample(&mut self, s: &Sampling) -> Result<String, String>;
    /// Tokens generated with the current params for each of `s`, given to
    /// `each` a group of rows at a time, as [`Trainer::sample_tokens`]
    /// gives them.
    fn sample_rows(&mut self, s: &[TokenSampling], each: &mut Each) -> Result<(), String>;
    /// Runs `f` with a model of several rows on the current params, how many
    /// rows it has and what its prefills read at once.
    fn with_rows(&mut self, f: &mut OnRows) -> Result<(), String>;
    /// The devices that the engine trains on at once.
    fn devices(&self) -> usize {
        1
    }
    /// Runs optimizer step `k` on its `batches` on all devices at once and
    /// returns its loss, for an engine with more than one device. An error
    /// comes with the number of its batch, from 1, or 0 if it has none.
    fn step_all(&mut self, _k: u64, _batches: &[Inputs]) -> Result<f64, (usize, String)> {
        Err((0, "internal error: the engine trains on one device".into()))
    }
    /// Whether a param that trains is NaN or infinite.
    fn is_broken(&mut self) -> bool;
    /// Writes what `saves` says of the run after `step` steps to `path`.
    fn write(&mut self, saves: &Saves, path: &Path, step: u64) -> Result<(), String>;
}

/// A training run in the interpreter that advances one step at a time.
/// It draws the same batches and evaluates at the same steps as
/// [`Trainer::run`] with the same seed.
pub struct Session<F> {
    pub trainer: Trainer,
    /// The params and optimizer state.
    pub env: Env<F>,
    batches: Batches,
    seed: u64,
    /// The number of steps done.
    done: u64,
}

impl<F: Float> Session<F> {
    /// Starts a run with params initialized with `seed`, which also seeds
    /// the batches.
    pub fn new(trainer: Trainer, seed: u64) -> Result<Session<F>, String> {
        trainer.need_data()?;
        if trainer.grpo.is_some() {
            return Err("a session trains on batches of data, not with a `reward` clause".into());
        }
        let mut env = Env::<F>::try_new(&trainer.step, seed).map_err(|e| e.0)?;
        trainer.set_values(&mut env, seed)?;
        let batches = trainer.batches(seed, 0);
        Ok(Session {
            trainer,
            env,
            batches,
            seed,
            done: 0,
        })
    }

    /// The number of steps done.
    pub fn steps(&self) -> u64 {
        self.done
    }

    /// Runs the next step and the evaluation if the `eval` clause asks
    /// for one at that step.
    pub fn step(&mut self) -> Result<Log, String> {
        let t = &self.trainer;
        let k = self.done + 1;
        let mut engine = Interp {
            t,
            env: &mut self.env,
            seed: self.seed,
        };
        let mut tokens = 0;
        let loss = t.step_on(t.accumulate, |j, micro| {
            let batch = t.next_batch(&mut self.batches);
            tokens += t.read_by(&batch);
            engine.step(k, j, micro, &batch)
        })?;
        let (val, _) = t.evaluate(&mut engine, k, None)?;
        self.done = k;
        Ok(Log {
            step: k,
            loss,
            tokens,
            val,
            sample: None,
            grpo: None,
        })
    }

    /// Generates text with the current params.
    pub fn sample(&self, s: &Sampling) -> Result<String, String> {
        self.trainer.sample(&self.env, s)
    }
}

struct Interp<'a, F> {
    t: &'a Trainer,
    env: &'a mut Env<F>,
    /// The seed of the run.
    seed: u64,
}

impl<F: Float> Engine for Interp<'_, F> {
    fn is_broken(&mut self) -> bool {
        self.t.is_broken(self.env)
    }

    fn write(&mut self, saves: &Saves, path: &Path, step: u64) -> Result<(), String> {
        self.t.save_env(self.env.clone(), saves, path, step)
    }

    fn step(&mut self, k: u64, j: usize, micro: f64, batch: &Inputs) -> Result<f64, String> {
        let env = &mut *self.env;
        let g = self.t.bind(env, self.seed, k, (j, micro), batch)?;
        let outs = eval_graph(g, env).map_err(|e| e.0)?;
        Ok(outs[self.t.loss].data[0].to_f64())
    }

    fn eval(&mut self, k: u64, batches: &[Inputs]) -> Result<f64, String> {
        let g = self.t.evaluates();
        let mut fenv = self.t.forward_env(self.env);
        set_scalar(g, &mut fenv, &self.t.t, k as f64)?;
        set_scalar(
            g,
            &mut fenv,
            dropout::SEED,
            dropout::run_seed(self.seed).into(),
        )?;
        let mut sum = 0.0;
        for batch in batches {
            self.t.set_inputs(g, &mut fenv, batch)?;
            let outs = eval_graph(g, &mut fenv).map_err(|e| e.0)?;
            sum += outs[0].data[0].to_f64();
        }
        Ok(sum / batches.len() as f64)
    }

    fn sample(&mut self, s: &Sampling) -> Result<String, String> {
        self.t.sample(self.env, s)
    }

    fn sample_rows(&mut self, s: &[TokenSampling], each: &mut Each) -> Result<(), String> {
        self.t.sample_tokens(self.env, s, s.len().max(1), each)
    }

    fn with_rows(&mut self, f: &mut OnRows) -> Result<(), String> {
        let rows = self.t.rows_at_once().rows();
        let widths = Widths {
            short: None,
            chunk: self.t.kv.as_ref().map_or(1, |kv| kv.chunk),
        };
        (self.t).with_rows_env(self.env, rows, |logits| f((rows, widths), logits))
    }
}

/// Binds a runtime scalar of the step. An optimizer whose step does not read
/// a scalar, such as plain SGD and the step number, leaves it out of the
/// graph, and then there is nothing to bind.
fn set_scalar<F: Float>(g: &Graph, env: &mut Env<F>, name: &str, v: f64) -> Result<(), String> {
    if g.scalars.iter().any(|s| s.name == name) {
        set(g, env, name, vec![], &[v])?;
    }
    Ok(())
}

/// Binds the inputs of `batch`: its tokens, its targets and, if the
/// graph reads them, its mask, its weights, the positions whose loss
/// counts and what is `beside` the tokens.
fn set_batch<F: Float>(
    g: &Graph,
    env: &mut Env<F>,
    shape: Vec<usize>,
    batch: &Batch,
    beside: &Beside,
) -> Result<(), String> {
    set(g, env, "idx", shape.clone(), &batch.idx)?;
    let [image, at] = pictures::INPUTS;
    for (name, values) in [
        (grams::INPUT, &beside.grams),
        (image, &beside.image),
        (at, &beside.at),
    ] {
        if !values.is_empty() && g.inputs.iter().any(|i| i.name == name) {
            set_channels(g, env, name, &shape, values)?;
        }
    }
    if g.inputs.iter().any(|i| i.name == MASK) {
        set(g, env, MASK, shape.clone(), &batch.mask())?;
    }
    let counted = replies::of_batch(g, batch)?;
    if !counted.is_empty() {
        // The environment may be that of a step without the input.
        env.inputs
            .resize(env.inputs.len().max(g.inputs.len()), None);
        let at: Vec<f64> = counted.iter().map(|&i| i as f64).collect();
        set(g, env, replies::COUNTED, vec![at.len()], &at)?;
    }
    if g.inputs.iter().any(|i| i.name == ADV) {
        set(g, env, ADV, shape.clone(), &batch.adv())?;
    }
    if g.inputs.iter().any(|i| i.name == REWARD) {
        set(g, env, REWARD, shape.clone(), &batch.reward())?;
    }
    set(g, env, "tgt", shape, &batch.tgt)
}

/// Binds the input `name`, which has `values` for each token of `shape`.
fn set_channels<F: Float>(
    g: &Graph,
    env: &mut Env<F>,
    name: &str,
    shape: &[usize],
    values: &[f32],
) -> Result<(), String> {
    let channels = values.len() / shape.iter().product::<usize>();
    let values: Vec<f64> = values.iter().map(|&x| x.into()).collect();
    set(g, env, name, [shape, &[channels]].concat(), &values)
}

/// The name of the input that `batch.mask` reads.
const MASK: &str = "mask";

/// The name of the input that `batch.adv` reads.
const ADV: &str = "adv";

/// The name of the input that `batch.reward` reads.
const REWARD: &str = "reward";

fn set<F: Float>(
    g: &Graph,
    env: &mut Env<F>,
    name: &str,
    shape: Vec<usize>,
    vals: &[f64],
) -> Result<(), String> {
    env.set_f64(g, name, shape, vals).map_err(|e| e.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn text_for_a_terminal_has_no_control_characters() {
        let plain = "caf\u{e9} \u{1f600}\n\tx";
        assert_eq!(printable(plain), plain);
        assert_eq!(
            printable("a\u{1b}[1mb\u{7}\u{9b}c\r\n"),
            "a\\u{1b}[1mb\\u{7}\\u{9b}c\n"
        );
    }

    /// A model would learn the zero bytes between the letters as text.
    #[test]
    fn finds_utf_16_without_a_mark() {
        let le = |s: &str| {
            s.encode_utf16()
                .flat_map(u16::to_le_bytes)
                .collect::<Vec<_>>()
        };
        let be = |s: &str| {
            s.encode_utf16()
                .flat_map(u16::to_be_bytes)
                .collect::<Vec<_>>()
        };
        for s in [
            "text,label\n",
            "\u{43f}\u{440}\u{438} \u{432}\u{441}\u{435}\u{43c}\r\n",
            "Kia ora from \u{100}otearoa\n",
        ] {
            assert_eq!(utf16(&le(s)), Some("UTF-16LE"), "{s}");
            assert_eq!(utf16(&be(s)), Some("UTF-16BE"), "{s}");
            assert_eq!(utf16(&le(&format!("\u{feff}{s}"))), Some("UTF-16"), "{s}");
            assert_eq!(utf16(s.as_bytes()), None, "{s}");
        }
        // One zero byte in a text is a character of it.
        let one = "a text with a \0 in it that goes on for a while";
        assert_eq!((utf16(one.as_bytes()), utf16(b"")), (None, None));
        let path = std::env::temp_dir().join(format!("frugl-utf16-{}.txt", std::process::id()));
        // The second one is no UTF-8.
        for s in ["a text\n", "caf\u{e9} is open\n"] {
            std::fs::write(&path, le(s)).unwrap();
            let want = "this is text in UTF-16. Change it with `iconv -f UTF-16LE -t UTF-8`";
            assert_eq!(io_message(&read_text(&path).unwrap_err()), want, "{s}");
        }
        std::fs::write(&path, b"caf\xe9").unwrap();
        let e = io_message(&read_text(&path).unwrap_err());
        assert!(e.starts_with("this is not UTF-8 text."), "{e}");
        std::fs::write(&path, one).unwrap();
        assert_eq!(read_text(&path).unwrap(), one);
        std::fs::remove_file(&path).unwrap();
    }
    use std::io::Write;

    /// The rows that fill the last batch of a pass are not those left over
    /// for it, unless the file has too few rows for one batch.
    #[test]
    fn no_row_comes_twice_in_a_batch() {
        let src = include_str!("../../../examples/questions/questions.frugl");
        let m = frugl_front::compile(src).unwrap(); // Batches of 8 rows.
        for n in [3, 8, 11, 20] {
            // Row 1 has the most characters, so it is left over in each pass.
            let text = |i: usize| format!("{} > b\n", "a".repeat(if i == 1 { 40 } else { 2 }));
            let text: String = (0..n).map(text).collect();
            let mut t = Trainer::from_texts(&m, &[&text]).unwrap();
            let Source::Lines(rows) = &t.sources[0].1 else {
                panic!("questions.frugl trains on lines")
            };
            let rows = rows.clone();
            for groups in [vec![], vec![8, 64]] {
                t.groups = groups;
                for pass in 0..200 {
                    let order = t.pass(n, 1, |r| rows.end(r), 3, pass);
                    let mut all = order.clone();
                    all.sort_unstable();
                    all.dedup();
                    assert!(all.into_iter().eq(0..n));
                    for batch in order.chunks(8) {
                        let mut once = batch.to_vec();
                        once.sort_unstable();
                        once.dedup();
                        assert_eq!(once.len(), n.min(8), "{n} rows, pass {pass}: {batch:?}");
                    }
                }
            }
        }
    }

    /// The other name of a file keeps what it holds.
    #[test]
    fn a_created_file_has_one_name() {
        let dir = std::env::temp_dir().join(format!("frugl-names-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let (path, other) = (dir.join("a.c"), dir.join("other"));
        std::fs::write(&other, "other").unwrap();
        std::fs::hard_link(&other, &path).unwrap();
        create(&path).unwrap().write_all(b"new").unwrap();
        assert_eq!(std::fs::read(&other).unwrap(), b"other");
        create(&path).unwrap().write_all(b"b").unwrap();
        assert_eq!(std::fs::read(&path).unwrap(), b"b");
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// A write to a link goes to the file that the link names, also through
    /// a second link or if the file is not there yet. A link stays a link
    /// and a failed write leaves the file.
    #[cfg(unix)]
    #[test]
    fn a_write_follows_links() {
        use std::os::unix::fs::symlink;
        let dir = std::env::temp_dir().join(format!("frugl-links-{}", std::process::id()));
        std::fs::create_dir_all(dir.join("disk")).unwrap();
        std::fs::create_dir_all(dir.join("links")).unwrap();
        let file = dir.join("disk/run.ck");
        std::fs::write(&file, "old").unwrap();
        symlink("../disk/run.ck", dir.join("links/a.ck")).unwrap();
        symlink("links/a.ck", dir.join("b.ck")).unwrap();
        symlink(dir.join("disk/new.ck"), dir.join("c.ck")).unwrap();
        symlink("d.ck", dir.join("d.ck")).unwrap();
        let save = |name: &str, text: &str| {
            write_file(&dir.join(name), |f| {
                f.write_all(text.as_bytes()).map_err(|e| e.to_string())
            })
        };
        let failed = write_file(&dir.join("b.ck"), |f| {
            f.write_all(&[7; 100_000]).unwrap();
            Err("failed".into())
        });
        assert_eq!(failed, Err("failed".into()));
        assert_eq!(std::fs::read(&file).unwrap(), b"old");
        save("b.ck", "through two").unwrap();
        assert_eq!(std::fs::read(&file).unwrap(), b"through two");
        save("c.ck", "first").unwrap();
        assert_eq!(std::fs::read(dir.join("disk/new.ck")).unwrap(), b"first");
        assert!(save("d.ck", "loop").unwrap_err().contains("too many"));
        // What is not a file, such as /dev/null, is never replaced by one.
        let _socket = std::os::unix::net::UnixListener::bind(dir.join("s")).unwrap();
        symlink("s", dir.join("f.ck")).unwrap();
        save("f.ck", "gone").unwrap_err();
        assert!(!dir.join("s").metadata().unwrap().is_file());
        for link in ["links/a.ck", "b.ck", "c.ck", "d.ck"] {
            assert!(dir.join(link).is_symlink(), "{link}");
        }
        assert_eq!(std::fs::read_dir(dir.join("disk")).unwrap().count(), 2);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// A link that has the name of the temporary file goes. If that cannot go
    /// the write takes another name.
    #[cfg(unix)]
    #[test]
    fn a_temporary_file_is_new() {
        let dir = std::env::temp_dir().join(format!("frugl-new-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let (path, other) = (dir.join("a.ck"), dir.join("other"));
        std::fs::write(&other, "other").unwrap();
        let id = std::process::id();
        let link = |to, name| std::os::unix::fs::symlink(to, dir.join(name)).unwrap();
        link("other", format!("a.ck.tmp-{id}"));
        link("other", format!("b.ck.try-{id}"));
        std::fs::create_dir(dir.join(format!("a.ck.try-{id}"))).unwrap();
        link("new", format!("a.ck.try-{}", id + 1));
        write_file(&path, |f| f.write_all(b"model").map_err(|e| e.to_string())).unwrap();
        check_save(&dir.join("b.ck")).unwrap();
        std::fs::remove_file(&path).unwrap();
        check_save(&path).unwrap();
        assert_eq!(std::fs::read(&other).unwrap(), b"other");
        assert!(!dir.join("new").exists());
        // The other file, the folder and the link after it.
        assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 3);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// A write that fails partway leaves the old file and no temporary
    /// file. One that succeeds replaces the old file.
    #[test]
    fn failed_writes_keep_the_old_file() {
        let dir = std::env::temp_dir().join(format!("frugl-write-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("run.ck");
        std::fs::write(&path, "old").unwrap();
        let e = write_file(&path, |f| {
            f.write_all(&[7; 100_000]).unwrap();
            Err("failed".into())
        });
        assert_eq!(e, Err("failed".into()));
        let names = |dir: &Path| -> Vec<_> {
            (std::fs::read_dir(dir).unwrap())
                .map(|e| e.unwrap().file_name())
                .collect()
        };
        assert_eq!(names(&dir), ["run.ck"]);
        assert_eq!(std::fs::read(&path).unwrap(), b"old");
        write_file(&path, |f| f.write_all(b"new").map_err(|e| e.to_string())).unwrap();
        assert_eq!(names(&dir), ["run.ck"]);
        assert_eq!(std::fs::read(&path).unwrap(), b"new");
        // A new file, which is not flushed, is written all the same.
        let other = dir.join("other.ck");
        write_file(&other, |f| f.write_all(b"first").map_err(|e| e.to_string())).unwrap();
        let mut all = names(&dir);
        all.sort();
        assert_eq!(all, ["other.ck", "run.ck"]);
        assert_eq!(std::fs::read(&other).unwrap(), b"first");
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
