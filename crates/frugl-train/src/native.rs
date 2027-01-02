//! Training with the generated C step.
//!
//! [`Trainer::build_c`] schedules the training step and the forward graph,
//! plans their memory, emits both as C and compiles them into one shared
//! library with the system `cc`, which is then loaded. [`Trainer::build_metal`]
//! does the same with the step's kernels on the GPU of a Mac, and
//! [`Trainer::build_native`] with [`Device::Cuda`] on an NVIDIA GPU, where
//! `nvcc`, or NVRTC and `cc`, compile the library. With a cache
//! directory the library is kept there and reused while the source and the
//! flags stay the same. [`Trainer::run_c`] runs the same training loop as
//! the interpreter on it: the same windows, step numbers and evaluations for
//! a given seed. The forward model, and the prefill and step models of
//! [`Kv`] if the forward graph has them, keep their params where the step
//! keeps its params, and the rest of their memory after the step's params
//! and optimizer state. So evaluation and sampling run in the step's arena,
//! on the trained params, without a copy of them. Their other memory takes
//! the step's transient memory, which holds nothing between steps.
//! [`Trainer::build_with_rows`] adds models that sample several rows at once
//! there, and [`Trainer::plan_run`] plans their memory.
//! [`Trainer::build_sampler`] compiles the models that sample on their own,
//! for sampling from a checkpoint with no training step. Their arena holds
//! the params, the KV cache and their transient memory, and no optimizer
//! state. With [`COptions::own_kernels`] the same programs run on
//! `frugl_kernels` in place of a compiled library.

use crate::checkpoint::{
    PIECE, Params, Part, Piece, PieceOut, ReadRange, Resume, Source, Start, Store, write_parts,
};
use crate::encoder::Values;
use crate::grams;
use crate::kernels::{NVCC_VARS, Pieces};
use crate::kv::{CLASSES, Cache, DRAW as DRAWN, PICKED, SORTED as SORTS, UNIFORM};
use crate::learned::{Base, Learned};
use crate::nvrtc::Nvrtc;
use crate::own;
use crate::parts::{self, Named, is_carried, is_own, logged};
use crate::pictures::{self, INPUTS, Placed, Shown};
use crate::profile::{Clock, Spent, WatchFn};
use crate::rows::Replies;
use crate::safetensors::{bf16_to_f32, f16_to_f32};
use crate::sample::shared;
use crate::sample::{
    Each, NOT_NUMBERS, Next, SamplePlan, Weights, host_steps, plan_extra, plan_models, stored,
};
use crate::save::{all_finite, trained};
use crate::weights::{self, Kept, OnDisk, Written};
use crate::{
    Batch, Beside, Draw, Engine, Feed, Feeds, Inputs, Kv, LOGITS, Logits, OnRows, OnTheDisk,
    Predict, Rng, RowLogits, Run, RunOptions, Sampled, Sampling, Saves, TokenSampling, Trainer,
    replies, row_chunks, sys, vulkan,
};
use frugl_autodiff::MICRO;
use frugl_codegen_c::{
    CC, GEMM_EXTERN_FLAG, GEMM_FILE, GemmLib, Options, emit_library, emit_on_threads,
};
use frugl_codegen_cuda::{F16_PRODUCTS, Widen};
use frugl_codegen_metal::GemmKernel;
use frugl_interp::{Env, Tensor, dequantize, persistents, quantize_into, to_bf16, to_f16};
use frugl_ir::{CROSS, DType, Graph, Init, ParamSource, Persistent, SCALE, dropout};
use frugl_kernels::Step;
use frugl_plan::{Plan, Waiting, cache_tables, prepare};
use frugl_sched::{
    ALIGN, Arena as Region, BufKind, BufferId, DISK_ALIGN, KernelProgram, Layout, SchedError,
    Target,
};
use std::borrow::Cow;
use std::cell::{Cell, OnceCell, RefCell};
use std::convert::Infallible;
use std::ffi::{CStr, CString, c_char, c_int, c_void};
use std::marker::PhantomData;
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::rc::Rc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

mod bound;
mod cards;
mod experts;
mod pair;

pub use bound::{Bound, build_bound};
pub(crate) use cards::Split;
pub use cards::layers_on;
use cards::{Second, Wire};
pub(crate) use experts::disk_speed;
use experts::{Experts, Table};
use frugl_kernels::Keep;
pub use pair::{Link, Pair, VERSION as PAIR_VERSION};

/// How to compile the generated C.
#[derive(Clone, PartialEq, Debug, Default)]
pub struct COptions {
    /// Run the kernels of a CPU step in frugl itself, for a computer without
    /// a C compiler. With `portable_gemm`, or if there is no library for the
    /// matrix products, the results are those of the C with `portable_gemm`.
    pub own_kernels: bool,
    /// Use the portable GEMM instead of the one [`GemmLib::from_env`] picks:
    /// Accelerate on macOS, a CBLAS library such as OpenBLAS elsewhere if
    /// there is one. Own kernels load Accelerate or OpenBLAS themselves. With it the losses match the f32 interpreter exactly.
    /// Metal steps then also run the GPU's reference GEMM, which adds
    /// products in the same order, instead of the tiled one.
    pub portable_gemm: bool,
    /// The kernel that runs the GEMMs of Metal steps, unless
    /// `portable_gemm` asks for the reference one.
    pub gpu_gemm: GemmKernel,
    /// A directory to keep compiled steps in. A step whose C source and
    /// compiler flags match a kept one is loaded without compiling. On Unix
    /// only this user can open a directory that frugl creates for this.
    pub cache: Option<PathBuf>,
    /// Time each kernel of the training steps, on [`Device::Cpu`]. The run
    /// then has the times in [`NativeRun::spent`].
    pub profile: bool,
}

/// The least bytes of C in each part of the kernels of a large model. The
/// parts compile at the same time (see [`Options::split`]).
const SPLIT_BYTES: usize = 512 << 10;

/// As [`SPLIT_BYTES`] for a step that `cc` compiles for the CPU. `cc`
/// starts in a few milliseconds, so small parts cost little and even a
/// small step keeps every core busy. Only the CPU step was measured with
/// small parts, so the other devices keep theirs.
const CPU_SPLIT_BYTES: usize = 64 << 10;

/// As [`CPU_SPLIT_BYTES`] on Linux. Kernels with the same loops share one
/// function, so even a large step has little C in functions. With parts
/// this small every core has work. Steps were measured with them on Linux
/// only, with OpenBLAS and with the portable GEMM, so other systems keep
/// theirs.
const LINUX_CPU_SPLIT_BYTES: usize = 16 << 10;

/// The most `cc` or `nvcc` that compile a step at once, unless
/// `$FRUGL_JOBS` says.
const MAX_JOBS: usize = 6;

/// The random values that [`Model::draw`] holds at once.
const DRAWN_AT_ONCE: usize = 1 << 22;

/// The most compiled libraries a cache directory keeps, up to two for a
/// program: its step and the models that write text, and the most steps of
/// checks. Keeping another removes the ones used least recently.
const CACHE_KEEP: usize = 64;

/// The environment variable that names the user's home directory.
pub const HOME: &str = if cfg!(windows) { "USERPROFILE" } else { "HOME" };

/// The default cache directory: `$XDG_CACHE_HOME/frugl`, or
/// `.cache/frugl` in the home directory.
pub fn default_cache() -> Option<PathBuf> {
    let base = match std::env::var_os("XDG_CACHE_HOME") {
        Some(d) if !d.is_empty() => PathBuf::from(d),
        _ => PathBuf::from(std::env::var_os(HOME)?).join(".cache"),
    };
    Some(base.join("frugl"))
}

/// Checks that this machine can run the steps of [`Trainer::build_metal`]:
/// it must run macOS and have a Metal GPU.
pub fn check_metal() -> Result<(), String> {
    metal_device().map(|_| ())
}

/// The bytes of the largest buffer of this Mac's GPU. A step of
/// [`Device::Metal`] shares its whole arena with the GPU as one buffer, so
/// a larger arena does not run, though the computer may have the memory.
pub fn metal_max_buffer() -> Result<u64, String> {
    let (h, dev) = metal_device()?;
    let sym = |name: &CStr| {
        // SAFETY: `metal_device` opened the framework and nothing closes it.
        unsafe { sys::symbol(h, name) }.map_err(|e| format!("no {}: {e}", name.to_string_lossy()))
    };
    type Sel = unsafe extern "C" fn(*const c_char) -> *mut c_void;
    type Get = unsafe extern "C" fn(*mut c_void, *mut c_void) -> usize;
    // SAFETY: `dev` is an MTLDevice, whose property maxBufferLength is an
    // NSUInteger. Metal links the Objective-C runtime.
    unsafe {
        let sel: Sel = std::mem::transmute(sym(c"sel_registerName")?);
        let get: Get = std::mem::transmute(sym(c"objc_msgSend")?);
        Ok(get(dev, sel(c"maxBufferLength".as_ptr())) as u64)
    }
}

/// The Metal framework and this Mac's GPU, an `MTLDevice`.
fn metal_device() -> Result<(*mut c_void, *mut c_void), String> {
    if !cfg!(target_os = "macos") {
        return Err("Metal needs macOS and a Metal GPU".into());
    }
    let path = Path::new("/System/Library/Frameworks/Metal.framework/Metal");
    // The handle stays open: the step loads the same framework.
    // SAFETY: the library is macOS's own.
    let h =
        unsafe { sys::open(path) }.map_err(|e| format!("cannot load the Metal framework: {e}"))?;
    // SAFETY: the framework is open.
    let f = unsafe { sys::symbol(h, c"MTLCreateSystemDefaultDevice") }
        .map_err(|e| format!("the Metal framework has no device: {e}"))?;
    // SAFETY: this is the type that Metal's MTLDevice.h declares.
    let create: unsafe extern "C" fn() -> *mut c_void = unsafe { std::mem::transmute(f) };
    // SAFETY: the function takes nothing and the framework stays open.
    match unsafe { create() } {
        dev if dev.is_null() => Err("this Mac has no Metal device".into()),
        dev => Ok((h, dev)),
    }
}

/// The graphics card that runs the steps of [`Device::Vulkan`], or why there
/// is none.
pub fn check_vulkan() -> Result<&'static vulkan::Card, String> {
    vulkan::card()
}

/// Ends the process with `why`, as no value that is on the card can be had.
fn card_stopped(why: &str) -> ! {
    let _ = crate::tell(&format!("error: {why}"));
    std::process::exit(1)
}

/// Checks that this machine can build and run the steps of
/// [`Device::Cuda`]: it needs a CUDA GPU, the NVIDIA driver and either
/// `nvcc` from the CUDA toolkit on the `PATH` or NVIDIA's Python packages of
/// NVRTC and cuBLAS.
pub fn check_cuda() -> Result<(), String> {
    cuda_tools().map(|_| ())
}

/// What compiles the kernels of [`Device::Cuda`], for a message.
pub fn cuda_compiler() -> &'static str {
    match cuda_tools() {
        Ok(Some(_)) => "NVRTC",
        _ => "nvcc",
    }
}

/// The libraries that build a CUDA step, or `None` if `nvcc` does. NVRTC of
/// its toolkit compiles the same kernels in less time, but for one kind of
/// GPU and without what the user sets for `nvcc`. Looks once, since it runs `nvcc` or Python.
fn cuda_tools() -> Result<Option<&'static Nvrtc>, String> {
    static TOOLS: OnceLock<Result<Option<Nvrtc>, String>> = OnceLock::new();
    let find = || {
        if cfg!(windows) {
            return Err(
                "CUDA runs only in WSL 2 on Windows for now. The guide shows how to install \
                        frugl there"
                    .into(),
            );
        }
        let (driver, gpus) = cuda_gpus()?;
        let nvcc = Command::new("nvcc").arg("--version").output();
        if nvcc.is_ok_and(|o| o.status.success()) {
            let set = |var| std::env::var_os(var).is_some_and(|v| !v.is_empty());
            if gpus.iter().any(|g| *g != gpus[0]) || NVCC_VARS.into_iter().any(set) {
                return Ok(None);
            }
            let path = std::env::var_os("PATH").unwrap_or_default();
            let mut nvcc = std::env::split_paths(&path).map(|dir| dir.join("nvcc"));
            let nvcc = nvcc.find(|p| p.is_file());
            return Ok(nvcc.and_then(|nvcc| Nvrtc::of_toolkit(&nvcc, driver, gpus[0])));
        }
        Nvrtc::find(driver, gpus[0]).map(Some)
    };
    match TOOLS.get_or_init(find) {
        Ok(tools) => Ok(tools.as_ref()),
        Err(e) => Err(e.clone()),
    }
}

/// The newest CUDA that the NVIDIA driver runs, such as 13000 for 13.0, and
/// the compute capability of each GPU, such as 75 for 7.5. There is at least
/// one.
pub(crate) fn cuda_gpus() -> Result<(c_int, Vec<c_int>), String> {
    // The handle stays open: the step loads the same driver.
    // SAFETY: the library is the NVIDIA driver's.
    let h = unsafe { sys::open(Path::new("libcuda.so.1")) }.map_err(|e| {
        format!(
            "CUDA needs an NVIDIA GPU and the NVIDIA driver: {e}. To install the driver on \
             Ubuntu, run `sudo ubuntu-drivers install` and restart the computer. For WSL 2 \
             install it in Windows. https://www.nvidia.com/drivers has it for other systems"
        )
    })?;
    let sym = |name| {
        // SAFETY: the driver is open and nothing closes it.
        unsafe { sys::symbol(h, name) }.map_err(|e| format!("the NVIDIA driver has no CUDA: {e}"))
    };
    type Init = unsafe extern "C" fn(u32) -> c_int;
    type Get = unsafe extern "C" fn(*mut c_int) -> c_int;
    type Device = unsafe extern "C" fn(*mut c_int, c_int) -> c_int;
    type Attribute = unsafe extern "C" fn(*mut c_int, c_int, c_int) -> c_int;
    // The numbers of the two attributes in cuda.h.
    const MAJOR: c_int = 75;
    const MINOR: c_int = 76;
    let (mut count, mut version, mut gpus) = (0, 0, Vec::new());
    // SAFETY: the types are those that cuda.h declares for these names, where
    // a CUdevice is an int. The flags of cuInit must be 0. Each call gets
    // pointers to live locals and runs only after those before it succeeded.
    let e = unsafe {
        let init: Init = std::mem::transmute(sym(c"cuInit")?);
        let gpu_count: Get = std::mem::transmute(sym(c"cuDeviceGetCount")?);
        let driver: Get = std::mem::transmute(sym(c"cuDriverGetVersion")?);
        let device: Device = std::mem::transmute(sym(c"cuDeviceGet")?);
        let attribute: Attribute = std::mem::transmute(sym(c"cuDeviceGetAttribute")?);
        let or = |e: c_int, next: &mut dyn FnMut() -> c_int| if e == 0 { next() } else { e };
        let e = or(init(0), &mut || gpu_count(&mut count));
        if e == 0 && count == 0 {
            return Err("the NVIDIA driver finds no CUDA GPU".into());
        }
        let mut e = or(e, &mut || driver(&mut version));
        for i in 0..count {
            let (mut dev, mut major, mut minor) = (0, 0, 0);
            e = or(e, &mut || device(&mut dev, i));
            e = or(e, &mut || attribute(&mut major, MAJOR, dev));
            e = or(e, &mut || attribute(&mut minor, MINOR, dev));
            gpus.push(major * 10 + minor);
        }
        e
    };
    match e {
        0 => Ok((version, gpus)),
        _ => Err(format!(
            "the NVIDIA driver finds no CUDA GPU (CUDA error {e})"
        )),
    }
}

/// Fails unless the first `n` of `gpus`, their compute capabilities, are
/// there and can run the kernels, which with `nvrtc` are compiled for the
/// first one. A step takes `batches` batches.
fn same_code(gpus: &[c_int], n: usize, batches: usize, nvrtc: bool) -> Result<(), String> {
    match gpus.len() {
        1 if n > 1 => {
            let split = match n {
                2 => {
                    ". To go on with a run that was split over two GPUs, leave the train block as \
                     it is"
                }
                _ => "",
            };
            return Err(format!(
                "the NVIDIA driver finds 1 GPU, not the {n} asked for. Leave out --devices and \
                 write `accumulate {batches};` in the train block for the same steps on one \
                 GPU{split}"
            ));
        }
        found if found < n => {
            return Err(format!(
                "the NVIDIA driver finds {found} GPUs, not the {n} asked for. Give --devices \
                 {found} or less"
            ));
        }
        _ => {}
    }
    // Machine code runs on its own major version from its minor version on.
    let runs = |gpu: c_int| gpu / 10 == gpus[0] / 10 && gpu >= gpus[0];
    match (0..n).find(|&i| nvrtc && !runs(gpus[i])) {
        Some(i) => Err(format!(
            "GPU {i} cannot run the code compiled for GPU 0: their compute capabilities are \
             {}.{} and {}.{}. Set CUDA_VISIBLE_DEVICES to GPUs of one model or train without \
             --devices",
            gpus[i] / 10,
            gpus[i] % 10,
            gpus[0] / 10,
            gpus[0] % 10
        )),
        None => Ok(()),
    }
}

/// The free and the total bytes of memory of CUDA GPU `gpu`, from 0, as
/// the NVIDIA driver reports them. The steps of [`Device::Cuda`] run on GPU
/// 0, and with [`Trainer::devices`] on the ones after it too. Free memory
/// counts what other programs hold.
pub fn cuda_memory(gpu: i32) -> Result<(u64, u64), String> {
    // The handle stays open: the step loads the same driver.
    // SAFETY: the library is the NVIDIA driver's.
    let h = unsafe { sys::open(Path::new("libcuda.so.1")) }
        .map_err(|e| format!("cannot load the NVIDIA driver: {e}"))?;
    let sym = |name: &CStr| {
        // SAFETY: the driver is open and nothing closes it.
        unsafe { sys::symbol(h, name) }
            .map_err(|e| format!("the NVIDIA driver has no {}: {e}", name.to_string_lossy()))
    };
    type Init = unsafe extern "C" fn(u32) -> c_int;
    type Get = unsafe extern "C" fn(*mut c_int, c_int) -> c_int;
    type Retain = unsafe extern "C" fn(*mut *mut c_void, c_int) -> c_int;
    type Release = unsafe extern "C" fn(c_int) -> c_int;
    type Push = unsafe extern "C" fn(*mut c_void) -> c_int;
    type Pop = unsafe extern "C" fn(*mut *mut c_void) -> c_int;
    type Info = unsafe extern "C" fn(*mut usize, *mut usize) -> c_int;
    let check = |what: &str, e: c_int| match e {
        0 => Ok(()),
        e => Err(format!("{what} failed with CUDA error {e}")),
    };
    // Free memory is known only in a context. The device's primary context
    // is the one the steps run in, so it is not made twice.
    // SAFETY: the types are those that cuda.h declares for these names, where
    // a CUdevice is an int and a CUcontext a pointer. Each call gets pointers
    // to live locals and runs only after the calls that it needs succeeded.
    unsafe {
        let init: Init = std::mem::transmute(sym(c"cuInit")?);
        let get: Get = std::mem::transmute(sym(c"cuDeviceGet")?);
        let retain: Retain = std::mem::transmute(sym(c"cuDevicePrimaryCtxRetain")?);
        let release: Release = std::mem::transmute(sym(c"cuDevicePrimaryCtxRelease_v2")?);
        let push: Push = std::mem::transmute(sym(c"cuCtxPushCurrent_v2")?);
        let pop: Pop = std::mem::transmute(sym(c"cuCtxPopCurrent_v2")?);
        let info: Info = std::mem::transmute(sym(c"cuMemGetInfo_v2")?);
        check("cuInit", init(0))?;
        let mut dev = 0;
        check("cuDeviceGet", get(&mut dev, gpu))?;
        let mut ctx = std::ptr::null_mut();
        check("cuDevicePrimaryCtxRetain", retain(&mut ctx, dev))?;
        let (mut free, mut total) = (0, 0);
        let got = check("cuCtxPushCurrent", push(ctx)).and_then(|_| {
            let e = info(&mut free, &mut total);
            pop(&mut std::ptr::null_mut());
            check("cuMemGetInfo", e)
        });
        release(dev);
        got.map(|_| (free as u64, total as u64))
    }
}

/// Where the kernels of a compiled step run.
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub enum Device {
    /// On the CPU, as C.
    Cpu,
    /// On the GPU of a Mac, with Metal.
    Metal,
    /// On an NVIDIA GPU, with CUDA. `nvcc` compiles the step, or NVRTC and
    /// `cc` if there is no `nvcc`.
    Cuda,
    /// On a graphics card, through Vulkan. The driver of the card compiles the
    /// kernels, so this needs no other compiler.
    Vulkan,
    /// The CUDA step compiled as C, which runs the threads of every kernel
    /// one after another on the CPU. It tests the CUDA backend on a machine
    /// without CUDA.
    CudaEmulated,
}

impl Device {
    /// The target that a training step is scheduled for, with
    /// [`Trainer::f16_matmuls`] as `f16_matmuls`.
    pub fn step_target(self, f16_matmuls: bool) -> Target {
        match self.target() {
            Target::Cuda if f16_matmuls => Target::CudaF16 {
                least: F16_PRODUCTS,
            },
            target => target,
        }
    }

    /// The target that every other model is scheduled for.
    pub fn target(self) -> Target {
        match self {
            Device::Cpu => Target::Cpu,
            Device::Metal | Device::Vulkan => Target::Gpu,
            Device::Cuda | Device::CudaEmulated => Target::Cuda,
        }
    }

    /// The dtype that a model serving text keeps its KV cache in: f16 on a
    /// GPU, whose GEMMs read an f16 cache, in half the memory of f32. The C
    /// GEMMs read only an f32 cache, and so do those of Vulkan.
    pub fn kv_cache(self) -> DType {
        match self.target().gpu() && self != Device::Vulkan {
            true => DType::F16,
            false => DType::F32,
        }
    }
}

/// The compiled step and forward models, loaded and ready to train.
pub struct Compiled {
    step: KernelProgram,
    /// The steps for short rows, in the order of the trainer's.
    short: Vec<KernelProgram>,
    /// The update of a step that trains on several devices.
    update: Option<KernelProgram>,
    /// The persistent tensors of the step that sum over its batches, which
    /// devices add up.
    sums: Vec<usize>,
    /// Whether the devices add them up themselves (see
    /// [`frugl_codegen_cuda::emit_sending`]), and not the host.
    exchange: bool,
    /// Bytes of the arena of each device but the first, which runs only
    /// the steps and the update. The first device's arena is
    /// `arena_bytes`.
    pub device_bytes: usize,
    /// A copy of `lib` for each device but the first.
    copies: Vec<Library>,
    /// What the second card of a split runs. `step` and `fwd` are then those
    /// of the first card.
    second: Option<Second>,
    fwd: KernelProgram,
    /// The prefill and step models of [`Kv`].
    kv: Option<[KernelProgram; 2]>,
    /// The library of `kv` if it is not in `lib`.
    text: Option<Later>,
    /// The graphs and the prefill and step models of [`Kv::rows`], if
    /// [`Trainer::build_with_rows`] built them.
    pub(crate) rows: Option<(Kv, [KernelProgram; 2])>,
    /// The step models for fewer rows on the first of the same caches, each
    /// with its rows, the fewest first.
    live: Vec<(usize, KernelProgram)>,
    /// Bytes of the step's arena: a header, the params and optimizer state,
    /// and the planned transient memory.
    pub step_arena_bytes: usize,
    /// Bytes of the arena that every model runs in: the step's, or more if
    /// evaluation or sampling needs more memory than the step's transient
    /// memory, as [`Trainer::plan_run`] plans it for sampling on rows.
    pub arena_bytes: usize,
    /// Bytes at the end of that arena that the GPU has no copy of: the
    /// frozen weights that wait in host memory.
    pub host_bytes: usize,
    /// Where the part of `host_bytes` starts that lies on the disk, up to the
    /// end of the arena.
    disk_at: Option<usize>,
    /// A hash of the name, the type, the size and the place of each weight
    /// there.
    disk_layout: u64,
    /// True if the library came from the cache.
    pub cached: bool,
    /// The GEMM of the C in the library. A step of [`Device::Cuda`] calls
    /// cuBLAS instead.
    pub gemm: GemmLib,
    /// Where the kernels run.
    pub device: Device,
    lib: Library,
}

/// A library of models that no training step waits for.
struct Later {
    load: Cell<Option<Load>>,
    lib: OnceCell<Result<Library, String>>,
}

/// How a [`Later`] gets its library.
enum Load {
    /// Another thread loads it.
    Thread(JoinHandle<Result<Library, String>>),
    /// Its first user loads it.
    First(Box<dyn FnOnce() -> Result<Library, String> + Send>),
}

impl Later {
    fn new(load: Load) -> Later {
        Later {
            load: Cell::new(Some(load)),
            lib: OnceCell::new(),
        }
    }

    /// The library, once it is loaded.
    fn get(&self) -> Result<&Library, String> {
        let load = || match self.load.take().expect("the library is loaded once") {
            Load::Thread(job) => job.join().unwrap_or_else(|e| std::panic::resume_unwind(e)),
            Load::First(load) => load(),
        };
        let lib = self.lib.get_or_init(load);
        lib.as_ref().map_err(String::clone)
    }
}

impl Drop for Later {
    fn drop(&mut self) {
        // The thread removes its files when it ends.
        if let Some(Load::Thread(job)) = self.load.take() {
            let _ = job.join();
        }
    }
}

/// The compiled models that sample on their own, from the params of a
/// checkpoint: the prefill and next-token models of [`Kv`], or the forward
/// model if there are none. [`Trainer::build_sampler`] builds them and
/// [`Trainer::sample_from`] runs them.
pub struct Sampler {
    /// `[forward]`, or `[prefill, next]` and then the short prefill, the
    /// greedy model and the draw model, for a sampler that has them.
    models: Vec<KernelProgram>,
    /// The prefill and next-token graphs on rows, if the models run
    /// several rows at once ([`Trainer::build_row_sampler`]).
    rows: Option<Kv>,
    /// The next-token models for fewer rows, for when that many texts have
    /// ended (see [`narrower`]), if the models run several rows at once.
    live: Vec<(usize, KernelProgram)>,
    /// The prefill of one row that fills the caches of all of them, if the
    /// models run several prompts at once.
    start: Option<KernelProgram>,
    /// The graphs on rows and their prefill and next-token models, if they
    /// run beside the models of one row ([`Trainer::build_serving_sampler`]).
    beside: Option<(Kv, Vec<KernelProgram>)>,
    /// Bytes of the arena: a header, the params, the KV cache and the
    /// larger transient memory of the models, as [`crate::plan_sampling`]
    /// plans them.
    pub arena_bytes: usize,
    /// True if the library came from the cache.
    pub cached: bool,
    /// The GEMM of the models that run on the CPU.
    pub gemm: GemmLib,
    /// Where the kernels run.
    pub device: Device,
    /// Whether sampling with the KV cache queues the step of the next
    /// token before the GPU is done with the current one, so that the GPU
    /// does not wait for the host between tokens. The token is then picked
    /// or drawn on the GPU. At temperature 0 the text is the same. Above
    /// it, the draws that [`crate::draw`] can make run there, and a draw
    /// can take another token where f32 rounds where the host's f64 does
    /// not. [`Trainer::build_sampler`] sets it for a Metal or CUDA sampler
    /// whose next-token model runs wholly on the GPU. A caller may clear
    /// it.
    pub overlap: bool,
    lib: Library,
    /// Where the rounded weights of a large model are kept.
    cache: Option<PathBuf>,
}

impl Sampler {
    /// The experts that stay on the disk, if any do.
    pub fn on_the_disk(&self) -> Option<OnTheDisk> {
        OnTheDisk::of(self.models.get(1)?)
    }

    /// The models of one row that sampling runs: without the greedy and
    /// draw models unless their steps may be queued ahead.
    fn feeding_models(&self) -> &[KernelProgram] {
        // The greedy and draw models are the last ones and the only ones
        // without inputs.
        let feeding = (self.models.iter().skip(2))
            .filter(|p| p.inputs.is_empty())
            .count();
        match self.overlap {
            true => &self.models[..],
            false => &self.models[..self.models.len() - feeding],
        }
    }

    /// The rows that run at once beside the models of one row, or 1.
    pub fn rows(&self) -> usize {
        self.beside
            .as_ref()
            .map_or(1, |(kv, _)| kv.step.inputs[0].ty.shape[0])
    }
}

/// The memory of a training run on one device, as [`Trainer::plan_run`]
/// plans it. The step and the other models of the run share its params and
/// run one at a time in one arena, so the arena holds the largest of their
/// working memories.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct RunPlan {
    /// Bytes of the step's params and optimizer state, which every model
    /// keeps.
    pub persistent_bytes: u64,
    /// Planned bytes of the step's working memory.
    pub step_bytes: u64,
    /// Bytes of the working memory of evaluation and of the update of
    /// several devices.
    pub eval_bytes: u64,
    /// The most bytes of the working memory of a further graph of the step and
    /// which one of [`Trainer::parts`] it is, or 0 without one.
    pub part_bytes: (u64, usize),
    /// Bytes of the KV cache and the working memory of the models that write
    /// text, or 0 if the run writes none.
    pub text_bytes: u64,
    /// Bytes of the working memory of the models that sample rows at once,
    /// or 0 without them: the KV caches of the rows and the larger
    /// transient memory of the prefill and step models.
    pub rows_bytes: u64,
    /// GPU memory outside the arena.
    pub outside: u64,
}

impl RunPlan {
    /// The bytes that the run asks for, as [`frugl_plan::Fit::total_bytes`]
    /// counts them for the step alone.
    pub fn total_bytes(&self) -> u64 {
        let part = self.part_bytes.0;
        let work = [self.eval_bytes, part, self.text_bytes, self.rows_bytes];
        let work = work.into_iter().fold(self.step_bytes, u64::max);
        self.persistent_bytes + work + self.outside
    }
}

/// A scheduled model and its memory plan.
type Planned = (KernelProgram, frugl_plan::Plan);

/// Where the memory that `l` lays out ends.
fn rows_end(l: &Layout) -> u64 {
    l.persistent_bytes.next_multiple_of(ALIGN) + l.transient_bytes
}

/// The models of a sampler on rows that compute less than its prefill and its step.
#[derive(Default)]
struct Fewer {
    /// The short prefill.
    short: Option<(KernelProgram, Layout)>,
    /// The prefill of one row that fills the caches of all rows.
    start: Option<(KernelProgram, Layout)>,
    /// The step models for fewer rows and how many.
    live: Vec<(usize, KernelProgram, Layout)>,
}

/// Puts the params and the caches of `p`, a model on at most the rows of the step
/// model `wide`, where `at` has those of `wide`.
fn beside_wide(
    p: &KernelProgram,
    layout: &mut Layout,
    wide: &KernelProgram,
    at: &Layout,
) -> Result<(), String> {
    let same = p.persistent.len() == wide.persistent.len();
    for (&b, &w) in p.persistent.iter().zip(&wide.persistent) {
        let (b, of) = (p.buffer(b), wide.buffer(w));
        if !same || b.name != of.name || b.dtype != of.dtype || b.bytes() > of.bytes() {
            return Err("internal error: the step models on rows differ".into());
        }
    }
    for (&b, &w) in p.persistent.iter().zip(&wide.persistent) {
        layout.place[b.index()] = at.of(w);
    }
    layout.persistent_bytes = at.persistent_bytes;
    if p.disk > 0 {
        layout.host_bytes = at.host_bytes;
    }
    frugl_plan::verify(p, layout).map_err(|e| format!("internal error: {}", e.0))
}

/// Lets the step model `p` on rows keep the weights that its GEMMs unpack in
/// f16 while it draws replies, with their LoRA updates added and as many as fit
/// before `room` with the memory of `p`. Only the training step uses that
/// memory. A model makes its copies again after one ran that does not keep the
/// same copies.
fn unpack(p: &mut KernelProgram, layout: &mut Layout, room: u64) -> Result<(), String> {
    let (first, free) = (p.buffers.len(), room.saturating_sub(rows_end(layout)));
    if frugl_sched::unpack(p, free, ALIGN) == 0 {
        return Ok(());
    }
    for b in &p.buffers[first..] {
        let at = layout.persistent_bytes.next_multiple_of(ALIGN);
        layout.place.push((Region::Persistent, at));
        layout.persistent_bytes = at + b.bytes();
    }
    frugl_plan::verify(p, layout).map_err(|e| format!("internal error: {}", e.0))
}

/// The numbers of rows below `rows` that get a step model of their own.
fn narrower(rows: usize) -> Vec<usize> {
    let part = rows.div_ceil(LIVE_ROWS.len() + 1);
    (1..).map(|k| k * part).take_while(|&n| n < rows).collect()
}

/// The models that run in the arena of a training step on its params.
struct Models {
    fwd: Planned,
    /// The steps for short rows.
    short: Vec<Planned>,
    /// The update of a step that trains on several devices.
    update: Option<Planned>,
    /// The prefill and step models of [`Kv`].
    kv: Option<[Planned; 2]>,
    /// Those of [`Kv::rows`] and their graphs.
    rows: Option<(Kv, [Planned; 2])>,
}

const STEP: &str = "frugl_train_step";
/// The steps for short rows, the step of `T` tokens that computes only the
/// logits that count and the one for groups that teach nothing (see
/// [`Trainer::add_short_steps`]), or the further graphs of a step (see
/// [`Trainer::parts`]). A program has only one of both kinds.
const CUTS: [&str; crate::parts::MOST] = [
    "frugl_train_cut1",
    "frugl_train_cut2",
    "frugl_train_cut3",
    "frugl_train_cut4",
    "frugl_train_cut5",
    "frugl_train_cut6",
    "frugl_train_cut7",
    "frugl_train_cut8",
    "frugl_train_cut9",
    "frugl_train_cut10",
    "frugl_train_cut11",
    "frugl_train_cut12",
    "frugl_train_cut13",
    "frugl_train_cut14",
    "frugl_train_cut15",
    "frugl_train_cut16",
];
const FWD: &str = "frugl_train_fwd";
/// The step and the forward model of the second card of a [`Split`].
const STEP_ON_SECOND: &str = "frugl_train_step2";
const FWD_ON_SECOND: &str = "frugl_train_fwd2";
/// The step of a small copy of the program (see [`crate::check_step`]).
const CHECK: &str = "frugl_train_check";
const PREFILL: &str = "frugl_train_prefill";
const NEXT: &str = "frugl_train_next";
const GREEDY: &str = "frugl_train_greedy";
const DRAW: &str = "frugl_train_draw";
const SORTED: &str = "frugl_train_sorted";
const SHORT: &str = "frugl_train_short";
const PREFILL_ROWS: &str = "frugl_train_prefill_rows";
const NEXT_ROWS: &str = "frugl_train_next_rows";
const SHORT_ROWS: &str = "frugl_train_short_rows";
/// The step models of [`Kv::rows`] for fewer rows than are drawn at once,
/// for when that many replies have ended (see [`narrower`]). Each one more
/// makes the first start of a run longer, which compiles them all.
const LIVE_ROWS: [&str; 3] = [
    "frugl_train_live1",
    "frugl_train_live2",
    "frugl_train_live3",
];
/// The prefill that reads the start that all rows share once.
const START_ROWS: &str = "frugl_train_start_rows";
const ONCE: &str = "frugl_train_once";
/// The update of a step that trains on several devices, which reads the
/// sums of the gradients of all batches (see
/// [`frugl_autodiff::update_of_sums`]).
const UPDATE: &str = "frugl_train_update";
/// The inputs of the forward model and of the models of [`Kv`]. A forward
/// model reads the mask and the weights only if its loss does, and a step
/// the positions whose loss counts only if it computes only their logits.
const BATCH: &[&str] = &[
    "idx",
    "tgt",
    crate::MASK,
    crate::ADV,
    replies::COUNTED,
    grams::INPUT,
    INPUTS[0],
    INPUTS[1],
    crate::REWARD,
];
const TOKENS: &[&str] = &[
    "idx",
    "pos",
    "from",
    INPUTS[0],
    INPUTS[1],
    grams::INPUT,
    crate::rows::LAST,
    crate::draw::DRAW,
];

/// What the GEMMs of the CUDA model named `name` give cuBLAS. A prompt's
/// matmuls have many rows, which tensor cores are fast at. So have a
/// training step's. Both round their activations to f16, and a training
/// step its gradients too, as mixed precision does. With
/// `f16_matmuls` it does so where a matmul reads f32 weights too (see
/// [`Trainer::f16_matmuls`]).
fn widen(name: &str, f16_matmuls: bool) -> Widen {
    match name {
        PREFILL | SHORT | PREFILL_ROWS | SHORT_ROWS | START_ROWS => Widen::F16,
        // The next tokens of more than 8 rows unpack every weight, which
        // writes half as much memory in f16, and round as the prefill does.
        // Fewer rows read the weights as stored.
        n if n == NEXT_ROWS || LIVE_ROWS.contains(&n) => Widen::F16,
        // The update multiplies as the step it is part of does.
        n if ![STEP, STEP_ON_SECOND, UPDATE].contains(&n) && !CUTS.contains(&n) => Widen::F32,
        _ if f16_matmuls => Widen::F16From(F16_PRODUCTS),
        _ => Widen::F16Step,
    }
}

impl Trainer {
    /// Gives the GPU memory that a step planned for `target` takes outside its
    /// arena: what the GEMMs of a CUDA step widen weights and round operands
    /// in ([`frugl_codegen_cuda::wide_bytes`]). The forward model and the
    /// models of the KV cache share that memory. Models that sample several
    /// rows at once are left out. What CUDA keeps for itself is
    /// [`frugl_codegen_cuda::RESERVED`].
    pub fn outside(
        &self,
        target: Target,
    ) -> Result<impl Fn(&KernelProgram) -> u64 + Send + Sync + use<>, SchedError> {
        let mut models = Vec::new();
        if target.cuda() {
            models.push((FWD, &self.fwd));
            if let Ok(Kv { prefill, step, .. }) = &self.kv {
                models.extend([(PREFILL, prefill), (NEXT, step)]);
            }
        }
        let f16_matmuls = self.f16_matmuls;
        let mut others = 0;
        for (name, g) in models {
            let p = frugl_sched::schedule_for(g, Target::Cuda)?;
            let wide = frugl_codegen_cuda::wide_bytes(&p, widen(name, f16_matmuls));
            others = others.max(wide);
        }
        Ok(move |p: &KernelProgram| match target.cuda() {
            true => frugl_codegen_cuda::wide_bytes(p, widen(STEP, f16_matmuls)).max(others),
            false => 0,
        })
    }

    /// Fails unless the step can train on [`Trainer::devices`] devices of
    /// `device` at once.
    pub fn check_devices(&self, device: Device) -> Result<(), String> {
        let n = match self.split {
            Some(_) => 2,
            None => self.devices,
        };
        if n == 1 {
            return Ok(());
        }
        if self.grpo.is_some() {
            return Err(
                "a step with a `reward` clause draws its own batches and trains on one device"
                    .into(),
            );
        }
        match device {
            Device::Metal => Err("Metal trains on one GPU".into()),
            Device::Vulkan => Err("--backend vulkan trains on one graphics card".into()),
            Device::Cuda => {
                let gpus = cuda_gpus()?.1;
                // `nvcc` makes code that the driver compiles for any GPU.
                // NVRTC compiles for the first one.
                same_code(&gpus, n, self.accumulate, cuda_tools()?.is_some())
            }
            Device::Cpu | Device::CudaEmulated => Ok(()),
        }
    }

    /// Generates the C step for this program and compiles it, or loads it
    /// from the cache. Fails if the step was fitted for another target.
    pub fn build_c(&self, opts: &COptions) -> Result<Compiled, String> {
        self.build_native(opts, Device::Cpu, || {})
    }

    /// As [`Trainer::build_c`], but scheduled for a GPU, and the kernels
    /// run on the GPU with Metal. Runs with [`Trainer::run_c`] like a C
    /// step.
    pub fn build_metal(&self, opts: &COptions) -> Result<Compiled, String> {
        self.build_native(opts, Device::Metal, || {})
    }

    /// As [`Trainer::build_c`], with the kernels of every model running on
    /// `device`. Calls `compiling` just before it compiles a step that is
    /// not in the cache, which takes seconds.
    pub fn build_native(
        &self,
        opts: &COptions,
        device: Device,
        compiling: impl FnOnce(),
    ) -> Result<Compiled, String> {
        self.build_step(opts, device, None, Box::new(compiling))
    }

    /// As [`Trainer::build_native`], with models that sample `rows` rows at
    /// once in the step's arena, on the step's params, for
    /// [`Trainer::sample_tokens_c`]. Their KV caches and transient memory
    /// go after the step's params and optimizer state, as
    /// [`Trainer::plan_run`] plans them. A model that samples
    /// [`Trainer::one_row`] uses the models of one row that every step has.
    /// With several replies to each prompt in `rows`, the models read each
    /// prompt once. Fails for a model without a KV cache.
    pub fn build_with_rows(
        &self,
        opts: &COptions,
        device: Device,
        rows: impl Into<Replies>,
        compiling: impl FnOnce(),
    ) -> Result<Compiled, String> {
        let rows = (!self.one_row()).then(|| rows.into());
        self.build_step(opts, device, rows, Box::new(compiling))
    }

    fn build_step(
        &self,
        opts: &COptions,
        device: Device,
        rows: Option<Replies>,
        compiling: Compiling,
    ) -> Result<Compiled, String> {
        if let (Device::Metal | Device::Vulkan, Some(o)) = (device, &self.typed) {
            let name = if device == Device::Metal {
                "Metal"
            } else {
                "Vulkan"
            };
            return Err(format!(
                "the `step` of optimizer `{o}` declares the type of its param and the {name} backend does not run such a step yet, train with --backend c or --backend cuda"
            ));
        }
        if !self.parts.is_empty() && (self.devices > 1 || self.split.is_some() || self.two_parts) {
            return Err("a step with `state` or several `step` blocks trains on one device".into());
        }
        if !logged(&self.step, None).is_empty()
            && (self.devices > 1 || self.split.is_some() || self.two_parts)
        {
            return Err("a step with a `log` line trains on one device".into());
        }
        check_device(device)?;
        let target = device.step_target(self.f16_matmuls);
        if let Some(fitted) = self.fitted
            && fitted != target
        {
            let name = |t| match t {
                Target::Cpu => "the C backend",
                Target::Gpu => "Metal and Vulkan",
                Target::Cuda => "CUDA",
                Target::CudaF16 { .. } => "CUDA with matmuls in f16",
                Target::Chip => "a chip",
            };
            return Err(format!(
                "the step was fitted to its budget for {}, not for {}",
                name(fitted),
                name(target)
            ));
        }
        if let Some(split) = &self.split {
            return self.build_split(split, opts, device, compiling);
        }
        let batch = self.batch_part(&self.step, target)?;
        let (step, mut step_plan) = match (&batch, &self.planned) {
            (Cow::Borrowed(step), Some((of, program, plan))) if *step == of => {
                (program.clone(), plan.clone())
            }
            _ => planned(&batch, target, &self.waiting)?,
        };
        self.check_devices(device)?;
        let Models {
            fwd: (fwd, mut fwd_plan),
            mut short,
            mut update,
            mut kv,
            mut rows,
        } = self.others(
            (&self.step, &step, &step_plan.layout),
            target,
            rows,
            !self.no_text,
        )?;
        // They fit in the memory that the run takes without them. The rows of
        // an agent wait for its next request, so all of them keep their caches.
        let mut live = Vec::new();
        if let Some((kv, [_, wide])) = &mut rows {
            let room = rows_end(&step_plan.layout).max(rows_end(&wide.1.layout));
            if !self.runs_agent() {
                let rows = kv.step.inputs[0].ty.shape[0];
                live = self.live_programs(wide, rows, room, device.target())?;
            }
            if device.target().cuda() {
                for (p, plan) in std::iter::once(wide).chain(live.iter_mut().map(|(_, l)| l)) {
                    unpack(p, &mut plan.layout, room)?;
                }
            }
        }
        // Weights that wait in host memory lie after what any model has on
        // the GPU, at one place for all.
        let mut step_end = 0;
        if !step.host.is_empty() {
            let mut all = vec![(&step, &mut step_plan), (&fwd, &mut fwd_plan)];
            all.extend((short.iter_mut().chain(&mut update)).map(|(p, plan)| (&*p, plan)));
            all.extend(kv.iter_mut().flatten().map(|(p, plan)| (&*p, plan)));
            all.extend((rows.iter_mut()).flat_map(|r| r.1.iter_mut().map(|(p, l)| (&*p, l))));
            all.extend(live.iter_mut().map(|(_, (p, l))| (&*p, l)));
            let ends = all.iter().map(|(p, plan)| {
                frugl_codegen_c::arena_bytes(p, &plan.layout) - plan.layout.host_bytes
            });
            let ends: Vec<u64> = ends.collect();
            step_end = ends[0];
            let mut at = ends.into_iter().max().unwrap_or(0);
            if step.disk > 0 {
                at = at.next_multiple_of(DISK_ALIGN);
            }
            for (_, plan) in all {
                plan.layout.host_at = at;
            }
        }
        let on_disk = step.host[step.host.len() - step.disk..].first();
        let addresses = on_disk.map(|_| frugl_codegen_c::addresses(&step, &step_plan.layout));
        let first = (addresses.as_ref().zip(on_disk)).map(|(at, b)| at[b.index()]);
        let disk_at = first.map(|at| (at + step.kept) as usize);
        let mut disk_layout = Fnv::default();
        if let Some(at) = &addresses {
            disk_layout.write(format!("{} ", step.kept).as_bytes());
            for b in &step.host[step.host.len() - step.disk..] {
                let (at, b) = (at[b.index()] - first.unwrap(), step.buffer(*b));
                disk_layout.write(format!("{} {} {} {at} ", b.name, b.dtype, b.elems).as_bytes());
            }
        }
        let models = [(STEP, &step, &step_plan), (FWD, &fwd, &fwd_plan)].into_iter();
        let short_models = CUTS.iter().zip(&short).map(|(&n, (p, plan))| (n, p, plan));
        let kv_models = kv
            .iter()
            .flat_map(|[(a, pa), (b, pb)]| [(PREFILL, a, pa), (NEXT, b, pb)]);
        let row_models = rows
            .iter()
            .flat_map(|(_, [(a, pa), (b, pb)])| [(PREFILL_ROWS, a, pa), (NEXT_ROWS, b, pb)]);
        // The step does not wait for the models that only write text. `nvcc`
        // takes seconds for each, so they compile while a GPU trains. On a
        // CPU that would slow the steps down, so the first text waits for them.
        let f16_matmuls = self.f16_matmuls;
        let later = !matches!(device, Device::Metal | Device::Vulkan);
        let update_model = update.iter().map(|(p, plan)| (UPDATE, p, plan));
        let models = (models.chain(short_models))
            .chain(update_model)
            .chain(kv_models.filter(|_| !later))
            .chain(row_models)
            .chain((LIVE_ROWS.iter().zip(&live)).map(|(&n, (_, (p, plan)))| (n, p, plan)))
            .map(|(n, p, plan)| (n, p, &plan.layout));
        let copies = self.devices - 1;
        let sums = (persistents(&self.step).enumerate())
            .filter(|(_, (x, ..))| {
                matches!(x, Persistent::State(s) if frugl_autodiff::is_sum(&self.step.states[*s as usize]))
            })
            .map(|(i, _)| i)
            .collect::<Vec<usize>>();
        let exchange = exchanges(self.devices, device);
        let sends = if exchange { sums.clone() } else { Vec::new() };
        let (mut lib, cached, gemm) =
            load(opts, device, f16_matmuls, copies, &sends, models, compiling)?;
        let copies = lib.take_copies();
        let bytes = |name| lib.arena_bytes(name);
        let host_bytes = step_plan.layout.host_bytes as usize;
        let step_arena_bytes = match host_bytes {
            0 => bytes(STEP)?,
            _ => step_end as usize,
        };
        // The other devices run only the steps and the update.
        let mut device_bytes = bytes(STEP)?;
        for (p, plan) in short.iter().chain(&update) {
            let bytes = frugl_codegen_c::arena_bytes(p, &plan.layout);
            device_bytes = device_bytes.max(bytes as usize);
        }
        let mut arena_bytes = device_bytes.max(bytes(FWD)?);
        for (p, plan) in kv.iter().flatten() {
            let bytes = frugl_codegen_c::arena_bytes(p, &plan.layout);
            arena_bytes = arena_bytes.max(bytes as usize);
        }
        let text = kv.as_ref().filter(|_| later).map(|[(a, pa), (b, pb)]| {
            let models = [(PREFILL, a, pa), (NEXT, b, pb)]
                .map(|(n, p, plan)| (n, p.clone(), plan.layout.clone()));
            let opts = opts.clone();
            let load = move || {
                let models = models.iter().map(|(n, p, layout)| (*n, p, layout));
                // Only on a CPU does the user wait for them.
                let compiling = || {
                    if device == Device::Cpu {
                        let _ = crate::tell("compiling the part of the model that writes text...");
                    }
                };
                load(&opts, device, f16_matmuls, 0, &[], models, compiling).map(|(lib, ..)| lib)
            };
            Later::new(match device {
                Device::Cpu => Load::First(Box::new(load)),
                _ => Load::Thread(std::thread::spawn(load)),
            })
        });
        if rows.is_some() {
            arena_bytes = arena_bytes.max(bytes(PREFILL_ROWS)?).max(bytes(NEXT_ROWS)?);
        }
        if (sums.iter()).any(|&i| step.buffer(step.persistent[i]).dtype != DType::F32) {
            return Err("internal error: a sum over the batches is not stored in f32".into());
        }
        // Only a profile reads the kernels, which take hundreds of MiB for a
        // large model. The C of a CPU step merges its loops, and a profile
        // times those.
        let run = |mut p: KernelProgram, layout: &Layout| match (device, &lib) {
            _ if !opts.profile => {
                p.kernels = Vec::new();
                p
            }
            (Device::Cpu, Library::Loaded(_)) => frugl_codegen_c::merge_elementwise(&p, layout),
            _ => p,
        };
        Ok(Compiled {
            step: run(step, &step_plan.layout),
            short: short
                .into_iter()
                .map(|(p, plan)| run(p, &plan.layout))
                .collect(),
            update: update.map(|(p, _)| p),
            sums,
            exchange,
            device_bytes,
            copies,
            second: None,
            fwd,
            kv: kv.map(|[(a, ..), (b, ..)]| [a, b]),
            text,
            rows: rows.map(|(kv, [(a, _), (b, _)])| (kv, [a, b])),
            live: live.into_iter().map(|(n, (p, _))| (n, p)).collect(),
            step_arena_bytes,
            arena_bytes,
            host_bytes,
            disk_at,
            disk_layout: disk_layout.0,
            cached,
            gemm,
            device,
            lib,
        })
    }

    /// Plans the memory of a run whose step `fit` planned, such as
    /// [`Trainer::fit`] gives, with models that sample `rows` rows at once
    /// for [`Trainer::build_with_rows`]. It compiles nothing and plans what
    /// [`Trainer::build_native`] builds, so the run asks for these bytes.
    /// Without `text` it is the plan of a run that [`Trainer::write_no_text`]
    /// was asked of. A model that samples [`Trainer::one_row`] takes only 1
    /// for `rows`. On several devices it counts the step with its update or the
    /// part of it that runs for each batch, whichever takes more.
    pub fn plan_run(
        &self,
        fit: &frugl_plan::Fit,
        rows: Option<Replies>,
        text: bool,
    ) -> Result<RunPlan, String> {
        match self.batch_of(fit)? {
            Some((p, plan)) => self.run_beside(fit, (&p, &plan.layout), rows, text),
            None => self.run_beside(fit, (&fit.program, &fit.plan.layout), rows, text),
        }
    }

    /// The part of the step `fit` that runs for each batch, as
    /// [`Trainer::build_native`] plans it, if it runs on several devices.
    pub(crate) fn batch_of(&self, fit: &frugl_plan::Fit) -> Result<Option<Planned>, String> {
        let part = |g: &Graph| planned(g, fit.target, &crate::waiting(fit));
        self.sums_apart()
            .then(|| part(&*self.batch_part(&fit.graph, fit.target)?))
            .transpose()
    }

    /// As [`Trainer::plan_run`], where `step`, laid out by `at`, is what runs
    /// of the step `fit` for each batch.
    fn run_beside(
        &self,
        fit: &frugl_plan::Fit,
        (step, at): (&KernelProgram, &Layout),
        rows: Option<Replies>,
        text: bool,
    ) -> Result<RunPlan, String> {
        let writes = text && !self.no_text;
        let step = (&fit.graph, step, at);
        let others = self.others(step, fit.target, rows, writes)?;
        // Each model's memory starts after the step's params and optimizer
        // state, where its transient memory does in the arena.
        let start = at.persistent_bytes.next_multiple_of(ALIGN);
        let most = |models: &[&Planned]| {
            // A model without the f16 copies of the step may end before `start`.
            let bytes = |(_, p): &&Planned| {
                let end = p.layout.persistent_bytes.next_multiple_of(ALIGN);
                (end + p.layout.transient_bytes).saturating_sub(start)
            };
            models.iter().map(bytes).max().unwrap_or(0)
        };
        // They are either the steps for short rows or the further graphs.
        let (parts, short) = match self.parts.is_empty() {
            true => (&[][..], &others.short[..]),
            false => (&others.short[..], &[][..]),
        };
        let parts = (parts.iter().enumerate()).map(|(i, p)| (most(&[p]), i));
        let mut eval: Vec<_> = short.iter().chain(&others.update).collect();
        let mut text: Vec<_> = others.kv.iter().flatten().collect();
        // Without a KV cache the text comes from the model that evaluates.
        match text.is_empty() && writes {
            true => text.push(&others.fwd),
            false => eval.push(&others.fwd),
        }
        let row_models: Vec<_> = others.rows.iter().flat_map(|r| &r.1).collect();
        // The models on rows share the GPU memory outside the arena too.
        let row_names = [PREFILL_ROWS, NEXT_ROWS];
        let wide = (row_models.iter().zip(row_names))
            .filter(|_| fit.target.cuda())
            .map(|(m, name)| frugl_codegen_cuda::wide_bytes(&m.0, widen(name, false)));
        let run = RunPlan {
            persistent_bytes: at.persistent_bytes,
            step_bytes: at.transient_bytes.max(fit.plan.layout.transient_bytes),
            eval_bytes: most(&eval),
            part_bytes: parts.max_by_key(|p| p.0).unwrap_or_default(),
            text_bytes: most(&text),
            rows_bytes: most(&row_models),
            outside: wide.fold(fit.outside, u64::max),
        };
        let part = run.part_bytes.0;
        let work = [run.eval_bytes, part, run.text_bytes, run.rows_bytes];
        let work = work.into_iter().fold(run.step_bytes, u64::max);
        frugl_ir::sum_bytes([run.persistent_bytes, work, run.outside])?;
        Ok(run)
    }

    /// The least working memory that the other models of a run take, and the
    /// least outside the arena: those of evaluation and, with GRPO, of
    /// sampling one row at once and of writing text, which such a run does not
    /// leave out. `fit` is any plan of the step.
    pub(crate) fn least_beside(&self, fit: &frugl_plan::Fit) -> Result<(u64, u64), String> {
        let mut fit = fit.clone();
        fit.plan.layout.transient_bytes = 0;
        fit.outside = 0;
        let grpo = self.grpo.is_some();
        let step = (&fit.program, &fit.plan.layout);
        let run = self.run_beside(&fit, step, grpo.then_some(1.into()), grpo)?;
        let least = (run.eval_bytes.max(run.part_bytes.0))
            .max(run.text_bytes)
            .max(run.rows_bytes);
        Ok((least, run.outside))
    }

    /// Whether the update runs apart from the batches, once all sums are added
    /// up: on several devices and in a step of two parts.
    fn sums_apart(&self) -> bool {
        self.devices > 1 || self.two_parts
    }

    /// What runs for each batch of the step `g` on `target`. On several devices
    /// and in a step of two parts that is `g` without the update, which runs once all sums are added up.
    /// Each sum is made right after its gradient, so the devices can exchange it
    /// while the batch runs.
    pub(crate) fn batch_part<'g>(
        &self,
        g: &'g Graph,
        target: Target,
    ) -> Result<Cow<'g, Graph>, String> {
        match self.sums_apart() {
            false => Ok(Cow::Borrowed(g)),
            true => {
                let batch = frugl_autodiff::sums_of_batch(g)?;
                Ok(Cow::Owned(frugl_plan::rewrite(&batch, &[], target)))
            }
        }
    }

    /// The graphs that have the params and the states of the step: those for
    /// short rows or the further graphs of the step.
    fn same_states(&self) -> Vec<&Graph> {
        let short = self.short.iter().map(|(_, g)| g);
        short.chain(self.parts.iter().map(|p| &p.graph)).collect()
    }

    /// The other models of a run whose training step is `graph`, scheduled
    /// for `target` as `step` and laid out by `at`, with those for `rows`
    /// rows and, with `text`, those that write text. Each is laid out to
    /// run in the step's arena.
    fn others(
        &self,
        (graph, step, at): (&Graph, &KernelProgram, &Layout),
        target: Target,
        rows: Option<Replies>,
        text: bool,
    ) -> Result<Models, String> {
        let steps = target;
        // Only a step rounds the operands of its matmuls to f16.
        let target = match target.cuda() {
            true => Target::Cuda,
            false => target,
        };
        let inside = |(p, mut plan): Planned| {
            share(step, at, &p, &mut plan.layout)?;
            Ok::<_, String>((p, plan))
        };
        let waiting = waiting_in(step, at);
        let beside_cache = beside_cache(step);
        let kv = self.kv.as_ref().ok().filter(|_| text);
        let evaluates = self.evaluates();
        let mut graphs = vec![evaluates];
        graphs.extend(kv.iter().flat_map(|kv| [&kv.prefill, &kv.step]));
        let plans = frugl_plan::each(&graphs, |&g| {
            let room = match std::ptr::eq(g, evaluates) {
                true => &waiting,
                false => &beside_cache,
            };
            planned(g, target, room)
        });
        let mut plans = plans.into_iter();
        let mut next = || plans.next().transpose();
        let mut fwd = next()?.expect("the forward model has a plan");
        // Evaluation runs in the arena of the step. If that computes the
        // logits in pieces or never whole, whole ones may not fit. Only a
        // sampler without a KV cache reads them from this model. On a long text
        // the scores of attention may not fit either.
        let over = |fwd: &Planned| fwd.1.layout.transient_bytes > at.transient_bytes;
        if (self.kv.is_ok() || !text) && over(&fwd) {
            let mut loss = self.inexact.as_ref().unwrap_or(evaluates).clone();
            loss.outputs.retain(|o| o.name != LOGITS);
            let loss = frugl_plan::pieces(&loss).map_or(loss, |(g, _)| g);
            for rows in [false, true] {
                let cut = match rows {
                    true => frugl_plan::rows(&loss).map(|(g, _)| g),
                    false => Some(loss.clone()),
                };
                let Some(g) = cut.filter(|_| over(&fwd)) else {
                    continue;
                };
                // It also drops what only the logits needed.
                let mut g = frugl_plan::rewrite(&g, &[], target);
                if self.inexact.is_some() {
                    g = crate::kv::exact(&g)?;
                }
                let less = planned(&g, target, &waiting)?;
                if less.1.layout.transient_bytes < fwd.1.layout.transient_bytes {
                    fwd = less;
                }
            }
        }
        let fwd = inside(fwd)?;
        let mut short = Vec::new();
        let plans = frugl_plan::each(&self.same_states(), |g| {
            planned(&*self.batch_part(g, steps)?, steps, &waiting)
        });
        for planned in plans {
            let (p, mut plan) = planned?;
            if !share(step, at, &p, &mut plan.layout)? {
                return Err("internal error: the steps have other optimizer states".into());
            }
            short.push((p, plan));
        }
        let update = match self.sums_apart() {
            false => None,
            true => {
                let g = frugl_autodiff::update_of_sums(graph)?;
                Some(inside(planned(&g, steps, &waiting)?)?)
            }
        };
        let kv = match next()?.zip(next()?) {
            Some((pre, next)) => {
                let (pre, next) = (inside(pre)?, inside(next)?);
                same_cache(&pre.0, &pre.1.layout, &next.0, &next.1.layout)?;
                Some([pre, next])
            }
            None => None,
        };
        let rows = (rows.map(|r| self.row_programs(step, at, r, target))).transpose()?;
        Ok(Models {
            fwd,
            short,
            update,
            kv,
            rows,
        })
    }

    /// The graphs of [`Kv::rows`] for `rows` rows and their prefill and
    /// step models scheduled for `target`, laid out to run in the arena of
    /// the training step `step`, which `at` lays out.
    fn row_programs(
        &self,
        step: &KernelProgram,
        at: &Layout,
        rows: Replies,
        target: Target,
    ) -> Result<(Kv, [Planned; 2]), String> {
        let mut kv = match (&self.kv, rows.rows()) {
            (Ok(kv), 1) if kv.recurrent => kv.clone(),
            _ => self.reply_graphs(rows, target)?,
        };
        // Prompts that fill a small part of the prefill are read by the short
        // one, a few times if need be.
        if let Some(longest) = self.longest_prompt()
            && 2 * longest.next_multiple_of(crate::kv::SHORT) <= kv.chunk
            && let Some(short) = kv.short.take()
        {
            (kv.prefill, kv.chunk) = (short, crate::kv::SHORT);
        }
        let waiting = beside_cache(step);
        let program = |g| {
            let (p, mut plan) = planned(g, target, &waiting)?;
            share(step, at, &p, &mut plan.layout)?;
            Ok::<_, String>((p, plan))
        };
        let (pre, next) = (program(&kv.prefill)?, program(&kv.step)?);
        same_cache(&pre.0, &pre.1.layout, &next.0, &next.1.layout)?;
        Ok((kv, [pre, next]))
    }

    /// The graphs of [`Trainer::row_graphs`] that draw replies. On a CUDA
    /// device the step draws the tokens too, so that the logits, 19 MB for
    /// 32 replies of a model with 151,936 tokens, stay there.
    fn reply_graphs(&self, rows: Replies, target: Target) -> Result<Kv, String> {
        let draws = |g: &frugl_front::Grpo| g.agent.is_none() && g.temperature > 0.0;
        match &self.kv {
            Ok(kv) if target.cuda() && self.grpo.as_ref().is_some_and(draws) => {
                let mut kv = kv.clone();
                kv.step = crate::draw::drawing(&kv.step, self.draws().0)?;
                kv.rows(rows)
                    .map_err(|e| format!("this model cannot sample several rows at once: {e}"))
            }
            _ => self.row_graphs(rows),
        }
    }

    /// The step models for each of [`narrower`]`(rows)` rows, which read and
    /// write the caches of the first rows of `wide`, the step model for `rows`
    /// rows. A model whose memory ends after `room` bytes is left out, so
    /// the memory of a run stays as planned.
    fn live_programs(
        &self,
        wide: &Planned,
        rows: usize,
        room: u64,
        target: Target,
    ) -> Result<Vec<(usize, Planned)>, String> {
        let mut live = Vec::new();
        for n in narrower(rows) {
            let kv = self.reply_graphs(n.into(), target)?;
            let (p, mut plan) = planned(&kv.step, target, &self.waiting)?;
            beside_wide(&p, &mut plan.layout, &wide.0, &wide.1.layout)?;
            if rows_end(&plan.layout) <= room {
                live.push((n, (p, plan)));
            }
        }
        Ok(live)
    }

    /// Compiles the models that sample, for `device`, to run on their own
    /// with [`Trainer::sample_from`], or loads them from the cache. They are
    /// the programs that [`crate::plan_sampling`] plans, with the same
    /// memory plans, so their arena has no room for optimizer state. A
    /// Metal or CUDA sampler also gets the greedy and draw models of
    /// [`Kv`], if their steps can be queued ahead (see
    /// [`Sampler::overlap`]). They store the
    /// params as `weights`. Calls `compiling` just before it
    /// compiles models that are not in the cache.
    pub fn build_sampler(
        &self,
        opts: &COptions,
        device: Device,
        weights: Weights,
        compiling: impl FnOnce(),
    ) -> Result<Sampler, String> {
        self.build_models(opts, device, weights, None, None, Box::new(compiling))
    }

    /// As [`Trainer::build_sampler`], with models that run `rows` rows at
    /// once, each with its own KV cache, for
    /// [`Trainer::sample_rows_from`]. Their arena holds the params once and
    /// `rows` caches. They have no greedy model, so at temperature 0 the
    /// host picks each token. The longest prompt has `longest` tokens. A model
    /// that samples [`Trainer::in_turn`] gets what [`Trainer::build_sampler`]
    /// builds.
    pub fn build_row_sampler(
        &self,
        opts: &COptions,
        device: Device,
        weights: Weights,
        rows: impl Into<Replies>,
        longest: usize,
        compiling: impl FnOnce(),
    ) -> Result<Sampler, String> {
        if self.in_turn() {
            return self.build_sampler(opts, device, weights, compiling);
        }
        let kv = self.prompt_graphs(rows, longest)?;
        self.build_models(opts, device, weights, Some(kv), None, Box::new(compiling))
    }

    /// As [`Trainer::build_sampler`], with models that run `rows` rows at
    /// once beside the others, for [`Trainer::with_rows`]. They read the
    /// same params, and their caches and working memory come after all
    /// the memory of the others, so either can run without changing what
    /// the other's cache holds. Without them for fewer than 2 rows, a
    /// recurrent model or one that reads pictures.
    pub fn build_serving_sampler(
        &self,
        opts: &COptions,
        device: Device,
        weights: Weights,
        rows: usize,
        compiling: impl FnOnce(),
    ) -> Result<Sampler, String> {
        let kv = match rows {
            0 | 1 => None,
            _ => self.row_graphs(rows).ok(),
        };
        self.build_models(opts, device, weights, None, kv, Box::new(compiling))
    }

    fn build_models(
        &self,
        opts: &COptions,
        device: Device,
        weights: Weights,
        rows: Option<Kv>,
        beside: Option<Kv>,
        compiling: Compiling,
    ) -> Result<Sampler, String> {
        check_device(device)?;
        let plan = match &rows {
            Some(kv) => plan_models(&self.fwd, &Ok(kv.clone()), device.target(), weights)?,
            None => plan_models(&self.fwd, &self.kv, device.target(), weights)?,
        };
        let (mut models, mut layouts) =
            self.sampler_models(plan, device, weights, rows.is_some())?;
        let mut more = Fewer::default();
        // Experts on the disk come for all rows at once, whatever the rows share.
        if let Some(kv) = rows.as_ref().filter(|_| self.sampling_memory.is_none()) {
            more = self.plan_fewer(kv, &models, &layouts, device.target(), weights)?;
            if let Some((p, layout)) = more.short.take() {
                models.push(p);
                layouts.push(layout);
            }
        }
        let beside = match beside {
            Some(kv) => Some(self.plan_beside(kv, &models, &layouts, device.target(), weights)?),
            None => None,
        };
        let names = sampler_names(&models);
        let programs = (names.iter().zip(&models).zip(&layouts)).map(|((n, p), l)| (n.0, p, l));
        let row_models = (beside.iter())
            .flat_map(|(_, models, layouts)| ROWS.iter().zip(models).zip(layouts))
            .map(|((&n, p), l)| (n, p, l));
        let fewer_models = (LIVE_ROWS.iter().zip(&more.live))
            .map(|(&n, (_, p, l))| (n, p, l))
            .chain(more.start.iter().map(|(p, l)| (START_ROWS, p, l)));
        let (lib, cached, gemm) = load(
            opts,
            device,
            false,
            0,
            &[],
            programs.chain(row_models).chain(fewer_models),
            compiling,
        )?;
        // A greedy or draw model with a kernel that runs in C cannot queue
        // steps.
        let queues = |name| {
            names.iter().any(|n| n.0 == name)
                // SAFETY: the backends give `queue` this type.
                && unsafe { lib.sym::<QueueFn>(name, "queue").is_ok() }
        };
        let overlap = queues(GREEDY);
        let mut names = names.iter();
        models.retain(|_| {
            names.next().is_some_and(|n| match n.0 {
                GREEDY => overlap,
                DRAW | SORTED => overlap && queues(n.0),
                _ => true,
            })
        });
        let mut arena_bytes = 0;
        let row_names =
            (beside.iter()).flat_map(|(_, models, _)| ROWS[..models.len()].iter().copied());
        for name in sampler_names(&models)
            .into_iter()
            .map(|n| n.0)
            .chain(row_names)
            .chain(LIVE_ROWS.into_iter().take(more.live.len()))
            .chain(more.start.iter().map(|_| START_ROWS))
        {
            arena_bytes = arena_bytes.max(lib.arena_bytes(name)?);
        }
        Ok(Sampler {
            models,
            rows,
            live: more.live.into_iter().map(|(n, p, _)| (n, p)).collect(),
            start: more.start.map(|(p, _)| p),
            beside: beside.map(|(kv, models, _)| (kv, models)),
            arena_bytes,
            cached,
            gemm,
            device,
            overlap,
            lib,
            cache: opts.cache.clone(),
        })
    }

    /// The models of `plan` with those that run beside them on `device`, and
    /// where each has its memory. `on_rows` says that they run several rows.
    fn sampler_models(
        &self,
        plan: SamplePlan,
        device: Device,
        weights: Weights,
        on_rows: bool,
    ) -> Result<(Vec<KernelProgram>, Vec<Layout>), String> {
        let plan = match self.sampling_memory.filter(|_| device == Device::Cpu) {
            None => plan.with_slots(self.experts)?,
            Some(limit) => plan.within(limit, on_rows)?,
        };
        let experts = plan.slots();
        let (mut models, mut layouts): (Vec<_>, Vec<_>) = (plan.models.into_iter())
            .map(|(_, p, plan)| (p, plan.layout))
            .unzip();
        self.check_params(&models[0])?;
        let mut more = Vec::new();
        if let ([pre, next], [a, b]) = (&models[..], &layouts[..]) {
            same_cache(pre, a, next, b)?;
            // The short prefill and the greedy and draw models, where their
            // steps may be queued ahead. Each must find the params and the
            // cache where the others keep them. The other states of the
            // greedy and draw models follow them. Models on rows have none
            // of them.
            let target = device.target();
            let mut plan = |extra: fn(&Kv) -> Option<&Graph>| {
                more.extend(plan_extra(&self.fwd, &self.kv, extra, target, weights));
            };
            if !on_rows {
                plan(|kv| kv.short.as_ref());
            }
            // The host brings experts to the GPU while a step runs, so no step
            // can be queued with them.
            if device != Device::Cpu && !on_rows && experts == 0 {
                plan(|kv| kv.greedy.as_ref());
                plan(|kv| kv.draw.as_ref());
                plan(|kv| kv.sorted.as_ref());
            }
            if experts > 0 {
                let names: Vec<_> = (pre.host.iter())
                    .map(|&b| pre.buffer(b).name.clone())
                    .collect();
                for (g, plan) in &mut more {
                    *plan = cache_tables(g, target, &names, experts).map_err(|e| e.to_string())?;
                }
            }
            more.retain(|(g, plan)| {
                places(g.persistent.iter().take(pre.persistent.len()), &plan.layout)
                    == places(&pre.persistent, a)
            });
        }
        for (g, plan) in more {
            models.push(g);
            layouts.push(plan.layout);
        }
        if experts > 0 {
            // The models share the experts, which follow what any of them has.
            let ends = (models.iter().zip(&layouts))
                .map(|(p, l)| frugl_codegen_c::arena_bytes(p, l) - l.host_bytes);
            let at = ends.max().unwrap_or(0);
            layouts.iter_mut().for_each(|l| l.host_at = at);
        }
        Ok((models, layouts))
    }

    /// The models that compute less than `models`, the prefill and the step of
    /// `kv` on rows, where they can. They find the params and the caches where
    /// `layouts` have them. One that needs more memory than `models` do is left
    /// out, so sampling takes what `frugl plan` says.
    fn plan_fewer(
        &self,
        kv: &Kv,
        models: &[KernelProgram],
        layouts: &[Layout],
        target: Target,
        weights: Weights,
    ) -> Result<Fewer, String> {
        let ([_, wide, ..], [_, at, ..]) = (models, layouts) else {
            return Ok(Fewer::default());
        };
        let dtypes = crate::sample::stored_dtypes(&self.fwd, &self.kv, weights);
        let room = layouts.iter().map(rows_end).max().unwrap_or(0);
        let program = |g: &Graph| -> Result<Option<(KernelProgram, Layout)>, String> {
            let g = crate::sample::stored(g, weights, &dtypes);
            let (p, _, plan) = prepare(&g, target).map_err(|e| e.to_string())?;
            let mut layout = plan.layout;
            beside_wide(&p, &mut layout, wide, at)?;
            Ok((rows_end(&layout) <= room).then_some((p, layout)))
        };
        let mut fewer = Fewer::default();
        if let Some(short) = &kv.short {
            fewer.short = program(short)?;
        }
        let rows = kv.step.inputs[0].ty.shape[0];
        if kv.prefill.inputs[0].ty.shape[0] > 1 {
            let one = Replies {
                prompts: 1,
                each: rows,
            };
            fewer.start = program(&self.row_graphs(one)?.prefill)?;
        }
        for n in narrower(rows) {
            if let Some((p, layout)) = program(&self.row_graphs(n)?.step)? {
                fewer.live.push((n, p, layout));
            }
        }
        Ok(fewer)
    }

    /// The bytes of the arena that [`Trainer::build_serving_sampler`] gives the
    /// models of `rows` rows for `device` with `weights`.
    pub fn serving_bytes(
        &self,
        device: Device,
        weights: Weights,
        rows: usize,
    ) -> Result<u64, String> {
        let plan = plan_models(&self.fwd, &self.kv, device.target(), weights)?;
        let (models, layouts) = self.sampler_models(plan, device, weights, false)?;
        let beside = match rows {
            0 | 1 => None,
            _ => {
                let kv = self.row_graphs(rows)?;
                Some(self.plan_beside(kv, &models, &layouts, device.target(), weights)?)
            }
        };
        let more = beside.iter().flat_map(|(_, m, l)| m.iter().zip(l));
        let ends = models.iter().zip(&layouts).chain(more);
        Ok(ends
            .map(|(p, l)| frugl_codegen_c::arena_bytes(p, l))
            .max()
            .unwrap_or(0))
    }

    /// The prefill, next-token and short prefill models of `kv`, graphs on
    /// rows, for [`Trainer::build_serving_sampler`]: their programs for
    /// `target` and their layouts, which put the params where those of `models`, which
    /// `layouts` lay out, are and the rest after all the memory of
    /// `models`.
    fn plan_beside(
        &self,
        kv: Kv,
        models: &[KernelProgram],
        layouts: &[Layout],
        target: Target,
        weights: Weights,
    ) -> Result<(Kv, Vec<KernelProgram>, Vec<Layout>), String> {
        let dtypes = crate::sample::stored_dtypes(&self.fwd, &self.kv, weights);
        let mut at = layouts[0].clone();
        at.persistent_bytes = (models.iter().zip(layouts))
            .map(|(p, l)| frugl_codegen_c::arena_bytes(p, l))
            .max()
            .unwrap_or(0);
        let program = |g: &Graph| {
            let g = crate::sample::stored(g, weights, &dtypes);
            let (p, _, mut plan) = prepare(&g, target).map_err(|e| e.to_string())?;
            share(&models[0], &at, &p, &mut plan.layout)?;
            Ok::<_, String>((p, plan.layout))
        };
        let mut planned = vec![program(&kv.prefill)?, program(&kv.step)?];
        if let Some(short) = &kv.short {
            planned.push(program(short)?);
        }
        for (p, layout) in &planned[1..] {
            same_cache(&planned[0].0, &planned[0].1, p, layout)?;
        }
        let (models, layouts) = planned.into_iter().unzip();
        Ok((kv, models, layouts))
    }

    /// Fails unless the first persistent tensors of `p` are the params of
    /// the training step, in the order of [`persistents`], which is where
    /// [`Trainer::sample_from`] writes them.
    fn check_params(&self, p: &KernelProgram) -> Result<(), String> {
        let params: Vec<_> = persistents(&self.step)
            .filter_map(|(x, ty, _)| match x {
                Persistent::Param(k) => Some((&self.step.params[k as usize].name, ty.elems())),
                Persistent::State(_) => None,
            })
            .collect();
        let kept = p.persistent.iter().map(|&b| p.buffer(b));
        let kept: Vec<_> = kept.take_while(|b| b.kind == BufKind::Param).collect();
        let same = kept.len() == params.len()
            && (kept.iter().zip(&params)).all(|(b, (name, n))| b.name == **name && b.elems == *n);
        if !same {
            return Err("internal error: the step and sampler params differ".into());
        }
        Ok(())
    }

    /// Generates text with `sampler` and `params`, such as those that
    /// [`Trainer::open_from`] gives. Each param goes into the sampler's
    /// arena a piece at a time as it is read, or as soon as it is
    /// converted, and its memory goes back, so the params are never held
    /// twice.
    pub fn sample_from(
        &self,
        sampler: &Sampler,
        params: impl Into<Params>,
        s: &Sampling,
    ) -> Result<String, String> {
        self.with_sampler(sampler, params, s.seed, |logits, cache| {
            self.decode(s, cache, logits)
        })
    }

    /// Calls `f` with the logits that the models of `sampler` give with
    /// `params`, as [`Trainer::sample_from`] loads them, and whether the
    /// models keep a KV cache. Params that `params` does not hold start
    /// from their init, drawn with `seed`.
    pub fn with_sampler<R>(
        &self,
        sampler: &Sampler,
        params: impl Into<Params>,
        seed: u64,
        f: impl FnOnce(&mut Logits, bool) -> Result<R, String>,
    ) -> Result<R, String> {
        if sampler.rows.is_some() {
            return Err("internal error: the sampler runs several rows at once".into());
        }
        let arena = self.sampler_arena(sampler, params.into(), seed)?;
        with_models(
            &sampler.lib,
            sampler.device,
            sampler.feeding_models(),
            self,
            &arena,
            f,
        )
    }

    /// As [`Trainer::with_sampler`] with a sampler that
    /// [`Trainer::build_serving_sampler`] built, and `f` also gets the
    /// models that run several rows at once beside the others, if it has
    /// them. Their caches start empty.
    pub fn with_rows<R>(
        &self,
        sampler: &Sampler,
        params: impl Into<Params>,
        seed: u64,
        f: impl FnOnce(&mut Logits, bool, Option<&mut RowModels>) -> Result<R, String>,
    ) -> Result<R, String> {
        let Some((kv, models)) = &sampler.beside else {
            return self.with_sampler(sampler, params, seed, |logits, cache| {
                f(logits, cache, None)
            });
        };
        let arena = self.sampler_arena(sampler, params.into(), seed)?;
        let models: Vec<_> = ROWS.iter().copied().zip(models).collect();
        let mut rows = RowModels::new(&sampler.lib, sampler.device, kv, &models, &arena)?;
        if let ([_, next, ..], Ok(one), Device::Cpu) =
            (&sampler.models[..], &self.kv, sampler.device)
        {
            rows.beside_one(&sampler.lib, one, next, models[1].1, &arena)?;
        }
        let models = sampler.feeding_models();
        with_models(
            &sampler.lib,
            sampler.device,
            models,
            self,
            &arena,
            |logits, cache| f(logits, cache, Some(&mut rows)),
        )
    }

    /// Generates text for every `Sampling` of `s` with `sampler`, which
    /// [`Trainer::build_row_sampler`] built, and `params`, as
    /// [`Trainer::sample_from`] loads them. It runs as many of them at
    /// once as the sampler has rows, each with its own KV cache, and gives
    /// the texts in the order of `s`. A row ends when its context is full.
    /// Params that `params` does not hold start from their init, drawn
    /// with `seed`.
    pub fn sample_rows_from(
        &self,
        sampler: &Sampler,
        params: impl Into<Params>,
        seed: u64,
        s: &[Sampling],
    ) -> Result<Vec<String>, String> {
        self.texts(s, |s, each| {
            self.sample_tokens_from(sampler, params, seed, s, each)
        })
    }

    /// As [`Trainer::sample_rows_from`], with prompts of tokens: gives
    /// `each` the tokens that each row generated and why it ended, as
    /// [`Trainer::sample_tokens`] does.
    pub fn sample_tokens_from(
        &self,
        sampler: &Sampler,
        params: impl Into<Params>,
        seed: u64,
        s: &[TokenSampling],
        mut each: impl FnMut(Vec<Sampled>) -> Result<(), String>,
    ) -> Result<(), String> {
        if self.in_turn() {
            return self.with_sampler(sampler, params, seed, |logits, cache| {
                self.decode_in_turn(s, cache, logits, &mut each)
            });
        }
        let Some(kv) = &sampler.rows else {
            return Err("internal error: the sampler runs one row".into());
        };
        self.with_row_sampler(sampler, params, seed, |logits| {
            let rows = kv.step.inputs[0].ty.shape[0];
            self.decode_rows(s, rows, &mut |f, _| logits(f).map(Next::Logits), &mut each)
        })
    }

    /// Runs `f` with the models of `sampler`, built by
    /// [`Trainer::build_row_sampler`], on `params`: a model of several
    /// rows at once, each with its own KV cache, that gives the logits of
    /// every row, one row after another (see [`Feeds`]). Fails for a
    /// sampler of one row.
    pub fn with_row_sampler<R>(
        &self,
        sampler: &Sampler,
        params: impl Into<Params>,
        seed: u64,
        f: impl FnOnce(&mut RowLogits) -> Result<R, String>,
    ) -> Result<R, String> {
        let Some(kv) = &sampler.rows else {
            return Err("internal error: the sampler runs one row".into());
        };
        let arena = self.sampler_arena(sampler, params.into(), seed)?;
        let names = sampler_names(&sampler.models).into_iter().map(|n| n.0);
        let models: Vec<_> = names.zip(&sampler.models).collect();
        let mut rows = RowModels::new(&sampler.lib, sampler.device, kv, &models, &arena)?;
        rows.add_live(&sampler.lib, sampler.device, &sampler.live, &arena)?;
        rows.start = (sampler.start.as_ref())
            .map(|p| Model::new(&sampler.lib, sampler.device, START_ROWS, p, &arena, TOKENS))
            .transpose()?;
        f(&mut |feeds| rows.logits(feeds))
    }

    /// Generates tokens for every `TokenSampling` of `s` with the models on
    /// rows of `c`, which [`Trainer::build_with_rows`] built, in the step's
    /// arena with the params of `env`, as [`Trainer::sample_tokens_from`]
    /// does with a sampler.
    pub fn sample_tokens_c(
        &self,
        c: &Compiled,
        env: &Env<f32>,
        s: &[TokenSampling],
        mut each: impl FnMut(Vec<Sampled>) -> Result<(), String>,
    ) -> Result<(), String> {
        let arena = Rc::new(Arena::new(c.arena_bytes)?);
        Model::new(&c.lib, c.device, FWD, &c.fwd, &arena, BATCH)?.write_params(&c.fwd, env)?;
        c.sample_rows(self, s, &arena, &mut each)
    }

    /// A new arena for the models of `sampler` that holds `params`, and
    /// for those that `params` does not hold, their init drawn with `seed`.
    fn sampler_arena(
        &self,
        sampler: &Sampler,
        params: Params,
        seed: u64,
    ) -> Result<Rc<Arena>, String> {
        self.check_states(&params)?;
        let arena = Rc::new(Arena::new(sampler.arena_bytes)?);
        let (name, inputs) = sampler_names(&sampler.models)[0];
        let p = &sampler.models[0];
        let mut m = Model::new(&sampler.lib, sampler.device, name, p, &arena, inputs)?;
        // The params come first, in the order of the sampler's params.
        let all: Vec<_> = persistents(&self.step)
            .map_while(|(x, ty, init)| match x {
                Persistent::Param(k) => Some((k, ty, init)),
                Persistent::State(_) => None,
            })
            .collect();
        let mut params = params;
        for s in self.logit_states() {
            // A model with a KV cache keeps other states, which start empty.
            let at =
                (p.persistent.iter().skip(all.len())).position(|&b| p.buffer(b).name == s.name);
            let i = at.ok_or_else(|| format!("internal error: no state `{}`", s.name))?;
            let x = match params.take_state(&s.name, &s.ty.shape)? {
                Some(x) => x.into_data()?.into_f32(),
                None => frugl_interp::init_tensor::<f32>(&s.ty, &s.init, 0).data,
            };
            m.write(p, all.len() + i, &x)?;
        }
        let bytes: u64 = m.persistent[..all.len()].iter().map(|&n| n as u64).sum();
        // Weights that stay in their files are not rounded.
        let cache = sampler.cache.as_deref().filter(|_| !p.keeps_experts());
        let made_from = cache.and_then(|_| self.weights_key(p, &params, all.len()));
        let kept =
            (cache.zip(made_from)).and_then(|(dir, (key, read))| Kept::new(dir, key, bytes, read));
        if (kept.as_ref()).is_some_and(|kept| kept.read(m.first_persistents(all.len()))) {
            return Ok(arena);
        }
        let mut start = Start::from(params, seed, self.stored.len());
        let mut tables = Vec::new();
        for (i, &(k, ty, init)) in all.iter().enumerate() {
            let table = p.host.iter().position(|&b| b == p.persistent[i]);
            if let Some(table) = table.filter(|_| p.keeps_experts()) {
                let name = &self.step.params[k as usize].name;
                let at = m.persistent(i).as_ptr() as usize;
                tables.push((table, Table::of(p, p.persistent[i], at, name, &mut start)?));
                continue;
            }
            let mut f = m.fill(p, i, ty.elems(), None)?;
            self.start_param(&mut start, k, ty, init, &mut f)?;
            f.finish()?;
        }
        self.finish_start(&start)?;
        if let Some(first) = tables.iter().map(|t| t.1.codes).min() {
            // Every model finds it right before the experts.
            let at = first - p.slots_bytes() as usize;
            tables.sort_by_key(|t| t.0);
            let tables = tables.into_iter().map(|t| t.1).collect();
            let experts = Experts::new(tables, p.cache);
            // SAFETY: the plan keeps these bytes of the arena for it.
            unsafe { (at as *mut Keep).write(experts.keep()) };
            *arena.experts.borrow_mut() = Some(experts);
        }
        if let Some(kept) = kept {
            // Not if the files changed while they were read.
            if self.weights_key(p, &start.params, all.len()) == made_from {
                kept.write(m.first_persistents(all.len()));
            }
        }
        drop(m);
        Ok(arena)
    }

    /// What the `n` params that model `p` of a sampler stores first are made
    /// from, as a hash, and the bytes of it, if they are all rounded from
    /// `params` in files.
    fn weights_key(&self, p: &KernelProgram, params: &Params, n: usize) -> Option<(u64, u64)> {
        let stored = || p.persistent[..n].iter().map(|&b| p.buffer(b));
        if params.len() != n || !stored().any(|b| b.dtype.is_quantized()) {
            return None;
        }
        let mut key = weights::key()?;
        for b in stored() {
            key.write(format!("{} {} {}", b.name, b.dtype, b.elems).as_bytes());
        }
        let read = params.made_from(&mut key)?;
        Some((key.0, read))
    }

    /// Trains with the compiled C step like [`Trainer::run`] does in the
    /// interpreter. The returned environment holds the trained params and
    /// optimizer state, with each int8 code as an f32.
    pub fn run_c(
        &self,
        c: &Compiled,
        o: RunOptions,
        log: impl FnMut(&crate::Log),
    ) -> Result<Run<f32>, String> {
        Ok(self.train_c(c, o, log)?.into_run())
    }

    /// Trains like [`Trainer::run_c`], but leaves the trained params and
    /// optimizer state in the step's memory, in the types the step keeps
    /// them in.
    pub fn train_c<'a>(
        &'a self,
        c: &'a Compiled,
        mut o: RunOptions,
        mut log: impl FnMut(&crate::Log),
    ) -> Result<NativeRun<'a>, String> {
        let done = o.done();
        let start = self.take_start(&mut o)?;
        self.train_start(c, o, done, start, &mut log)
    }

    /// Trains like [`Trainer::train_c`] from `params`, such as those that
    /// [`Trainer::open_from`] gives, instead of those of `o`. Each param
    /// goes into the step's memory as [`Trainer::sample_from`] loads it, so
    /// a model in a safetensors file is never held twice.
    pub fn train_from<'a>(
        &'a self,
        c: &'a Compiled,
        params: impl Into<Params>,
        o: RunOptions,
        mut log: impl FnMut(&crate::Log),
    ) -> Result<NativeRun<'a>, String> {
        let start = Start::from(params.into(), o.seed, self.stored.len());
        self.train_start(c, o, 0, Some(start), &mut log)
    }

    /// Trains like [`Trainer::train_c`] after the steps of `ck` instead of
    /// those of `o`. Its values go into the step's memory as those of
    /// [`Trainer::train_from`] do.
    pub fn resume_from<'a>(
        &'a self,
        c: &'a Compiled,
        ck: Resume,
        o: RunOptions,
        mut log: impl FnMut(&crate::Log),
    ) -> Result<NativeRun<'a>, String> {
        let (done, start) = (ck.step, self.resume_start(ck)?);
        self.train_start(c, o, done, Some(start), &mut log)
    }

    /// Trains with `o` after `done` steps from `start`, or without one from
    /// params drawn with the seed of `o`.
    fn train_start<'a>(
        &'a self,
        c: &'a Compiled,
        o: RunOptions,
        done: u64,
        start: Option<Start>,
        log: &mut dyn FnMut(&crate::Log),
    ) -> Result<NativeRun<'a>, String> {
        // A run that resumes or starts from given params sets every param
        // and state, so it draws none. Each goes into the arena as soon as
        // it is made, so the run holds at most one more tensor than the
        // arena and the values it starts from.
        let on_disk = |s: &Start| OnDisk::of(&s.params, c.disk_layout, &c.step);
        let mut stored = start.as_ref().map(on_disk).transpose()?.flatten();
        let mut engine = self.native(c, o.seed, stored.as_ref())?;
        let scale = start.as_ref().and_then(|s| s.scale);
        let mut copies = Vec::new();
        if start.is_none() {
            engine.draw(o.seed)?;
        }
        if let Some(mut start) = start {
            let piece = piece(&start.params)?;
            let brought = start.params.bring(stored.as_mut(), piece, |name, range, last, read| {
                // The rest of a download can take an hour.
                if (o.stop).is_some_and(|s| s.load(std::sync::atomic::Ordering::Relaxed)) {
                    return Err("stopped before the first step. Run the same command again to go \
                                on with the download"
                        .into());
                }
                let mut all = persistents(&self.step).enumerate();
                let is = |p| matches!(p, Persistent::Param(k) if self.step.params[k as usize].name == name);
                let (i, (_, ty, _)) = (all.find(|(_, p)| is(p.0)))
                    .ok_or_else(|| format!("the program has no param `{name}`"))?;
                let mut f = engine.fill(i, ty.elems())?;
                f.put_part(range, read)?;
                if last {
                    f.finish()?;
                }
                Ok(engine.arena.wrote.take())
            })?;
            for (i, (p, ty, init)) in persistents(&self.step).enumerate() {
                // A param from a bf16 file goes into a bf16 param as it is,
                // with no f32 copy.
                if let Persistent::Param(k) = p {
                    if brought.contains(&self.step.params[k as usize].name) {
                        continue;
                    }
                    let mut f = engine.fill(i, ty.elems())?;
                    self.start_param(&mut start, k, ty, init, &mut f)?;
                    f.finish()?;
                    continue;
                }
                let own = match p {
                    Persistent::State(k) => is_own(&self.step.states[k as usize].name),
                    Persistent::Param(_) => false,
                };
                if matches!(p, Persistent::State(k) if is_carried(&self.step.states[k as usize])) {
                    continue;
                }
                // Those of the file come after the start of the others, below.
                if let Persistent::State(k) = p
                    && !start.resumes()
                    && self.is_copy(k)
                {
                    let name = &self.step.states[k as usize].name;
                    if start.params.has_state(name) {
                        let t = self.start_value::<f32>(&mut start, p, ty, init)?;
                        copies.push((i, t.data));
                    }
                    continue;
                }
                if !start.resumes() && *init == Init::Zeros && !own {
                    // The arena is new, so it holds zeros.
                    continue;
                }
                let t = self.start_value::<f32>(&mut start, p, ty, init)?;
                engine.write(i, &t.data)?;
            }
            self.finish_start(&start)?;
        }
        // Every device starts from the params and states of the first. A
        // device that has not run reads and writes only its host memory.
        let Native {
            step,
            short,
            update,
            others,
            ..
        } = &mut engine;
        for o in others.0.iter_mut().filter(|_| c.second.is_none()) {
            for i in 0..c.step.persistent.len() {
                o.step.persistent(i).copy_from_slice(step.persistent(i));
            }
        }
        let others = others.0.iter_mut().flat_map(|o| {
            let steps = std::iter::once(&mut o.step).chain(&mut o.short);
            steps.chain(&mut o.update)
        });
        // The further graphs of a step get the values of theirs as they run.
        let short = short.iter_mut().filter(|_| self.parts.is_empty());
        let steps = (std::iter::once(step).chain(short).chain(update)).chain(others);
        for (name, v) in steps.flat_map(|m| m.scalar_names.iter().zip(&mut m.scalars)) {
            match self.values.iter().find(|x| x.0 == *name) {
                Some(x) => *v = x.1 as f32,
                None if *name == self.t => {}
                None if name == dropout::SEED => *v = dropout::run_seed(o.seed),
                None if name == MICRO => {}
                None => return Err(format!("no value for the runtime scalar `{name}`")),
            }
        }
        if let Some(s) = scale {
            engine.set_scale(s);
        }
        if self.two_parts {
            engine.cut_in_parts(&o, done)?;
        }
        if done == 0 {
            engine.parts(0, None)?;
            for (i, x) in copies {
                engine.write(i, &x)?;
            }
        }
        let wall = Instant::now();
        let (losses, times, failed) = self.train(&mut engine, &o, done, log)?;
        engine.leave();
        // A run that ended early can go on from its checkpoint.
        if let Some(stored) = stored.filter(|_| failed.is_none())
            && o.stop
                .is_none_or(|stop| !stop.load(std::sync::atomic::Ordering::Relaxed))
        {
            engine.step.arena.file.set(stored.remove());
        }
        Ok(NativeRun {
            losses,
            times,
            failed,
            wall: wall.elapsed(),
            engine,
        })
    }

    /// Writes the frozen params that the step `fit` for a page reads from the
    /// disk to `file`, each where the step reads it, and gives the other
    /// tensors that it keeps, in the order of the program. The params are
    /// those of `params`, or drawn with `seed` if it has none of that name.
    pub fn write_for_page(
        &self,
        fit: &frugl_plan::Fit,
        params: Params,
        seed: u64,
        file: &std::fs::File,
    ) -> Result<Vec<Vec<u8>>, String> {
        let (p, layout) = (&fit.program, &fit.plan.layout);
        let mut arena = Arena::mapped(layout.host_bytes as usize, true)?;
        // SAFETY: the mapping is new, so nothing refers to its pages.
        unsafe { sys::lay_on_disk(arena.ptr, arena.bytes, file) }
            .map_err(|e| format!("cannot write the weights: {}", crate::io_message(&e)))?;
        arena.disk_at = Some(0);
        let arena = Rc::new(arena);
        let mut start = Start::from(params, seed, self.stored.len());
        let tensors: Vec<_> = persistents(&self.step).collect();
        let waits = |i: usize| p.host.contains(&p.persistent[i]);
        let mut own: Vec<Vec<u8>> = (0..tensors.len())
            .map(|i| match waits(i) {
                true => Vec::new(),
                false => vec![0; p.buffer(p.persistent[i]).bytes() as usize],
            })
            .collect();
        let fill = |i: usize, own: &mut [Vec<u8>]| {
            let b = p.buffer(p.persistent[i]);
            let at = layout.of(p.persistent[i]).1 as usize;
            // SAFETY: the tensor lies in the mapping or in its own vector. One
            // `Fill` at a time refers to its bytes.
            let out = unsafe {
                let start = match waits(i) {
                    true => arena.ptr.add(at),
                    false => own[i].as_mut_ptr(),
                };
                std::slice::from_raw_parts_mut(start, b.bytes() as usize)
            };
            Fill {
                name: b.name.clone(),
                dtype: b.dtype,
                elems: b.elems,
                out,
                at: 0,
                x: Vec::new(),
                leaves: waits(i).then(|| Leaves {
                    arena: arena.clone(),
                    at,
                    to_gpu: None,
                }),
                left: [0; 2],
                failed: Ok(()),
            }
        };
        let piece = piece(&start.params)?;
        let brought = start.params.bring(None, piece, |name, range, last, read| {
            let is =
                |t| matches!(t, Persistent::Param(k) if self.step.params[k as usize].name == name);
            let i = (tensors.iter().position(|t| is(t.0)))
                .ok_or_else(|| format!("the program has no param `{name}`"))?;
            let mut f = fill(i, &mut own);
            f.put_part(range, read)?;
            if last {
                f.finish()?;
            }
            Ok(arena.wrote.take())
        })?;
        for (i, &(what, ty, init)) in tensors.iter().enumerate() {
            if let Persistent::Param(k) = what
                && brought.contains(&self.step.params[k as usize].name)
            {
                continue;
            }
            let mut f = fill(i, &mut own);
            match what {
                Persistent::Param(k) => self.start_param(&mut start, k, ty, init, &mut f)?,
                _ => f.put(Piece::F32(
                    &self.start_value::<f32>(&mut start, what, ty, init)?.data,
                )),
            }
            f.finish()?;
        }
        self.finish_start(&start)?;
        let mut i = 0..;
        own.retain(|_| !waits(i.next().unwrap()));
        Ok(own)
    }

    /// Generates text with the compiled forward model, like
    /// [`Trainer::sample`] does in the interpreter.
    pub fn sample_c(&self, c: &Compiled, env: &Env<f32>, s: &Sampling) -> Result<String, String> {
        let arena = Rc::new(Arena::new(c.arena_bytes)?);
        // The models of sampling keep their params where the forward model
        // does.
        Model::new(&c.lib, c.device, FWD, &c.fwd, &arena, BATCH)?.write_params(&c.fwd, env)?;
        c.sample(self, s, &arena)
    }

    /// The loss and the logits of the compiled forward model on `batch`,
    /// with the params of `env`, like [`Trainer::forward`] in the
    /// interpreter. After [`Trainer::add_short_steps`] the compiled model may
    /// only evaluate, on shorter rows and without logits.
    pub fn forward_c(
        &self,
        c: &Compiled,
        env: &Env<f32>,
        batch: &Batch,
    ) -> Result<(f64, Vec<f32>), String> {
        self.check_batch(batch, 1)?;
        let arena = Rc::new(Arena::new(c.arena_bytes)?);
        let mut fwd = Model::new(&c.lib, c.device, FWD, &c.fwd, &arena, BATCH)?;
        fwd.write_params(&c.fwd, env)?;
        let out = fwd.logits()?;
        let int = |v: &[f64]| v.iter().map(|&x| x as i32).collect::<Vec<_>>();
        let f32s = |v: &[f64]| v.iter().map(|&x| x as f32).collect::<Vec<_>>();
        let (mask, adv) = (f32s(&batch.mask()), f32s(&batch.adv()));
        let reward = f32s(&batch.reward());
        let beside = self.beside(&batch.idx, &[])?;
        let loss = fwd.run_batch(
            &int(&batch.idx),
            &int(&batch.tgt),
            &mask,
            [&adv, &reward],
            &[],
            &beside,
        )?;
        Ok((loss, fwd.output_data(out).to_vec()))
    }

    /// The models of a run with `seed`: the step model, with its params
    /// unset, and the forward model, which runs in the same arena on its
    /// params. `stored` holds the weights on the disk.
    fn native<'a>(
        &'a self,
        c: &'a Compiled,
        seed: u64,
        stored: Option<&OnDisk>,
    ) -> Result<Native<'a>, String> {
        let arena = Rc::new(Arena::to_train(
            c.arena_bytes,
            c.device,
            &c.step,
            c.disk_at,
            stored,
        )?);
        let inputs: Vec<&str> = match self.columns.is_empty() {
            true => BATCH.to_vec(),
            false => self.columns.iter().map(|c| c.0.as_str()).collect(),
        };
        // Each device's memory is made on a thread that runs on it.
        let mut others = Others(Vec::new());
        if !c.copies.is_empty() {
            let (p, rows) = (&c.programs(), self.shape[0] * self.shape[1]);
            let inputs = &inputs[..];
            let made: Vec<_> = std::thread::scope(|s| {
                let jobs: Vec<_> = (c.copies.iter().enumerate())
                    .map(|(i, lib)| s.spawn(move || Replica::new(p, inputs, rows, lib, i + 1)))
                    .collect();
                jobs.into_iter().map(joined).collect()
            });
            // Those that were made are freed on their GPU.
            let mut failed = Ok(());
            for (i, r) in made.into_iter().enumerate() {
                match r {
                    Ok(r) => others.0.push(r),
                    Err(e) => failed = failed.and(Err(on_device(i + 1, e))),
                }
            }
            failed?;
        }
        let update = (c.update.as_ref())
            .map(|p| Model::new(&c.lib, c.device, UPDATE, p, &arena, &[]))
            .transpose()?;
        let mut engine = Native {
            t: self,
            c,
            step: Model::new(&c.lib, c.device, STEP, &c.step, &arena, &inputs)?,
            short: (CUTS.iter().zip(&c.short))
                .map(|(name, p)| Model::new(&c.lib, c.device, name, p, &arena, &inputs))
                .collect::<Result<_, _>>()?,
            update,
            fwd: Model::new(&c.lib, c.device, FWD, &c.fwd, &arena, &inputs)?,
            arena,
            tokens: TokenBuffers::new(self.shape[0] * self.shape[1]),
            seed,
            named: Named::default(),
            last: f64::NAN,
            others,
            rounds: 0,
            timed: (0, 0),
            sharing: None,
            exchanged: 0,
            parts: None,
        };
        if c.exchange {
            engine.share()?;
        }
        if c.second.is_some() {
            engine.connect();
        }
        Ok(engine)
    }
}

impl Compiled {
    /// A hash of the step's code with its compiler and flags, or 0 if frugl runs
    /// it without a compiler.
    pub fn code(&self) -> u64 {
        match &self.lib {
            Library::Loaded(lib) => lib.code,
            Library::Own(_) | Library::Vulkan(_) => 0,
        }
    }

    /// Loads the models that write text now if a run with `o` writes text
    /// between its steps, so that an error there loses no training. On an
    /// NVIDIA GPU they compile while the step trains.
    pub fn load_text(&self, t: &Trainer, o: &RunOptions) -> Result<(), String> {
        let between = o.sample.is_some() || (t.grpo.is_some() && t.one_row());
        match &self.text {
            Some(text) if between && self.device == Device::Cpu => text.get().map(drop),
            _ => Ok(()),
        }
    }

    /// Generates tokens for every `TokenSampling` of `s` with the models on
    /// rows in `arena`, which holds the params, as
    /// [`Trainer::sample_tokens_c`] does. A model that samples
    /// [`Trainer::one_row`] generates one after another.
    fn sample_rows(
        &self,
        t: &Trainer,
        s: &[TokenSampling],
        arena: &Rc<Arena>,
        each: &mut Each,
    ) -> Result<(), String> {
        if t.one_row() {
            return self.on_one(t, arena, |logits, cache| {
                t.decode_in_turn(s, cache, logits, each)
            });
        }
        let mut on = self.row_models(arena)?;
        t.decode_rows(s, on.rows(), &mut |f, draws| on.next(f, draws), each)
    }

    /// Runs `f` with the models on rows in `arena`, which holds the params.
    fn with_rows(&self, arena: &Rc<Arena>, f: &mut OnRows) -> Result<(), String> {
        let mut on = self.row_models(arena)?;
        let at_once = (on.rows(), on.widths());
        f(at_once, &mut |feeds| on.logits(feeds))
    }

    /// The models on rows in `arena`, which holds the params.
    fn row_models(&self, arena: &Rc<Arena>) -> Result<RowModels<'_>, String> {
        let Some((kv, [pre, next])) = &self.rows else {
            return Err("internal error: the step was built without models on rows".into());
        };
        let models = [(PREFILL_ROWS, pre), (NEXT_ROWS, next)];
        let mut on = RowModels::new(&self.lib, self.device, kv, &models, arena)?;
        on.add_live(&self.lib, self.device, &self.live, arena)?;
        Ok(on)
    }

    /// Generates text with the models of [`Kv`], or with the forward model
    /// if there are none, in `arena`, which holds the params.
    fn sample(&self, t: &Trainer, s: &Sampling, arena: &Rc<Arena>) -> Result<String, String> {
        self.on_one(t, arena, |logits, cache| t.decode(s, cache, logits))
    }

    /// Calls `f` as [`with_models`] does, with the models of [`Kv`] or the
    /// forward model.
    fn on_one<R>(
        &self,
        t: &Trainer,
        arena: &Rc<Arena>,
        f: impl FnOnce(&mut Logits, bool) -> Result<R, String>,
    ) -> Result<R, String> {
        let models = match &self.kv {
            Some(kv) => kv.as_slice(),
            None => std::slice::from_ref(&self.fwd),
        };
        let lib = match &self.text {
            Some(text) => text.get()?,
            None => &self.lib,
        };
        with_models(lib, self.device, models, t, arena, f)
    }
}

/// Calls `f` with `models` of `lib` as a model that predicts tokens: the
/// prefill and next-token models of [`Kv`], with or without its short
/// prefill and its greedy model, or the forward model alone, named as
/// [`sampler_names`] names them, and whether they keep a KV cache. They run
/// in `arena`, which holds the params.
fn with_models<R>(
    lib: &Library,
    device: Device,
    models: &[KernelProgram],
    t: &Trainer,
    arena: &Rc<Arena>,
    f: impl FnOnce(&mut Logits, bool) -> Result<R, String>,
) -> Result<R, String> {
    if models.len() == 1 {
        let (name, inputs) = sampler_names(models)[0];
        let mut m = Model::new(lib, device, name, &models[0], arena, inputs)?;
        return m.forward_logits(t, f);
    }
    f(&mut Decoder::new(lib, device, models, t, arena)?, true)
}

/// The names of the prefill, step and short prefill models on rows.
const ROWS: [&str; 3] = [PREFILL_ROWS, NEXT_ROWS, SHORT_ROWS];

/// The prefill, step and short prefill models of [`Kv::rows`], which run
/// several rows at once, each with its own KV cache, in an arena that
/// holds the params.
pub struct RowModels<'a> {
    kv: &'a Kv,
    /// Each model and where it gives its logits: the prefill, the step and
    /// the short prefill, if there is one.
    models: Vec<(Model<'a>, usize)>,
    /// The step model of one row in the same arena, if the caches can be
    /// copied, and the caches.
    one: Option<(Model<'a>, Vec<Shared>)>,
    /// The step models for fewer rows, which read the caches of the first of
    /// them: the rows, the model and where it gives its logits, the fewest
    /// rows first.
    live: Vec<(usize, Model<'a>, usize)>,
    /// The prefill of one row that fills the caches of all rows.
    start: Option<Model<'a>>,
    /// The tensors of the caches among the persistent ones of the step.
    caches: std::ops::Range<usize>,
    /// Where the cache of each row is, among those of all rows.
    at: Vec<usize>,
}

/// A cache with its place among the persistent tensors of the step of one
/// row and of the step on rows.
type Shared = (usize, usize, Cache);

/// The tokens of each row that a call of the short prefill on rows, if
/// there is one, and of the prefill computes.
#[derive(Copy, Clone, Debug)]
pub struct Widths {
    pub short: Option<usize>,
    pub chunk: usize,
}

impl Widths {
    /// The width of the prefill that reads windows with at most `most` new
    /// tokens: the short one if it reads them in one call.
    fn of(&self, most: usize) -> usize {
        self.short.filter(|&s| most <= s).unwrap_or(self.chunk)
    }

    /// The tokens that a prefill of windows with at most `most` new tokens
    /// computes in each row, however few of them the row has.
    pub fn computed(&self, most: usize) -> usize {
        most.next_multiple_of(self.of(most))
    }
}

impl<'a> RowModels<'a> {
    /// The named prefill, step and short prefill `models` of `lib`, those
    /// of `kv`, in `arena`, with empty caches.
    fn new(
        lib: &'a Library,
        device: Device,
        kv: &'a Kv,
        models: &[(&'static str, &KernelProgram)],
        arena: &Rc<Arena>,
    ) -> Result<RowModels<'a>, String> {
        let mut out = Vec::new();
        for &(name, p) in models {
            let m = Model::new(lib, device, name, p, arena, TOKENS)?;
            let logits = m.logits()?;
            out.push((m, logits));
        }
        out[0].0.clear_states(models[0].1);
        let next = models[1].1;
        let params = (next.persistent.iter())
            .filter(|&&b| next.buffer(b).kind == BufKind::Param)
            .count();
        Ok(RowModels {
            kv,
            models: out,
            one: None,
            live: Vec::new(),
            start: None,
            caches: params..next.persistent.len(),
            at: Vec::new(),
        })
    }

    /// Adds the step models `live` for fewer rows, in the arena of the others.
    fn add_live(
        &mut self,
        lib: &'a Library,
        device: Device,
        live: &[(usize, KernelProgram)],
        arena: &Rc<Arena>,
    ) -> Result<(), String> {
        for (name, (n, p)) in LIVE_ROWS.into_iter().zip(live) {
            let m = Model::new(lib, device, name, p, arena, TOKENS)?;
            let logits = m.logits()?;
            self.live.push((*n, m, logits));
        }
        Ok(())
    }

    /// Lets [`RowModels::copy`] copy between the rows, whose step is `many`,
    /// and the cache of the models of one row of `kv`, whose step is `next`.
    /// It copies nothing if a cache does not lie as its graph has it.
    fn beside_one(
        &mut self,
        lib: &'a Library,
        kv: &Kv,
        next: &KernelProgram,
        many: &KernelProgram,
        arena: &Rc<Arena>,
    ) -> Result<(), String> {
        let rows = self.rows();
        let find = |p: &KernelProgram, c: &Cache, rows: usize| {
            let bytes = (rows * c.blocks * c.positions * c.bytes) as u64;
            (p.persistent.iter()).position(|&b| {
                let b = p.buffer(b);
                b.name == c.name && b.bytes() == bytes
            })
        };
        let caches = kv.caches().into_iter();
        let places: Option<Vec<_>> = caches
            .map(|c| Some((find(next, &c, 1)?, find(many, &c, rows)?, c)))
            .collect();
        let states = |p: &KernelProgram| {
            let state = |b: &&_| p.buffer(**b).kind != BufKind::Param;
            p.persistent.iter().filter(state).count()
        };
        if let Some(places) = places
            && [next, many].iter().all(|p| states(p) == places.len())
        {
            let one = Model::new(lib, Device::Cpu, NEXT, next, arena, TOKENS)?;
            self.one = Some((one, places));
        }
        Ok(())
    }

    /// Whether [`RowModels::copy`] copies the caches: on the CPU.
    pub fn copies(&self) -> bool {
        self.one.is_some()
    }

    /// Copies what the cache of row `r` holds at the positions `at` to the
    /// cache of the models of one row, or with `to_row` the other way. The
    /// bytes stay the same. A cache that holds only the last positions (see
    /// [`Kv::window`]) is copied whole, since `at` may go around its slots and
    /// the next token reads keys from before `at`. The other side then has
    /// read as many tokens as this one, and goes back no further.
    pub fn copy(&mut self, r: usize, at: Range<usize>, to_row: bool) {
        let Some((one, places)) = &mut self.one else {
            return;
        };
        let many = &mut self.models[1].0;
        for (i, k, c) in places {
            let block = c.positions * c.bytes;
            let row = &mut many.persistent(*k)[r * c.blocks * block..][..c.blocks * block];
            let at = match c.window {
                true => 0..block,
                false => at.start * c.bytes..at.end * c.bytes,
            };
            for (a, b) in (one.persistent(*i).chunks_mut(block)).zip(row.chunks_mut(block)) {
                match to_row {
                    true => b[at.clone()].copy_from_slice(&a[at.clone()]),
                    false => a[at.clone()].copy_from_slice(&b[at.clone()]),
                }
            }
        }
    }

    /// The rows that run at once.
    pub fn rows(&self) -> usize {
        self.kv.step.inputs[0].ty.shape[0]
    }

    /// The tokens that the prefills read at once.
    pub fn widths(&self) -> Widths {
        Widths {
            short: self.models.get(2).map(|_| crate::kv::SHORT),
            chunk: self.kv.chunk,
        }
    }

    /// Runs the models on what each row is fed and gives the logits of
    /// each row's next token, one row after another. The short prefill
    /// reads the windows when no row reads more tokens than it does at
    /// once. A prefill with one row for all replies to a prompt reads the
    /// window of the first, which has to be that of the others.
    pub fn logits(&mut self, feeds: Feeds) -> Result<Vec<f64>, String> {
        match self.next(feeds, &[])? {
            Next::Logits(l) => Ok(l),
            Next::Tokens(_) => Err("internal error: a model drew without a draw".into()),
        }
    }

    /// As [`RowModels::logits`], or the tokens of the rows of [`Feeds::Live`]
    /// if the step model draws them (see [`crate::draw::drawing`]) and
    /// `draws` has the draw and the temperature of each.
    fn next(&mut self, feeds: Feeds, draws: &[(f64, f64)]) -> Result<Next, String> {
        if let Feeds::Live(l) = feeds {
            return self.live_next(l, draws);
        }
        self.at.clear();
        let mut each = 1;
        let k = match feeds {
            Feeds::Windows(w) => {
                each = self.rows() / self.kv.prefill.inputs[0].ty.shape[0];
                if w.chunks(each).any(|w| w.iter().any(|x| *x != w[0])) {
                    return Err("internal error: the replies have different prompts".into());
                }
                let mut w: Vec<_> = w.iter().step_by(each).copied().collect();
                self.read_start(&mut w)?;
                let most = w.iter().map(|(w, from)| w.len() - from).max().unwrap_or(0);
                let widths = self.widths();
                let width = widths.of(most);
                let k = if widths.short == Some(width) { 2 } else { 0 };
                for r in row_chunks(width, self.kv.recurrent, &w) {
                    let m = &mut self.models[k].0;
                    m.run_tokens(&r.idx, &r.pos, &r.from, None, &[], &[])?;
                }
                k
            }
            Feeds::Next(n) => {
                let idx: Vec<i32> = n.iter().map(|x| x.0 as i32).collect();
                let pos: Vec<i32> = n.iter().map(|x| x.1 as i32).collect();
                let draws = vec![0.0; 2 * idx.len()];
                self.models[1]
                    .0
                    .run_tokens(&idx, &pos, &[], None, &[], &draws)?;
                1
            }
            Feeds::Live(_) => unreachable!("returned above"),
        };
        let (m, out) = &self.models[k];
        let out = m.output_data(*out);
        let mut all = Vec::with_capacity(out.len() * each);
        for row in out.chunks(out.len() / (self.rows() / each)) {
            for _ in 0..each {
                all.extend(row.iter().map(|&v| v as f64));
            }
        }
        Ok(Next::Logits(all))
    }

    /// Reads what the windows `w` all start with once for all rows, if there is
    /// enough of it, and counts it as held by their caches.
    fn read_start(&mut self, w: &mut [(&[u32], usize)]) -> Result<(), String> {
        let (Some(m), &[(first, from), ..]) = (&mut self.start, &*w) else {
            return Ok(());
        };
        // Each row still reads its last token for its logits.
        let same = w.iter().fold(first.len(), |n, (x, _)| {
            shared(&first[..n], x).min(x.len() - 1)
        });
        if w.iter().any(|x| x.1 != from) || same < from + crate::kv::SHORT {
            return Ok(());
        }
        for r in row_chunks(self.kv.chunk, false, &[(&first[..same], from)]) {
            m.run_tokens(&r.idx, &r.pos, &r.from, None, &[], &[])?;
        }
        w.iter_mut().for_each(|x| x.1 = same);
        Ok(())
    }

    /// What the step model of the fewest rows that holds the rows `l` (see
    /// [`Feeds::Live`]) gives for them. A row whose cache lies after those
    /// that the model reads first moves to the place of a row that ended.
    fn live_next(
        &mut self,
        l: &[(usize, u32, usize)],
        draws: &[(f64, f64)],
    ) -> Result<Next, String> {
        let all = self.rows();
        if self.at.is_empty() {
            self.at = (0..all).collect();
        }
        let k = self.live.iter().position(|m| m.0 >= l.len());
        let rows = k.map_or(all, |k| self.live[k].0);
        let mut free = vec![true; rows];
        for &(r, ..) in l {
            if let Some(f) = free.get_mut(self.at[r]) {
                *f = false;
            }
        }
        let mut free = (0..rows).filter(|&i| free[i]);
        for &(r, ..) in l {
            if self.at[r] >= rows {
                let to = free.next().expect("the model holds the rows");
                let next = &mut self.models[1].0;
                for i in self.caches.clone() {
                    next.move_part(i, all, to, self.at[r])?;
                }
                self.at[r] = to;
            }
        }
        // The place of a row that ended reads token 0 at the last position, so
        // it keeps the start of its text.
        let last = l.iter().map(|x| x.2 as i32).max().unwrap_or(0);
        let (mut idx, mut pos) = (vec![0; rows], vec![last; rows]);
        for &(r, token, p) in l {
            (idx[self.at[r]], pos[self.at[r]]) = (token as i32, p as i32);
        }
        let mut with = vec![0.0; 2 * rows];
        for (&(r, ..), &(u, temperature)) in l.iter().zip(draws) {
            let at = 2 * self.at[r];
            (with[at], with[at + 1]) = (crate::draw::below_one(u), temperature as f32);
        }
        let (out, m) = match k {
            Some(k) => (self.live[k].2, &mut self.live[k].1),
            None => (self.models[1].1, &mut self.models[1].0),
        };
        m.run_tokens(&idx, &pos, &[], None, &[], &with)?;
        let token = m.outputs.iter().position(|o| o.0 == crate::draw::TOKEN);
        if let Some(token) = token.filter(|_| !draws.is_empty()) {
            // Only the tokens come from the GPU and not the logits.
            let out = m.output_data(token);
            let of = |&(r, ..): &(usize, u32, usize)| {
                u32::try_from(out[self.at[r]].to_bits() as i32).map_err(|_| NOT_NUMBERS.into())
            };
            return l
                .iter()
                .map(of)
                .collect::<Result<_, String>>()
                .map(Next::Tokens);
        }
        let out = m.output_data(out);
        let width = out.len() / rows;
        let of = |&(r, ..): &(usize, u32, usize)| &out[self.at[r] * width..][..width];
        let all = l.iter().flat_map(of).map(|&v| v as f64).collect();
        Ok(Next::Logits(all))
    }
}

/// The models of [`Kv`] in one arena, which holds the params and the KV
/// cache that they share.
struct Decoder<'a> {
    prefill: Model<'a>,
    next: Model<'a>,
    /// The model that feeds itself, if `models` had it.
    greedy: Option<Feeding<'a>>,
    /// The model that feeds itself and draws its tokens, if `models` had
    /// it.
    draw: Option<Feeding<'a>>,
    /// As `draw`, for draws with `top_p` or `min_p` but no `top_k`.
    sorted: Option<Feeding<'a>>,
    /// The prefill of [`crate::kv::SHORT`] tokens, if `models` had it, and
    /// where it gives its logits.
    short: Option<(Model<'a>, usize)>,
    /// Where the prefill and next-token models give their logits.
    outs: [usize; 2],
    /// The tokens of a prefill.
    idx: Vec<i32>,
    /// The context of a [`Kv::recurrent`] model.
    recurrent: Option<usize>,
    /// The persistent tensors of `next` that [`Predict::save`] copies.
    running: Vec<usize>,
    /// The copies, by slot, each with the tensors in the order of `running`.
    saved: Vec<Vec<Vec<u8>>>,
    /// The persistent tensors of `next` that hold the KV cache and how
    /// their bytes lie, if [`Predict::park`] copies them: on the CPU, for a
    /// model that is not recurrent and reads no n-grams.
    caches: Vec<(usize, Cache)>,
    /// The copies of the cache, by slot: the first positions of each block
    /// of each tensor, or the slots of a window that have been written, in
    /// the order of `caches`. An empty slot has none.
    parked: Vec<Vec<Vec<u8>>>,
    /// The pictures among the tokens, if the model reads any.
    shown: Option<Shown>,
    /// The n-grams of the tokens, if the model reads them.
    grams: Option<grams::Reader<'a>>,
    /// The persistent tensors of `next` that hold the params.
    params: Vec<usize>,
    /// What the step graph is, for [`Predict::key`].
    kv: &'a Kv,
    /// [`Loaded::code`] of the library and what multiplies its matrices.
    code: (u64, String),
}

impl<'a> Decoder<'a> {
    fn new(
        lib: &'a Library,
        device: Device,
        models: &[KernelProgram],
        t: &'a Trainer,
        arena: &Rc<Arena>,
    ) -> Result<Decoder<'a>, String> {
        let kv = t.kv.as_ref().map_err(Clone::clone)?;
        let names = sampler_names(models);
        let model = |k: usize| {
            let (name, inputs) = names[k];
            Model::new(lib, device, name, &models[k], arena, inputs)
        };
        let (mut prefill, next) = (model(0)?, model(1)?);
        prefill.clear_states(&models[0]);
        let (mut greedy, mut draw, mut sorted, mut short) = (None, None, None, None);
        for k in 2..models.len() {
            let m = model(k)?;
            match names[k].0 {
                GREEDY => greedy = Some(Feeding::new(lib, GREEDY, m, &models[k])?),
                DRAW => draw = Some(Feeding::new(lib, DRAW, m, &models[k])?),
                SORTED => sorted = Some(Feeding::new(lib, SORTED, m, &models[k])?),
                _ => {
                    let out = m.logits()?;
                    short = Some((m, out));
                }
            }
        }
        let caches = match device {
            Device::Cpu if t.grams()?.is_none() => kv.caches(),
            _ => Vec::new(),
        };
        let held = |c: &Cache| {
            let size = c.blocks * c.positions * c.bytes;
            (0..models[1].persistent.len()).find(|&i| {
                models[1].buffer(models[1].persistent[i]).name == c.name
                    && next.persistent[i] == size
            })
        };
        let places: Vec<usize> = caches.iter().filter_map(held).collect();
        // A cache that is not found as its graph has it is not copied.
        let caches = match places.len() == caches.len() {
            true => places.into_iter().zip(caches).collect(),
            false => Vec::new(),
        };
        Ok(Decoder {
            caches,
            parked: Vec::new(),
            outs: [prefill.logits()?, next.logits()?],
            prefill,
            next,
            greedy,
            draw,
            sorted,
            short,
            idx: vec![0; kv.chunk],
            recurrent: kv.recurrent.then_some(t.shape[1]),
            running: (models[1].persistent.iter().enumerate())
                .filter(|&(_, &b)| {
                    let b = models[1].buffer(b);
                    b.kind != BufKind::Param && crate::kv::saved(&b.name)
                })
                .map(|(i, _)| i)
                .collect(),
            saved: Vec::new(),
            shown: Shown::of(&kv.step),
            grams: t.grams()?.map(grams::Reader::new),
            params: (models[1].persistent.iter().enumerate())
                .filter(|&(_, &b)| models[1].buffer(b).kind == BufKind::Param)
                .map(|(i, _)| i)
                .collect(),
            kv,
            code: match lib {
                Library::Loaded(lib) => (lib.code, lib.matrices()),
                Library::Own(programs) => (0, programs.1.clone()),
                Library::Vulkan(_) => (0, String::new()),
            },
        })
    }
}

/// Makes `to`, which holds the first `from` bytes of `block`, hold all of
/// them and take no more memory.
fn keep(to: &mut Vec<u8>, from: usize, block: &[u8]) {
    to.truncate(from);
    to.reserve_exact(block.len() - from);
    to.extend_from_slice(&block[from..]);
    to.shrink_to_fit();
}

impl Predict for Decoder<'_> {
    fn logits(&mut self, feed: Feed) -> Result<Vec<f64>, String> {
        let (m, out) = match feed {
            Feed::Window(ctx, from) => {
                if let Some(grams) = &mut self.grams {
                    grams.window(ctx, from);
                }
                let chunk = self.idx.len();
                let short = self.short.as_ref().map(|_| crate::kv::SHORT);
                let mut last = chunk;
                for (width, start, pos) in Kv::reads(chunk, short, self.recurrent, from, ctx.len())
                {
                    let idx = &mut self.idx[..width];
                    idx.fill(0);
                    for (d, &k) in idx.iter_mut().zip(&ctx[start..]) {
                        *d = k as i32;
                    }
                    let m = match &mut self.short {
                        _ if width == 1 => &mut self.next,
                        Some((m, _)) if width < chunk => m,
                        _ => &mut self.prefill,
                    };
                    let grams = match &mut self.grams {
                        Some(grams) => {
                            grams.fill(start, width)?;
                            &grams.values[..]
                        }
                        None => &[],
                    };
                    m.run_tokens(
                        idx,
                        &[pos as i32],
                        &[start as i32],
                        self.shown.as_mut(),
                        grams,
                        &[],
                    )?;
                    last = width;
                }
                match &self.short {
                    _ if last == 1 => (&self.next, self.outs[1]),
                    Some((m, out)) if last < chunk => (m, *out),
                    _ => (&self.prefill, self.outs[0]),
                }
            }
            Feed::Next(k, pos) => {
                let shown = self.shown.as_mut();
                let grams = match &mut self.grams {
                    Some(grams) => {
                        grams.next(k, pos);
                        grams.fill(pos, 1)?;
                        &grams.values[..]
                    }
                    None => &[],
                };
                (self.next).run_tokens(
                    &[k as i32],
                    &[pos as i32],
                    &[pos as i32],
                    shown,
                    grams,
                    &[],
                )?;
                (&self.next, self.outs[1])
            }
        };
        Ok(m.output_data(out).iter().map(|&v| v as f64).collect())
    }

    fn show(&mut self, placed: &[Placed]) -> Result<(), String> {
        pictures::show(&mut self.shown, placed)
    }

    fn save(&mut self, slot: usize) -> Result<bool, String> {
        if self.running.is_empty() {
            return Ok(false);
        }
        if self.saved.len() <= slot {
            self.saved.resize_with(slot + 1, Vec::new);
        }
        let copy = &mut self.saved[slot];
        copy.resize_with(self.running.len(), Vec::new);
        for (to, &i) in copy.iter_mut().zip(&self.running) {
            to.clear();
            to.extend_from_slice(self.next.bytes(i));
        }
        if let Some(grams) = &mut self.grams {
            grams.save(slot);
        }
        Ok(true)
    }

    fn restore(&mut self, slot: usize) -> Result<(), String> {
        for (from, &i) in self.saved[slot].iter().zip(&self.running) {
            self.next.persistent(i).copy_from_slice(from);
        }
        if let Some(grams) = &mut self.grams {
            grams.restore(slot);
        }
        Ok(())
    }

    fn keep_saves(&mut self, slots: &[usize]) {
        crate::sample::free_others(&mut self.saved, slots);
        if let Some(grams) = &mut self.grams {
            grams.keep_saves(slots);
        }
    }

    fn parks(&self, n: usize, top: usize) -> usize {
        let bytes = |c: &Cache| c.blocks * c.bytes * c.held(n, top);
        let held: usize = self.caches.iter().map(|(_, c)| bytes(c)).sum();
        // The states that a conversation of a recurrent model saves with it.
        let states = match (self.recurrent, held) {
            (None, _) | (_, 0) => 0,
            _ => self.running.iter().map(|&i| self.next.bytes(i).len()).sum(),
        };
        held + crate::generate::most_saves(true) * states
    }

    fn park(&mut self, slot: usize, from: usize, n: usize, top: usize) -> Result<(), String> {
        let Decoder {
            parked,
            caches,
            next,
            ..
        } = self;
        if parked.len() <= slot {
            parked.resize_with(slot + 1, Vec::new);
        }
        let blocks = caches.iter().map(|(_, c)| c.blocks).sum();
        parked[slot].resize_with(blocks, Vec::new);
        let mut copies = parked[slot].iter_mut();
        for (i, c) in caches.iter() {
            // New positions may be in any slot of a window.
            let from = if c.window { 0 } else { from.min(c.positions) };
            let n = c.held(n, top);
            for (block, to) in (next.persistent(*i).chunks(c.positions * c.bytes)).zip(&mut copies)
            {
                if to.len() < from * c.bytes || from > n {
                    return Err(format!(
                        "internal error: slot {slot} does not hold {from} positions of a cache"
                    ));
                }
                keep(to, from * c.bytes, &block[..n * c.bytes]);
            }
        }
        Ok(())
    }

    fn fetch(&mut self, slot: usize, n: usize) -> Result<(), String> {
        let Decoder {
            parked,
            caches,
            next,
            ..
        } = self;
        let mut copies = parked.get(slot).into_iter().flatten();
        for (i, c) in caches.iter() {
            for block in next.persistent(*i).chunks_mut(c.positions * c.bytes) {
                let copy = copies.next();
                let bytes = match copy {
                    Some(copy) if c.window => copy.len(),
                    _ => n.min(c.positions) * c.bytes,
                };
                let Some(from) = copy.filter(|f| bytes <= f.len()) else {
                    return Err(format!(
                        "internal error: slot {slot} does not hold {n} positions of a cache"
                    ));
                };
                block[..bytes].copy_from_slice(&from[..bytes]);
            }
        }
        Ok(())
    }

    fn free(&mut self, slot: usize) {
        if let Some(copy) = self.parked.get_mut(slot) {
            *copy = Vec::new();
        }
    }

    fn key(&mut self) -> Option<u64> {
        self.held()?;
        let mut key = crate::weights::key()?;
        // The kernels of a C step are in `code`, and those that frugl runs
        // itself follow from the graph. A GEMM on another number of threads can
        // round in another way.
        key.write(format!("{:?} {} {:?}", self.code, threads(), self.kv).as_bytes());
        let params: Vec<&[u8]> = self.params.iter().map(|&i| self.next.bytes(i)).collect();
        key.write(&crate::shelf::sum_of(&params).to_le_bytes());
        Some(key.0)
    }

    fn held(&mut self) -> Option<crate::Held<'_>> {
        // Each tensor is one of these, or the bytes would not be all.
        let whole: Vec<&(usize, Cache)> = self.caches.iter().filter(|c| !c.1.window).collect();
        let known = self.params.len() + whole.len() + self.running.len();
        if self.caches.is_empty() || known != self.next.persistent.len() {
            return None;
        }
        let at: Vec<usize> = whole.iter().map(|c| c.0).collect();
        let mut all = self
            .next
            .persistents(at.iter().chain(&self.running).copied());
        let running = all.split_off(at.len());
        let blocks = whole.into_iter().zip(all);
        Some(crate::Held {
            blocks: blocks
                .flat_map(|((_, c), all)| {
                    let blocks = all.chunks_mut(c.positions * c.bytes);
                    blocks.map(|b| (c.bytes, b))
                })
                .collect(),
            state: running.iter().map(|r| r.len()).sum(),
            running,
            saved: &mut self.saved,
        })
    }

    fn copy(&mut self, slot: usize) -> Option<crate::Held<'_>> {
        let state = self.running.iter().map(|&i| self.next.bytes(i).len()).sum();
        let mut copies = self.parked.get_mut(slot)?.iter_mut();
        let (mut blocks, mut running) = (Vec::new(), Vec::new());
        for (i, c) in &self.caches {
            for copy in copies.by_ref().take(c.blocks) {
                match c.window {
                    // A window that is not full yet has fewer bytes.
                    true => running.push((i, copy.get_mut(..c.positions * c.bytes)?)),
                    false => blocks.push((c.bytes, &mut copy[..])),
                }
            }
        }
        // The last state of a recurrent model is a saved one.
        if self.recurrent.is_some() {
            running.clear();
        }
        // As in `running` of the model.
        running.sort_by_key(|r| r.0);
        Some(crate::Held {
            blocks,
            running: running.into_iter().map(|r| r.1).collect(),
            state,
            saved: &mut self.saved,
        })
    }

    /// With the greedy model at temperature 0, or with the draw or sorted
    /// model for a draw that it makes (see [`crate::draw`]), keeps
    /// [`AHEAD`] steps queued on the GPU, so that the step of a token
    /// starts as soon as the one before it ends, and not after the host
    /// has read that token.
    fn steps(
        &mut self,
        token: u32,
        pos: usize,
        classes: usize,
        draw: &Draw,
        rng: &mut Rng,
        steps: usize,
        each: &mut dyn FnMut(u32) -> bool,
    ) -> Result<(), String> {
        // A position past the cache fails in the step that reaches it.
        let fits = |f: &Option<Feeding>| f.as_ref().is_some_and(|f| pos + steps <= f.context);
        let drawn = draw.temperature > 0.0;
        let queues = match drawn {
            false => fits(&self.greedy),
            true if crate::draw::sorts(draw) => fits(&self.sorted),
            true => crate::draw::makes(draw) && fits(&self.draw),
        };
        if !queues {
            return host_steps(self, token, pos, classes, draw, rng, steps, each);
        }
        // The steps draw with the values that the host would take.
        let mut ahead_rng = Rng(rng.0);
        let draws: Vec<f32> = match drawn {
            true => (0..steps)
                .map(|_| crate::draw::below_one(ahead_rng.uniform()))
                .collect(),
            false => Vec::new(),
        };
        let mut ahead = Ahead::start(self, token, pos, classes, drawn.then_some((draw, &draws)));
        let mut queued = 0;
        for done in 0..steps {
            while queued < steps.min(done + AHEAD) {
                ahead.queue()?;
                queued += 1;
            }
            let k = ahead.finish()?;
            if drawn {
                rng.uniform();
            }
            if !each(k) {
                // A step that fed this token may run. Its token is not
                // used, but its failure is still one.
                return ahead.drain();
            }
        }
        Ok(())
    }
}

/// How many steps of the greedy or draw model [`Decoder::steps`] keeps
/// queued.
/// With two, the GPU has the next step when it ends one, and the host
/// learns each token one step later.
pub(crate) const AHEAD: usize = 2;

/// A model of [`Kv`] that feeds itself, the greedy or the draw model, and
/// the memory through which the host starts a run of its steps and reads
/// their tokens.
struct Feeding<'a> {
    m: Model<'a>,
    queue: QueueFn,
    finish: QueueFn,
    error: ErrorFn,
    /// The states `idx`, `pos` and [`CLASSES`], of one i32 each.
    idx: *mut i32,
    pos: *mut i32,
    classes: *mut i32,
    /// The state [`PICKED`], of `context` i32s.
    picked: *mut i32,
    context: usize,
    /// True if the steps run on a copy of the arena in device memory, as
    /// CUDA steps do. The host then finds in `idx` the token that a step
    /// picked, once it has waited for the step.
    copied: bool,
    /// The persistent tensors [`DRAWN`], or [`SORTS`], and [`UNIFORM`] of
    /// the draw or sorted model.
    draws: Option<(usize, usize)>,
}

impl<'a> Feeding<'a> {
    /// The model `m` named `name` of program `p` in `lib`.
    fn new(
        lib: &Library,
        name: &str,
        mut m: Model<'a>,
        p: &KernelProgram,
    ) -> Result<Feeding<'a>, String> {
        let mut state = |name: &str, elems: Option<usize>| {
            let i = (p.persistent.iter()).position(|&b| {
                let b = p.buffer(b);
                b.name == name && b.dtype == DType::I32 && elems.is_none_or(|n| b.elems == n)
            });
            let i = i.ok_or_else(|| format!("internal error: the model has no `{name}`"))?;
            let bytes = m.persistent(i);
            Ok::<_, String>((bytes.as_mut_ptr().cast::<i32>(), bytes.len() / 4))
        };
        let (idx, pos) = (state("idx", Some(1))?.0, state("pos", Some(1))?.0);
        let classes = state(CLASSES, Some(1))?.0;
        let (picked, context) = state(PICKED, None)?;
        let at = |name: &str| (p.persistent.iter()).position(|&b| p.buffer(b).name == name);
        let draws = at(DRAWN).or_else(|| at(SORTS)).zip(at(UNIFORM));
        // SAFETY: the backends give `queue`, `finish` and `error` this type.
        unsafe {
            Ok(Feeding {
                queue: lib.sym(name, "queue")?,
                finish: lib.sym(name, "finish")?,
                error: lib.sym(name, "error")?,
                copied: m.arena.device_copy.get().is_some(),
                draws,
                m,
                idx,
                pos,
                classes,
                picked,
                context,
            })
        }
    }
}

/// A run of steps of the greedy or draw model, some of them queued on the
/// GPU or running there while the host goes on.
///
/// This type owns the rule that makes that safe: the host never writes
/// memory that a queued or running step reads, and nothing else runs in
/// the arena meanwhile. It holds because:
///
/// - Steps are queued only through [`Ahead::queue`], and an `Ahead` waits
///   for all of its steps before it goes away: [`Ahead::drain`] on the
///   ways out that report a failure, and `Drop` on every other one, such as
///   an error or a panic in the caller. So when [`Ahead::start`] runs,
///   no step is queued, and it is the only place where the host writes to
///   the arena: the token, the position, the number of classes, what the
///   draw model draws with and the step status.
/// - After that, each step reads the token and the position that the step
///   before it wrote, on the GPU. The command queue runs the steps in the
///   order they were queued, one after another.
/// - The host only reads while steps are queued: the slot of
///   [`PICKED`] of a step that is done, which later steps do not write
///   since each writes the slot of its own position, and the step status,
///   which a kernel only ever sets to a failure. A CUDA step works on
///   the arena's copy in device memory, and waiting for it brings its
///   token and the status to the host.
/// - An `Ahead` borrows the whole [`Decoder`], so the prefill and
///   next-token models, which share the arena and would write their inputs
///   and the cache into it, cannot run while it lives. Dropping the greedy
///   or draw model calls its `release`, which also waits for queued steps
///   before the GPU lets go of the arena.
struct Ahead<'d, 'a> {
    g: &'d mut Feeding<'a>,
    /// The other models of the arena.
    _idle: (
        [&'d mut Model<'a>; 2],
        Option<&'d mut Model<'a>>,
        [Option<&'d mut Feeding<'a>>; 2],
    ),
    /// The position that the oldest queued step feeds, or the next step
    /// if none is queued.
    pos: usize,
    /// How many steps are queued or running.
    queued: usize,
}

impl<'d, 'a> Ahead<'d, 'a> {
    /// Sets the greedy model of `d`, or with `draws` its draw or sorted
    /// model, to feed `token` at `pos` in its next step and to pick from
    /// the first `classes` tokens. `draws` has the draw and the values
    /// that the steps from `pos` on draw with, one for each.
    fn start(
        d: &'d mut Decoder<'a>,
        token: u32,
        pos: usize,
        classes: usize,
        draws: Option<(&Draw, &[f32])>,
    ) -> Ahead<'d, 'a> {
        let Decoder {
            prefill,
            next,
            greedy,
            draw,
            sorted,
            short,
            ..
        } = d;
        let (g, other) = match draws {
            None => (greedy, [draw, sorted]),
            Some((d, _)) if crate::draw::sorts(d) => (sorted, [greedy, draw]),
            Some(_) => (draw, [greedy, sorted]),
        };
        let g = g.as_mut().expect("the model of the steps");
        // SAFETY: no step is queued here (see the type), so the host may write.
        // `Feeding::new` got the pointers from the model's states of one i32,
        // which lie in the arena that the model keeps. An arena starts with a
        // header.
        unsafe {
            *g.idx = token as i32;
            *g.pos = pos as i32;
            *g.classes = classes as i32;
            // The step status is the first int of the arena. Each queued
            // step leaves it alone unless it fails.
            *g.m.arena.ptr.cast::<c_int>() = 0;
        }
        if let (Some((draw, values)), Some((params, uniform))) = (draws, g.draws) {
            floats(g.m.persistent(params)).copy_from_slice(&crate::draw::params(draw));
            floats(g.m.persistent(uniform))[pos..pos + values.len()].copy_from_slice(values);
        }
        Ahead {
            g,
            _idle: (
                [prefill, next],
                short.as_mut().map(|s| &mut s.0),
                other.map(Option::as_mut),
            ),
            pos,
            queued: 0,
        }
    }

    /// Queues the next step.
    fn queue(&mut self) -> Result<(), String> {
        if self.pos + self.queued >= self.g.context {
            return Err("internal error: a step past the end of the cache".into());
        }
        // SAFETY: the function is one of the model's, whose arena this is.
        failure(unsafe { (self.g.queue)(self.g.m.arena.ptr.cast()) })?;
        self.queued += 1;
        Ok(())
    }

    /// Waits for the oldest queued step and gives the token it picked.
    /// The step status may already hold the failure of a later step that
    /// runs. That fails this step too, one token early, so a failure is
    /// never reported late or lost.
    fn finish(&mut self) -> Result<u32, String> {
        assert!(self.queued > 0, "no step is queued");
        let m = self.g.m.arena.ptr.cast();
        // SAFETY: as in `queue`.
        let gpu = unsafe { (self.g.finish)(m) };
        self.queued -= 1;
        self.pos += 1;
        failure(gpu)?;
        // SAFETY: as in `queue`.
        failure(unsafe { (self.g.error)(m) })?;
        // SAFETY: `queue` takes only positions below `context`, the length of
        // `picked`.
        let slot = unsafe { self.g.picked.add(self.pos - 1) };
        if self.g.copied {
            // The step wrote its slot on the device. The host's slot gets
            // the token from `idx`, which the wait brought along.
            // SAFETY: both are aligned i32s in the arena. Steps that still run
            // write to the device's copy of it.
            unsafe { slot.write(self.g.idx.read()) };
        }
        // SAFETY: the step of this slot is done and later ones write others.
        Ok(unsafe { slot.read() } as u32)
    }

    /// Waits for every queued step and gives the first failure.
    fn drain(&mut self) -> Result<(), String> {
        let mut all = Ok(());
        while self.queued > 0 {
            all = all.and(self.finish().map(|_| ()));
        }
        all
    }
}

impl Drop for Ahead<'_, '_> {
    fn drop(&mut self) {
        let _ = self.drain();
    }
}

/// The f32 values of the persistent tensor `bytes`.
fn floats(bytes: &mut [u8]) -> &mut [f32] {
    // SAFETY: any four bytes are an f32.
    let (before, floats, after) = unsafe { bytes.align_to_mut() };
    assert!(before.is_empty() && after.is_empty(), "not a tensor of f32");
    floats
}

/// The failure that step status `e` stands for.
fn failure(e: c_int) -> Result<(), String> {
    match e {
        0 => Ok(()),
        1 => Err("the C step failed: a token index is out of range".into()),
        2 => Err("the C step failed on the GPU".into()),
        3 => Err(
            "a weight or an activation is too large for matmuls in f16, which hold values up to \
             65504. The step stopped before it changed the model. Run the same command again \
             with --matmul f32 at its end. If the program has `allow store f16 for \
             activations`, take that out"
                .into(),
        ),
        4 => Err(PEER_FAILED.into()),
        5 => Err(GRAD_TOO_LARGE.into()),
        6 => Err("the C step failed: the computer has no memory left".into()),
        e => Err(format!("the C step failed with error {e}")),
    }
}

/// Whether `devices` devices of `device` add up the sums of the gradients
/// themselves, and not the host: CUDA ones, up to `FRUGL_CUDA_DEVICES` of
/// `frugl_cuda.h`.
fn exchanges(devices: usize, device: Device) -> bool {
    let cuda = matches!(device, Device::Cuda | Device::CudaEmulated);
    cuda && (2..=8).contains(&devices)
}

/// The pinned host memory where `devices` GPUs add up the sums of the
/// gradients of `step`: one copy of the sums for each GPU, none for one GPU
/// or more than 8. The GPUs take no memory for it.
pub fn exchange_bytes(step: &Graph, devices: usize) -> u64 {
    if !exchanges(devices, Device::Cuda) {
        return 0;
    }
    let sums = (step.states.iter()).filter(|s| frugl_autodiff::is_sum(s));
    devices as u64 * sums.map(|s| s.ty.bytes()).sum::<u64>()
}

/// The failure of a step whose gradients f16 does not hold with their scale.
const GRAD_TOO_LARGE: &str = "a gradient is too large for matmuls in f16, which hold values up to \
     65504, or not a number. The step stopped before it changed the model. Train with --matmul f32";

/// The error of a step that stopped since one on another GPU failed.
const PEER_FAILED: &str = "the step stopped since one on another GPU failed";

/// Checks that this machine can run the kernels of `device`.
fn check_device(device: Device) -> Result<(), String> {
    match device {
        Device::Metal => check_metal(),
        Device::Cuda => check_cuda(),
        Device::Vulkan => check_vulkan().map(drop),
        Device::Cpu | Device::CudaEmulated => Ok(()),
    }
}

/// Fails unless the next-token model `next` reads the KV cache where the
/// prefill model `pre` writes it.
fn same_cache(
    pre: &KernelProgram,
    pre_layout: &Layout,
    next: &KernelProgram,
    next_layout: &Layout,
) -> Result<(), String> {
    if places(&pre.persistent, pre_layout) != places(&next.persistent, next_layout) {
        return Err("internal error: the prefill and step models differ".into());
    }
    Ok(())
}

/// Where `layout` puts each of `buffers`.
fn places<'b>(
    buffers: impl IntoIterator<Item = &'b BufferId>,
    layout: &Layout,
) -> Vec<(Region, u64)> {
    buffers.into_iter().map(|&b| layout.of(b)).collect()
}

/// The names and inputs of the models of a [`Sampler`]. Of the models
/// after the prefill and next-token models, the short prefill is the one
/// with inputs. Of those without them, the sorted model has a state
/// [`SORTS`], the draw model a state [`UNIFORM`] and the greedy model
/// neither.
fn sampler_names(models: &[KernelProgram]) -> Vec<(&'static str, &'static [&'static str])> {
    let [_, _, more @ ..] = models else {
        return vec![(FWD, BATCH)];
    };
    let has = |p: &KernelProgram, name| (p.persistent.iter()).any(|&b| p.buffer(b).name == name);
    let more = more.iter().map(|p| match p.inputs.is_empty() {
        true if has(p, SORTS) => (SORTED, &[][..]),
        true if has(p, UNIFORM) => (DRAW, &[][..]),
        true => (GREEDY, &[][..]),
        false => (SHORT, TOKENS),
    });
    [(PREFILL, TOKENS), (NEXT, TOKENS)]
        .into_iter()
        .chain(more)
        .collect()
}

/// `g` with its params stored as `weights`, and the program and plan of it
/// that [`with_graph`] runs on `device`.
pub(crate) fn plan_once(
    g: &Graph,
    device: Device,
    weights: Weights,
) -> Result<(Cow<'_, Graph>, KernelProgram, Plan), String> {
    let g = stored(g, weights, &weights.dtypes(&[g]));
    let (p, _, plan) = prepare(&g, device.target()).map_err(|e| e.to_string())?;
    Ok((g, p, plan))
}

/// Runs a graph on the values of its inputs, in order, and gives its output.
pub(crate) type RunGraph<'a> = dyn FnMut(&[Values]) -> Result<Vec<f32>, String> + 'a;

/// Compiles `g` for `device` and calls `f` with what runs it with `params`, all
/// of which it needs, stored as `weights`.
pub(crate) fn with_graph<R>(
    g: &Graph,
    mut params: Params,
    opts: &COptions,
    device: Device,
    weights: Weights,
    compiling: Compiling,
    f: impl FnOnce(&mut RunGraph) -> Result<R, String>,
) -> Result<R, String> {
    check_device(device)?;
    let (g, p, plan) = plan_once(g, device, weights)?;
    let (lib, ..) = load(
        opts,
        device,
        false,
        0,
        &[],
        [(ONCE, &p, &plan.layout)].into_iter(),
        compiling,
    )?;
    let arena = Rc::new(Arena::new(lib.arena_bytes(ONCE)?)?);
    let names: Vec<&str> = g.inputs.iter().map(|i| i.name.as_str()).collect();
    let mut m = Model::new(&lib, device, ONCE, &p, &arena, &names)?;
    for (i, (x, ty, _)) in persistents(&g).enumerate() {
        let Persistent::Param(k) = x else { break };
        let mut to = m.fill(&p, i, ty.elems(), None)?;
        params
            .need(&g.params[k as usize].name, &ty.shape)?
            .store(&mut to)?;
        to.finish()?;
    }
    f(&mut |inputs| {
        let data: Vec<Input> = inputs.iter().map(Input::from).collect();
        m.run(&data)?;
        Ok(m.output_data(0).to_vec())
    })
}

/// What to call just before a step compiles. The functions that take one from
/// outside are short and pass it on in a box: a program that calls them would
/// else compile all that they call again, for each closure.
pub(crate) type Compiling<'a> = Box<dyn FnOnce() + 'a>;

/// Emits `models`, each a name, a program and its memory layout, for
/// `device` and compiles them into one library, or loads it from the
/// cache, with `copies` copies of it (see [`Loaded::open_with`]). With
/// [`COptions::own_kernels`] it prepares them to run in frugl. The
/// steps send the sums of their gradients, the persistent tensors `sums`, to
/// the other devices if that is not empty (see
/// [`frugl_codegen_cuda::emit_sending`]). `f16_matmuls` is
/// [`Trainer::f16_matmuls`]. Gives the library, whether it came from the
/// cache and the GEMM of its C. Calls `compiling` just before it compiles.
fn load<'p>(
    opts: &COptions,
    device: Device,
    f16_matmuls: bool,
    copies: usize,
    sums: &[usize],
    models: impl Iterator<Item = (&'static str, &'p KernelProgram, &'p Layout)>,
    compiling: impl FnOnce(),
) -> Result<(Library, bool, GemmLib), String> {
    let models: Vec<_> = models.collect();
    // A step on several devices needs copies of a library.
    if opts.own_kernels && device == Device::Cpu && copies == 0 {
        let (gemm_lib, blas) = match opts.portable_gemm {
            true => (GemmLib::Portable, None),
            false => own::gemm()?,
        };
        let programs = own::Programs::new(&models, threads(), blas);
        return Ok((Library::Own(programs), false, gemm_lib));
    }
    if device == Device::Vulkan {
        compiling();
        let programs = vulkan::Programs::new(&models, jobs())?;
        return Ok((Library::Vulkan(programs), false, GemmLib::Portable));
    }
    let names: Vec<_> = models.iter().map(|m| m.0).collect();
    // The C of a CUDA step runs no GEMM.
    let portable = opts.portable_gemm || device == Device::Cuda;
    // Finding the CBLAS library runs `cc` several times, which takes longer
    // than everything else that a step in the cache needs. A step that was
    // compiled with the library an earlier run found, and that still loads
    // with it, needs no other answer.
    let remembered = (opts.cache.as_deref())
        .filter(|_| !portable)
        .and_then(GemmLib::remembered);
    if let (Some(gemm_lib), Some(dir)) = (remembered, &opts.cache) {
        let flags = (gemm_lib.compile_flags(), gemm_lib.link_flags());
        let key = sources(
            opts,
            device,
            f16_matmuls,
            &models,
            sums,
            &gemm_lib,
            &flags,
            None,
        )?
        .key;
        let path = kept(dir, key);
        if path.exists()
            && let Ok(mut lib) = Loaded::open_with(&path, copies)
        {
            sys::touch(&path);
            lib.find_pools(&names);
            lib.code = key;
            return Ok((Library::Loaded(lib), true, gemm_lib));
        }
    }
    let nvrtc = match device {
        Device::Cuda => cuda_tools()?,
        _ => None,
    };
    // A step that has to compile does so with the CBLAS library that the
    // search most likely finds. If it finds another, the step compiles again.
    let mut gemm_lib = match portable {
        true => GemmLib::Portable,
        false => match GemmLib::likely(opts.cache.as_deref()) {
            Some(likely) => {
                // `found` below waits for the answer, or searches itself.
                let search = || drop(GemmLib::from_env());
                let _ = std::thread::Builder::new().spawn(search);
                likely
            }
            None => GemmLib::from_env()?,
        },
    };
    let mut compiling = Some(compiling);
    let (mut built, key) = loop {
        let found = || portable || GemmLib::from_env().as_ref() == Ok(&gemm_lib);
        let flags = (gemm_lib.compile_flags(), gemm_lib.link_flags());
        let Sources { files, mut cc, key } = sources(
            opts,
            device,
            f16_matmuls,
            &models,
            sums,
            &gemm_lib,
            &flags,
            nvrtc,
        )?;
        let kept = opts.cache.as_ref().map(|d| kept(d, key));
        // One that does not load compiles again: an update of cuBLAS or of a
        // CBLAS library can remove the file that it links to.
        let old = (kept.as_ref().filter(|path| path.exists() && found()))
            .and_then(|path| Some((path, Loaded::open_with(path, copies).ok()?)));
        let built = match old {
            Some((path, lib)) => {
                // Mark it as used, so that pruning keeps it longer.
                sys::touch(path);
                Ok((lib, true))
            }
            None => {
                if let Some(compiling) = compiling.take() {
                    compiling();
                }
                let lib = compile(&files, &cc, kept.as_deref(), copies, &found).or_else(|e| {
                    let once = !matches!(cc.halves, Some(Halves::Nvcc));
                    if once || e.starts_with(NOT_LOADED) || !found() {
                        return Err(e);
                    }
                    let _ = crate::tell(&format!(
                        "note: the host code did not compile next to the kernels, so one nvcc \
                         compiles both now, which takes longer. The error was: {e}"
                    ));
                    cc.halves = None;
                    compile(&files, &cc, kept.as_deref(), copies, &found)
                });
                let lib = lib.map_err(|e| {
                    let nvcc = cc.program == "nvcc" && !e.starts_with(NOT_LOADED);
                    match nvcc.then(old_toolkit).flatten() {
                        Some(old) => format!("{old} The error was: {e}"),
                        None => e,
                    }
                });
                if let Some(dir) = &opts.cache {
                    prune(dir, "step-", ".so", CACHE_KEEP);
                }
                lib.map(|lib| (lib, false))
            }
        };
        if found() {
            break (built?, key);
        }
        gemm_lib = GemmLib::from_env()?;
    };
    if let Some(dir) = opts.cache.as_ref().filter(|_| !portable) {
        gemm_lib.remember(dir);
    }
    built.0.find_pools(&names);
    built.0.code = key;
    Ok((Library::Loaded(built.0), built.1, gemm_lib))
}

/// What to do about the `nvcc` on the `PATH` if it is older than the oldest
/// one that frugl was tested with, for a step that it did not compile.
fn old_toolkit() -> Option<String> {
    let out = Command::new("nvcc").arg("--version").output().ok()?;
    let text = String::from_utf8_lossy(&out.stdout);
    let version = text.split("release ").nth(1)?.split(',').next()?;
    let major: u32 = version.split('.').next()?.parse().ok()?;
    (major < 13).then(|| {
        format!(
            "frugl supports the CUDA toolkit from version 13.0 and the `nvcc` on the PATH is \
             {version}. Install a newer toolkit or take this one off the PATH. Without a toolkit \
             frugl uses NVIDIA's Python packages, which the guide shows how to install."
        )
    })
}

/// How the error of a library starts that compiled and does not load.
const NOT_LOADED: &str = "cannot load the C step";

/// Where the cache `dir` keeps the library with the key `key`.
fn kept(dir: &Path, key: u64) -> PathBuf {
    dir.join(format!("step-{key:016x}.so"))
}

/// What a library of models compiles from.
struct Sources<'a> {
    /// The name and text of each file.
    files: Vec<(String, String)>,
    cc: Compiler<'a>,
    /// A hash of the compiler, its flags, the processor and the files, which
    /// names the library in the cache.
    key: u64,
}

/// The files of `models` for `device` with the GEMM `gemm_lib`, whose
/// compile and link flags are `gemm_flags`, and the compiler for them. A
/// CUDA step compiles with `nvrtc`, or without it with `nvcc`. Its steps
/// send the persistent tensors `sums` as [`load`] says.
#[allow(clippy::too_many_arguments)]
fn sources<'a>(
    opts: &COptions,
    device: Device,
    f16_matmuls: bool,
    models: &[(&'static str, &KernelProgram, &Layout)],
    sums: &[usize],
    gemm_lib: &GemmLib,
    gemm_flags: &'a (Vec<String>, Vec<String>),
    nvrtc: Option<&'static Nvrtc>,
) -> Result<Sources<'a>, String> {
    let mut files = Vec::new();
    let gemm = if *gemm_lib == GemmLib::Portable {
        GemmKernel::Reference
    } else {
        opts.gpu_gemm
    };
    let check = models.iter().all(|m| m.0 == CHECK);
    let models = models.iter().map(|&(name, p, layout)| {
        let opts = Options {
            name: name.to_string(),
            emit_main: false,
            driver_scalars: Vec::new(),
            // Without -O2 the headers take longest, so one file is fastest.
            split: (!check).then(|| split_bytes(device, cfg!(target_os = "linux"))),
        };
        (p, layout, opts)
    });
    if device == Device::Cpu {
        let models: Vec<_> = models.collect();
        let watched = |name: &str| opts.profile && (name == STEP || CUTS.contains(&name));
        let source = match &models[..] {
            [(p, layout, opts)] if check => emit_on_threads(p, layout, opts),
            models => emit_library(models, watched),
        };
        files = source.map_err(|e| e.0)?.files;
    } else {
        let models: Vec<_> = models.collect();
        // The code of a step with a hundred thousand kernels takes a while.
        let all = frugl_plan::each(&models, |(p, layout, opts)| match device {
            Device::Metal => frugl_codegen_metal::emit_with(p, layout, opts, gemm),
            _ => {
                let name = opts.name.as_str();
                let sends = match name == STEP || CUTS.contains(&name) {
                    true => sums,
                    false => &[],
                };
                let widen = widen(name, f16_matmuls);
                frugl_codegen_cuda::emit_sending(p, layout, opts, widen, sends)
            }
        });
        for ((p, ..), src) in models.iter().zip(all) {
            for mut f in src.map_err(|e| e.0)?.files {
                // `Arena::to_train` lays these weights in a file.
                if p.disk > 0 && f.0 == "frugl_cuda.h" {
                    f.1.insert_str(0, "#define FRUGL_CUDA_FILE\n");
                }
                if !files.contains(&f) {
                    files.push(f);
                }
            }
        }
    }
    if !check && shares_gemms(device, gemm_lib, &files) {
        files.push((GEMM_FILE.0.to_string(), GEMM_FILE.1.to_string()));
    }
    let cc = if device == Device::Cuda {
        match nvrtc {
            None => Compiler {
                program: "nvcc",
                first: &[],
                compile: frugl_codegen_cuda::NVCC_FLAGS.to_vec(),
                link: frugl_codegen_cuda::NVCC_LINK_FLAGS.to_vec(),
                halves: Some(Halves::Nvcc),
            },
            Some(nvrtc) => {
                let mut link = vec!["-shared"];
                link.extend(nvrtc.link.iter().map(String::as_str));
                link.extend(["-ldl", "-lm"]);
                Compiler {
                    program: CC,
                    first: &[],
                    compile: vec!["-fPIC"],
                    link,
                    halves: Some(Halves::Nvrtc(nvrtc)),
                }
            }
        }
    } else {
        c_compiler(device, check, gemm_flags)
    };

    let key = key_of(&cc, &files);
    Ok(Sources { files, cc, key })
}

/// How `cc` compiles a step for `device` with a GEMM of these compile and link
/// flags.
fn c_compiler(
    device: Device,
    check: bool,
    gemm_flags: &(Vec<String>, Vec<String>),
) -> Compiler<'_> {
    // The check of a step runs once, so compiling it takes longest. So it does
    // for emulated CUDA, which only tests run, and only on small models.
    let emulated = device == Device::CudaEmulated;
    let level = match check {
        true => "-O0",
        false if emulated => "-O1",
        false => "-O2",
    };
    let mut compile = vec!["-std=c99", level, "-fPIC", "-ffp-contract=off"];
    // arm64 always has NEON, so only x86-64 needs flags for its vectors.
    // Without them the C of a test is the same on every processor, so
    // ccache has it for each machine of CI.
    if cfg!(target_arch = "x86_64") && !emulated {
        compile.extend(vector_flags(cfg!(windows)));
    }
    compile.extend(frugl_codegen_c::LOOP_FLAGS);
    compile.push(frugl_codegen_c::CHUNK_FLAG);
    compile.extend(gemm_flags.0.iter().map(String::as_str));
    let mut link = vec!["-shared"];
    link.extend(gemm_flags.1.iter().map(String::as_str));
    if device == Device::Metal {
        compile.extend(frugl_codegen_metal::COMPILE_FLAGS);
        link.extend(frugl_codegen_metal::LINK_FLAGS);
    }
    if cfg!(windows) {
        // The step then needs no DLL of the compiler to load.
        link.extend(["-static", "-pthread"]);
    }
    link.push("-lm");
    Compiler {
        program: CC,
        first: match device {
            Device::CudaEmulated => frugl_codegen_cuda::EMULATE_FLAGS,
            _ => &[],
        },
        compile,
        link,
        halves: None,
    }
}

/// A hash of the compiler, its flags, the processor and the files.
fn key_of(cc: &Compiler, files: &[(String, String)]) -> u64 {
    let mut key = Fnv::default();
    key.write(cc.program.as_bytes());
    for f in cc.first.iter().chain(&cc.compile).chain(&cc.link) {
        key.write(f.as_bytes());
    }
    // `-march=native` compiles for this processor, and a home directory can
    // move to another one.
    key.write(crate::passed::processor().as_bytes());
    match cc.halves {
        None => {}
        Some(Halves::Nvcc) => {
            for args in frugl_codegen_cuda::halves("") {
                key.write(args.as_bytes());
            }
        }
        Some(Halves::Nvrtc(nvrtc)) => {
            key.write(frugl_codegen_cuda::host_half("").as_bytes());
            key.write(nvrtc.id.as_bytes());
        }
    }
    for (name, text) in files {
        key.write(name.as_bytes());
        key.write(text.as_bytes());
    }
    key.0
}

/// `g` scheduled for `target` and its memory plan, with the weights and states
/// that wait in host memory and the transient bytes that copies of them may
/// take (see [`frugl_plan::prepare_waiting`]).
fn planned(g: &Graph, target: Target, (waiting, room): &(Waiting, u64)) -> Result<Planned, String> {
    let (p, _, plan) =
        frugl_plan::prepare_waiting(g, target, waiting, *room).map_err(|e| e.to_string())?;
    Ok((p, plan))
}

/// What waits in host memory in the training step `step`, which `at` lays out,
/// and its transient bytes.
fn waiting_in(step: &KernelProgram, at: &Layout) -> (Waiting, u64) {
    (frugl_plan::waiting(step), at.transient_bytes)
}

/// As [`waiting_in`] for a model with a KV cache. The cache takes part of the
/// step's transient bytes, so copies take no more than the model needs anyway.
fn beside_cache(step: &KernelProgram) -> (Waiting, u64) {
    (frugl_plan::waiting(step), 0)
}

/// Places the params of program `p`, which are the first persistent
/// tensors of the training step `step` laid out by `at`, where the step
/// keeps them, and so the optimizer states of a step for short rows. The
/// other persistent tensors of `p` go after the step's persistent memory.
/// `p` can then run in the step's arena on the step's params: its transient
/// memory starts after its persistent memory, so it never touches the step's
/// params or optimizer state.
///
/// Gives whether `p` has all of the step's persistent tensors and no others.
/// It then keeps its own f16 copies of params after them, where the step has
/// its copies. A CUDA model makes its copies again after another one ran.
fn share(
    step: &KernelProgram,
    at: &Layout,
    p: &KernelProgram,
    layout: &mut Layout,
) -> Result<bool, String> {
    let mut all = p.persistent.len() == step.persistent.len();
    let mut end = at.persistent_bytes;
    for (i, &b) in p.persistent.iter().enumerate() {
        let buf = p.buffer(b);
        // Params come first in both programs, in the same order.
        let same = step.persistent.get(i).filter(|&&s| {
            let s = step.buffer(s);
            s.kind == buf.kind
                && s.name == buf.name
                && s.dtype == buf.dtype
                && s.bytes() == buf.bytes()
        });
        if let Some(&s) = same {
            layout.place[b.index()] = at.of(s);
            continue;
        }
        if buf.kind == BufKind::Param {
            return Err("internal error: the step and forward params differ".into());
        }
        all = false;
        end = end.next_multiple_of(ALIGN);
        layout.place[b.index()] = (Region::Persistent, end);
        end += buf.bytes();
    }
    if !all {
        layout.persistent_bytes = end;
    }
    if p.disk > 0 {
        // What lies on the disk comes after all that waits in memory for the
        // step.
        layout.host_bytes = at.host_bytes;
    }
    frugl_plan::verify(p, layout).map_err(|e| format!("internal error: {}", e.0))?;
    Ok(all)
}

/// The flags that let a step on x86-64 use the CPU's vector units. The step
/// is compiled on the machine that runs it. Contraction stays off, so the
/// bits do not change.
fn vector_flags(windows: bool) -> &'static [&'static str] {
    match windows {
        // clang 23 reads 512-bit vectors with gathers, which made a step
        // 5.6 times slower on an EPYC 9V74.
        true => &["-march=native", "-mprefer-vector-width=256"],
        false => &["-march=native"],
    }
}

/// The program that compiles a step and its flags.
struct Compiler<'a> {
    program: &'static str,
    /// Flags before the source files.
    first: &'static [&'static str],
    /// Flags after the source files that compile them.
    compile: Vec<&'a str>,
    /// Flags after the object files that link them into the library.
    link: Vec<&'a str>,
    /// What compiles the kernels and the host code of a `.cu` file on their
    /// own, next to each other, if they do.
    halves: Option<Halves>,
}

/// How the two halves of a `.cu` file compile.
#[derive(Copy, Clone)]
enum Halves {
    /// Both with `nvcc`.
    Nvcc,
    /// The kernels with NVRTC and the host code with `cc`.
    Nvrtc(&'static Nvrtc),
}

/// One of the compilers that run next to each other for a step.
enum Compile {
    /// The step's compiler with these arguments.
    Run(Vec<String>),
    /// NVRTC for the kernels of this `.cu` file.
    Kernels(&'static Nvrtc, String),
}

/// Compiles the source `files` into one shared library and loads it with
/// `copies` copies of it. The library is kept at `keep` if that is given.
/// Fails instead of loading it if `wanted` says that it is of no use.
fn compile(
    files: &[(String, String)],
    cc: &Compiler,
    keep: Option<&Path>,
    copies: usize,
    wanted: &dyn Fn() -> bool,
) -> Result<Loaded, String> {
    let dir = frugl_codegen_c::new_temp_dir("train")
        .map_err(|(dir, e)| format!("{}: {}", dir.display(), crate::io_message(&e)))?;
    let mut lib = compile_in(&dir, files, cc, keep, copies, wanted);
    // A loaded library no longer needs its files, but Windows removes them
    // only once it is unloaded.
    if std::fs::remove_dir_all(&dir).is_err()
        && let Ok(lib) = &mut lib
    {
        lib.dir = Some(dir);
    }
    lib
}

/// The compilers that run, for a process that has to end them with it.
#[cfg(unix)]
pub mod compilers {
    use std::cell::RefCell;
    use std::os::unix::process::CommandExt;
    use std::process::{Command, Output, Stdio};
    use std::sync::atomic::{AtomicBool, AtomicI32, AtomicUsize, Ordering::SeqCst};
    use std::sync::{Arc, Mutex, PoisonError};
    use std::time::Duration;

    /// Whether a compiler has to end now, for one that runs beside a run.
    pub type Late = Arc<dyn Fn() -> bool + Send + Sync>;

    thread_local! {
        static LATE: RefCell<Option<Late>> = const { RefCell::new(None) };
    }

    /// Runs `f`, in which each compiler that this thread starts ends with all
    /// that it started once `late` gives true.
    pub fn until<T>(late: Late, f: impl FnOnce() -> T) -> T {
        let old = LATE.with(|l| l.replace(Some(late)));
        let out = f();
        LATE.with(|l| *l.borrow_mut() = old);
        out
    }

    static OWN: AtomicBool = AtomicBool::new(false);
    /// Whether [`end`] was called, after which no compiler starts.
    static ENDED: AtomicBool = AtomicBool::new(false);
    /// The process group of each, or 0.
    static GROUPS: [AtomicI32; 64] = [const { AtomicI32::new(0) }; 64];
    /// Held by the thread that starts a compiler.
    static START: Mutex<()> = Mutex::new(());
    /// That thread, or 0. Until it has written down the group, [`end`] cannot
    /// find the compiler.
    static STARTER: AtomicUsize = AtomicUsize::new(0);
    /// The signal that came to that thread meanwhile, or 0.
    static LATER: AtomicI32 = AtomicI32::new(0);

    unsafe extern "C" {
        fn kill(pid: i32, sig: i32) -> i32;
        fn pthread_self() -> usize;
        fn raise(sig: i32) -> i32;
    }

    /// From now on each compiler starts in a group of its own with all that
    /// it starts, so that [`end`] finds them. Ctrl-C in a terminal does not
    /// reach such a group, so the process has to call [`end`] then.
    pub fn own() {
        OWN.store(true, SeqCst);
    }

    /// Ends the compilers that started since [`own`], for a process that ends
    /// right after. No other one starts. The handler of a signal `sig` may
    /// call this. If it interrupted the start of a compiler this gives false
    /// and the handler has to return: the signal comes again after the start.
    pub fn end(sig: Option<i32>) -> bool {
        const SIGKILL: i32 = 9;
        ENDED.store(true, SeqCst);
        // SAFETY: `pthread_self` is the C library's and only reads.
        let me = unsafe { pthread_self() };
        // A start takes about a millisecond. This does not wait for ever.
        for _ in 0..1000 {
            match STARTER.load(SeqCst) {
                0 => break,
                s if s == me => {
                    LATER.store(sig.unwrap_or(0), SeqCst);
                    return false;
                }
                _ => std::thread::sleep(Duration::from_millis(1)),
            }
        }
        for g in &GROUPS {
            let group = g.load(SeqCst);
            if group > 0 {
                // SAFETY: `kill` is the C library's. The number is that of a
                // compiler that this process has not waited for yet.
                unsafe { kill(-group, SIGKILL) };
            }
        }
        true
    }

    /// Stops this thread if the process is about to end.
    fn stop_if_ended() {
        while ENDED.load(SeqCst) {
            std::thread::sleep(Duration::from_secs(1));
        }
    }

    pub(crate) fn output(cc: &mut Command) -> std::io::Result<Output> {
        let late = LATE.with(|l| l.borrow().clone());
        if !OWN.load(SeqCst) && late.is_none() {
            return cc.output();
        }
        cc.process_group(0).stdin(Stdio::null());
        cc.stdout(Stdio::piped()).stderr(Stdio::piped());
        let one = START.lock().unwrap_or_else(PoisonError::into_inner);
        // SAFETY: as in `end`.
        STARTER.store(unsafe { pthread_self() }, SeqCst);
        // `end` sets the flag before it looks for a starter, so it sees this
        // one or this one sees the flag.
        let child = (!ENDED.load(SeqCst)).then(|| cc.spawn());
        let mut place = None;
        if let Some(Ok(child)) = &child {
            let group = child.id() as i32;
            let free = |g: &&AtomicI32| g.compare_exchange(0, group, SeqCst, SeqCst).is_ok();
            place = GROUPS.iter().find(free);
        }
        STARTER.store(0, SeqCst);
        drop(one);
        let later = LATER.swap(0, SeqCst);
        if later != 0 {
            // SAFETY: `raise` is the C library's.
            unsafe { raise(later) };
        }
        let Some(child) = child else {
            stop_if_ended();
            unreachable!("the process ends");
        };
        let child = child?;
        let group = child.id() as i32;
        let done = Arc::new(AtomicBool::new(false));
        let watch = late.map(|late| {
            let done = done.clone();
            std::thread::spawn(move || {
                while !done.load(SeqCst) {
                    if late() {
                        // SAFETY: as in `end`.
                        unsafe { kill(-group, 9) };
                        break;
                    }
                    std::thread::sleep(Duration::from_millis(10));
                }
            })
        });
        let out = child.wait_with_output();
        done.store(true, SeqCst);
        if let Some(watch) = watch {
            let _ = watch.join();
        }
        if let Some(g) = place {
            g.store(0, SeqCst);
        }
        // Not an error of the compiler, which `end` stopped.
        stop_if_ended();
        out
    }
}

#[cfg(all(test, unix))]
mod compilers_end {
    use super::compilers;
    use std::io::{BufRead, BufReader};
    use std::process::{Command, Stdio};
    use std::time::{Duration, Instant};

    unsafe extern "C" {
        fn _exit(code: i32) -> !;
        fn dup2(from: i32, to: i32) -> i32;
        fn signal(sig: i32, handler: usize) -> usize;
    }
    const SIGINT: i32 = 2;
    /// Where the compilers have the pipe that the test below reads.
    const PIPE: i32 = 9;

    extern "C" fn pressed(sig: i32) {
        if compilers::end(Some(sig)) {
            // SAFETY: `_exit` is the C library's and ends the process.
            unsafe { _exit(0) }
        }
    }

    /// A compiler that runs beside a run ends with what it started once it is
    /// late, also in a process that does not end its compilers.
    #[test]
    fn a_late_compiler_ends() {
        let start = std::time::Instant::now();
        let late = std::sync::Arc::new(move || start.elapsed() > Duration::from_millis(200));
        let mut sh = Command::new("sh");
        sh.args(["-c", "sleep 30; true"]);
        let out = compilers::until(late, || compilers::output(&mut sh)).unwrap();
        assert!(!out.status.success());
        assert!(start.elapsed() < Duration::from_secs(10));
    }

    /// Starts compilers on 8 threads one after another, until the test below
    /// sends Ctrl-C. One in four stays and says so.
    #[test]
    fn starts_compilers() {
        if std::env::var_os("FRUGL_TEST_COMPILERS").is_none() {
            return;
        }
        compilers::own();
        let handler: extern "C" fn(i32) = pressed;
        // SAFETY: both are the C library's and the handler has its type.
        unsafe {
            // Every process started from here on has the pipe open.
            assert_eq!(dup2(2, PIPE), PIPE);
            signal(SIGINT, handler as usize);
        }
        let start = || {
            for i in (0..4).cycle() {
                let text = match i {
                    // It starts no process of its own, which macOS can miss when it
                    // ends the group.
                    3 => format!("echo stays >&{PIPE}; exec sleep 60"),
                    _ => "exit".into(),
                };
                let _ = compilers::output(Command::new("sh").args(["-c", &text]));
            }
        };
        std::thread::scope(|s| {
            for _ in 0..7 {
                s.spawn(start);
            }
            start();
        });
    }

    /// Ctrl-C ends each compiler, also one that a thread is starting.
    #[test]
    fn no_compiler_outlives_ctrl_c() {
        for round in 0..25u64 {
            let mut run = Command::new(std::env::current_exe().unwrap())
                .args(["--exact", "native::compilers_end::starts_compilers"])
                // The thread that gets the signal starts compilers too.
                .arg("--test-threads=1")
                .env("FRUGL_TEST_COMPILERS", "1")
                .stdout(Stdio::null())
                .stderr(Stdio::piped())
                .spawn()
                .unwrap();
            let mut said = BufReader::new(run.stderr.take().unwrap()).lines();
            assert_eq!(said.next().unwrap().unwrap(), "stays");
            // A different moment in each round.
            std::thread::sleep(Duration::from_micros(round * 197 % 5000));
            let pid = run.id().to_string();
            let sent = Command::new("kill").args(["-INT", &pid]).status();
            assert!(sent.unwrap().success());
            assert!(run.wait().unwrap().success());
            // The pipe closes when the last compiler ends, which takes a
            // minute for one that was left.
            let ended = Instant::now();
            said.for_each(drop);
            let left = ended.elapsed() > Duration::from_secs(30);
            assert!(!left, "a compiler was left in round {round}");
        }
    }
}

/// A process on Windows leaves its compilers to end by themselves.
#[cfg(not(unix))]
pub mod compilers {
    pub type Late = std::sync::Arc<dyn Fn() -> bool + Send + Sync>;
    pub fn until<T>(_: Late, f: impl FnOnce() -> T) -> T {
        f()
    }
    pub fn own() {}
    pub fn end(_: Option<i32>) -> bool {
        true
    }
    pub(super) fn output(cc: &mut std::process::Command) -> std::io::Result<std::process::Output> {
        cc.output()
    }
}

fn compile_in(
    dir: &Path,
    files: &[(String, String)],
    compiler: &Compiler,
    keep: Option<&Path>,
    copies: usize,
    wanted: &dyn Fn() -> bool,
) -> Result<Loaded, String> {
    let io = |p: &Path, e: std::io::Error| format!("{}: {}", p.display(), crate::io_message(&e));
    let cblas = compiler.compile.contains(&"-DFRUGL_GEMM_CBLAS");
    let shared = files.iter().any(|f| f.0 == GEMM_FILE.0);
    let mut sources = Vec::new();
    for (name, text) in files {
        let path = dir.join(name);
        std::fs::write(&path, text).map_err(|e| io(&path, e))?;
        if [".c", ".m", ".cu"].iter().any(|ext| name.ends_with(ext)) {
            sources.push((name, text));
        }
    }
    let cc = || {
        let mut cc = Command::new(compiler.program);
        cc.current_dir(dir);
        // What a compiler that is stopped leaves goes with the folder.
        cc.env("TMPDIR", dir);
        cc
    };
    let mut flags = compiler.compile.clone();
    let emulated = !compiler.first.is_empty();
    if compiler.program == CC && !emulated && frugl_codegen_c::cc_is_gcc() {
        flags.extend(frugl_codegen_c::GCC_LOOP_FLAGS);
    }
    let run = |cc: &mut Command| {
        let out = compilers::output(cc).map_err(|e| {
            let hint = match compiler.program {
                CC => format!(". {}", crate::CC_HINT),
                _ => String::new(),
            };
            format!(
                "cannot run `{}` to compile the C step: {}{hint}",
                compiler.program,
                crate::io_message(&e)
            )
        })?;
        if out.status.success() {
            return Ok(out.stdout);
        }
        let mut why = String::from_utf8_lossy(&out.stderr);
        if why.trim().is_empty() {
            // Such as by Ctrl-C, which reaches `cc` too.
            why = format!("`{}` ended with {}\n", compiler.program, out.status).into();
        }
        // `cc` compiles the host code of a CUDA step as C++, for which gcc
        // needs a package of its own.
        let hint = match why.contains("cc1plus") {
            true => format!("This needs a C++ compiler. {}\n", crate::CC_HINT),
            false => String::new(),
        };
        Err(format!("compiling the C step failed:\n{why}{hint}"))
    };
    let lib = dir.join("step.so");
    // Each source compiles on its own, several at once and the largest first
    // after the GEMMs, whose text is in the header. Then one run links them.
    // ccache keeps nothing of a run that compiles and links.
    sources.sort_by_key(|(name, text)| (*name != GEMM_FILE.0, std::cmp::Reverse(text.len())));
    let mut objects: Vec<_> = sources.iter().map(|(n, _)| format!("{n}.o")).collect();
    // The models that a run compiles one after another share the GEMMs.
    static GEMMS: Mutex<Vec<(u64, Vec<u8>)>> = Mutex::new(Vec::new());
    let gemms = || GEMMS.lock().unwrap();
    let gemm_object = dir.join(format!("{}.o", GEMM_FILE.0));
    let args: Vec<_> = compiler.first.iter().chain(&flags).copied().collect();
    let key = gemm_key(&args, files);
    let known = match gemms().iter().find(|g| shared && g.0 == key) {
        Some((_, object)) => std::fs::write(&gemm_object, object).is_ok(),
        None => false,
    };
    if known {
        sources.retain(|(name, _)| *name != GEMM_FILE.0);
    }
    let mut compiles: Vec<Compile> = Vec::new();
    let mut pieces = None;
    if let Some(halves) = compiler.halves {
        let version = match halves {
            Halves::Nvcc => run(cc().arg("--version"))?,
            Halves::Nvrtc(nvrtc) => nvrtc.id.clone().into_bytes(),
        };
        let cache = keep.and_then(Path::parent);
        let p = Pieces::write(dir, cache, files, &version).map_err(|e| io(dir, e))?;
        objects.push("kernels.c".into());
        let split = |args: &str| args.split(' ').map(String::from).collect();
        let hosts = sources.iter().map(|(n, _)| n.trim_end_matches(".cu"));
        // The code that starts the kernels of the step takes the longest.
        compiles.extend(hosts.map(|n| {
            Compile::Run(split(&match halves {
                Halves::Nvcc => frugl_codegen_cuda::halves(n)[1].clone(),
                Halves::Nvrtc(_) => frugl_codegen_cuda::host_half(n),
            }))
        }));
        compiles.extend(p.new_names().map(|n| match halves {
            Halves::Nvcc => Compile::Run(split(&frugl_codegen_cuda::halves(n)[0])),
            Halves::Nvrtc(nvrtc) => Compile::Kernels(nvrtc, n.to_string()),
        }));
        pieces = Some((p, cache));
    } else {
        compiles.extend(sources.iter().map(|(name, text)| {
            let files = ["-c", name.as_str(), "-o", &format!("{name}.o")];
            let gemms = gemm_flag(text, cblas, shared);
            let args = compiler.first.iter().chain(&files).chain(&flags);
            Compile::Run(args.copied().chain(gemms).map(String::from).collect())
        }));
    }
    let next = AtomicUsize::new(0);
    let failed = OnceLock::new();
    let work = || {
        while let Some(c) = compiles.get(next.fetch_add(1, Ordering::Relaxed)) {
            if failed.get().is_some() {
                break;
            }
            let done = match c {
                Compile::Run(args) => run(cc().args(args)).map(drop),
                Compile::Kernels(nvrtc, name) => nvrtc.compile(dir, name),
            };
            if let Err(e) = done {
                let _ = failed.set(e);
            }
        }
    };
    std::thread::scope(|s| {
        for _ in 1..jobs().min(compiles.len()) {
            s.spawn(work);
        }
        // A step of one source compiles on this thread, whose compilers can
        // have a time limit, see `compilers::until`.
        work();
    });
    if let Some(e) = failed.into_inner() {
        return Err(e);
    }
    if shared
        && !known
        && let Ok(object) = std::fs::read(&gemm_object)
    {
        gemms().push((key, object));
    }
    if let Some((p, Some(cache))) = pieces {
        p.keep(dir, cache);
    }
    run(cc()
        .args(&objects)
        .arg("-o")
        .arg(&lib)
        .args(&flags)
        .args(&compiler.link))?;
    if !wanted() {
        return Err("internal error: compiled with another CBLAS library".into());
    }
    let Some(keep) = keep else {
        return Loaded::open_with(&lib, copies);
    };
    // Copy, then rename within the cache, so that no process ever loads a
    // partly written library.
    let parent = keep.parent().unwrap();
    let part = keep.with_extension(format!("part{}", std::process::id()));
    let kept = frugl_codegen_c::create_private_dir_all(parent)
        .and_then(|()| std::fs::copy(&lib, &part))
        .and_then(|_| std::fs::rename(&part, keep));
    if let Err(e) = kept {
        let _ = std::fs::remove_file(&part);
        // Windows does not replace a library that a program has loaded. The
        // one there is the same step, compiled by another frugl.
        if !keep.exists() {
            // A run can compile two libraries.
            static SAID: std::sync::Once = std::sync::Once::new();
            SAID.call_once(|| {
                let _ = crate::tell(&format!(
                    "note: {} cannot hold the compiled step ({}), so the next run compiles it \
                     again. Set XDG_CACHE_HOME to a folder that can",
                    parent.display(),
                    crate::io_message(&e)
                ));
            });
            return Loaded::open_with(&lib, copies);
        }
    }
    Loaded::open_with(keep, copies)
}

/// Whether `path` is an ELF library that ends before its table of sections or
/// has zeros there, as a computer that lost power can leave one. Linkers write
/// that table last. A program that loads such a file can die without a message.
fn is_cut(path: &Path) -> bool {
    use std::io::{Read, Seek, SeekFrom};
    let Ok(mut file) = std::fs::File::open(path) else {
        return false;
    };
    let mut head = [0; 64];
    if file.read_exact(&mut head).is_err() || !head.starts_with(b"\x7fELF") {
        return false;
    }
    let int = |at: usize| u64::from(u16::from_le_bytes([head[at], head[at + 1]]));
    let table = u64::from_le_bytes(head[40..48].try_into().unwrap());
    let (size, count) = (int(58), int(60));
    // The last section has a name and a size.
    let last = table.saturating_add(size * count.saturating_sub(1));
    let mut section = vec![0; size as usize];
    let read = (file.seek(SeekFrom::Start(last))).and_then(|_| file.read_exact(&mut section));
    count > 0 && (read.is_err() || section.iter().all(|&b| b == 0))
}

/// What the object of the shared GEMMs depends on: the arguments of `cc` and the
/// header that defines them.
fn gemm_key(args: &[&str], files: &[(String, String)]) -> u64 {
    let mut key = Fnv::default();
    let header = files.iter().filter(|f| f.0 == "frugl_rt.h");
    for text in args.iter().copied().chain(header.map(|f| f.1.as_str())) {
        key.write(text.as_bytes());
        key.write(b"\n");
    }
    key.0
}

/// Whether the file `text` has a GEMM of bf16, q8 or q4 weights.
fn has_narrow_gemm(text: &str) -> bool {
    let calls = ["frugl_sgemm_bf16", "frugl_sgemm_q", "frugl_sgemm_picked"];
    calls.iter().any(|call| text.contains(call))
}

/// Whether the file `text` has a GEMM of few rows. The GEMMs that all files of a
/// step share are without it.
fn has_few_rows(text: &str) -> bool {
    text.contains("frugl_sgemm_few")
}

/// Whether one file defines the GEMMs of `frugl_rt.h` for all parts of a
/// step. Every part of a CPU step would compile the GEMMs that its kernels
/// call, which takes longer than the kernels of a small part. With a CBLAS
/// library that the probe found, most GEMMs are calls of the library. Only
/// those of bf16, q8 or q4 weights are long there, so a step without them
/// compiles faster with the calls in every part.
fn shares_gemms(device: Device, gemm_lib: &GemmLib, files: &[(String, String)]) -> bool {
    let long = |f: &(String, String)| has_narrow_gemm(&f.1) && !has_few_rows(&f.1);
    device == Device::Cpu && (!matches!(gemm_lib, GemmLib::Cblas(_)) || files.iter().any(long))
}

/// The flag that keeps the GEMMs that the file `text` does not need out of it, in
/// a step that runs its GEMMs in a CBLAS library or has `shared` ones.
fn gemm_flag(text: &str, cblas: bool, shared: bool) -> Option<&'static str> {
    if shared && !(cblas && has_few_rows(text)) {
        return Some(GEMM_EXTERN_FLAG);
    }
    // The header of the instructions of AMX takes longer than most parts.
    (cblas && !has_narrow_gemm(text)).then_some("-DFRUGL_NO_AMX")
}

/// The least bytes of C in each part of a step for `device`, on Linux or
/// on another system.
fn split_bytes(device: Device, linux: bool) -> usize {
    match device {
        Device::Cpu if linux => LINUX_CPU_SPLIT_BYTES,
        Device::Cpu => CPU_SPLIT_BYTES,
        _ => SPLIT_BYTES,
    }
}

/// How many `cc` or `nvcc` compile the parts of a step at once:
/// `$FRUGL_JOBS` if it is a positive number, or one per performance core,
/// at most [`MAX_JOBS`].
pub(crate) fn jobs() -> usize {
    asked("FRUGL_JOBS").unwrap_or_else(|| performance_cores().min(MAX_JOBS))
}

/// The environment variable `name` if it is a positive number. Spaces around
/// it do not count.
fn asked(name: &str) -> Option<usize> {
    let n = std::env::var(name).ok()?.trim().parse().ok()?;
    (n > 0).then_some(n)
}

/// The threads for large kernels, chosen as `frugl_rt.h` does.
fn threads() -> usize {
    asked("FRUGL_THREADS")
        .unwrap_or_else(performance_cores)
        .min(64)
}

/// The performance cores of a Mac, or the CPUs this process may use
/// elsewhere.
fn performance_cores() -> usize {
    #[cfg(target_os = "macos")]
    {
        unsafe extern "C" {
            fn sysctlbyname(
                name: *const c_char,
                old: *mut c_void,
                old_len: *mut usize,
                new: *const c_void,
                new_len: usize,
            ) -> c_int;
        }
        let mut cores: c_int = 0;
        let mut len = std::mem::size_of::<c_int>();
        // SAFETY: hw.perflevel0.physicalcpu is an int, and `len` is the
        // size of `cores`.
        let rc = unsafe {
            sysctlbyname(
                c"hw.perflevel0.physicalcpu".as_ptr(),
                (&raw mut cores).cast(),
                &mut len,
                std::ptr::null(),
                0,
            )
        };
        if rc == 0 && cores > 0 {
            return cores as usize;
        }
    }
    std::thread::available_parallelism().map_or(1, |n| n.get())
}

/// Removes all but the `keep` most recently used of the files in the cache
/// directory `dir` that start with `prefix` and end with `ext`. Failures
/// only leave files behind, so they are ignored.
pub(crate) fn prune(dir: &Path, prefix: &str, ext: &str, keep: usize) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    let mut steps: Vec<_> = entries
        .filter_map(|e| e.ok())
        .filter(|e| {
            let name = e.file_name();
            let name = name.to_string_lossy();
            name.starts_with(prefix) && name.ends_with(ext)
        })
        .filter_map(|e| Some((e.metadata().ok()?.modified().ok()?, e.path())))
        .collect();
    steps.sort_by_key(|s| std::cmp::Reverse(s.0));
    for (_, path) in steps.iter().skip(keep) {
        let _ = std::fs::remove_file(path);
    }
}

/// FNV-1a, 64 bits: names a compiled step by its source and flags.
pub(crate) struct Fnv(pub(crate) u64);

impl Default for Fnv {
    fn default() -> Fnv {
        Fnv(0xcbf2_9ce4_8422_2325)
    }
}

impl Fnv {
    pub(crate) fn write(&mut self, bytes: &[u8]) {
        for &b in bytes.iter().chain(&[0xff]) {
            self.0 = (self.0 ^ b as u64).wrapping_mul(0x0100_0000_01b3);
        }
    }
}

/// Values of a tensor stored as `dtype`, as f32.
fn values(bytes: &[u8], dtype: DType) -> Vec<f32> {
    if dtype.is_quantized() {
        let blocks = bytes.len() as u64 / dtype.bytes(dtype.block());
        return dequantize(dtype, bytes, blocks as usize * dtype.block());
    }
    let n = dtype.size();
    bytes
        .chunks(n)
        .map(|c| match dtype {
            DType::F32 => f32::from_ne_bytes(c.try_into().unwrap()),
            DType::BF16 => bf16_to_f32(u16::from_ne_bytes(c.try_into().unwrap())),
            DType::F16 => f16_to_f32(u16::from_ne_bytes(c.try_into().unwrap())),
            DType::I32 => i32::from_ne_bytes(c.try_into().unwrap()) as f32,
            DType::I8 => c[0] as i8 as f32,
            _ => c[0] as f32,
        })
        .collect()
}

/// Passes the values of a tensor stored as `dtype`, as [`values`] gives
/// them, to `f` in pieces, in order. A param may hold the weights of every
/// layer, so it can be too large to hold whole in f32.
fn value_pieces(
    bytes: &[u8],
    dtype: DType,
    mut f: impl FnMut(&[f32]) -> Result<(), String>,
) -> Result<(), String> {
    if !dtype.is_quantized() {
        let mut pieces = bytes.chunks(Fill::TASK * dtype.size());
        return pieces.try_for_each(|b| f(&values(b, dtype)));
    }
    let blocks = bytes.len() / dtype.bytes(dtype.block()) as usize;
    let (codes, scales) = bytes.split_at(dtype.code_bytes(blocks * dtype.block()) as usize);
    let codes = codes.chunks(dtype.code_bytes(Fill::TASK) as usize);
    let scales = scales.chunks(dtype.scale_bytes(Fill::TASK) as usize);
    // Codes of whole blocks and then their scales are a tensor too.
    (codes.zip(scales)).try_for_each(|(c, s)| f(&values(&[c, s].concat(), dtype)))
}

struct Native<'a> {
    t: &'a Trainer,
    c: &'a Compiled,
    step: Model<'a>,
    /// The steps for short rows or the further graphs of the step, which run
    /// on the params and states of `step`.
    short: Vec<Model<'a>>,
    named: Named,
    /// The last loss of `step`.
    last: f64,
    /// The update of a step on several devices.
    update: Option<Model<'a>>,
    fwd: Model<'a>,
    /// The arena of the models.
    arena: Rc<Arena>,
    tokens: TokenBuffers,
    /// The seed of the run.
    seed: u64,
    /// The other devices.
    others: Others<'a>,
    /// The steps that ran on all devices.
    rounds: u64,
    /// The last step that was timed and how many were.
    timed: (u64, u32),
    /// How this device exchanges the sums of the gradients with the
    /// others, if they add them up themselves, and the rounds so far.
    sharing: Option<Sharing>,
    exchanged: c_int,
    /// The two parts of each step, if the run cuts it.
    parts: Option<pair::Parts>,
}

/// The buffers that a model reads a batch of tokens from.
struct TokenBuffers {
    idx: Vec<i32>,
    tgt: Vec<i32>,
    mask: Vec<f32>,
    adv: Vec<f32>,
    reward: Vec<f32>,
}

impl TokenBuffers {
    /// Room for batches of `n` tokens.
    fn new(n: usize) -> TokenBuffers {
        TokenBuffers {
            idx: vec![0; n],
            tgt: vec![0; n],
            mask: vec![1.0; n],
            adv: vec![1.0; n],
            reward: vec![1.0; n],
        }
    }

    /// Runs `model` on `inputs`, with what is `beside` their tokens, and
    /// returns its loss.
    fn run(
        &mut self,
        model: &mut Model,
        inputs: &Inputs,
        counted: &[i32],
        beside: &Beside,
    ) -> Result<f64, String> {
        match inputs {
            Inputs::Tokens(batch, _) => {
                self.load(batch);
                let scored = [&self.adv[..], &self.reward];
                model.run_batch(&self.idx, &self.tgt, &self.mask, scored, counted, beside)
            }
            Inputs::Columns(values) => {
                let values: Vec<Input> = values.iter().map(Input::from).collect();
                model.run(&values)
            }
        }
    }

    /// Copies `batch`, which may have fewer than `T` tokens a row, to the
    /// start of the buffers that a model reads.
    fn load(&mut self, batch: &Batch) {
        for (d, s) in self.idx.iter_mut().zip(&batch.idx) {
            *d = *s as i32;
        }
        for (d, s) in self.tgt.iter_mut().zip(&batch.tgt) {
            *d = *s as i32;
        }
        let scored = batch.adv.as_ref();
        for (dst, src) in [
            (&mut self.mask, batch.mask.as_ref()),
            (&mut self.adv, scored.map(|w| &w.adv)),
            (&mut self.reward, scored.map(|w| &w.reward)),
        ] {
            match src {
                Some(v) => (dst.iter_mut().zip(v)).for_each(|(d, s)| *d = *s as f32),
                None => dst.fill(1.0),
            }
        }
    }
}

/// Runs the step of `t` that holds the rows of `inputs`, `step` or one of
/// the steps for short rows `short`, as batch `j` of optimizer step `k` of a
/// run with `seed`, with the runtime scalar [`MICRO`] at `micro`, and gives
/// its loss.
#[allow(clippy::too_many_arguments)]
fn run_step<'m, 'a>(
    t: &Trainer,
    mut step: &'m mut Model<'a>,
    short: &'m mut [Model<'a>],
    tokens: &mut TokenBuffers,
    seed: u64,
    k: u64,
    j: usize,
    micro: f64,
    inputs: &Inputs,
) -> Result<f64, String> {
    let beside = t.input_beside(inputs)?;
    let mut counted = Vec::new();
    if let Inputs::Tokens(batch, _) = inputs {
        let mut g = &t.step;
        if let Some(i) = t.cut_of(batch, micro) {
            (step, g) = (&mut short[i], &t.short[i].1);
        }
        counted = replies::of_batch(g, batch)?;
    }
    step.set(&t.t, k as f32);
    if t.accumulate > 1 {
        step.set(MICRO, micro as f32);
        step.set(dropout::SEED, Trainer::batch_seed(seed, j));
    }
    tokens.run(step, inputs, &counted, &beside)
}

type DeviceFn = unsafe extern "C" fn(c_int) -> c_int;
type ExchangeFn = unsafe extern "C" fn(*mut c_void, *mut c_void, c_int, c_int) -> *mut c_void;
type RoundFn = unsafe extern "C" fn(*mut c_void, c_int, c_int) -> c_int;
type GatherFn = unsafe extern "C" fn(*mut c_void) -> c_int;
type LeaveFn = unsafe extern "C" fn(*mut c_void);

/// The functions of a CUDA step through which a device exchanges the sums
/// of the gradients with the others (see `frugl_cuda.h`).
#[derive(Clone, Copy)]
struct Sharing {
    round: RoundFn,
    gather: GatherFn,
    leave: LeaveFn,
}

/// The part of a device in a round. If it is dropped before the device ended
/// the round, as by a panic, the round fails on every device. Without it the
/// others would wait for this one for good.
struct Armed {
    leave: LeaveFn,
    arena: usize,
}

impl Drop for Armed {
    fn drop(&mut self) {
        // SAFETY: the function is the step's, whose arena this is. It only
        // sets fields of the exchange, which outlives the round, and needs no
        // GPU.
        unsafe { (self.leave)(self.arena as *mut c_void) }
    }
}

impl Sharing {
    /// The functions of the step of `lib`.
    fn of(lib: &Library) -> Result<Sharing, String> {
        // SAFETY: the step's .cu defines these with these types.
        unsafe {
            Ok(Sharing {
                round: lib.sym(STEP, "round")?,
                gather: lib.sym(STEP, "gather")?,
                leave: lib.sym(STEP, "leave")?,
            })
        }
    }

    /// Arms the exchange of `m`'s arena for round `round`, in which the
    /// first `batches` devices run a batch.
    fn arm(&self, m: &Model, round: c_int, batches: usize) -> Result<Armed, String> {
        // SAFETY: the function only sets fields of the arena's exchange.
        match unsafe { (self.round)(m.arena.ptr.cast(), round, batches as c_int) } {
            0 => Ok(Armed {
                leave: self.leave,
                arena: m.arena.ptr as usize,
            }),
            _ => Err("internal error: the GPU has no exchange of the gradients".into()),
        }
    }

    /// Ends the round of `m`'s arena after its step, or in place of it:
    /// adds the others' sums to its own and waits for that.
    fn finish(&self, m: &Model) -> Result<(), String> {
        // SAFETY: the function is the step's, whose arena this is, and runs
        // on the thread of its GPU.
        failure(unsafe { (self.gather)(m.arena.ptr.cast()) })
    }
}

/// How a step on several devices spends its time.
#[derive(Default)]
struct Exchange {
    /// Running the batches, on the slowest device of each round.
    compute: Duration,
    /// Copying the sums of the gradients to the host, on that device.
    copy: Duration,
    /// Adding them on the host, or on the devices after the batches ran.
    sum: Duration,
    /// Writing the totals into each device and updating the params.
    update: Duration,
    /// The whole step.
    all: Duration,
    /// Whether the devices added the sums themselves, while they ran the
    /// batches.
    on_devices: bool,
}

impl Exchange {
    /// How many times as long as the estimate for one device a step has to
    /// take before the line calls one device faster. On two T4s one GPU took
    /// 11% longer for GPT-2 124M than its estimate and the third step up to
    /// 7% longer than the median step.
    const CLEAR: f64 = 1.2;

    /// A line that says how a step of `batches` batches on `n` devices
    /// spent its time, and what to write to train on one if that is clearly
    /// faster. One device takes about `alone` for each batch, and the time
    /// of the update too, whose kernels run for every batch and keep the old
    /// values until the last.
    fn note(&self, n: usize, batches: usize, alone: Duration) -> String {
        let ms = |d: Duration| d.as_secs_f64() * 1e3;
        let one = ms(alone + self.update) * batches as f64;
        let then = match ms(self.all) > Self::CLEAR * one {
            true => format!(
                ". One GPU would take less time for the same step, so leave out --devices and \
                 set `accumulate {batches};` in the train block"
            ),
            false => String::new(),
        };
        if self.on_devices {
            return format!(
                "note: a step on {n} GPUs took {:.1} ms: {:.1} running the batches, {:.1} more \
                 adding up their gradients and {:.1} updating{then}",
                ms(self.all),
                ms(self.compute),
                ms(self.sum),
                ms(self.update)
            );
        }
        format!(
            "note: a step on {n} GPUs took {:.1} ms: {:.1} running the batches, {:.1} \
             copying the sums of the gradients, {:.1} adding them and {:.1} updating{then}",
            ms(self.all),
            ms(self.compute),
            ms(self.copy),
            ms(self.sum),
            ms(self.update)
        )
    }
}

/// Error `e` of GPU `d`, counted from 0.
fn on_device(d: usize, e: String) -> String {
    format!("GPU {d}: {e}")
}

/// A device after the first, with the models that train on it in an arena
/// of its own.
struct Replica<'a> {
    step: Model<'a>,
    short: Vec<Model<'a>>,
    /// The update of a copy of the step.
    update: Option<Model<'a>>,
    /// The forward model of the second card of a split.
    fwd: Option<Model<'a>>,
    tokens: TokenBuffers,
    /// For a CUDA step, the function of the device's library that makes
    /// the calling thread run on it, and the number of the GPU.
    gpu: Option<(DeviceFn, c_int)>,
    lib: &'a Library,
    sharing: Option<Sharing>,
}

// SAFETY: the models of a replica are the only owners of its arena and they
// move together. They call only the library that is the replica's own.
unsafe impl Send for Replica<'_> {}

/// What each device after the first trains with: the programs of
/// [`Compiled`] that it runs and the bytes of its arena.
struct Programs<'a> {
    device: Device,
    step: (&'static str, &'a KernelProgram),
    short: &'a [KernelProgram],
    update: Option<&'a KernelProgram>,
    fwd: Option<&'a KernelProgram>,
    bytes: usize,
}

impl Compiled {
    fn programs(&self) -> Programs<'_> {
        Programs {
            device: self.device,
            step: match &self.second {
                Some(s) => (STEP_ON_SECOND, &s.step),
                None => (STEP, &self.step),
            },
            short: &self.short,
            update: self.update.as_ref(),
            fwd: self.second.as_ref().map(|s| &s.fwd),
            bytes: self.device_bytes,
        }
    }
}

impl<'a> Replica<'a> {
    /// Device `d` of a run of `p` on `inputs` with `rows` tokens a batch,
    /// whose library is `lib`, with its params and optimizer state unset. It
    /// is made on the calling thread, which then runs on its GPU.
    fn new(
        p: &Programs<'a>,
        inputs: &[&str],
        rows: usize,
        lib: &'a Library,
        d: usize,
    ) -> Result<Replica<'a>, String> {
        let gpu = match p.device {
            // SAFETY: frugl_cuda.h defines `<model>_device` as a DeviceFn.
            Device::Cuda => Some((unsafe { lib.sym::<DeviceFn>(STEP, "device")? }, d as c_int)),
            _ => None,
        };
        select(gpu)?;
        let arena = Rc::new(Arena::to_train(p.bytes, p.device, p.step.1, None, None)?);
        Ok(Replica {
            step: Model::new(lib, p.device, p.step.0, p.step.1, &arena, inputs)?,
            short: (CUTS.iter().zip(p.short))
                .map(|(name, s)| Model::new(lib, p.device, name, s, &arena, inputs))
                .collect::<Result<_, _>>()?,
            update: (p.update)
                .map(|u| Model::new(lib, p.device, UPDATE, u, &arena, &[]))
                .transpose()?,
            fwd: (p.fwd)
                .map(|f| Model::new(lib, p.device, FWD_ON_SECOND, f, &arena, inputs))
                .transpose()?,
            tokens: TokenBuffers::new(rows),
            gpu,
            lib,
            sharing: None,
        })
    }
}

/// What the thread of `job` gave, or its panic.
pub(crate) fn joined<T>(job: std::thread::ScopedJoinHandle<'_, T>) -> T {
    job.join().unwrap_or_else(|e| std::panic::resume_unwind(e))
}

/// Makes the calling thread run on `gpu`, if it is given.
fn select(gpu: Option<(DeviceFn, c_int)>) -> Result<(), String> {
    match gpu {
        // SAFETY: the function only selects a GPU.
        Some((f, d)) if unsafe { f(d) } != 0 => Err(format!("cannot use GPU {d}")),
        _ => Ok(()),
    }
}

/// The devices after the first. Each one's models run on a thread that
/// runs on its GPU, also when they are dropped and free its memory.
struct Others<'a>(Vec<Replica<'a>>);

impl<'a> Others<'a> {
    /// Runs the update `own` of the first device and `theirs` on each other
    /// one at the same time, and returns the loss of the first.
    fn update(
        &mut self,
        own: impl FnOnce() -> Result<f64, String>,
        theirs: impl Fn(&mut Replica<'a>) -> Result<f64, String> + Copy + Send,
    ) -> Result<f64, (usize, String)> {
        std::thread::scope(|s| {
            let jobs: Vec<_> = (self.0.iter_mut())
                .map(|o| {
                    s.spawn(move || {
                        select(o.gpu)?;
                        theirs(o)
                    })
                })
                .collect();
            let own = own();
            let got: Vec<_> = jobs.into_iter().map(joined).collect();
            let loss = own.map_err(|e| (0, e))?;
            for (i, other) in got.into_iter().enumerate() {
                other.map_err(|e| (0, on_device(i + 1, e)))?;
            }
            Ok(loss)
        })
    }
}

impl Drop for Others<'_> {
    fn drop(&mut self) {
        std::thread::scope(|s| {
            for r in self.0.drain(..) {
                s.spawn(move || {
                    let _ = select(r.gpu);
                    drop(r);
                });
            }
        });
    }
}

impl Native<'_> {
    /// Sets the params and states of the step to their initial values, with
    /// those that `<model>_create` draws from `seed`, on all cores. The arena must be new.
    fn draw(&mut self, seed: u64) -> Result<(), String> {
        let mut rng = frugl_interp::Rng::new(seed);
        let mut x = Vec::new();
        for (i, (_, ty, init)) in persistents(&self.t.step).enumerate() {
            let n = ty.elems();
            match init {
                // The arena holds zeros.
                Init::Zeros if !ty.dtype.is_quantized() => {}
                Init::Normal { std } => {
                    let mut f = self.fill(i, n)?;
                    while f.at < n {
                        x.resize(DRAWN_AT_ONCE.min(n - f.at), 0.0);
                        let parts = x.chunks_mut(Fill::TASK).enumerate();
                        in_parallel(parts, |(k, part)| {
                            let mut rng = rng.clone();
                            rng.skip(k * Fill::TASK);
                            part.fill_with(|| (rng.normal() * std) as f32);
                        });
                        rng.skip(x.len());
                        f.put(Piece::F32(&x));
                    }
                    f.finish()?;
                }
                _ => self.write(i, &rng.tensor::<f32>(ty, init).data)?,
            }
        }
        Ok(())
    }

    /// Runs the batches of one optimizer step on all devices at once and
    /// gives the losses of the batches, that of the update and the time. Each
    /// round gives each device one batch, which starts its sums again. The
    /// host adds up the sums in the order of the batches, which is the order
    /// in which one device adds them. Every device then reads the sums of all
    /// batches and makes the update. An error comes with the number of its
    /// batch, or 0 for the update.
    fn step_rounds(
        &mut self,
        k: u64,
        batches: &[Inputs],
    ) -> Result<(Vec<f64>, f64, Exchange), (usize, String)> {
        if let Some(own) = self.sharing {
            return self.exchange_rounds(k, batches, own);
        }
        let start = Instant::now();
        let Native {
            t,
            c,
            step,
            short,
            update,
            tokens,
            seed,
            others,
            ..
        } = self;
        let (t, seed, at) = (*t, *seed, &c.sums[..]);
        let n = 1 + others.0.len();
        let mut sums: Vec<Vec<f32>> = Vec::new();
        let mut losses = Vec::with_capacity(batches.len());
        let mut time = Exchange::default();
        for (r, round) in batches.chunks(n).enumerate() {
            let (first, rest) = round.split_first().expect("a round has a batch");
            let j = |i: usize| r * n + i + 1;
            // Each device reads its sums on its own thread, since a CUDA step
            // downloads them from the GPU that the thread selected.
            type Ran<'a> = (f64, Vec<&'a [f32]>, [Duration; 2]);
            let got: Vec<Result<Ran, String>> = std::thread::scope(|s| {
                let jobs: Vec<_> = (others.0.iter_mut().zip(rest).enumerate())
                    .map(|(i, (o, b))| {
                        s.spawn(move || {
                            select(o.gpu)?;
                            let (step, short) = (&mut o.step, &mut o.short);
                            let tokens = &mut o.tokens;
                            let start = Instant::now();
                            let loss = run_step(t, step, short, tokens, seed, k, j(i + 1), 1.0, b)
                                .map_err(|e| on_device(i + 1, e))?;
                            let ran = start.elapsed();
                            let sums = o.step.read(at);
                            Ok((loss, sums, [ran, start.elapsed() - ran]))
                        })
                    })
                    .collect();
                let start = Instant::now();
                let own = run_step(t, step, short, tokens, seed, k, j(0), 1.0, first);
                let ran = start.elapsed();
                let new = step.read(at);
                let own = own.map(|loss| (loss, new, [ran, start.elapsed() - ran]));
                std::iter::once(own)
                    .chain(jobs.into_iter().map(joined))
                    .collect()
            });
            // The round takes as long as its slowest device.
            let (mut slowest, mut round) = ([Duration::ZERO; 2], Vec::new());
            for (i, got) in got.into_iter().enumerate() {
                let (loss, new, took) = got.map_err(|e| (j(i), e))?;
                if took[0] + took[1] > slowest[0] + slowest[1] {
                    slowest = took;
                }
                losses.push(loss);
                round.push(new);
            }
            time.compute += slowest[0];
            time.copy += slowest[1];
            let added = Instant::now();
            for new in round {
                if sums.is_empty() {
                    sums = new.into_iter().map(<[f32]>::to_vec).collect();
                    continue;
                }
                for (sum, new) in sums.iter_mut().zip(new) {
                    (sum.iter_mut().zip(new)).for_each(|(s, v)| *s += *v);
                }
            }
            time.sum += added.elapsed();
        }
        // The update reads the sums from the states and the number of
        // batches from MICRO.
        let (sums, micro) = (&sums[..], batches.len() as f32);
        let update_on = move |m: &mut Model, u: &mut Option<Model>| {
            let u = u.as_mut().ok_or("internal error: no update")?;
            // On a GPU the sums are uploaded before the update, which also
            // makes the next step make the f16 copies of the params again.
            for (&p, sum) in at.iter().zip(sums) {
                floats(m.persistent(p)).copy_from_slice(sum);
            }
            u.set(&t.t, k as f32);
            u.set(MICRO, micro);
            u.run(&[])
        };
        let updated = Instant::now();
        let loss = others.update(
            || update_on(step, update),
            |o| update_on(&mut o.step, &mut o.update),
        )?;
        (time.update, time.all) = (updated.elapsed(), start.elapsed());
        Ok((losses, loss, time))
    }
}

impl Native<'_> {
    fn save_parts(&mut self, base: Option<&Base>, path: &Path, step: u64) -> Result<(), String> {
        let t = self.t;
        let mut parts = t.checkpoint_parts()?;
        parts.retain(|p| !(p.param && base.is_some_and(|b| b.has(&p.name))));
        let heads: Vec<_> = (parts.iter())
            .map(|p| (p.param, p.name.as_str(), p.shape.as_slice()))
            .collect();
        let scale = self.step.scale();
        write_parts(path, step, &t.vocab, base, scale, &heads, |i, out| {
            part_pieces(self, &parts[i], out)
        })
    }

    fn save_learned(&mut self, learned: &Learned, path: &Path, step: u64) -> Result<(), String> {
        let t = self.t;
        let parts = t.checkpoint_parts()?;
        t.write_learned_pieces(learned, path, step, |name, out| {
            let part = parts.iter().find(|p| p.param && p.name == name);
            let part = part.ok_or_else(|| format!("internal error: no param `{name}`"))?;
            part_pieces(self, part, out)
        })
    }

    /// Sets the scale of the gradients for steps of every length.
    fn set_scale(&mut self, s: f32) {
        let steps = std::iter::once(&mut self.step).chain(&mut self.short);
        steps.for_each(|m| m.set(SCALE, s));
    }

    /// Makes the exchange of the sums of the gradients on every device.
    fn share(&mut self) -> Result<(), String> {
        let n = self.devices() as c_int;
        let cannot = |d: usize| on_device(d, "cannot make the exchange of the gradients".into());
        // SAFETY: the step's .cu defines the function with this type. The
        // arena is the step's and its models made its GPU memory.
        let made = |lib: &Library, m: &Model, shared: *mut c_void, d: usize| unsafe {
            let make = lib.sym::<ExchangeFn>(STEP, "exchange")?;
            match make(m.arena.ptr.cast(), shared, d as c_int, n) {
                p if p.is_null() => Err(cannot(d)),
                p => Ok(p),
            }
        };
        let shared = made(&self.c.lib, &self.step, std::ptr::null_mut(), 0)?;
        self.sharing = Some(Sharing::of(&self.c.lib)?);
        // What the devices share goes to the threads as an address.
        let at = shared as usize;
        let got: Vec<Result<(), String>> = std::thread::scope(|s| {
            let jobs: Vec<_> = (self.others.0.iter_mut().enumerate())
                .map(|(i, o)| {
                    s.spawn(move || {
                        select(o.gpu)?;
                        made(o.lib, &o.step, at as *mut c_void, i + 1)?;
                        o.sharing = Some(Sharing::of(o.lib)?);
                        Ok(())
                    })
                })
                .collect();
            jobs.into_iter().map(joined).collect()
        });
        got.into_iter().collect()
    }

    /// As [`Native::step_rounds`], with the devices adding up the sums of
    /// the gradients themselves while they run the batches. In a round
    /// after the first, the first device adds the sums of its batch to
    /// those of the rounds before, so the sums are added in the order of
    /// the batches. A device without a batch in a round gets the sums of
    /// the others.
    fn exchange_rounds(
        &mut self,
        k: u64,
        batches: &[Inputs],
        own: Sharing,
    ) -> Result<(Vec<f64>, f64, Exchange), (usize, String)> {
        let start = Instant::now();
        let Native {
            t,
            step,
            short,
            update,
            tokens,
            seed,
            others,
            exchanged,
            ..
        } = self;
        let (t, seed) = (*t, *seed);
        let n = 1 + others.0.len();
        let mut losses = Vec::with_capacity(batches.len());
        // The time until all batches of each round ran, and after that
        // until their sums were added up.
        let (mut ran, mut added) = (Duration::ZERO, Duration::ZERO);
        for (r, round) in batches.chunks(n).enumerate() {
            let begun = Instant::now();
            *exchanged += 1;
            let id = *exchanged;
            // Batch j(i) runs on device i, and an error of a device without
            // a batch is the update's.
            let j = |i: usize| if i < round.len() { r * n + i + 1 } else { 0 };
            let micro = |i: usize| if i == 0 && r > 0 { 2.0 } else { 1.0 };
            let mine = own.arm(step, id, round.len()).map_err(|e| (0, e))?;
            let arm = |o: &Replica| {
                let sharing = o.sharing.ok_or("internal error: no exchange")?;
                sharing.arm(&o.step, id, round.len())
            };
            let theirs: Result<Vec<Armed>, String> = others.0.iter().map(arm).collect();
            let theirs = theirs.map_err(|e| (0, e))?;
            // Each device's result and when its batch was done: a step
            // ends before its adds do.
            let got: Vec<(Result<Option<f64>, String>, Instant)> = std::thread::scope(|s| {
                // Dropped before the scope waits for the threads.
                let _mine = mine;
                let jobs: Vec<_> = (others.0.iter_mut().zip(theirs).enumerate())
                    .map(|(i, (o, armed))| {
                        let (d, batch) = (i + 1, round.get(i + 1));
                        s.spawn(move || {
                            let _armed = armed;
                            let ran = select(o.gpu).and_then(|()| {
                                let (step, short) = (&mut o.step, &mut o.short);
                                let tokens = &mut o.tokens;
                                (batch.map(|b| {
                                    run_step(t, step, short, tokens, seed, k, j(d), 1.0, b)
                                }))
                                .transpose()
                            });
                            let done = Instant::now();
                            // A device whose step failed or did not run ends
                            // the round of every device.
                            let ended = (o.sharing.map(|x| x.finish(&o.step))).transpose();
                            let got = (ran.and_then(|loss| ended.map(|_| loss)))
                                .map_err(|e| on_device(d, e));
                            (got, done)
                        })
                    })
                    .collect();
                let ran = run_step(t, step, short, tokens, seed, k, j(0), micro(0), &round[0]);
                let done = Instant::now();
                let ended = own.finish(step);
                let ran = ran.and_then(|loss| ended.map(|()| Some(loss)));
                std::iter::once((ran, done))
                    .chain(jobs.into_iter().map(joined))
                    .collect()
            });
            let done = got.iter().map(|g| g.1).max().unwrap_or(begun);
            ran += done - begun;
            added += done.elapsed();
            let got: Vec<Result<Option<f64>, String>> = got.into_iter().map(|g| g.0).collect();
            // An error names the device that failed first.
            let first = (got.iter().enumerate())
                .filter_map(|(i, g)| Some((i, g.as_ref().err()?)))
                .min_by_key(|(_, e)| e.ends_with(PEER_FAILED));
            if let Some((i, e)) = first {
                return Err((j(i), e.clone()));
            }
            losses.extend(got.into_iter().flatten().flatten());
        }
        let updated = Instant::now();
        // The update reads the sums from the states and the number of
        // batches from MICRO.
        let micro = batches.len() as f32;
        let update_on = move |u: &mut Option<Model>| {
            let u = u.as_mut().ok_or("internal error: no update")?;
            u.set(&t.t, k as f32);
            u.set(MICRO, micro);
            u.run(&[])
        };
        let loss = others.update(|| update_on(update), |o| update_on(&mut o.update))?;
        let time = Exchange {
            compute: ran,
            sum: added,
            update: updated.elapsed(),
            all: start.elapsed(),
            on_devices: true,
            ..Exchange::default()
        };
        Ok((losses, loss, time))
    }
}

/// The persistent tensors with the params that `g` trains.
fn trained_at(g: &Graph) -> Vec<usize> {
    // A slice is in the memory of the param that it is a part of.
    let trains: Vec<u32> = trained(g)
        .map(|p| match g.params[p as usize].source {
            ParamSource::Slice { parent, .. } => parent,
            ParamSource::Init(_) => p,
        })
        .collect();
    (persistents(g).enumerate())
        .filter(|(_, (x, ..))| matches!(x, Persistent::Param(p) if trains.contains(p)))
        .map(|(i, _)| i)
        .collect()
}

impl Native<'_> {
    /// Whether one of the persistent tensors `at` is NaN or infinite.
    fn any_broken(&mut self, at: Vec<usize>) -> bool {
        let mut at = at.into_iter();
        match &self.c.second {
            Some(second) => second.is_broken(self, at),
            None => at.any(|i| !self.step.is_finite(&self.c.step, i)),
        }
    }
}

/// Adds the outputs `logged` of `g` to `named`, as `model` of `g` left them.
fn name_outputs(named: &mut Named, model: &Model, g: &Graph, logged: Vec<(usize, String)>) {
    for (i, name) in logged {
        let output = &g.outputs[i].name;
        if let Some(at) = model.outputs.iter().position(|o| o.0 == *output) {
            named.add(name, model.output_data(at)[0].into());
        }
    }
}

impl Native<'_> {
    /// Runs the further graphs of step `k` on `inputs`, in order, or for step 0
    /// what a new run does before its first step.
    fn parts(&mut self, k: u64, inputs: Option<&Inputs>) -> Result<(), String> {
        let t = self.t;
        for (p, model) in t.parts.iter().zip(&mut self.short) {
            if !p.runs(k) {
                continue;
            }
            for (name, v) in p.scalars(k, self.seed) {
                model.set(name, v as f32);
            }
            match inputs.filter(|_| !p.graph.inputs.is_empty()) {
                Some(inputs) => {
                    let beside = t.input_beside(inputs)?;
                    let counted = match inputs {
                        Inputs::Tokens(batch, _) => replies::of_batch(&p.graph, batch)?,
                        Inputs::Columns(_) => Vec::new(),
                    };
                    self.tokens.run(model, inputs, &counted, &beside)?
                }
                None => model.run(&[])?,
            };
            let logged = parts::logged(&p.graph, Some(&p.name));
            name_outputs(&mut self.named, model, &p.graph, logged);
        }
        Ok(())
    }
}

impl Engine for Native<'_> {
    fn write(&mut self, saves: &Saves, path: &Path, step: u64) -> Result<(), String> {
        match saves {
            Saves::All => self.save_parts(None, path, step),
            Saves::On(base) => self.save_parts(Some(base), path, step),
            Saves::Learned(l) => self.save_learned(l, path, step),
        }
    }

    fn is_broken(&mut self) -> bool {
        let mut at = trained_at(&self.t.step);
        // The graphs declare the same params, each with slices of its own.
        for p in &self.t.parts {
            at.extend(trained_at(&p.graph));
        }
        at.sort_unstable();
        at.dedup();
        self.any_broken(at)
    }

    fn named(&mut self) -> Vec<(String, f64)> {
        self.named.take()
    }

    fn step(&mut self, k: u64, j: usize, micro: f64, inputs: &Inputs) -> Result<f64, String> {
        let (t, seed) = (self.t, self.seed);
        if self.c.second.is_some() {
            return self.step_split(k, j, inputs);
        }
        if !t.when.runs(k) {
            self.parts(k, Some(inputs))?;
            return Ok(self.last);
        }
        let (last, steps) = &mut self.timed;
        if *last != k {
            (*last, *steps) = (k, *steps + 1);
            // The first step also starts the threads and touches its memory for
            // the first time, so it counts only if it is the only one.
            if *steps == 2 {
                let models = std::iter::once(&mut self.step).chain(&mut self.short);
                models.for_each(|m| m.clock.iter_mut().for_each(|(c, _)| c.clear()));
            }
        }
        loop {
            let ran = run_step(
                t,
                &mut self.step,
                &mut self.short,
                &mut self.tokens,
                seed,
                k,
                j,
                micro,
                inputs,
            );
            // The failed step changed nothing, so it runs again on the same
            // batch with half the scale. The scale never grows again, as a step
            // that fails takes as long as one that does not.
            match (&ran, self.step.scale()) {
                (Err(e), Some(s)) if e == GRAD_TOO_LARGE && s > 1.0 => self.set_scale(s / 2.0),
                _ => {
                    self.last = ran?;
                    break;
                }
            }
        }
        let logged = parts::logged(&t.step, None);
        name_outputs(&mut self.named, &self.step, &t.step, logged);
        if micro == t.accumulate as f64 {
            self.parts(k, Some(inputs))?;
        }
        Ok(self.last)
    }

    fn devices(&self) -> usize {
        match self.c.second {
            Some(_) => 1,
            // The other part is another computer's or takes its turn.
            None if self.parts.is_some() => 2,
            None => 1 + self.others.0.len(),
        }
    }

    fn step_all(&mut self, k: u64, batches: &[Inputs]) -> Result<f64, (usize, String)> {
        if self.parts.is_some() {
            return self.step_parts(k, batches);
        }
        // The first steps upload the params and make the kernels ready, so
        // the third shows how the time of a step is spent. A batch next to
        // those of other devices and their copies takes longer than one alone,
        // so the first batch runs alone too. The step starts its sums again.
        self.rounds += 1;
        let alone = match self.rounds {
            3 => {
                let start = Instant::now();
                self.step(k, 1, 1.0, &batches[0]).map_err(|e| (1, e))?;
                Some(start.elapsed())
            }
            _ => None,
        };
        let (losses, update, time) = self.step_rounds(k, batches)?;
        if let Some(alone) = alone {
            let _ = crate::tell(&time.note(self.devices(), batches.len(), alone));
        }
        Ok(match self.t.sums_losses() {
            true => update,
            false => self.t.mean_loss(&losses),
        })
    }

    fn eval(&mut self, k: u64, batches: &[Inputs]) -> Result<f64, String> {
        self.fwd.set(&self.t.t, k as f32);
        self.fwd.set(dropout::SEED, dropout::run_seed(self.seed));
        let mut sum = 0.0;
        for batch in batches {
            let beside = self.t.input_beside(batch)?;
            sum += match self.c.second {
                Some(_) => self.eval_split(batch, &beside)?,
                None => {
                    let counted = match batch {
                        Inputs::Tokens(b, _) => replies::of_batch(self.t.evaluates(), b)?,
                        Inputs::Columns(_) => Vec::new(),
                    };
                    (self.tokens).run(&mut self.fwd, batch, &counted, &beside)?
                }
            };
        }
        Ok(sum / batches.len() as f64)
    }

    fn sample(&mut self, s: &Sampling) -> Result<String, String> {
        if self.c.second.is_some() {
            return Err(
                "a model that is split over two GPUs writes no text while it trains".into(),
            );
        }
        self.c.sample(self.t, s, &self.arena)
    }

    fn sample_rows(&mut self, s: &[TokenSampling], each: &mut Each) -> Result<(), String> {
        self.c.sample_rows(self.t, s, &self.arena, each)
    }

    fn with_rows(&mut self, f: &mut OnRows) -> Result<(), String> {
        self.c.with_rows(&self.arena, f)
    }
}

/// Compiles `p` alone for `device`, as C with the portable GEMM on the
/// processor, and runs it once on
/// each of `feeds`, the values of its inputs and of its scalars, from the
/// persistent values `start`. Gives the f32 outputs and then the persistent
/// values after each run.
pub(crate) fn run_alone(
    (device, opts): (Device, &COptions),
    p: &KernelProgram,
    layout: &Layout,
    start: &[Vec<f32>],
    feeds: &[(Vec<Values>, Vec<f32>)],
) -> Result<Vec<Vec<Vec<f32>>>, String> {
    // A check compiles its step each time, so that it sees the compiler that is
    // there now.
    let opts = COptions {
        portable_gemm: true,
        cache: None,
        ..opts.clone()
    };
    let models = [(CHECK, p, layout)].into_iter();
    let (lib, ..) = load(&opts, device, false, 0, &[], models, || {})?;
    let bytes = frugl_codegen_c::arena_bytes(p, layout) as usize;
    let arena = Rc::new(Arena::new(bytes)?);
    let names: Vec<&str> = (p.inputs.iter())
        .map(|&b| p.buffer(b).name.as_str())
        .collect();
    let mut model = Model::new(&lib, device, CHECK, p, &arena, &names)?;
    for (i, v) in start.iter().enumerate() {
        model.write(p, i, v)?;
    }
    let mut out = Vec::new();
    for (inputs, scalars) in feeds {
        model.scalars.clone_from(scalars);
        let inputs: Vec<Input> = inputs.iter().map(Input::from).collect();
        model.run(&inputs)?;
        let mut all = Vec::new();
        for i in (0..model.outputs.len()).filter(|&i| model.outputs[i].1 == DType::F32) {
            all.push(model.output_data(i).to_vec());
        }
        for (i, &b) in p.persistent.iter().enumerate() {
            let mut v = values(model.persistent(i), p.buffer(b).dtype);
            v.truncate(p.buffer(b).elems);
            all.push(v);
        }
        out.push(all);
    }
    Ok(out)
}

/// The result of [`Trainer::train_c`]: the losses and times of the run,
/// and the step's memory, which holds the trained params and optimizer
/// state. An int8 state stays one byte per value until it is saved.
pub struct NativeRun<'a> {
    pub losses: Vec<f64>,
    /// Time spent in each training step, without evaluation.
    pub times: Vec<Duration>,
    /// Why the rewards of a GRPO run failed, as in [`Run`].
    pub failed: Option<String>,
    /// Time spent in all steps with evaluation and sampling, but without
    /// loading the params.
    pub wall: Duration,
    engine: Native<'a>,
}

impl NativeRun<'_> {
    /// The batches of each part of a step, if the run cut it in two.
    pub fn parts(&self) -> Option<[usize; 2]> {
        self.engine.parts.as_ref().map(|p| p.split)
    }

    /// The mean time of each kernel in a step, for a run built with
    /// [`COptions::profile`]. The first step does not count if there are more.
    pub fn spent(&self) -> Vec<Spent> {
        let Native {
            t, c, step, short, ..
        } = &self.engine;
        let steps = self.engine.timed.1.saturating_sub(1).max(1);
        let short = (short.iter().zip(&c.short)).zip(t.same_states());
        std::iter::once(((step, &c.step), &t.step))
            .chain(short)
            .filter_map(|((m, p), g)| Some(m.clock.as_ref()?.0.spent(p, g, steps)))
            .flatten()
            .collect()
    }

    /// As [`Trainer::is_broken`], for the params that the run left.
    pub fn is_broken(&mut self) -> bool {
        self.engine.is_broken()
    }

    /// As [`Trainer::stuck`], for the optimizer state that the run left.
    pub fn stuck(&mut self) -> Option<&str> {
        let g = &self.engine.t.step;
        let (_, s) = persistents(g)
            .enumerate()
            .filter_map(|(i, (x, ..))| match x {
                Persistent::State(s) => Some((i, s)),
                Persistent::Param(_) => None,
            })
            .filter(|(_, s)| !is_carried(&g.states[*s as usize]))
            .find(|(i, _)| self.engine.any_broken(vec![*i]))?;
        Some(&g.states[s as usize].name)
    }

    /// The run with the trained params and optimizer state in an
    /// environment, as [`Trainer::run_c`] gives it.
    pub fn into_run(self) -> Run<f32> {
        let NativeRun {
            losses,
            times,
            failed,
            engine,
            ..
        } = self;
        let t = engine.t;
        let mut values = engine.into_values().into_iter();
        let Ok(env) = Env::try_from_fn(&t.step, |_, ty, _| {
            Ok::<_, Infallible>(Tensor::new(ty.shape.clone(), values.next().unwrap()))
        });
        Run {
            losses,
            env,
            times,
            failed,
        }
    }

    /// Generates text with the trained params where the step left them,
    /// as [`Trainer::sample_c`] does with a copy of them.
    pub fn sample(&mut self, s: &Sampling) -> Result<String, String> {
        self.engine.sample(s)
    }

    /// Writes the checkpoint of the trained params and optimizer state
    /// after `step` steps to `path`, as [`Trainer::checkpoint`] makes it.
    /// It reads them from the step's memory a piece at a time.
    pub fn save(&mut self, path: &Path, step: u64) -> Result<(), String> {
        self.engine.save_parts(None, path, step)
    }

    /// As [`NativeRun::save`], without the params that `base` has.
    pub fn save_on(&mut self, base: &Base, path: &Path, step: u64) -> Result<(), String> {
        self.engine.save_parts(Some(base), path, step)
    }

    /// Writes the trained params that `learned` names, those after `step`
    /// steps, to the learned file `path`, as [`Trainer::write_learned`] does,
    /// a piece at a time.
    pub fn save_learned(
        &mut self,
        learned: &Learned,
        path: &Path,
        step: u64,
    ) -> Result<(), String> {
        self.engine.save_learned(learned, path, step)
    }

    /// Writes what `saves` says of the run after `step` steps to `path`.
    pub fn save_as(&mut self, saves: &Saves, path: &Path, step: u64) -> Result<(), String> {
        Engine::write(&mut self.engine, saves, path, step)
    }
}

/// Passes the values of `part` in the memory of the step of `engine` to
/// `out` as f32, a piece at a time.
fn part_pieces(engine: &mut Native, part: &Part, out: &mut PieceOut) -> Result<(), String> {
    if let (Some(s), Source::Tensor(i)) = (&engine.c.second, &part.source) {
        return s.pieces(engine, *i, out);
    }
    let Native { t, c, step: m, .. } = engine;
    let dtype = |i: usize| c.step.buffer(c.step.persistent[i]).dtype;
    match part.source {
        Source::Tensor(i) => m.each_part(i, dtype(i), |b| value_pieces(b, dtype(i), &mut *out)),
        Source::Int8 { k, codes, scales } => {
            let q = &t.stored[k];
            let factors = values(m.bytes(scales), dtype(scales));
            m.forget(scales);
            let blocks = Fill::TASK / q.block;
            let pieces = m.bytes(codes).chunks(blocks * q.block);
            let done = (pieces.zip(factors.chunks(blocks))).try_for_each(|(c, s)| {
                let c: Vec<i8> = c.iter().map(|&b| b as i8).collect();
                out(&q.dequantize(&c, s))
            });
            m.forget(codes);
            done
        }
    }
}

type ArenaBytesFn = unsafe extern "C" fn() -> usize;
type UninitFn = unsafe extern "C" fn(*mut c_void) -> *mut c_void;
type StepFn = unsafe extern "C" fn(*mut c_void, *const *const c_void, *const f32) -> f32;
type ErrorFn = unsafe extern "C" fn(*const c_void) -> c_int;
type DataFn = unsafe extern "C" fn(*mut c_void, c_int) -> *mut c_void;
type OutputFn = unsafe extern "C" fn(*const c_void, c_int) -> *const c_void;
type ReleaseFn = unsafe extern "C" fn(*mut c_void);
type ReserveFn = unsafe extern "C" fn(*mut c_void, usize) -> c_int;
type SetWatchFn = unsafe extern "C" fn(WatchFn, *mut c_void);
type ReadPartFn = unsafe extern "C" fn(*mut c_void, c_int, usize, usize) -> *const c_void;
type ForgetFn = unsafe extern "C" fn(*mut c_void, c_int, usize, usize);
type TakeFn = unsafe extern "C" fn(*mut c_void, c_int, usize, usize) -> c_int;
type MoveFn = unsafe extern "C" fn(*mut c_void, c_int, usize, usize, usize) -> c_int;
type StopFn = unsafe extern "C" fn();
type QueueFn = unsafe extern "C" fn(*mut c_void) -> c_int;

/// The values that a step reads as one of its inputs.
#[derive(Clone, Copy)]
enum Input<'a> {
    F32(&'a [f32]),
    I32(&'a [i32]),
}

impl<'a> From<&'a Values> for Input<'a> {
    fn from(v: &'a Values) -> Input<'a> {
        match v {
            Values::F32(v) => Input::F32(v),
            Values::I32(v) => Input::I32(v),
        }
    }
}

impl Input<'_> {
    /// Where `n` values of `dtype` start, or `None` if these are fewer or of
    /// another type.
    fn start(self, dtype: DType, n: usize) -> Option<*const c_void> {
        match self {
            Input::F32(v) if dtype == DType::F32 && v.len() >= n => Some(v.as_ptr().cast()),
            Input::I32(v) if dtype == DType::I32 && v.len() >= n => Some(v.as_ptr().cast()),
            _ => None,
        }
    }
}

/// An input that a generated model reads.
struct Reads {
    /// Its position among those that [`Model::run`] takes, or `None` for a
    /// value that comes from another card.
    at: Option<usize>,
    name: String,
    dtype: DType,
    elems: usize,
}

/// One generated model in an arena, which other models may share.
struct Model<'a> {
    arena: Rc<Arena>,
    code: Code<'a>,
    /// Copies within a tensor of a CUDA model on the GPU.
    moves: Option<MoveFn>,
    /// Copies a part of a tensor from the GPU to read it and gives back the
    /// memory of a part, for a step with something in host memory.
    parts: Option<(ReadPartFn, ForgetFn)>,
    /// Moves a part of a tensor that the host wrote to the GPU, in a step that
    /// has `parts`.
    take: Option<TakeFn>,
    /// Where each persistent tensor lies in the arena, from the first call of
    /// [`Model::leaves`] on.
    places: OnceCell<Vec<usize>>,
    /// Frees what this Metal model's GPU holds of the arena. The CUDA copy
    /// of an arena is the arena's to free.
    release: Option<ReleaseFn>,
    /// The times of the kernels, for a step that is built to be timed, and
    /// the function that sets what the step calls between them.
    clock: Option<(Clock, SetWatchFn)>,
    /// Sizes of the persistent tensors.
    persistent: Vec<usize>,
    /// Names, dtypes and sizes of the outputs.
    outputs: Vec<(String, DType, usize)>,
    /// The inputs of the program, in its order.
    inputs: Vec<Reads>,
    scalar_names: Vec<String>,
    scalars: Vec<f32>,
    /// Whether the model passes values to a model on another card.
    crosses: bool,
    /// How it does, once [`Native::connect`] has set it.
    wire: Option<Arc<Wire>>,
}

/// What runs a model.
enum Code<'a> {
    /// The functions of a compiled step.
    C {
        step_v: StepFn,
        error: ErrorFn,
        data: DataFn,
        /// For a CUDA step, `data` for a caller that only reads the tensor.
        read: DataFn,
        output: OutputFn,
        _lib: PhantomData<&'a Library>,
    },
    Own(&'a Step),
    /// A step on a graphics card and its commands for the arena.
    Vulkan(&'a vulkan::Program, vulkan::Recorded),
}

impl<'a> Model<'a> {
    /// The model `name` of `lib` in `arena`. Its params and state are left
    /// as they are, for a caller that writes them all before the first
    /// step, or for a model that shares them with another one.
    /// [`Model::run`] takes the inputs named `inputs`, in that order. Every
    /// input of the program must be one of them.
    fn new(
        lib: &'a Library,
        device: Device,
        name: &str,
        p: &KernelProgram,
        arena: &Rc<Arena>,
        inputs: &[&str],
    ) -> Result<Model<'a>, String> {
        let reads = p.inputs.iter().map(|&b| {
            let b = p.buffer(b);
            let at = inputs.iter().position(|&n| n == b.name);
            if at.is_none() && !b.name.starts_with(CROSS) {
                return Err(format!(
                    "internal error: the C step has an input `{}`, not one of {inputs:?}",
                    b.name
                ));
            }
            Ok::<_, String>(Reads {
                at,
                name: b.name.clone(),
                dtype: b.dtype,
                elems: b.elems,
            })
        });
        let reads = reads.collect::<Result<_, _>>()?;
        // SAFETY: the types are those that the generated headers declare for
        // these names. The arena is checked to be large enough before a
        // function gets it. A new one holds zeros, as they need.
        unsafe {
            if lib.arena_bytes(name)? > arena.bytes {
                return Err(format!(
                    "internal error: the arena is too small for `{name}`"
                ));
            }
            let code = match lib {
                Library::Loaded(lib) => {
                    lib.sym::<UninitFn>(name, "create_uninit")?(arena.ptr.cast());
                    Code::C {
                        step_v: lib.sym(name, "step_v")?,
                        error: lib.sym(name, "error")?,
                        data: lib.sym(name, "persistent_data")?,
                        read: match device {
                            Device::Cuda | Device::CudaEmulated => {
                                lib.sym(name, "persistent_read")?
                            }
                            _ => lib.sym(name, "persistent_data")?,
                        },
                        output: lib.sym(name, "output")?,
                        _lib: PhantomData,
                    }
                }
                Library::Own(programs) => Code::Own(&programs.get(name)?.step),
                Library::Vulkan(programs) => {
                    let p = programs.get(name)?;
                    Code::Vulkan(p, p.on(arena.on_card()?)?)
                }
            };
            // The first model makes the CUDA copy of the arena as large as
            // the largest model takes, so that a larger model that shares it later does
            // not grow it, which would hold two copies at once.
            if matches!(device, Device::Cuda | Device::CudaEmulated)
                && arena.device_copy.get().is_none()
            {
                arena.device_copy.set(Some(lib.sym(name, "release")?));
                if lib.sym::<ReserveFn>(name, "reserve")?(arena.ptr.cast(), arena.asked) != 0 {
                    let host: u64 = p.host.iter().map(|&b| p.buffer(b).bytes()).sum();
                    return Err(format!(
                        "the GPU has no room for the {} the models take",
                        frugl_plan::fmt_bytes(arena.asked as u64 - host + p.cache_places().1)
                    ));
                }
            }
            // Without these functions the arena would keep what the GPU has.
            let waits = matches!(device, Device::Cuda | Device::CudaEmulated) && !p.host.is_empty();
            Ok(Model {
                arena: Rc::clone(arena),
                code,
                moves: match device {
                    Device::Cuda | Device::CudaEmulated => Some(lib.sym(name, "move")?),
                    _ => None,
                },
                parts: match (lib.sym(name, "read"), lib.sym(name, "forget")) {
                    (Ok(read), Ok(forget)) => Some((read, forget)),
                    (Err(e), _) | (_, Err(e)) if waits => return Err(e),
                    _ => None,
                },
                take: match lib.sym(name, "take") {
                    Err(e) if waits => return Err(e),
                    take => take.ok(),
                },
                places: OnceCell::new(),
                release: match device {
                    Device::Metal => Some(lib.sym(name, "release")?),
                    _ => None,
                },
                clock: (lib.sym(name, "watch").ok()).map(|set| (Clock::new(p), set)),
                // Every buffer lies in the arena, so its size fits a usize.
                persistent: (p.persistent.iter())
                    .map(|&b| {
                        let (count, elems) = p.held(b);
                        p.buffer(b).dtype.bytes(count * elems) as usize
                    })
                    .collect(),
                outputs: p
                    .outputs
                    .iter()
                    .map(|(n, b)| {
                        let buf = p.buffer(*b);
                        (n.clone(), buf.dtype, buf.bytes() as usize)
                    })
                    .collect(),
                inputs: reads,
                scalar_names: p
                    .scalars
                    .iter()
                    .map(|&b| p.buffer(b).name.clone())
                    .collect(),
                scalars: vec![0.0; p.scalars.len()],
                crosses: !p.crossings().is_empty(),
                wire: None,
            })
        }
    }

    /// Sets the runtime scalar `name` of the model, if it has one, to `v`.
    fn set(&mut self, name: &str, v: f32) {
        if let Some(i) = self.scalar_names.iter().position(|n| n == name) {
            self.scalars[i] = v;
        }
    }

    /// The scale of the gradients, if the model has one.
    fn scale(&self) -> Option<f32> {
        let i = self.scalar_names.iter().position(|n| n == SCALE)?;
        Some(self.scalars[i])
    }

    /// Zeroes the states of this model of program `p`, the KV cache, as
    /// in a new arena. The first token may go to the step model, whose
    /// attention multiplies the values of the positions after it by zero.
    fn clear_states(&mut self, p: &KernelProgram) {
        for (i, &k) in p.persistent.iter().enumerate() {
            if p.buffer(k).kind != BufKind::Param {
                self.persistent(i).fill(0);
            }
        }
    }

    /// The persistent tensors `at`, which are in f32, as [`Model::bytes`]
    /// gives them.
    fn read(&mut self, at: &[usize]) -> Vec<&[f32]> {
        let read = |&i: &usize| {
            let b = self.bytes(i);
            // SAFETY: `check` says that it is aligned, and any four bytes
            // are an f32.
            unsafe { std::slice::from_raw_parts(b.as_ptr().cast::<f32>(), b.len() / 4) }
        };
        at.iter().map(read).collect()
    }

    /// The persistent tensor `i` for reading only. A CUDA step does not
    /// upload it again, as it does after [`Model::persistent`].
    fn bytes(&self, i: usize) -> &[u8] {
        let p = match &self.code {
            // SAFETY: as in `persistent`.
            Code::C { read, .. } => unsafe { read(self.arena.ptr.cast(), i as c_int) },
            Code::Own(step) => self.arena.at(step.persistent()[i]),
            Code::Vulkan(p, _) => (self.arena).off_card(p.persistent[i], self.persistent[i]),
        };
        self.arena.check(p, self.persistent[i]);
        // SAFETY: as in `persistent`.
        unsafe { std::slice::from_raw_parts(p.cast(), self.persistent[i]) }
    }

    /// Whether the persistent tensor `i` of its program `p` has only finite
    /// values.
    fn is_finite(&mut self, p: &KernelProgram, i: usize) -> bool {
        let dtype = p.buffer(p.persistent[i]).dtype;
        let look = |b: &[u8]| all_finite(b, dtype).then_some(()).ok_or(());
        self.each_part(i, dtype, look).is_ok()
    }

    /// Gives back the memory that [`Model::bytes`] took for the persistent
    /// tensor `i`, if the GPU has it and the step needs the memory for what
    /// waits there.
    fn forget(&mut self, i: usize) {
        if let Some((_, forget)) = self.parts {
            // SAFETY: the function is one of the model's, whose arena this is.
            // No caller keeps a slice of the tensor, as this takes `&mut`.
            unsafe { forget(self.arena.ptr.cast(), i as c_int, 0, self.persistent[i]) };
        }
    }

    /// Calls `f` with the bytes of the persistent tensor `i`, stored as `dtype`,
    /// in order and for reading only, until it fails. If the step needs the host
    /// memory for what waits there, the tensor comes from the GPU in parts and
    /// each one makes room for the next. Otherwise it comes whole, as one whose
    /// scales come after its codes does.
    fn each_part<E>(
        &mut self,
        i: usize,
        dtype: DType,
        mut f: impl FnMut(&[u8]) -> Result<(), E>,
    ) -> Result<(), E> {
        // Whole pieces of `value_pieces`.
        const PART: usize = 512 << 10;
        let Some((read, forget)) = self.parts.filter(|_| !dtype.is_quantized()) else {
            let done = f(self.bytes(i));
            self.forget(i);
            return done;
        };
        let (h, bytes) = (self.arena.ptr.cast(), self.persistent[i]);
        for from in (0..bytes).step_by(PART) {
            let n = PART.min(bytes - from);
            // SAFETY: the functions are those of the model, whose arena this is,
            // and the part lies in its tensor `i`.
            let p = unsafe { read(h, i as c_int, from, n) };
            self.arena.check(p, n);
            // SAFETY: as in `persistent`. `f` cannot keep the slice.
            let done = f(unsafe { std::slice::from_raw_parts(p.cast(), n) });
            // SAFETY: as above. No caller keeps a slice of the tensor, as this
            // takes `&mut`.
            unsafe { forget(h, i as c_int, from, n) };
            done?;
        }
        Ok(())
    }

    fn persistent(&mut self, i: usize) -> &mut [u8] {
        let p = match &self.code {
            // SAFETY: the function is one of the model's, whose arena this is.
            Code::C { data, .. } => unsafe { data(self.arena.ptr.cast(), i as c_int) },
            Code::Own(step) => self.arena.at(step.persistent()[i]),
            Code::Vulkan(p, _) => {
                let (at, bytes) = (p.persistent[i], self.persistent[i]);
                if self.arena.written.get() != Some((at, bytes)) {
                    self.arena.onto_card().unwrap_or_else(|e| card_stopped(&e));
                }
                let p = self.arena.off_card(at, bytes);
                self.arena.written.set(Some((at, bytes)));
                p
            }
        };
        self.arena.check(p, self.persistent[i]);
        // SAFETY: the bytes lie in the arena, which starts as zeros and lives
        // as long as the model. The models of an arena run one at a time. No
        // caller keeps a slice of one while another runs.
        unsafe { std::slice::from_raw_parts_mut(p.cast(), self.persistent[i]) }
    }

    /// The first `n` persistent tensors.
    fn first_persistents(&mut self, n: usize) -> Vec<&mut [u8]> {
        self.persistents(0..n)
    }

    /// The persistent tensors `at`, each of which is there once.
    fn persistents(&mut self, at: impl Iterator<Item = usize>) -> Vec<&mut [u8]> {
        let slices: Vec<_> = at.map(|i| std::ptr::from_mut(self.persistent(i))).collect();
        // SAFETY: the tensors do not overlap, and `self` stays borrowed as
        // long as the slices.
        slices.into_iter().map(|p| unsafe { &mut *p }).collect()
    }

    /// Copies part `from` of the `parts` equal parts of persistent tensor `i`
    /// over part `to`, on the GPU if the tensor is there.
    fn move_part(&mut self, i: usize, parts: usize, to: usize, from: usize) -> Result<(), String> {
        let bytes = self.persistent[i] / parts;
        assert!(to < parts && from < parts && to != from);
        if let Code::Vulkan(p, _) = &self.code {
            self.arena.onto_card()?;
            let at = |part: usize| p.persistent[i] + (part * bytes) as u64;
            return self.arena.on_card()?.copy_within(at(from), at(to), bytes);
        }
        let Some(moves) = self.moves else {
            let part = from * bytes..(from + 1) * bytes;
            self.persistent(i).copy_within(part, to * bytes);
            return Ok(());
        };
        // SAFETY: the function is one of the model's, whose arena this is, and
        // both parts lie in the tensor and do not overlap.
        failure(unsafe {
            let m = self.arena.ptr.cast();
            moves(m, i as c_int, to * bytes, from * bytes, bytes)
        })
    }

    /// The values of the persistent tensors of program `p`, as f32. The
    /// memory after them goes back to the system first, and each tensor's
    /// memory once it is copied, so this takes little more memory than the
    /// persistent tensors. No other model may use the arena then.
    fn into_values(mut self, p: &KernelProgram) -> Vec<Vec<f32>> {
        if self.arena.device_copy.get().is_some() {
            // A CUDA step keeps the tensors in device memory. Reading each
            // one copies it to the arena, which must happen before the
            // device memory is freed.
            for i in 0..self.persistent.len() {
                self.persistent(i);
            }
            self.arena.release_device_copy();
        }
        if let Some(release) = self.release.take() {
            // The GPU must let go of the pages before they are replaced.
            // SAFETY: the function is one of the model's, whose arena this is.
            unsafe { release(self.arena.ptr.cast()) };
        }
        let base = self.arena.ptr as usize;
        let end = (0..self.persistent.len())
            .map(|i| {
                let t = self.persistent(i);
                t.as_ptr() as usize - base + t.len()
            })
            .max()
            .unwrap_or(0);
        self.arena.discard(end, self.arena.bytes - end);
        (0..self.persistent.len())
            .map(|i| {
                let t = self.persistent(i);
                let (v, offset, len) = (
                    values(t, p.buffer(p.persistent[i]).dtype),
                    t.as_ptr() as usize - base,
                    t.len(),
                );
                self.arena.discard(offset, len);
                v
            })
            .collect()
    }

    /// Sets the params of program `p`, which are its first persistent
    /// tensors, to the root params of `env`.
    fn write_params(&mut self, p: &KernelProgram, env: &Env<f32>) -> Result<(), String> {
        let params = env.params.iter().flatten();
        for (i, t) in params.take(p.persistent.len()).enumerate() {
            self.write(p, i, &t.data)?;
        }
        Ok(())
    }

    /// Sets persistent tensor `i` of program `p`, stored as f32, bf16, f16,
    /// i8, q8 or q4, to `vals`, as [`Model::fill`] sets it.
    fn write(&mut self, p: &KernelProgram, i: usize, vals: &[f32]) -> Result<(), String> {
        let mut f = self.fill(p, i, vals.len(), None)?;
        f.put(Piece::F32(vals));
        f.finish()
    }

    /// A [`Fill`] that sets persistent tensor `i` of program `p` to `n`
    /// values, which go where `leaves` says. It fails unless the tensor has `n`
    /// values of a type it stores.
    fn fill(
        &mut self,
        p: &KernelProgram,
        i: usize,
        n: usize,
        leaves: Option<Leaves>,
    ) -> Result<Fill<'_>, String> {
        let b = p.buffer(p.persistent[i]);
        let known = matches!(
            b.dtype,
            DType::F32
                | DType::BF16
                | DType::F16
                | DType::I8
                | DType::Q8
                | DType::Q4
                | DType::Ternary
                | DType::Fp4
        );
        if !known || b.elems != n {
            return Err(format!(
                "internal error: `{}` is {} x {} in the C step, {n} values given",
                b.name, b.elems, b.dtype,
            ));
        }
        let out = match &leaves {
            // The caller writes all of it before the next step. `persistent`
            // would copy back the parts that are on the GPU.
            Some(l) => {
                let to = self.arena.at(l.at as u64);
                self.arena.check(to, self.persistent[i]);
                // SAFETY: as in `persistent`.
                unsafe { std::slice::from_raw_parts_mut(to.cast(), self.persistent[i]) }
            }
            None => self.persistent(i),
        };
        Ok(Fill {
            name: b.name.clone(),
            dtype: b.dtype,
            elems: b.elems,
            out,
            at: 0,
            x: Vec::new(),
            leaves,
            left: [0; 2],
            failed: Ok(()),
        })
    }

    /// Where the persistent tensor `i` goes from the arena, for a run that
    /// keeps little of the model in host memory: to the GPU or to the disk.
    /// `None` if the arena keeps it.
    fn leaves(&self, i: usize) -> Option<Leaves> {
        if self.take.is_none() && self.arena.disk_at.is_none() {
            return None;
        }
        // `bytes` copies back what is on the GPU, so it is asked only once,
        // when a run starts to load and nothing is there.
        let places = self.places.get_or_init(|| {
            let place = |i| self.bytes(i).as_ptr() as usize - self.arena.ptr as usize;
            (0..self.persistent.len()).map(place).collect()
        });
        let at = places[i];
        let to_gpu = match self.arena.disk_at {
            Some(disk) if at + self.persistent[i] > disk => None,
            _ => Some((self.take?, i as c_int)),
        };
        Some(Leaves {
            arena: Rc::clone(&self.arena),
            at,
            to_gpu,
        })
    }

    /// The position of the forward model's logits among its outputs.
    fn logits(&self) -> Result<usize, String> {
        self.outputs
            .iter()
            .position(|o| o.0 == LOGITS && o.1 == DType::F32)
            .ok_or_else(|| format!("internal error: the C model has no f32 `{LOGITS}`"))
    }

    /// Calls `f` with the logits that this forward model of `t` gives with
    /// its params. It keeps no cache, so it runs the whole model for every
    /// token.
    fn forward_logits<R>(
        &mut self,
        t: &Trainer,
        f: impl FnOnce(&mut Logits, bool) -> Result<R, String>,
    ) -> Result<R, String> {
        let out = self.logits()?;
        let stride = crate::sample::stride(&t.fwd)?;
        let n = t.shape[0] * t.shape[1];
        let mut model = Forward {
            m: self,
            t,
            out,
            stride,
            idx: vec![0; n],
        };
        f(&mut model, false)
    }

    /// The values of output `i` after the last step.
    fn output_data(&self, i: usize) -> &[f32] {
        let bytes = self.outputs[i].2;
        let p = match &self.code {
            // SAFETY: the function is one of the model's, whose arena this is.
            Code::C { output, .. } => unsafe { output(self.arena.ptr.cast(), i as c_int) },
            Code::Own(step) => self.arena.at(step.outputs()[i]),
            Code::Vulkan(p, _) => self.arena.off_card(p.outputs[i], bytes),
        };
        self.arena.check(p, bytes);
        // SAFETY: the bytes lie in the arena, aligned. Any four are an f32.
        // The callers copy them before another model of the arena runs.
        unsafe { std::slice::from_raw_parts(p.cast(), bytes / 4) }
    }

    /// Runs a model with the inputs of [`BATCH`] on a batch and returns
    /// its loss.
    fn run_batch(
        &mut self,
        idx: &[i32],
        tgt: &[i32],
        mask: &[f32],
        [adv, reward]: [&[f32]; 2],
        counted: &[i32],
        beside: &Beside,
    ) -> Result<f64, String> {
        self.run(&[
            Input::I32(idx),
            Input::I32(tgt),
            Input::F32(mask),
            Input::F32(adv),
            Input::I32(counted),
            Input::F32(&beside.grams),
            Input::F32(&beside.image),
            Input::F32(&beside.at),
            Input::F32(reward),
        ])
    }

    /// Runs a model with the inputs of [`TOKENS`], of which only the prefill
    /// of a recurrent model reads `from`, the first position, and only a
    /// model on rows the last position of all rows. A model that reads
    /// pictures needs `shown`, one that reads n-grams the `grams` of its
    /// tokens and one that draws on rows the `draws` (see
    /// [`crate::draw::DRAW`]).
    fn run_tokens(
        &mut self,
        idx: &[i32],
        pos: &[i32],
        from: &[i32],
        shown: Option<&mut Shown>,
        grams: &[f32],
        draws: &[f32],
    ) -> Result<f64, String> {
        let last = [pos.iter().copied().max().unwrap_or(0)];
        let [mut image, mut at] = [&[][..]; 2];
        if let Some(shown) = shown {
            shown.fill(from[0] as usize, idx.len());
            (image, at) = (&shown.image, &shown.at);
        }
        self.run(&[
            Input::I32(idx),
            Input::I32(pos),
            Input::I32(from),
            Input::F32(image),
            Input::F32(at),
            Input::F32(grams),
            Input::I32(&last),
            Input::F32(draws),
        ])
    }

    /// Runs one step on `data`, the inputs named as [`Model::new`] was
    /// given them, and returns its loss. An input may hold more values than
    /// the step reads.
    fn run(&mut self, data: &[Input]) -> Result<f64, String> {
        let starts = self.inputs.iter().map(|r| {
            let Some(at) = r.at else {
                return Ok(std::ptr::null());
            };
            let start = data.get(at).and_then(|d| d.start(r.dtype, r.elems));
            start.ok_or_else(|| {
                format!(
                    "internal error: the C step reads {} x {} from `{}`, not what it was given",
                    r.elems, r.dtype, r.name
                )
            })
        });
        let mut inputs = starts.collect::<Result<Vec<_>, String>>()?;
        let cross = self.wire.as_deref().map(Wire::cross);
        match &cross {
            Some(cross) => inputs.push(std::ptr::from_ref(cross).cast()),
            None if self.crosses => return Err("internal error: half a model runs alone".into()),
            None => {}
        }
        // SAFETY: the code is the model's, whose arena this is. Each input
        // has the values that the step reads, and after them comes how a step
        // passes values to another card. `scalars` has one value for each
        // scalar of the program.
        unsafe {
            let (step_v, error) = match &self.code {
                Code::C { step_v, error, .. } => (step_v, error),
                Code::Own(step) => {
                    return (step.run(self.arena.ptr, &inputs, &self.scalars))
                        .map(|loss| loss as f64)
                        .map_err(|_| {
                            let index = || "the step failed: a token index is out of range".into();
                            self.arena.lost().unwrap_or_else(index)
                        });
                }
                Code::Vulkan(p, commands) => {
                    self.arena.onto_card()?;
                    let memory = self.arena.on_card()?;
                    return (p.run(memory, commands, &inputs, &self.scalars)).map(|l| l as f64);
                }
            };
            let m = self.arena.ptr.cast();
            if let Some((clock, set)) = &mut self.clock {
                clock.start();
                // The step calls `watch` with the clock before it returns, and
                // nothing else uses the clock until then.
                set(Clock::watch, std::ptr::from_mut(clock).cast());
            }
            let loss = step_v(m, inputs.as_ptr(), self.scalars.as_ptr());
            if let Some((clock, _)) = &mut self.clock {
                clock.lap(0);
            }
            failure(error(m))
                .map_err(|e| self.arena.lost().unwrap_or(e))
                .map(|()| loss as f64)
        }
    }
}

/// The forward model of a [`Trainer`], which keeps no cache, as a model
/// that predicts the next token.
struct Forward<'m, 'a> {
    m: &'m mut Model<'a>,
    t: &'m Trainer,
    /// The position of the logits among the outputs, and the rows between
    /// those of two tokens.
    out: usize,
    stride: usize,
    idx: Vec<i32>,
}

impl Forward<'_, '_> {
    /// Runs the model on the tokens `ctx` from position 0.
    fn run(&mut self, ctx: &[u32]) -> Result<(), String> {
        for (d, &k) in self.idx.iter_mut().zip(ctx) {
            *d = k as i32;
        }
        let n = self.idx.len();
        let (tgt, ones) = (vec![0; n], vec![1.0; n]);
        let tokens: Vec<f64> = self.idx.iter().map(|&k| k.into()).collect();
        let beside = self.t.beside(&tokens, &[])?;
        self.m
            .run_batch(&self.idx, &tgt, &ones, [&ones; 2], &[], &beside)
            .map(|_| ())
    }
}

impl Predict for Forward<'_, '_> {
    fn logits(&mut self, feed: Feed) -> Result<Vec<f64>, String> {
        let Feed::Window(ctx, _) = feed else {
            unreachable!("the forward model keeps no cache")
        };
        self.run(ctx)?;
        let logits = self.m.output_data(self.out);
        let width = logits.len() / self.idx.len();
        Ok(logits[(ctx.len() - 1) * self.stride * width..][..width]
            .iter()
            .map(|&v| v as f64)
            .collect())
    }

    fn window(&mut self, tokens: &[u32]) -> Result<crate::blocks::Rows, String> {
        self.run(tokens)?;
        let (g, t) = (&self.t.fwd, self.t.shape[1]);
        let drafts = g.outputs.iter().find(|o| o.name == crate::DRAFTS).unwrap();
        let stride = crate::places::stride(g, drafts.node, self.t.shape).unwrap();
        let at = (self.m.outputs.iter()).position(|o| o.0 == crate::DRAFTS);
        let at = at.ok_or("internal error: the C model has no `drafts`")?;
        let width = self.m.output_data(self.out).len() / self.idx.len();
        let rows =
            |o: usize, stride: usize| crate::blocks::rows(self.m.output_data(o), width, stride, t);
        Ok(crate::blocks::Rows {
            next: rows(self.out, self.stride),
            guesses: rows(at, stride),
            width,
        })
    }
}

impl Drop for Model<'_> {
    fn drop(&mut self) {
        if let Some(release) = self.release {
            // SAFETY: the function is one of the model's, whose arena this is.
            unsafe { release(self.arena.ptr.cast()) };
        }
    }
}

/// Sets a persistent tensor from its values, given a piece at a time in
/// order. An f32 tensor takes each value, a bf16 or f16 one each value
/// rounded to nearest even, which keeps a value that came from bf16 exactly
/// in bf16, and an i8 one each value as an integer. A quantized tensor quantizes them a few
/// blocks at a time, so no copy of the tensor is made. A large piece is
/// split among all cores. A ternary tensor only holds values from a file that
/// it stores as they are.
struct Fill<'a> {
    name: String,
    dtype: DType,
    elems: usize,
    out: &'a mut [u8],
    /// The values given so far.
    at: usize,
    /// The values of a block not yet quantized, fewer than it has.
    x: Vec<f32>,
    /// Where the tensor goes while it is written, if it does not stay.
    leaves: Option<Leaves>,
    /// The bytes that went there so far, or were checked if it stays: of the
    /// codes and the scales of a quantized tensor, else of the values and none.
    left: [usize; 2],
    /// The first failure on the way there.
    failed: Result<(), String>,
}

/// Quantizes the whole blocks `x` to the start of `codes` and `scales`. False if
/// ternary does not hold them.
fn quantize_exact(dtype: DType, x: &[f32], codes: &mut [u8], scales: &mut [u8]) -> bool {
    let codes = &mut codes[..dtype.code_bytes(x.len()) as usize];
    let scales = &mut scales[..dtype.scale_bytes(x.len()) as usize];
    quantize_into(dtype, x, codes, scales);
    dtype != DType::Ternary || values(&[&*codes, &*scales].concat(), dtype) == x
}

/// The bytes of a file of the model `params` that are on the disk at once while
/// it downloads: all of them if they have room beside the weights there.
fn piece(params: &Params) -> Result<u64, String> {
    // Taking the room is the test. What a disk says is free can be more.
    let room = params.room();
    let what = "the model's files, which download one at a time beside those weights,";
    let take = |room: u64| Arena::mapped(room as usize, true)?.lay_on_disk(0, what, None);
    match room {
        0 => Ok(u64::MAX),
        _ => match take(room) {
            Ok(()) => Ok(u64::MAX),
            Err(e) if room <= PIECE => Err(e),
            Err(_) => take(PIECE).map(|()| PIECE),
        },
    }
}

/// A tensor of `arena` that goes to the GPU or to the file of the arena a part
/// at a time while a [`Fill`] writes it. The memory of each part is free for the
/// next one.
struct Leaves {
    arena: Rc<Arena>,
    /// Where it lies in the arena.
    at: usize,
    /// The function that takes it to the GPU and its place in the model.
    to_gpu: Option<(TakeFn, c_int)>,
}

impl Leaves {
    /// The bytes of a part. A program can hold a weight of all layers in one
    /// tensor, which is a large part of the model.
    const PART: usize = 2 << 20;

    /// Moves `part` of the tensor, which nobody uses in the arena after this.
    fn take(&self, part: Range<usize>) -> Result<(), String> {
        let Some((take, i)) = self.to_gpu else {
            // The start of the tensor may stay in memory.
            let from = self.arena.disk_at.expect("a file holds them");
            let at = from.max(self.at + part.start);
            let len = (self.at + part.end).saturating_sub(at);
            if len == 0 {
                return Ok(());
            }
            // SAFETY: the arena has these bytes and nothing writes them now.
            let bytes = unsafe { std::slice::from_raw_parts(self.arena.ptr.add(at), len) };
            let wrote = Written::new((at - from) as u64, bytes);
            self.arena.wrote.borrow_mut().push(wrote);
            return self.arena.write_out(at, len);
        };
        // SAFETY: the function is one of a model in this arena, and the part
        // lies in its tensor `i`.
        failure(unsafe { take(self.arena.ptr.cast(), i, part.start, part.len()) })
    }
}

impl Fill<'_> {
    /// The values that one thread stores or quantizes at once, whole
    /// blocks.
    const TASK: usize = 1 << 14;

    /// The values that one thread reads and stores at once, whole blocks: a
    /// row of the blocks of an FP8 matrix of 2,048 columns. They fit in the
    /// cache of a core.
    const PART: usize = 1 << 18;

    /// Checks that every value was given. A quantized tensor holds whole
    /// blocks, so none waits in `x` then. Fails if ternary rounded a value and if
    /// one became infinite in f16, as the model would then compute NaN and write
    /// nothing.
    fn finish(mut self) -> Result<(), String> {
        debug_assert_eq!(self.at, self.elems);
        debug_assert!(self.x.is_empty());
        self.leave(1);
        self.failed
    }

    /// The values that fill about a part of [`Leaves`], or all if the tensor
    /// stays.
    fn at_once(&self) -> usize {
        let block = self.dtype.block();
        let part = Leaves::PART / self.dtype.bytes(block) as usize * block;
        match self.leaves {
            Some(_) => part.next_multiple_of(Self::PART),
            None => self.elems.max(1),
        }
    }

    /// The bytes that the first `n` values take: of the codes and the scales of
    /// a q8 or q4 tensor, else of the values and none.
    fn bytes_of(&self, n: usize) -> [usize; 2] {
        match self.dtype.is_quantized() {
            true => [self.dtype.code_bytes(n), self.dtype.scale_bytes(n)].map(|b| b as usize),
            false => [n * self.dtype.size(), 0],
        }
    }

    /// Checks what was written since the last call and lets it go where the
    /// tensor goes, if that is `least` bytes or more.
    fn leave(&mut self, least: usize) {
        let done = self.bytes_of(self.at - self.x.len());
        if self.failed.is_err() || done[0] + done[1] < self.left[0] + self.left[1] + least {
            return;
        }
        let codes = self.bytes_of(self.elems)[0];
        let parts = [self.left[0]..done[0], codes + self.left[1]..codes + done[1]];
        self.left = done;
        if self.dtype == DType::F16 && any_infinite(&self.out[parts[0].clone()]) {
            self.failed = Err(format!(
                "`{}` has a value beyond 65504, the largest in f16. Use `--weights bf16`, which \
                 takes as much memory",
                self.name
            ));
        } else if let Some(leaves) = &self.leaves {
            let parts = parts.into_iter().filter(|p| !p.is_empty());
            self.failed = parts.into_iter().try_for_each(|p| leaves.take(p));
        }
    }

    /// Stores the next values, as [`Store::put`] does.
    fn store(&mut self, mut piece: Piece) {
        let dtype = self.dtype;
        if !dtype.is_quantized() {
            let size = dtype.size();
            let out = self.out[self.at * size..].chunks_mut(Self::TASK * size);
            in_parallel(piece.chunks(Self::TASK).zip(out), |(piece, out)| {
                match (piece, dtype) {
                    (Piece::Bf16(v), DType::BF16) => store(out, v, |h| h.to_ne_bytes()),
                    (Piece::Bf16(v), _) => store_as(dtype, out, v, bf16_to_f32),
                    (Piece::F32(v), _) => store_as(dtype, out, v, |x| x),
                }
            });
            self.at += piece.len();
            return;
        }
        // The block that waits in `x` comes first.
        if !self.x.is_empty() {
            let (now, rest) = piece.split_at(piece.len().min(dtype.block() - self.x.len()));
            now.extend_f32(&mut self.x);
            self.at += now.len();
            piece = rest;
            if self.x.len() < dtype.block() {
                return;
            }
            self.quantize();
        }
        let (now, rest) = piece.split_at(piece.len() / dtype.block() * dtype.block());
        let (codes, scales) = self.out.split_at_mut(dtype.code_bytes(self.elems) as usize);
        let codes = codes[dtype.code_bytes(self.at) as usize..]
            .chunks_mut(dtype.code_bytes(Self::TASK) as usize);
        let scales = scales[dtype.scale_bytes(self.at) as usize..]
            .chunks_mut(dtype.scale_bytes(Self::TASK) as usize);
        let tasks = now.chunks(Self::TASK).zip(codes).zip(scales);
        let rounded = AtomicBool::new(false);
        in_parallel(tasks, |((piece, codes), scales)| {
            let exact = match piece {
                Piece::F32(v) => quantize_exact(dtype, v, codes, scales),
                Piece::Bf16(_) => {
                    let mut x = Vec::with_capacity(piece.len());
                    piece.extend_f32(&mut x);
                    quantize_exact(dtype, &x, codes, scales)
                }
            };
            if !exact {
                rounded.store(true, Ordering::Relaxed);
            }
        });
        if rounded.into_inner() {
            self.failed = Err(crate::checkpoint::not_ternary(&self.name));
        }
        self.at += now.len();
        rest.extend_f32(&mut self.x);
        self.at += rest.len();
    }
}

/// Whether a value of `out`, in f16, is infinite.
fn any_infinite(out: &[u8]) -> bool {
    let infinite = |v: &[u8; 2]| u16::from_ne_bytes(*v) & 0x7fff == 0x7c00;
    let found = AtomicBool::new(false);
    in_parallel(out.chunks(2 * Fill::TASK), |part| {
        // A loop without an early end looks at several values at once.
        let any = |v: &[[u8; 2]]| v.iter().fold(false, |any, v| any | infinite(v));
        if part.as_chunks().0.chunks(4096).any(any) {
            found.store(true, Ordering::Relaxed);
        }
    });
    found.into_inner()
}

impl Store for Fill<'_> {
    fn dtype(&self) -> DType {
        self.dtype
    }

    fn put(&mut self, piece: Piece) {
        for part in piece.chunks(self.at_once()) {
            self.store(part);
            self.leave(Leaves::PART);
        }
    }

    fn put_part(&mut self, range: Range<usize>, read: &ReadRange) -> Result<(), String> {
        let (dtype, all, step) = (self.dtype, self.elems, self.at_once());
        let n = range.end.min(all);
        (self.at, self.left) = (range.start, self.bytes_of(range.start));
        let failed = Mutex::new(None);
        for start in (range.start..n).step_by(step) {
            let end = n.min(start + step);
            let store = |at: usize, out: &mut [u8], scales: &mut [u8]| {
                if failed.lock().unwrap().is_some() {
                    return;
                }
                match read(at..end.min(at + Self::PART)) {
                    Ok(x) if dtype.is_quantized() => {
                        if !quantize_exact(dtype, &x, out, scales) {
                            *failed.lock().unwrap() =
                                Some(crate::checkpoint::not_ternary(&self.name));
                        }
                    }
                    Ok(x) => store_as(dtype, out, &x, |x| x),
                    Err(e) => *failed.lock().unwrap() = Some(e),
                }
            };
            let starts = (start..end).step_by(Self::PART);
            if dtype.is_quantized() {
                let (codes, scales) = self.out.split_at_mut(dtype.code_bytes(all) as usize);
                let codes = codes[dtype.code_bytes(start) as usize..]
                    .chunks_mut(dtype.code_bytes(Self::PART) as usize);
                let scales = scales[dtype.scale_bytes(start) as usize..]
                    .chunks_mut(dtype.scale_bytes(Self::PART) as usize);
                in_parallel(starts.zip(codes).zip(scales), |((at, c), s)| {
                    store(at, c, s)
                });
            } else {
                let out = self.out[start * dtype.size()..].chunks_mut(Self::PART * dtype.size());
                in_parallel(starts.zip(out), |(at, out)| store(at, out, &mut []));
            }
            if let Some(e) = failed.lock().unwrap().take() {
                return Err(e);
            }
            self.at = end;
            self.leave(Leaves::PART);
        }
        // The rest of this part goes too, so that `finish` finds nothing more.
        self.leave(1);
        (self.at, self.left) = (all, self.bytes_of(all));
        std::mem::replace(&mut self.failed, Ok(()))
    }
}

impl Fill<'_> {
    /// Quantizes the block that waits in `x`.
    fn quantize(&mut self) {
        let (dtype, start) = (self.dtype, self.at - self.x.len());
        let (codes, scales) = self.out.split_at_mut(dtype.code_bytes(self.elems) as usize);
        let (c, s) = (dtype.code_bytes(start), dtype.scale_bytes(start));
        let (codes, scales) = (&mut codes[c as usize..], &mut scales[s as usize..]);
        if !quantize_exact(dtype, &self.x, codes, scales) {
            self.failed = Err(crate::checkpoint::not_ternary(&self.name));
        }
        self.x.clear();
    }
}

/// Runs `f` on each of `tasks` on `$FRUGL_THREADS` threads if that is a
/// positive number, as the generated C does, or on all cores. Each thread
/// takes the next task when it is done with one.
pub(crate) fn in_parallel<T: Send>(tasks: impl Iterator<Item = T>, f: impl Fn(T) + Sync) {
    let tasks: Vec<T> = tasks.collect();
    let threads = asked("FRUGL_THREADS")
        .unwrap_or_else(|| std::thread::available_parallelism().map_or(1, |n| n.get()));
    let threads = threads.min(tasks.len());
    let tasks = Mutex::new(tasks.into_iter());
    let next = || tasks.lock().unwrap().next();
    let work = || {
        while let Some(t) = next() {
            f(t);
        }
    };
    std::thread::scope(|s| {
        for _ in 1..threads {
            s.spawn(work);
        }
        work();
    });
}

/// Stores the values that `x` gives of `v` in `out`, as f32, bf16, f16 or
/// i8. The loop of each type is one of its own, which runs several values at
/// once.
fn store_as<T: Copy>(dtype: DType, out: &mut [u8], v: &[T], x: impl Fn(T) -> f32) {
    match dtype {
        DType::F32 => store(out, v, |t| x(t).to_ne_bytes()),
        DType::BF16 => store(out, v, |t| to_bf16(x(t)).to_ne_bytes()),
        DType::F16 => store(out, v, |t| to_f16(x(t)).to_ne_bytes()),
        _ => store(out, v, |t| [x(t) as i8 as u8]),
    }
}

/// Sets the values of `N` bytes in `out` to what `bytes` gives for those of
/// `v`.
fn store<T: Copy, const N: usize>(out: &mut [u8], v: &[T], bytes: impl Fn(T) -> [u8; N]) {
    for (d, &t) in out.as_chunks_mut().0.iter_mut().zip(v) {
        *d = bytes(t);
    }
}

/// Size granule of an arena: a memory page on Apple silicon and a whole
/// number of pages elsewhere, so that a GPU can use the arena's pages
/// without copying them. Some Linux kernels on arm64 have pages of 64 KiB,
/// and giving back a part of a page there clears all of it.
const PAGE: usize = if cfg!(target_os = "macos") {
    1 << 14
} else {
    1 << 16
};

/// The least bytes of an arena that asks for huge pages: one huge page of
/// x86-64 and of arm64 with pages of 4 KiB. A smaller arena has none.
const HUGE_ARENA: usize = 2 << 20;

/// A zeroed, page-aligned mapping. Its pages take memory only once a step
/// touches them, so a model that never runs, or memory that a step never
/// reaches, costs nothing. On Linux a large arena may get huge pages, and
/// then a touch takes the whole huge page around it.
struct Arena {
    ptr: *mut u8,
    bytes: usize,
    /// The bytes that its models take, without what rounds them to pages.
    /// The GPU's copy of the arena holds only these.
    asked: usize,
    /// Frees the copy of the arena in CUDA device memory, which every model
    /// in the arena shares, so the arena frees it and not a model.
    device_copy: Cell<Option<ReleaseFn>>,
    /// The arena of a graphics card that runs the models through Vulkan.
    card: OnceCell<vulkan::Memory>,
    /// The tensor that the caller may have written since, and the card has
    /// not. All others are on the card.
    written: Cell<Option<(u64, usize)>>,
    /// Whether pages hold tensors that came from the card.
    read: Cell<bool>,
    /// Where the part starts that a file holds, if one does.
    disk_at: Option<usize>,
    /// This file. Windows deletes one from [`sys::open_unnamed`] when it closes,
    /// which is after the arena is unmapped.
    file: Cell<Option<std::fs::File>>,
    /// What went to it since somebody took this.
    wrote: RefCell<Vec<Written>>,
    /// What brings the experts that stay in the files of the model.
    experts: RefCell<Option<Experts>>,
}

/// What [`Arena::lay_on_disk`] says that it holds.
const WEIGHTS: &str = "the weights";

impl Arena {
    fn new(bytes: usize) -> Result<Arena, String> {
        Arena::mapped(bytes, false)
    }

    /// The arena for training with the step `p` on `device`. On a CUDA GPU
    /// this computer holds only what waits in its memory, so the arena may be
    /// larger than that memory. What it holds from `disk_at` on lies in a file.
    fn to_train(
        bytes: usize,
        device: Device,
        p: &KernelProgram,
        disk_at: Option<usize>,
        stored: Option<&OnDisk>,
    ) -> Result<Arena, String> {
        if device == Device::Cpu && p.disk > 0 {
            // The step drops the pages of these weights, which would lose what
            // no file holds.
            let at = disk_at.ok_or("internal error: no file holds the weights on the disk")?;
            let mut arena = Arena::mapped(bytes, true)?;
            arena.lay_on_disk(at, WEIGHTS, stored)?;
            return Ok(arena);
        }
        if !matches!(device, Device::Cuda | Device::CudaEmulated) || p.host.is_empty() {
            return Arena::new(bytes);
        }
        let in_memory = &p.host[..p.host.len() - p.disk];
        let host: u64 = in_memory.iter().map(|&b| p.buffer(b).bytes()).sum();
        Arena::new(host as usize).map_err(|_| {
            format!(
                "this computer has no room for the {} that wait in its memory. A larger \
                 --budget leaves more of them on the GPU",
                frugl_plan::fmt_bytes(host)
            )
        })?;
        // On Windows a sparse arena has no memory before a file is in it.
        let mut arena = Arena::mapped(bytes, disk_at.is_some() || !cfg!(windows))?;
        match disk_at {
            Some(at) => arena.lay_on_disk(at, WEIGHTS, stored)?,
            // The step would drop weights that no file holds.
            None if p.disk > 0 => {
                return Err("weights lie on the disk only in a run on one GPU".into());
            }
            None => {}
        }
        Ok(arena)
    }

    /// Lets the file of `stored` hold the arena from byte `at` on, or without one
    /// a new file in the cache folder. That has no name, so nothing is left of
    /// it after the run. `what` is there.
    fn lay_on_disk(
        &mut self,
        at: usize,
        what: &str,
        stored: Option<&OnDisk>,
    ) -> Result<(), String> {
        let bytes = self.bytes - at;
        let needs = format!(
            "{} of {what} lie on the disk",
            frugl_plan::fmt_bytes(bytes as u64)
        );
        let dir = default_cache()
            .ok_or_else(|| format!("{needs}. Set {HOME} or XDG_CACHE_HOME to a folder for them"))?;
        let failed = |e: std::io::Error| {
            format!(
                "{needs}, but {} cannot hold them: {}. Set XDG_CACHE_HOME to a folder on another \
                 disk or give a larger --host-memory",
                dir.display(),
                crate::io_message(&e)
            )
        };
        std::fs::create_dir_all(&dir).map_err(failed)?;
        assert!(at.is_multiple_of(PAGE));
        let lay = |file: std::io::Result<std::fs::File>| {
            let file = file?;
            // SAFETY: these are whole pages at the end of the arena's mapping. It
            // is new, so nothing refers to them.
            unsafe { sys::lay_on_disk(self.ptr.add(at), bytes, &file) }?;
            self.file.set(Some(file));
            Ok(())
        };
        match stored {
            Some(stored) => stored.lay(bytes as u64, lay),
            None => {
                let path = dir.join(format!("weights-{}-{:p}", std::process::id(), self.ptr));
                let mut new = std::fs::OpenOptions::new();
                new.read(true).write(true).create_new(true);
                lay(sys::open_unnamed(&mut new, &path))
            }
        }
        .map_err(failed)?;
        self.disk_at = Some(at);
        Ok(())
    }

    /// Writes the `len` bytes at `at`, which a file holds, to it and gives
    /// their memory back.
    fn write_out(&self, at: usize, len: usize) -> Result<(), String> {
        let (start, end) = (at / PAGE * PAGE, (at + len).next_multiple_of(PAGE));
        assert!(self.disk_at.is_some_and(|disk| disk <= start) && end <= self.bytes);
        // SAFETY: these are whole pages of the mapping of the file.
        unsafe { sys::write_out(self.ptr.add(start), end - start) }.map_err(|e| {
            let e = crate::io_message(&e);
            format!("cannot write the weights that lie on the disk: {e}")
        })
    }

    fn mapped(bytes: usize, sparse: bool) -> Result<Arena, String> {
        let asked = bytes;
        let bytes = bytes.max(1).next_multiple_of(PAGE);
        let ptr = sys::map(bytes, sparse);
        if ptr.is_null() {
            return Err(format!("cannot allocate the {bytes}-byte arena"));
        }
        // The first step writes nearly all of the arena. With small pages
        // the page faults of a large step took as long as the step itself. Of
        // a sparse one most goes back, and a huge page would stay for a part.
        if bytes >= HUGE_ARENA {
            sys::prefer_huge_pages(ptr, bytes, !sparse);
        }
        Ok(Arena {
            ptr,
            bytes,
            asked,
            device_copy: Cell::new(None),
            card: OnceCell::new(),
            written: Cell::new(None),
            read: Cell::new(false),
            disk_at: None,
            file: Cell::new(None),
            wrote: RefCell::default(),
            experts: RefCell::new(None),
        })
    }

    /// Why a step failed, if the disk did not give an expert.
    fn lost(&self) -> Option<String> {
        self.experts.borrow().as_ref()?.failed()
    }

    /// The address of the byte `at` of the arena, for [`Arena::check`].
    fn at(&self, at: u64) -> *mut c_void {
        self.ptr.wrapping_add(at as usize).cast()
    }

    /// Panics unless the `bytes` bytes at `p`, which a model says hold one of
    /// its tensors, lie in the arena and are aligned as an f32 or i32.
    fn check(&self, p: *const c_void, bytes: usize) {
        let at = (p as usize).checked_sub(self.ptr as usize);
        let room = at.and_then(|at| self.bytes.checked_sub(at));
        assert!(
            room.is_some_and(|room| bytes <= room) && p.cast::<f32>().is_aligned(),
            "a tensor of the C step is not in its arena"
        );
    }

    /// The arena on the graphics card, made by the first model that asks.
    fn on_card(&self) -> Result<&vulkan::Memory, String> {
        if self.card.get().is_none() {
            let _ = self.card.set(vulkan::Memory::new(self.asked)?);
        }
        Ok(self.card.get().expect("it was just set"))
    }

    /// Passes the tensor that the caller wrote to the card and gives back the
    /// pages of the arena, which hold nothing that the card does not.
    fn onto_card(&self) -> Result<(), String> {
        if let Some((at, bytes)) = self.written.take() {
            // SAFETY: the bytes lie in the arena and no caller holds them.
            let from = unsafe { std::slice::from_raw_parts(self.at(at).cast(), bytes) };
            self.on_card()?.upload(at, from)?;
            self.discard(at as usize, bytes);
        }
        if self.read.take() {
            self.discard(0, self.bytes);
        }
        Ok(())
    }

    /// The `bytes` at `at` as they are on the card, or as the caller wrote
    /// them last.
    fn off_card(&self, at: u64, bytes: usize) -> *mut c_void {
        let p = self.at(at);
        self.check(p, bytes);
        if self.written.get() != Some((at, bytes)) {
            // SAFETY: the bytes lie in the arena. Slices of them that a caller
            // holds came from here since the last step, so they do not change.
            let to = unsafe { std::slice::from_raw_parts_mut(p.cast(), bytes) };
            let got = self.on_card().and_then(|c| c.download(at, to));
            got.unwrap_or_else(|e| card_stopped(&e));
            self.read.set(true);
        }
        p
    }

    fn release_device_copy(&self) {
        if let Some(release) = self.device_copy.take() {
            // SAFETY: `release` is of the library whose model made the copy. It
            // is still loaded: a function that makes an arena borrows the
            // library or loads it first, so the arena is dropped before it.
            unsafe { release(self.ptr.cast()) };
        }
    }

    /// Gives back the memory of the whole pages within `len` bytes at
    /// `offset`, which then read as zeros. Bytes outside the range keep
    /// their values.
    fn discard(&self, offset: usize, len: usize) {
        assert!(offset <= self.bytes && len <= self.bytes - offset);
        let (start, end) = (offset.next_multiple_of(PAGE), (offset + len) / PAGE * PAGE);
        if start < end {
            // SAFETY: these are whole pages of the arena's mapping. No caller
            // holds a slice of them.
            unsafe { sys::discard(self.ptr.add(start), end - start) };
        }
    }
}

impl Drop for Arena {
    fn drop(&mut self) {
        // Its threads write to these pages.
        self.experts.take();
        self.release_device_copy();
        // SAFETY: `new` mapped these bytes. Every model and slice of the arena
        // borrows it or shares its ownership.
        unsafe { sys::unmap(self.ptr, self.bytes) };
    }
}

/// The system allocator, except that blocks of 16 MiB or more, or of 1 MiB
/// or more on a Mac, are mapped from the system and unmapped when freed.
/// macOS's malloc keeps freed large blocks for reuse and they count as the
/// process's memory until it reuses them. A program that trains or samples
/// with frugl can make it its global allocator, so that the params a run
/// starts from, which it copies into the step's arena and frees, do not
/// stay in memory for the whole run. Nor do the pieces of a weights file
/// that it reads, or what reading a tokenizer and building the models took.
pub struct MapLarge;

/// The size from which [`MapLarge`] maps blocks. With 16 MiB on a Mac,
/// `frugl serve` of Qwen3.5-0.8B kept 40 MiB of freed blocks of 1 to 11
/// MiB from loading the model. A mapping costs a system call and the first
/// touch of its pages, which the logits of a token drawn on the host pay
/// for each token. That is little next to a token on a Mac's CPU. A CUDA
/// GPU is faster and never in a Mac, so other systems keep 16 MiB.
const LARGE: usize = if cfg!(target_os = "macos") {
    1 << 20
} else {
    16 << 20
};

/// Whether [`MapLarge`] maps a block of layout `l`. Mappings start on a
/// page, which is at least 4 KiB.
fn mapped(l: std::alloc::Layout) -> bool {
    l.size() >= LARGE && l.align() <= 4096
}

// SAFETY: a block comes from `sys::map` or `System` and goes back to the same
// one, since `mapped` depends only on its layout. A mapping has at least the
// size and the alignment of the layout. None of this panics or allocates.
unsafe impl std::alloc::GlobalAlloc for MapLarge {
    unsafe fn alloc(&self, l: std::alloc::Layout) -> *mut u8 {
        if mapped(l) {
            sys::map(l.size(), false)
        } else {
            // SAFETY: the caller keeps the rules of `alloc`.
            unsafe { std::alloc::System.alloc(l) }
        }
    }

    unsafe fn alloc_zeroed(&self, l: std::alloc::Layout) -> *mut u8 {
        if mapped(l) {
            sys::map(l.size(), false)
        } else {
            // SAFETY: the caller keeps the rules of `alloc_zeroed`.
            unsafe { std::alloc::System.alloc_zeroed(l) }
        }
    }

    unsafe fn dealloc(&self, p: *mut u8, l: std::alloc::Layout) {
        if mapped(l) {
            // SAFETY: a block of this layout is a mapping of this size.
            unsafe { sys::unmap(p, l.size()) };
        } else {
            // SAFETY: a block of this layout came from `System`.
            unsafe { std::alloc::System.dealloc(p, l) }
        }
    }

    unsafe fn realloc(&self, p: *mut u8, l: std::alloc::Layout, size: usize) -> *mut u8 {
        // SAFETY: the caller of `realloc` gives a size that fits the alignment.
        let to = unsafe { std::alloc::Layout::from_size_align_unchecked(size, l.align()) };
        if !mapped(l) && !mapped(to) {
            // SAFETY: the block came from `System` and stays there.
            return unsafe { std::alloc::System.realloc(p, l, size) };
        }
        // SAFETY: the caller of `realloc` gives a size above 0.
        let q = unsafe { self.alloc(to) };
        if !q.is_null() {
            // SAFETY: the new block does not overlap the old one, both have
            // the bytes that are copied and the old one is freed once.
            unsafe {
                std::ptr::copy_nonoverlapping(p, q, l.size().min(size));
                self.dealloc(p, l);
            }
        }
        q
    }
}

/// The code of some models.
enum Library {
    Loaded(Loaded),
    /// Programs that frugl's own kernels run.
    Own(own::Programs),
    /// Programs that a graphics card runs through Vulkan.
    Vulkan(vulkan::Programs),
}

impl Library {
    /// The function `<model>_<name>` of the compiled step.
    ///
    /// # Safety
    ///
    /// As for [`Loaded::sym`].
    unsafe fn sym<F: Copy>(&self, model: &str, name: &str) -> Result<F, String> {
        match self {
            // SAFETY: the caller vouches for the type.
            Library::Loaded(lib) => unsafe { lib.sym(model, name) },
            Library::Own(_) | Library::Vulkan(_) => {
                Err(format!("internal error: `{model}` has no `{name}`"))
            }
        }
    }

    /// Its copies, each for a device of its own.
    fn take_copies(&mut self) -> Vec<Library> {
        match self {
            Library::Loaded(lib) => (lib.copies.drain(..)).map(Library::Loaded).collect(),
            Library::Own(_) | Library::Vulkan(_) => Vec::new(),
        }
    }

    /// The size of the arena that the model `name` needs.
    fn arena_bytes(&self, name: &str) -> Result<usize, String> {
        match self {
            // SAFETY: the generated header declares this type and the function
            // only returns a constant.
            Library::Loaded(lib) => unsafe {
                lib.sym::<ArenaBytesFn>(name, "arena_bytes").map(|f| f())
            },
            Library::Own(programs) => Ok(programs.get(name)?.arena_bytes),
            Library::Vulkan(programs) => Ok(programs.get(name)?.arena_bytes),
        }
    }
}

/// A compiled step, loaded as a shared library.
struct Loaded {
    handle: *mut c_void,
    /// Stop the threads of the models' pools. Only a step on Windows has
    /// them: elsewhere a destructor of the library does it.
    stop_pools: Vec<StopFn>,
    /// The directory of the library, to remove once it is unloaded.
    dir: Option<PathBuf>,
    /// The key that names it in the cache.
    code: u64,
    /// Copies of the library, each loaded from a file of its own, with
    /// statics of its own: the thread pools of a C step, and the cuBLAS
    /// handle and the kernels of a CUDA step, which belong to one GPU.
    copies: Vec<Loaded>,
}

// SAFETY: any thread may call the functions of a library and unload it.
unsafe impl Send for Loaded {}
// SAFETY: a shared library only finds symbols, which dlsym and
// GetProcAddress do on any thread, and nothing in it changes once it is
// open. Whoever calls a function it finds decides whether other threads
// may call it at the same time.
unsafe impl Sync for Loaded {}

impl Loaded {
    fn open(path: &Path) -> Result<Loaded, String> {
        if is_cut(path) {
            return Err(format!("{NOT_LOADED}: {} is not complete", path.display()));
        }
        // SAFETY: frugl generated and compiled this library or kept it in the
        // user's cache. Loading it runs only the start code of the system
        // libraries that it links.
        let h = unsafe { sys::open(path) }.map_err(|e| format!("{NOT_LOADED}: {e}"))?;
        Ok(Loaded {
            handle: h,
            stop_pools: Vec::new(),
            dir: None,
            code: 0,
            copies: Vec::new(),
        })
    }

    /// Opens the library at `path` with `copies` copies of it. A copy is
    /// loaded from a file of its own, since loading the same file again
    /// gives the same library.
    fn open_with(path: &Path, copies: usize) -> Result<Loaded, String> {
        let mut lib = Loaded::open(path)?;
        for _ in 0..copies {
            let dir = frugl_codegen_c::new_temp_dir("copy")
                .map_err(|(dir, e)| format!("{}: {}", dir.display(), crate::io_message(&e)))?;
            let to = dir.join("step.so");
            let copy = std::fs::copy(path, &to)
                .map_err(|e| format!("{}: {}", to.display(), crate::io_message(&e)));
            let mut copy = copy.and_then(|_| Loaded::open(&to));
            // As in `compile`, Windows removes the file only once the copy
            // is unloaded.
            if std::fs::remove_dir_all(&dir).is_err()
                && let Ok(copy) = &mut copy
            {
                copy.dir = Some(dir);
            }
            lib.copies.push(copy?);
        }
        Ok(lib)
    }

    /// The version and the kernels of the OpenBLAS that it links, if it does.
    fn matrices(&self) -> String {
        // SAFETY: the library is open until `self` is dropped, and the function
        // is that of OpenBLAS.
        unsafe { sys::symbol(self.handle, c"openblas_get_config").map(|f| own::config(f)) }
            .unwrap_or_default()
    }

    /// Finds the thread pools of the models `names`, so that dropping the
    /// library stops them first. A model without parallel kernels has none.
    fn find_pools(&mut self, names: &[&str]) {
        for copy in &mut self.copies {
            copy.find_pools(names);
        }
        if cfg!(windows) {
            // SAFETY: frugl_rt.h defines `<model>_pool_stop` as a StopFn.
            let stop = |n: &&str| unsafe { self.sym(n, "pool_stop") }.ok();
            self.stop_pools = names.iter().filter_map(stop).collect();
        }
    }

    /// The function `<model>_<name>`.
    ///
    /// # Safety
    ///
    /// `F` must be a function pointer type with the C signature of the
    /// symbol.
    unsafe fn sym<F: Copy>(&self, model: &str, name: &str) -> Result<F, String> {
        assert_eq!(size_of::<F>(), size_of::<*mut c_void>());
        let c = CString::new(format!("{model}_{name}")).unwrap();
        // SAFETY: the library is open until `self` is dropped.
        let p = unsafe { sys::symbol(self.handle, &c) }
            .map_err(|e| format!("the C step has no `{model}_{name}`: {e}"))?;
        // SAFETY: `p` is the address of the function and `F` has its size. The
        // caller vouches for the type.
        Ok(unsafe { std::mem::transmute_copy(&p) })
    }
}

impl Drop for Loaded {
    fn drop(&mut self) {
        for stop in &self.stop_pools {
            // SAFETY: the library is still loaded and no model runs any more,
            // since models borrow the library.
            unsafe { stop() };
        }
        // SAFETY: `open` gave the handle. Models borrow the library and arenas
        // go before it, so nothing calls into it any more.
        unsafe { sys::close(self.handle) };
        if let Some(dir) = &self.dir {
            let _ = std::fs::remove_dir_all(dir);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Saved, SavedData};
    use std::time::{Duration, SystemTime};

    /// `--threads 2` sets `FRUGL_THREADS`, which a process of its own reads
    /// here, since other tests run in this one. A space before the number
    /// changes nothing, as in the C.
    #[test]
    fn tasks_run_on_the_threads_that_are_asked_for() {
        const NAME: &str = "native::tests::tasks_run_on_the_threads_that_are_asked_for";
        if std::env::var("FRUGL_TEST_COUNTS_THREADS").is_err() {
            let out = std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--exact", NAME, "--nocapture"])
                .env("FRUGL_TEST_COUNTS_THREADS", "1")
                .env("FRUGL_THREADS", " 2")
                .output()
                .unwrap();
            let text = String::from_utf8_lossy(&out.stdout);
            assert!(out.status.success(), "{text}");
            assert!(text.contains("1 passed"), "{text}");
            return;
        }
        // Each task waits until two run at once, so both threads take one. The
        // pause gives a third thread, if there is one, time to take one too.
        let two = std::sync::Barrier::new(2);
        let seen = Mutex::new(std::collections::HashSet::new());
        in_parallel(0..16, |_| {
            two.wait();
            std::thread::sleep(Duration::from_millis(1));
            seen.lock().unwrap().insert(std::thread::current().id());
        });
        assert_eq!(seen.into_inner().unwrap().len(), 2);
    }

    /// A CPU step with Accelerate or the portable GEMM compiles the GEMMs
    /// in one file, and so does one with a library that the probe found if it
    /// has GEMMs of bf16 weights. Otherwise every part keeps its calls of the
    /// library, and so does a GPU step.
    #[test]
    fn parts_share_one_gemm_file_if_their_gemms_are_long() {
        let found = GemmLib::Cblas(frugl_codegen_c::Cblas {
            name: "openblas".into(),
            dir: None,
            threads: None,
        });
        let file = |text: &str| vec![("a.c".to_string(), text.to_string())];
        let (plain, few) = (file("frugl_sgemm("), file("frugl_sgemm_few("));
        let (bf16, both) = (
            file("frugl_sgemm_bf16("),
            [few.clone(), file("frugl_sgemm_q(")],
        );
        assert!(shares_gemms(Device::Cpu, &GemmLib::Accelerate, &plain));
        assert!(shares_gemms(Device::Cpu, &GemmLib::Portable, &plain));
        assert!(!shares_gemms(Device::Cpu, &found, &plain));
        assert!(!shares_gemms(Device::Cpu, &found, &few));
        assert!(shares_gemms(Device::Cpu, &found, &bf16));
        assert!(shares_gemms(Device::Cpu, &found, &both.concat()));
        for gpu in [Device::Metal, Device::Cuda, Device::CudaEmulated] {
            assert!(!shares_gemms(gpu, &GemmLib::Accelerate, &bf16));
        }
        // The shared GEMMs of a library are without that of few rows.
        let flag = |f: &[(String, String)], cblas, shared| gemm_flag(&f[0].1, cblas, shared);
        assert_eq!(flag(&bf16, true, true), Some(GEMM_EXTERN_FLAG));
        assert_eq!(flag(&few, true, true), Some("-DFRUGL_NO_AMX"));
        assert_eq!(flag(&few, false, true), Some(GEMM_EXTERN_FLAG));
        assert_eq!(flag(&plain, true, false), Some("-DFRUGL_NO_AMX"));
        assert_eq!(flag(&bf16, true, false), None);
        assert_eq!(flag(&plain, false, false), None);
    }

    /// Two models share the object of the GEMMs only if `cc` would write the same
    /// one. The kernels of a model do not count.
    #[test]
    fn models_share_the_gemms_of_the_same_flags_and_header() {
        let files = |rt: &str, step: &str| {
            [("frugl_rt.h", rt), ("frugl_train_step.c", step)].map(|(n, t)| (n.into(), t.into()))
        };
        let key = gemm_key(&["-O2", "-fPIC"], &files("gemm", "a"));
        assert_eq!(key, gemm_key(&["-O2", "-fPIC"], &files("gemm", "b")));
        assert_ne!(key, gemm_key(&["-O1", "-fPIC"], &files("gemm", "a")));
        assert_ne!(key, gemm_key(&["-O2", "-fPIC"], &files("other", "a")));
    }

    /// A copy of a cache takes the bytes that it holds and no more, as it
    /// grows by a turn and when a shorter turn takes the place of a longer.
    #[test]
    fn a_copy_takes_only_the_bytes_that_it_holds() {
        let block: Vec<u8> = (0..100_000).map(|i| i as u8).collect();
        let mut copy = Vec::new();
        for (from, n) in [(0, 60_000), (60_000, 61_000), (50_000, 90_000), (100, 200)] {
            keep(&mut copy, from, &block[..n]);
            assert_eq!(copy, block[..n]);
            assert_eq!(copy.capacity(), n, "from {from}");
        }
    }

    /// The part sizes and the limit of compilers that `docs/compiler.md`
    /// gives.
    #[test]
    fn a_cpu_step_has_parts_of_16_kb_on_linux_and_of_64_kb_elsewhere() {
        assert_eq!(split_bytes(Device::Cpu, true), 16 << 10);
        assert_eq!(split_bytes(Device::Cpu, false), 64 << 10);
        for gpu in [Device::Metal, Device::Cuda, Device::CudaEmulated] {
            assert_eq!(split_bytes(gpu, true), 512 << 10);
            assert_eq!(split_bytes(gpu, false), 512 << 10);
        }
        assert_eq!(MAX_JOBS, 6);
    }

    /// When one of several files does not compile, the error is the
    /// compiler's and nothing is kept.
    #[test]
    fn a_file_that_does_not_compile_keeps_no_library() {
        let keep =
            std::env::temp_dir().join(format!("frugl-broken-{}/step.so", std::process::id()));
        let cc = Compiler {
            program: CC,
            first: &[],
            compile: vec!["-fPIC"],
            link: vec!["-shared"],
            halves: None,
        };
        let file = |name: &str, text: &str| (name.to_string(), text.to_string());
        let files = [
            file("good.c", "int good(void) { return 1; }\n"),
            file("broken.c", "int broken(void) { return missing; }\n"),
        ];
        let e = compile(&files, &cc, Some(&keep), 0, &|| true)
            .err()
            .unwrap();
        assert!(e.contains("broken.c") && e.contains("missing"), "{e}");
        assert!(!keep.parent().unwrap().exists());
    }

    /// The self-check gives the compiler of its step a time limit.
    #[cfg(unix)]
    #[test]
    fn the_compiler_of_one_file_ends_when_it_is_late() {
        let cc = Compiler {
            program: "sh",
            first: &["-c", "sleep 30; true"],
            compile: Vec::new(),
            link: Vec::new(),
            halves: None,
        };
        let start = std::time::Instant::now();
        let late = std::sync::Arc::new(move || start.elapsed().as_millis() > 200);
        let files = [("m.c".to_string(), String::new())];
        let done = compilers::until(late, || compile(&files, &cc, None, 0, &|| true).map(drop));
        assert!(done.is_err());
        assert!(start.elapsed().as_secs() < 10);
    }

    /// A CUDA step with one more layer or another activation compiles the
    /// few kernels that are new and takes the others from the cache.
    #[test]
    fn a_changed_model_compiles_only_its_new_kernels() {
        let cache = frugl_codegen_c::new_temp_dir("test").unwrap();
        let src = include_str!("../../../examples/tiny/tiny.frugl");
        let text = include_str!("../../../examples/tiny/rhymes.txt");
        // The kernels in the step and the kernels that have to compile.
        let build = |from: &str, to: &str, version: &[u8]| {
            assert!(src.contains(from));
            let m = frugl_front::compile(&src.replacen(from, to, 1)).unwrap();
            let t = Trainer::from_texts(&m, &[text, text]).unwrap();
            let (p, _, plan) = prepare(&t.step, Target::Cuda).unwrap();
            let models = [(STEP, &p, &plan.layout)];
            let none = (Vec::new(), Vec::new());
            let files = sources(
                &COptions::default(),
                Device::Cuda,
                false,
                &models,
                &[],
                &GemmLib::Portable,
                &none,
                None,
            )
            .unwrap()
            .files;
            let dir = frugl_codegen_c::new_temp_dir("test").unwrap();
            let pieces = Pieces::write(&dir, Some(&cache), &files, version).unwrap();
            let mut new = 0;
            for n in pieces.new_names() {
                let source = std::fs::read_to_string(dir.join(format!("{n}.cu"))).unwrap();
                new += frugl_codegen_cuda::kernels(&source).count();
                std::fs::write(dir.join(format!("{n}.fatbin")), n).unwrap();
            }
            pieces.keep(&dir, &cache);
            std::fs::remove_dir_all(&dir).unwrap();
            let cu = files.iter().find(|f| f.0.ends_with(".cu")).unwrap();
            (frugl_codegen_cuda::kernels(&cu.1).count(), new)
        };
        let (all, new) = build("const L = 2;", "const L = 2;", b"1");
        assert_eq!(all, new);
        assert_eq!(build("const L = 2;", "const L = 2;", b"1"), (all, 0));
        for (from, to) in [
            ("const L = 2;", "const L = 3;"),
            (
                "return 0.5 * x * (1.0 + tanh(",
                "return 0.4 * x * (1.0 + tanh(",
            ),
        ] {
            let (n, new) = build(from, to, b"1");
            assert!((1..=n / 4).contains(&new), "{to}: {new} of {n}");
        }
        // Another nvcc compiles all of them, and so does NVRTC for each GPU.
        assert_eq!(build("const L = 2;", "const L = 2;", b"2"), (all, all));
        for arch in ["sm_75", "sm_89"] {
            let id = Nvrtc::describe(&cache, (12, 9), arch);
            let tiny = || build("const L = 2;", "const L = 2;", id.as_bytes());
            assert_eq!((tiny(), tiny()), ((all, all), (all, 0)), "{arch}");
        }
        std::fs::remove_dir_all(&cache).unwrap();
    }

    /// A step in the cache that no longer loads, as when an update removed
    /// a library that it links to or a loss of power cut the file, compiles
    /// again and replaces the old one.
    #[test]
    fn a_kept_step_that_does_not_load_compiles_again() {
        let dir = frugl_codegen_c::new_temp_dir("test").unwrap();
        let src = include_str!("../../../examples/tiny/tiny.frugl");
        let text = include_str!("../../../examples/tiny/rhymes.txt");
        let t = Trainer::from_texts(&frugl_front::compile(src).unwrap(), &[text, text]).unwrap();
        let (p, _, plan) = prepare(&t.step, Target::Cuda).unwrap();
        let opts = COptions {
            cache: Some(dir.clone()),
            ..COptions::default()
        };
        let cached = || {
            let models = [(STEP, &p, &plan.layout)];
            let step = load(
                &opts,
                Device::CudaEmulated,
                false,
                0,
                &[],
                models.into_iter(),
                || {},
            );
            step.map(|(_, cached, _)| cached)
        };
        assert_eq!((cached(), cached()), (Ok(false), Ok(true)));
        // Only ELF files are checked for a cut.
        for cut in ["text", "half", "zeros"] {
            if cut != "text" && cfg!(not(target_os = "linux")) {
                continue;
            }
            for file in std::fs::read_dir(&dir).unwrap() {
                let path = file.unwrap().path();
                if path.extension().is_some_and(|x| x == "so") {
                    let mut bytes = std::fs::read(&path).unwrap();
                    std::fs::remove_file(&path).unwrap();
                    let half = bytes.len() / 2;
                    match cut {
                        "text" => bytes = b"no library".to_vec(),
                        "half" => bytes.truncate(half),
                        _ => bytes[half..].fill(0),
                    }
                    std::fs::write(&path, bytes).unwrap();
                }
            }
            assert_eq!((cached(), cached()), (Ok(false), Ok(true)));
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// A tensor filled a piece at a time, from bf16 or f32 pieces of any
    /// length, some split among threads, or by threads that read their own
    /// parts, holds the same bytes as when all its values are stored or
    /// quantized at once.
    #[test]
    fn filling_by_pieces_stores_as_all_at_once() {
        let n = Fill::PART + 5 * DType::Ternary.block();
        for dtype in [
            DType::Ternary,
            DType::Q8,
            DType::Q4,
            DType::Fp4,
            DType::BF16,
            DType::F16,
            DType::F32,
        ] {
            let value = |i: usize| match dtype {
                DType::Ternary => ((i * 7919 % 3) as f32 - 1.0) * (1 + i / 128 % 5) as f32,
                _ => ((i * 7919 % 1013) as f32 - 506.0) * 1e-3 * (1 + i % 5) as f32,
            };
            let bits: Vec<u16> = (0..n).map(|i| to_bf16(value(i))).collect();
            let x: Vec<f32> = bits.iter().map(|&b| bf16_to_f32(b)).collect();
            let want = match dtype.is_quantized() {
                true => frugl_interp::quantize(dtype, &x),
                false => x
                    .iter()
                    .flat_map(|&v| {
                        let mut d = vec![0; dtype.size()];
                        store_as(dtype, &mut d, &[v], |x| x);
                        d
                    })
                    .collect(),
            };
            let lens = [
                [n, 0, 0],
                [1, 2047, 33],
                [5000, 31, 64],
                [Fill::TASK + 17, 2 * Fill::TASK + 3, 1],
            ];
            for (k, lens) in lens.iter().enumerate() {
                let mut out = vec![0; want.len()];
                let mut f = Fill {
                    name: "w".into(),
                    dtype,
                    elems: n,
                    out: &mut out,
                    at: 0,
                    x: Vec::new(),
                    leaves: None,
                    left: [0; 2],
                    failed: Ok(()),
                };
                let mut at = 0;
                for &len in lens.iter().cycle().filter(|&&l| l > 0) {
                    let end = (at + len).min(n);
                    f.put(match (k + at) % 2 {
                        0 => Piece::Bf16(&bits[at..end]),
                        _ => Piece::F32(&x[at..end]),
                    });
                    at = end;
                    if at == n {
                        break;
                    }
                }
                f.finish().unwrap();
                assert!(out == want, "{dtype} in pieces of {lens:?}");
            }
            let mut out = vec![0; want.len()];
            let mut f = Fill {
                name: "w".into(),
                dtype,
                elems: n,
                out: &mut out,
                at: 0,
                x: Vec::new(),
                leaves: None,
                left: [0; 2],
                failed: Ok(()),
            };
            f.put_all(&|r| Ok(x[r].to_vec())).unwrap();
            f.finish().unwrap();
            assert!(out == want, "{dtype} in parts");
            // Each part has a `Fill` of its own, and the last comes first.
            let mut out = vec![0; want.len()];
            let half = n / 2 / dtype.block() * dtype.block();
            for part in [half..n, 0..half] {
                let mut f = Fill {
                    name: "w".into(),
                    dtype,
                    elems: n,
                    out: &mut out,
                    at: 0,
                    x: Vec::new(),
                    leaves: None,
                    left: [0; 2],
                    failed: Ok(()),
                };
                f.put_part(part, &|r| Ok(x[r].to_vec())).unwrap();
                f.finish().unwrap();
            }
            assert!(out == want, "{dtype} in two parts");
            // Reading the tensor in pieces gives the same values too.
            let mut read = Vec::new();
            value_pieces(&want, dtype, |v| {
                read.extend_from_slice(v);
                Ok(())
            })
            .unwrap();
            assert!(read == values(&want, dtype), "{dtype}");
        }
    }

    /// Every Metal GPU takes buffers of at least 256 MiB.
    #[test]
    fn the_largest_metal_buffer_is_known() {
        match check_metal() {
            Ok(()) => assert!(metal_max_buffer().unwrap() >= 256 << 20),
            Err(e) => assert_eq!(metal_max_buffer(), Err(e)),
        }
    }

    /// The tiny example on Metal with its greedy model, and an arena with
    /// drawn params, or `None` with a note if this machine has no `cc` or
    /// no Metal device. `FRUGL_REQUIRE_TOOLS=1` makes that a failure on
    /// macOS. Metal is only on macOS, so elsewhere no test requires it.
    fn tiny_on_metal() -> Option<(Trainer, Sampler, Rc<Arena>)> {
        tiny_on(Device::Metal)
    }

    /// As [`tiny_on_metal`], on Metal or with the CUDA step compiled as C,
    /// which needs only `cc`.
    fn tiny_on(device: Device) -> Option<(Trainer, Sampler, Rc<Arena>)> {
        let cc = Command::new(CC).arg("--version").output();
        let metal = device == Device::Metal;
        if !cc.is_ok_and(|o| o.status.success()) || (metal && check_metal().is_err()) {
            let required = (cfg!(target_os = "macos") || !metal)
                && std::env::var_os("FRUGL_REQUIRE_TOOLS").is_some_and(|v| v == "1");
            assert!(!required, "FRUGL_REQUIRE_TOOLS=1 requires `cc` and Metal");
            eprintln!("skipped, needs `cc` and a Metal device");
            return None;
        }
        let src = include_str!("../../../examples/tiny/tiny.frugl");
        let texts = [
            include_str!("../../../examples/tiny/rhymes.txt"),
            include_str!("../../../examples/tiny/rhymes_val.txt"),
        ];
        let t = Trainer::from_texts(&frugl_front::compile(src).unwrap(), &texts).unwrap();
        let sampler = t
            .build_sampler(&COptions::default(), device, Weights::Bf16, || {})
            .unwrap();
        assert!(sampler.overlap, "the tiny model queues no steps");
        let arena = t
            .sampler_arena(&sampler, Params::from(Vec::new()), 3)
            .unwrap();
        Some((t, sampler, arena))
    }

    /// The second start of a model reads the weights as the first one rounded
    /// them. A file that is not whole is written again, and a model whose file
    /// changed gets its own.
    #[test]
    fn the_second_start_reads_the_rounded_weights() {
        if Command::new(CC).arg("--version").output().is_err() {
            eprintln!("skipped, no `cc` found");
            return;
        }
        let src = include_str!("../../../examples/tiny/tiny.frugl");
        let text = include_str!("../../../examples/tiny/rhymes.txt");
        let t = Trainer::from_texts(&frugl_front::compile(src).unwrap(), &[text, text]).unwrap();
        let dir = frugl_codegen_c::new_temp_dir("test").unwrap();
        let model = dir.join("model.safetensors");
        let write = |by: f32| {
            let params: Vec<Saved> = persistents(&t.step)
                .filter_map(|(x, ty, _)| match x {
                    Persistent::Param(k) => Some((&t.step.params[k as usize].name, ty)),
                    Persistent::State(_) => None,
                })
                .map(|(name, ty)| Saved {
                    name: name.clone(),
                    shape: ty.shape.clone(),
                    data: SavedData::F32((0..ty.elems()).map(|i| by * (i % 97) as f32).collect()),
                })
                .collect();
            t.write_safetensors(&params, &model, false).unwrap();
        };
        let start = |cache: Option<&Path>| {
            let opts = COptions {
                portable_gemm: true,
                cache: cache.map(Path::to_path_buf),
                ..COptions::default()
            };
            let sampler = t.build_sampler(&opts, Device::Cpu, Weights::Q4, || {});
            let params = t.open_from(&model).unwrap();
            let arena = t.sampler_arena(&sampler.unwrap(), params, 3).unwrap();
            // SAFETY: the arena has these bytes and nothing else uses it.
            unsafe { std::slice::from_raw_parts(arena.ptr, arena.asked) }.to_vec()
        };
        let cache = dir.join("cache");
        let kept = || -> Vec<PathBuf> {
            let files = std::fs::read_dir(&cache).unwrap();
            (files.map(|f| f.unwrap().path()))
                .filter(|p| p.extension().is_some_and(|e| e == "bin"))
                .collect()
        };
        write(0.01);
        let first = start(None);
        assert!(start(Some(&cache)) == first);
        let [file] = &kept()[..] else {
            panic!("{:?}", kept())
        };
        let good = std::fs::read(file).unwrap();
        // Only a start that reads the file finds the byte that changed.
        let mut other = good.clone();
        other[0] ^= 1;
        std::fs::write(file, &other).unwrap();
        assert!(start(Some(&cache)) != first);
        // Cut short, or without its end after a crash.
        let end = good.len() - 1;
        for bad in [&good[..100], &good[..end], &[&good[..end], &[0]].concat()] {
            std::fs::write(file, bad).unwrap();
            assert!(start(Some(&cache)) == first);
            assert!(std::fs::read(file).unwrap() == good);
        }
        std::fs::remove_file(file).unwrap();
        std::thread::scope(|s| {
            let starts: Vec<_> = (0..3).map(|_| s.spawn(|| start(Some(&cache)))).collect();
            assert!(starts.into_iter().all(|t| t.join().unwrap() == first));
        });
        assert!(std::fs::read(file).unwrap() == good);
        // A cache that cannot be written does not stop the start.
        assert!(start(Some(&model)) == first);

        write(0.02);
        let second = start(None);
        assert!(second != first && start(Some(&cache)) == second);
        assert_eq!(kept().len(), 2);
        // Another end of the file under the old time, as after a copy that
        // keeps times.
        if cfg!(unix) {
            let time = std::fs::metadata(&model).unwrap().modified().unwrap();
            let mut bytes = std::fs::read(&model).unwrap();
            let end = bytes.len() - 400;
            (bytes[end..].iter_mut().skip(3).step_by(4)).for_each(|b| *b ^= 0x80);
            std::fs::write(&model, &bytes).unwrap();
            let file = std::fs::File::options().write(true).open(&model).unwrap();
            file.set_modified(time).unwrap();
            let third = start(None);
            assert!(third != second && start(Some(&cache)) == third);
            assert_eq!(kept().len(), 2);
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// After each step every device holds the params and optimizer state
    /// of the first, so each made the update and the run used them all.
    #[test]
    fn every_device_ends_a_step_as_the_first() {
        if Command::new(CC).arg("--version").output().is_err() {
            eprintln!("skipped, no `cc` found");
            return;
        }
        let src = include_str!("../../../examples/tiny/tiny.frugl");
        let src = src.replace("  steps ", "  accumulate 3;\n  steps ");
        assert!(src.contains("accumulate 3"));
        let texts = [
            include_str!("../../../examples/tiny/rhymes.txt"),
            include_str!("../../../examples/tiny/rhymes_val.txt"),
        ];
        let mut t = Trainer::from_texts(&frugl_front::compile(&src).unwrap(), &texts).unwrap();
        t.devices = 2;
        let opts = COptions {
            portable_gemm: true,
            ..COptions::default()
        };
        let c = t.build_native(&opts, Device::Cpu, || {}).unwrap();
        for steps in [0, 2] {
            let mut run = t.train_c(&c, RunOptions::new(steps, 1), |_| {}).unwrap();
            let e = &mut run.engine;
            assert_eq!(e.devices(), 2);
            let (first, other) = (&mut e.step, &mut e.others.0[0].step);
            let same = (0..c.step.persistent.len())
                .filter(|&i| first.persistent(i) == other.persistent(i))
                .count();
            assert_eq!(same, c.step.persistent.len(), "after {steps} steps");
        }
    }

    /// A look for NaN leaves the params on the GPU as they are. The host's
    /// copy of one that it had marked as changed would not be read from the
    /// GPU again and the next step would upload it.
    #[test]
    fn a_look_for_nan_uploads_nothing() {
        let Some((t, _sampler, _arena)) = tiny_on(Device::CudaEmulated) else {
            return;
        };
        let opts = COptions::default();
        let c = t.build_native(&opts, Device::CudaEmulated, || {}).unwrap();
        // The run looks after its second step too.
        let mut run = t.train_c(&c, RunOptions::new(2, 1), |_| {}).unwrap();
        assert!(!run.is_broken());
        let m = &run.engine.step;
        let Code::C { read, .. } = &m.code else {
            unreachable!("a CUDA step is compiled");
        };
        // SAFETY: the arena is this test's and nothing else reads it now.
        unsafe {
            let p = read(m.arena.ptr.cast(), 0);
            p.cast::<f32>().write(f32::NAN);
        }
        assert!(!run.is_broken());
    }

    /// A panic on the thread of one device ends the round of the others,
    /// which would wait for that device for good.
    #[test]
    fn a_panic_on_one_device_ends_the_round() {
        if Command::new(CC).arg("--version").output().is_err() {
            eprintln!("skipped, no `cc` found");
            return;
        }
        for d in 0..2 {
            let (tell, told) = std::sync::mpsc::channel();
            // A round that never ends fails the test in place of hanging it.
            std::thread::spawn(move || {
                let src = include_str!("../../../examples/tiny/tiny.frugl");
                let src = src.replace("  steps ", "  accumulate 2;\n  steps ");
                let text = include_str!("../../../examples/tiny/rhymes.txt");
                let ir = frugl_front::compile(&src).unwrap();
                let mut t = Trainer::from_texts(&ir, &[text, text]).unwrap();
                t.devices = 2;
                let c = t
                    .build_native(&COptions::default(), Device::CudaEmulated, || {})
                    .unwrap();
                let mut native = t.native(&c, 7, None).unwrap();
                assert!(native.sharing.is_some());
                let n = t.shape[0] * t.shape[1];
                let batches = [(); 2].map(|()| {
                    Inputs::text(Batch {
                        idx: vec![0.0; n],
                        tgt: vec![0.0; n],
                        mask: None,
                        adv: None,
                    })
                });
                // Without room for the values of its step the device panics.
                match d {
                    0 => native.step.scalars.clear(),
                    _ => native.others.0[d - 1].step.scalars.clear(),
                }
                let round = std::panic::AssertUnwindSafe(|| {
                    let _ = native.step_rounds(1, &batches);
                });
                tell.send(std::panic::catch_unwind(round).is_err()).unwrap();
            });
            let panicked = told.recv_timeout(Duration::from_secs(120));
            assert_eq!(panicked, Ok(true), "device {d}");
        }
    }

    /// `--matmul f16` rounds what the step multiplies. The held-out loss is
    /// computed in f32, in pieces too, which are of the same model.
    #[test]
    fn the_held_out_loss_multiplies_in_f32() {
        assert_eq!(widen(STEP, true), Widen::F16From(F16_PRODUCTS));
        assert_eq!(widen(UPDATE, true), Widen::F16From(F16_PRODUCTS));
        assert_eq!(widen(FWD, true), Widen::F32);
        assert_eq!(widen(START_ROWS, false), widen(PREFILL_ROWS, false));
    }

    /// `nvcc` makes code for every GPU. NVRTC makes it for the first one,
    /// which runs on the same major version from its minor version on.
    #[test]
    fn a_gpu_that_cannot_run_the_code_of_the_first_is_an_error() {
        for (gpus, runs) in [([75, 75], true), ([86, 89], true), ([89, 86], false)] {
            assert_eq!(same_code(&gpus, 2, 2, true).is_ok(), runs, "{gpus:?}");
            assert_eq!(same_code(&gpus, 2, 2, false), Ok(()));
        }
        assert!(same_code(&[75, 90], 2, 2, true).is_err());
        assert_eq!(same_code(&[75, 75, 90], 2, 2, true), Ok(()));
        let one = same_code(&[75], 2, 6, false).unwrap_err();
        assert!(
            one.contains("finds 1 GPU,") && one.contains("`accumulate 6;`"),
            "{one}"
        );
    }

    /// The line after the third step says what to write when one device
    /// clearly takes less time and nothing when it is close. One device runs
    /// the kernels of the update for every batch.
    #[test]
    fn a_step_on_devices_says_when_one_is_faster() {
        let note = |[compute, copy, sum, update]: [u64; 4], n, batches| {
            let ms = Duration::from_millis;
            let time = Exchange {
                compute: ms(compute),
                copy: ms(copy),
                sum: ms(sum),
                update: ms(update),
                all: ms(compute + copy + sum + update),
                on_devices: false,
            };
            time.note(n, batches, ms(compute) / batches.div_ceil(n) as u32)
        };
        let slow = note([90, 250, 100, 60], 2, 2);
        assert_eq!(
            slow,
            "note: a step on 2 GPUs took 500.0 ms: 90.0 running the batches, 250.0 copying the \
             sums of the gradients, 100.0 adding them and 60.0 updating. One GPU would take \
             less time for the same step, so leave out --devices and set `accumulate 2;` in \
             the train block"
        );
        let fast = note([60, 2, 1, 5], 2, 2);
        assert!(fast.ends_with("and 5.0 updating"), "{fast}");
        // Two batches of 90 with their updates take 200 ms on one device, and
        // two devices have to take more than 240 for the advice.
        assert!(note([90, 40, 101, 10], 2, 2).contains("One GPU would take less time"));
        assert!(!note([90, 40, 100, 10], 2, 2).contains("One GPU"));
        // 5 batches take 3 rounds, so a batch takes 20 ms and its update 4.
        assert!(note([60, 81, 0, 4], 2, 5).contains("and set `accumulate 5;`"));
        assert!(!note([60, 80, 0, 4], 2, 5).contains("One GPU"));
        // GPUs that add up the sums themselves.
        let on_devices = |[compute, sum, update]: [u64; 3], alone| {
            let ms = Duration::from_millis;
            let time = Exchange {
                compute: ms(compute),
                sum: ms(sum),
                update: ms(update),
                all: ms(compute + sum + update),
                on_devices: true,
                ..Exchange::default()
            };
            time.note(2, 2, ms(alone))
        };
        assert_eq!(
            on_devices([83, 37, 28], 60),
            "note: a step on 2 GPUs took 148.0 ms: 83.0 running the batches, 37.0 more adding \
             up their gradients and 28.0 updating"
        );
        // Small batches whose sums take long to add up, or that take longer
        // next to those of the other GPU than alone.
        assert!(on_devices([15, 70, 28], 15).contains("One GPU would take less time"));
        assert!(on_devices([33, 1, 9], 8).contains("One GPU would take less time"));
        // GPT-2 124M on two T4s, where one GPU took 170 ms a step.
        assert!(!on_devices([130, 13, 28], 49).contains("One GPU"));
    }

    /// The params that all cores draw are those that the interpreter draws
    /// one after another, also in tensors of several tasks.
    #[test]
    fn drawn_params_are_those_of_the_interpreter() {
        let Some((t, _sampler, _arena)) = tiny_on(Device::CudaEmulated) else {
            return;
        };
        let wide = include_str!("../../../examples/tiny/tiny.frugl").replace("C = 32", "C = 160");
        let texts = [
            include_str!("../../../examples/tiny/rhymes.txt"),
            include_str!("../../../examples/tiny/rhymes_val.txt"),
        ];
        let wide = Trainer::from_texts(&frugl_front::compile(&wide).unwrap(), &texts).unwrap();
        let most = |t: &Trainer| t.fwd.params.iter().map(|p| p.ty.elems()).max().unwrap();
        assert!(most(&wide) > 2 * Fill::TASK, "no tensor has three tasks");
        for t in [&t, &wide] {
            let c = t.build_c(&COptions::default()).unwrap();
            let mut engine = t.native(&c, 7, None).unwrap();
            engine.draw(7).unwrap();
            let got = engine.into_values();
            let env = Env::<f32>::new(&t.step, 7);
            let want = env.params.iter().flatten().chain(&env.states);
            assert_eq!(got.len(), want.clone().count());
            assert!(got.iter().zip(want).all(|(g, w)| *g == w.data));
        }
    }

    /// The prompt of the tests below, the first token after it and the
    /// four after that, as the next-token model gives them one step at a
    /// time. It leaves the cache as the prefill of the prompt wrote it.
    fn waited(d: &mut Decoder, classes: usize) -> ([u32; 3], u32, Vec<u32>) {
        let prompt = [1, 2, 3];
        let first = |d: &mut Decoder| {
            let row = d.logits(Feed::Window(&prompt, 0)).unwrap();
            crate::sample::pick(&row[..classes], 0.0, &mut crate::Rng(0)) as u32
        };
        let token = first(d);
        let mut want = Vec::new();
        let mut each = |k| {
            want.push(k);
            true
        };
        let greedy = Draw::new(0.0, 4);
        host_steps(
            d,
            token,
            prompt.len(),
            classes,
            &greedy,
            &mut Rng(0),
            4,
            &mut each,
        )
        .unwrap();
        assert_eq!(first(d), token);
        (prompt, token, want)
    }

    /// The tokens that the queued steps at `pos` and after it picked.
    fn picked(d: &Decoder, pos: usize, n: usize) -> Vec<u32> {
        let g = d.greedy.as_ref().unwrap();
        (pos..pos + n)
            // SAFETY: the steps at these positions ran, so they are below
            // `context`, the length of `picked`.
            .map(|p| unsafe { g.picked.add(p).read() } as u32)
            .collect()
    }

    /// A step of the greedy model gives the logits of the next-token model
    /// to the bit and picks the token that the host picks from them. Steps
    /// that are still queued when their run is dropped have ended by then,
    /// with their tokens written, and the next run goes on after them.
    #[test]
    fn queued_steps_end_before_their_run_is_dropped() {
        for device in [Device::Metal, Device::CudaEmulated] {
            queued_steps_end_on(device);
        }
    }

    fn queued_steps_end_on(device: Device) {
        let Some((t, sampler, arena)) = tiny_on(device) else {
            return;
        };
        let (lib, models) = (&sampler.lib, &sampler.models);
        let mut d = Decoder::new(lib, sampler.device, models, &t, &arena).unwrap();
        let classes = 20;
        let (prompt, token, want) = waited(&mut d, classes);
        let pos = prompt.len();
        let bits = |m: &Model, out: usize| -> Vec<u32> {
            m.output_data(out).iter().map(|v| v.to_bits()).collect()
        };

        let mut run = Ahead::start(&mut d, token, pos, classes, None);
        run.queue().unwrap();
        assert_eq!(run.finish().unwrap(), want[0]);
        drop(run);
        let g = d.greedy.as_ref().unwrap();
        let greedy = bits(&g.m, g.m.logits().unwrap());
        d.logits(Feed::Next(token, pos)).unwrap();
        assert_eq!(greedy, bits(&d.next, d.outs[1]));

        let mut run = Ahead::start(&mut d, token, pos, classes, None);
        run.queue().unwrap();
        run.queue().unwrap();
        drop(run);
        assert_eq!(picked(&d, pos, 2), want[..2]);
        let mut run = Ahead::start(&mut d, want[1], pos + 2, classes, None);
        run.queue().unwrap();
        run.queue().unwrap();
        assert_eq!(run.finish().unwrap(), want[2]);
        assert_eq!(run.finish().unwrap(), want[3]);
    }

    /// The draw model draws the tokens that the host draws from the logits
    /// of the next-token model, from every token and with the filters, and
    /// leaves the draws of `rng` where the host leaves them, also when a
    /// run stops early.
    #[test]
    fn queued_draws_are_those_of_the_host() {
        for device in [Device::Metal, Device::CudaEmulated] {
            queued_draws_on(device);
        }
    }

    fn queued_draws_on(device: Device) {
        let Some((t, sampler, arena)) = tiny_on(device) else {
            return;
        };
        let (lib, models) = (&sampler.lib, &sampler.models);
        let mut d = Decoder::new(lib, sampler.device, models, &t, &arena).unwrap();
        assert!(d.draw.is_some() && d.sorted.is_some(), "no draw models");
        let classes = 20;
        let (prompt, token, _) = waited(&mut d, classes);
        let draws = [
            Draw::new(1.5, 0),
            Draw {
                top_k: 5,
                top_p: 0.75,
                ..Draw::new(0.875, 0)
            },
            Draw {
                top_k: 3,
                min_p: 0.25,
                ..Draw::new(2.0, 0)
            },
            Draw {
                top_p: 0.75,
                ..Draw::new(0.875, 0)
            },
            Draw {
                min_p: 0.25,
                ..Draw::new(1.5, 0)
            },
        ];
        let run = |d: &mut Decoder, draw: &Draw, queued: bool| {
            let mut rng = Rng(5);
            let mut got = Vec::new();
            let mut each = |k| {
                got.push(k);
                got.len() < 12
            };
            let pos = prompt.len();
            match queued {
                true => d.steps(token, pos, classes, draw, &mut rng, 16, &mut each),
                false => host_steps(d, token, pos, classes, draw, &mut rng, 16, &mut each),
            }
            .unwrap();
            (got, rng.0)
        };
        for draw in &draws {
            let (queued, waited) = (run(&mut d, draw, true), run(&mut d, draw, false));
            assert_eq!(queued, waited, "{draw:?}");
            assert_eq!(queued.0.len(), 12);
        }
    }

    /// Releasing what the GPU holds of an arena waits for the steps that
    /// are queued on it, so the arena can be freed after it.
    #[test]
    fn release_waits_for_queued_steps() {
        let Some((t, sampler, arena)) = tiny_on_metal() else {
            return;
        };
        let (lib, models) = (&sampler.lib, &sampler.models);
        let mut d = Decoder::new(lib, sampler.device, models, &t, &arena).unwrap();
        let classes = 20;
        let (prompt, token, want) = waited(&mut d, classes);
        let mut run = Ahead::start(&mut d, token, prompt.len(), classes, None);
        for _ in 0..4 {
            run.queue().unwrap();
        }
        // The run never waits for its steps.
        std::mem::forget(run);
        let g = d.greedy.as_ref().unwrap();
        // SAFETY: the function is one of the model's, whose arena this is.
        unsafe { (g.m.release.unwrap())(arena.ptr.cast()) };
        assert_eq!(picked(&d, prompt.len(), 4), want);
    }

    /// A token outside the model fails the step that reads it, and the
    /// run reports it although the step before it had ended well.
    #[test]
    fn a_failed_queued_step_fails_the_run() {
        for device in [Device::Metal, Device::CudaEmulated] {
            a_failed_queued_step_fails_on(device);
        }
    }

    fn a_failed_queued_step_fails_on(device: Device) {
        let Some((t, sampler, arena)) = tiny_on(device) else {
            return;
        };
        let (lib, models) = (&sampler.lib, &sampler.models);
        let mut d = Decoder::new(lib, sampler.device, models, &t, &arena).unwrap();
        let mut seen = Vec::new();
        let mut each = |k| {
            seen.push(k);
            true
        };
        let greedy = Draw::new(0.0, 4);
        let e = (d.steps(1 << 20, 3, 20, &greedy, &mut Rng(0), 4, &mut each)).unwrap_err();
        assert!(e.contains("out of range"), "{e}");
        assert!(seen.is_empty());
        // The models still run after it.
        let (_, _, want) = waited(&mut d, 20);
        assert_eq!(want.len(), 4);
    }

    /// The generated C copies as many values as the program says, so inputs
    /// that hold fewer, or other types, must not reach it. Nor may a step
    /// that writes its token past the end of the state for the tokens.
    #[test]
    fn a_step_never_reads_or_writes_past_what_it_was_given() {
        let Some((t, sampler, arena)) = tiny_on(Device::CudaEmulated) else {
            return;
        };
        let (lib, models) = (&sampler.lib, &sampler.models);
        let mut d = Decoder::new(lib, sampler.device, models, &t, &arena).unwrap();
        let e = d
            .next
            .run_tokens(&[], &[0], &[], None, &[], &[])
            .unwrap_err();
        assert!(e.contains("reads 1 x i32 from `idx`"), "{e}");
        let e = d.next.run(&[Input::F32(&[1.0]), Input::I32(&[0])]);
        assert!(e.unwrap_err().contains("from `idx`"));
        let end = d.greedy.as_ref().unwrap().context;
        let mut run = Ahead::start(&mut d, 1, end - 1, 20, None);
        run.queue().unwrap();
        let e = run.queue().unwrap_err();
        assert!(e.contains("past the end of the cache"), "{e}");
    }

    #[test]
    fn an_arena_knows_which_tensors_lie_in_it() {
        let arena = Arena::new(PAGE).unwrap();
        let ok = |at: usize, bytes: usize| {
            let p = arena.ptr.wrapping_add(at).cast_const().cast();
            let check = std::panic::AssertUnwindSafe(|| arena.check(p, bytes));
            std::panic::catch_unwind(check).is_ok()
        };
        assert!(ok(0, PAGE) && ok(64, PAGE - 64) && ok(PAGE, 0));
        assert!(!ok(64, PAGE - 63) && !ok(PAGE + 4, 0) && !ok(2, 4));
        assert!(!ok(0usize.wrapping_sub(arena.ptr as usize), 4), "null");
    }

    #[test]
    fn a_discard_keeps_the_bytes_around_it() {
        let arena = Arena::new(4 << 16).unwrap();
        // SAFETY: the arena has these bytes and outlives each slice of them. No
        // slice is used after the next `discard` or the next slice.
        let slice = || unsafe { std::slice::from_raw_parts_mut(arena.ptr, arena.bytes) };
        for (start, end) in [(0, 5 << 14), (3 << 14, 9 << 14), (100, (3 << 16) + 100)] {
            slice().fill(1);
            arena.discard(start, end - start);
            let bytes = slice();
            assert!(bytes[..start].iter().all(|&b| b == 1), "before {start}");
            assert!(bytes[end..].iter().all(|&b| b == 1), "after {end}");
        }
        assert_eq!(slice()[2 << 16], 0);
    }

    /// An arena that asks for huge pages starts as zeros, keeps what is
    /// written to it and gives back parts of a huge page like any other.
    #[test]
    fn a_large_arena_is_zeros_and_discards_parts_of_it() {
        let arena = Arena::new(3 * HUGE_ARENA + PAGE).unwrap();
        // SAFETY: as in the test above.
        let slice = || unsafe { std::slice::from_raw_parts_mut(arena.ptr, arena.bytes) };
        assert!(slice().iter().all(|&b| b == 0));
        slice().fill(1);
        let (start, end) = (HUGE_ARENA / 2 + 100, 2 * HUGE_ARENA + PAGE);
        arena.discard(start, end - start);
        let bytes = slice();
        assert!(bytes[..start].iter().all(|&b| b == 1));
        assert!(bytes[end..].iter().all(|&b| b == 1));
        let (start, end) = (start.next_multiple_of(PAGE), end / PAGE * PAGE);
        assert!(bytes[start..end].iter().all(|&b| b == 0));
    }

    /// The file at the end of an arena keeps what is written out, the memory
    /// before it is given back as in any arena, and nothing is left of the file.
    #[test]
    fn a_file_holds_the_end_of_an_arena() {
        let dir = frugl_codegen_c::new_temp_dir("arena-on-disk").unwrap();
        let files = || std::fs::read_dir(&dir).unwrap().count();
        for at in [0, 3 * PAGE] {
            let mut arena = Arena::mapped(at + 5 * PAGE - 100, true).unwrap();
            let mut new = std::fs::OpenOptions::new();
            new.read(true).write(true).create_new(true);
            let file = sys::open_unnamed(&mut new, &dir.join("weights")).unwrap();
            // SAFETY: these are the pages at the end of a new mapping.
            unsafe { sys::lay_on_disk(arena.ptr.add(at), 5 * PAGE, &file) }.unwrap();
            arena.file.set(Some(file));
            arena.disk_at = Some(at);
            // SAFETY: as in the tests above.
            let slice = || unsafe { std::slice::from_raw_parts_mut(arena.ptr, arena.bytes) };
            assert!(slice().iter().all(|&b| b == 0));
            slice().fill(1);
            arena.write_out(at + PAGE + 5, 2 * PAGE).unwrap();
            assert!(slice().iter().all(|&b| b == 1));
            slice()[at + PAGE] = 2;
            arena.write_out(at, 5 * PAGE).unwrap();
            assert_eq!(slice()[at + PAGE], 2);
            arena.discard(0, at);
            assert!(slice()[..at].iter().all(|&b| b == 0));
            assert!(slice()[at + 2 * PAGE..].iter().all(|&b| b == 1));
            drop(arena);
            assert_eq!(files(), 0);
        }
        // An arena without its file is freed too.
        drop(Arena::mapped(4 * PAGE, true).unwrap());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn only_windows_avoids_512_bit_vectors() {
        assert_eq!(vector_flags(false), ["-march=native"]);
        let windows = ["-march=native", "-mprefer-vector-width=256"];
        assert_eq!(vector_flags(true), windows);
    }

    /// Rows that end one after another leave the rest to the models for fewer
    /// rows, whose logits are those of the model for all rows, bit for bit,
    /// also for rows whose cache moves to the place of one that ended.
    #[test]
    fn rows_that_go_on_get_the_logits_of_all_rows() {
        if std::process::Command::new("cc")
            .arg("--version")
            .output()
            .is_err()
        {
            eprintln!("skipped, no `cc` found");
            return;
        }
        assert_eq!(narrower(32), [8, 16, 24]);
        assert_eq!(narrower(3), [1, 2]);
        assert_eq!(narrower(1), [0; 0]);
        let src = include_str!("../../../examples/tiny/tiny.frugl");
        let text = include_str!("../../../examples/tiny/rhymes.txt");
        // The model for 512 rows needs all of the memory. Those for fewer rows
        // have room for some of the q4 weights in f16, which change no bit. All
        // models of 64 rows have room and share what the first one unpacked.
        let frozen = src.replace(
            "  steps ",
            "  freeze *_w;\n  store q4 for frozen;\n  steps ",
        );
        let kept = |p: &KernelProgram| p.buffers.iter().any(|b| b.kind == BufKind::Copy);
        for (src, rows) in [(src, 8), (&frozen, 64), (&frozen, 512)] {
            let t =
                Trainer::from_texts(&frugl_front::compile(src).unwrap(), &[text, text]).unwrap();
            let opts = COptions {
                portable_gemm: true,
                ..COptions::default()
            };
            let env = Env::<f32>::new(&t.step, 1);
            for device in [Device::Cpu, Device::CudaEmulated] {
                let c = t.build_with_rows(&opts, device, rows, || {}).unwrap();
                assert!(!c.live.is_empty(), "{device:?}");
                let (kv, [pre, next]) = c.rows.as_ref().unwrap();
                let copies = rows > 8 && device == Device::CudaEmulated;
                assert_eq!(kept(next), copies && rows == 64);
                assert!(c.live.iter().all(|l| kept(&l.1) == copies));
                let run = |left: &[Vec<usize>], narrow: bool| -> Vec<Vec<f64>> {
                    let arena = Rc::new(Arena::new(c.arena_bytes).unwrap());
                    let mut step = Model::new(&c.lib, device, FWD, &c.fwd, &arena, BATCH).unwrap();
                    step.write_params(&c.fwd, &env).unwrap();
                    let models = [(PREFILL_ROWS, pre), (NEXT_ROWS, next)];
                    let mut m = RowModels::new(&c.lib, device, kv, &models, &arena).unwrap();
                    for (name, (n, p)) in LIVE_ROWS.into_iter().zip(&c.live).filter(|_| narrow) {
                        let model = Model::new(&c.lib, device, name, p, &arena, TOKENS).unwrap();
                        let logits = model.logits().unwrap();
                        m.live.push((*n, model, logits));
                    }
                    let prompts: Vec<Vec<u32>> =
                        (0..rows as u32).map(|r| vec![r % 28, r % 28 + 1]).collect();
                    let windows: Vec<(&[u32], usize)> =
                        prompts.iter().map(|p| (&p[..], 0)).collect();
                    m.logits(Feeds::Windows(&windows)).unwrap();
                    let step = |(i, rows): (usize, &Vec<usize>)| {
                        let feeds: Vec<_> = (rows.iter())
                            .map(|&r| (r, ((3 * r + i) % 20) as u32, 2 + i))
                            .collect();
                        m.logits(Feeds::Live(&feeds)).unwrap()
                    };
                    left.iter().enumerate().map(step).collect()
                };
                let some = |keep: &dyn Fn(usize) -> bool| -> Vec<usize> {
                    (0..rows).filter(|&r| keep(r)).collect()
                };
                let left = [
                    some(&|_| true),
                    some(&|r| r % 4 != 1),
                    some(&|r| [2, 3, 7].contains(&(r % 8))),
                    some(&|r| r % 4 == 3),
                    some(&|r| r == rows - 1),
                ];
                assert_eq!(run(&left, true), run(&left, false), "{device:?}");
            }
        }
    }

    /// A run waits for all its models before the first step, so a run that
    /// draws 32 replies at once compiles 3 models for fewer rows and no more.
    #[test]
    fn a_run_compiles_three_models_for_fewer_rows() {
        if std::process::Command::new("cc")
            .arg("--version")
            .output()
            .is_err()
        {
            eprintln!("skipped, no `cc` found");
            return;
        }
        let src = include_str!("../../../examples/tiny/tiny.frugl");
        let text = include_str!("../../../examples/tiny/rhymes.txt");
        let t = Trainer::from_texts(&frugl_front::compile(src).unwrap(), &[text, text]).unwrap();
        let opts = COptions {
            portable_gemm: true,
            ..COptions::default()
        };
        let c = t.build_with_rows(&opts, Device::Cpu, 32, || {}).unwrap();
        let rows: Vec<usize> = c.live.iter().map(|l| l.0).collect();
        assert_eq!(rows, [8, 16, 24]);
        // The library holds what was compiled.
        let compiled = (1..=32).filter(|k| {
            let name = format!("frugl_train_live{k}");
            // SAFETY: the generated header declares this type.
            unsafe { c.lib.sym::<ArenaBytesFn>(&name, "arena_bytes") }.is_ok()
        });
        assert_eq!(compiled.count(), 3);
    }

    #[test]
    fn prune_keeps_the_most_recently_used_steps() {
        let dir = std::env::temp_dir().join(format!("frugl-prune-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let start = SystemTime::now() - Duration::from_secs(100);
        let names = [
            "step-a.so",
            "step-b.so",
            "step-c.so",
            "step-d.so",
            "step-e.so",
        ];
        // Last used in the order c, a, e, b, d.
        for (age, name) in [1, 3, 0, 4, 2].into_iter().zip(names) {
            let f = std::fs::File::create(dir.join(name)).unwrap();
            f.set_modified(start + Duration::from_secs(age)).unwrap();
        }
        std::fs::write(dir.join("other.txt"), "").unwrap();
        std::fs::write(dir.join("step-f.part42"), "").unwrap();
        prune(&dir, "step-", ".so", 3);
        let mut left: Vec<_> = std::fs::read_dir(&dir)
            .unwrap()
            .map(|e| e.unwrap().file_name().into_string().unwrap())
            .collect();
        left.sort();
        assert_eq!(
            left,
            [
                "other.txt",
                "step-b.so",
                "step-d.so",
                "step-e.so",
                "step-f.part42"
            ]
        );
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
