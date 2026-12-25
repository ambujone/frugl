//! How long a run takes, before it starts.
//!
//! A step is a list of kernels whose shapes and dtypes are all known, and
//! most of them come many times: every layer runs the same loops on other
//! buffers. [`Trainer::predict`] finds the kernels that differ by the code
//! that they compile to. It compiles those that this computer has not timed
//! yet, runs each for a moment where the step would run it in the arena and
//! keeps the times in the cache directory. The time of a step is the sum
//! over its kernels. So a plan for another budget measures only the few
//! kernels that are new in it.
//!
//! A kernel reads what the kernels before it wrote. If one of those is not
//! run here, because another with the same code is, then the buffer gets
//! other numbers of an ordinary size, outside the time of any kernel. Zeros
//! and tiny numbers would not do: a CPU takes longer for numbers near the
//! least that f32 holds, and a page that nothing wrote is not yet in memory.
//! Numbers of f32 come before each round and integers, which are few, right
//! before the kernel. A long pause between two kernels would put the threads
//! of the step to sleep, which a step never does.

use super::*;
use frugl_sched::KernelBody;
use std::cell::RefCell;
use std::collections::{BTreeSet, HashMap, HashSet};
use std::io::Write;

/// What a run does besides its steps, for [`Trainer::predict`].
#[derive(Copy, Clone, PartialEq, Debug)]
pub struct RunWork {
    pub steps: u64,
    /// Whether the model starts from a file. Then the run evaluates before
    /// the first step and its checkpoint leaves out the frozen params.
    pub from_file: bool,
    /// The most tokens of the sample at its end.
    pub tokens: usize,
    pub seed: u64,
}

/// The seconds that a run takes, by what it does.
#[derive(Copy, Clone, PartialEq, Debug, Default)]
pub struct RunTime {
    /// One optimizer step.
    pub step: f64,
    /// All of them.
    pub training: f64,
    pub evaluation: f64,
    pub sampling: f64,
    /// Writing the checkpoint at the end.
    pub saving: f64,
    /// Scheduling the models and compiling them if the cache does not have
    /// them.
    pub compiling: f64,
    /// Drawing the params or reading them from a file.
    pub starting: f64,
}

impl RunTime {
    pub fn total(&self) -> f64 {
        self.training
            + self.evaluation
            + self.sampling
            + self.saving
            + self.compiling
            + self.starting
    }
}

/// The file in the cache directory with the times of this computer.
const TIMES: &str = "kernel-times";

/// How long the kernels of one model are run again and again, unless one
/// round of them takes longer.
const MEASURE: Duration = Duration::from_millis(600);

/// The values that are drawn and saved to see how long that takes.
const VALUES: usize = 8 << 20;

type TickFn = extern "C" fn(*mut c_void) -> c_int;
type ProbeFn =
    unsafe extern "C" fn(*mut c_void, *const *const c_void, *const f32, TickFn, *mut c_void);

impl Trainer {
    /// Predicts the time of a run on `device`, which measures the kernels
    /// that the cache of `opts` has no time for. Fit the step first (see
    /// [`Trainer::fit_for`]).
    pub fn predict(
        &self,
        opts: &COptions,
        device: Device,
        run: &RunWork,
    ) -> Result<RunTime, String> {
        check_device(device)?;
        let start = Instant::now();
        let s = self.schedule(device, None)?;
        let scheduling = start.elapsed().as_secs_f64();
        let mut models = s.train_models();
        // The models that write text are a library of their own (see
        // `build_step`). A GPU trains while it compiles.
        let first = models.len();
        let waits = device == Device::Cpu && run.tokens > 0 && s.kv.is_some();
        models.extend(s.text_models().into_iter().flatten());
        let evals = self.eval.as_ref().map_or(0, |e| {
            (run.steps / e.every + run.from_file as u64) * e.batches
        });
        let used = |name| match name {
            FWD => evals > 0 || run.tokens > 0 && s.kv.is_none(),
            PREFILL | NEXT => run.tokens > 0,
            _ => true,
        };
        let mut clock = Clock::new(self, opts, device)?;
        let timed: Vec<InLibrary> = models.iter().copied().filter(|m| used(m.0)).collect();
        let times = clock.times(&timed)?;
        let time = |name| {
            let i = timed.iter().position(|m| m.0 == name);
            i.map_or(0.0, |i| times[i])
        };

        let batches = run.steps as f64 * self.accumulate as f64;
        let step = (self.shares(run).iter())
            .map(|&(name, share)| share * time(name))
            .sum::<f64>();
        // An answer ends with its line, so a sample is as long as those of
        // the data.
        let tokens = match self.sources.first() {
            Some((_, crate::Source::Lines(rows))) => {
                run.tokens.min(rows.counts().1.div_ceil(rows.len().max(1)))
            }
            _ => run.tokens,
        };
        let sampling = match s.kv {
            _ if tokens == 0 => 0.0,
            // Past `T` tokens every token reads its whole window again.
            Some(_) => {
                let alone = tokens.min(self.shape[1]);
                (tokens - alone + 1) as f64 * time(PREFILL) + alone as f64 * time(NEXT)
            }
            None => tokens as f64 * time(FWD),
        };
        Ok(RunTime {
            step: step * self.accumulate as f64,
            training: step * batches,
            evaluation: evals as f64 * time(FWD),
            sampling,
            saving: clock.saving(self.saved(run.from_file))?,
            starting: clock.starting(self.step.params.iter().map(|p| p.ty.elems() as u64).sum())?,
            compiling: scheduling
                + clock.compiling(&models[..first])?
                + if waits {
                    clock.compiling(&models[first..])?
                } else {
                    0.0
                },
        })
    }

    /// The models that train on the batches of the first pass of a run, each
    /// with its share of them.
    fn shares(&self, run: &RunWork) -> Vec<(&'static str, f64)> {
        use crate::{Chats, Source::*};
        let Some((_, Lines(rows) | Chats(Chats { rows, .. }))) = self.sources.first() else {
            return vec![(STEP, 1.0)];
        };
        let unit = if rows.paired { 2 } else { 1 };
        let order = self.pass(rows.len(), unit, |r| rows.end(r), run.seed, 0);
        let batches = order.chunks(self.shape[0]);
        let share = 1.0 / batches.len() as f64;
        let model = |batch: &[usize]| {
            let end = batch.iter().map(|&r| rows.end(r)).max().unwrap_or(0);
            let fits = self.short.iter().position(|s| s.0 >= end);
            fits.map_or(STEP, |i| CUTS[i])
        };
        batches.map(|b| (model(b), share)).collect()
    }

    /// The values in a checkpoint. It leaves out the frozen params if the
    /// model starts from a file, which has them.
    fn saved(&self, from_file: bool) -> u64 {
        persistents(&self.step)
            .filter(|(x, ..)| match x {
                Persistent::Param(p) => {
                    let name = &self.step.params[*p as usize].name;
                    !from_file || !self.frozen.contains(name)
                }
                Persistent::State(_) => true,
            })
            .map(|(_, ty, _)| ty.elems() as u64)
            .sum()
    }
}

/// Times kernels on one device and keeps the times.
struct Clock<'a> {
    t: &'a Trainer,
    opts: &'a COptions,
    device: Device,
    gemm: GemmLib,
    flags: (Vec<String>, Vec<String>),
    nvrtc: Option<&'static Nvrtc>,
    /// A hash of all that a time depends on besides the kernel.
    machine: u64,
    /// The seconds of each kernel by the hash of its code.
    kept: HashMap<u64, f64>,
    /// The bytes of memory that are free on this computer and on its GPU,
    /// if they are known and count.
    free: [Option<u64>; 2],
}

impl<'a> Clock<'a> {
    fn new(t: &'a Trainer, opts: &'a COptions, device: Device) -> Result<Clock<'a>, String> {
        // How long the search for a CBLAS library takes if it runs now.
        let mut searched = None;
        let gemm = match opts.portable_gemm || device == Device::Cuda {
            true => GemmLib::Portable,
            false => match opts.cache.as_deref().and_then(GemmLib::remembered) {
                Some(gemm) => gemm,
                None => {
                    let start = Instant::now();
                    let gemm = GemmLib::from_env()?;
                    searched = Some(start.elapsed().as_secs_f64());
                    if let Some(dir) = &opts.cache {
                        gemm.remember(dir);
                    }
                    gemm
                }
            },
        };
        let mut clock = Clock {
            flags: (gemm.compile_flags(), gemm.link_flags()),
            nvrtc: match device {
                Device::Cuda => cuda_tools()?,
                _ => None,
            },
            t,
            opts,
            device,
            gemm,
            machine: 0,
            kept: HashMap::new(),
            free: [
                sys::free_memory(),
                match device {
                    Device::Cuda => (cuda_memory(0).ok())
                        .map(|(free, _)| free.saturating_sub(crate::CUDA_RESERVED)),
                    _ => None,
                },
            ],
        };
        let mut key = clock.compiler().key();
        for text in clock.depends()? {
            key.write(text.as_bytes());
        }
        clock.machine = key.0;
        let text = (opts.cache.as_ref()).and_then(|d| std::fs::read_to_string(d.join(TIMES)).ok());
        // A line that another version wrote is not a time and is left out.
        clock.kept = (text.iter().flat_map(|t| t.lines()))
            .filter_map(|l| {
                let (key, seconds) = l.split_once(' ')?;
                Some((u64::from_str_radix(key, 16).ok()?, seconds.parse().ok()?))
            })
            .collect();
        let known = clock.kept.contains_key(&clock.key(SEARCH));
        if let Some(seconds) = searched.filter(|_| !known) {
            clock.keep(&[(clock.key(SEARCH), seconds)]);
        }
        Ok(clock)
    }

    fn compiler(&self) -> Compiler<'_> {
        let shared = shares_gemms(self.device, &self.gemm);
        compiler(self.device, &self.flags, shared, self.nvrtc)
    }

    /// What a time depends on besides the kernel and the flags that compile
    /// it: the processor, the compiler and the code that every step shares,
    /// such as the matrix products of [`frugl_codegen_c::RUNTIME`].
    fn depends(&self) -> Result<Vec<String>, String> {
        let mut on = vec![
            sys::processor(),
            performance_cores().to_string(),
            std::env::var("FRUGL_THREADS").unwrap_or_default(),
            version(CC),
            frugl_codegen_c::RUNTIME.into(),
            GEMM_FILE.1.into(),
        ];
        if self.device == Device::Cuda {
            on.push(cuda_name());
            on.push(format!("{:?}", cuda_gpus()?));
            on.push(version(self.compiler().program));
        }
        if matches!(self.device, Device::Cuda | Device::CudaEmulated) {
            on.push(frugl_codegen_cuda::HOST.into());
            on.push(frugl_codegen_cuda::DRIVER.into());
        }
        Ok(on)
    }

    /// The name that `what` has among the times.
    fn key(&self, what: &str) -> u64 {
        let mut key = Fnv(self.machine);
        key.write(what.as_bytes());
        key.0
    }

    /// Keeps new times, for this run and in the cache directory. If that
    /// cannot hold them, the next plan measures again.
    fn keep(&mut self, new: &[(u64, f64)]) {
        self.kept.extend(new.iter().copied());
        let Some(dir) = self.opts.cache.as_ref().filter(|_| !new.is_empty()) else {
            return;
        };
        let text: String = (new.iter())
            .map(|(key, seconds)| format!("{key:016x} {seconds:e}\n"))
            .collect();
        let _ = frugl_codegen_c::create_private_dir_all(dir).and_then(|()| {
            let mut file = std::fs::OpenOptions::new();
            let mut file = file.create(true).append(true).open(dir.join(TIMES))?;
            // One write, so that the lines of two plans do not mix.
            file.write_all(text.as_bytes())
        });
    }

    /// The seconds that one run of each of `models` takes.
    fn times(&mut self, models: &[InLibrary]) -> Result<Vec<f64>, String> {
        let mut keys = Vec::new();
        for &(name, p, layout) in models {
            let texts = match self.device {
                Device::Cuda | Device::CudaEmulated => {
                    let widen = widen(name, self.t.f16_matmuls);
                    frugl_codegen_cuda::launch_texts(p, layout, widen).map_err(|e| e.0)?
                }
                _ => frugl_codegen_c::kernel_texts(p, layout),
            };
            keys.push(texts.iter().map(|t| self.key(t)).collect::<Vec<u64>>());
        }
        let mut seen = HashSet::new();
        let new: Vec<Vec<bool>> = (keys.iter())
            .map(|keys| {
                let new = |k: &u64| !self.kept.contains_key(k) && seen.insert(*k);
                keys.iter().map(new).collect()
            })
            .collect();
        if !seen.is_empty() {
            let mut found = Vec::new();
            for ((run, seconds), keys) in new.iter().zip(self.measure(models, &new)?).zip(&keys) {
                let ran = keys.iter().zip(run).filter(|(_, run)| **run);
                found.extend(ran.map(|(&k, _)| k).zip(seconds));
            }
            self.keep(&found);
        }
        let sum = |keys: &Vec<u64>| keys.iter().map(|k| self.kept[k]).sum();
        Ok(keys.iter().map(sum).collect())
    }

    /// The seconds of each kernel of `models` that `run` names, in order.
    fn measure(
        &mut self,
        models: &[InLibrary],
        run: &[Vec<bool>],
    ) -> Result<Vec<Vec<f64>>, String> {
        self.check_room(models)?;
        let some = |i: &usize| run[*i].contains(&true);
        let mut files = Vec::new();
        for i in (0..models.len()).filter(some) {
            let (name, p, layout) = models[i];
            let opts = Options {
                name: name.to_string(),
                emit_main: false,
                driver_scalars: Vec::new(),
                split: Some(split_bytes(self.device, cfg!(target_os = "linux"))),
            };
            let src = match self.device {
                Device::Cuda | Device::CudaEmulated => {
                    let widen = widen(name, self.t.f16_matmuls);
                    frugl_codegen_cuda::emit_probe(p, layout, &opts, widen, &run[i])
                }
                _ => frugl_codegen_c::emit_probe(p, layout, &opts, &run[i]),
            };
            for f in src.map_err(|e| e.0)?.files {
                if !files.contains(&f) {
                    files.push(f);
                }
            }
        }
        if shares_gemms(self.device, &self.gemm) {
            files.push((GEMM_FILE.0.to_string(), GEMM_FILE.1.to_string()));
        }
        let start = Instant::now();
        let mut lib = compile(&files, &self.compiler(), None, 0, &|| true)?;
        let rate = start.elapsed().as_secs_f64() / work(&files);
        self.keep(&[(self.key(COMPILING), rate)]);
        let names: Vec<_> = models.iter().map(|m| m.0).collect();
        lib.find_pools(&names);
        let bytes = models
            .iter()
            .map(|m| frugl_codegen_c::arena_bytes(m.1, m.2));
        let arena = Arena::new(bytes.max().unwrap_or(0) as usize)?;
        (0..models.len())
            .map(|i| match some(&i) {
                true => self.probe(&lib, &arena, models[i], &run[i]),
                false => Ok(Vec::new()),
            })
            .collect()
    }

    /// Fails if the arena of `models`, nearly all of which they fill, takes
    /// more than 7/8 of the memory that is free.
    fn check_room(&self, models: &[InLibrary]) -> Result<(), String> {
        let most = |bytes: &dyn Fn(&InLibrary) -> u64| models.iter().map(bytes).max().unwrap_or(0);
        let arena = |m: &InLibrary| frugl_codegen_c::arena_bytes(m.1, m.2);
        let needs = match self.device {
            // The arena of the computer holds only what stays from step to
            // step, and that of the GPU not the weights that wait outside.
            Device::Cuda => [
                most(&|m| m.2.persistent_bytes + m.2.host_bytes),
                most(&|m| arena(m) - m.2.host_bytes),
            ],
            _ => [most(&arena), 0],
        };
        for ((need, free), of) in needs.into_iter().zip(self.free).zip(["", " of the GPU"]) {
            if let Some(free) = free.filter(|free| need > free / 8 * 7) {
                return Err(format!(
                    "timing it takes {} of memory and {}{of} is free",
                    frugl_plan::fmt_bytes(need),
                    frugl_plan::fmt_bytes(free)
                ));
            }
        }
        Ok(())
    }

    /// Runs the kernels `run` of a model in rounds and gives the time of
    /// each.
    fn probe(
        &self,
        lib: &Library,
        arena: &Arena,
        (name, p, layout): InLibrary,
        run: &[bool],
    ) -> Result<Vec<f64>, String> {
        let cuda = matches!(self.device, Device::Cuda | Device::CudaEmulated);
        let at = frugl_codegen_c::addresses(p, layout);
        let bounds = bounds(p, self.t.shape[1]);
        let numbers = RefCell::new(Numbers::new());
        let fill = |b: BufferId| {
            let buf = p.buffer(b);
            let len = buf.bytes() as usize;
            assert!(at[b.index()] as usize + len <= arena.bytes);
            // SAFETY: the bytes lie in the arena, no slice of which is alive
            // and whose kernels do not run now.
            let out = unsafe {
                std::slice::from_raw_parts_mut(arena.ptr.add(at[b.index()] as usize), len)
            };
            match buf.kind {
                BufKind::Scalar => store(out, buf.dtype, scalar(self.t, &buf.name)),
                _ => numbers.borrow_mut().fill(buf, bounds[b.index()], out),
            }
        };
        // What the kernels that run read and no other one that runs wrote:
        // params and states, floats, and the integers of each kernel unless
        // an earlier one already read them.
        let mut fills: Vec<Vec<BufferId>> = Vec::new();
        let (mut held, mut floats) = (BTreeSet::new(), BTreeSet::new());
        if !cuda {
            let mut written: HashMap<BufferId, bool> = HashMap::new();
            for (k, &run) in p.kernels.iter().zip(run) {
                if run {
                    let mut missing = Vec::new();
                    for b in k.reads() {
                        if p.buffer(b).kind.is_persistent() {
                            held.insert(b);
                        } else if !written.get(&b).is_some_and(|&whole| whole) {
                            match p.buffer(b).dtype {
                                DType::I32 | DType::Bool => missing.push(b),
                                _ => _ = floats.insert(b),
                            }
                            written.insert(b, true);
                        }
                    }
                    held.extend(
                        (k.writes().into_iter()).filter(|&b| p.buffer(b).kind.is_persistent()),
                    );
                    fills.push(missing);
                }
                for b in k.writes() {
                    let whole = written.entry(b).or_insert(true);
                    *whole &= run;
                }
            }
        } else {
            held.extend(&p.persistent);
            fills = vec![Vec::new(); run.iter().filter(|r| **r).count()];
        }
        held.into_iter().for_each(&fill);
        let inputs: Vec<Vec<u32>> = (p.inputs.iter())
            .map(|&b| {
                let buf = p.buffer(b);
                let mut x = vec![0u32; (buf.bytes() as usize).div_ceil(4)];
                // SAFETY: a u32 is four bytes and any bytes make one.
                let out = unsafe {
                    std::slice::from_raw_parts_mut(x.as_mut_ptr().cast::<u8>(), 4 * x.len())
                };
                let out = &mut out[..buf.bytes() as usize];
                numbers.borrow_mut().fill(buf, bounds[b.index()], out);
                x
            })
            .collect();
        let inputs: Vec<*const c_void> = inputs.iter().map(|x| x.as_ptr().cast()).collect();
        let scalars: Vec<f32> = (p.scalars.iter())
            .map(|&b| scalar(self.t, &p.buffer(b).name))
            .collect();
        let mut ticks = Ticks {
            fill: &fill,
            fills: &fills,
            spent: vec![Vec::new(); fills.len()],
            at: 0,
            running: false,
            start: Instant::now(),
        };
        // SAFETY: the types are those that the generated code has for these
        // names. The arena is as large as the largest of its models and
        // holds zeros where nothing was filled in. `tick` gets the `Ticks`
        // that it expects, which lives until the last call returns.
        unsafe {
            lib.sym::<UninitFn>(name, "create_uninit")?(arena.ptr.cast());
            let probe = lib.sym::<ProbeFn>(name, "probe")?;
            let error = match cuda {
                true => Some(lib.sym::<ErrorFn>(name, "error")?),
                false => None,
            };
            let ran = rounds(|| {
                ticks.at = 0;
                floats.iter().for_each(|&b| fill(b));
                probe(
                    arena.ptr.cast(),
                    inputs.as_ptr(),
                    scalars.as_ptr(),
                    tick,
                    (&raw mut ticks).cast(),
                );
                error.map_or(Ok(()), |error| failure(error(arena.ptr.cast())))
            });
            if cuda {
                lib.sym::<ReleaseFn>(name, "release")?(arena.ptr.cast());
            }
            ran?;
        }
        let runs = if cuda {
            frugl_codegen_cuda::PROBE_RUNS
        } else {
            1
        };
        let typical = |mut x: Vec<f64>| {
            // The first round also brings the code and the memory in.
            if x.len() > 1 {
                x.remove(0);
            }
            // Something else on the computer makes a few runs take far
            // longer. So does a step's, but not as often as a few rounds
            // would show it.
            x.sort_by(f64::total_cmp);
            x.truncate((x.len() * 9).div_ceil(10));
            match x.len() {
                0 => Err("internal error: a kernel did not run"),
                n => Ok(x.iter().sum::<f64>() / n as f64),
            }
        };
        (ticks.spent.into_iter())
            .map(|x| Ok(typical(x)? / runs as f64))
            .collect()
    }

    /// The seconds that `work` takes, from the cache if that has them as
    /// `what`.
    fn once(
        &mut self,
        what: &str,
        work: impl FnOnce() -> Result<(), String>,
    ) -> Result<f64, String> {
        let key = self.key(what);
        if !self.kept.contains_key(&key) {
            let start = Instant::now();
            work()?;
            self.keep(&[(key, start.elapsed().as_secs_f64())]);
        }
        Ok(self.kept[&key])
    }

    /// The seconds that drawing `values` params takes. Reading them from a
    /// file takes about as long.
    fn starting(&mut self, values: u64) -> Result<f64, String> {
        let draw = || {
            let arena = Arena::new(4 * VALUES)?;
            // SAFETY: the arena has these bytes and nothing else uses them.
            let out = unsafe { std::slice::from_raw_parts_mut(arena.ptr, 4 * VALUES) };
            let parts = out.chunks_mut(4 * Fill::TASK).enumerate();
            in_parallel(parts, |(k, part)| {
                let mut rng = frugl_interp::Rng::new(k as u64);
                (part.chunks_mut(4)).for_each(|d| store(d, DType::F32, rng.normal() as f32));
            });
            Ok(())
        };
        Ok(self.once("starting", draw)? / VALUES as f64 * values as f64)
    }

    /// The seconds that writing `values` to a checkpoint takes.
    fn saving(&mut self, values: u64) -> Result<f64, String> {
        let cache = self.opts.cache.as_deref();
        let write = || {
            let x = vec![1.0; VALUES];
            let to = |dir: &Path| {
                let path = dir.join(format!("saved-{}", std::process::id()));
                let head: (bool, &str, &[usize]) = (true, "x", &[VALUES]);
                let written = write_parts(&path, 0, &None, None, &[head], |_, out| out(&x));
                let _ = std::fs::remove_file(&path);
                written
            };
            if cache.is_some_and(|dir| to(dir).is_ok()) {
                return Ok(());
            }
            // A cache folder that cannot be written is no reason to give no time.
            if let Ok(dir) = frugl_codegen_c::new_temp_dir("saved") {
                let _ = to(&dir);
                let _ = std::fs::remove_dir_all(&dir);
            }
            Ok(())
        };
        Ok(self.once("saving", write)? / VALUES as f64 * values as f64)
    }

    /// The seconds that compiling `models` takes, or only those of writing
    /// their C if the cache has the step.
    fn compiling(&mut self, models: &[InLibrary]) -> Result<f64, String> {
        let start = Instant::now();
        let Sources { files, key, .. } = sources(
            self.opts,
            self.device,
            self.t.f16_matmuls,
            models,
            &[],
            &self.gemm,
            &self.flags,
            self.nvrtc,
        )?;
        let writing = start.elapsed().as_secs_f64();
        let there = |d: &PathBuf| kept(d, key).exists();
        if self.opts.cache.as_ref().is_some_and(there) {
            return Ok(writing);
        }
        let rate = self.kept.get(&self.key(COMPILING)).copied();
        let compiling = rate.unwrap_or(0.0) * work(&files);
        // The first step that compiles also searches for the CBLAS library,
        // on Linux at the same time (see `load`).
        let search = match self.gemm {
            GemmLib::Cblas(_) if models[0].0 == STEP => {
                self.once(SEARCH, || GemmLib::from_env().map(drop))?
            }
            _ => 0.0,
        };
        Ok(writing
            + match cfg!(target_os = "linux") {
                true => compiling.max(search),
                false => compiling + search,
            })
    }
}

/// What the compiler `program` says of its version.
fn version(program: &str) -> String {
    let out = Command::new(program).arg("--version").output();
    out.map_or(String::new(), |o| {
        String::from_utf8_lossy(&o.stdout).into_owned()
    })
}

/// Calls `round` until [`MEASURE`] is over or it fails: a GPU that failed
/// once does so in every round.
fn rounds(mut round: impl FnMut() -> Result<(), String>) -> Result<(), String> {
    let start = Instant::now();
    loop {
        round()?;
        if start.elapsed() > MEASURE {
            return Ok(());
        }
    }
}

/// What the time of the search for a CBLAS library is kept as.
const SEARCH: &str = "search";

/// What the rate of the compiler is kept as.
const COMPILING: &str = "compiling";

/// The bytes of C or CUDA in `files` that the compiler reads one after
/// another, where several compile at once.
fn work(files: &[(String, String)]) -> f64 {
    let sources = || (files.iter()).filter(|f| [".c", ".cu"].iter().any(|e| f.0.ends_with(e)));
    // What each file compiles besides its kernels.
    let head = files.iter().filter(|f| f.0.ends_with(".h"));
    let head = head.map(|f| f.1.len()).max().unwrap_or(0);
    let bytes: usize = sources().map(|f| f.1.len() + head).sum();
    bytes as f64 / jobs().min(sources().count()).max(1) as f64
}

/// What [`tick`] does before and after a kernel.
struct Ticks<'a> {
    fill: &'a dyn Fn(BufferId),
    /// What it fills before each kernel.
    fills: &'a [Vec<BufferId>],
    /// The seconds of each kernel, one for each round.
    spent: Vec<Vec<f64>>,
    /// The next kernel, and whether it is running.
    at: usize,
    running: bool,
    start: Instant,
}

extern "C" fn tick(to: *mut c_void) -> c_int {
    let now = Instant::now();
    // SAFETY: `Clock::probe` passes its `Ticks`, which nothing else uses
    // while the probe runs.
    let t = unsafe { &mut *to.cast::<Ticks>() };
    if t.running {
        t.spent[t.at].push((now - t.start).as_secs_f64());
        t.at += 1;
    } else {
        t.fills[t.at].iter().for_each(|&b| (t.fill)(b));
    }
    t.running = !t.running;
    t.start = Instant::now();
    0
}

/// The value of the runtime scalar `name` in the middle of a run of `t`.
fn scalar(t: &Trainer, name: &str) -> f32 {
    let value = t.values.iter().find(|v| v.0 == name);
    value.map_or(100.0, |v| v.1 as f32)
}

/// For each buffer of `p`, one more than the largest integer it may hold,
/// where kernels take it as an index. A position is half of the context `t`.
fn bounds(p: &KernelProgram, t: usize) -> Vec<usize> {
    let mut bounds = vec![usize::MAX; p.buffers.len()];
    for k in &p.kernels {
        let bound = match &k.body {
            KernelBody::Loop(l) => (l.passes.iter())
                .flat_map(|pass| pass.accesses())
                .filter_map(|a| Some(a.index.as_ref()?.bound))
                .min(),
            KernelBody::Gemm(g) => g.pick.map(|pick| pick.bound),
            KernelBody::Conv(_) | KernelBody::Fetch(_) => None,
        };
        for b in k.reads() {
            let to = &mut bounds[b.index()];
            *to = bound.map_or(*to, |n| n.min(*to));
        }
    }
    let one = |i: usize, n: usize| match (p.buffers[i].elems, n) {
        (1, n) => n.min(t).div_ceil(2),
        (_, usize::MAX) => 2,
        (_, n) => n,
    };
    bounds
        .into_iter()
        .enumerate()
        .map(|(i, n)| one(i, n))
        .collect()
}

/// The random numbers that fill the buffers.
struct Numbers {
    ints: Vec<u32>,
    /// Those of one dtype and bound as bytes, which take longer to make
    /// than to copy.
    tiles: HashMap<(DType, usize), Vec<u8>>,
}

impl Numbers {
    fn new() -> Numbers {
        // A CPU does not learn a pattern of this many numbers.
        let mut rng = Rng(7);
        Numbers {
            ints: (0..1 << 14).map(|_| rng.next_u64() as u32).collect(),
            tiles: HashMap::new(),
        }
    }

    /// Fills `out`, the bytes of `buf`, with numbers from 1/64 to 1/32 of
    /// both signs, or with integers below `bound`. Optimizer state is 0, as
    /// before the first step.
    fn fill(&mut self, buf: &frugl_sched::Buffer, bound: usize, out: &mut [u8]) {
        if buf.kind == BufKind::State {
            return in_parallel(out.chunks_mut(1 << 20), |x| x.fill(0));
        }
        let float = |&r: &u32| f32::from_bits(0x3C80_0000 | r & 0x807F_FFFF);
        if buf.dtype.is_quantized() {
            let mut f = Fill {
                dtype: buf.dtype,
                elems: buf.elems,
                out,
                at: 0,
                x: Vec::new(),
            };
            let x: Vec<f32> = self.ints.iter().map(float).collect();
            while f.at < f.elems {
                let n = x.len().min(f.elems - f.at);
                f.put(Piece::F32(&x[..n]));
            }
            return;
        }
        if buf.dtype == DType::I32 && buf.elems == 1 {
            return out.copy_from_slice(&(bound as i32).to_ne_bytes());
        }
        let tile = self.tiles.entry((buf.dtype, bound)).or_insert_with(|| {
            let size = buf.dtype.size();
            let mut tile = vec![0; self.ints.len() * size];
            for (d, r) in tile.chunks_mut(size).zip(&self.ints) {
                let i = *r as usize % bound;
                match buf.dtype {
                    DType::I32 => d.copy_from_slice(&(i as i32).to_ne_bytes()),
                    DType::Bool => d[0] = (i % 2) as u8,
                    DType::I8 => d[0] = i as u8,
                    dtype => store(d, dtype, float(r)),
                }
            }
            tile
        });
        let copy = |x: &mut [u8]| x.copy_from_slice(&tile[..x.len()]);
        match out.len() > 1 << 20 {
            true => in_parallel(out.chunks_mut(tile.len()), copy),
            false => out.chunks_mut(tile.len()).for_each(copy),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const TEXT: &str = include_str!("../../../../examples/tiny/rhymes.txt");
    const RUN: RunWork = RunWork {
        steps: 100,
        from_file: false,
        tokens: 20,
        seed: 0,
    };

    fn tiny(layers: usize) -> Trainer {
        let src = include_str!("../../../../examples/tiny/tiny.frugl");
        let more = src.replacen("const L = 2;", &format!("const L = {layers};"), 1);
        assert!(layers == 2 || more != src);
        let m = frugl_front::compile(&more).unwrap();
        let mut t = Trainer::from_texts(&m, &[TEXT, TEXT]).unwrap();
        t.fit(None).unwrap();
        t
    }

    fn options(dir: &Path) -> COptions {
        COptions {
            portable_gemm: true,
            cache: Some(dir.to_path_buf()),
            ..COptions::default()
        }
    }

    /// The first prediction measures and the second reads the same times
    /// from the cache. More layers have no other kernels in the middle, so
    /// their step takes longer and hardly anything new is measured.
    #[test]
    fn kernels_are_timed_once() {
        let dir = frugl_codegen_c::new_temp_dir("times").unwrap();
        let opts = options(&dir);
        let lines = || {
            let text = std::fs::read_to_string(dir.join(TIMES)).unwrap();
            text.lines().count()
        };
        let predict = |t: &Trainer| t.predict(&opts, Device::Cpu, &RUN).unwrap();
        let t = tiny(4);
        let first = predict(&t);
        let measured = lines();
        assert!(first.step > 0.0 && first.sampling > 0.0 && first.compiling > 0.0);
        assert!((first.training / first.step - 100.0).abs() < 1e-6);
        let again = predict(&t);
        assert_eq!((again.step, again.sampling), (first.step, first.sampling));
        assert_eq!(lines(), measured);

        let deeper = predict(&tiny(8));
        assert!(deeper.step > 1.2 * first.step, "{deeper:?} {first:?}");
        let new = lines() - measured;
        assert!(new < measured / 2, "{new} of {measured}");
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// A step that the cache has takes no time to compile, also one with
    /// steps for short rows. Here a compiler takes a second for each byte.
    #[test]
    fn a_compiled_step_is_not_compiled_again() {
        for t in [tiny(2), questions()] {
            let dir = frugl_codegen_c::new_temp_dir("compiled").unwrap();
            let opts = options(&dir);
            let mut clock = Clock::new(&t, &opts, Device::Cpu).unwrap();
            clock.keep(&[(clock.key(COMPILING), 1.0)]);
            let s = t.schedule(Device::Cpu, None).unwrap();
            let before = clock.compiling(&s.train_models()).unwrap();
            t.build_c(&opts).unwrap();
            let after = clock.compiling(&s.train_models()).unwrap();
            assert!(before > 1000.0 && after < 1000.0, "{before} {after}");
            std::fs::remove_dir_all(&dir).unwrap();
        }
    }

    /// The kernels of a CUDA step are timed in the same way. Here the CPU
    /// runs them.
    #[test]
    fn the_emulated_cuda_step_has_a_time() {
        let dir = frugl_codegen_c::new_temp_dir("cuda-times").unwrap();
        let mut t = tiny(2);
        let device = Device::CudaEmulated;
        t.fit_for(None, device.step_target(false)).unwrap();
        let time = t.predict(&options(&dir), device, &RUN).unwrap();
        assert!(time.step > 0.0 && time.sampling > 0.0, "{time:?}");
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// A time holds for one processor, one compiler and one text of the
    /// matrix products.
    #[test]
    fn times_depend_on_the_computer_and_the_runtime() {
        let (t, opts) = (tiny(2), COptions::default());
        let on = |device| Clock::new(&t, &opts, device).unwrap().depends().unwrap();
        let has = |on: &[String], text: &str| on.iter().any(|t| t.contains(text));
        let cpu = on(Device::Cpu);
        assert!(!sys::processor().is_empty() && has(&cpu, &sys::processor()));
        assert!(!version(CC).is_empty() && has(&cpu, &version(CC)));
        assert!(has(&cpu, frugl_codegen_c::RUNTIME) && has(&cpu, GEMM_FILE.1));
        assert!(has(&on(Device::CudaEmulated), frugl_codegen_cuda::HOST));
    }

    /// A cache folder that cannot be written keeps no times, and the run
    /// still has one.
    #[test]
    fn a_run_has_a_time_without_a_cache_folder() {
        let dir = frugl_codegen_c::new_temp_dir("no-cache").unwrap();
        std::fs::write(dir.join("file"), "").unwrap();
        let opts = options(&dir.join("file"));
        let time = tiny(2).predict(&opts, Device::Cpu, &RUN).unwrap();
        assert!(time.step > 0.0 && time.saving > 0.0, "{time:?}");
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// A LoRA saves what it trains, also in a plan without its data.
    #[test]
    fn a_lora_does_not_save_its_frozen_weights() {
        let src = include_str!("../../../../examples/lora/lora.frugl");
        let m = frugl_front::compile(src).unwrap();
        let t = Trainer::for_plan(&m, crate::Weights::of(&m)).unwrap();
        let (all, own) = (t.saved(false), t.saved(true));
        assert!(all > 100_000_000 && own < all / 50, "{all} {own}");
    }

    /// Without room for the arena nothing is measured, and times that are
    /// there still count.
    #[test]
    fn a_plan_larger_than_the_free_memory_is_not_measured() {
        let dir = frugl_codegen_c::new_temp_dir("room").unwrap();
        let (t, opts) = (tiny(2), options(&dir));
        let mut clock = Clock::new(&t, &opts, Device::Cpu).unwrap();
        let s = t.schedule(Device::Cpu, None).unwrap();
        let models = [s.train_models()[0]];
        let bytes = frugl_codegen_c::arena_bytes(models[0].1, models[0].2);
        clock.free = [Some(bytes), None];
        let e = clock.times(&models).unwrap_err();
        assert!(
            e.starts_with("timing it takes 1.22 MiB of memory and "),
            "{e}"
        );
        assert!(!dir.join(TIMES).exists());
        clock.free = [Some(2 * bytes), None];
        let times = clock.times(&models).unwrap();
        clock.free = [Some(bytes), None];
        assert_eq!(clock.times(&models), Ok(times));
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// The first round that fails is the last.
    #[test]
    fn a_failed_round_is_not_tried_again() {
        let mut calls = 0;
        let failed = rounds(|| {
            calls += 1;
            Err("no room".into())
        });
        assert_eq!((failed, calls), (Err("no room".into()), 1));
    }

    /// A program with steps for short rows and one long line in 41.
    fn questions() -> Trainer {
        let src = include_str!("../../../../examples/questions/questions.frugl");
        let m = frugl_front::compile(src).unwrap();
        let line = |n: usize| format!("{} > yes\n", "ab ".repeat(n));
        let text = [line(2).repeat(40), line(12)].concat().repeat(8);
        let mut t = Trainer::from_texts(&m, &[&text]).unwrap();
        let fit = t.fit(None).unwrap();
        t.add_short_steps(&m, &fit, 1 << 30).unwrap();
        assert!(!t.short.is_empty());
        t
    }

    /// The batches of short rows take the steps for short rows.
    #[test]
    fn short_rows_count_with_their_share() {
        let shares = questions().shares(&RUN);
        let sum = |own: bool| -> f64 {
            let of = shares.iter().filter(|s| (s.0 == STEP) == own);
            of.map(|s| s.1).sum()
        };
        assert!((sum(true) + sum(false) - 1.0).abs() < 1e-6);
        assert!(sum(false) > 0.8, "{shares:?}");
    }
}
