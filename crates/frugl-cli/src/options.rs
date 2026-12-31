//! The options that several commands take and what they choose.

use crate::hub::{self, Need};
use crate::program::{program_dir, step_weights};
use crate::{file_error, interrupt, kinds, pictures, shell_arg};
use frugl_codegen_c::{CC, GemmLib};
use frugl_front::Module;
use frugl_train::Device;
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// Options shared by `train` and `sample`.
#[derive(Default)]
pub struct Common<'a> {
    pub seed: u64,
    pub data: Option<&'a Path>,
    /// `None` until `--backend` or [`Common::pick_backend`] chooses.
    pub backend: Option<Backend>,
    /// Run the C backend's steps on frugl's own kernels, as there is no `cc`.
    pub own_kernels: bool,
    /// Whether nothing chose the processor and there may be a card to try.
    pub may_try_card: bool,
    pub portable: bool,
    /// `--gemm`, the kernel of the Metal step's GEMMs.
    pub gemm: Option<frugl_train::GemmKernel>,
    threads: Option<u64>,
    pub load: Option<&'a Path>,
    pub prompt: Option<&'a str>,
    pub tokenizer: Option<&'a Path>,
    pub temperature: f64,
    /// `--weights`, how the params that a model only reads are stored:
    /// those of sampling, and the frozen params of training.
    pub weights: Option<frugl_train::Weights>,
    /// `--profile`, whether a training step times its kernels.
    pub profile: bool,
    /// The LoRA of the adapter that [`Common::adapt`] took.
    pub lora: Option<&'a frugl_train::Lora>,
    /// `--image-tokens`, the most tokens of a picture to train on.
    pub image_tokens: usize,
}

/// The base model of the adapter `a` in the folder `path`.
pub fn base_model<'a>(path: &str, a: &'a frugl_train::Adapter) -> Result<&'a str, String> {
    if hub::is_id(&a.base) || Path::new(&a.base).is_dir() {
        return Ok(&a.base);
    }
    Err(format!(
        "{path}/adapter_config.json: \"base_model_name_or_path\" is {:?}, which is no folder on \
         this computer and no model of Hugging Face. Write the folder or the id of the model, \
         such as \"Qwen/Qwen3-8B\"",
        a.base
    ))
}

impl<'a> Common<'a> {
    pub fn new() -> Common<'a> {
        Common {
            temperature: 0.8,
            image_tokens: pictures::TOKENS,
            ..Common::default()
        }
    }

    /// The folder of the model at `path`, an id or a folder, downloaded with
    /// `get` if it is not here. For a folder with an `adapter` that is its
    /// base model, and the options then load the adapter.
    pub fn adapt<T>(
        &mut self,
        path: &'a str,
        adapter: Option<&'a frugl_train::Adapter>,
        get: impl FnOnce(&Self, &str, Need) -> Result<T, String>,
    ) -> Result<T, String> {
        let Some(a) = adapter else {
            return get(self, path, Need::Model);
        };
        if self.load.is_some() {
            return Err(format!(
                "{path} has an adapter, which frugl loads itself. Leave out --load"
            ));
        }
        self.load = Some(&a.file);
        self.lora = Some(&a.lora);
        self.tokenizer = self.tokenizer.or(a.tokenizer.as_deref());
        // The adapter's own tokenizer brings its chat template.
        let need = match self.tokenizer {
            Some(_) => Need::Text,
            None => Need::Model,
        };
        get(self, base_model(path, a)?, need)
    }

    /// The weights that a training step of `m` stores its frozen params in.
    pub fn step_weights(&self, m: &Module) -> frugl_train::Weights {
        step_weights(self.weights, m, self.device())
    }

    /// The weights of the models that sample program `m`: those of
    /// `--weights`, or of the program's `store DTYPE for frozen`, or bf16.
    pub fn sampling_weights(&self, m: &Module) -> frugl_train::Weights {
        self.weights.unwrap_or_else(|| frugl_train::Weights::of(m))
    }

    /// Reads option `a` and its value from `rest`. Returns false if `a` is
    /// not a shared option.
    pub fn parse(
        &mut self,
        a: &str,
        rest: &mut std::slice::Iter<'a, String>,
    ) -> Result<bool, String> {
        match a {
            "--seed" => self.seed = num("--seed", rest.next())?,
            "--data" => self.data = Some(Path::new(rest.next().ok_or("--data needs a file")?)),
            "--load" => self.load = Some(Path::new(rest.next().ok_or("--load needs a file")?)),
            "--prompt" => self.prompt = Some(rest.next().ok_or("--prompt needs text")?),
            "--tokenizer" => {
                self.tokenizer = Some(Path::new(rest.next().ok_or("--tokenizer needs a file")?))
            }
            "--temperature" => {
                let v = rest.next().ok_or("--temperature needs a value")?;
                self.temperature = v
                    .parse()
                    .ok()
                    .filter(|t: &f64| *t >= 0.0 && t.is_finite())
                    .ok_or_else(|| format!("bad --temperature `{v}`"))?;
            }
            "--backend" => {
                self.backend = match rest.next().map(String::as_str) {
                    Some("interp") => Some(Backend::Interp),
                    Some("c") => Some(Backend::C),
                    Some("metal") => Some(Backend::Metal),
                    Some("cuda") => Some(Backend::Cuda),
                    Some("vulkan") => Some(Backend::Vulkan),
                    _ => return Err("--backend needs interp, c, metal, cuda or vulkan".into()),
                }
            }
            "--portable-gemm" => self.portable = true,
            "--gemm" => {
                self.gemm = match rest.next().map(String::as_str) {
                    Some("tiled") => Some(frugl_train::GemmKernel::Tiled),
                    Some("mps") => Some(frugl_train::GemmKernel::Mps),
                    _ => return Err("--gemm needs tiled or mps".into()),
                }
            }
            "--threads" => match num("--threads", rest.next())? {
                0 => return Err("--threads needs at least 1".into()),
                n => {
                    self.threads = Some(n);
                    // The C and frugl's own kernels read FRUGL_THREADS when
                    // they start their threads.
                    // SAFETY: no other thread is running yet. A command reads
                    // its options first and starts its threads after them.
                    unsafe { std::env::set_var("FRUGL_THREADS", n.to_string()) };
                }
            },
            "--weights" => self.weights = Some(parse_weights(rest.next())?),
            _ => return Ok(false),
        }
        Ok(true)
    }

    /// Chooses the GPU of a Mac or the NVIDIA card that this computer has, if
    /// no option asks for another backend.
    pub fn pick_gpu(&mut self) {
        if self.backend.is_some() || self.threads.is_some() || self.portable {
            return;
        }
        self.backend = match (frugl_train::check_metal(), frugl_train::check_cuda()) {
            (Ok(()), _) => Some(Backend::Metal),
            (_, Ok(())) => Some(Backend::Cuda),
            _ => None,
        };
    }

    /// Chooses the C backend if `--backend` did not, unless `interp` asks
    /// for the interpreter. Without `cc` the steps of the C backend run on
    /// frugl's own kernels, which a note says.
    pub fn pick_backend(&mut self, interp: bool) {
        let usual = if interp { Backend::Interp } else { Backend::C };
        let asked = self.backend.is_some() || self.threads.is_some() || self.portable;
        let backend = *self.backend.get_or_insert(usual);
        self.own_kernels = backend == Backend::C && !have_cc();
        if self.own_kernels {
            interrupt::tell(&format!(
                "note: no C compiler (`{CC}`) found, so frugl uses its own kernels. {}",
                frugl_train::CC_HINT
            ));
        }
        self.may_try_card = backend == Backend::C && !asked && may_have_card();
    }

    /// Checks that the options fit the backend and that this machine runs
    /// it.
    pub fn check_backend(&self) -> Result<(), String> {
        if self.portable
            && matches!(
                self.backend,
                Some(Backend::Interp | Backend::Cuda | Backend::Vulkan)
            )
        {
            return Err("--portable-gemm needs --backend c or metal".into());
        }
        if self.gemm.is_some() {
            if self.backend != Some(Backend::Metal) {
                return Err("--gemm needs --backend metal".into());
            }
            if self.portable {
                return Err("--gemm and --portable-gemm both pick the GPU's GEMM, use one".into());
            }
        }
        match self.backend {
            Some(Backend::Metal) => {
                frugl_train::check_metal().map_err(|e| format!("--backend metal: {e}"))?
            }
            Some(Backend::Cuda) => {
                frugl_train::check_cuda().map_err(|e| format!("--backend cuda: {e}"))?
            }
            Some(Backend::Vulkan) => {
                frugl_train::check_vulkan().map_err(|e| format!("--backend vulkan: {e}"))?;
            }
            _ => {}
        }
        if self.threads.is_some() && self.backend != Some(Backend::C) {
            return Err("--threads needs --backend c".into());
        }
        Ok(())
    }

    /// The trainer of program `m`, read from `src` at `path`. Unless `train`
    /// is set, it is for sampling or export, and token files may be missing.
    pub fn trainer(
        &self,
        path: &str,
        src: &str,
        m: &Module,
        train: bool,
    ) -> Result<frugl_train::Trainer, String> {
        self.check_backend()?;
        // Without --load, training starts from the checkpoint of
        // `model M from FILE`.
        check_files(path, src, m, self.data, self.load.is_none(), train)?;
        let dir = program_dir(path);
        // Sampling from `lines` fails for a model that reads tokens too.
        if train || m.train.as_ref().is_some_and(|t| t.answer_after.is_some()) {
            kinds::check(m, dir, self.data, self.tokenizer, self.load.is_some())?;
        }
        let mut t = match train {
            true => {
                let weights = step_weights(self.weights, m, self.device());
                frugl_train::Trainer::with_weights(m, dir, self.data, weights)?
            }
            false => frugl_train::Trainer::for_model(m, dir, self.data)?,
        };
        if let Some(p) = self.tokenizer {
            let tk = frugl_train::Tokenizer::read(p)?;
            if let Some(kind) = tk.unknown_post_processor()
                && self.prompt.is_some_and(|p| !p.is_empty())
            {
                interrupt::tell(&format!(
                    "note: frugl does not apply the tokenizer's post-processor `{kind}`, \
                     so the prompt starts after {:?} and transformers may give other tokens",
                    tk.decode(&[tk.start])
                ));
            }
            let template = t
                .has_chats()
                .then(|| frugl_train::Template::find(p, &tk))
                .transpose()
                .map_err(|e| match t.grpo.is_some() {
                    // A `reward` clause makes the .jsonl files prompts, and it
                    // is that clause, not a conversation, that needs the
                    // template to turn them into tokens.
                    true => format!(
                        "the `reward` clause trains with GRPO, whose prompts need a chat \
                         template to become tokens: {e}"
                    ),
                    false => {
                        format!("the data holds conversations, which need a chat template: {e}")
                    }
                })?;
            t.set_tokenizer(tk)?;
            if let Some(template) = template {
                self.see_pictures(&mut t, m, dir)?;
                t.set_template(&template)?;
            }
        } else if train && t.has_chats() {
            return Err(match t.grpo.is_some() {
                // The program has a `reward` clause, so its .jsonl files hold
                // prompts and not conversations. Saying "conversations" here
                // sends the reader looking for data they do not have.
                true => "the `reward` clause trains with GRPO, which needs a tokenizer to write \
                         its prompts and to read the replies it draws: pass --tokenizer with the \
                         tokenizer.json of an instruct model"
                    .into(),
                false => {
                    let need = "the data holds conversations: pass --tokenizer with the \
                                tokenizer.json of an instruct model, whose chat template turns \
                                them into tokens";
                    // `frugl new` puts the one of the model there.
                    let here = dir.join("tokenizer.json");
                    match here.is_file() {
                        true => format!(
                            "{need}. Such as:\n  --tokenizer {}",
                            crate::shell_arg(&here.display().to_string())
                        ),
                        false => need.into(),
                    }
                }
            });
        }
        Ok(t)
    }

    /// Reads the pictures of the conversations of `t` with the part of the
    /// model in `dir` that program `m` starts from.
    fn see_pictures(
        &self,
        t: &mut frugl_train::Trainer,
        m: &Module,
        dir: &Path,
    ) -> Result<(), String> {
        let (mut smaller, mut n) = (0, 0);
        let mut look = self.look(m, dir);
        t.see_pictures(|file| {
            let (picture, shrunk) = look(file)?;
            smaller += usize::from(shrunk);
            n += 1;
            if n % 100 == 0 {
                eprintln!("read {n} pictures");
            }
            Ok(picture)
        })?;
        if smaller > 0 {
            interrupt::tell(&format!(
                "note: {smaller} of {n} pictures were made smaller to take at most {most} tokens. \
                 --image-tokens N above {most} keeps more of them",
                most = self.image_tokens
            ));
        }
        Ok(())
    }

    /// Reads picture files with the part of the model in `dir` that program `m`
    /// starts from, which it makes for the first one. Also gives whether the
    /// picture was made smaller than the model could read it.
    pub fn look<'b>(
        &'b self,
        m: &'b Module,
        dir: &'b Path,
    ) -> impl FnMut(&Path) -> Result<(Arc<frugl_train::Picture>, bool), String> + 'b {
        let mut eyes = None;
        move |file| {
            let eyes = match &mut eyes {
                Some(eyes) => eyes,
                none => {
                    eprintln!("reading the pictures...");
                    none.insert(self.eyes(m, dir, self.image_tokens)?)
                }
            };
            let (picture, note) = eyes.fit(pictures::read(file)?)?;
            Ok((eyes.see(&picture)?, note.is_some()))
        }
    }

    /// The part of the model in `dir` that program `m` starts from which reads
    /// pictures, each as at most `most` tokens.
    pub fn eyes(&self, m: &Module, dir: &Path, most: usize) -> Result<pictures::Eyes, String> {
        // It would keep every value of the vision model in memory.
        if self.backend == Some(Backend::Interp) {
            return Err(
                "the interpreter reads no pictures. Use --backend c, metal or cuda".to_string(),
            );
        }
        let start = m.train.as_ref().and_then(|t| t.checkpoint.as_ref());
        let weights = dir.join(start.ok_or(
            "the program starts from no model that reads pictures. Write it with \
             `frugl new MODEL --chat --images`",
        )?);
        let config = weights.with_file_name("config.json");
        let bytes = std::fs::read(&config).map_err(|e| {
            let e = file_error(&config, &e);
            format!("{e}. It says how the model reads pictures, so put that of the model there")
        })?;
        let vision = frugl_train::Vision::new(&bytes);
        Ok(pictures::Eyes {
            vision: vision.map_err(|e| format!("{}: {e}", config.display()))?,
            weights,
            most,
            opts: self.c_options(),
            device: Some(self.device()),
        })
    }

    /// The file of `--load`, which `cmd` needs.
    pub fn loaded(&self, cmd: &str) -> Result<&'a Path, String> {
        self.load.ok_or_else(|| {
            format!("{cmd} needs --load FILE, the file that `frugl train` wrote with --save")
        })
    }

    pub fn c_options(&self) -> frugl_train::COptions {
        frugl_train::COptions {
            own_kernels: self.own_kernels,
            portable_gemm: self.portable,
            gpu_gemm: self.gemm.unwrap_or_default(),
            cache: frugl_train::default_cache(),
            profile: self.profile,
        }
    }

    /// Generates the step of `t` for the C, Metal or CUDA backend and compiles
    /// it, or loads it from the cache. Compiling takes seconds, so this
    /// says so first. GRPO draws `rows` replies at once in the step's arena.
    pub fn build(
        &self,
        t: &frugl_train::Trainer,
        rows: Option<frugl_train::Replies>,
    ) -> Result<frugl_train::Compiled, String> {
        let opts = self.c_options();
        match rows {
            Some(rows) => t.build_with_rows(&opts, self.device(), rows, || self.compiling(&opts)),
            None => t.build_native(&opts, self.device(), || self.compiling(&opts)),
        }
    }

    /// As [`Common::build`], but only the models that sample, on their
    /// own.
    pub fn build_sampler(
        &self,
        t: &frugl_train::Trainer,
        weights: frugl_train::Weights,
    ) -> Result<frugl_train::Sampler, String> {
        let opts = self.c_options();
        let sampler = t.build_sampler(&opts, self.device(), weights, || self.compiling(&opts))?;
        self.say_no_blas(sampler.device, &sampler.gemm);
        Ok(sampler)
    }

    /// Whether a model on `device` with the GEMM `gemm` would be faster with
    /// a CBLAS library, which frugl looked for and did not find.
    pub fn misses_blas(&self, device: Device, gemm: &GemmLib) -> bool {
        let asked = || std::env::var(frugl_codegen_c::BLAS_VAR).unwrap_or_default();
        !matches!(device, Device::Cuda | Device::Vulkan)
            && *gemm == GemmLib::Portable
            && !self.portable
            && !(self.own_kernels && cfg!(windows))
            && !cfg!(target_os = "macos")
            && ["", "auto"].contains(&asked().as_str())
    }

    /// Says once how to get faster answers from such a model. The factor is
    /// from Qwen3-0.6B, which sorted an abstract with a short answer.
    pub fn say_no_blas(&self, device: Device, gemm: &GemmLib) {
        static SAID: std::sync::Once = std::sync::Once::new();
        if cfg!(target_os = "linux") && self.misses_blas(device, gemm) {
            SAID.call_once(|| {
                interrupt::tell(
                    "note: no OpenBLAS found. With it Qwen3-0.6B read a text and answered 7 times \
                     faster on 4 cores. On Debian and Ubuntu: sudo apt install libopenblas-dev",
                );
            });
        }
    }

    /// Says that a step is being compiled, which takes seconds.
    pub fn compiling(&self, opts: &frugl_train::COptions) {
        let device = self.device();
        if device == Device::Vulkan {
            let card = frugl_train::check_vulkan().ok();
            static SAID: std::sync::Once = std::sync::Once::new();
            if card.is_some_and(|c| c.processor) {
                SAID.call_once(|| {
                    interrupt::tell(
                        "note: Vulkan finds no graphics card and runs on the processor",
                    );
                });
            }
            let name = card.map_or("the graphics card", |c| &c.name);
            return interrupt::tell(&format!("the driver of {name} compiles the step..."));
        }
        let cc = match device {
            Device::Cuda => frugl_train::cuda_compiler(),
            _ => CC,
        };
        let kept = match &opts.cache {
            Some(dir) => format!(" (cached in {})", home_relative(dir)),
            None => String::new(),
        };
        interrupt::tell(&format!(
            "compiling the {} step with {cc}{kept}...",
            step_name(device)
        ));
    }

    /// Where the kernels of a compiled step run.
    pub fn device(&self) -> Device {
        match self.backend {
            Some(Backend::Metal) => Device::Metal,
            Some(Backend::Cuda) => Device::Cuda,
            Some(Backend::Vulkan) => Device::Vulkan,
            _ => Device::Cpu,
        }
    }

    /// The sampling settings, with the start of the training text as the
    /// default prompt.
    pub fn sampling(&self, t: &frugl_train::Trainer, tokens: usize) -> frugl_train::Sampling {
        frugl_train::Sampling {
            prompt: (self.prompt).map_or_else(|| t.first_prompt(), str::to_string),
            tokens,
            temperature: self.temperature,
            seed: self.seed,
        }
    }
}

/// Where `train` runs the step and `sample` the forward model.
#[derive(Copy, Clone, PartialEq, Debug)]
pub enum Backend {
    Interp,
    C,
    Metal,
    Cuda,
    Vulkan,
}

/// What the messages call a step compiled for `device`.
pub fn step_name(device: Device) -> &'static str {
    match device {
        Device::Cpu => "C",
        Device::Metal => "Metal",
        Device::Vulkan => "Vulkan",
        Device::Cuda | Device::CudaEmulated => "CUDA",
    }
}

/// `path` with the home directory written as `~`.
fn home_relative(path: &Path) -> String {
    let home = std::env::var_os(frugl_train::HOME).filter(|h| !h.is_empty());
    match home.and_then(|h| path.strip_prefix(h).ok().map(Path::to_path_buf)) {
        Some(rest) => Path::new("~").join(rest).display().to_string(),
        None => path.display().to_string(),
    }
}

/// Fails if `out`, a file to write, is one that the program `path` reads its
/// data from, or `data`, which replaces the first.
pub fn keep_data(path: &str, m: &Module, data: Option<&Path>, out: &Path) -> Result<(), String> {
    let files = m.train.iter().flat_map(|t| t.data.iter().enumerate());
    for (k, (_, file)) in files {
        let read = frugl_train::data_path(program_dir(path), data, k, file);
        if frugl_train::same_file(&read, out) {
            return Err(format!(
                "{} holds the data of the program, so save to another file",
                out.display()
            ));
        }
    }
    Ok(())
}

/// Fails if any file that program `m`, read from `src` at `path`, needs
/// does not exist, and names them all: the data files, with `data` in
/// place of the first, and with `from` the checkpoint its model starts
/// from. Without `tokens`, missing token files are fine. Each file the
/// program names is shown in its source.
pub fn check_files(
    path: &str,
    src: &str,
    m: &Module,
    data: Option<&Path>,
    from: bool,
    tokens: bool,
) -> Result<(), String> {
    let dir = program_dir(path);
    let mut missing = frugl_train::missing_files(m, dir, data, from);
    if !tokens {
        let columns = m.train.as_ref().is_some_and(|t| !t.columns.is_empty());
        missing.retain(|f| {
            f.source.is_none()
                || !columns
                    && f.path
                        .extension()
                        .is_none_or(|e| e != "bin" && e != "jsonl")
        });
    }
    if missing.is_empty() {
        return Ok(());
    }
    let given = |f: &frugl_train::Missing| data.is_some() && f.source == Some(0);
    let train = frugl_front::parse(src).ok().and_then(|p| {
        p.items.into_iter().find_map(|i| match i {
            frugl_front::Item::Train(t) => Some(t),
            _ => None,
        })
    });
    // The `tokens(...)` of a data source, or the `model ... from` clause.
    let span = |f: &frugl_train::Missing| {
        let clauses = &train.as_ref()?.clauses;
        clauses.iter().find_map(|c| match (&c.kind, f.source) {
            (frugl_front::ClauseKind::Data(sources), Some(k)) => {
                let name = &m.train.as_ref()?.data[k].0;
                sources
                    .iter()
                    .find(|(n, _)| n.name == *name)
                    .map(|(_, e)| e.span)
            }
            (frugl_front::ClauseKind::Model { from: Some(_), .. }, None) => Some(c.span),
            _ => None,
        })
    };
    let mut shown: Vec<_> = missing
        .iter()
        .map(|f| (span(f).filter(|_| !given(f)), f))
        .collect();
    shown.sort_by_key(|(sp, _)| sp.map_or(u32::MAX, |sp| sp.lo));
    let message = |f: &frugl_train::Missing| {
        let what = match f.source {
            Some(_) => "the data file",
            None => "the checkpoint",
        };
        format!("cannot find {what} {}", f.path.display())
    };
    if let [(None, f)] = shown[..] {
        return Err(message(f));
    }
    for (sp, f) in &shown {
        match sp {
            Some(sp) => eprint!(
                "{}",
                frugl_front::Diagnostic::new(*sp, message(f)).render(path, src)
            ),
            None => eprintln!("error: {}", message(f)),
        }
    }
    let ours: Vec<_> = missing.iter().filter(|f| !given(f)).collect();
    let n = missing.len();
    let count = if n == 1 {
        "1 file is missing".to_string()
    } else {
        format!("{n} files are missing")
    };
    Err(match frugl_train::missing_hint(m, dir, &ours) {
        Some(hint) => format!("{count}. {hint}"),
        None => count,
    })
}

/// Whether this is a Windows computer with the Vulkan loader that comes with
/// the driver of a graphics card. frugl uses the card only if `--backend vulkan`
/// asks for it. This opens no driver, since one that nobody has tried must not
/// stop a run that works without it.
pub fn may_have_card() -> bool {
    let system = std::env::var_os("SystemRoot").filter(|_| cfg!(windows));
    system.is_some_and(|s| Path::new(&s).join("System32/vulkan-1.dll").exists())
}

fn have_cc() -> bool {
    std::process::Command::new(CC)
        .arg("--version")
        .output()
        .is_ok_and(|o| o.status.success())
}

pub fn num(name: &str, v: Option<&String>) -> Result<u64, String> {
    let v = v.ok_or_else(|| format!("{name} needs a value"))?;
    v.parse().map_err(|_| format!("bad {name} `{v}`"))
}

/// As [`num`] for an option that takes no 0.
pub fn positive(name: &str, v: Option<&String>) -> Result<u64, String> {
    match num(name, v)? {
        0 => Err(format!("{name} must be a positive integer")),
        n => Ok(n),
    }
}

/// The tokens that `--image-tokens` gives.
pub fn parse_image_tokens(v: Option<&String>) -> Result<usize, String> {
    match positive("--image-tokens", v)? as usize {
        n if n <= frugl_train::Vision::MOST_TOKENS => Ok(n),
        _ => Err(format!(
            "--image-tokens is at most {}",
            frugl_train::Vision::MOST_TOKENS
        )),
    }
}

/// The weights that `--weights` names.
pub fn parse_weights(v: Option<&String>) -> Result<frugl_train::Weights, String> {
    v.and_then(|v| frugl_train::Weights::parse(v))
        .ok_or_else(|| "--weights needs bf16, f16, f32, q8 or q4".into())
}

/// The value `v` of option `name`, a whole number above 0.
pub fn count(name: &str, v: Option<&String>) -> Result<usize, String> {
    let v = v.ok_or_else(|| format!("{name} needs a number"))?;
    v.parse()
        .ok()
        .filter(|&n| n > 0)
        .ok_or_else(|| format!("bad {name} `{v}`: expected a whole number above 0"))
}

/// The value of `--host-memory`, for a run on `devices` GPUs with `device`. On a
/// CPU it is the `budget` too.
pub fn host_memory(
    size: Option<u64>,
    device: Device,
    devices: usize,
    budget: &mut Option<Option<u64>>,
) -> Result<Option<u64>, String> {
    match size {
        Some(_) if !matches!(device, Device::Cpu | Device::Cuda) => Err(HOST_MEMORY_NEEDS.into()),
        Some(_) if devices > 1 => {
            Err("--host-memory is for a run on one device, leave out --devices".into())
        }
        Some(_) if device == Device::Cpu && budget.is_some() => Err(
            "with --backend c, --host-memory is the budget of the whole run, leave out --budget"
                .into(),
        ),
        Some(_) if device == Device::Cpu => {
            *budget = Some(size);
            Ok(size)
        }
        size => Ok(size),
    }
}

/// Why a run with `--host-memory` cannot start on Windows, where no file can hold
/// a part of the memory of a run: its step reads `disk` bytes of weights from the
/// disk, or the files of the model `later` are not all here.
pub fn check_windows(disk: u64, later: Option<&str>) -> Result<(), String> {
    match later {
        _ if disk > 0 => Err(format!(
            "this step reads {} of frozen weights from the disk, which frugl does only on Linux \
             and macOS. Give a larger --host-memory",
            frugl_plan::fmt_bytes(disk)
        )),
        Some(id) => Err(format!(
            "on Windows frugl trains only from files that are here. Get those of the model with \
             `frugl download {id}` first"
        )),
        None => Ok(()),
    }
}

/// What `--host-memory` leaves out of a run in which no weights wait, if it is
/// given: they are in the computer's memory while they load.
pub fn passes_through(most: Option<u64>, fit: &frugl_plan::Fit) -> Option<String> {
    let loads = fit.loaded_bytes();
    (most.is_some_and(|most| loads > most) && fit.hosted.is_none()).then(|| {
        format!(
            "--host-memory is for weights that wait and all of these fit on the GPU. Loading them \
             takes {} of the computer's memory",
            frugl_plan::fmt_bytes(loads)
        )
    })
}

/// The size after `--host-memory`.
pub fn parse_host_memory(name: &str, v: Option<&String>) -> Result<u64, String> {
    parse_budget(name, v)?.ok_or_else(|| format!("{name} needs a size such as 12GiB"))
}

/// Reads the value of option `name`: a size such as `1.5GiB`, `800 MiB` or `2GB`,
/// a byte count such as `594304` or `none`.
pub fn parse_budget(name: &str, v: Option<&String>) -> Result<Option<u64>, String> {
    let v = v.ok_or_else(|| format!("{name} needs a size such as 1.5GiB, a byte count or none"))?;
    let budget = frugl_front::parse_budget(v).map_err(|e| format!("bad {name} `{v}`: {e}"))?;
    // No step fits in so few bytes. The unit is missing.
    if budget.is_some_and(|b| b < 1024) && v.bytes().all(|b| b.is_ascii_digit()) {
        return Err(format!(
            "bad {name} `{v}`: that is {v} bytes, write `{v}GiB`"
        ));
    }
    Ok(budget)
}

pub const HOST_MEMORY_NEEDS: &str =
    "--host-memory reads frozen weights from the disk, which needs --backend c or --backend cuda";

pub const MATMUL_NEEDS_CUDA: &str = "--matmul needs --backend cuda";

/// Whether `--matmul` asks for f16.
pub fn parse_matmul(v: Option<&String>) -> Result<bool, String> {
    match v.map(String::as_str) {
        Some("f32") => Ok(false),
        Some("f16") => Ok(true),
        _ => Err("--matmul needs f32 or f16".into()),
    }
}

/// Fails if `out`, the file that `option` names, is a folder or one of the
/// files that a command with the options `o` reads for the program `m` at
/// `program`, or of `more`. Those are the program, its data, its model and
/// the tokenizer with the files of a model that are next to them.
pub fn check_output(
    option: &str,
    out: &Path,
    (program, m): (&str, &Module),
    o: &Common,
    more: &[&Path],
) -> Result<(), String> {
    let shown = out.display();
    if out.as_os_str().is_empty() {
        return Err(format!(
            "{option} needs the name of a file and got an empty one"
        ));
    }
    if out.is_dir() || shown.to_string().ends_with(std::path::is_separator) {
        return Err(format!(
            "{option} {shown} is a folder. Name a file in it, such as {option} {}",
            shell_arg(&out.join("NAME").display().to_string())
        ));
    }
    keep_data(program, m, o.data, out)?;
    let mut inputs: Vec<PathBuf> = vec![program.into()];
    let model = m.train.as_ref().and_then(|t| t.checkpoint.as_ref());
    let model = model.map(|c| program_dir(program).join(c));
    for file in model.as_deref().into_iter().chain(o.tokenizer) {
        let beside = crate::dir_of(file);
        inputs.extend(crate::export::MODEL_META.map(|name| beside.join(name)));
    }
    inputs.extend(o.tokenizer.map(Path::to_path_buf));
    // The commands of `reward` and `agent` name their scripts, such as
    // "python3 reward.py".
    let grpo = m.train.as_ref().and_then(|t| t.grpo.as_ref());
    let commands = grpo.iter().flat_map(|g| g.agent.iter().chain([&g.reward]));
    for word in commands.flat_map(|c| c.split_whitespace()) {
        inputs.push(program_dir(program).join(word.trim_matches(['"', '\''])));
    }
    for file in model.as_deref().into_iter().chain(more.iter().copied()) {
        // An index names the files that hold the weights.
        if file.extension().is_some_and(|e| e == "json") {
            let index = std::fs::read(file).unwrap_or_default();
            let parts = frugl_train::safetensors::index_files(&index).unwrap_or_default();
            inputs.extend(parts.iter().map(|name| crate::dir_of(file).join(name)));
        }
        inputs.push(file.to_path_buf());
    }
    if inputs.iter().any(|i| frugl_train::same_file(i, out)) {
        return Err(format!(
            "{option} {shown} would replace a file that this command reads, so name another file"
        ));
    }
    Ok(())
}

/// Fails if no file can be written at `path`, which is then left as it was.
/// A pipe, a device or a link to a missing file is not opened.
pub fn check_writable(path: &Path) -> Result<(), String> {
    let there = path.symlink_metadata().is_ok();
    if there && !path.is_file() {
        return Ok(());
    }
    let open = std::fs::File::options()
        .append(true)
        .create(true)
        .open(path);
    open.map_err(|e| {
        let e = file_error(path, &e);
        format!("{e}. Name a file in a folder that is there and that you can write to")
    })?;
    if !there {
        let _ = std::fs::remove_file(path);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A download does not help a step that reads from the disk, so that comes
    /// first.
    #[test]
    fn windows_says_what_it_needs_before_a_run() {
        assert_eq!(check_windows(0, None), Ok(()));
        let e = check_windows(0, Some("o/m")).unwrap_err();
        assert!(e.contains("`frugl download o/m` first"), "{e}");
        for later in [None, Some("o/m")] {
            let e = check_windows(3 << 30, later).unwrap_err();
            assert!(e.contains("reads 3.00 GiB of frozen weights"), "{e}");
            assert!(e.contains("Give a larger --host-memory"), "{e}");
        }
    }
}
