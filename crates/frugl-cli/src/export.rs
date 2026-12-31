//! `frugl export`: a trained model as a file that other programs read.

mod check;
mod llama;
pub mod ollama;

use crate::chat::CHAT_TEMPERATURE;
use crate::help::unknown_option;
use crate::hub;
use crate::options::{Common, check_output, keep_data, parse_weights};
use crate::program::program_dir;
use crate::{dir_of, file_error, list, shell_arg};
use frugl_front::Module;
use frugl_train::names::{CONFIG, model_file, name_of};
use frugl_train::{Saved, Trainer, Weights, same_file};
use std::path::{Path, PathBuf};

pub fn export(path: &str, src: &str, m: &Module, args: &[String]) -> Result<(), String> {
    let mut o = Common::new();
    let (mut out, mut hf, mut merge, mut gguf) = (None, false, false, false);
    let (mut ollama, mut copy) = (false, None);
    let (mut weights, mut modelfile, mut system) = (None, None, None);
    let (mut check, mut torch, mut base) = (None, None, None);
    let mut rest = args.iter();
    while let Some(a) = rest.next() {
        match a.as_str() {
            "--load" | "--data" => {
                o.parse(a, &mut rest)?;
            }
            "-o" => out = Some(Path::new(rest.next().ok_or("-o needs a file")?)),
            "--hf-gpt2" => hf = true,
            "--state" => copy = Some(rest.next().ok_or("--state needs a name")?.as_str()),
            "--merge-lora" => merge = true,
            "--ollama" => ollama = true,
            "--modelfile" => {
                modelfile = Some(PathBuf::from(
                    rest.next().ok_or("--modelfile needs a file")?,
                ))
            }
            "--system" => system = Some(rest.next().ok_or("--system needs text")?.as_str()),
            "--weights" => weights = Some(parse_weights(rest.next())?),
            "--gguf" => gguf = true,
            "--base" => base = Some(Path::new(rest.next().ok_or("--base needs a GGUF file")?)),
            "--torch" => torch = Some(Path::new(rest.next().ok_or("--torch needs a folder")?)),
            "--check" => {
                let file = rest.as_slice().first().filter(|f| !f.starts_with('-'));
                check = Some(file.map(Path::new));
                if file.is_some() {
                    rest.next();
                }
            }
            _ => return Err(unknown_option("export", a)),
        }
    }
    let load = o.loaded("export")?;
    crate::interrupt::leave_no_half();
    if let Some(dir) = torch {
        let named = modelfile.is_some() || system.is_some() || check.is_some() || base.is_some();
        if out.is_some() || hf || merge || gguf || ollama || weights.is_some() || named {
            return Err("--torch DIR goes with --load and --data and no other option".into());
        }
        keep_files(path, m, o.data, &dir.join("model.safetensors"))?;
        let t = o.trainer(path, src, m, false)?;
        return write_torch(path, src, &t, &t.load_from(load)?, dir);
    }
    if copy.is_some() && (merge || gguf || ollama || torch.is_some()) {
        return Err(
            "--state writes a safetensors file, so leave out the other formats. Load that file \
             with --load to write them"
                .into(),
        );
    }
    let out = out.ok_or("export needs -o FILE, or --torch DIR for PyTorch")?;
    // The file that the user names can be a link.
    let named = modelfile.is_some();
    if ollama {
        if hf {
            return Err("--ollama does not go with --hf-gpt2".into());
        }
        if is_stream(out) {
            return Err(format!(
                "--ollama writes a Modelfile next to the GGUF file, and {} is no file in a \
                 folder. Write -o FILE.gguf",
                out.display()
            ));
        }
        gguf = true;
        // Named after the model, so that two of them fit in a folder.
        modelfile = modelfile.or_else(|| Some(out.with_file_name(stem(out) + ".Modelfile")));
    }
    if hf && merge {
        return Err("--merge-lora does not go with --hf-gpt2".into());
    }
    if hf && gguf {
        return Err("--gguf does not go with --hf-gpt2".into());
    }
    // Of a model with LoRA that is not merged, a GGUF file can hold the LoRA.
    let lora = gguf && !ollama && !merge && source_model(path, m, false).is_none();
    let lora = source_model(path, m, true).filter(|_| lora);
    if lora.is_some() {
        if modelfile.is_some() || check.is_some() || weights.is_some() {
            return Err(
                "--gguf writes only the LoRA here, and --modelfile, --check and --weights go with \
                 the whole model. Add --merge-lora"
                    .into(),
            );
        }
    } else if base.is_some() {
        return Err(
            "--base goes with --gguf for a program with LoRA and without --merge-lora".into(),
        );
    }
    let base = match (lora, base) {
        (Some(_), Some(base)) => Some(base.to_path_buf()),
        // A program that learned on a GGUF file has it next to it.
        (Some(dir), None) => Some(frugl_train::gguf_in(&dir).ok_or(
            "name the GGUF file that will run with this LoRA: --base MODEL.gguf. To write the \
             whole model add --merge-lora",
        )?),
        (None, _) => None,
    };
    // A large model can be in several files.
    let base = base
        .map(|file| frugl_train::gguf_files(&file))
        .transpose()?;
    let weights = match (weights, gguf) {
        (Some(Weights::F32), true) => {
            return Err("a GGUF file needs --weights bf16, f16, q8 or q4".into());
        }
        (Some(w), true) => w,
        (None, true) if ollama => Weights::Q4,
        (None, true) => Weights::F16,
        (Some(_), false) if !merge => {
            return Err("--weights goes with --merge-lora, --gguf or --ollama".into());
        }
        (None | Some(Weights::F32), false) => Weights::F32,
        (Some(Weights::Bf16), false) => Weights::Bf16,
        (Some(_), false) => {
            return Err(
                "--merge-lora needs --weights f32 or bf16, or --gguf for a file with other weights"
                    .into(),
            );
        }
    };
    if modelfile.is_some() && !gguf {
        return Err("--modelfile goes with --gguf".into());
    }
    if system.is_some() && hf {
        return Err(
            "--system does not go with --hf-gpt2, whose files have no chat template".into(),
        );
    }
    if check.is_some() && !gguf {
        return Err("--check goes with --gguf".into());
    }
    if !gguf
        && out
            .extension()
            .is_some_and(|e| e.eq_ignore_ascii_case("gguf"))
    {
        return Err(format!(
            "without --gguf export writes safetensors. Add --gguf or give {} another ending",
            out.display()
        ));
    }
    let files = [("-o", Some(out)), ("--modelfile", modelfile.as_deref())];
    for (option, file) in files {
        let Some(file) = file else { continue };
        // A path such as `new/../model` leads to a file once `new` is there.
        std::fs::create_dir_all(dir_of(file)).map_err(|e| file_error(dir_of(file), &e))?;
        let reads: Vec<&Path> = ([load].into_iter())
            .chain(check.flatten())
            .chain(base.iter().flatten().map(PathBuf::as_path))
            .collect();
        check_output(option, file, (path, m), &o, &reads)?;
    }
    if let Some(m) = &modelfile
        && place(m)? == place(out)?
    {
        return Err("--modelfile and -o name the same file".into());
    }
    let t = o.trainer(path, src, m, false)?;
    // The model of `frugl new` learned with its own system message, which the
    // chat template of each export writes.
    if let Some(file) = crate::serve::job_system(Path::new(path)) {
        check_links(dir_of(&file), ["system.txt"])?;
        std::fs::read_to_string(&file).map_err(|e| file_error(&file, &e))?;
    }
    let mut usual = crate::folder::learned_with(path);
    if let Some(s) = system {
        usual.system = Some(s.to_string());
    }
    let system = usual.system.as_deref();
    let adapter = out.file_name().is_some_and(|f| f == frugl_train::PEFT_FILE);
    if adapter && !hf && !merge && !gguf {
        // PEFT reads a file of this name as an adapter, so it gets what
        // `frugl train --save` writes to it.
        let mut params = t.open_from(load)?;
        let on_base = t.is_on_base(&mut params);
        if on_base {
            params.name_base(base_name(path, m));
        }
        let learned = t.learned(out, Some(&mut params))?;
        let params = params
            .read()
            .map_err(|e| format!("{}: {e}", load.display()))?;
        let step = frugl_train::steps_of(load).unwrap_or(0);
        t.write_learned(&params, &learned, out, step)?;
        println!("wrote {}", out.display());
        println!(
            "wrote {}",
            out.with_file_name(frugl_train::PEFT_CONFIG).display()
        );
        if learned.unnamed {
            let other = (!on_base).then_some(load);
            eprintln!("{}", unnamed_note(path, m, other));
        }
        if let Some(note) = loops_note(path, src, m) {
            eprintln!("{note}");
        }
        // PEFT, vLLM and `frugl chat` take the tokenizer of the adapter's folder.
        let dir = dir_of(out);
        if let Some(model) = source_model(path, m, true).filter(|d| !same_file(d, dir)) {
            check_links(&model, MODEL_META)?;
            let old = MODEL_META.map(|name| std::fs::read(dir.join(name)).ok());
            let mut copied = Vec::new();
            for name in &MODEL_META[2..] {
                let (from, to) = (model.join(name), dir.join(name));
                if from.is_file() {
                    let bytes = std::fs::read(&from).map_err(|e| file_error(&from, &e))?;
                    frugl_train::write_own(&to, &bytes)?;
                    copied.push(*name);
                }
            }
            if !copied.is_empty() {
                println!("copied {} from {}", list(&copied), model.display());
            }
            if frugl_train::write_told(&model, dir, &usual)? {
                println!("{}", with_told(&dir.join("chat_template.jinja"), system));
            }
            // A person may have had files of another model there.
            let other = |(name, old): (&&'static str, &Option<Vec<u8>>)| {
                let new = std::fs::read(dir.join(name)).ok();
                (old.is_some() && *old != new).then_some(*name)
            };
            let other: Vec<&str> = MODEL_META.iter().zip(&old).filter_map(other).collect();
            if !other.is_empty() {
                eprintln!(
                    "note: {} had another {} before, which is replaced",
                    dir.display(),
                    list(&other)
                );
            }
        }
        return Ok(());
    }
    // The text would be part of the file in a pipe.
    let stream = is_stream(out);
    let say = |line: &str| match stream {
        true => eprintln!("{line}"),
        false => println!("{line}"),
    };
    // A file under Hugging Face's names, with only the model's tensors,
    // gets the files of the model it started from, so that the directory
    // loads as that model in transformers, Ollama and `frugl chat`, or a
    // GGUF file holds them.
    let model = source_model(path, m, merge).filter(|_| !hf);
    if let Some(base) = base {
        let mut params = t.open_from(load)?;
        if !t.is_on_base(&mut params) {
            eprintln!(
                "note: {} was not trained on the weights that the program starts from. The LoRA \
                 needs the model that it was trained on",
                load.display()
            );
        }
        let base = &base[0];
        t.write_gguf_adapter(&mut params, base, out)?;
        say(&format!("wrote {}", out.display()));
        let arg = |file: &Path| shell_arg(&file.display().to_string());
        // The file of a LoRA has no place for a chat template.
        let template = out.with_file_name(stem(out) + ".jinja");
        let from = source_model(path, m, true).filter(|_| !stream);
        let text = match &from {
            Some(model) => frugl_train::told_of(model, &usual)?,
            None => None,
        };
        let mut more = String::new();
        if let Some(text) = text {
            frugl_train::write_own(&template, text.as_bytes())?;
            say(&with_told(&template, system));
            more = format!(" --jinja --chat-template-file {}", arg(&template));
        }
        say(&format!(
            "run it: llama-server -m {} --lora {}{more}",
            arg(base),
            arg(out)
        ));
        return Ok(());
    }
    if gguf {
        let model = model.ok_or_else(|| {
            let option = if ollama { "--ollama" } else { "--gguf" };
            let nothing = m.train.as_ref().is_some_and(|t| t.checkpoint.is_none());
            let folder = match nothing {
                true => {
                    ". The model of `frugl new --job tiny` has no such names. To give it to \
                         someone send its whole folder"
                }
                false => "",
            };
            format!(
                "{option} writes the model of `model ... from FILE`, so the file needs only its \
                 tensors: the params must all be named with `from`, or LoRA ones merged with \
                 --merge-lora{folder}"
            )
        })?;
        // The file for Ollama holds what they say.
        check_links(&model, model_meta(&model))?;
        let modelfile = modelfile.as_deref().map(|path| {
            // Ollama looks for it from the folder of the Modelfile. `./`
            // works on every system, so the Modelfile can move with the
            // file. `canonicalize` would add a prefix on Windows that Ollama
            // does not read.
            let file = Path::new(out.file_name().ok_or("-o needs a file")?);
            let name = match dir_of(path) == dir_of(out) {
                true => format!("./{}", file.display()),
                false => (std::path::absolute(dir_of(out)).map_err(|e| file_error(out, &e))?)
                    .join(file)
                    .display()
                    .to_string(),
            };
            let text = frugl_train::modelfile(&model, &name, system, CHAT_TEMPERATURE)?;
            Ok::<_, String>((path, text))
        });
        let modelfile = modelfile.transpose()?;
        let check = check.map(|file| check::Check::new(file, &model, &t));
        let check = check.transpose()?;
        let bits = match weights {
            Weights::Q8 => Some("8"),
            Weights::Q4 => Some("4 and 5"),
            _ => None,
        };
        if let Some(bits) = bits {
            eprintln!(
                "rounding the model to {bits} bits a value for {}",
                out.display()
            );
        }
        // One tensor of it is in memory at a time.
        let trained = Weights::of(m);
        let mut params = t.open_from(load)?;
        let gguf = t.write_gguf(&mut params, merge, (&model, &usual), out, weights, trained)?;
        drop(params);
        for line in &gguf.merged {
            say(&format!("merged {line}"));
        }
        say(&format!("wrote {}", out.display()));
        if system.is_some() {
            say(TOLD);
        }
        let loads = modelfile.as_ref().map(|m| m.0).filter(|_| ollama);
        if let Some((path, text)) = modelfile {
            match named {
                true => frugl_train::write_bytes(path, text.as_bytes())?,
                false => frugl_train::write_own(path, text.as_bytes())?,
            }
            say(&format!("wrote {}", path.display()));
        }
        // What the file holds, for as long as each needs it.
        let held = |bf16| t.gguf_params(t.open_from(load)?, merge, &gguf, out, bf16);
        if let Some(check) = check {
            check.run(&t, held(false)?, out, weights)?;
        }
        // Ollama gets no file that failed the check.
        if let Some(path) = loads {
            say(&ollama::load(&ollama_name(&stem(out)), path));
        }
        // Last, so that Ctrl-C leaves out nothing else.
        if ollama {
            let score = || {
                fits(&t)?;
                crate::score::exported(path, src, m, [load, out], o.data, held(true)?)
            };
            match score() {
                Ok(text) => say(&text),
                Err(e) => eprintln!("note: the file has no score: {e}"),
            }
        }
        return Ok(());
    }
    // No folder of a model holds a pipe.
    let model = model.filter(|_| !stream);
    let params = t.load_states(load, copy)?;
    let mut looped = None;
    // Its other files are not those of a model either.
    let other = model.as_deref().is_some_and(other_config);
    if let Some(model) = model.as_ref().filter(|_| !other) {
        if !same_file(model, dir_of(out)) {
            check_links(model, model_meta(model))?;
        }
        check_config(dir_of(out))?;
        looped = looped_config(model, src, dir_of(out))?;
    }
    if merge {
        for line in t.write_merged(&params, out, weights == Weights::Bf16)? {
            say(&format!("merged {line}"));
        }
    } else {
        t.write_safetensors(&params, out, hf)?;
    }
    say(&format!("wrote {}", out.display()));
    if let Some(model) = model.as_ref().filter(|_| other) {
        eprintln!(
            "note: copied no config.json or tokenizer, because {} is not the config of a model",
            model.join("config.json").display()
        );
    } else if let Some(model) = model {
        let (copied, text) = copy_model_files(&model, dir_of(out))?;
        if text {
            println!("wrote config.json for the text model, without the parts that read images");
        }
        if !copied.is_empty() {
            println!("copied {} from {}", list(&copied), model.display());
        }
        if let Some(text) = looped {
            let config = dir_of(out).join("config.json");
            frugl_train::write_own(&config, text.as_bytes())?;
            println!("wrote config.json with the number of loops of the program");
        }
        let config = model_file(dir_of(out), CONFIG);
        if text || copied.contains(&"config.json") {
            say_floats(&config)?;
        }
        if !config.exists() {
            eprintln!(
                "note: transformers and `frugl chat` need the model's config.json: put it at {}",
                config.display()
            );
        }
        let dir = dir_of(out);
        if same_file(&model, dir) {
            // These files are also those of the model that it started from.
            if let Some(file) = crate::serve::job_system(Path::new(path)) {
                println!(
                    "send it the text of {} as the system message. An export to another folder \
                     has it in its chat template",
                    file.display()
                );
            }
        } else if frugl_train::write_told(&model, dir, &usual)? {
            println!("{}", with_told(&dir.join("chat_template.jinja"), system));
        }
    }
    Ok(())
}

/// What to say about an export whose model learned with a system message.
const TOLD: &str = "its chat template has the system message that the model learned with, so nobody \
                    has to send it";

/// What to say about the chat template `file` of an export.
fn with_told(file: &Path, system: Option<&str>) -> String {
    match system {
        Some(_) => format!("wrote {}. {TOLD}", file.display()),
        None => format!("wrote {}", file.display()),
    }
}

/// Whether `out` is no file in a folder, but a pipe, a device or the output of
/// this command.
fn is_stream(out: &Path) -> bool {
    let own = ["/dev/stdout", "/dev/fd", "/proc"];
    own.iter().any(|p| out.starts_with(p)) || out.metadata().is_ok_and(|m| !m.is_file())
}

/// Fails if the memory of this computer does not hold the model that a score
/// asks, in bf16 and its largest param in f32 on the way there.
fn fits(t: &frugl_train::Trainer) -> Result<(), String> {
    let sizes = t.fwd.params.iter().map(|p| p.ty.elems() as u64);
    let need = 2 * sizes.clone().sum::<u64>() + 4 * sizes.max().unwrap_or(0);
    match crate::serve::memory_bytes() {
        Some(have) if need > have => Err(format!(
            "to ask it questions here takes {} GB of memory and this computer has {} GB",
            need / 1_000_000_000,
            have / 1_000_000_000
        )),
        _ => Ok(()),
    }
}

/// Takes out of `config`, a copy of a model's `config.json`, that the weights
/// are quantized, since those of an export are floats.
fn say_floats(config: &Path) -> Result<(), String> {
    let bytes = std::fs::read(config).map_err(|e| file_error(config, &e))?;
    let floats = frugl_train::hf_config_of_floats(&bytes)
        .map_err(|e| format!("{}: {e}", config.display()))?;
    match floats {
        Some(text) => frugl_train::write_own(config, text.as_bytes()),
        None => Ok(()),
    }
}

/// The model that the program `m` at `path` starts from, for the config of an
/// adapter.
pub fn base_name(path: &str, m: &Module) -> Option<String> {
    let from = m.train.as_ref()?.checkpoint.as_ref()?;
    hub::model_name(&program_dir(path).join(from))
}

/// What to write in the config of an adapter that names no base model.
/// `other` is a file that was trained on other weights than the program's.
pub fn unnamed_note(path: &str, m: &Module, other: Option<&Path>) -> String {
    let from = m.train.as_ref().and_then(|t| t.checkpoint.as_ref());
    let from = from.map(|f| program_dir(path).join(f));
    let why = match (from, other) {
        (None, _) => "the program has no `model ... from FILE`".to_string(),
        (Some(from), Some(other)) => format!(
            "{} was not trained on the weights in {}",
            other.display(),
            from.display()
        ),
        (Some(from), None) => format!("frugl does not know which model {} is", from.display()),
    };
    format!(
        "note: adapter_config.json names no base model, because {why}. `frugl chat` needs the id \
         or the folder of the model there, such as \
         \"base_model_name_or_path\": \"Qwen/Qwen3-8B\""
    )
}

/// What to know about an adapter of the program `src` at `path` if the looped
/// model that it starts from runs its layers another number of times. The
/// files of an adapter have no place for the number.
pub fn loops_note(path: &str, src: &str, m: &Module) -> Option<&'static str> {
    let from = m.train.as_ref()?.checkpoint.as_ref()?;
    let config = model_file(dir_of(&program_dir(path).join(from)), CONFIG);
    // A pipe or a device has no end.
    let config = std::fs::read(Some(config).filter(|c| c.is_file())?).ok()?;
    let same = frugl_train::hf_config_of(&config, src) == Ok(None);
    (!same).then_some(
        "note: the config.json of the model has another number of loops than the program and an \
         adapter does not say it. Use the adapter with a copy of the model whose config.json has \
         the number of the program",
    )
}

/// The `config.json` for `dst` if the program `src` runs the layers of the
/// looped model in `model` another number of times than its config says.
fn looped_config(model: &Path, src: &str, dst: &Path) -> Result<Option<String>, String> {
    let file = model_file(model, CONFIG);
    if !file.is_file() {
        return Ok(None);
    }
    let config = std::fs::read(&file).map_err(|e| file_error(&file, &e))?;
    let text =
        frugl_train::hf_config_of(&config, src).map_err(|e| format!("{}: {e}", file.display()))?;
    if text.is_some() && same_file(model, dst) {
        return Err(format!(
            "{} has another number of loops than the program. Name a file in another folder \
             with -o, which gets a config.json with the number of the program",
            file.display()
        ));
    }
    Ok(text)
}

/// Fails if `out` is the file of `model ... from` or one with the data. A
/// checkpoint that leaves out the frozen params needs the first one to load.
fn keep_files(path: &str, m: &Module, data: Option<&Path>, out: &Path) -> Result<(), String> {
    let base = m.train.as_ref().and_then(|t| t.checkpoint.as_ref());
    if base.is_some_and(|b| same_file(&program_dir(path).join(b), out)) {
        return Err(format!(
            "{} is the model that the program starts from, so export to another place",
            out.display()
        ));
    }
    keep_data(path, m, data, out)
}

/// Writes the program as `model.py` and its params as `model.safetensors`
/// to `dir`, for PyTorch.
fn write_torch(
    path: &str,
    src: &str,
    t: &Trainer,
    params: &[Saved],
    dir: &Path,
) -> Result<(), String> {
    let name = Path::new(path).file_name().unwrap_or_default();
    let model = frugl_front::torch(src, &name.to_string_lossy())
        .map_err(|e| frugl_front::render_all(&e, path, src))?;
    let (code, weights) = (dir.join("model.py"), dir.join("model.safetensors"));
    // People go on with both files, so they may hold their work.
    if let Some(old) = [&code, &weights]
        .into_iter()
        .find(|f| f.symlink_metadata().is_ok())
    {
        return Err(format!(
            "{} is there already. Move it or give --torch another folder",
            old.display()
        ));
    }
    std::fs::create_dir_all(dir).map_err(|e| file_error(dir, &e))?;
    eprintln!("writing the program and its params for PyTorch");
    t.write_torch(params, &model.renamed, &weights)?;
    (std::fs::File::create_new(&code))
        .and_then(|mut f| std::io::Write::write_all(&mut f, model.text.as_bytes()))
        .map_err(|e| file_error(&code, &e))?;
    println!("wrote {}", code.display());
    println!("wrote {}", weights.display());
    Ok(())
}

/// The folder and the name of the file that `path` or its link names, which
/// need not exist.
fn place(path: &Path) -> Result<PathBuf, String> {
    let file = frugl_train::followed(path).map_err(|e| file_error(path, &e))?;
    let dir = dir_of(&file).canonicalize();
    let dir = dir.map_err(|e| file_error(&file, &e))?;
    Ok(dir.join(file.file_name().unwrap_or_default()))
}

/// The name of the GGUF file `out` without `.gguf`. Other dots stay, as in
/// `qwen3-0.6b`.
fn stem(out: &Path) -> String {
    let name = out.file_name().unwrap_or_default().to_string_lossy();
    name.strip_suffix(".gguf").unwrap_or(&name).to_string()
}

/// A name that Ollama takes for the model in the file `stem`: small letters,
/// digits, dashes, dots and underscores, up to 80, with a letter or a digit
/// first.
fn ollama_name(stem: &str) -> String {
    let mut name = String::new();
    for c in stem.to_lowercase().chars() {
        match c {
            'a'..='z' | '0'..='9' => name.push(c),
            '.' | '_' if !name.is_empty() => name.push(c),
            _ if !name.is_empty() && !name.ends_with('-') => name.push('-'),
            _ => {}
        }
    }
    name.truncate(80);
    match name.trim_end_matches('-') {
        "" => "my-model".into(),
        name => name.into(),
    }
}

/// The directory of the model file of the program's `model ... from FILE`
/// when the file that export writes holds only that model's tensors under
/// its names: with `merge`, which leaves out the LoRA params, or when every
/// param is named with `from`.
fn source_model(path: &str, m: &Module, merge: bool) -> Option<PathBuf> {
    let train = m.train.as_ref()?;
    let from = program_dir(path).join(train.checkpoint.as_ref()?);
    let named = |p: &frugl_ir::ParamInfo| train.tensors.iter().any(|t| t.0 == p.name);
    (!train.tensors.is_empty() && (merge || m.graph.params.iter().all(named)))
        .then(|| dir_of(&from).to_path_buf())
}

/// The files of a Hugging Face model's directory besides its weights,
/// which transformers, Ollama and `frugl chat` read with them.
const MODEL_META: [&str; 6] = [
    "config.json",
    "generation_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "chat_template.jinja",
];

/// The names that those have in the folder `dir` of a model.
pub fn model_meta(dir: &Path) -> [&'static str; 6] {
    MODEL_META.map(|f| name_of(|f| dir.join(f).exists(), f))
}

/// Whether the `config.json` in `dir` is there and not one of a model.
fn other_config(dir: &Path) -> bool {
    let config = dir.join("config.json");
    config.is_file()
        && std::fs::read(config).is_ok_and(|text| {
            let text = String::from_utf8_lossy(&text);
            !text.contains("\"model_type\"") && !text.contains("\"architectures\"")
        })
}

/// Fails if `dst` has a `config.json` that is not one of a model, which
/// [`copy_model_files`] would replace.
fn check_config(dst: &Path) -> Result<(), String> {
    match other_config(dst) {
        true => Err(format!(
            "{} is there already and is not the one of a model. The export writes its own, so \
             name a file in another folder with -o",
            dst.join("config.json").display()
        )),
        false => Ok(()),
    }
}

/// Fails if one of the files `names` of the model in `src` is a link that leads
/// out of that folder, unless it leads into the cache where the library of
/// Hugging Face keeps models or, for one of [`MODEL_META`], to the file of that
/// name in the folder of another model. Weights that an export only reads can be
/// anywhere.
pub fn check_links<'a>(src: &Path, names: impl IntoIterator<Item = &'a str>) -> Result<(), String> {
    let dir = src.canonicalize().map_err(|e| file_error(src, &e))?;
    let repo = (dir.ancestors())
        .find(|d| d.file_name().is_some_and(|n| n == "snapshots"))
        .and_then(Path::parent)
        .filter(|d| (d.file_name()).is_some_and(|n| n.to_string_lossy().starts_with("models--")));
    let blobs = repo.map(|d| d.join("blobs"));
    let of_a_model = |file: &Path, name: &str| {
        let dir = dir_of(file);
        model_meta(dir).contains(&name)
            && file.file_name().is_some_and(|n| n == name)
            && model_file(dir, CONFIG).is_file()
            && !other_config(dir)
    };
    for name in names {
        let link = src.join(name);
        let Ok(file) = link.canonicalize() else {
            continue;
        };
        if ![Some(&dir), blobs.as_ref()]
            .iter()
            .flatten()
            .any(|d| file.starts_with(d))
            && !hub::in_hf_cache(&file)
            && !of_a_model(&file, name)
        {
            return Err(format!(
                "{} is a link to {}, which is not in the folder of the model. If that is the file \
                 of this model, copy it into the folder in place of the link",
                link.display(),
                file.display()
            ));
        }
        if !file.is_file() && !file.is_dir() {
            return Err(format!(
                "{} is not a file. Put the one of the model there or remove it",
                link.display()
            ));
        }
    }
    Ok(())
}

/// Copies those of [`MODEL_META`] that `src` has to `dst`, unless the two
/// are the same directory or the `config.json` is not one of a model, and
/// returns their names. A link in `dst` gives way to a file, so that the one it
/// leads to stays as it is. The weights that frugl writes for a multimodal
/// model are its text model's, so `dst` gets the `config.json` of that in place
/// of a copy. Returns whether it did.
pub fn copy_model_files(src: &Path, dst: &Path) -> Result<(Vec<&'static str>, bool), String> {
    if same_file(src, dst) || other_config(src) {
        return Ok((Vec::new(), false));
    }
    check_links(src, model_meta(src))?;
    let config = model_file(src, CONFIG);
    let text = match std::fs::read(&config) {
        Ok(bytes) => {
            frugl_train::hf_text_config(&bytes).map_err(|e| format!("{}: {e}", config.display()))?
        }
        Err(_) => None,
    };
    let mut copied = Vec::new();
    for f in model_meta(src) {
        let (from, to) = (src.join(f), dst.join(f));
        let bytes = if let ("config.json", Some(text)) = (f, &text) {
            text.clone().into_bytes()
        } else if from.is_file() {
            copied.push(f);
            std::fs::read(&from).map_err(|e| file_error(&from, &e))?
        } else {
            continue;
        };
        // A new file, since the old one may be a second name of one that
        // another model has.
        frugl_train::write_own(&to, &bytes)?;
    }
    Ok((copied, text.is_some()))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `config.json` in the folder of the export is a hard link to that of the
    /// multimodal model. The export writes the text model's in its place.
    #[test]
    fn the_config_of_the_model_stays_as_it_is() {
        let dir = std::env::temp_dir().join(format!("frugl-export-link-{}", std::process::id()));
        let (src, dst) = (dir.join("src"), dir.join("dst"));
        std::fs::create_dir_all(&src).unwrap();
        std::fs::create_dir_all(&dst).unwrap();
        let config = include_str!("../../frugl-train/tests/qwen3_5_images_config.json");
        let (from, to) = (src.join("config.json"), dst.join("config.json"));
        std::fs::write(&from, config).unwrap();
        std::fs::hard_link(&from, &to).unwrap();
        assert_eq!(copy_model_files(&src, &dst), Ok((Vec::new(), true)));
        assert!(std::fs::read_to_string(&from).unwrap() == config);
        assert!(std::fs::read_to_string(&to).unwrap() != config);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// The weights of an export are floats, whatever those of the model were.
    /// The folder of a run has the weights of the model and so its config.
    #[test]
    fn only_the_config_of_an_export_says_floats() {
        let dir = std::env::temp_dir().join(format!("frugl-export-floats-{}", std::process::id()));
        let (src, dst) = (dir.join("src"), dir.join("dst"));
        std::fs::create_dir_all(&src).unwrap();
        std::fs::create_dir_all(&dst).unwrap();
        let config = r#"{"model_type": "qwen3", "quantization_config": {"quant_method": "fp8"}}"#;
        std::fs::write(src.join("config.json"), config).unwrap();
        std::fs::write(src.join("model.safetensors"), "weights").unwrap();
        crate::tune::bring_model(&src, &dst).unwrap();
        let copy = dst.join("config.json");
        assert_eq!(std::fs::read_to_string(&copy).unwrap(), config);
        say_floats(&copy).unwrap();
        let text = std::fs::read_to_string(&copy).unwrap();
        assert_eq!(text, "{\"model_type\": \"qwen3\"}\n");
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_model_keeps_its_chat_template() {
        let dir = std::env::temp_dir().join(format!("frugl-export-{}", std::process::id()));
        let (src, dst) = (dir.join("src"), dir.join("dst"));
        std::fs::create_dir_all(&src).unwrap();
        std::fs::create_dir_all(&dst).unwrap();
        std::fs::write(src.join("chat_template.jinja"), "{{ messages }}").unwrap();
        let copied = copy_model_files(&src, &dst);
        assert_eq!(copied, Ok((vec!["chat_template.jinja"], false)));
        let text = std::fs::read_to_string(dst.join("chat_template.jinja")).unwrap();
        assert_eq!(text, "{{ messages }}");
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// A folder that `cp -al` made of a model shares its files. An export
    /// there writes new ones.
    #[test]
    fn an_export_leaves_the_files_of_another_model() {
        let dir = std::env::temp_dir().join(format!("frugl-names-{}", std::process::id()));
        let [src, dst, other] = ["src", "dst", "other"].map(|d| dir.join(d));
        for d in [&src, &dst, &other] {
            std::fs::create_dir_all(d).unwrap();
        }
        let file = |d: &Path| d.join("tokenizer.json");
        std::fs::write(file(&src), "new").unwrap();
        std::fs::write(file(&other), "old").unwrap();
        std::fs::hard_link(file(&other), file(&dst)).unwrap();
        copy_model_files(&src, &dst).unwrap();
        assert_eq!(std::fs::read_to_string(file(&dst)).unwrap(), "new");
        assert_eq!(std::fs::read_to_string(file(&other)).unwrap(), "old");
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// A link of a model is copied if it leads to a file in its folder, in the
    /// `blobs` of its place in the cache of Hugging Face or to the file of the
    /// same name in the folder of another model.
    #[cfg(unix)]
    #[test]
    fn a_copy_takes_only_files_of_the_model() {
        use std::os::unix::fs::symlink;
        let dir = std::env::temp_dir().join(format!("frugl-own-{}", std::process::id()));
        let repo = dir.join("models--o--m");
        let (src, blobs) = (repo.join("snapshots/1a"), repo.join("blobs"));
        for d in [
            &src.join("more"),
            &blobs,
            &dir.join("else"),
            &dir.join("base"),
        ] {
            std::fs::create_dir_all(d).unwrap();
        }
        let config = "{\"model_type\": \"m\"}";
        for f in [
            src.join("more/t.json"),
            blobs.join("b"),
            dir.join("else/tokenizer.json"),
            dir.join("base/tokenizer.json"),
            dir.join("base/config.json"),
        ] {
            std::fs::write(f, config).unwrap();
        }
        std::fs::write(dir.join("else/config.json"), "{\"auths\": {}}").unwrap();
        // Whoever names the folder can do so through a link.
        symlink(&src, dir.join("typed")).unwrap();
        let mut copies = 0;
        let mut copy = |to: &Path, name: &str| {
            let link = src.join(name);
            symlink(to, &link).unwrap();
            copies += 1;
            let dst = dir.join(format!("dst{copies}"));
            std::fs::create_dir(&dst).unwrap();
            let done = copy_model_files(&dir.join("typed"), &dst);
            let there = std::fs::read_dir(&dst).unwrap().count();
            std::fs::remove_file(link).unwrap();
            (done.map(|(names, _)| names), there)
        };
        let whole = (Ok(vec!["tokenizer.json"]), 1);
        assert_eq!(copy(Path::new("more/t.json"), "tokenizer.json"), whole);
        assert_eq!(copy(Path::new("../../blobs/b"), "tokenizer.json"), whole);
        // promptjit links the files of the model that it starts from.
        let base = dir.join("base");
        assert_eq!(copy(&base.join("tokenizer.json"), "tokenizer.json"), whole);
        let config = (Ok(vec!["config.json"]), 1);
        assert_eq!(copy(&base.join("config.json"), "config.json"), config);
        let refused = |(done, there): (Result<_, String>, usize), name: &str, to: &str| {
            let (link, to) = (dir.join("typed").join(name), dir.join(to));
            let to = to.canonicalize().unwrap();
            let e = done.unwrap_err();
            let want = format!("{} is a link to {}, which", link.display(), to.display());
            assert!(
                e.starts_with(&want) && e.contains("copy it into the folder"),
                "{e}"
            );
            assert_eq!(there, 0);
        };
        // The same name does not make it a file of a model, nor does its folder.
        let (other, name) = ("else/tokenizer.json", "tokenizer.json");
        refused(copy(&dir.join(other), name), name, other);
        refused(
            copy(&base.join("config.json"), name),
            name,
            "base/config.json",
        );
        // Nor does a folder in between that is a link.
        symlink(dir.join("else"), src.join("sub")).unwrap();
        refused(copy(Path::new("sub/tokenizer.json"), name), name, other);
        // A pipe has no end to read to.
        let pipe = src.join("config.json");
        let made = std::process::Command::new("mkfifo").arg(&pipe).status();
        assert!(made.unwrap().success());
        let e = copy(Path::new("more/t.json"), "tokenizer.json")
            .0
            .unwrap_err();
        assert!(e.contains("config.json is not a file. Put"), "{e}");
        std::fs::remove_file(&pipe).unwrap();
        std::fs::rename(&blobs, dir.join("away")).unwrap();
        symlink(dir.join("else"), &blobs).unwrap();
        let through = copy(Path::new("../../blobs/tokenizer.json"), name);
        refused(through, name, other);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// A copy that fails leaves the link that it was about to replace.
    #[cfg(unix)]
    #[test]
    fn a_link_stays_until_its_copy_is_whole() {
        let dir = std::env::temp_dir().join(format!("frugl-link-{}", std::process::id()));
        let [src, dst] = ["src", "dst"].map(|d| dir.join(d));
        // No new file can have one of the names that a copy tries first.
        let first = std::process::id();
        let blocked: Vec<_> = (first..first + 16)
            .map(|n| dst.join(format!("tokenizer.json.tmp-{n}")))
            .collect();
        for d in blocked.iter().chain([&src]) {
            std::fs::create_dir_all(d).unwrap();
        }
        std::fs::write(src.join("tokenizer.json"), "new").unwrap();
        std::fs::write(dir.join("other.json"), "old").unwrap();
        let link = dst.join("tokenizer.json");
        std::os::unix::fs::symlink("../other.json", &link).unwrap();
        assert!(copy_model_files(&src, &dst).is_err());
        assert_eq!(std::fs::read_to_string(&link).unwrap(), "old");
        for d in &blocked {
            std::fs::remove_dir(d).unwrap();
        }
        copy_model_files(&src, &dst).unwrap();
        assert!(!link.is_symlink());
        assert_eq!(std::fs::read_to_string(&link).unwrap(), "new");
        assert_eq!(
            std::fs::read_to_string(dir.join("other.json")).unwrap(),
            "old"
        );
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// A file with params that the model does not have is not that model, so
    /// it gets no config.json.
    #[test]
    fn only_the_whole_model_gets_its_files() {
        let model = |more: &str| {
            let src = format!(
                "model M {{ param w: f32[4, 4] = zeros from \"a.weight\"; {more} }}\n\
                 optimizer SGD(lr: f32) {{ step(p, g, t) {{ p = p - lr * g; }} }}\n\
                 train run {{\n  model M from \"model/m.safetensors\";\n  \
                 data d = tokens(\"d.bin\", 1, 2);\n  \
                 loss mean(cross_entropy(model.w[batch.idx], batch.tgt));\n  \
                 optimizer SGD(lr = 0.1);\n}}\n"
            );
            frugl_front::compile(&src).unwrap()
        };
        let of = |more: &str, merge: bool| source_model("p.frugl", &model(more), merge);
        let lora = "param lora: f32[4] = zeros;";
        assert!(of("", false).is_some_and(|d| d.ends_with("model")));
        assert_eq!(of(lora, false), None);
        assert!(of(lora, true).is_some());
    }

    #[test]
    fn names_a_model_for_ollama() {
        let name = |out: &str| ollama_name(&stem(Path::new(out)));
        assert_eq!(name("out/pirate.gguf"), "pirate");
        assert_eq!(name("Qwen3-0.6B.gguf"), "qwen3-0.6b");
        assert_eq!(name("qwen3-0.6b"), "qwen3-0.6b");
        assert_eq!(name("My  pirate (2).gguf"), "my-pirate-2");
        assert_eq!(name("-_.a_b:c.gguf"), "a_b-c");
        assert_eq!(name("\u{6771}\u{4eac}.gguf"), "my-model");
        assert_eq!(name(&"x".repeat(200)).len(), 80);
    }
}
