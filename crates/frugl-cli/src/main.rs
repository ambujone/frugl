use chat::CHAT_TEMPERATURE;
use frugl_front::{Module, edit_distance};
use help::{COMMANDS, SHORT_USAGE, USAGE, command_usage, unknown_option};
use options::{Common, count, parse_weights};
use program::program_dir;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use train::unused;

mod app;
mod build;
mod chat;
mod datafile;
mod detach;
mod fit;
mod graph;
mod help;
mod http;
mod hub;
mod interrupt;
mod job;
mod kinds;
mod lock;
mod options;
mod partner;
mod pictures;
mod plan;
mod program;
mod right;
mod sample;
mod score;
mod serve;
mod sha256;
mod skill;
mod status;
mod train;
mod tune;
#[cfg(windows)]
mod windows;

/// Training frees the params it starts from once they are in the step's
/// arena. This gives their memory back to the system.
#[global_allocator]
static ALLOC: frugl_train::MapLarge = frugl_train::MapLarge;

/// Rust ignores SIGPIPE, so printing to a closed pipe, as in
/// `frugl train ... | head`, would panic. With the default action the
/// process stops quietly instead.
#[cfg(unix)]
fn stop_on_closed_pipe() {
    const SIGPIPE: std::ffi::c_int = 13;
    const SIG_DFL: usize = 0;
    unsafe extern "C" {
        fn signal(sig: std::ffi::c_int, handler: usize) -> usize;
    }
    // SAFETY: `signal` is the C library's and SIG_DFL is a valid handler.
    unsafe { signal(SIGPIPE, SIG_DFL) };
}

fn main() -> ExitCode {
    #[cfg(unix)]
    stop_on_closed_pipe();
    detach::adopt();
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.is_empty() {
        eprint!("{SHORT_USAGE}");
        return ExitCode::FAILURE;
    }
    match run(&args) {
        Ok(()) => ExitCode::SUCCESS,
        Err(msg) => {
            eprintln!("error: {msg}");
            status::command_failed(&args, &msg);
            ExitCode::FAILURE
        }
    }
}

fn run(args: &[String]) -> Result<(), String> {
    let help = |a: &String| a == "--help" || a == "-h";
    match args.iter().map(String::as_str).collect::<Vec<_>>()[..] {
        ["help", c] if COMMANDS.contains(&c) => {
            print!("{}", command_usage(c));
            return Ok(());
        }
        ["help" | "--help" | "-h", ..] => {
            print!("{USAGE}");
            return Ok(());
        }
        [c, ..] if COMMANDS.contains(&c) && args[1..].iter().any(help) => {
            print!("{}", command_usage(c));
            return Ok(());
        }
        ["--version" | "-V" | "version", ..] => {
            println!("frugl {}", env!("CARGO_PKG_VERSION"));
            return Ok(());
        }
        _ => {}
    }
    if let Some(c) = args.first().filter(|c| !COMMANDS.contains(&c.as_str())) {
        let near = COMMANDS.iter().min_by_key(|k| edit_distance(c, k));
        let hint = match near.filter(|k| edit_distance(c, k) <= (c.len() / 2).min(2)) {
            Some(k) => format!("did you mean `{k}`? "),
            None => String::new(),
        };
        return Err(format!(
            "unknown command `{c}`\n{hint}Run `frugl --help` for the commands"
        ));
    }
    if args[0] == "app" {
        return app::command(&args[1..]);
    }
    if args[0] == "parts" {
        return parts(&args[1..]);
    }
    if args[0] == "status" {
        return status::command(&args[1..]);
    }
    if args[0] == "skill" {
        return skill::command(&args[1..]);
    }
    let (cmd, path) = match args {
        [c, p, ..] => (c.as_str(), p.as_str()),
        _ => {
            let c = &args[0];
            let what = match c.as_str() {
                "chat" | "serve" => "a Hugging Face model's id or directory, or a .frugl program",
                "fit" => "a Hugging Face model's id or directory, or its config.json",
                "download" => "a Hugging Face model's id",
                _ => "a file",
            };
            return Err(format!("`{c}` needs {what}, see `frugl help {c}`"));
        }
    };
    if let Err(e) = std::fs::metadata(path) {
        // These download a Hugging Face model given its id, once they have
        // read their options.
        let id = matches!(cmd, "chat" | "serve" | "new" | "fit" | "download") && hub::is_id(path);
        if !id || e.kind() != std::io::ErrorKind::NotFound {
            return Err(file_error(Path::new(path), &e) + &download_hint(cmd, path));
        }
    }
    match cmd {
        "encode" => return encode(path, &args[2..]),
        "new" => return new(path, &args[2..]),
        "fit" => return fit::command(path, &args[2..]),
        "chat" => return chat::chat(path, &args[2..]),
        "serve" => return serve::command(path, &args[2..]),
        "download" => return download(path, &args[2..]),
        _ => {}
    }
    let frugl = path.ends_with(".frugl");
    match cmd {
        "check" => graph::check(path),
        "lower" => graph::lower(path, &args[2..]),
        "print" => graph::print(path),
        "grad" => graph::grad(path, &args[2..]),
        "run" => graph::run(path, &args[2..]),
        "plan" => plan::command(path, &args[2..]),
        "build" => build::command(path, &args[2..]),
        "train" | "sample" | "score" | "export" if frugl => {
            let (src, m) = program::program(path)?;
            let run = match cmd {
                "train" => train::train,
                "sample" => sample::sample,
                "score" => score::command,
                _ => export,
            };
            run(path, &src, &m, &args[2..])
        }
        _ => Err(format!("`{cmd}` needs a .frugl program, got `{path}`")),
    }
}

/// `frugl parts`: the parts that come with frugl, or the source of one.
fn parts(args: &[String]) -> Result<(), String> {
    let names = frugl_front::PARTS.map(|(name, _)| name);
    match args {
        [] => {
            println!("You can call these in any program without writing them:\n");
            for (_, src) in frugl_front::PARTS {
                // The first line says what the part does and the first one
                // of code how to call it.
                let code = src.lines().find(|l| !l.starts_with("//"));
                let code = code.unwrap_or_default().trim_end_matches(" {");
                println!("  {}\n  {code}\n", src.lines().next().unwrap_or_default());
            }
            println!(
                "`frugl parts attention` prints one. Copy it into your program to change it: \
                 yours is used then"
            );
            Ok(())
        }
        [name] => match frugl_front::PARTS.iter().find(|(n, _)| n == name) {
            Some((_, src)) => {
                print!("{src}");
                Ok(())
            }
            None => Err(format!(
                "no part is called `{name}`, there are {}",
                list(&names)
            )),
        },
        _ => Err("parts takes one name".into()),
    }
}

/// `path` and what went wrong reading or writing it.
fn file_error(path: &Path, e: &std::io::Error) -> String {
    format!("{}: {}", path.display(), frugl_train::io_message(e))
}

/// What `cmd` takes in place of the missing file `path`. Empty for
/// commands other than `chat` and `serve` and for a program.
fn download_hint(cmd: &str, path: &str) -> String {
    if !matches!(cmd, "chat" | "serve") || path.ends_with(".frugl") {
        return String::new();
    }
    format!(
        "\nfrugl {cmd} takes a Hugging Face model's id, such as \
         HuggingFaceTB/SmolLM2-135M-Instruct, which it downloads, or a directory with the \
         model's files"
    )
}

/// `arg` as a shell reads it: in quotes if it needs them.
fn shell_arg(arg: &str) -> String {
    let safe =
        |c: char| c.is_alphanumeric() || c == std::path::MAIN_SEPARATOR || "._-+:=@%,".contains(c);
    match !arg.is_empty() && arg.chars().all(safe) {
        true => arg.to_string(),
        false => format!("'{}'", arg.replace('\'', r"'\''")),
    }
}

/// The first of the numbers of lines `l`.
fn first_lines(l: &[usize]) -> String {
    let shown: Vec<String> = l.iter().take(5).map(|n| n.to_string()).collect();
    let more = if l.len() > 5 { ", ..." } else { "" };
    format!("{}{more}", shown.join(", "))
}

fn export(path: &str, src: &str, m: &Module, args: &[String]) -> Result<(), String> {
    let mut o = Common::new();
    let (mut out, mut hf, mut merge, mut gguf) = (None, false, false, false);
    let (mut bf16, mut modelfile, mut system) = (None, None, None);
    let mut rest = args.iter();
    while let Some(a) = rest.next() {
        match a.as_str() {
            "--load" | "--data" => {
                o.parse(a, &mut rest)?;
            }
            "-o" => out = Some(Path::new(rest.next().ok_or("-o needs a file")?)),
            "--hf-gpt2" => hf = true,
            "--merge-lora" => merge = true,
            "--modelfile" => {
                modelfile = Some(Path::new(rest.next().ok_or("--modelfile needs a file")?))
            }
            "--system" => system = Some(rest.next().ok_or("--system needs text")?.as_str()),
            "--weights" => {
                bf16 = Some(match parse_weights(rest.next()) {
                    Ok(frugl_train::Weights::Bf16) => true,
                    Ok(frugl_train::Weights::F32) => false,
                    _ => return Err("--weights of export needs f32 or bf16".into()),
                })
            }
            "--gguf" => gguf = true,
            _ => return Err(unknown_option("export", a)),
        }
    }
    let load = o.load.ok_or("export needs --load FILE")?;
    let out = out.ok_or("export needs -o FILE")?;
    if hf && merge {
        return Err("--merge-lora does not go with --hf-gpt2".into());
    }
    if hf && gguf {
        return Err("--gguf does not go with --hf-gpt2".into());
    }
    if bf16.is_some() && (gguf || !merge) {
        return Err("--weights goes with --merge-lora and not with --gguf".into());
    }
    if modelfile.is_some() && !gguf {
        return Err("--modelfile goes with --gguf".into());
    }
    if system.is_some() && modelfile.is_none() {
        return Err("--system goes with --modelfile".into());
    }
    let t = o.trainer(path, src, m, false)?;
    let params = t.load_from(load)?;
    // A file under Hugging Face's names, with only the model's tensors,
    // gets the files of the model it started from, so that the directory
    // loads as that model in transformers, Ollama and `frugl chat`, or a
    // GGUF file holds them.
    let model = source_model(path, m, merge).filter(|_| !hf);
    std::fs::create_dir_all(dir_of(out)).map_err(|e| file_error(dir_of(out), &e))?;
    if gguf {
        let model = model.ok_or(
            "--gguf writes the model of `model ... from FILE`, so the file needs only its \
             tensors: the params must all be named with `from`, or LoRA ones merged with --merge-lora",
        )?;
        let modelfile = modelfile.map(|path| {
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
        for line in t.write_gguf(&params, merge, &model, out)? {
            println!("merged {line}");
        }
        println!("wrote {}", out.display());
        if let Some((path, text)) = modelfile {
            std::fs::write(path, text).map_err(|e| file_error(path, &e))?;
            println!("wrote {}", path.display());
        }
        return Ok(());
    }
    if merge {
        for line in t.write_merged(&params, out, bf16 == Some(true))? {
            println!("merged {line}");
        }
    } else {
        t.write_safetensors(&params, out, hf)?;
    }
    println!("wrote {}", out.display());
    if let Some(model) = model {
        let (copied, text) = copy_model_files(&model, dir_of(out))?;
        if text {
            println!("wrote config.json for the text model, without the parts that read images");
        }
        if !copied.is_empty() {
            println!("copied {} from {}", list(&copied), model.display());
        }
    }
    Ok(())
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

/// Copies those of [`MODEL_META`] that `src` has to `dst`, unless the two
/// are the same directory, and returns their names. The weights that frugl
/// writes for a multimodal model are its text model's, so `dst` gets the
/// `config.json` of that in place of a copy. Returns whether it did.
fn copy_model_files(src: &Path, dst: &Path) -> Result<(Vec<&'static str>, bool), String> {
    let same = |a: &Path, b: &Path| a.canonicalize().ok() == b.canonicalize().ok();
    if same(src, dst) {
        return Ok((Vec::new(), false));
    }
    let config = src.join("config.json");
    let text = match std::fs::read(&config) {
        Ok(bytes) => {
            frugl_train::hf_text_config(&bytes).map_err(|e| format!("{}: {e}", config.display()))?
        }
        Err(_) => None,
    };
    let mut copied = Vec::new();
    for f in MODEL_META {
        let from = src.join(f);
        if let ("config.json", Some(text)) = (f, &text) {
            std::fs::write(dst.join(f), text).map_err(|e| file_error(&dst.join(f), &e))?;
        } else if from.is_file() {
            std::fs::copy(&from, dst.join(f)).map_err(|e| file_error(&dst.join(f), &e))?;
            copied.push(f);
        }
    }
    Ok((copied, text.is_some()))
}

/// The directory of file `path`, `.` for a bare file name.
fn dir_of(path: &Path) -> &Path {
    match path.parent() {
        Some(d) if !d.as_os_str().is_empty() => d,
        _ => Path::new("."),
    }
}

/// `items` as "a", "a and b" or "a, b and c".
fn list(items: &[&str]) -> String {
    match items {
        [] => String::new(),
        [a] => a.to_string(),
        [rest @ .., last] => format!("{} and {last}", rest.join(", ")),
    }
}

fn encode(path: &str, args: &[String]) -> Result<(), String> {
    let (mut tokenizer, mut out) = (None, None);
    let mut rest = args.iter();
    while let Some(a) = rest.next() {
        match a.as_str() {
            "--tokenizer" => tokenizer = Some(rest.next().ok_or("--tokenizer needs a file")?),
            "-o" => out = Some(Path::new(rest.next().ok_or("-o needs a file")?)),
            _ => return Err(unknown_option("encode", a)),
        }
    }
    let tokenizer = tokenizer.ok_or("encode needs --tokenizer FILE")?;
    let out = out.ok_or("encode needs -o FILE")?;
    let text = std::fs::read_to_string(path).map_err(|e| file_error(Path::new(path), &e))?;
    let tk = frugl_train::Tokenizer::read(Path::new(tokenizer))?;
    let mut tokens = vec![tk.start];
    tokens.extend(tk.encoder().encode(&text).map_err(|c| {
        format!("{path}: the text has {c:?}, which the tokenizer has no token for")
    })?);
    frugl_train::write_tokens(out, &tokens, tk.len())?;
    println!("wrote {}: {} tokens", out.display(), tokens.len());
    Ok(())
}

/// `frugl download MODEL`: downloads the model's files unless they are in
/// the cache and prints their directory.
fn download(path: &str, args: &[String]) -> Result<(), String> {
    if let Some(a) = args.first() {
        return Err(unknown_option("download", a));
    }
    println!("{}", hub::local(path, hub::Need::Model)?);
    Ok(())
}

fn new(path: &str, args: &[String]) -> Result<(), String> {
    if args.iter().any(|a| a == "--job") {
        return job::command(path, args);
    }
    if job::is_data(path) {
        return Err(job::choose(path));
    }
    let mut o = frugl_train::NewOptions {
        batch: 4,
        context: 128,
        file: String::new(),
        sharded: false,
        lora: None,
        tune: frugl_train::Tune::Text,
    };
    let (mut out, mut lora, mut targets, mut alpha) = (None, None, None, None);
    let (mut weights, mut batch, mut chat, mut grpo) = (None, None, false, false);
    let mut rest = args.iter();
    while let Some(a) = rest.next() {
        match a.as_str() {
            "-o" => out = Some(Path::new(rest.next().ok_or("-o needs a file")?)),
            "--batch" => batch = Some(count(a, rest.next())?),
            "--context" => o.context = count(a, rest.next())?,
            "--lora" => lora = Some(count(a, rest.next())?),
            "--chat" => chat = true,
            "--grpo" => grpo = true,
            "--weights" => weights = Some(parse_weights(rest.next())?),
            "--lora-targets" => {
                let v = rest
                    .next()
                    .ok_or("--lora-targets needs a list such as q,v or all")?;
                targets = Some(
                    frugl_train::Lora::targets(v)
                        .map_err(|e| format!("bad --lora-targets `{v}`: {e}"))?,
                );
            }
            "--lora-alpha" => {
                let v = rest.next().ok_or("--lora-alpha needs a number")?;
                let bad = format!("bad --lora-alpha `{v}`: expected a number above 0");
                let a = v.parse::<f64>().ok().filter(|a| a.is_finite() && *a > 0.0);
                alpha = Some(a.ok_or(bad)?);
            }
            _ => return Err(unknown_option("new", a)),
        }
    }
    if lora.is_none() && (targets.is_some() || alpha.is_some() || weights.is_some()) {
        return Err("--lora-targets, --lora-alpha and --weights need --lora RANK".into());
    }
    // A GRPO step trains on a group of B replies, 8 by default as in
    // `frugl fit --task grpo`.
    (o.tune, o.batch) = match (chat, grpo) {
        (true, true) => return Err("--grpo trains on prompts, so it does not take --chat".into()),
        (true, false) => (frugl_train::Tune::Chat, batch.unwrap_or(4)),
        (false, true) => (frugl_train::Tune::Grpo, batch.unwrap_or(8)),
        (false, false) => (frugl_train::Tune::Text, batch.unwrap_or(4)),
    };
    let out = out.ok_or("new needs -o FILE.frugl")?;
    if out.extension().is_none_or(|e| e != "frugl") {
        return Err(format!(
            "{}: the program needs a .frugl name",
            out.display()
        ));
    }
    o.file = out.file_name().unwrap().to_string_lossy().into_owned();
    let path = &hub::local(path, hub::Need::Config)?;
    // Larger models split their weights across several files with an
    // index. The config's directory says which this model does.
    let dir = Path::new(path).parent().unwrap_or(Path::new("."));
    o.sharded = dir.join("model.safetensors.index.json").exists()
        && !dir.join("model.safetensors").exists();
    let config = std::fs::read(path).map_err(|e| file_error(Path::new(path), &e))?;
    // LoRA on every linear layer, the MLP's too, comes closest to a full
    // fine-tune ("LoRA Without Regret", Thinking Machines, 2025). The
    // experts of a mixture stay frozen.
    o.lora = lora.map(|rank| {
        let targets = targets.unwrap_or_else(|| frugl_train::hf_lora_targets(&config));
        let mut l = frugl_train::Lora::new(rank, targets);
        l.alpha = alpha.unwrap_or(l.alpha);
        l.weights = weights.unwrap_or(l.weights);
        l
    });
    let src = frugl_train::hf_program(&config, &o).map_err(|e| format!("{path}: {e}"))?;
    std::fs::write(out, src).map_err(|e| file_error(out, &e))?;
    println!("wrote {}", out.display());
    // On stderr, as scripts read what was written.
    eprintln!("{}", new_next(out, &o));
    Ok(())
}

/// What to do with the program `out` that `frugl new` wrote with the options
/// `o`: train it, or see its memory if it has no data or weights yet.
fn new_next(out: &Path, o: &frugl_train::NewOptions) -> String {
    let weights = match o.sharded {
        true => "model.safetensors.index.json",
        false => "model.safetensors",
    };
    let data: &[&str] = match o.tune {
        frugl_train::Tune::Text => &["train.bin", "val.bin"],
        frugl_train::Tune::Chat => &["train.jsonl", "val.jsonl"],
        frugl_train::Tune::Grpo => &["train.jsonl", "val.jsonl", "reward.py"],
    };
    let dir = dir_of(out);
    let mut missing = vec![weights, "tokenizer.json"];
    missing.extend(data);
    missing.retain(|f| !dir.join(f).exists());
    let arg = |p: &Path| shell_arg(&p.display().to_string());
    let program = arg(out);
    let train = format!(
        "frugl train {program} --tokenizer {} --save {}",
        arg(&out.with_file_name("tokenizer.json")),
        arg(&unused(out, "ck"))
    );
    if missing.is_empty() {
        return format!("train it: {train}");
    }
    format!(
        "To train it put {} next to it. Its first lines say where they come from. Then: {train}\n\
         see how much memory it takes: frugl plan {program}",
        list(&missing)
    )
}
