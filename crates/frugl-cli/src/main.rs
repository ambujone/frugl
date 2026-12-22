use frugl_front::{Module, edit_distance};
use frugl_interp::Env;
use frugl_train::Device;
use help::{COMMANDS, SHORT_USAGE, USAGE, command_usage, unknown_option};
use options::{Backend, Common, count, num, parse_budget, parse_image_tokens, parse_weights};
use program::program_dir;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use train::{missing_line, unused};

mod app;
mod build;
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
        "chat" => return chat(path, &args[2..]),
        "serve" => return serve(path, &args[2..]),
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
                "sample" => sample,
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

/// The files of a Hugging Face model's directory that `frugl chat` and
/// `frugl serve` read.
const MODEL_FILES: [&str; 4] = [
    "config.json",
    "model.safetensors",
    "tokenizer.json",
    "tokenizer_config.json",
];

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

fn sample(path: &str, src: &str, m: &Module, args: &[String]) -> Result<(), String> {
    let mut o = Common::new();
    let mut tokens = 200;
    let (mut prompts, mut rows) = (Vec::new(), None);
    let (mut file, mut samples, mut out) = (None, None, None);
    let mut rest = args.iter();
    while let Some(a) = rest.next() {
        match a.as_str() {
            "--tokens" => tokens = num("--tokens", rest.next())? as usize,
            "--prompt" => prompts.push(rest.next().ok_or("--prompt needs text")?.as_str()),
            "--rows" => match num("--rows", rest.next())? {
                0 => return Err("--rows must be a positive integer".into()),
                n => rows = Some(n as usize),
            },
            "--prompts" => file = Some(Path::new(rest.next().ok_or("--prompts needs a file")?)),
            "--samples" => match num("--samples", rest.next())? {
                0 => return Err("--samples must be a positive integer".into()),
                n => samples = Some(n as usize),
            },
            "-o" => out = Some(Path::new(rest.next().ok_or("-o needs a file")?)),
            _ if o.parse(a, &mut rest)? => {}
            _ => return Err(unknown_option("sample", a)),
        }
    }
    let file = match file {
        Some(_) if !prompts.is_empty() => {
            return Err("--prompts reads the prompts from a file, so it takes no --prompt".into());
        }
        Some(path) => Some(PromptFile {
            path,
            samples: samples.unwrap_or(1),
            out,
        }),
        None if samples.is_some() || out.is_some() => {
            return Err("--samples and -o are for --prompts FILE".into());
        }
        None => None,
    };
    o.prompt = prompts.first().copied();
    let load = o.load.ok_or("sample needs --load FILE")?;
    let weights = o.sampling_weights(m);
    o.pick_backend(false);
    let t = o.trainer(path, src, m, false)?;
    if let Some(file) = file {
        return sample_prompts(&o, &t, load, weights, tokens, rows, &file);
    }
    if prompts.len() > 1 || rows.is_some() {
        return sample_rows(&o, &t, load, weights, &prompts, tokens, rows);
    }
    let s = o.sampling(&t, tokens);
    t.check_sampling(&s)?;
    if let Err(e) = &t.kv {
        eprintln!(
            "note: this model has no KV cache, so every token runs the whole forward model: {e}"
        );
    }
    let params = open_params(&t, load)?;
    let text = if o.backend != Some(Backend::Interp) {
        // The params go straight into the sampler's memory.
        t.sample_from(&o.build_sampler(&t, weights)?, params, &s)?
    } else {
        t.sample(&interp_env(&o, &t, params, weights)?, &s)?
    };
    println!("{}{text}", s.prompt);
    Ok(())
}

/// The most rows that `frugl sample` runs at once without `--rows`.
const SAMPLE_ROWS: usize = 16;

/// `frugl sample` with several prompts or `--rows`: generates the texts
/// several at once, each in a row of the model with its own KV cache, and
/// prints them in the order of the prompts with a line `---` between
/// them. Text `k` draws with seed `--seed + k`.
fn sample_rows(
    o: &Common,
    t: &frugl_train::Trainer,
    load: &Path,
    weights: frugl_train::Weights,
    prompts: &[&str],
    tokens: usize,
    rows: Option<usize>,
) -> Result<(), String> {
    let first = o.sampling(t, tokens);
    let mut all = vec![first.clone()];
    for (k, p) in prompts.iter().enumerate().skip(1) {
        all.push(frugl_train::Sampling {
            prompt: p.to_string(),
            seed: o.seed + k as u64,
            ..first.clone()
        });
    }
    for s in &all {
        t.check_sampling(s)?;
    }
    let rows = rows.unwrap_or(all.len().min(SAMPLE_ROWS));
    let params = open_params(t, load)?;
    let texts = with_rows(o, t, params, weights, rows, |model| match model {
        Rows::Compiled(sampler, params) => t.sample_rows_from(sampler, params, o.seed, &all),
        Rows::Interp(env) => t.sample_rows(env, &all, rows),
    })?;
    for (k, (s, text)) in all.iter().zip(texts).enumerate() {
        if k > 0 {
            println!("---");
        }
        println!("{}{text}", s.prompt);
    }
    Ok(())
}

/// A model that samples several rows at once, as [`with_rows`] gives it.
enum Rows<'a> {
    /// A compiled sampler and the params to load into it.
    Compiled(&'a frugl_train::Sampler, frugl_train::Params),
    /// The interpreter with the params.
    Interp(&'a Env<f32>),
}

/// The params of the file `load`. Notes those that it does not hold.
fn open_params(t: &frugl_train::Trainer, load: &Path) -> Result<frugl_train::Params, String> {
    let params = t.open_from(load)?;
    if let Some(line) = missing_line(t, &params) {
        eprintln!("note: {line}");
    }
    Ok(params)
}

/// The environment of the interpreter with `params`. It computes in f32 on
/// the values that the compiled models would hold.
fn interp_env(
    o: &Common,
    t: &frugl_train::Trainer,
    params: frugl_train::Params,
    weights: frugl_train::Weights,
) -> Result<Env<f32>, String> {
    let mut params = params.read()?;
    t.store_weights(&mut params, weights);
    t.start_env::<f32>(frugl_train::RunOptions {
        from: Some(params),
        seed: o.seed,
        ..Default::default()
    })
}

/// Runs `f` with the logits of a model of one row with `params` and whether
/// it keeps a KV cache.
fn with_logits<R>(
    o: &Common,
    t: &frugl_train::Trainer,
    params: frugl_train::Params,
    weights: frugl_train::Weights,
    f: impl FnOnce(&mut frugl_train::Logits, bool) -> Result<R, String>,
) -> Result<R, String> {
    if o.backend != Some(Backend::Interp) {
        t.with_sampler(&o.build_sampler(t, weights)?, params, o.seed, f)
    } else {
        t.with_env(&interp_env(o, t, params, weights)?, f)
    }
}

/// Runs `f` with a sampler of `rows` rows and `params`, or with
/// `--backend interp`, with the params in the interpreter.
fn with_rows<R>(
    o: &Common,
    t: &frugl_train::Trainer,
    params: frugl_train::Params,
    weights: frugl_train::Weights,
    rows: usize,
    f: impl FnOnce(Rows) -> Result<R, String>,
) -> Result<R, String> {
    if t.one_row() && rows > 1 {
        eprintln!("note: this model is recurrent, so it samples one text after another");
    }
    if o.backend != Some(Backend::Interp) {
        let opts = o.c_options();
        let sampler =
            t.build_row_sampler(&opts, o.device(), weights, rows, || o.compiling(&opts))?;
        f(Rows::Compiled(&sampler, params))
    } else {
        f(Rows::Interp(&interp_env(o, t, params, weights)?))
    }
}

/// Draws a reply to every prompt of `all`, `rows` at once. Gives `each` the
/// replies of a group of rows as soon as they are done.
fn reply_rows(
    o: &Common,
    t: &frugl_train::Trainer,
    params: frugl_train::Params,
    weights: frugl_train::Weights,
    rows: usize,
    all: &[frugl_train::TokenSampling],
    each: impl FnMut(Vec<frugl_train::Sampled>) -> Result<(), String>,
) -> Result<(), String> {
    with_rows(o, t, params, weights, rows, |model| match model {
        Rows::Compiled(sampler, params) => t.sample_tokens_from(sampler, params, o.seed, all, each),
        Rows::Interp(env) => t.sample_tokens(env, all, rows, each),
    })
}

/// The prompts of `frugl sample --prompts FILE`, how many replies to draw
/// for each and where to write them.
struct PromptFile<'a> {
    path: &'a Path,
    samples: usize,
    /// `-o FILE`, or else stdout.
    out: Option<&'a Path>,
}

/// `frugl sample --prompts FILE`: draws `file.samples` replies of up to
/// `tokens` tokens to each prompt of the file, written as the chat
/// template of the tokenizer writes it, several at once in rows of the
/// model. Writes one JSON line for each reply, in order, a group of rows
/// at a time, and says on stderr how many are done. Reply `k`, counted
/// over all prompts, draws with seed `--seed + k`.
fn sample_prompts(
    o: &Common,
    t: &frugl_train::Trainer,
    load: &Path,
    weights: frugl_train::Weights,
    tokens: usize,
    rows: Option<usize>,
    file: &PromptFile,
) -> Result<(), String> {
    use std::io::Write;
    let (Some(tk_path), Some(tk)) = (o.tokenizer, t.tokenizer()) else {
        return Err(
            "--prompts needs --tokenizer with the tokenizer.json of an instruct model".into(),
        );
    };
    let template = frugl_train::Template::find(tk_path, tk)?;
    let stops = template.stops(tk)?;
    let prompts = frugl_train::read_prompts(file.path)?;
    let context = t.shape[1];
    let mut all = Vec::new();
    for p in &prompts {
        let at = |e: String| format!("{}:{}: {e}", file.path.display(), p.line);
        let (prompt, _) = template.tokens(tk, &p.messages, &[], true).map_err(at)?;
        if prompt.len() >= context {
            return Err(at(format!(
                "the prompt has {} tokens, which leaves no room for a reply in the context of \
                 {context} tokens. Make it shorter or set a larger T in the program",
                prompt.len()
            )));
        }
        for _ in 0..file.samples {
            all.push(frugl_train::TokenSampling {
                prompt: prompt.clone(),
                tokens,
                temperature: o.temperature,
                seed: o.seed + all.len() as u64,
                stops: stops.clone(),
            });
        }
    }
    // Open the output before the long part, so that a bad path fails first.
    let mut out: Box<dyn std::io::Write> = match file.out {
        Some(path) => {
            let f = std::fs::File::create(path).map_err(|e| file_error(path, &e))?;
            Box::new(std::io::BufWriter::new(f))
        }
        None => Box::new(std::io::BufWriter::new(std::io::stdout().lock())),
    };
    let to = |e: std::io::Error| match file.out {
        Some(path) => file_error(path, &e),
        None => format!("stdout: {}", frugl_train::io_message(&e)),
    };
    // Each group of rows is written as soon as it is done, so a run that
    // stops keeps the replies before it.
    let (total, mut done) = (all.len(), 0);
    let each = |group: Vec<frugl_train::Sampled>| {
        for reply in &group {
            let (s, p) = (&all[done], &prompts[done / file.samples]);
            let line = reply_line(p, done % file.samples, s, reply, tk);
            writeln!(out, "{line}").map_err(to)?;
            done += 1;
        }
        out.flush().map_err(to)?;
        eprintln!("sampled {done} of {total} replies");
        Ok(())
    };
    let rows = rows.unwrap_or(all.len().min(SAMPLE_ROWS));
    reply_rows(o, t, open_params(t, load)?, weights, rows, &all, each)
}

/// The JSON line of reply `k` to prompt `p`, which drew `reply` for `s`:
/// the prompt's line in its file and `id` if it has one, `k`, the seed,
/// why the reply ended (`stop` at a token that ends it, which it leaves
/// out, or `length`), its text and its tokens.
fn reply_line(
    p: &frugl_train::Prompt,
    k: usize,
    s: &frugl_train::TokenSampling,
    reply: &frugl_train::Sampled,
    tk: &frugl_train::Tokenizer,
) -> String {
    use frugl_train::json::{Json, quote};
    let id = match &p.id {
        Some(Json::Str(id)) => format!(",\"id\":{}", quote(id)),
        Some(Json::Num(id)) => format!(",\"id\":{id}"),
        _ => String::new(),
    };
    let end = match reply.stop {
        frugl_train::Stop::Token(_) => "stop",
        frugl_train::Stop::Length => "length",
    };
    let tokens: Vec<String> = reply.tokens.iter().map(u32::to_string).collect();
    format!(
        r#"{{"line":{}{id},"try":{k},"seed":{},"end":"{end}","text":{},"tokens":[{}]}}"#,
        p.line,
        s.seed,
        quote(&tk.decode_after(&s.prompt, &reply.tokens)),
        tokens.join(",")
    )
}

/// The temperature of `frugl chat`. Small instruct models write better
/// replies when they take the likely tokens.
const CHAT_TEMPERATURE: f64 = 0.2;

/// The context of `frugl chat` with a model directory.
const CHAT_CONTEXT: usize = 1024;

/// `frugl chat`: a conversation with the model of a Hugging Face directory
/// or of a program, one message a line of stdin.
fn chat(path: &str, args: &[String]) -> Result<(), String> {
    let mut o = Common::new();
    o.temperature = CHAT_TEMPERATURE;
    let (mut tokens, mut system, mut context) = (512, None, None);
    let (mut images, mut image_tokens) = (Vec::new(), pictures::TOKENS);
    let mut rest = args.iter();
    while let Some(a) = rest.next() {
        if o.parse(a, &mut rest)? {
            continue;
        }
        match a.as_str() {
            "--tokens" => match num("--tokens", rest.next())? {
                0 => return Err("--tokens must be a positive integer".into()),
                n => tokens = n as usize,
            },
            "--image" => {
                let file = Path::new(rest.next().ok_or("--image needs a file")?);
                images.push((file, pictures::read(file)?));
            }
            "--image-tokens" => image_tokens = parse_image_tokens(rest.next())?,
            "--system" => system = Some(rest.next().ok_or("--system needs text")?.clone()),
            "--context" => match num("--context", rest.next())? {
                0 => return Err("--context must be a positive integer".into()),
                n => context = Some(n as usize),
            },
            _ => return Err(unknown_option("chat", a)),
        }
    }
    // A program that learned from text reads its characters from the data.
    let instruct = o.tokenizer.is_some() || !path.ends_with(".frugl");
    if o.prompt.is_some() || o.data.is_some() && instruct {
        return Err(
            "frugl chat reads the messages from stdin and takes no --prompt or --data".into(),
        );
    }
    let path = &hub::local(path, hub::Need::Model)?;
    o.pick_backend(false);
    let shows = !images.is_empty();
    if shows && Path::new(path).is_dir() {
        context = context.or(Some(4 * image_tokens));
    }
    let most = if shows { image_tokens } else { 0 };
    let m = ChatModel::find("chat", path, &o, context, most, true)?;
    let eyes = m.eyes;
    // Before the text model is in memory.
    let mut seen = Vec::new();
    if shows {
        let eyes = eyes.as_ref().map_err(String::clone)?;
        for (file, picture) in images {
            seen.push(look(eyes, file, picture)?);
        }
    }
    o.load = Some(&m.load);
    o.tokenizer = m.tokenizer.as_deref();
    let weights = o.sampling_weights(&m.module);
    let t = o.trainer(&m.program, &m.src, &m.module, false)?;
    let template = match (&m.tokenizer, t.tokenizer()) {
        (Some(p), Some(tk)) => Some(frugl_train::Template::find(p, tk)?),
        _ => None,
    };
    let params = open_params(&t, &m.load)?;
    let (temperature, seed, device) = (o.temperature, o.seed, o.device());
    let mut dialog: Box<dyn partner::Partner> = match &template {
        Some(template) => {
            Box::new(t.dialog(template, system, temperature, seed, tokens, device)?)
        }
        None if system.is_some() => {
            return Err("--system is for an instruct model, this AI learned from text".into());
        }
        None => {
            let answers = t.answers(temperature, seed, tokens, device)?;
            if std::io::IsTerminal::is_terminal(&std::io::stdin()) {
                eprintln!(
                    "This AI knows what its text taught it and no more. Ask it something from \
                     there, such as: {}",
                    answers.first()
                );
            }
            Box::new(answers)
        }
    };
    for picture in seen {
        dialog.show(picture)?;
    }
    let show = |file: &Path| {
        let eyes = eyes.as_ref().map_err(String::clone)?;
        look(eyes, file, pictures::read(file)?)
    };
    let run = |logits: &mut frugl_train::Logits, cache: bool| {
        if !cache {
            eprintln!(
                "note: this model has no KV cache, so every token runs the whole forward model"
            );
        }
        talk(&mut *dialog, logits, cache, t.shape[1], &show)
    };
    with_logits(&o, &t, params, weights, run)
}

/// What the text model reads for `picture`, from `file`. Says so if it was
/// made smaller.
fn look(
    eyes: &pictures::Eyes,
    file: &Path,
    picture: frugl_train::Rgb,
) -> Result<std::sync::Arc<frugl_train::Picture>, String> {
    let at = |e| format!("{}: {e}", file.display());
    let (picture, note) = eyes.fit(picture).map_err(at)?;
    if let Some(note) = note {
        eprintln!("note: {}", at(note));
    }
    eprintln!("reading {}...", file.display());
    eyes.see(&picture).map_err(at)
}

/// Ends this process when stdin closes. A program that holds the other end
/// cannot leave this one behind, even if it is killed.
fn stop_with_stdin() {
    std::thread::spawn(|| {
        let _ = std::io::copy(&mut std::io::stdin(), &mut std::io::sink());
        std::process::exit(0);
    });
}

/// The port of `frugl serve`.
const SERVE_PORT: u16 = 8080;

/// `frugl serve`: OpenAI's chat completions API on 127.0.0.1 with the
/// model of a Hugging Face directory or of a program.
fn serve(path: &str, args: &[String]) -> Result<(), String> {
    let mut o = Common::new();
    o.temperature = CHAT_TEMPERATURE;
    let (mut port, mut context, mut budget) = (SERVE_PORT, None, None);
    // Pictures take memory, so only a server that is asked to reads them.
    let mut image_tokens = 0;
    let mut draw = frugl_train::Draw::new(o.temperature, 0);
    let mut with_stdin = false;
    let mut rest = args.iter();
    while let Some(a) = rest.next() {
        if o.parse(a, &mut rest)? {
            continue;
        }
        match a.as_str() {
            "--port" => {
                let v = rest.next().ok_or("--port needs a number")?;
                port = v.parse().map_err(|_| format!("bad --port `{v}`"))?;
            }
            "--context" => match num("--context", rest.next())? {
                0 => return Err("--context must be a positive integer".into()),
                n => context = Some(n as usize),
            },
            "--image-tokens" => image_tokens = parse_image_tokens(rest.next())?,
            "--budget" => budget = Some(parse_budget(rest.next())?),
            "--stop-with-stdin" => with_stdin = true,
            "--top-k" => draw.top_k = num("--top-k", rest.next())? as usize,
            "--top-p" => draw.top_p = fraction("--top-p", rest.next())?,
            "--min-p" => draw.min_p = fraction("--min-p", rest.next())?,
            _ => return Err(unknown_option("serve", a)),
        }
    }
    if with_stdin {
        stop_with_stdin();
    }
    draw.temperature = o.temperature;
    draw.check()
        .map_err(|e| format!("{e}, see `frugl help serve`"))?;
    if o.prompt.is_some() || o.data.is_some() {
        return Err(
            "frugl serve reads the messages from requests and takes no --prompt or --data".into(),
        );
    }
    o.pick_backend(false);
    o.check_backend()?;
    // Before loading the weights, pick what fits or refuse the model. A
    // model given by its id is refused before its weights download.
    let mut fitted = None;
    let arg = path;
    let path = &hub::local_checked(path, hub::Need::Model, |dir| {
        fitted = Some(fit_serving(dir, &o, context, budget, image_tokens, false)?);
        Ok(())
    })?;
    let (m, chunk, notes) = match fitted {
        Some(f) => f,
        None => fit_serving(path, &o, context, budget, image_tokens, true)?,
    };
    let weights = o.sampling_weights(&m.module);
    o.load = Some(&m.load);
    let tokenizer = (m.tokenizer.as_deref()).expect("only frugl chat runs without a tokenizer");
    o.tokenizer = Some(tokenizer);
    let mut t = o.trainer(&m.program, &m.src, &m.module, false)?;
    t.set_kv(&m.module, chunk, o.device().kv_cache())?;
    let tk = t.tokenizer().unwrap();
    let template = frugl_train::Template::find(tokenizer, tk)?;
    let stops = template.stops(tk)?;
    eprintln!("{notes}");
    let listener = std::net::TcpListener::bind(("127.0.0.1", port)).map_err(|e| {
        let hint = match e.kind() {
            std::io::ErrorKind::AddrInUse => {
                ". Pick another port with --port N, or any free one with --port 0"
            }
            _ => "",
        };
        format!("127.0.0.1:{port}: {}{hint}", frugl_train::io_message(&e))
    })?;
    let port = listener.local_addr().map_or(port, |a| a.port());
    let params = t.open_from(&m.load)?;
    if let Some(line) = missing_line(&t, &params) {
        eprintln!("note: {line}");
    }
    let named = Path::new(path)
        .canonicalize()
        .unwrap_or_else(|_| path.into());
    // A model given by its id has the id's name, though Hugging Face's
    // cache names its directory by a commit.
    let id = match named.is_dir() {
        _ if path != arg => Path::new(arg).file_name(),
        true => named.file_name(),
        false => named.file_stem(),
    };
    let model = serve::Model {
        id: id.map_or("frugl".into(), |n| n.to_string_lossy().into_owned()),
        tk,
        template: &template,
        stops,
        draw,
        seed: o.seed,
        // A program sets its own context.
        longest: match named.is_dir() {
            true => longest_context(path)?.unwrap_or(usize::MAX),
            false => t.shape[1],
        },
        eyes: m.eyes,
    };
    let mut context = t.context(o.device());
    let run = |logits: &mut frugl_train::Logits, cache: bool| {
        if !cache {
            eprintln!(
                "note: this model has no KV cache, so every token runs the whole forward model"
            );
        }
        eprintln!(
            "serving {} at http://127.0.0.1:{port}/v1, Ctrl-C stops it",
            model.id
        );
        serve::serve(&listener, &model, &mut context, logits, cache)
    };
    if o.backend != Some(Backend::Interp) {
        let sampler = o.build_sampler(&t, weights)?;
        t.with_sampler(&sampler, params, o.seed, run)
    } else {
        let mut params = params.read()?;
        t.store_weights(&mut params, weights);
        let start = frugl_train::RunOptions {
            from: Some(params),
            seed: o.seed,
            ..Default::default()
        };
        t.with_env(&t.start_env::<f32>(start)?, run)
    }
}

/// The model that `frugl serve` runs, the tokens its prefill reads at once
/// and what to say about them. A model directory without `--context` gets
/// the longest context of [`fit::contexts`] that fits in `budget`, or in
/// [`serve_budget`] without one, with pictures of up to `image_tokens` tokens
/// if the model reads them. Fails if the model does not fit. A model
/// directory needs its weights only if `need_weights`.
fn fit_serving(
    path: &str,
    o: &Common,
    context: Option<usize>,
    budget: Option<Option<u64>>,
    image_tokens: usize,
    need_weights: bool,
) -> Result<(ChatModel, usize, String), String> {
    let device = o.device();
    let budget = budget.map_or_else(|| serve_budget(device), fit::Budget::given);
    let limit = budget.limit;
    let dir = Path::new(path).is_dir();
    // A program has its own context and takes none.
    let find = |t: usize| {
        let context = if dir { Some(t) } else { context };
        ChatModel::find("serve", path, o, context, image_tokens, need_weights)
    };
    let plan = |m: &ChatModel, w: frugl_train::Weights, chunk: usize| {
        frugl_train::plan_sampling_by(&m.module, device.target(), w, chunk, device.kv_cache())
            .map_err(|e| format!("{}: {e}", m.program))
    };
    // What reading pictures takes next to the text model with `t` tokens.
    let first = find(context.unwrap_or(fit::SHORTEST))?;
    let weights = o.sampling_weights(&first.module);
    let eyes = first.eyes.ok();
    let reading = eyes.as_ref().map_or(Ok(0), pictures::Eyes::memory)?;
    let seeing = |t: usize| reading + eyes.as_ref().map_or(0, |e| e.vectors(t));
    let bytes =
        |w, t: usize, chunk: usize| Ok(plan(&find(t)?, w, chunk)?.total_bytes() + seeing(t));
    let (contexts, longest) = match context {
        Some(t) => (vec![t], None),
        None if dir => {
            let longest = longest_context(path)?;
            let most = match (longest, limit) {
                (Some(n), Some(_)) => n,
                (n, _) => n.map_or(fit::UNKNOWN, |n| n.min(fit::UNKNOWN)),
            };
            (fit::contexts(most), Some(longest))
        }
        None => {
            let p = plan(&find(0)?, weights, fit::SHORTEST)?;
            (vec![p.context], None)
        }
    };
    let fitted = fit::pick(&contexts, limit, |t, chunk| bytes(weights, t, chunk))?;
    let (t, chunk) = fitted.unwrap_or((contexts[contexts.len() - 1], fit::SHORTEST));
    let m = find(t)?;
    let p = plan(&m, weights, chunk)?;
    let (mut summary, total) = (p.summary(), p.total_bytes() + seeing(t));
    if seeing(t) > 0 {
        let sizes = [seeing(t), total].map(frugl_plan::fmt_bytes);
        summary += &format!(". With {} to read pictures it takes {}", sizes[0], sizes[1]);
    }
    let Some(b) = limit.filter(|_| fitted.is_none()) else {
        let fits = limit.map_or(String::new(), |b| format!(", fits in {}", budget.text(b)));
        let mut notes = format!("memory plan: {summary}{fits}");
        if let Some(longest) = longest {
            let why = fit::why(t, longest, limit.is_some());
            notes = format!("context: {t} tokens, {why}. --context T sets it\n{notes}");
        }
        return Ok((m, chunk, notes));
    };
    let even = match longest {
        Some(_) => format!(" even with a context of {t} tokens"),
        None => String::new(),
    };
    // Only a context that the user set can be shorter.
    let shorter = match context {
        Some(t) if dir => fit::halves(t),
        _ => Vec::new(),
    };
    let mut s = format!(
        "the model does not fit in {}{even}: {summary}, over by {}",
        budget.text(b),
        frugl_plan::fmt_bytes(total - b)
    );
    s += &fit::smaller(b, t, &shorter, weights, bytes)?;
    if seeing(t) > 0 && total - seeing(t) <= b {
        s += "\n  without --image-tokens it fits, and reads no pictures";
    }
    if total <= budget.most {
        s += "\n  --budget SIZE sets another limit";
    }
    Err(s)
}

/// The most tokens that the model in directory `dir` takes, if its config
/// says so.
fn longest_context(dir: &str) -> Result<Option<usize>, String> {
    let config = Path::new(dir).join("config.json");
    frugl_train::hf_longest(&model_config("serve", &config)?)
        .map_err(|e| format!("{}: {e}", config.display()))
}

/// The number `v` of option `name`, from 0 to 1.
fn fraction(name: &str, v: Option<&String>) -> Result<f64, String> {
    let v = v.ok_or_else(|| format!("{name} needs a value"))?;
    v.parse()
        .ok()
        .filter(|p| (0.0..=1.0).contains(p))
        .ok_or_else(|| format!("bad {name} `{v}`, it must be from 0 to 1"))
}

/// The memory that `frugl serve` fits a model in on `device` without
/// `--budget`. On a CUDA GPU it is [`fit::Budget::cuda`]. Elsewhere it is 3/4 of
/// this computer's memory, or on a Mac's GPU its largest buffer if that is
/// less, since a larger plan does not run there.
fn serve_budget(device: Device) -> fit::Budget {
    if device == Device::Cuda {
        return match frugl_train::cuda_memory() {
            Ok((free, _)) => fit::Budget::cuda(free),
            Err(e) => {
                eprintln!("note: {e}, so frugl cannot check that the model fits on the GPU");
                fit::Budget::given(None)
            }
        };
    }
    let buffer = match device {
        Device::Metal => frugl_train::metal_max_buffer().ok(),
        _ => None,
    };
    match (memory_bytes(), buffer) {
        (m, Some(n)) if m.is_none_or(|m| n < m / 4 * 3) => fit::Budget {
            limit: Some(n),
            whence: " (the largest buffer of this Mac's GPU)".into(),
            most: n,
        },
        (Some(m), _) => fit::Budget {
            limit: Some(m / 4 * 3),
            whence: format!(" (3/4 of this computer's {})", frugl_plan::fmt_bytes(m)),
            most: buffer.map_or(m, |n| n.min(m)),
        },
        (None, _) => fit::Budget::given(None),
    }
}

/// The bytes of memory of this computer, if frugl can tell.
fn memory_bytes() -> Option<u64> {
    #[cfg(target_os = "macos")]
    {
        unsafe extern "C" {
            fn sysctlbyname(
                name: *const std::ffi::c_char,
                old: *mut std::ffi::c_void,
                old_len: *mut usize,
                new: *const std::ffi::c_void,
                new_len: usize,
            ) -> std::ffi::c_int;
        }
        let mut bytes = 0u64;
        let mut len = std::mem::size_of::<u64>();
        // SAFETY: hw.memsize is a u64, and `len` is the size of `bytes`.
        let rc = unsafe {
            sysctlbyname(
                c"hw.memsize".as_ptr(),
                (&raw mut bytes).cast(),
                &mut len,
                std::ptr::null(),
                0,
            )
        };
        (rc == 0).then_some(bytes)
    }
    #[cfg(windows)]
    {
        windows::memory_bytes()
    }
    #[cfg(not(any(target_os = "macos", windows)))]
    {
        let info = std::fs::read_to_string("/proc/meminfo").ok()?;
        let line = info.lines().find_map(|l| l.strip_prefix("MemTotal:"))?;
        let kib: u64 = line.trim().strip_suffix("kB")?.trim().parse().ok()?;
        Some(kib * 1024)
    }
}

/// The bytes of `config`, the config.json of a model directory, for
/// command `cmd`.
fn model_config(cmd: &str, config: &Path) -> Result<Vec<u8>, String> {
    std::fs::read(config).map_err(|e| {
        format!(
            "{}: {}. frugl {cmd} takes a Hugging Face model's directory or a .frugl program",
            config.display(),
            frugl_train::io_message(&e)
        )
    })
}

/// Why a program is shown no pictures.
const PROGRAM_READS_TEXT: &str = "a .frugl program reads only text. Give the id or the directory \
                                  of a model that reads pictures";

/// The model of `frugl chat` and `frugl serve`: the program of a Hugging
/// Face model's directory and its params and tokenizer, or a program with
/// `--load` and `--tokenizer`.
struct ChatModel {
    program: String,
    src: String,
    module: Module,
    load: std::path::PathBuf,
    /// `None` for a program that learned from text, which only `frugl chat`
    /// takes.
    tokenizer: Option<std::path::PathBuf>,
    /// What reads pictures for it, or why it reads none.
    eyes: Result<pictures::Eyes, String>,
}

impl ChatModel {
    /// The model at `path` for command `cmd`, which sees `context` tokens
    /// if it is a model directory. It reads pictures of up to `image_tokens`
    /// tokens if the model can, unless that is 0. The directory must have the
    /// weights if `need_weights`.
    fn find(
        cmd: &str,
        path: &str,
        o: &Common,
        context: Option<usize>,
        image_tokens: usize,
        need_weights: bool,
    ) -> Result<ChatModel, String> {
        let dir = Path::new(path);
        // A model directory gives the program, the params and the tokenizer.
        let (program, src, load, tokenizer, eyes);
        if dir.is_dir() {
            let config = dir.join("config.json");
            let bytes = model_config(cmd, &config)?;
            let index = dir.join("model.safetensors.index.json");
            let sharded = index.exists() && !dir.join("model.safetensors").exists();
            let new = frugl_train::NewOptions {
                batch: 1,
                context: context.unwrap_or(CHAT_CONTEXT),
                file: "chat.frugl".into(),
                sharded,
                lora: None,
                tune: frugl_train::Tune::Text,
            };
            let weights = if sharded {
                index
            } else {
                dir.join("model.safetensors")
            };
            let (flag, without) = match cmd {
                "chat" => ("--image", "it runs without --image FILE"),
                _ => (
                    "--image-tokens",
                    "it was started without --image-tokens N. --image-tokens 1024 reads \
                     pictures of up to about a megapixel",
                ),
            };
            let vision = frugl_train::Vision::new(&bytes).and_then(|v| match image_tokens {
                0 => Err(format!("this frugl {cmd} reads no pictures, as {without}")),
                _ => Ok(v),
            });
            // The interpreter keeps every value of the vision model in memory.
            if vision.is_ok() && o.backend == Some(Backend::Interp) {
                return Err(format!(
                    "this frugl {cmd} runs in the interpreter, which reads no pictures. Use \
                     --backend c, metal or cuda, or leave out {flag}"
                ));
            }
            src = match vision {
                Ok(_) => frugl_train::hf_image_program(&bytes, &new),
                Err(_) => frugl_train::hf_program(&bytes, &new),
            }
            .map_err(|e| format!("{}: {e}", config.display()))?;
            eyes = vision.map(|vision| pictures::Eyes {
                vision,
                weights: weights.clone(),
                most: image_tokens,
                opts: o.c_options(),
                device: Some(o.device()),
            });
            program = dir.join("chat.frugl").display().to_string();
            load = o.load.map_or(weights, Path::to_path_buf);
            let file = o
                .tokenizer
                .map_or(dir.join("tokenizer.json"), Path::to_path_buf);
            let template = ["chat_template.jinja", "tokenizer_config.json"]
                .iter()
                .any(|f| file.with_file_name(f).exists());
            let missing: Vec<&str> = [
                (
                    !need_weights || o.load.is_some() || load.exists(),
                    "model.safetensors",
                ),
                (o.tokenizer.is_some() || file.exists(), "tokenizer.json"),
                (template, "tokenizer_config.json"),
            ]
            .iter()
            .filter_map(|&(found, f)| (!found).then_some(f))
            .collect();
            if !missing.is_empty() {
                return Err(format!(
                    "{path} has no {}. frugl {cmd} needs these files from the model's Hugging \
                     Face page: {}. Weights split across several files need \
                     model.safetensors.index.json and every file it names",
                    missing.join(" and no "),
                    MODEL_FILES.join(", ")
                ));
            }
            tokenizer = Some(file);
        } else {
            if !path.ends_with(".frugl") {
                return Err(format!(
                    "frugl {cmd} takes a Hugging Face model's directory or a .frugl program, got `{path}`"
                ));
            }
            if context.is_some() {
                return Err(
                    "--context is for a model directory, a program sets its context with T".into(),
                );
            }
            src = std::fs::read_to_string(path).map_err(|e| file_error(dir, &e))?;
            program = path.to_string();
            eyes = Err(PROGRAM_READS_TEXT.into());
            load = o
                .load
                .ok_or_else(|| format!("{cmd} needs --load FILE with a program"))?
                .to_path_buf();
            tokenizer = o.tokenizer.map(Path::to_path_buf);
        }
        let module = match frugl_front::compile(&src) {
            Ok(m) if m.train.is_some() => m,
            Ok(_) => return Err(format!("`{program}` has no train block")),
            Err(errs) => {
                eprint!("{}", frugl_front::render_all(&errs, &program, &src));
                return Err(format!("could not compile `{program}`"));
            }
        };
        let text = || {
            let train = module.train.as_ref()?;
            let file = o.data.unwrap_or(Path::new(&train.data[0].1));
            file.extension().filter(|e| *e == "txt")
        };
        if tokenizer.is_none() && (cmd != "chat" || text().is_none()) {
            return Err(format!(
                "{cmd} needs --tokenizer with the tokenizer.json of an instruct model"
            ));
        }
        Ok(ChatModel {
            program,
            src,
            module,
            load,
            tokenizer,
            eyes,
        })
    }
}

/// Reads messages from stdin, a line each, and writes the replies of
/// `dialog` to stdout as they come. `look` reads the pictures to show. At a
/// terminal it shows a prompt and how to stop. From a pipe a message that
/// gets no answer, such as one too long for the model, gets an empty line
/// and the error is returned after the last message.
fn talk(
    dialog: &mut dyn partner::Partner,
    logits: &mut frugl_train::Logits,
    cache: bool,
    context: usize,
    look: &dyn Fn(&Path) -> Result<std::sync::Arc<frugl_train::Picture>, String>,
) -> Result<(), String> {
    use std::io::{BufRead, IsTerminal, Write};
    let stdin = std::io::stdin();
    let terminal = stdin.is_terminal();
    let mut out = std::io::stdout();
    let io = |e: std::io::Error| format!("stdout: {}", frugl_train::io_message(&e));
    if terminal {
        eprintln!(
            "Type a message and press Enter. /reset starts over, /exit or Ctrl-D ends the chat."
        );
    }
    let mut lines = stdin.lock().lines();
    let (mut at, mut asked, mut unanswered) = (0, 0, Vec::new());
    loop {
        if terminal {
            print!("> ");
            out.flush().map_err(io)?;
        }
        let Some(line) = lines.next() else { break };
        let line = line.map_err(|e| format!("stdin: {}", frugl_train::io_message(&e)))?;
        at += 1;
        let line = line.trim();
        match line {
            "" => continue,
            "/exit" => break,
            "/reset" => {
                dialog.reset();
                continue;
            }
            _ => {}
        }
        if let Some(file) = line.strip_prefix("/image ") {
            let shown = look(&pictures::typed_path(file)).and_then(|p| dialog.show(p));
            match shown {
                Ok(()) => continue,
                Err(e) if terminal => {
                    eprintln!("error: {e}");
                    continue;
                }
                Err(e) => return Err(e),
            }
        }
        asked += 1;
        let mut wrote = false;
        let mut write = |s: &str| {
            wrote |= !s.is_empty();
            print!("{s}");
            let _ = out.flush();
        };
        let reply = match dialog.say(line, logits, cache, &mut write) {
            Ok(r) => r,
            // A message too long for the context ends no conversation.
            Err(e) if terminal => {
                eprintln!("error: {e}");
                continue;
            }
            // Nor the messages after it in a pipe. Its empty line keeps
            // each answer on the line of its message.
            Err(e) if !wrote => {
                eprintln!("error: line {at}: {e}");
                println!();
                unanswered.push(at);
                continue;
            }
            Err(e) => return Err(e),
        };
        println!();
        if reply.dropped > 0 {
            eprintln!(
                "note: the conversation is longer than the {context} tokens the model reads, \
                 so its {} oldest messages were left out",
                reply.dropped
            );
        }
        match reply.end {
            frugl_train::End::Context => eprintln!(
                "note: the reply stopped where the conversation filled the {context} tokens the model reads"
            ),
            frugl_train::End::Length => {
                eprintln!("note: the reply stopped at {} tokens", reply.tokens.len())
            }
            frugl_train::End::Stop => {}
        }
        if terminal {
            println!();
        }
    }
    if !unanswered.is_empty() {
        return Err(format!(
            "{} of {asked} messages got no answer (lines {})",
            unanswered.len(),
            first_lines(&unanswered)
        ));
    }
    Ok(())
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
