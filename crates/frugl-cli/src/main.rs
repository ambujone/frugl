use frugl_front::edit_distance;
use help::{COMMANDS, SHORT_USAGE, USAGE, command_usage, unknown_option};
use std::path::Path;
use std::process::ExitCode;

mod app;
mod build;
mod chat;
mod datafile;
mod detach;
mod export;
mod fit;
mod graph;
mod help;
mod http;
mod hub;
mod interrupt;
mod job;
mod kinds;
mod lock;
mod new;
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
        "new" => return new::new(path, &args[2..]),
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
                _ => export::export,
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
