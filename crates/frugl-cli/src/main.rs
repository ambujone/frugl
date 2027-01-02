use frugl_front::edit_distance;
use help::{COMMANDS, SHORT_USAGE, USAGE, command_usage};
use std::path::{Path, PathBuf};
use std::process::ExitCode;

/// Prints a note to the standard error, as [`frugl_train::printable`] writes
/// it. No full disk there ends a command.
macro_rules! eprint {
    ($($text:tt)*) => {{
        use std::io::Write;
        let text = frugl_train::printable(format_args!($($text)*));
        let _ = write!(std::io::stderr(), "{text}");
    }};
}

/// [`eprint`] with the end of the line.
macro_rules! eprintln {
    ($($text:tt)*) => {{
        use std::io::Write;
        let text = frugl_train::printable(format_args!($($text)*));
        let _ = writeln!(std::io::stderr(), "{text}");
    }};
}

mod agent;
mod app;
mod audit;
mod build;
mod chat;
mod chip;
mod choices;
#[cfg(target_os = "linux")]
mod curl;
mod datafile;
mod decided;
mod detach;
mod encode;
mod export;
mod fit;
mod fmt;
mod folder;
mod from_disk;
mod graph;
mod help;
mod http;
mod hub;
mod interrupt;
mod job;
mod kept;
mod kinds;
mod learns;
mod library;
mod lock;
mod lsp;
mod new;
mod options;
mod partner;
mod parts;
mod pictures;
mod plan;
mod predict;
mod predicted;
mod profile;
mod program;
mod right;
mod sample;
mod score;
mod seal;
mod serve;
mod sha256;
mod skill;
mod status;
mod table;
mod together;
mod train;
mod tune;
mod web;
#[cfg(windows)]
mod windows;
mod xlsx;

/// Training frees the params it starts from once they are in the step's
/// arena. This gives their memory back to the system.
#[global_allocator]
static ALLOC: frugl_train::MapLarge = frugl_train::MapLarge;

/// Rust ignores SIGPIPE, so printing to a closed pipe, as in
/// `frugl train ... | head`, would panic. With the default action the
/// process stops quietly instead. A file larger than `ulimit -f` allows ends
/// a process by default. Without that the write fails as on a full disk, so
/// a run can say so and save elsewhere.
#[cfg(unix)]
fn set_signals() {
    use interrupt::sys::{SIG_DFL, SIG_IGN, SIGPIPE, signal};
    const SIGXFSZ: i32 = 25;
    // SAFETY: `signal` is the C library's and both are valid handlers.
    unsafe {
        signal(SIGPIPE, SIG_DFL);
        signal(SIGXFSZ, SIG_IGN);
    }
}

/// What went wrong if `panic` is that of a `print!` that failed, as on a full
/// disk.
fn print_error(panic: &(dyn std::any::Any + Send)) -> Option<&str> {
    let text = panic.downcast_ref::<String>()?;
    let why = text.strip_prefix("failed printing to ")?;
    Some(why.split(" (os error").next().unwrap_or(why))
}

/// Keeps the text of a panic for a `print!` that failed to itself, since
/// [`deep`] makes an error of it.
fn quiet_print_errors() {
    let other = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |info| match print_error(info.payload()) {
        #[cfg(unix)]
        Some(why) if why.contains("Broken pipe") => end_on_closed_pipe(),
        Some(_) => {}
        None => other(info),
    }));
}

/// macOS sends SIGPIPE to the whole process, so the thread that printed may
/// go on and panic before the signal ends frugl. This ends it there.
#[cfg(unix)]
fn end_on_closed_pipe() {
    use interrupt::sys::{SIG_DFL, SIGPIPE, raise, signal};
    // SAFETY: both are the C library's and the handler is valid.
    unsafe {
        signal(SIGPIPE, SIG_DFL);
        raise(SIGPIPE);
    }
}

fn main() -> ExitCode {
    #[cfg(unix)]
    set_signals();
    #[cfg(target_os = "linux")]
    if std::env::args_os().nth(1).is_some_and(|a| a == "curl") {
        let args: Vec<_> = std::env::args_os().skip(2).collect();
        return ExitCode::from(curl::command(&args));
    }
    quiet_print_errors();
    detach::adopt();
    let args: Vec<String> = std::env::args().skip(1).collect();
    let last = folder::last_model(&args);
    let args = folder::files(args);
    if args.is_empty() {
        if app::was_clicked() {
            return app::by_click();
        }
        eprint!("{SHORT_USAGE}");
        return ExitCode::FAILURE;
    }
    let good = last.and_then(|_| folder::same_system(&args));
    match good.and_then(|_| deep(|| run(&args))) {
        Ok(()) => ExitCode::SUCCESS,
        Err(msg) => {
            interrupt::tell(&format!("error: {msg}"));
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
        ["help", ..] => {
            print!("{USAGE}");
            return Ok(());
        }
        ["--help" | "-h", ..] => {
            print!("{SHORT_USAGE}");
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
        let near = near.filter(|k| edit_distance(c, k) <= (c.len() / 2).min(2));
        let hint = match near {
            _ if ["label", "classify", "infer"].contains(&c.as_str()) => Some(&"predict"),
            near => near,
        };
        let hint = match hint {
            Some(k) => format!("did you mean `{k}`? "),
            None => String::new(),
        };
        return Err(format!(
            "unknown command `{c}`\n{hint}Run `frugl --help` for the commands"
        ));
    }
    // A command that was killed may have left one of its files half replaced.
    let dirs = args.iter().map(|a| {
        let file = frugl_train::followed(Path::new(a)).unwrap_or_default();
        match file.is_dir() {
            true => file,
            false => dir_of(&file).to_path_buf(),
        }
    });
    for dir in dirs.collect::<std::collections::BTreeSet<_>>() {
        frugl_train::finish_replacing(&dir);
    }
    command(args)
}

/// Runs the command whose name `args` start with.
fn command(args: &[String]) -> Result<(), String> {
    let rest = &args[1..];
    match args[0].as_str() {
        "app" => return app::command(rest),
        "parts" => return parts::parts(rest),
        "status" => return status::command(rest),
        "fmt" => return fmt::command(rest),
        "lsp" => return lsp::command(rest),
        "skill" => return skill::command(rest),
        // Without a model it says which one this computer can teach.
        "fit" if rest.first().is_none_or(|a| a.starts_with('-')) => {
            return fit::biggest::command(rest);
        }
        _ => {}
    }
    let (cmd, path) = match args {
        [c, p, ..] => (c.as_str(), p.as_str()),
        _ => {
            let c = &args[0];
            let what = match c.as_str() {
                "chat" | "serve" => "a Hugging Face model's id or directory, or a .frugl program",
                "download" => "a Hugging Face model's id",
                _ => "a file",
            };
            return Err(format!("`{c}` needs {what}, see `frugl help {c}`"));
        }
    };
    let found = match path.strip_prefix("ollama:") {
        Some(name) if cmd == "new" => Some(export::ollama::file(name)?.display().to_string()),
        _ => None,
    };
    let path = found.as_deref().unwrap_or(path);
    // A score of choices reads a model's directory or id too.
    let choices = cmd == "score" && args[2..].iter().any(|a| a == "--choices");
    let learns = cmd == "check" && learns::asked(&args[2..]);
    if let Err(e) = std::fs::metadata(path) {
        // These download a Hugging Face model given its id, once they have
        // read their options.
        let id =
            (matches!(cmd, "chat" | "serve" | "new" | "fit" | "download") || choices || learns)
                && hub::is_id(path);
        if !id || e.kind() != std::io::ErrorKind::NotFound {
            return Err(file_error(Path::new(path), &e)
                + &download_hint(cmd, path)
                + &first_run_hint(cmd, path));
        }
    }
    // Score, predict and the rest also take a folder of a model. Only train
    // needs the folder that `frugl new` writes.
    if cmd == "train"
        && Path::new(path).is_dir()
        && !Path::new(path).join(folder::PROGRAM).is_file()
    {
        return Err(format!(
            "{path} is a folder without a job. {}",
            folder_without_job(path)
        ));
    }
    match cmd {
        "encode" => return encode::encode(path, &args[2..]),
        "new" => return new::new(path, &args[2..]),
        "fit" => return fit::command(path, &args[2..]),
        "chat" => return chat::chat(path, &args[2..]),
        "serve" => return serve::command(path, &args[2..]),
        "download" => return hub::download(path, &args[2..]),
        "check" if learns => return learns::command(path, &args[2..]),
        "score" if choices => return score::choices::command(path, &args[2..]),
        _ => {}
    }
    let frugl = path.ends_with(".frugl");
    match cmd {
        "print" if args.len() > 2 => {
            Err(format!("print takes only one file, got `{}` too", args[2]))
        }
        "check" => graph::check(path, &args[2..]),
        "lower" => graph::lower(path, &args[2..]),
        "print" => graph::print(path),
        "grad" => graph::grad(path, &args[2..]),
        "run" => graph::run(path, &args[2..]),
        "plan" => plan::command(path, &args[2..]),
        "build" => build::command(path, &args[2..]),
        "train" | "audit" | "sample" | "score" | "predict" | "export" if frugl => {
            let (src, m) = program::program(path)?;
            let run = match cmd {
                "train" => train::train,
                "audit" => audit::audit,
                "sample" => sample::sample,
                "score" => score::command,
                "predict" => predict::command,
                _ => export::export,
            };
            run(path, &src, &m, &args[2..])
        }
        _ if job::is_data(path) && takes_job_folder(cmd) => Err(format!(
            "`{cmd}` needs a .frugl program, got `{path}`. Write the folder first:\n  {}",
            new_of_table(path)
        )),
        _ => Err(format!("`{cmd}` needs a .frugl program, got `{path}`")),
    }
}

/// Runs `work` on a stack that is deep enough for a program of long or nested
/// expressions, which a script may write. Output that has no room, as on a
/// full disk, is an error. What `work` started has ended by then.
fn deep(work: impl FnOnce() -> Result<(), String> + Send) -> Result<(), String> {
    std::thread::scope(|s| {
        let thread = std::thread::Builder::new().stack_size(frugl_front::STACK);
        let run = thread.spawn_scoped(s, work);
        let run = run.map_err(|e| format!("cannot start a thread: {e}"))?;
        run.join()
            .unwrap_or_else(|panic| match print_error(&*panic) {
                Some(why) => Err(why.to_string()),
                None => std::panic::resume_unwind(panic),
            })
    })
}

/// Says so if frugl's tests never ran the class of the model with this `config`.
fn warn_unseen(config: &[u8]) {
    if let Some(word) = frugl_train::hf_unseen(config) {
        eprintln!("warning: {word}");
    }
}

/// `path` and what went wrong reading or writing it.
fn file_error(path: &Path, e: &std::io::Error) -> String {
    format!("{}: {}", path.display(), frugl_train::io_message(e))
}

/// What `cmd` takes in place of the missing file `path`. Empty for
/// commands that take no model and for a program or another file.
fn download_hint(cmd: &str, path: &str) -> String {
    let model = match cmd {
        "chat" | "serve" => !path.ends_with(".frugl"),
        // These read files of many kinds, and a model's name has no slash.
        "new" | "fit" | "download" => !path.contains(['/', '\\']) && !named_file(path),
        _ => false,
    };
    if !model {
        return String::new();
    }
    let ollama = match cmd == "new" && path.contains(':') {
        true => format!("\nFor the model that Ollama has under this name, write ollama:{path}"),
        false => String::new(),
    };
    format!(
        "{ollama}\nfrugl {cmd} takes a Hugging Face model's id, such as \
         HuggingFaceTB/SmolLM2-135M-Instruct, which it downloads, or a directory with the \
         model's files"
    )
}

/// Whether `path` ends as a file that `frugl new` or `frugl fit` reads.
fn named_file(path: &str) -> bool {
    let kinds = [".json", ".pt2", ".pt", ".pth"];
    job::is_data(path) || kinds.iter().any(|k| path.ends_with(k))
}

/// Commands that take the folder of `frugl new DATA --job`.
fn takes_job_folder(cmd: &str) -> bool {
    matches!(
        cmd,
        "train" | "score" | "predict" | "sample" | "export" | "audit"
    )
}

/// The `frugl new` that writes the folder of the table `data`.
fn new_of_table(data: &str) -> String {
    let job = job::suggested_job(data);
    let mut c = format!("frugl new {} --job {job}", shell_arg(data));
    let cafe = Path::new(data)
        .file_name()
        .is_some_and(|n| n.eq_ignore_ascii_case("cafe.csv"));
    if cafe {
        c += " --model ollama:qwen3:0.6b";
    }
    c
}

/// The curl of this system. In Windows PowerShell `curl` is another program.
fn curl() -> &'static str {
    if cfg!(windows) { "curl.exe" } else { "curl" }
}

/// The next command after `cmd` cannot find `path`. Empty if another hint
/// already names it, or if `path` is a program or a model.
fn first_run_hint(cmd: &str, path: &str) -> String {
    let name = Path::new(path)
        .file_name()
        .map(|n| n.to_string_lossy())
        .unwrap_or_default();
    if cmd == "new" && job::is_data(path) {
        // A path with a folder says itself where the file has to be.
        if Path::new(path).parent().is_some_and(|p| p != Path::new("")) {
            return String::new();
        }
        if name.eq_ignore_ascii_case("cafe.csv") {
            return format!(
                "\nGet the table with:\n  {} -fLO \
                 https://ambujone.github.io/frugl/cafe/cafe.csv\nThen run this again.",
                curl()
            );
        }
        return format!("\nPut {path} in this folder, or run this in the folder that has it");
    }
    if !takes_job_folder(cmd) || Path::new(path).extension().is_some() {
        return String::new();
    }
    format!("\n{}", folder_without_job(path))
}

/// What to run when `path` is not the folder that `frugl new` writes.
fn folder_without_job(path: &str) -> String {
    let programs: Vec<PathBuf> = std::fs::read_dir(path)
        .into_iter()
        .flatten()
        .filter_map(|f| Some(f.ok()?.path()))
        .filter(|f| f.extension().is_some_and(|e| e == "frugl") && f.is_file())
        .collect();
    if let [program] = &programs[..] {
        let program = shell_arg(&program.to_string_lossy());
        return format!("Train the program in it:\n  frugl train {program}");
    }
    let csv = format!("{}.csv", path.trim_end_matches(std::path::is_separator));
    if Path::new(&csv).is_file() {
        return format!("Write the folder first:\n  {}", new_of_table(&csv));
    }
    let cafe = Path::new(path)
        .file_name()
        .is_some_and(|n| n.eq_ignore_ascii_case("cafe"));
    match cafe {
        true => format!(
            "Stay in the folder of the table and run:\n  {} -fLO \
             https://ambujone.github.io/frugl/cafe/cafe.csv\n  frugl new cafe.csv --job \
             answers --model ollama:qwen3:0.6b\n  frugl train cafe",
            curl()
        ),
        false => format!("Stay in the folder where you ran `frugl new`. That writes {path}."),
    }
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

/// The `text` that a model wrote for the standard output. A terminal gets it as
/// [`frugl_train::printable`] writes it, a file or a pipe as it is.
fn for_stdout(text: &str) -> std::borrow::Cow<'_, str> {
    use std::io::IsTerminal;
    match std::io::stdout().is_terminal() {
        true => frugl_train::printable(text).into(),
        false => text.into(),
    }
}

/// `items` as "a", "a and b" or "a, b and c".
fn list<S: std::borrow::Borrow<str>>(items: &[S]) -> String {
    match items {
        [] => String::new(),
        [a] => a.borrow().to_string(),
        [rest @ .., last] => format!("{} and {}", rest.join(", "), last.borrow()),
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicBool, Ordering};

    /// A command that cannot print ends what it started, such as the server
    /// of `frugl export --check`, and gives an error.
    #[test]
    fn output_without_room_is_an_error_after_the_cleanup() {
        struct Server<'a>(&'a AtomicBool);
        impl Drop for Server<'_> {
            fn drop(&mut self) {
                self.0.store(true, Ordering::Relaxed);
            }
        }
        let ended = AtomicBool::new(false);
        let done = super::deep(|| {
            let _server = Server(&ended);
            let full = "failed printing to stdout: No space left on device (os error 28)";
            std::panic::panic_any(full.to_string())
        });
        assert_eq!(done, Err("stdout: No space left on device".to_string()));
        assert!(ended.load(Ordering::Relaxed));
    }
}
