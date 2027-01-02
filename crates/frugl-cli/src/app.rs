//! `frugl app`: a page in the browser that trains a small model on the
//! user's own examples, on this computer.
//!
//! The page and its parts are built into the program. The server listens
//! on 127.0.0.1 and takes requests only from its own page: the `Host` and
//! `Origin` headers must name this server, and everything but the page
//! itself needs a token that is made at each start and that only the page
//! holds. So another website cannot read or start anything here.

mod chat;
mod check;
mod compare;
pub mod examples;
mod fill;
mod run;
mod save;
mod search;
mod table;
pub use table::escape;

use crate::fit::{self, Room};
use crate::http::{
    Foreign, HttpError, Request, accept_each, read_request, read_rest, respond, respond_as,
};
use crate::hub;
use crate::options::may_have_card;
use chat::{Chat, Reply};
use examples::{Examples, Given, Picked};
use frugl_train::json::{Json, quote};
use frugl_train::{Device, Weights, check_vulkan};
use run::{Phase, Run};
pub use run::{end_with_this_process, kill_group, start_group};
pub use save::in_terminal;
use search::Words;
use std::ffi::OsStr;
use std::hash::{Hash, Hasher};
use std::io::{IsTerminal, Read, Write};
use std::net::{Ipv4Addr, TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode, Stdio};
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Mutex, MutexGuard, PoisonError};
use std::time::Duration;

/// The port without `--port`. The address stays the same from one start to
/// the next, so a bookmark of the page works.
const PORT: u16 = 8090;

/// How many ports from [`PORT`] on it tries if other programs have the first ones. A
/// second start looks at the same ones, so it finds the page again.
const PORTS: u16 = 10;

/// How many seconds after the last word from the page a frugl that a double click
/// started ends. A browser lets a page in the background speak once a minute.
const QUIET: u32 = 300;

/// Set for the process that serves the page of the app for macOS.
#[cfg(target_os = "macos")]
const OF_ITS_OWN: &str = "FRUGL_CLICKED";

/// The first rows of a table that the page shows.
const SHOWN: usize = 5;

/// How long a connection may take to send its request or take the reply.
const TIMEOUT: Duration = Duration::from_secs(30);

/// A model that the page offers.
struct Model {
    /// Its id on Hugging Face.
    id: &'static str,
    name: &'static str,
    about: &'static str,
    /// The size of the files that frugl downloads.
    bytes: u64,
    /// How it may store the weights that do not train, the best first.
    weights: &'static [Weights],
}

/// The ways to store the weights of a model that needs no exception.
const WEIGHTS: [Weights; 3] = [Weights::Bf16, Weights::Q8, Weights::Q4];

/// Chat models that someone has trained with frugl, the smallest first. None
/// of them asks for a login or for a license to be accepted. All are under
/// Apache 2.0.
const MODELS: &[Model] = &[
    Model {
        id: "HuggingFaceTB/SmolLM2-135M-Instruct",
        name: "SmolLM2 135M",
        about: "The smallest one. Good for a first try. It gets many facts wrong.",
        bytes: 271_169_865,
        weights: &WEIGHTS,
    },
    Model {
        id: "HuggingFaceTB/SmolLM2-360M-Instruct",
        name: "SmolLM2 360M",
        about: "Larger than the first one and still small. It also gets many facts wrong.",
        bytes: 725_784_210,
        weights: &WEIGHTS,
    },
    Model {
        id: "Qwen/Qwen3-0.6B",
        name: "Qwen3 0.6B",
        about: "Larger than SmolLM2. It learned support, receipts and SQL in frugl's own examples.",
        bytes: 1_514_733_675,
        weights: &WEIGHTS,
    },
    // With weights in 4 bits it made up the result of a tool that it should
    // have called.
    Model {
        id: "Qwen/Qwen3.5-0.8B",
        name: "Qwen3.5 0.8B",
        about: "The newest one here. It trains slowly for its size.",
        bytes: 1_759_828_853,
        weights: &[Weights::Bf16, Weights::Q8],
    },
    Model {
        id: "Qwen/Qwen3-1.7B",
        name: "Qwen3 1.7B",
        about: "The largest one here. It needs the most memory.",
        bytes: 4_074_974_548,
        weights: &WEIGHTS,
    },
];

/// Models that the page offers to check before the first search, the newest
/// first, with the bytes that frugl downloads. Many people use them, they
/// need no login and are under Apache 2.0. Nobody has trained them with the
/// page. One that somebody has goes to [`MODELS`].
const SUGGESTED: &[(&str, u64)] = &[
    ("Qwen/Qwen3.5-2B", 4_561_121_302),
    ("HuggingFaceTB/SmolLM2-1.7B-Instruct", 3_424_887_312),
    ("Qwen/Qwen2.5-1.5B-Instruct", 3_094_506_996),
    ("Qwen/Qwen2.5-0.5B-Instruct", 995_137_675),
];

const INDEX: &str = include_str!("app/page/index.html");
const STYLE: &str = include_str!("app/page/style.css");
const SCRIPT: &str = include_str!("app/page/app.js");

/// The download for people without a terminal is the program alone, so it has its license
/// and those of others in it.
const LICENSES: &str = concat!(
    include_str!("../../../LICENSE"),
    "\n",
    include_str!("../../../NOTICE.md")
);

/// The examples on the page: what the page calls each, the name of its file
/// and the file. The first has short answers, which are right or wrong.
const OWN: [(&str, &str, &str); 2] = [
    (
        "requests",
        "requests.csv",
        include_str!("../../../examples/requests/requests.jsonl"),
    ),
    (
        "pirates",
        "the pirate chats",
        concat!(
            include_str!("../../../examples/chat/train.jsonl"),
            include_str!("../../../examples/chat/val.jsonl")
        ),
    ),
];

/// The one of [`OWN`] that the page shows as a table.
const TABLE: &str = "requests";

/// How the page tells its server from another one on the same port.
const TITLE: &str = "<title>frugl app</title>";

/// What the server knows, which every request reads.
struct App {
    port: u16,
    token: String,
    /// The folder of the runs.
    dir: PathBuf,
    /// The memory that a training step may take and that of the computer or of
    /// its graphics card.
    limit: Option<u64>,
    memory: Option<u64>,
    /// Whether the models run on the graphics card, through Vulkan.
    vulkan: bool,
    /// The steps of each run, if `--steps` gives them.
    steps: Option<u64>,
    /// Whether a double click started it, so that there may be no window.
    clicked: bool,
    /// The seconds since the page asked for something.
    quiet: AtomicU32,
    state: Mutex<State>,
}

/// The name and the bytes of a file.
type UserFile = (String, Vec<u8>);

/// What changes while the server runs.
#[derive(Default)]
struct State {
    /// The models of [`MODELS`] and then those that the user looked at. None
    /// is ever taken out, so a place in it stays right.
    models: Vec<Offer>,
    /// The place of the model that the user picked to train next.
    pick: Option<usize>,
    /// The last pick that was known to fit, which is back when a new one
    /// turns out not to.
    good: Option<usize>,
    /// The place of the last model that the user found and looked at.
    looked: Option<usize>,
    /// The examples to train on.
    examples: Option<Examples>,
    /// The name and the bytes of the file that they are from.
    file: Option<UserFile>,
    /// The table that they are from, and what is wrong with its columns if it
    /// gives none.
    table: Option<(Picked, Vec<String>)>,
    /// The last run, which may still go on.
    run: Option<Run>,
    /// The trained model that the page talks to.
    chat: Option<Chat>,
}

impl State {
    fn new() -> State {
        State {
            models: MODELS.iter().map(Offer::of).collect(),
            ..State::default()
        }
    }

    /// Takes what the user gave.
    fn give(&mut self, given: Given) {
        (self.examples, self.table) = match given {
            Given::Chats(examples) => (Some(examples), None),
            Given::Table(picked) => match picked.answer.map(|a| picked.examples(a)) {
                Some(Ok(examples)) => (Some(examples), Some((picked, Vec::new()))),
                Some(Err(problems)) => (None, Some((picked, problems))),
                None => (None, Some((picked, Vec::new()))),
            },
        };
    }

    /// Picks model `i`, whose check may still run.
    fn take(&mut self, i: usize) {
        self.pick = Some(i);
        if self.models[i].fits() {
            self.good = self.pick;
        }
    }

    /// Says that model `i` is checked. If it does not fit and is the pick,
    /// the last good one is back.
    fn checked(&mut self, i: usize) {
        if self.pick == Some(i) {
            self.pick = match self.models[i].fits() {
                true => self.pick,
                false => self.good.filter(|&g| self.models[g].fits()),
            };
            self.good = self.pick;
        }
    }
}

/// A model on the page: one of [`MODELS`], or one of Hugging Face that the
/// user looked at and nobody has tested.
struct Offer {
    id: String,
    name: String,
    /// What the page says about one of [`MODELS`].
    about: Option<&'static str>,
    bytes: u64,
    /// Whether it trains on this computer, once that is known.
    room: Option<Result<Room, Refusal>>,
    /// Whether that was asked. For a model of the list that is not on this
    /// computer it takes Hugging Face, so it waits until the user picks it.
    asked: bool,
    /// Whether frugl can write it for Ollama, once that is known.
    gguf: Option<bool>,
}

impl Offer {
    fn of(m: &Model) -> Offer {
        Offer {
            id: m.id.into(),
            name: m.name.into(),
            about: Some(m.about),
            bytes: m.bytes,
            room: None,
            asked: false,
            gguf: None,
        }
    }

    fn found(id: &str) -> Offer {
        Offer {
            id: id.into(),
            name: name_of(id).into(),
            about: None,
            bytes: 0,
            room: None,
            asked: true,
            gguf: None,
        }
    }

    fn fits(&self) -> bool {
        matches!(self.room, Some(Ok(Room::Fits { .. })))
    }
}

/// The name in the id `OWNER/NAME`.
fn name_of(id: &str) -> &str {
    id.split_once('/').map_or(id, |(_, name)| name)
}

/// Why the page cannot train a model, in words for the person who picked
/// it.
#[derive(Default)]
struct Refusal {
    text: String,
    /// Whether its license has to be accepted on Hugging Face first.
    locked: bool,
    /// Whether Hugging Face has a page for it.
    missing: bool,
    /// The model to look at in its place.
    base: Option<String>,
}

impl Refusal {
    fn new(text: String) -> Refusal {
        Refusal {
            text,
            ..Refusal::default()
        }
    }
}

/// Whether a double click started frugl, or its icon. The download for people without a
/// terminal has the name `frugl-app`, which a browser makes `frugl-app (1)` the second
/// time. Windows also gives `frugl.exe` a window of its own then.
pub fn was_clicked() -> bool {
    #[cfg(windows)]
    if crate::windows::has_own_window() && std::io::stdout().is_terminal() {
        return true;
    }
    let name = std::env::args_os().next().map(PathBuf::from);
    name.and_then(|n| Some(n.file_name()?.to_string_lossy().starts_with("frugl-app")))
        .unwrap_or(false)
}

/// Opens the page after a double click. Without a terminal an error goes to a text file
/// that opens, as nobody would see it else.
pub fn by_click() -> ExitCode {
    // macOS does not start an app again that still runs, so a second double click would do
    // nothing. This one ends at once and the page comes from a process of its own.
    #[cfg(target_os = "macos")]
    if !std::io::stdout().is_terminal() && std::env::var_os(OF_ITS_OWN).is_none() {
        let own = std::env::current_exe().and_then(|exe| {
            let mut c = Command::new(exe);
            c.env(OF_ITS_OWN, "1").stdin(Stdio::null());
            c.stdout(Stdio::null()).stderr(Stdio::null()).spawn()
        });
        if own.is_ok() {
            return ExitCode::SUCCESS;
        }
    }
    let Err(e) = start(&[], true) else {
        return ExitCode::SUCCESS;
    };
    let text = format!("frugl could not start.\n\n{e}\n");
    eprint!("{text}");
    if std::io::stdin().is_terminal() {
        eprintln!("\nPress Enter to close this window.");
        let _ = std::io::stdin().read_line(&mut String::new());
    } else {
        let file = std::env::temp_dir().join("frugl-could-not-start.txt");
        if std::fs::write(&file, text).is_ok() {
            open(&file);
        }
    }
    ExitCode::FAILURE
}

/// `frugl app`: serves the page until the process ends. With a table it is the
/// page of that table.
pub fn command(args: &[String]) -> Result<(), String> {
    start(args, false)
}

fn start(args: &[String], clicked: bool) -> Result<(), String> {
    let (mut port, mut dir, mut steps, mut show) = (None, None, None, true);
    let mut vulkan = false;
    let mut table = None;
    let mut rest = args.iter();
    while let Some(a) = rest.next() {
        match a.as_str() {
            "--port" => {
                port = Some(
                    crate::options::num(a, rest.next())?
                        .try_into()
                        .map_err(|_| "--port must be from 0 to 65535")?,
                )
            }
            "--dir" => dir = Some(PathBuf::from(rest.next().ok_or("--dir needs a folder")?)),
            "--steps" => steps = Some(crate::options::count(a, rest.next())? as u64),
            "--no-open" => show = false,
            "--backend" => match rest.next().map(String::as_str) {
                Some("vulkan") => vulkan = true,
                _ => return Err("--backend of frugl app needs vulkan".into()),
            },
            _ if a.starts_with('-') || table.is_some() => {
                return Err(crate::help::unknown_option("app", a));
            }
            _ => table = Some(table::read(a)?),
        }
    }
    if table.is_some() && (dir.is_some() || steps.is_some()) {
        return Err("--dir and --steps are for a training. frugl app TABLE shows the table".into());
    }
    if table.is_some() && vulkan {
        return Err("--backend is for a training. frugl app TABLE shows the table".into());
    }
    let card = match vulkan {
        true => Some(check_vulkan().map_err(|e| format!("--backend vulkan: {e}"))?),
        false => None,
    };
    let bind = |port: u16| TcpListener::bind((Ipv4Addr::LOCALHOST, port));
    let listener = match (bind(port.unwrap_or(PORT)), port) {
        (Ok(l), _) => l,
        (Err(_), p) if table.is_none() && is_app(p.unwrap_or(PORT)) => {
            return again(p.unwrap_or(PORT), show);
        }
        // Another program has the usual port.
        (Err(_), None) => {
            let mut free = None;
            for p in PORT + 1..PORT + PORTS {
                match bind(p) {
                    Ok(l) => {
                        free.get_or_insert(l);
                    }
                    Err(_) if table.is_none() && is_app(p) => return again(p, show),
                    Err(_) => {}
                }
            }
            match free {
                Some(l) => l,
                None => bind(0).map_err(|e| format!("no free port: {e}"))?,
            }
        }
        (Err(e), Some(p)) => {
            let e = frugl_train::io_message(&e);
            return Err(format!("port {p}: {e}. Leave out --port to use a free one"));
        }
    };
    let port = listener.local_addr().map_err(|e| e.to_string())?.port();
    let url = format!("http://127.0.0.1:{port}");
    let started = || {
        if clicked {
            println!(
                "frugl is running. Its page opens in your browser now.\n\n\
                 No page? Type this into the address line of your browser:\n\n    {url}\n\n\
                 To stop frugl close this window or press \"Stop frugl\" on the page."
            );
            #[cfg(target_os = "linux")]
            if !std::io::stdout().is_terminal() {
                let url = url.clone();
                std::thread::spawn(move || say_address(&url));
                return;
            }
            open(&url);
            return;
        }
        println!("frugl app is running at {url}");
        println!("Keep this window open while you use it. Press Ctrl-C to stop it.");
        if let Some(card) = card {
            println!("It trains on the {}.", card.name);
        } else if may_have_card() {
            println!(
                "It trains on the processor. To try the graphics card start it with: frugl app \
                 --backend vulkan"
            );
        }
        if show {
            open(&url);
        }
    };
    if let Some((page, said)) = table {
        println!("{said}");
        started();
        table::serve(&listener, port, page);
        return Ok(());
    }
    let dir = match dir {
        Some(d) => d,
        None => std::env::home_dir()
            .ok_or("frugl cannot find your home folder. Pass --dir FOLDER")?
            .join("frugl-runs"),
    };
    std::fs::create_dir_all(&dir).map_err(|e| crate::file_error(&dir, &e))?;
    // Full paths, as the page shows them and the commands it starts use
    // them. `canonicalize` would add a prefix on Windows that its shells do
    // not read.
    let dir = std::path::absolute(&dir).map_err(|e| crate::file_error(&dir, &e))?;
    // The server and its threads run until the process ends.
    let app: &'static App = Box::leak(Box::new(App {
        port,
        token: new_token()?,
        dir,
        limit: crate::serve::serve_budget(match vulkan {
            true => Device::Vulkan,
            false => Device::Cpu,
        })
        .limit,
        memory: card.map_or_else(crate::serve::memory_bytes, |c| Some(c.memory)),
        vulkan,
        steps,
        clicked,
        quiet: AtomicU32::new(0),
        state: Mutex::new(State::new()),
    }));
    end_with_this_process();
    run::last(app);
    if clicked {
        std::thread::spawn(|| app.end_when_left());
    }
    // Before a click nothing goes to the internet, so this checks only the
    // models whose settings are here.
    let here: Vec<usize> = (0..MODELS.len())
        .filter(|&i| hub::has_config(MODELS[i].id))
        .collect();
    for &i in &here {
        app.lock().models[i].asked = true;
    }
    std::thread::spawn(move || here.into_iter().for_each(|i| app.check_listed(i)));
    started();
    accept_each(listener.incoming(), |conn| {
        (std::thread::Builder::new().spawn(|| app.accept(conn))).map(|_| ())
    });
    Ok(())
}

/// Opens the page of the frugl app that runs on `port` already.
fn again(port: u16, show: bool) -> Result<(), String> {
    let url = format!("http://127.0.0.1:{port}");
    println!("frugl app is already running at {url}");
    if show {
        open(&url);
    }
    Ok(())
}

/// The example of [`OWN`] that the page calls `id`.
fn own_example(id: &str) -> Option<(Given, Option<UserFile>)> {
    let (_, name, text) = OWN.iter().find(|o| o.0 == id)?;
    let read = |name: &str, text: &str| {
        examples::read(name, text.as_bytes()).expect("an example that comes with frugl")
    };
    if id != TABLE {
        return Some((read(name, text), None));
    }
    // The requests are a table with a column to fill in, as the user's own file.
    let rows: Vec<Vec<String>> = (frugl_train::parse_chats(text.as_bytes()).ok()?.iter())
        .map(|c| c.messages[1..].iter().map(|m| m.content.clone()).collect())
        .collect();
    let csv: String = (std::iter::once(&["Request", "Kind"].map(String::from).to_vec()))
        .chain(&rows)
        .map(|r| crate::predict::row(r, &[], ',', "\n"))
        .collect();
    let mut given = read(name, &csv);
    if let Given::Table(table) = &mut given {
        table.pick(None, Some(1)).ok()?;
    }
    Some((given, Some((name.to_string(), csv.into_bytes()))))
}

/// 128 random bits that another website cannot guess.
pub fn new_token() -> Result<String, String> {
    Ok((random_bits()?.iter())
        .map(|b| format!("{b:02x}"))
        .collect())
}

pub fn random_bits() -> Result<[u8; 16], String> {
    let mut bytes = [0; 16];
    #[cfg(windows)]
    crate::windows::random(&mut bytes)?;
    #[cfg(not(windows))]
    std::fs::File::open("/dev/urandom")
        .and_then(|mut f| f.read_exact(&mut bytes))
        .map_err(|e| format!("/dev/urandom: {}", frugl_train::io_message(&e)))?;
    Ok(bytes)
}

/// Opens an address or a folder in the program that the user has for it. If
/// that fails the user still sees the address or the path.
fn open(what: impl AsRef<OsStr>) {
    let program: &[&str] = if cfg!(target_os = "macos") {
        &["open"]
    } else if cfg!(windows) {
        &["rundll32", "url.dll,FileProtocolHandler"]
    } else {
        &["xdg-open"]
    };
    let _ = Command::new(program[0])
        .args(&program[1..])
        .arg(what)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn();
}

/// Shows `url` in a window if the desktop has no browser that opens it. Linux starts a
/// program after a double click without a terminal, so nobody would see the address.
#[cfg(target_os = "linux")]
fn say_address(url: &str) {
    let run = |program: &str, args: &[&str]| {
        let mut c = Command::new(program);
        c.args(args).stdin(Stdio::null()).stdout(Stdio::null());
        c.stderr(Stdio::null()).status().is_ok_and(|s| s.success())
    };
    if !run("xdg-open", &[url]) && !run("gio", &["open", url]) {
        let text = format!(
            "frugl is running but no browser opened. Open your browser and type this into its \
             address line:\n\n{url}"
        );
        let _ = run("zenity", &["--info", "--title=frugl", "--text", &text])
            || run("notify-send", &["frugl", &text]);
    }
}

/// The name and the bytes of a file that the page sends: the name, a newline and the
/// file. The name is only shown.
fn named_file(body: &[u8]) -> (String, &[u8]) {
    let at = body.iter().position(|&b| b == b'\n');
    let (name, file) = body.split_at(at.map_or(0, |i| i + 1));
    (String::from_utf8_lossy(name).trim().to_string(), file)
}

/// What tells the people who use this computer apart, without the name of one.
fn user() -> String {
    let mut hash = std::hash::DefaultHasher::new();
    std::env::home_dir().hash(&mut hash);
    format!("{:016x}", hash.finish())
}

/// Whether the server on `port` is another `frugl app` of the same person.
fn is_app(port: u16) -> bool {
    let ask = || -> std::io::Result<String> {
        let mut conn = TcpStream::connect((Ipv4Addr::LOCALHOST, port))?;
        conn.set_read_timeout(Some(Duration::from_secs(2)))?;
        write!(conn, "GET / HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\n\r\n")?;
        let mut text = Vec::new();
        conn.take(4096).read_to_end(&mut text)?;
        Ok(String::from_utf8_lossy(&text).into_owned())
    };
    ask().is_ok_and(|t| t.contains(TITLE) && t.contains(&user()))
}

impl App {
    /// What says to a command that runs a model where to run it.
    fn backend(&self) -> &'static [&'static str] {
        match self.vulkan {
            true => &["--backend", "vulkan"],
            false => &[],
        }
    }

    /// The state. A thread that panicked while it held the lock left
    /// nothing half done that a reader would trip over.
    fn lock(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Gives `f` the run, which is there once it was started.
    fn run<R>(&self, f: impl FnOnce(&mut Run) -> R) -> R {
        f(self.lock().run.as_mut().expect("a run was started"))
    }

    /// Ends the app once the page was closed and nothing is left to do. It counts
    /// seconds that it was awake, so a computer that slept does not end it.
    fn end_when_left(&self) {
        loop {
            std::thread::sleep(Duration::from_secs(1));
            let busy = (self.lock().run.as_ref()).is_some_and(|r| r.active() || r.saving());
            if busy {
                self.quiet.store(0, Ordering::Relaxed);
            } else if self.quiet.fetch_add(1, Ordering::Relaxed) >= QUIET {
                self.quit();
            }
        }
    }

    /// Ends the app and all that it started.
    fn quit(&self) -> ! {
        let mut state = self.lock();
        if let Some(run) = &mut state.run {
            run.end();
        }
        state.chat = None;
        std::process::exit(0);
    }

    fn accept(&'static self, mut conn: TcpStream) {
        let _ = conn.set_read_timeout(Some(TIMEOUT));
        let _ = conn.set_write_timeout(Some(TIMEOUT));
        let sent = match read_request(&mut conn).and_then(|r| self.answer(&r)) {
            Ok(Answer::Json(body)) => respond(&mut conn, 200, &body),
            Ok(Answer::Page(kind, body)) => respond_as(&mut conn, 200, &page_headers(kind), &body),
            Ok(Answer::Chat(reply)) => reply.send(&mut conn),
            Ok(Answer::File(bytes)) => {
                let headers = "Content-Type: application/octet-stream\r\n";
                respond_as(&mut conn, 200, headers, bytes)
            }
            Ok(Answer::Quit) => {
                let _ = respond(&mut conn, 200, "{}");
                read_rest(&conn);
                self.quit()
            }
            Err(e) => {
                let body = format!(r#"{{"error":{}}}"#, quote(&e.message));
                let sent = respond(&mut conn, e.status, &body);
                read_rest(&conn);
                sent
            }
        };
        // The browser left, which needs no answer.
        let _ = sent;
    }

    /// Answers a request of the page.
    fn answer(&'static self, r: &Request) -> Result<Answer, HttpError> {
        check_origin(r, self.port)?;
        if r.path.starts_with("/api/") && r.header("x-frugl-token") != Some(&self.token) {
            return Err(HttpError::new(
                403,
                "this page is from an earlier start of frugl app. Load it again".into(),
            ));
        }
        if r.path.starts_with("/api/") {
            self.quiet.store(0, Ordering::Relaxed);
        }
        // The text that the body has as `name`.
        let text = |name: &str| {
            let body = Json::parse(&r.body).ok()?;
            Some(body.get(name)?.as_str()?.to_string())
        };
        match (r.method.as_str(), r.path.as_str()) {
            ("GET", "/") => {
                let page = (INDEX.replace("{{token}}", &self.token)).replace("{{user}}", &user());
                return Ok(Answer::Page("text/html", page));
            }
            ("GET", "/style.css") => return Ok(Answer::Page("text/css", STYLE.into())),
            ("GET", "/licenses.txt") => return Ok(Answer::Page("text/plain", LICENSES.into())),
            ("GET", "/app.js") => return Ok(Answer::Page("text/javascript", SCRIPT.into())),
            ("GET", "/api/state") => {}
            ("POST", "/api/examples") => {
                let (name, file) = named_file(&r.body);
                let read = examples::read(&name, file)
                    .map_err(|problems| HttpError::new(400, problems.join("\n")))?;
                let mut state = self.lock();
                state.give(read);
                state.file = Some((name, file.to_vec()));
            }
            ("POST", "/api/columns") => {
                self.columns(&r.body).map_err(|e| HttpError::new(400, e))?
            }
            ("POST", "/api/own-example") => {
                let (own, file) = text("example")
                    .and_then(|id| own_example(&id))
                    .ok_or_else(|| HttpError::new(400, "there is no such example here".into()))?;
                let mut state = self.lock();
                state.give(own);
                state.file = file;
            }
            ("POST", "/api/train") => {
                let id = text("model");
                let model = (self.lock().models.iter()).position(|m| Some(&m.id) == id.as_ref());
                let model = model
                    .ok_or_else(|| HttpError::new(400, "there is no such model here".into()))?;
                run::start(self, model)?;
            }
            ("POST", "/api/pick") => {
                let id = text("model")
                    .filter(|id| hub::is_id(id))
                    .ok_or_else(|| HttpError::new(400, "this is not the id of a model".into()))?;
                self.pick(&id);
            }
            ("POST", "/api/search") => {
                let typed = text("words").unwrap_or_default();
                let bad = |e| HttpError::new(400, e);
                let endpoint = hub::Hub::from_env().endpoint;
                return Ok(Answer::Json(
                    match search::words(&typed, &endpoint).map_err(bad)? {
                        Words::Id(id) => format!(r#"{{"id":{},"hits":[]}}"#, quote(&id)),
                        Words::Search(words) => {
                            let hits =
                                search::search(&words).map_err(|e| HttpError::new(502, e))?;
                            let hits: Vec<String> = hits.iter().map(hit_json).collect();
                            format!(r#"{{"id":null,"hits":[{}]}}"#, hits.join(","))
                        }
                    },
                ));
            }
            ("POST", "/api/stop") => {
                let body = Json::parse(&r.body).ok();
                let keep = body.as_ref().and_then(|b| b.get("keep"));
                run::stop(self, keep == Some(&Json::Bool(true)))?;
            }
            ("POST", "/api/save") => save::start(self, &r.body)?,
            ("POST", "/api/show") => save::show(self)?,
            ("POST", "/api/fill") => return fill::fill(self, &r.body).map(Answer::File),
            ("POST", "/api/quit") => return Ok(Answer::Quit),
            ("POST", "/api/chat") => return chat::ask(self, &r.body).map(Answer::Chat),
            _ => return Err(HttpError::new(404, "there is nothing here".into())),
        }
        Ok(Answer::Json(self.state_json()))
    }

    /// Takes the columns that the user picked: a list for the question, or
    /// `null` for the one with the most text, and a number for the answer. Or
    /// `named` says if the first line has the names of the columns.
    fn columns(&self, body: &[u8]) -> Result<(), String> {
        let body = Json::parse(body)?;
        let column = |v: &Json| v.as_u64().and_then(|c| usize::try_from(c).ok());
        let question = match body.get("question") {
            Some(Json::Arr(all)) => Some(all.iter().map(column).collect::<Option<Vec<_>>>()),
            _ => None,
        };
        let question = question
            .map(|q| q.ok_or("a column is a number"))
            .transpose()?;
        let answer = body.get("answer").and_then(column);
        let mut state = self.lock();
        let (mut table, _) = (state.table.take()).ok_or("there is no table here")?;
        let picked = match body.get("named") {
            Some(Json::Bool(named)) => {
                if *named != table.named {
                    table.turn();
                }
                Ok(())
            }
            _ => table.pick(question, answer),
        };
        state.give(Given::Table(table));
        picked
    }

    /// Checks if model `i` of [`MODELS`] fits.
    fn check_listed(&self, i: usize) {
        let m = &MODELS[i];
        let room = fit::lora_room(m.id, self.limit, m.weights)
            .map_err(|e| Refusal::new(format!("frugl could not check this model: {e}")));
        let gguf = check::runs_in_ollama(m.id);
        let mut state = self.lock();
        state.models[i].room = Some(room);
        state.models[i].gguf = gguf;
        state.checked(i);
    }

    /// Picks model `id` to train next. One that is not on the page yet is
    /// checked first, and so is one that was refused, as its license may be
    /// accepted by now.
    fn pick(&'static self, id: &str) {
        let mut state = self.lock();
        let known = (state.models.iter()).position(|m| m.id.eq_ignore_ascii_case(id));
        let i = match known {
            Some(i) if state.models[i].about.is_some() || state.models[i].fits() => {
                let m = &mut state.models[i];
                // Without its settings nothing is known of it, so it is
                // asked again. They may be here by now.
                let ask = !m.asked || matches!(m.room, Some(Err(_)));
                if ask {
                    (m.asked, m.room) = (true, None);
                }
                // A model of the list that does not fit cannot be picked.
                if !matches!(m.room, Some(Ok(Room::TooBig { .. }))) {
                    state.take(i);
                    if ask {
                        std::thread::spawn(move || self.check_listed(i));
                    }
                }
                return;
            }
            Some(i) if state.models[i].room.is_none() => {
                state.looked = Some(i);
                state.take(i);
                return;
            }
            Some(i) => i,
            None => {
                state.models.push(Offer::found(id));
                state.models.len() - 1
            }
        };
        state.models[i].room = None;
        state.looked = Some(i);
        state.take(i);
        drop(state);
        let id = id.to_string();
        std::thread::spawn(move || {
            let check = std::panic::AssertUnwindSafe(|| check::check(&id, self.limit));
            let checked = std::panic::catch_unwind(check).unwrap_or_else(|_| check::Checked {
                id: id.clone(),
                bytes: 0,
                room: Err(Refusal::new(
                    "frugl hit a bug with this model. The terminal shows where.".into(),
                )),
                gguf: None,
            });
            let mut state = self.lock();
            // The old name of a model leads to the new one, which may be
            // here already.
            let mut others = state.models.iter().enumerate();
            let twin = others.position(|(k, m)| k != i && m.id == checked.id);
            let m = &mut state.models[i];
            if twin.is_none() {
                m.name = name_of(&checked.id).into();
                m.id = checked.id;
            }
            m.bytes = checked.bytes;
            m.room = Some(checked.room);
            m.gguf = checked.gguf;
            if twin.is_some() && state.looked == Some(i) {
                state.looked = twin;
            }
            let picked = state.pick == Some(i);
            state.checked(i);
            if let Some(twin) = twin.filter(|_| picked) {
                let id = state.models[twin].id.clone();
                drop(state);
                self.pick(&id);
            }
        });
    }

    /// All that the page shows, as JSON.
    fn state_json(&self) -> String {
        let state = self.lock();
        // Of the models that the user looked at, those that train stay.
        let shown = |i: usize, m: &Offer| {
            m.about.is_some() || m.fits() || state.looked == Some(i) || state.pick == Some(i)
        };
        let models: Vec<String> = (state.models.iter().enumerate())
            .filter(|(i, m)| shown(*i, m))
            .map(|(_, m)| self.offer_json(m))
            .collect();
        let examples = state.examples.as_ref().map_or("null".into(), |e| {
            let preview: Vec<String> = (e.preview.iter())
                .map(|(q, a)| format!("[{},{}]", quote(q), quote(a)))
                .collect();
            format!(
                r#"{{"name":{},"train":{},"kept":{},"notes":{},"preview":[{}]}}"#,
                quote(&e.name),
                e.train.len(),
                e.kept.len(),
                list_json(&e.notes),
                preview.join(",")
            )
        });
        let table = (state.table.as_ref()).map_or("null".into(), |(t, problems)| {
            let rows = t.table.rows.iter().take(SHOWN);
            let rows: Vec<String> = rows.map(|r| list_json(&r.1)).collect();
            format!(
                r#"{{"name":{},"columns":{},"rows":[{}],"of":{},"question":{:?},"answer":{},"asked":{},"named":{},"first":{},"problems":{}}}"#,
                quote(&t.name),
                list_json(&t.names),
                rows.join(","),
                t.table.rows.len(),
                t.question,
                t.answer.map_or("null".into(), |a| a.to_string()),
                t.asked,
                t.named,
                t.table.first,
                list_json(problems)
            )
        });
        let suggested = SUGGESTED.iter().map(|&(id, bytes)| {
            hit_json(&search::Hit {
                id: id.into(),
                bytes: Some(bytes),
                gated: false,
            })
        });
        let suggested: Vec<String> = suggested.collect();
        format!(
            r#"{{"dir":{},"clicked":{},"models":[{}],"pick":{},"suggested":[{}],"examples":{examples},"table":{table},"run":{}}}"#,
            quote(&self.dir.display().to_string()),
            self.clicked,
            models.join(","),
            (state.pick).map_or("null".into(), |i| quote(&state.models[i].id)),
            suggested.join(","),
            (state.run.as_ref()).map_or("null".into(), |r| run_json(
                &self.dir,
                r,
                &state.models[r.model]
            ))
        )
    }

    /// A model as the page reads it.
    fn offer_json(&self, m: &Offer) -> String {
        let refusal = m.room.as_ref().and_then(|r| r.as_ref().err());
        let found = m.about.is_none();
        let (fits, text) = match (m.asked, refusal) {
            (false, _) => (
                "null",
                "Pick it to see if it fits. If its files are not here frugl then asks Hugging \
                 Face for its settings."
                    .into(),
            ),
            // The page lets a person pick it again.
            (true, Some(e)) if !found => ("null", format!("{}. Then pick it again.", e.text)),
            (true, _) => self.room_text(m.room.as_ref()),
        };
        let about = m.about.map_or_else(
            || {
                let owner = m.id.split('/').next().unwrap_or("");
                let tested = match m.fits() {
                    true => " It should work but we have not tested it with this page.",
                    false => "",
                };
                format!("By {owner} on Hugging Face.{tested}")
            },
            String::from,
        );
        let size = match m.bytes {
            0 => String::new(),
            n => hub::megabytes(n),
        };
        let endpoint = hub::Hub::from_env().endpoint;
        let link = |there: bool, path: &str| match there {
            true => quote(&format!("{endpoint}/{path}")),
            false => "null".into(),
        };
        format!(
            r#"{{"id":{},"name":{},"about":{},"size":{},"bytes":{},"downloaded":{},"fits":{fits},"checking":{},"room":{},"found":{found},"page":{},"tokens":{},"base":{},"gguf":{},"trouble":{}}}"#,
            quote(&m.id),
            quote(&m.name),
            quote(&about),
            quote(&size),
            m.bytes,
            hub::downloaded(&m.id).is_some(),
            m.asked && m.room.is_none(),
            quote(&text),
            link(found && !refusal.is_some_and(|r| r.missing), &m.id),
            link(refusal.is_some_and(|r| r.locked), "settings/tokens"),
            (refusal.and_then(|r| r.base.as_ref())).map_or("null".into(), |b| quote(b)),
            known(m.gguf),
            // Why nothing is known of a model of the list.
            (refusal.filter(|_| !found)).map_or("null".into(), |r| quote(&check::plain(&r.text))),
        )
    }

    /// Whether a model fits, `null` while that is not known, and how to say
    /// it.
    fn room_text(&self, room: Option<&Result<Room, Refusal>>) -> (&'static str, String) {
        match room {
            None => ("null", "Checking if it fits".into()),
            Some(Err(e)) => ("false", e.text.clone()),
            Some(Ok(Room::TooBig { least })) => {
                let least = gigabytes(*least);
                let text = match (self.limit, self.memory) {
                    (Some(limit), Some(all)) => format!(
                        "Does not fit: needs at least {least} GB and training can use {} of \
                         your {} GB. Try a smaller model. The number before the B in a name \
                         says how large it is.",
                        gigabytes(limit),
                        gigabytes(all)
                    ),
                    _ => format!("Does not fit: needs at least {least} GB."),
                };
                ("false", text)
            }
            Some(Ok(Room::Fits { weights, bytes })) => {
                let of = self
                    .memory
                    .map(|all| format!(" of your {} GB", gigabytes(all)));
                let bits = match weights {
                    Weights::Q8 => Some(8),
                    Weights::Q4 => Some(4),
                    _ => None,
                };
                let (fits, how) = match bits {
                    Some(n) => (
                        "Fits with smaller weights",
                        format!(
                            " Each weight takes {n} bits in place of 16, which can make the \
                             answers a little worse."
                        ),
                    ),
                    None => ("Fits", String::new()),
                };
                // The system and the browser need some memory too.
                let tight = self.memory.is_some_and(|all| *bytes > all / 3 * 2);
                let close = match tight {
                    true => " Close other large programs before you train.",
                    false => "",
                };
                let text = format!(
                    "{fits}: needs {} GB{}.{how}{close}",
                    gigabytes(*bytes),
                    of.unwrap_or_default()
                );
                ("true", text)
            }
        }
    }
}

/// `texts` as a JSON list.
fn list_json(texts: &[String]) -> String {
    let all: Vec<String> = texts.iter().map(|t| quote(t)).collect();
    format!("[{}]", all.join(","))
}

/// A model that a search found, as the page reads it.
fn hit_json(h: &search::Hit) -> String {
    format!(
        r#"{{"id":{},"size":{},"gated":{}}}"#,
        quote(&h.id),
        quote(&h.bytes.map_or(String::new(), hub::megabytes)),
        h.gated
    )
}

/// The run of model `m` as the page reads it, with the runs in `dir`.
fn run_json(dir: &Path, run: &Run, m: &Offer) -> String {
    let (phase, error) = match &run.phase {
        Phase::Download => ("download", ""),
        Phase::Prepare => ("prepare", ""),
        Phase::Train => ("train", ""),
        Phase::Test => ("test", ""),
        Phase::Done => ("done", ""),
        Phase::Stopped => ("stopped", ""),
        Phase::Failed(e) => ("failed", e.as_str()),
    };
    let points = |of: fn(&run::Step) -> Option<f64>| {
        let points: Vec<String> = (run.log.iter())
            .filter_map(|s| Some(format!("[{},{:.4}]", s.step, of(s)?)))
            .collect();
        points.join(",")
    };
    // How much of the download is there.
    let have = match run.phase {
        Phase::Download => hub::downloaded_bytes(&m.id).min(m.bytes) as f64 / m.bytes.max(1) as f64,
        _ => 1.0,
    };
    // Once it is trained, a name for a copy of it.
    let save_as = match run.phase {
        Phase::Done => save::suggest(dir, &run.examples),
        _ => String::new(),
    };
    format!(
        r#"{{"model":{},"name":{},"size":{},"dir":{},"examples":{},"asks":{},"fills":{},"given":{},"notes":{},"filled":{},"other":{},"filling":{},"phase":"{phase}","keep":{},"error":{},"waits":{},"note":{},"have":{have:.4},"steps":{},"step":{},"left":{},"loss":[{}],"kept":[{}],"compare":{},"gguf":{},"save_as":{},"saved":{},"ollama":{}}}"#,
        quote(&m.id),
        quote(&m.name),
        quote(&hub::megabytes(m.bytes)),
        quote(&run.dir.display().to_string()),
        quote(&run.examples),
        list_json(&run.asks),
        quote(&run.fills),
        (run.given.as_ref()).map_or("null".into(), |g| quote(g)),
        quote(&run.notes),
        run.filled,
        run.other,
        run.filling,
        run.keep,
        quote(error),
        run.waits.is_some(),
        quote(run.waits.as_ref().unwrap_or(&run.note)),
        run.steps,
        run.log.last().map_or(0, |s| s.step),
        (run.seconds_left()).map_or("null".into(), |s| format!("{s:.0}")),
        points(|s| s.loss),
        points(|s| s.kept),
        (run.compare.as_ref()).map_or("null".into(), |c| c.json()),
        known(run.gguf),
        quote(&save_as),
        (run.saved.as_ref()).map_or("null".into(), save::Copy::json),
        (run.ollama.as_ref()).map_or("null".into(), save::Copy::json)
    )
}

/// `null` for what is not known yet.
fn known(answer: Option<bool>) -> String {
    answer.map_or("null".into(), |a| a.to_string())
}

/// `bytes` of memory as computers are sold, where 16 GB are 16 GiB, with
/// one digit after the point unless it is 0.
fn gigabytes(bytes: u64) -> String {
    let tenths = (bytes as f64 / (1u64 << 30) as f64 * 10.0).ceil() / 10.0;
    tenths.to_string()
}

/// What the server sends back.
enum Answer {
    Json(String),
    /// A part of the page and its type.
    Page(&'static str, String),
    /// What the trained model says.
    Chat(Reply),
    /// A table that the trained model filled in.
    File(Vec<u8>),
    /// The app ends after it.
    Quit,
}

/// The headers of the page's parts. The page may load only its own parts,
/// and no other page may show it in a frame.
fn page_headers(kind: &str) -> String {
    format!(
        "Content-Type: {kind}; charset=utf-8\r\n\
         Content-Security-Policy: default-src 'none'; script-src 'self'; style-src 'self'; \
         connect-src 'self'; img-src data:; base-uri 'none'; form-action 'none'; \
         frame-ancestors 'none'\r\n\
         X-Content-Type-Options: nosniff\r\nReferrer-Policy: no-referrer\r\n\
         Cache-Control: no-store\r\n"
    )
}

/// Refuses a request that did not come from the page of the app on `port`.
fn check_origin(r: &Request, port: u16) -> Result<(), HttpError> {
    let what = match r.foreign(port, &[]) {
        None => return Ok(()),
        Some(Foreign::Host) => "another address",
        Some(Foreign::Origin) => "another website",
    };
    let e = format!("frugl app takes requests only from its own page, not from {what}");
    Err(HttpError::new(403, e))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn app() -> &'static App {
        Box::leak(Box::new(App {
            port: 8090,
            token: "secret".into(),
            dir: std::env::temp_dir(),
            limit: Some(12 << 30),
            memory: Some(16 << 30),
            vulkan: false,
            steps: None,
            clicked: false,
            quiet: AtomicU32::new(0),
            state: Mutex::new(State::new()),
        }))
    }

    fn request(method: &str, path: &str, headers: &[(&str, &str)], body: &[u8]) -> Request {
        Request {
            method: method.into(),
            path: path.into(),
            headers: (headers.iter())
                .map(|(k, v)| (k.to_string(), v.to_string()))
                .collect(),
            body: body.to_vec(),
            old: false,
        }
    }

    /// The status of the answer to a request with `headers`.
    fn status(app: &'static App, method: &str, path: &str, headers: &[(&str, &str)]) -> u16 {
        let r = request(method, path, headers, b"");
        app.answer(&r).map_or_else(|e| e.status, |_| 200)
    }

    /// The answer to a request of the page itself.
    fn post(app: &'static App, path: &str, body: &[u8]) -> Result<Json, HttpError> {
        let headers = [("host", "127.0.0.1:8090"), ("x-frugl-token", "secret")];
        match app.answer(&request("POST", path, &headers, body))? {
            Answer::Json(text) => Ok(Json::parse(text.as_bytes()).unwrap()),
            _ => panic!("not JSON"),
        }
    }

    #[test]
    fn only_its_own_page_gets_an_answer() {
        let app = app();
        let host = ("host", "127.0.0.1:8090");
        let token = ("x-frugl-token", "secret");
        assert_eq!(status(app, "GET", "/", &[host]), 200);
        assert_eq!(status(app, "GET", "/", &[("host", "localhost:8090")]), 200);
        assert_eq!(status(app, "GET", "/api/state", &[host, token]), 200);
        // A website whose name points at this computer.
        // Behind a port forward.
        assert_eq!(status(app, "GET", "/", &[("host", "127.0.0.1:9000")]), 200);
        for bad in ["evil.example:8090", "127.0.0.1.evil.example", ""] {
            for path in ["/", "/api/state"] {
                assert_eq!(status(app, "GET", path, &[("host", bad), token]), 403);
            }
        }
        assert_eq!(status(app, "GET", "/", &[]), 403);
        assert_eq!(
            status(app, "GET", "/", &[host, ("host", "evil.example")]),
            403
        );
        // A request that another website sent.
        for bad in [
            "http://evil.example",
            "https://127.0.0.1:8090",
            "http://127.0.0.1:80",
            "null",
        ] {
            let headers = [host, token, ("origin", bad)];
            assert_eq!(status(app, "GET", "/api/state", &headers), 403, "{bad}");
        }
        let ours = ("origin", "http://127.0.0.1:8090");
        assert_eq!(status(app, "GET", "/api/state", &[host, token, ours]), 200);
        // No token, an old one or two of them.
        for bad in [
            &[][..],
            &[("x-frugl-token", "old")],
            &[("x-frugl-token", "")],
            &[token, token],
        ] {
            let headers = [&[host][..], bad].concat();
            for path in ["/api/state", "/api/none"] {
                assert_eq!(status(app, "GET", path, &headers), 403, "{bad:?}");
            }
        }
        assert_eq!(status(app, "GET", "/../main.rs", &[host]), 404);
    }

    /// Two picks in a row that do not fit give the one of before back.
    #[test]
    fn a_failed_pick_gives_the_last_good_one_back() {
        let app = app();
        let mut state = app.lock();
        let no = || Some(Err(Refusal::new("no".into())));
        state.take(0);
        assert_eq!(state.pick, Some(0));
        state.models[0].room = Some(Ok(Room::Fits {
            weights: Weights::Bf16,
            bytes: 1,
        }));
        state.checked(0);
        // The check of 1 still runs when 2 is picked.
        state.take(1);
        state.take(2);
        state.models[1].room = no();
        state.checked(1);
        assert_eq!(state.pick, Some(2));
        state.models[2].room = no();
        state.checked(2);
        assert_eq!(state.pick, Some(0));
    }

    /// A website that posts without the token changes nothing.
    #[test]
    fn a_change_needs_the_token() {
        let app = app();
        for path in [
            "/api/own-example",
            "/api/examples",
            "/api/columns",
            "/api/train",
            "/api/stop",
            "/api/chat",
            "/api/save",
            "/api/show",
            "/api/pick",
            "/api/search",
            "/api/fill",
            "/api/quit",
        ] {
            assert_eq!(
                status(app, "POST", path, &[("host", "127.0.0.1:8090")]),
                403
            );
        }
        let state = app.lock();
        assert!(state.examples.is_none() && state.pick.is_none());
        assert_eq!(state.models.len(), MODELS.len());
    }

    /// A run starts only with a model of the list that fits and examples.
    #[test]
    fn a_run_needs_a_model_and_examples() {
        let app = app();
        let train = |id: &str| {
            let body = format!("{{\"model\":{}}}", quote(id));
            let e = post(app, "/api/train", body.as_bytes()).unwrap_err();
            (e.status, e.message)
        };
        assert_eq!(train("../../etc/passwd").0, 400);
        let id = MODELS[0].id;
        assert!(train(id).1.contains("Pick this model first"));
        app.lock().models[0].asked = true;
        assert!(train(id).1.contains("still checks"));
        app.lock().models[0].room = Some(Ok(Room::TooBig { least: 1 }));
        assert!(train(id).1.contains("does not fit"));
        app.lock().models[0].room = Some(Ok(Room::Fits {
            weights: Weights::Bf16,
            bytes: 1,
        }));
        assert!(train(id).1.contains("examples first"));
        assert!(app.lock().run.is_none());
        let hello = br#"{"messages":[{"role":"user","content":"hello"}]}"#;
        assert_eq!(post(app, "/api/chat", hello).unwrap_err().status, 409);
        let save = |name| post(app, "/api/save", name).unwrap_err().status;
        assert_eq!(save(br#"{"name":"x"}"#), 409);
        assert_eq!(save(br#"{"name":"../x"}"#), 400);
        assert_eq!(save(b"x"), 400);
        assert_eq!(post(app, "/api/show", b"").unwrap_err().status, 409);
        // Stopping nothing is fine.
        assert!(post(app, "/api/stop", b"").is_ok());
    }

    /// The name of a file is text to show and never a path.
    #[test]
    fn a_file_name_is_only_text() {
        let app = app();
        let rows: String = (0..20).map(|i| format!("q{i},a{i}\n")).collect();
        let name = "../../<b>x\".csv";
        let state = post(app, "/api/examples", format!("{name}\n{rows}").as_bytes()).unwrap();
        let examples = state.get("examples").unwrap();
        assert_eq!(examples.get("name").and_then(Json::as_str), Some(name));
        assert_eq!(examples.get("train").and_then(Json::as_u64), Some(18));
        // A bad file says why and leaves the good one in place.
        let e = post(app, "/api/examples", b"bad.csv\na,b\nc\n").unwrap_err();
        assert_eq!(e.status, 400);
        assert!(e.message.starts_with("Line 2: "), "{}", e.message);
        assert_eq!(app.lock().examples.as_ref().unwrap().name, name);
    }

    #[test]
    fn every_start_has_its_own_token() {
        let (a, b) = (new_token().unwrap(), new_token().unwrap());
        assert_eq!(a.len(), 32);
        assert_ne!(a, b);
    }

    #[test]
    fn the_room_of_a_model_is_said_in_plain_words() {
        let app = app();
        let text = |room| app.room_text(Some(&room));
        let gib = 1 << 30;
        let (weights, bytes) = (Weights::Bf16, 3 * gib + 1);
        assert_eq!(
            text(Ok(Room::Fits { weights, bytes })).1,
            "Fits: needs 3.1 GB of your 16 GB."
        );
        let (weights, bytes) = (Weights::Q4, 5 * gib);
        assert_eq!(
            text(Ok(Room::Fits { weights, bytes })).1,
            "Fits with smaller weights: needs 5 GB of your 16 GB. Each weight takes 4 bits \
             in place of 16, which can make the answers a little worse."
        );
        let (weights, bytes) = (Weights::Bf16, 12 * gib);
        assert_eq!(
            text(Ok(Room::Fits { weights, bytes })).1,
            "Fits: needs 12 GB of your 16 GB. Close other large programs before you train."
        );
        assert_eq!(
            text(Ok(Room::TooBig { least: 14 * gib })),
            (
                "false",
                "Does not fit: needs at least 14 GB and training can use 12 of your 16 GB. Try \
                 a smaller model. The number before the B in a name says how large it is."
                    .into()
            )
        );
        let refused = text(Err(Refusal::new("It is locked.".into())));
        assert_eq!(refused, ("false", "It is locked.".into()));
        assert_eq!(app.room_text(None).0, "null");
    }

    /// The page loads nothing from the web, and the server knows it again.
    #[test]
    fn the_page_is_whole() {
        assert!(INDEX.contains(TITLE));
        assert_eq!(INDEX.matches("{{token}}").count(), 1);
        for text in [INDEX, STYLE, SCRIPT] {
            for out in ["src=\"http", "url(", "@import", "import "] {
                assert!(!text.contains(out), "{out}");
            }
        }
    }

    /// The script finds each part of the page by an id that no other part
    /// has.
    #[test]
    fn the_script_finds_every_part_of_the_page() {
        let names = |text: &str, before: &str| -> Vec<String> {
            let parts = text.split(before).skip(1);
            parts
                .filter_map(|p| Some(p.split_once('"')?.0.to_string()))
                .collect()
        };
        let mut ids = names(INDEX, " id=\"");
        ids.sort();
        let all = ids.len();
        ids.dedup();
        assert_eq!(ids.len(), all, "an id is there twice");
        let used = names(SCRIPT, "$(\"");
        assert!(used.len() > 50, "{used:?}");
        for id in used {
            assert!(ids.contains(&id), "{id}");
        }
    }
}
