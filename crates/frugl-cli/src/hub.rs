//! Hugging Face model ids. `frugl chat`, `serve` and `new` take an id such
//! as `HuggingFaceTB/SmolLM2-135M-Instruct` in place of a model's directory
//! or config.json, and download the files they read to
//! `~/.cache/frugl/hf/OWNER/NAME`. frugl uses no crates, so the system's
//! `curl` downloads them. A model that Hugging Face's own library has
//! downloaded with every file is used from its cache instead.
//!
//! Each file is downloaded to a name ending in `.part` and renamed when it
//! is whole and, for the large files that Hugging Face lists a SHA-256
//! for, matches it. So a file with its own name is always complete, and a
//! stopped download resumes from its `.part` file. The file `.commit` names
//! the commit of the first file, and all others come from it, also when the
//! model has changed on Hugging Face since. The weights come last,
//! so a directory that has them has every file and is used without asking
//! Hugging Face. A frugl that downloads a model locks its directory, and
//! another that wants the same model waits for it.

use crate::sha256::Sha256;
use frugl_train::json::Json;
use frugl_train::names::{CONFIG, INDEX, MISTRAL, TOKENIZER, WEIGHTS, model_file, name_of};
use frugl_train::{HOME, Rounder, Weights};
use std::fs::File;
use std::io::{IsTerminal, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::Mutex;
use std::time::Duration;

/// The files that [`plan`] lists.
const SMALL: [&str; 6] = [
    "generation_config.json",
    "tokenizer_config.json",
    "chat_template.jinja",
    TOKENIZER,
    INDEX,
    CONFIG,
];

/// The branch that files come from if Hugging Face names no commit.
const MAIN: &str = "main";

/// Holds the commit that the files next to it are from.
const COMMIT: &str = ".commit";

/// Where Qwen 4 keeps its `tokenizer.json` and `chat_template.jinja`. frugl
/// saves them next to `config.json`, as other models have them.
const COMPAT: &str = "tokenizer-compat/";

/// The name of a file of a model without that directory.
fn plain_name(file: &str) -> &str {
    file.strip_prefix(COMPAT).unwrap_or(file)
}

/// The name of the file `name` of the model in `dir`.
fn name_in(dir: &Path, name: &'static str) -> &'static str {
    name_of(|f| dir.join(f).exists(), name)
}

/// What a command reads of a model.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Need {
    /// `config.json` for `frugl new`, and the index of split weights,
    /// whose presence tells `frugl new` that the program reads several
    /// files.
    Config,
    /// The tokenizer and the chat template that `frugl check --chat` reads,
    /// without the weights.
    Chat,
    /// Everything that `frugl chat` and `frugl serve` read.
    Model,
    /// The weights and the tokenizer that `frugl score --choices` reads,
    /// also of a base model without a chat template.
    Text,
    /// What `frugl download` gets: as `Model`, but a base model may lack the
    /// chat template.
    All,
}

/// Why a model did not come from Hugging Face, with the message of the
/// commands that take an id.
#[derive(Debug)]
pub enum Miss {
    /// Hugging Face has no such model, or it is private.
    Unknown(String),
    /// Its files need a license to be accepted with a login.
    Locked(String),
    /// Hugging Face did not answer.
    Offline(String),
    /// frugl did not ask: there is no curl or `HF_HUB_OFFLINE` is set.
    NotAsked(String),
    /// A file came that is not the one Hugging Face lists.
    Damaged(String),
    /// The disk took no more of a file.
    Full(String),
    Other(String),
}

impl From<String> for Miss {
    fn from(e: String) -> Miss {
        Miss::Other(e)
    }
}

impl From<Miss> for String {
    fn from(m: Miss) -> String {
        match m {
            Miss::Unknown(e)
            | Miss::Locked(e)
            | Miss::Offline(e)
            | Miss::NotAsked(e)
            | Miss::Damaged(e)
            | Miss::Full(e)
            | Miss::Other(e) => e,
        }
    }
}

/// Whether `s` reads as a Hugging Face model id, `OWNER/NAME`. A missing
/// file that frugl reads, such as `models/config.json`, does not.
pub fn is_id(s: &str) -> bool {
    let part = |p: &str| {
        p.len() <= 96
            && p.starts_with(|c: char| c.is_ascii_alphanumeric())
            && p.chars()
                .all(|c| c.is_ascii_alphanumeric() || "-_.".contains(c))
    };
    let file = [".json", ".frugl", ".fgir", ".safetensors"]
        .iter()
        .any(|e| s.ends_with(e));
    matches!(s.split_once('/'), Some((owner, name)) if part(owner) && part(name)) && !file
}

/// `path` if it exists. Otherwise `path` is a Hugging Face model id, and
/// this is the directory of its downloaded files, or for [`Need::Config`]
/// the config.json in it, after downloading those that are missing.
pub fn local(path: &str, need: Need) -> Result<String, String> {
    local_checked(path, need, |_| Ok(()))
}

/// The config.json of the model `path`: an id, whose config.json downloads if
/// it has to, a directory or the file itself.
pub fn config(path: &str) -> Result<String, String> {
    let file = local(path, Need::Config)?;
    match Path::new(&file).is_dir() {
        true => Ok(model_file(Path::new(&file), CONFIG).display().to_string()),
        false => Ok(file),
    }
}

/// As [`local`], but a download runs `fits` on the model's directory once
/// it has every file but the weights, and stops if `fits` fails. So a
/// model that does not fit is refused before its weights download.
pub fn local_checked(
    path: &str,
    need: Need,
    fits: impl FnOnce(&str) -> Result<(), String>,
) -> Result<String, String> {
    if Path::new(path).exists() || !is_id(path) {
        return Ok(path.into());
    }
    let cache = frugl_train::default_cache().ok_or_else(no_cache)?;
    let dir = match kept(&cache, path, need) {
        Some(dir) => dir,
        None => {
            let dir = model_dir(&cache, path);
            fetch(path, &dir, need, None, || fits(&utf8(dir.clone())?))?;
            dir
        }
    };
    match need {
        Need::Config => utf8(model_file(&dir, CONFIG)),
        Need::Chat | Need::Model | Need::Text | Need::All => utf8(dir),
    }
}

/// `frugl download MODEL`: downloads the model's files unless they are in
/// the cache and prints their directory. A base model without a chat
/// template is fine, as `frugl new` and `frugl score --choices` take one.
/// `--weights q4` or `q8` keeps the weights rounded, and `--no-weights` gets all
/// but them, which `frugl train --host-memory` then brings one file at a time.
pub fn download(path: &str, args: &[String]) -> Result<(), String> {
    let dir = match args {
        [] => local(path, Need::All)?,
        [o, name] if o == "--weights" => match Weights::parse(name) {
            Some(w @ (Weights::Q4 | Weights::Q8)) => rounded(path, w)?,
            _ => return Err(format!("`--weights` of download is q4 or q8, not `{name}`")),
        },
        [o] if o == "--no-weights" => local(path, Need::Chat)?,
        [o] if o == "--weights" => return Err("`--weights` needs q4 or q8 after it".into()),
        [_, _, a, ..] if args[0] == "--weights" => {
            return Err(crate::help::unknown_option("download", a));
        }
        [a, ..] => return Err(crate::help::unknown_option("download", a)),
    };
    println!("{dir}");
    Ok(())
}

/// The directory of the files of model `id` with its matrices rounded to
/// `weights`, after downloading those that are missing. It is beside that of
/// the original, so no command takes one for the other.
fn rounded(id: &str, weights: Weights) -> Result<String, String> {
    if Path::new(id).exists() || !is_id(id) {
        return Err(format!(
            "`--weights` rounds a model while it downloads, so it needs a Hugging Face id and \
             not {id}"
        ));
    }
    let cache = frugl_train::default_cache().ok_or_else(no_cache)?;
    let (owner, name) = id.split_once('/').unwrap();
    let kind = weights.dtype().to_string();
    let dir = cache.join(kind).join(owner).join(name);
    if !complete(&dir, Need::All) {
        fetch(id, &dir, Need::All, Some(weights), || Ok(()))?;
    }
    utf8(dir)
}

/// How `frugl` with `command` runs `model`, whose small files are in `dir`, from the
/// disk, or what else to do if its weights are rounded already.
pub fn from_the_disk(command: &str, model: &str, dir: &str) -> String {
    let config = std::fs::read(model_file(Path::new(dir), CONFIG)).unwrap_or_default();
    match Rounder::new(&config, true, Weights::Q4) {
        Ok(_) => format!(
            "In 4 bits its experts stay on the disk: frugl {command} $(frugl download {model} \
             --weights q4) --weights q4"
        ),
        Err(_) => "Use a computer with more memory or a model that frugl rounds to 4 bits".into(),
    }
}

/// `p` as text.
fn utf8(p: PathBuf) -> Result<String, String> {
    (p.into_os_string().into_string())
        .map_err(|p| format!("{}: frugl needs a path in UTF-8", Path::new(&p).display()))
}

/// The directory that has every file of model `id` that `need` reads: in
/// frugl's cache directory `cache`, or in that of Hugging Face's library.
fn kept(cache: &Path, id: &str, need: Need) -> Option<PathBuf> {
    let dir = model_dir(cache, id);
    if complete(&dir, need) {
        return Some(dir);
    }
    hf_home().and_then(|h| hf_snapshot(&hf_hub(h), id, need))
}

/// The directory of model `id` if all its files are on this computer.
pub fn downloaded(id: &str) -> Option<PathBuf> {
    kept(&frugl_train::default_cache()?, id, Need::Model)
}

/// Whether the config.json of model `id` is on this computer.
pub fn has_config(id: &str) -> bool {
    frugl_train::default_cache().is_some_and(|c| kept(&c, id, Need::Config).is_some())
}

/// The name of the model whose weights are in `file`, by which `frugl chat`
/// and PEFT find it: its id if the file is in frugl's cache or in that of
/// Hugging Face's library, and otherwise its folder. `None` if the folder is not
/// that of a model with these weights.
pub fn model_name(file: &Path) -> Option<String> {
    let dir = std::path::absolute(crate::dir_of(file)).ok()?;
    // Without links and `..`, which would hide the cache.
    let real = dir.canonicalize().ok()?;
    let name = file.file_name()?;
    let weights = [WEIGHTS, INDEX].map(|f| name_in(&dir, f));
    if !weights.iter().any(|f| name == *f) || !model_file(&dir, CONFIG).is_file() {
        return None;
    }
    let text = |p: &Path| p.to_str().map(String::from);
    let own = || {
        let hf = (frugl_train::default_cache()?.join("hf").canonicalize()).ok()?;
        let id = text(real.strip_prefix(hf).ok()?)?;
        Some(id.replace(std::path::MAIN_SEPARATOR, "/"))
    };
    let library = || {
        let all = real.parent().filter(|d| d.ends_with("snapshots"))?;
        let repo = text(Path::new(all.parent()?.file_name()?))?;
        Some(repo.strip_prefix("models--")?.replacen("--", "/", 1))
    };
    let id = own().or_else(library).filter(|id| is_id(id));
    id.or_else(|| text(&dir))
}

/// The directory that frugl downloads model `id` to.
pub fn cache_dir(id: &str) -> Result<PathBuf, String> {
    let cache = frugl_train::default_cache();
    Ok(model_dir(&cache.ok_or_else(no_cache)?, id))
}

/// What a computer without a home folder gets.
fn no_cache() -> String {
    format!(
        "frugl keeps downloaded models in ~/.cache/frugl/hf, but {HOME} is not set. \
         Set {HOME} or XDG_CACHE_HOME"
    )
}

/// The files in the model directory `dir` that hold its weights, with
/// their index if there are several.
pub fn weight_files(dir: &Path) -> Result<Vec<String>, String> {
    let whole = name_in(dir, WEIGHTS);
    if dir.join(whole).is_file() {
        return Ok(vec![whole.into()]);
    }
    let index = model_file(dir, INDEX);
    let bytes = std::fs::read(&index).map_err(|e| crate::file_error(&index, &e))?;
    let files = frugl_train::safetensors::index_files(&bytes)
        .map_err(|e| format!("{}: {e}", index.display()))?;
    Ok([vec![name_in(dir, INDEX).into()], files].concat())
}

/// The bytes of model `id` that a download has brought so far, with those
/// of a file that is not whole yet.
pub fn downloaded_bytes(id: &str) -> u64 {
    let Some(cache) = frugl_train::default_cache() else {
        return 0;
    };
    let Ok(files) = std::fs::read_dir(model_dir(&cache, id)) else {
        return 0;
    };
    files
        .filter_map(|f| Some(f.ok()?.metadata().ok()?.len()))
        .sum()
}

/// Whether a switch of Hugging Face's own library with the value `v` is on.
fn is_on(v: &std::ffi::OsStr) -> bool {
    ["1", "on", "yes", "true"]
        .iter()
        .any(|t| v.eq_ignore_ascii_case(t))
}

/// The value of the environment variable `name`, unless it is empty.
fn var(name: &str) -> Option<std::ffi::OsString> {
    std::env::var_os(name).filter(|v| !v.is_empty())
}

/// The directory of Hugging Face's own library, as it finds it: `$HF_HOME`
/// or `huggingface` in the cache directory.
fn hf_home() -> Option<PathBuf> {
    let cache = || var("XDG_CACHE_HOME").map(PathBuf::from);
    var("HF_HOME").map(PathBuf::from).or_else(|| {
        let home = || Some(PathBuf::from(var(HOME)?).join(".cache"));
        Some(cache().or_else(home)?.join("huggingface"))
    })
}

/// The directory where Hugging Face's library keeps models, `$HF_HUB_CACHE`
/// or `hub` in its directory `home`.
fn hf_hub(home: PathBuf) -> PathBuf {
    var("HF_HUB_CACHE").map_or(home.join("hub"), PathBuf::from)
}

/// Whether `file`, without a link in its path, is one that Hugging Face's
/// library downloaded to its cache. The folder of a model there can be a link
/// to another disk.
pub fn in_hf_cache(file: &Path) -> bool {
    let models = hf_home().and_then(|home| std::fs::read_dir(hf_hub(home)).ok());
    (models.into_iter().flatten().flatten())
        .filter(|d| d.file_name().to_string_lossy().starts_with("models--"))
        .filter_map(|d| d.path().join("blobs").canonicalize().ok())
        .any(|blobs| file.starts_with(blobs))
}

/// A directory of model `id` in `hub`, the cache of Hugging Face's library,
/// with every file of the model that frugl reads: that of the commit the
/// library last downloaded from the main branch, or another. The library
/// gives a file its name only when it is whole.
fn hf_snapshot(hub: &Path, id: &str, need: Need) -> Option<PathBuf> {
    let repo = hub.join(format!("models--{}", id.replace('/', "--")));
    let mut dirs: Vec<PathBuf> = std::fs::read_dir(repo.join("snapshots"))
        .ok()?
        .filter_map(|e| Some(e.ok()?.path()))
        .collect();
    dirs.sort();
    if let Ok(main) = std::fs::read_to_string(repo.join("refs/main")) {
        let main = dirs
            .iter()
            .position(|d| d.file_name().is_some_and(|n| n == main.trim()));
        if let Some(i) = main {
            dirs[..=i].rotate_right(1);
        }
    }
    // config.json alone does not show whether the weights are split, so
    // even frugl new uses only a whole model from there.
    let need = match need {
        Need::Text => Need::Text,
        _ => Need::Model,
    };
    dirs.into_iter().find(|d| complete(d, need))
}

/// The directory of model `id` in the cache directory `cache`.
fn model_dir(cache: &Path, id: &str) -> PathBuf {
    let (owner, name) = id.split_once('/').unwrap();
    cache.join("hf").join(owner).join(name)
}

/// Whether `dir` has every file that `need` reads. Only a whole file has
/// its own name, so this needs no network.
fn complete(dir: &Path, need: Need) -> bool {
    missing(dir, need).is_empty()
}

/// The files that `need` reads and `dir` lacks.
fn missing(dir: &Path, need: Need) -> Vec<String> {
    let has = |f: &str| dir.join(f).is_file();
    let mut files = Vec::new();
    let config = name_in(dir, CONFIG);
    if !has(config) {
        files.push(config.to_string());
    }
    if need == Need::Config {
        return files;
    }
    let tokenizer = name_in(dir, TOKENIZER);
    if !has(tokenizer) {
        files.push(tokenizer.into());
    }
    // A tekken.json comes without a template.
    let template =
        tokenizer != TOKENIZER || has("tokenizer_config.json") || has("chat_template.jinja");
    if need != Need::Text && !template {
        files.push("tokenizer_config.json or chat_template.jinja".into());
    }
    if need == Need::Chat {
        return files;
    }
    let split = || {
        let index = std::fs::read(model_file(dir, INDEX)).ok()?;
        frugl_train::safetensors::index_files(&index).ok()
    };
    let whole = name_in(dir, WEIGHTS);
    if !has(whole) {
        // The parts of split weights are named after it.
        let start = whole.replace(".safetensors", "-");
        let part = |e: std::fs::DirEntry| e.file_name().to_string_lossy().starts_with(&start);
        let parts = || std::fs::read_dir(dir).is_ok_and(|all| all.flatten().any(part));
        let weights = split().unwrap_or_else(|| {
            vec![match parts() {
                true => name_in(dir, INDEX).into(),
                false => whole.into(),
            }]
        });
        files.extend(weights.into_iter().filter(|f| !has(f)));
    }
    files
}

/// The folder in that of a rounded model for the file that is not rounded yet.
const WHOLE: &str = ".whole";

/// Downloads the files of model `id` that `need` reads to `dir`, skipping
/// those it has. `fits` runs before the weights download. With `round` each file
/// of the weights is rounded and the original deleted before the next one.
fn fetch(
    id: &str,
    dir: &Path,
    need: Need,
    round: Option<Weights>,
    fits: impl FnOnce() -> Result<(), String>,
) -> Result<(), String> {
    let hub = Hub::from_env();
    let latest = hub.repo(id).map_err(|m| match m {
        Miss::Offline(e) | Miss::NotAsked(e) => format!("{e}.\n{}", copy_hint(id, dir, need)),
        m => m.into(),
    })?;
    plan(id, &latest, need)?;
    frugl_codegen_c::create_private_dir_all(dir).map_err(|e| crate::file_error(dir, &e))?;
    let held = &lock(dir, id)?;
    // Another frugl may have downloaded the files while this one waited.
    if complete(dir, need) {
        return Ok(());
    }
    let repo = &hub.same_commit(id, latest, dir, need)?;
    let (files, split) = plan(id, repo, need)?;
    match need {
        Need::Config => eprintln!(
            "Downloading the {} of {id} to {}",
            name_of(|f| repo.has(f), CONFIG),
            dir.display()
        ),
        Need::Chat => eprintln!(
            "Downloading the tokenizer and the chat template of {id} to {}",
            dir.display()
        ),
        Need::Model | Need::Text | Need::All => eprintln!(
            "Downloading {id} to {}. If it stops, run the same command again to resume.",
            dir.display()
        ),
    }
    for f in &files {
        hub.download(id, repo, f, dir, held)?;
    }
    if matches!(need, Need::Config | Need::Chat) {
        return Ok(());
    }
    check(id, dir, split, need)?;
    fits()?;
    let weights = weights(id, repo, split, dir)?;
    let of = |f: &RepoFile| f.size.filter(|_| weights.contains(&f.name));
    let bytes = repo.files.iter().filter_map(of).sum();
    if bytes > 0 {
        eprintln!("The weights are {}", frugl_plan::fmt_bytes(bytes));
    }
    let Some(to) = round else {
        for f in &weights {
            hub.download(id, repo, f, dir, held)?;
        }
        return Ok(());
    };
    let config = model_file(dir, CONFIG);
    let config = std::fs::read(&config).map_err(|e| crate::file_error(&config, &e))?;
    let rounder = Rounder::new(&config, split, to).map_err(|e| format!("{id}: {e}"))?;
    let kind = to.dtype();
    eprintln!("Each file is rounded to {kind} and the original deleted before the next one");
    // A file of another commit must not become one of this model.
    let whole = dir.join(format!("{WHOLE}-{}", repo.sha));
    let error = |e| crate::file_error(&whole, &e);
    for f in weights.iter().filter(|f| !dir.join(f).is_file()) {
        std::fs::create_dir_all(&whole).map_err(error)?;
        hub.download(id, repo, f, &whole, held)?;
        rounder.file(&whole.join(f), &dir.join(f))?;
        std::fs::remove_file(whole.join(f)).map_err(error)?;
    }
    // It is empty now, or was never made.
    let _ = std::fs::remove_dir(&whole);
    Ok(())
}

/// The folder in that of a model for what a run downloads one file at a time.
/// No other command writes there. A file that a run did not finish waits there
/// for the next one.
const ONE: &str = ".one-at-a-time";

/// The files of a model in frugl's cache that are not here. A run downloads
/// each when it reads its weights and deletes it after that.
pub struct OneAtATime {
    hub: Hub,
    id: String,
    repo: Repo,
    dir: PathBuf,
    /// The lock of `dir` while the run reads files.
    held: Mutex<Option<File>>,
    /// The file that comes in pieces and what hashes those that are here.
    hashed: Mutex<Option<(String, Hashing)>>,
    /// Where Hugging Face sent the first request for that file. The others go
    /// there, as it answers few requests from one network in five minutes.
    address: Mutex<Option<String>>,
}

/// Hashes a piece of a file while the run reads it.
type Hashing = std::thread::JoinHandle<std::io::Result<Sha256>>;

/// The name of a piece of a file in [`ONE`].
const PIECE: &str = "piece";

/// How many connections bring a piece. One had 67 MB a second from Hugging Face
/// where four had 280.
const CONNECTIONS: u64 = 4;

/// Frees the hole before a piece. A Mac fills it when the file closes, and
/// then a file that comes in pieces takes the room of every piece so far.
#[cfg(unix)]
fn keep_hole(file: &File, before: u64) {
    use std::os::fd::AsRawFd;
    // Both systems punch whole blocks of this size.
    const BLOCK: u64 = 4096;
    let len = before / BLOCK * BLOCK;
    if len == 0 {
        return;
    }
    let fd = file.as_raw_fd();
    #[cfg(target_os = "macos")]
    {
        #[repr(C)]
        struct Hole {
            flags: u32,
            reserved: u32,
            offset: i64,
            length: i64,
        }
        const F_PUNCHHOLE: i32 = 99;
        unsafe extern "C" {
            fn fcntl(fd: i32, cmd: i32, ...) -> i32;
        }
        let mut hole = Hole {
            flags: 0,
            reserved: 0,
            offset: 0,
            length: len as i64,
        };
        // SAFETY: `file` is open for writing and `hole` names bytes before the
        // piece, which this call only frees.
        let _ = unsafe { fcntl(fd, F_PUNCHHOLE, &mut hole) };
    }
    #[cfg(target_os = "linux")]
    {
        const KEEP_SIZE: i32 = 0x01;
        const PUNCH_HOLE: i32 = 0x02;
        unsafe extern "C" {
            fn fallocate(fd: i32, mode: i32, offset: i64, len: i64) -> i32;
        }
        // SAFETY: as on macOS.
        let _ = unsafe { fallocate(fd, KEEP_SIZE | PUNCH_HOLE, 0, len as i64) };
    }
    #[cfg(not(any(target_os = "macos", target_os = "linux")))]
    let _ = fd;
}

impl OneAtATime {
    /// Those of the weights that `index` names. `None` if all are here or if
    /// `index` is not that of a model that `frugl download` or `frugl new` got.
    pub fn of(index: &Path) -> Result<Option<OneAtATime>, String> {
        let Some(id) = model_name(index).filter(|id| is_id(id)) else {
            return Ok(None);
        };
        let dir = cache_dir(&id)?;
        let own = model_file(&dir, INDEX);
        if index.file_name() != own.file_name() || !frugl_train::same_file(&own, index) {
            return Ok(None);
        }
        let files = weight_files(&dir)?;
        if files.iter().all(|f| dir.join(f).is_file()) {
            return Ok(None);
        }
        let hub = Hub::from_env();
        let commit = std::fs::read_to_string(dir.join(COMMIT)).unwrap_or_default();
        let (status, body) = hub.ask(&format!("models/{id}/revision/{commit}?blobs=true"))?;
        if status != "200" {
            return Err(hub.answered(&status, &id).into());
        }
        let repo = parse_repo(&body)?;
        shards(
            &id,
            name_in(&dir, INDEX),
            &std::fs::read(index).map_err(|e| crate::file_error(index, &e))?,
            &repo,
        )?;
        Ok(Some(OneAtATime {
            hub,
            id,
            repo,
            dir,
            held: Mutex::new(None),
            hashed: Mutex::new(None),
            address: Mutex::new(None),
        }))
    }

    /// Deletes what lies there but for the headers and files whose names start
    /// with `name`.
    fn clear(&self, name: &str) -> Result<(), String> {
        let own = self.own();
        for old in std::fs::read_dir(&own).map_err(|e| crate::file_error(&own, &e))? {
            let old = old.map_err(|e| crate::file_error(&own, &e))?.path();
            let is = |f: &str| f.starts_with(name) || f.ends_with(".head");
            if !(old.file_name().and_then(|f| f.to_str())).is_some_and(is) {
                std::fs::remove_file(&old).map_err(|e| crate::file_error(&old, &e))?;
            }
        }
        Ok(())
    }

    fn own(&self) -> PathBuf {
        self.dir.join(ONE)
    }

    /// The first `bytes` bytes of `file`, or fewer if it is shorter.
    fn start_of(&self, file: &str, bytes: u64) -> Result<Vec<u8>, String> {
        let url = format!(
            "{}/{}/resolve/{}/{file}",
            self.hub.endpoint, self.id, self.repo.sha
        );
        let to = self.own().join(format!("{file}.head"));
        let range = format!("0-{}", bytes - 1);
        let args = ["--fail", "--range", &range, "--output"].map(std::ffi::OsStr::new);
        let args = [&args[..], &[to.as_os_str(), url.as_ref()]].concat();
        let mut tries = 0;
        let out = loop {
            let out = self.hub.curl(&args, PATIENT, None)?.wait_with_output();
            let out = out.map_err(|e| format!("curl: {}", frugl_train::io_message(&e)))?;
            let http = http_status(&out.stdout);
            if waits(&http, &mut tries) {
                continue;
            }
            if !resumes(out.status.code(), &http) || tries == RETRIES {
                break out;
            }
            tries += 1;
            std::thread::sleep(Duration::from_secs(3));
        };
        if !out.status.success() {
            return Err(format!(
                "the header of {file} did not download: {}. Run the same command again",
                curl_error(&out.stderr)
            ));
        }
        std::fs::read(&to).map_err(|e| crate::file_error(&to, &e))
    }
}

impl frugl_train::Files for OneAtATime {
    fn head(&self, name: &str) -> Result<(File, u64), String> {
        let own = self.own();
        let error = |e| crate::file_error(&own, &e);
        let mut held = self.held.lock().unwrap();
        if held.is_none() {
            *held = Some(lock(&self.dir, &self.id)?);
            std::fs::create_dir_all(&own).map_err(error)?;
            // Of no use to this run and large.
            let _ = std::fs::remove_file(own.join(PIECE));
        }
        let size = self.repo.find(name).and_then(|f| f.size);
        let size = size.ok_or_else(|| format!("Hugging Face does not say how large {name} is"))?;
        let end = |b: &[u8]| {
            let n = b.first_chunk().map_or(0, |n| u64::from_le_bytes(*n));
            n.saturating_add(8).min(size)
        };
        let mut bytes = self.start_of(name, 1 << 18)?;
        if end(&bytes) > bytes.len() as u64 {
            bytes = self.start_of(name, end(&bytes))?;
        }
        bytes.truncate(end(&bytes) as usize);
        let path = own.join(format!("{name}.head"));
        std::fs::write(&path, &bytes).map_err(error)?;
        Ok((File::open(&path).map_err(error)?, size))
    }

    fn bring(&self, name: &str) -> Result<File, String> {
        let held = self.held.lock().unwrap();
        let held = held
            .as_ref()
            .ok_or("internal error: the model is not locked")?;
        let own = self.own();
        // The file before, or one that an earlier run did not finish.
        self.clear(name)?;
        // Nobody may be there to start a run of hours again.
        let (mut tries, mut damaged) = (0, 0);
        while let Err(e) = (self.hub).download(&self.id, &self.repo, name, &own, held) {
            let Some(seconds) = again(&e, &mut tries, &mut damaged) else {
                return Err(e.into());
            };
            eprintln!("  {}", String::from(e));
            eprintln!("  frugl does so in {seconds} seconds");
            std::thread::sleep(Duration::from_secs(seconds));
        }
        File::open(own.join(name)).map_err(|e| crate::file_error(&own, &e))
    }

    fn piece(&self, name: &str, range: std::ops::Range<u64>) -> Result<File, String> {
        let held = self.held.lock().unwrap();
        let held = held
            .as_ref()
            .ok_or("internal error: the model is not locked")?;
        let path = self.own().join(PIECE);
        let error = |e| crate::file_error(&path, &e);
        let mut hashed = self.hashed.lock().unwrap();
        let before = match hashed.take() {
            // It has read the piece before when it ends.
            Some((of, hash)) if of == name && range.start > 0 => hash
                .join()
                .expect("hashing does not panic")
                .map_err(error)?,
            _ if range.start > 0 => return Err("internal error: a piece is missing".into()),
            _ => {
                self.clear(PIECE)?;
                *self.address.lock().unwrap() = None;
                eprintln!("  {name}");
                Sha256::new()
            }
        };
        let file = File::create(&path).map_err(error)?;
        let url = format!(
            "{}/{}/resolve/{}/{name}",
            self.hub.endpoint, self.id, self.repo.sha
        );
        let size = (range.end - range.start).div_ceil(CONNECTIONS).max(1);
        std::thread::scope(|s| {
            let jobs: Vec<_> = (range.clone().step_by(size as usize))
                .map(|at| {
                    let part = at..range.end.min(at + size);
                    s.spawn(|| (self.hub).part(&url, &self.address, part, &path, held))
                })
                .collect();
            jobs.into_iter()
                .try_for_each(|j| j.join().expect("a download does not panic"))
        })?;
        // A Mac fills the hole before the piece when the file closes.
        #[cfg(unix)]
        keep_hole(&file, range.start);
        let from = File::open(&path).map_err(error)?;
        let hash = std::thread::spawn(move || {
            let mut hash = before;
            crate::sha256::range(&from, range, &mut hash)?;
            Ok(hash)
        });
        *hashed = Some((name.into(), hash));
        drop(file);
        File::open(&path).map_err(error)
    }

    fn check(&self) -> Result<(), String> {
        let Some((name, hash)) = self.hashed.lock().unwrap().take() else {
            return Ok(());
        };
        let hash = hash.join().expect("hashing does not panic");
        let hash = hash.map_err(|e| crate::file_error(&self.own().join(PIECE), &e))?;
        let want = self.repo.find(&name).and_then(|f| f.sha256.as_ref());
        match want.is_none_or(|want| *want == hash.hex()) {
            true => Ok(()),
            false => Err(format!(
                "the download of {name} does not match the SHA-256 that Hugging Face lists for \
                 it. Run the same command again to download it again"
            )),
        }
    }

    fn left(&self) -> u64 {
        // The headers stay beside the files.
        let files = std::fs::read_dir(self.own())
            .into_iter()
            .flatten()
            .flatten();
        let files = files.filter(|f| f.path().extension().is_none_or(|e| e != "head"));
        files.filter_map(|f| Some(f.metadata().ok()?.len())).sum()
    }

    fn end(&self) {
        let mut held = self.held.lock().unwrap();
        if held.is_some() {
            let _ = std::fs::remove_dir_all(self.own());
            *held = None;
        }
    }

    fn model(&self) -> String {
        format!("{} {}", self.id, self.repo.sha)
    }
}

/// A run that failed leaves the start of a file for the next one.
impl Drop for OneAtATime {
    fn drop(&mut self) {
        if self.held.get_mut().is_ok_and(|held| held.is_some()) {
            for file in std::fs::read_dir(self.own())
                .into_iter()
                .flatten()
                .flatten()
            {
                if file.path().extension().is_some_and(|e| e == "head") {
                    let _ = std::fs::remove_file(file.path());
                }
            }
            // Only if it is empty.
            let _ = std::fs::remove_dir(self.own());
        }
    }
}

/// How to get model `id` to `dir` on a computer without internet. The files
/// of Hugging Face's library are links, which a plain copy does not follow.
pub fn copy_hint(id: &str, dir: &Path, need: Need) -> String {
    if let Some(e) = closed(dir) {
        return e;
    }
    let lacks = missing(dir, need);
    let links = match cfg!(windows) {
        true => "",
        false => ". Copy with `cp -RL`, as some can be links",
    };
    format!(
        "{} lacks {}. Without internet: run `frugl download {id}` on a computer that has it and \
         copy all files of the folder that it prints to this one{links}",
        dir.display(),
        crate::list(&lacks)
    )
}

/// Fails if the model folder `dir`, which a person gave by its path, lacks a
/// file that `need` reads, and names each one.
pub fn whole(dir: &Path, need: Need) -> Result<(), String> {
    if let Some(e) = closed(dir) {
        return Err(e);
    }
    let mut lacks = missing(dir, need);
    // An index that names no weights is damaged. Its reader says how.
    if model_file(dir, INDEX).is_file() {
        lacks.retain(|f| f != name_in(dir, WEIGHTS));
    }
    if lacks.is_empty() {
        return Ok(());
    }
    Err(format!(
        "{} lacks {}. Copy all files of the model to it. On a computer with internet \
         `frugl download OWNER/NAME` prints the folder that has them",
        dir.display(),
        crate::list(&lacks)
    ))
}

/// The error for the folder `dir` if it is there and this user may not open
/// it. `frugl download` makes folders that only their user can open, so
/// another user's copy can be closed too.
fn closed(dir: &Path) -> Option<String> {
    let e = std::fs::metadata(model_file(dir, CONFIG)).err()?;
    (e.kind() == std::io::ErrorKind::PermissionDenied).then(|| {
        format!(
            "{}. You may not open this folder. Copy the model to a folder of your own, or let \
             the user who owns it run `chmod -R a+rX {}`",
            crate::file_error(dir, &e),
            crate::shell_arg(&dir.display().to_string())
        )
    })
}

/// The files with the weights of model `id`. Their index is in `dir`
/// already if they are `split`.
fn weights(id: &str, repo: &Repo, split: bool, dir: &Path) -> Result<Vec<String>, String> {
    if !split {
        return Ok(vec![name_of(|f| repo.has(f), WEIGHTS).to_string()]);
    }
    let index = model_file(dir, INDEX);
    let bytes = std::fs::read(&index).map_err(|e| crate::file_error(&index, &e))?;
    shards(id, name_in(dir, INDEX), &bytes, repo)
}

/// Locks the directory `dir` of model `id` until the file this returns is
/// closed, waiting while another frugl has it. Two downloads into the same
/// `.part` file would mix their bytes. The system frees the lock when
/// frugl and its curl end, however they end, so a stopped download leaves
/// no stale lock behind.
fn lock(dir: &Path, id: &str) -> Result<File, String> {
    let path = dir.join(".lock");
    let file = std::fs::OpenOptions::new()
        .create(true)
        .truncate(false)
        .write(true)
        .open(&path)
        .map_err(|e| crate::file_error(&path, &e))?;
    // On a file system without locks the download goes on as without one.
    if crate::lock::try_lock(&file, false) == Some(false) {
        eprintln!("Another frugl is downloading {id}. Waiting for it to finish.");
        crate::lock::lock(&file);
    }
    Ok(file)
}

/// Refuses the model in `dir` before its weights download if frugl cannot
/// run it or, unless `need` is `Text`, does not know its chat template.
fn check(id: &str, dir: &Path, split: bool, need: Need) -> Result<(), String> {
    let config = model_file(dir, CONFIG);
    let bytes = std::fs::read(&config).map_err(|e| crate::file_error(&config, &e))?;
    let new = frugl_train::NewOptions {
        batch: 1,
        context: 1,
        file: "chat.frugl".into(),
        sharded: split,
        lora: None,
        tune: frugl_train::Tune::Text,
    };
    frugl_train::hf_program(&bytes, &new).map_err(|e| format!("{}: {e}", config.display()))?;
    let path = model_file(dir, TOKENIZER);
    let tk = frugl_train::Tokenizer::read(&path)?;
    let base = || frugl_train::template_text(&path) == Ok(None);
    if need == Need::Text || need == Need::All && base() {
        return Ok(());
    }
    frugl_train::Told::find(&path, &tk)
        .map(|_| ())
        .map_err(|e| format!("{id}: {e}"))
}

/// What Hugging Face says about a model.
pub struct Repo {
    /// Its id as Hugging Face writes it, if the answer has one. An id in
    /// other capitals and the old id of a renamed model lead to it.
    pub id: Option<String>,
    /// Whether its files need a license to be accepted.
    pub gated: bool,
    /// What it is for, such as `text-generation`.
    pub task: Option<String>,
    /// The model that this one was made from, if it is one.
    pub base: Option<String>,
    /// Whether it is that model in other numbers and not trained further.
    pub quantized: bool,
    /// The commit that every file is downloaded from, so that they match.
    sha: String,
    files: Vec<RepoFile>,
}

impl Repo {
    pub fn has(&self, file: &str) -> bool {
        self.files.iter().any(|f| f.name == file)
    }

    /// The file that is saved as `name`, if it has one.
    pub fn find(&self, name: &str) -> Option<&RepoFile> {
        let mut all = self.files.iter().filter(|f| plain_name(&f.name) == name);
        all.clone().find(|f| f.name == name).or_else(|| all.next())
    }

    /// Whether the name of a file ends in `end`.
    pub fn has_kind(&self, end: &str) -> bool {
        self.files.iter().any(|f| f.name.ends_with(end))
    }
}

pub struct RepoFile {
    name: String,
    size: Option<u64>,
    /// The id of the file's contents in git. It goes in the name of a
    /// partly downloaded file, so a download resumes only into the same
    /// contents.
    blob: Option<String>,
    /// The SHA-256 of the contents, which Hugging Face lists for files
    /// kept with Git LFS, such as the weights.
    sha256: Option<String>,
}

/// Reads the answer of Hugging Face's `/api/models/OWNER/NAME?blobs=true`.
fn parse_repo(bytes: &[u8]) -> Result<Repo, String> {
    let bad = |e: &str| format!("Hugging Face's answer is not a model's files: {e}");
    let j = Json::parse(bytes).map_err(|e| bad(&e))?;
    let word = |s: &&str| !s.is_empty() && s.chars().all(|c| c.is_ascii_alphanumeric());
    let sha = j.get("sha").and_then(Json::as_str).filter(word);
    let Some(Json::Arr(siblings)) = j.get("siblings") else {
        return Err(bad("no `siblings` list"));
    };
    let files = siblings
        .iter()
        .map(|s| {
            Some(RepoFile {
                name: s.get("rfilename")?.as_str()?.to_string(),
                size: s.get("size").and_then(Json::as_u64),
                blob: s
                    .get("blobId")
                    .and_then(Json::as_str)
                    .filter(word)
                    .map(String::from),
                sha256: s
                    .get("lfs")
                    .and_then(|l| l.get("sha256")?.as_str())
                    .filter(|h| h.len() == 64 && h.bytes().all(|b| b.is_ascii_hexdigit()))
                    .map(str::to_ascii_lowercase),
            })
        })
        .collect::<Option<Vec<_>>>()
        .ok_or_else(|| bad("a file without `rfilename`"))?;
    let text = |name: &str| j.get(name).and_then(Json::as_str);
    let id = text("id").filter(|s| is_id(s)).map(String::from);
    // The tags name it as `base_model:OWNER/NAME`, with how the model was
    // made from it in the middle of some.
    let tags = match j.get("tags") {
        Some(Json::Arr(tags)) => &tags[..],
        _ => &[],
    };
    let mut bases: Vec<&str> = (tags.iter())
        .filter_map(|t| t.as_str()?.strip_prefix("base_model:")?.rsplit(':').next())
        .filter(|b| is_id(b) && Some(*b) != id.as_deref())
        .collect();
    bases.sort_unstable();
    bases.dedup();
    let quantized =
        (tags.iter().filter_map(Json::as_str)).any(|t| t.starts_with("base_model:quantized:"));
    Ok(Repo {
        gated: is_gated(&j),
        task: text("pipeline_tag").map(String::from),
        base: match bases[..] {
            [base] => Some(base.to_string()),
            _ => None,
        },
        quantized,
        id,
        sha: sha.unwrap_or(MAIN).to_string(),
        files,
    })
}

/// Whether the files of the model that the API describes as `j` need a
/// license to be accepted: `gated` is false or how people get access.
pub fn is_gated(j: &Json) -> bool {
    !matches!(j.get("gated"), None | Some(Json::Bool(false) | Json::Null))
}

/// The files of `repo` other than the weights that `need` reads, in the
/// order to download them, and whether the weights are split across
/// several files. `config.json` comes after the index of split weights, so
/// a directory with `config.json` shows `frugl new` whether they are.
fn plan<'r>(id: &str, repo: &'r Repo, need: Need) -> Result<(Vec<&'r str>, bool), String> {
    let has = |f: &str| repo.has(f);
    let [config, tokenizer, index, whole] =
        [CONFIG, TOKENIZER, INDEX, WEIGHTS].map(|f| name_of(has, f));
    let split = has(index) && !has(whole);
    if has("adapter_config.json") && !has(whole) && !split {
        let dir = id.rsplit('/').next().unwrap_or(id);
        return Err(format!(
            "{id} is a LoRA adapter, which frugl reads from a folder. Get it with \
             `hf download {id} --local-dir {dir}` and give frugl the folder {dir}"
        ));
    }
    if !has(config) {
        // The base of a fine-tune is another model, so it is not named.
        let base = repo.base.as_ref().filter(|_| repo.quantized);
        let original = base.map_or(String::new(), |base| {
            format!(
                ". This is a smaller copy of {base}, so give frugl that id. --weights q4 or q8 \
                 makes it small as it loads"
            )
        });
        return Err(format!(
            "{id} has no config.json. frugl reads a model's config.json and safetensors \
             files, as transformers does, and not GGUF files{original}"
        ));
    }
    let mut files = Vec::new();
    if need != Need::Config {
        let missing = if need != Need::Chat && !has(whole) && !split {
            Some(format!("{whole}, so it has no weights that frugl reads"))
        } else if repo.find(tokenizer).is_none() {
            Some(tokenizer.into())
        // A tekken.json comes without a template.
        } else if matches!(need, Need::Model | Need::Chat)
            && tokenizer == TOKENIZER
            && !has("tokenizer_config.json")
            && repo.find("chat_template.jinja").is_none()
        {
            let files = "tokenizer_config.json or chat_template.jinja";
            Some(format!("{files}, so its chat template is unknown"))
        } else {
            None
        };
        if let Some(m) = missing {
            return Err(format!("{id} has no {m}"));
        }
        let found = SMALL[..4].iter().filter_map(|f| repo.find(name_of(has, f)));
        files.extend(found.map(|f| f.name.as_str()));
    }
    if split {
        files.push(index);
    }
    files.push(config);
    Ok((files, split))
}

/// The files that the index `bytes` of model `id` names. Its name is `index`.
/// Each must be a file of `repo`.
fn shards(id: &str, index: &str, bytes: &[u8], repo: &Repo) -> Result<Vec<String>, String> {
    let files =
        frugl_train::safetensors::index_files(bytes).map_err(|e| format!("{id}: {index}: {e}"))?;
    for f in &files {
        if !repo.has(f) {
            return Err(format!(
                "{id}: {index} names `{f}`, which is not a file of the model"
            ));
        }
    }
    Ok(files)
}

/// Where models come from: `$HF_ENDPOINT`, as in Hugging Face's own
/// library, or huggingface.co, with the access token `$HF_TOKEN` or that
/// of `hf auth login`.
pub struct Hub {
    pub endpoint: String,
    token: Option<Token>,
}

struct Token {
    value: String,
    /// Where the token comes from, for messages, which never show it.
    from: String,
}

impl Hub {
    /// The same place without an access token.
    pub fn without_token(self) -> Hub {
        Hub {
            token: None,
            ..self
        }
    }

    /// Whether frugl has an access token to send.
    pub fn has_token(&self) -> bool {
        self.token.is_some()
    }

    pub fn from_env() -> Hub {
        let endpoint = var("HF_ENDPOINT").map_or("https://huggingface.co".into(), |e| {
            e.to_string_lossy().trim_end_matches('/').to_string()
        });
        let token = |value: String, from: String| {
            // As Hugging Face's library reads a token.
            let value = value.replace(['\r', '\n'], "").trim().to_string();
            (!value.is_empty()).then_some(Token { value, from })
        };
        let token = match std::env::var("HF_TOKEN") {
            Ok(t) if !t.is_empty() => token(t, "HF_TOKEN".into()),
            _ => hf_home().and_then(|h| {
                let path = h.join("token");
                let from = format!("the token in {}", path.display());
                token(std::fs::read_to_string(&path).ok()?, from)
            }),
        };
        Hub { endpoint, token }
    }

    /// Starts curl with `args`. It follows redirects, prints only errors
    /// and writes the HTTP status to stdout. It gives up on a connection
    /// that takes 30 seconds to open or sends nothing for `wait`. The token
    /// goes in through stdin, so it is not in the command line that other
    /// users can see, and curl sends it only to the endpoint, not to the
    /// hosts it is redirected to.
    /// With the lock `held` on the folder that curl writes to, no other frugl
    /// writes there until curl has ended, also if something kills this one.
    fn curl(
        &self,
        args: &[&std::ffi::OsStr],
        wait: Duration,
        held: Option<&File>,
    ) -> Result<Child, Miss> {
        self.curl_to(args, wait, held, None)
    }

    /// As [`Hub::curl`]. With `to` the body goes there and the last two lines of
    /// stderr are the address that it came from and the HTTP status.
    fn curl_to(
        &self,
        args: &[&std::ffi::OsStr],
        wait: Duration,
        held: Option<&File>,
        to: Option<File>,
    ) -> Result<Child, Miss> {
        if var("HF_HUB_OFFLINE").is_some_and(|v| is_on(&v)) {
            return Err(Miss::NotAsked(
                "HF_HUB_OFFLINE is set, so frugl downloads nothing".into(),
            ));
        }
        let mut c = curl_command();
        // Without --globoff a file name with [1-9] or {a,b} is many URLs.
        c.args(["--location", "--silent", "--show-error", "--globoff"])
            .args(["--connect-timeout", "30"])
            .args(["--speed-limit", "1", "--speed-time"])
            .arg(wait.as_secs().to_string())
            .args(["--user-agent", concat!("frugl/", env!("CARGO_PKG_VERSION"))])
            .arg("--write-out")
            .arg(match to {
                Some(_) => "%{stderr}\n%{url_effective}\n%{http_code}",
                None => "\n%{http_code}",
            })
            .args(args)
            .stdout(to.map_or_else(Stdio::piped, Stdio::from))
            .stderr(Stdio::piped());
        // Not to an address that the endpoint sent an earlier request to.
        let asks = |a: &&std::ffi::OsStr| a.to_string_lossy().starts_with(&self.endpoint);
        let token = self.token.as_ref().filter(|_| args.iter().any(asks));
        if token.is_some() {
            c.args(["--config", "-"]).stdin(Stdio::piped());
        } else {
            c.stdin(Stdio::null());
        }
        if let Some(lock) = held {
            crate::lock::share(lock, &mut c);
        }
        let mut child = c.spawn().map_err(|e| match e.kind() {
            std::io::ErrorKind::NotFound => Miss::NotAsked(
                "frugl downloads models with curl, which is not installed. With internet: \
                 install curl and run this again"
                    .into(),
            ),
            _ => Miss::Other(format!("curl: {}", frugl_train::io_message(&e))),
        })?;
        if let Some(t) = token {
            let t = t.value.replace('\\', "\\\\").replace('"', "\\\"");
            let mut stdin = child.stdin.take().unwrap();
            // A write fails only if curl has already ended, which its
            // status then says.
            let _ = writeln!(stdin, "header = \"Authorization: Bearer {t}\"");
        }
        Ok(child)
    }

    /// What the API answers at `path`: the HTTP status and the body.
    pub fn ask(&self, path: &str) -> Result<(String, Vec<u8>), Miss> {
        let url = format!("{}/api/{path}", self.endpoint);
        let mut tries = 0;
        let (status, body, stderr) = loop {
            let out = self
                .curl(&[url.as_ref()], PATIENT, None)?
                .wait_with_output()
                .map_err(|e| format!("curl: {}", frugl_train::io_message(&e)))?;
            let mut body = out.stdout;
            let at = body.iter().rposition(|&b| b == b'\n').unwrap_or(0);
            let status = http_status(&body.split_off(at));
            if !waits(&status, &mut tries) {
                break (status, body, out.stderr);
            }
        };
        match status.as_str() {
            "000" | "" => Err(Miss::Offline(format!(
                "could not reach {}: {}. Check the internet connection and run this again",
                self.endpoint,
                curl_error(&stderr)
            ))),
            _ => Ok((status, body)),
        }
    }

    /// The files of model `id` at the commit that the files in `dir` are
    /// from, which this keeps there. Files of an unknown commit, or of one
    /// that is gone or has not what `need` reads, are deleted unless
    /// `latest` has them, and the others come from `latest`.
    fn same_commit(&self, id: &str, latest: Repo, dir: &Path, need: Need) -> Result<Repo, Miss> {
        let path = dir.join(COMMIT);
        let old = std::fs::read_to_string(&path).unwrap_or_default();
        // An answer without a commit does not say which one it is of.
        if old == latest.sha && old != MAIN {
            return Ok(latest);
        }
        if !old.is_empty() && old.bytes().all(|b| b.is_ascii_hexdigit()) {
            let (status, body) = self.ask(&format!("models/{id}/revision/{old}?blobs=true"))?;
            match status.as_str() {
                "200" => {
                    let repo = parse_repo(&body)?;
                    if plan(id, &repo, need).is_ok() {
                        eprintln!(
                            "{id} has changed on Hugging Face since its download began. The rest \
                         comes from the same version. For the new one delete {}",
                            dir.display()
                        );
                        return Ok(repo);
                    }
                }
                "404" => {}
                c => return Err(self.answered(c, id)),
            }
        }
        let error = |p: &Path, e| crate::file_error(p, &e);
        let weights = |f: &&str| *f == WEIGHTS || f.ends_with(".safetensors");
        // Files in other folders are never downloaded, and a name must not
        // lead out of `dir`.
        let here = |f: &&str| !f.contains(['/', '\\', ':']);
        let listed = (latest.files.iter().map(|f| f.name.as_str())).filter(weights);
        let listed = listed.filter(here);
        let own = MISTRAL.map(|n| n.1);
        for name in SMALL.into_iter().chain([WEIGHTS]).chain(own).chain(listed) {
            let file = dir.join(name);
            // The start of a file, without a mark of what it is part of.
            let part = dir.join(format!("{name}.part"));
            if part.is_file() {
                std::fs::remove_file(&part).map_err(|e| error(&part, e))?;
            }
            if !file.is_file() {
                continue;
            }
            let known = latest.find(name);
            let same = match known.and_then(|f| f.sha256.as_ref()) {
                Some(want) => crate::sha256::file(&file).map_err(|e| error(&file, e))? == *want,
                None => false,
            };
            if !same {
                std::fs::remove_file(&file).map_err(|e| error(&file, e))?;
            }
        }
        std::fs::write(&path, &latest.sha).map_err(|e| error(&path, e))?;
        Ok(latest)
    }

    fn answered(&self, status: &str, id: &str) -> Miss {
        Miss::Other(format!(
            "{} answered HTTP {status} for {id}. Try again later",
            self.endpoint
        ))
    }

    /// The files of model `id` at its latest commit.
    pub fn repo(&self, id: &str) -> Result<Repo, Miss> {
        let (status, body) = self.ask(&format!("models/{id}?blobs=true"))?;
        match status.as_str() {
            "200" => Ok(parse_repo(&body)?),
            "401" | "403" | "404" => Err(Miss::Unknown(match &self.token {
                None => format!(
                    "no directory {id} here, and Hugging Face has no public model {id}. \
                     Check the spelling, or set HF_TOKEN for a private model"
                ),
                Some(t) => format!(
                    "no directory {id} here, and Hugging Face has no model {id} that {} can \
                     read. Check the spelling and the token",
                    t.from
                ),
            })),
            c => Err(self.answered(c, id)),
        }
    }

    /// Downloads the files of model `id` to `dir` that say what it is, all
    /// of them a few kilobytes, and gives the bytes of the whole model.
    pub fn bring_small(&self, id: &str, latest: Repo, dir: &Path) -> Result<u64, Miss> {
        plan(id, &latest, Need::Model)?;
        frugl_codegen_c::create_private_dir_all(dir).map_err(|e| crate::file_error(dir, &e))?;
        let held = &lock(dir, id)?;
        let repo = &self.same_commit(id, latest, dir, Need::Model)?;
        let (files, split) = plan(id, repo, Need::Model)?;
        for f in files
            .iter()
            .filter(|f| plain_name(f) != name_of(|f| repo.has(f), TOKENIZER))
        {
            self.download(id, repo, f, dir, held)?;
        }
        let weights = weights(id, repo, split, dir)?;
        let names = || (files.iter().copied()).chain(weights.iter().map(String::as_str));
        let sizes = repo.files.iter().filter(|f| names().any(|n| n == f.name));
        Ok(sizes.filter_map(|f| f.size).sum())
    }

    /// Downloads `file` of model `id` to `dir`, whose lock is `held`, unless
    /// `dir` has it, by its [`plain_name`].
    fn download(
        &self,
        id: &str,
        repo: &Repo,
        file: &str,
        dir: &Path,
        held: &File,
    ) -> Result<(), Miss> {
        let dest = dir.join(plain_name(file));
        if dest.is_file() {
            return Ok(());
        }
        let known = repo.files.iter().find(|r| r.name == file);
        let size = known.and_then(|r| r.size);
        let blob = known.and_then(|r| r.blob.as_deref());
        let tag = blob.map_or(String::new(), |b| format!(".{}", &b[..b.len().min(8)]));
        let part = dir.join(format!("{}{tag}.part", plain_name(file)));
        let len = |p: &Path| std::fs::metadata(p).map_or(0, |m| m.len());
        if size.is_some_and(|n| len(&part) > n) {
            std::fs::remove_file(&part).map_err(|e| crate::file_error(&part, &e))?;
        }
        if size == Some(0) {
            // curl writes no file for an empty one.
            File::create(&dest).map_err(|e| crate::file_error(&dest, &e))?;
            return Ok(());
        }
        let want = known.and_then(|r| r.sha256.as_deref());
        let sum = std::thread::scope(|s| {
            let (whole, wait) = std::sync::mpsc::channel();
            let sum = want.map(|_| s.spawn(|| crate::sha256::growing(&part, wait)));
            if size != Some(len(&part)) {
                self.get(id, repo, file, &part, size, held)?;
            }
            // Hashing takes seconds a gigabyte, so a large file says so.
            if want.is_some() && len(&part) >= 1_000_000_000 {
                eprintln!("  checking {file}");
            }
            let _ = whole.send(());
            let sum = sum.map(|s| s.join().expect("hashing does not panic"));
            let sum = sum.transpose().map_err(|e| crate::file_error(&part, &e))?;
            Ok::<_, Miss>(sum.flatten())
        })?;
        let got = len(&part);
        if let Some(n) = size.filter(|&n| n != got) {
            if got > n {
                let _ = std::fs::remove_file(&part);
            }
            return Err(Miss::Other(format!(
                "the download of {file} ended at {got} of {n} bytes. Run the same command \
                 again to resume it"
            )));
        }
        if let Some(want) = want
            && sum.is_none_or(|sum| sum != want)
        {
            // This also reads a file again that changed while it was hashed.
            let got = crate::sha256::file(&part).map_err(|e| crate::file_error(&part, &e))?;
            if got != want {
                let _ = std::fs::remove_file(&part);
                return Err(Miss::Damaged(format!(
                    "the download of {file} does not match the SHA-256 that Hugging Face lists \
                     for it, so frugl deleted it. Run the same command again to download it again"
                )));
            }
        }
        Ok(std::fs::rename(&part, &dest).map_err(|e| crate::file_error(&dest, &e))?)
    }

    /// Runs curl to download `file` to `part`, resuming from the bytes
    /// that `part` has, and shows how far it got. A transfer that stalls
    /// or loses its connection goes on with a new one. It ends after
    /// [`RETRIES`] new ones in a row that bring nothing.
    fn get(
        &self,
        id: &str,
        repo: &Repo,
        file: &str,
        part: &Path,
        size: Option<u64>,
        held: &File,
    ) -> Result<(), Miss> {
        let url = format!("{}/{id}/resolve/{}/{file}", self.endpoint, repo.sha);
        let have = || std::fs::metadata(part).map_or(0, |m| m.len());
        let (mut tries, mut wait) = (0, STALL);
        let out = loop {
            let before = have();
            let out = self.transfer(file, part, size, &url, wait, held)?;
            let http = http_status(&out.stdout);
            if waits(&http, &mut tries) {
                continue;
            }
            let resumes = resumes(out.status.code(), &http);
            let got = have();
            // A server that sent nothing at all may need longer to start.
            (tries, wait) = match got > before {
                true => (0, STALL),
                false => (tries, PATIENT),
            };
            if out.status.success() || !resumes || tries == RETRIES {
                break out;
            }
            tries += 1;
            let of = size.map_or(String::new(), |n| format!(" of {}", megabytes(n)));
            eprintln!(
                "  {file}: {}{of} are here and the rest follows over a new connection",
                megabytes(got)
            );
            std::thread::sleep(Duration::from_secs(1 + 2 * u64::from(got == before)));
        };
        let status = out.status;
        if status.success() {
            return Ok(());
        }
        let stopped = || {
            format!(
                "the download of {file} stopped: {}. Run the same command again to resume it",
                curl_error(&out.stderr)
            )
        };
        Err(match http_status(&out.stdout).as_str() {
            "401" | "403" => Miss::Locked(match &self.token {
                None => format!(
                    "{id} is gated: accept its license at {}/{id} and set HF_TOKEN to an access \
                     token from {}/settings/tokens",
                    self.endpoint, self.endpoint
                ),
                Some(t) => format!(
                    "{id} is gated and {} cannot read it: accept its license at {}/{id} with \
                     the account of the token",
                    t.from, self.endpoint
                ),
            }),
            c if is_error(c) => Miss::Other(format!(
                "{url} answered HTTP {c}. Run the same command again later"
            )),
            _ if status.code().is_none() => {
                Miss::Other("the download stopped. Run the same command again to resume it".into())
            }
            // curl could not write.
            _ if status.code() == Some(23) => Miss::Full(format!(
                "the download of {file} stopped: the disk with {} took no more after {}. Free some \
                 space and run the same command again to resume it",
                part.display(),
                megabytes(have())
            )),
            _ => Miss::Other(stopped()),
        })
    }

    /// Downloads the bytes `range` of the file at `url` to their place in the file
    /// `to`, from `address` if a request before was sent there. A connection that
    /// breaks goes on as in [`Hub::get`].
    fn part(
        &self,
        url: &str,
        address: &Mutex<Option<String>>,
        range: std::ops::Range<u64>,
        to: &Path,
        held: &File,
    ) -> Result<(), String> {
        let error = |e| crate::file_error(to, &e);
        let mut out = File::options().write(true).open(to).map_err(error)?;
        let mut at = out.seek(SeekFrom::Start(range.start)).map_err(error)?;
        let mut tries = 0;
        while at < range.end {
            let bytes = format!("{at}-{}", range.end - 1);
            let known = address.lock().unwrap().clone();
            let from = known.as_deref().unwrap_or(url);
            // A server that gives no parts would send all of the file each time.
            let most = (range.end - at).to_string();
            let args = ["--fail", "--max-filesize", &most, "--range", &bytes, from];
            let args = args.map(std::ffi::OsStr::new);
            // curl writes where `out` is, and both have one place in the file.
            let to = out.try_clone().map_err(error)?;
            let done = self.curl_to(&args, STALL, Some(held), Some(to))?;
            let done = done
                .wait_with_output()
                .map_err(|e| format!("curl: {}", frugl_train::io_message(&e)))?;
            let said = String::from_utf8_lossy(&done.stderr);
            let mut said = said.lines().rev().map(str::trim);
            let http = said.next().unwrap_or_default().to_string();
            let went = said.next().unwrap_or_default().to_string();
            let before = at;
            at = out.stream_position().map_err(error)?;
            if known.is_some() && is_error(&http) {
                // An address holds for an hour.
                *address.lock().unwrap() = None;
                continue;
            }
            if known.is_none() && at > before && went != url {
                *address.lock().unwrap() = Some(went);
            }
            if waits(&http, &mut tries) {
                continue;
            }
            if at > before && at <= range.end {
                tries = 0;
                continue;
            }
            if at > range.end || !resumes(done.status.code(), &http) || tries == RETRIES {
                return Err(format!(
                    "the download of {url} stopped: {}. Run the same command again to go on",
                    curl_error(&done.stderr)
                ));
            }
            // Nobody may be there to start a run of hours again.
            std::thread::sleep(Duration::from_secs(WAITS[tries as usize]));
            tries += 1;
        }
        Ok(())
    }

    /// Runs curl once to download `url` to `part`, resuming from the bytes
    /// that `part` has, and shows how far it got.
    fn transfer(
        &self,
        file: &str,
        part: &Path,
        size: Option<u64>,
        url: &str,
        wait: Duration,
        held: &File,
    ) -> Result<std::process::Output, String> {
        let args = ["--fail", "--continue-at", "-", "--output"].map(std::ffi::OsStr::new);
        let mut child = self.curl(
            &[&args[..], &[part.as_os_str(), url.as_ref()]].concat(),
            wait,
            Some(held),
        )?;
        let terminal = std::io::stderr().is_terminal();
        let total = size.map_or(String::new(), |n| format!(" of {}", megabytes(n)));
        if !terminal {
            let have = std::fs::metadata(part).map_or(0, |m| m.len());
            let notes: Vec<String> = [
                size.map(megabytes),
                (have > 0).then(|| format!("resuming at {}", megabytes(have))),
            ]
            .into_iter()
            .flatten()
            .collect();
            match notes.is_empty() {
                true => eprintln!("  {file}"),
                false => eprintln!("  {file} ({})", notes.join(", ")),
            }
        }
        let mut shown = 0;
        let mut show = |end: &str| {
            let got = std::fs::metadata(part).map_or(0, |m| m.len());
            let pct = size.map_or(String::new(), |n| format!(", {}%", got * 100 / n));
            let line = format!("  {file}: {}{total}{pct}", megabytes(got));
            let line = frugl_train::printable(line);
            // Not with `eprint`, which leaves out the `\r`.
            let _ = write!(std::io::stderr(), "\r{line:shown$}{end}");
            shown = line.len();
        };
        loop {
            match child.try_wait() {
                Ok(Some(_)) => break,
                Ok(None) if terminal => show(""),
                Ok(None) => {}
                Err(e) => return Err(format!("curl: {}", frugl_train::io_message(&e))),
            }
            std::thread::sleep(Duration::from_millis(200));
        }
        if terminal {
            show("\n");
        }
        child
            .wait_with_output()
            .map_err(|e| format!("curl: {}", frugl_train::io_message(&e)))
    }
}

/// Starts `curl`, or frugl itself as `curl` on a Linux desktop that has only its
/// library.
fn curl_command() -> Command {
    #[cfg(target_os = "linux")]
    {
        static OWN: std::sync::OnceLock<Option<PathBuf>> = std::sync::OnceLock::new();
        let own = OWN.get_or_init(|| {
            let asked = (Command::new("curl").arg("--version"))
                .stdin(Stdio::null())
                .output();
            let gone = asked.is_err_and(|e| e.kind() == std::io::ErrorKind::NotFound);
            (gone && crate::curl::is_here()).then(|| std::env::current_exe().ok())?
        });
        if let Some(own) = own {
            let mut c = Command::new(own);
            c.arg("curl");
            return c;
        }
    }
    Command::new("curl")
}

/// The message of curl's error on `stderr`, without its `curl: (N)`.
fn curl_error(stderr: &[u8]) -> String {
    let text = String::from_utf8_lossy(stderr);
    let line = text
        .lines()
        .find(|l| !l.trim().is_empty())
        .unwrap_or("no answer");
    let line = line.strip_prefix("curl: ").unwrap_or(line);
    let line = match line.strip_prefix('(') {
        Some(rest) => rest.split_once(") ").map_or(line, |(_, m)| m),
        None => line,
    };
    line.trim().to_string()
}

/// How many new connections in a row may bring nothing before frugl gives up
/// on a download.
const RETRIES: u32 = 3;

/// How long a download that runs may send nothing before frugl takes a new
/// connection, and how long one may that has sent nothing yet.
const STALL: Duration = Duration::from_secs(10);
const PATIENT: Duration = Duration::from_secs(60);

/// The seconds before a busy server is asked again, one for each try. Hugging
/// Face counts what a network asks for in windows of five minutes.
const WAITS: [u64; RETRIES as usize] = [5, 60, 300];

/// Whether the answer `http` asks for a break, as Hugging Face does after many
/// downloads from one network, or the server has a short problem. Then this
/// waits, each time longer, and counts it in `tries`.
fn waits(http: &str, tries: &mut u32) -> bool {
    if !matches!(http, "429" | "500" | "502" | "503" | "504") || *tries == RETRIES {
        return false;
    }
    let seconds = WAITS[*tries as usize];
    *tries += 1;
    eprintln!("  the server is busy, so frugl goes on in {seconds} seconds");
    std::thread::sleep(Duration::from_secs(seconds));
    true
}

/// The seconds after which a run downloads a file again that failed with `e`,
/// or `None` if it gives up. A file that came damaged comes once more, however
/// many `tries` failed in another way.
fn again(e: &Miss, tries: &mut u32, damaged: &mut u32) -> Option<u64> {
    let (count, seconds) = match e {
        Miss::Damaged(_) => (damaged, &[0][..]),
        Miss::Other(_) => (tries, &WAITS[..]),
        _ => return None,
    };
    let seconds = seconds.get(*count as usize)?;
    *count += 1;
    Some(*seconds)
}

/// The HTTP status that curl writes to `stdout` after the body.
fn http_status(stdout: &[u8]) -> String {
    String::from_utf8_lossy(stdout).trim().to_string()
}

/// Whether the HTTP status `http` is an error.
fn is_error(http: &str) -> bool {
    http.len() == 3 && http.starts_with(['4', '5'])
}

/// Whether curl's exit `code` says the transfer stalled or lost its
/// connection, so running it again resumes it. The HTTP error `http` does
/// not, nor does curl stopped by a signal. `--fail` ends an HTTP error with
/// code 22, but over HTTP/2 some versions of curl, such as the 8.7.1 of
/// macOS, end it with 56 as if the connection broke.
fn resumes(code: Option<i32>, http: &str) -> bool {
    // 6, 7 and 35: no connection. 18: the server closed it early. 28: no
    // bytes for as long as curl was told to wait. 16, 52, 55, 56 and 92: the
    // connection broke.
    !is_error(http) && matches!(code, Some(6 | 7 | 16 | 18 | 28 | 35 | 52 | 55 | 56 | 92))
}

/// `bytes` in megabytes or gigabytes, as Hugging Face's pages show sizes.
pub fn megabytes(bytes: u64) -> String {
    match bytes {
        b if b >= 1_000_000_000 => format!("{:.2} GB", b as f64 / 1e9),
        b if b >= 1_000_000 => format!("{:.0} MB", b as f64 / 1e6),
        b => format!("{} kB", b.div_ceil(1000)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ids_are_owner_and_name() {
        for id in [
            "HuggingFaceTB/SmolLM2-135M-Instruct",
            "Qwen/Qwen3-0.6B",
            "google/gemma-3-270m",
            "meta-llama/Llama-3.2-1B",
            "a_b/c.d",
        ] {
            assert!(is_id(id), "{id}");
        }
        for not in [
            "smol",
            "./smol",
            "/models/smol",
            "~/smol",
            "a/b/c",
            "owner/",
            "/name",
            "-x/name",
            "owner/.name",
            "models/config.json",
            "examples/chat/chat.frugl",
            "a b/c",
        ] {
            assert!(!is_id(not), "{not}");
        }
    }

    /// The answer of the Hugging Face API for a model with `files`, each
    /// with its size.
    fn answer(files: &[(&str, u64)]) -> Repo {
        let files: Vec<String> = files
            .iter()
            .map(|(f, n)| {
                format!(r#"{{"rfilename": "{f}", "blobId": "abc123def456", "size": {n}}}"#)
            })
            .collect();
        let json = format!(
            r#"{{"id": "o/m", "sha": "0123abcd", "gated": false, "siblings": [{}]}}"#,
            files.join(", ")
        );
        parse_repo(json.as_bytes()).unwrap()
    }

    #[test]
    fn the_api_answer_gives_the_commit_and_files() {
        let r = answer(&[("config.json", 861), ("model.safetensors", 269060552)]);
        assert_eq!(r.sha, "0123abcd");
        assert_eq!(r.files[1].name, "model.safetensors");
        assert_eq!(r.files[1].size, Some(269060552));
        assert_eq!(r.files[1].blob.as_deref(), Some("abc123def456"));
        assert_eq!(r.files[1].sha256, None);
        // A commit that is not a plain word does not go in a URL.
        let r = parse_repo(br#"{"sha": "../x", "siblings": []}"#).unwrap();
        assert_eq!(r.sha, "main");
        assert!(parse_repo(br#"{"error": "x"}"#).is_err());
    }

    /// A damaged file comes once more also after other tries that failed.
    #[test]
    fn a_damaged_file_has_a_try_of_its_own() {
        let (mut tries, mut damaged) = (0, 0);
        let mut next = |e: &Miss| again(e, &mut tries, &mut damaged);
        let (other, bad) = (Miss::Other(String::new()), Miss::Damaged(String::new()));
        let all = [&other, &bad, &other, &bad, &other, &other];
        let want = [Some(5), Some(0), Some(60), None, Some(300), None];
        assert_eq!(all.map(&mut next), want);
        assert_eq!(next(&Miss::Full(String::new())), None);
    }

    /// A file that comes in pieces has each at its place, takes the room of one
    /// piece and is checked as a whole.
    #[cfg(unix)]
    #[test]
    fn a_file_comes_in_pieces() {
        use frugl_train::Files;
        use std::os::unix::fs::MetadataExt;
        if Command::new("curl").arg("--version").output().is_err() {
            return;
        }
        let dir = std::env::temp_dir().join(format!("frugl-pieces-{}", std::process::id()));
        let from = dir.join("hub/o/m/resolve/0123abcd");
        std::fs::create_dir_all(&from).unwrap();
        let bytes: Vec<u8> = (0..3_000_000u32).map(|i| (i * 7 / 5) as u8).collect();
        std::fs::write(from.join("w"), &bytes).unwrap();
        let hub = Hub {
            endpoint: format!("file://{}", dir.join("hub").display()),
            token: None,
        };
        let mut repo = answer(&[("w", bytes.len() as u64)]);
        let mut whole = Sha256::new();
        whole.update(&bytes);
        repo.files[0].sha256 = Some(whole.hex());
        let mut files = OneAtATime {
            hub,
            id: "o/m".into(),
            repo,
            dir: dir.clone(),
            held: Mutex::new(Some(File::create(dir.join("lock")).unwrap())),
            hashed: Mutex::new(None),
            address: Mutex::new(None),
        };
        std::fs::create_dir_all(files.own()).unwrap();
        let bring = |files: &OneAtATime| {
            for (from, end) in [
                (0, 1_000_003),
                (1_000_003, 2_500_000),
                (2_500_000, 3_000_000),
            ] {
                let f = files.piece("w", from..end).unwrap();
                let mut got = vec![0; (end - from) as usize];
                std::os::unix::fs::FileExt::read_exact_at(&f, &mut got, from).unwrap();
                assert!(got == bytes[from as usize..end as usize]);
                assert!(f.metadata().unwrap().blocks() * 512 < end - from + (1 << 17));
            }
            files.check()
        };
        assert_eq!(bring(&files), Ok(()));
        files.repo.files[0].sha256 = Some("0".repeat(64));
        assert!(
            bring(&files)
                .unwrap_err()
                .contains("does not match the SHA-256")
        );
        assert!(files.piece("w", 5..9).is_err());
        drop(files);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// Answers each request to `l` with `answer`, which gets how many came before
    /// and its lines, and keeps those.
    fn serve(
        l: std::net::TcpListener,
        answer: impl Fn(usize, &str) -> Vec<u8> + Send + 'static,
    ) -> std::sync::Arc<Mutex<Vec<String>>> {
        use std::io::{BufRead, BufReader};
        let asked = std::sync::Arc::new(Mutex::new(Vec::<String>::new()));
        let all = asked.clone();
        std::thread::spawn(move || {
            for s in l.incoming() {
                let mut s = s.unwrap();
                let lines = BufReader::new(&s).lines().map(|l| l.unwrap());
                let head: Vec<_> = lines.take_while(|l| !l.is_empty()).collect();
                let head = head.join("\n");
                let answer = answer(all.lock().unwrap().len(), &head);
                all.lock().unwrap().push(head);
                let _ = s.write_all(&answer);
            }
        });
        asked
    }

    /// The pieces of a file come from the address that the first request was sent
    /// to, which gets no token. One that no longer holds is asked for again.
    #[test]
    fn pieces_ask_for_the_address_of_a_file_once() {
        use frugl_train::Files;
        if Command::new("curl").arg("--version").output().is_err() {
            return;
        }
        let bytes: Vec<u8> = (0..400_000u32).map(|i| (i * 7 / 5) as u8).collect();
        let listen = || std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let (hub, store) = (listen(), listen());
        let at = |l: &std::net::TcpListener| format!("http://{}", l.local_addr().unwrap());
        let (endpoint, other) = (at(&hub), at(&store));
        let to = format!(
            "HTTP/1.1 302 Found\r\nLocation: {other}/w?signed\r\nContent-Length: 0\r\n\
             Connection: close\r\n\r\n"
        );
        let hub_asked = serve(hub, move |_, _| to.clone().into_bytes());
        let all = bytes.clone();
        let store_asked = serve(store, move |n, head| {
            if n == CONNECTIONS as usize {
                let no = "HTTP/1.1 403 Forbidden\r\nContent-Length: 0\r\nConnection: close";
                return format!("{no}\r\n\r\n").into_bytes();
            }
            let range = head.lines().find_map(|l| l.strip_prefix("Range: bytes="));
            let (from, end) = range.unwrap().split_once('-').unwrap();
            let (from, end): (usize, usize) = (from.parse().unwrap(), end.parse().unwrap());
            let head = format!(
                "HTTP/1.1 206 Partial Content\r\nContent-Length: {}\r\nContent-Range: \
                     bytes {from}-{end}/{}\r\nConnection: close\r\n\r\n",
                end + 1 - from,
                all.len()
            );
            [head.as_bytes(), &all[from..=end]].concat()
        });
        let dir = std::env::temp_dir().join(format!("frugl-address-{}", std::process::id()));
        std::fs::create_dir_all(dir.join(ONE)).unwrap();
        let token = Token {
            value: "secret".into(),
            from: String::new(),
        };
        let files = OneAtATime {
            hub: Hub {
                endpoint,
                token: Some(token),
            },
            id: "o/m".into(),
            repo: answer(&[("w", bytes.len() as u64)]),
            dir: dir.clone(),
            held: Mutex::new(Some(File::create(dir.join("lock")).unwrap())),
            hashed: Mutex::new(None),
            address: Mutex::new(None),
        };
        for i in 0..4 {
            files.piece("w", i * 100_000..(i + 1) * 100_000).unwrap();
            let got = std::fs::read(files.own().join(PIECE)).unwrap();
            let (from, end) = (i as usize * 100_000, (i as usize + 1) * 100_000);
            assert!(got[from..] == bytes[from..end]);
        }
        let (hub, store) = (hub_asked.lock().unwrap(), store_asked.lock().unwrap());
        // The first piece asks once a connection. Then all that find no address ask.
        let most = 2 * CONNECTIONS as usize;
        assert!((2..=most).contains(&hub.len()), "{hub:?}");
        assert!(
            hub.iter()
                .all(|h| h.contains("Authorization: Bearer secret"))
        );
        assert!(store.iter().all(|h| !h.contains("Authorization")));
        drop((hub, store, files));
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// A server that sends all of a file for a part of it fills no disk.
    #[test]
    fn a_server_without_parts_is_refused() {
        if Command::new("curl").arg("--version").output().is_err() {
            return;
        }
        let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let endpoint = format!("http://{}", l.local_addr().unwrap());
        serve(l, |_, _| {
            let head = "HTTP/1.1 200 OK\r\nContent-Length: 9000\r\nConnection: close\r\n\r\n";
            [head.as_bytes(), &[7; 9000]].concat()
        });
        let dir = std::env::temp_dir().join(format!("frugl-parts-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let (to, lock) = (dir.join("to"), File::create(dir.join("lock")).unwrap());
        File::create(&to).unwrap();
        let (url, token) = (format!("{endpoint}/w"), None);
        let hub = Hub { endpoint, token };
        let e = hub.part(&url, &Mutex::new(None), 0..1000, &to, &lock);
        let e = e.unwrap_err();
        assert!(e.contains("stopped: Maximum file size exceeded"), "{e}");
        assert_eq!(to.metadata().unwrap().len(), 0);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// What a run left of a file counts, whole or not, and the headers of the
    /// files do not.
    #[test]
    fn a_run_counts_what_the_one_before_left() {
        use frugl_train::Files;
        let dir = std::env::temp_dir().join(format!("frugl-left-{}", std::process::id()));
        let files = OneAtATime {
            hub: Hub {
                endpoint: String::new(),
                token: None,
            },
            id: "o/m".into(),
            repo: answer(&[]),
            dir: dir.clone(),
            held: Mutex::new(None),
            hashed: Mutex::new(None),
            address: Mutex::new(None),
        };
        assert_eq!(files.left(), 0);
        std::fs::create_dir_all(files.own()).unwrap();
        for (name, bytes) in [
            ("a.head", 100),
            ("b.head", 100),
            ("a.abc123de.part", 30),
            ("b", 7),
        ] {
            std::fs::write(files.own().join(name), vec![0; bytes]).unwrap();
        }
        assert_eq!(files.left(), 37);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn the_api_answer_says_what_the_model_is() {
        let read = |more: &str| {
            parse_repo(format!(r#"{{"id": "o/m", "siblings": []{more}}}"#).as_bytes()).unwrap()
        };
        let r = read("");
        assert_eq!(
            (r.id.as_deref(), r.gated, r.task, r.base),
            (Some("o/m"), false, None, None)
        );
        assert!(!read(r#", "gated": false"#).gated);
        assert!(read(r#", "gated": "manual""#).gated);
        let r = read(
            r#", "pipeline_tag": "text-generation", "tags": ["license:mit",
                "base_model:o/first", "base_model:quantized:o/first"]"#,
        );
        assert_eq!(r.task.as_deref(), Some("text-generation"));
        assert_eq!((r.base.as_deref(), r.quantized), (Some("o/first"), true));
        let r = read(r#", "tags": ["base_model:o/first", "base_model:finetune:o/first"]"#);
        assert_eq!((r.base.as_deref(), r.quantized), (Some("o/first"), false));
        // A mix of two models has no original.
        let r = read(r#", "tags": ["base_model:o/a", "base_model:merge:o/b"]"#);
        assert_eq!(r.base, None);
    }

    /// Files kept with Git LFS have a SHA-256 to check downloads against.
    #[test]
    fn large_files_have_a_checksum() {
        let sum = "5AF571CBF074E6D21A03528D2330792E532CA608F24AC70A143F6B369968AB8C";
        let json = format!(
            r#"{{"sha": "c0ffee", "siblings": [
                {{"rfilename": "model.safetensors", "size": 3,
                  "lfs": {{"sha256": "{sum}", "size": 3, "pointerSize": 134}}}},
                {{"rfilename": "a.bin", "lfs": {{"sha256": "not-hex"}}}},
                {{"rfilename": "b.bin", "lfs": {{"sha256": "abc"}}}}]}}"#
        );
        let r = parse_repo(json.as_bytes()).unwrap();
        let sums: Vec<_> = r.files.iter().map(|f| f.sha256.as_deref()).collect();
        assert_eq!(sums, [Some(&*sum.to_ascii_lowercase()), None, None]);
    }

    #[test]
    fn a_model_downloads_its_small_files_first() {
        let smol = answer(&[
            ("README.md", 1),
            ("config.json", 1),
            ("generation_config.json", 1),
            ("model.safetensors", 1),
            ("onnx/model.onnx", 1),
            ("tokenizer.json", 1),
            ("tokenizer_config.json", 1),
        ]);
        assert_eq!(
            plan("o/m", &smol, Need::Model).unwrap(),
            (
                vec![
                    "generation_config.json",
                    "tokenizer_config.json",
                    "tokenizer.json",
                    "config.json"
                ],
                false
            )
        );
        assert_eq!(
            plan("o/m", &smol, Need::Config).unwrap(),
            (vec!["config.json"], false)
        );
        let split = answer(&[
            ("chat_template.jinja", 1),
            ("config.json", 1),
            ("model-00001-of-00002.safetensors", 1),
            ("model-00002-of-00002.safetensors", 1),
            (INDEX, 1),
            ("tokenizer.json", 1),
        ]);
        assert_eq!(
            plan("o/m", &split, Need::Model).unwrap(),
            (
                vec![
                    "chat_template.jinja",
                    "tokenizer.json",
                    INDEX,
                    "config.json"
                ],
                true
            )
        );
        assert_eq!(
            plan("o/m", &split, Need::Config).unwrap(),
            (vec![INDEX, "config.json"], true)
        );
        // Qwen 4 has files of a tokenizer that frugl does not read next to
        // its config.json.
        let qwen4 = answer(&[
            ("config.json", 1),
            (WEIGHTS, 1),
            ("tiktoken.model", 1),
            ("tokenizer-compat/chat_template.jinja", 1),
            ("tokenizer-compat/tokenizer.json", 1),
            ("tokenizer-compat/tokenizer_config.json", 1),
            ("tokenizer_config.json", 1),
        ]);
        assert_eq!(
            plan("o/m", &qwen4, Need::Model).unwrap().0,
            [
                "tokenizer_config.json",
                "tokenizer-compat/chat_template.jinja",
                "tokenizer-compat/tokenizer.json",
                "config.json"
            ]
        );
        // A tokenizer that was saved from there is not downloaded again.
        let dir = std::env::temp_dir().join(format!("frugl-compat-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let saved = dir.join(TOKENIZER);
        std::fs::write(&saved, "abc").unwrap();
        let mut repo = qwen4;
        let of = |f: &&mut RepoFile| f.name == "tokenizer-compat/tokenizer.json";
        let file = repo.files.iter_mut().find(of).unwrap();
        file.sha256 = Some(crate::sha256::file(&saved).unwrap());
        let hub = Hub {
            endpoint: String::new(),
            token: None,
        };
        assert!(hub.same_commit("o/m", repo, &dir, Need::Model).is_ok());
        assert!(saved.is_file());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_model_without_a_needed_file_is_refused_first() {
        let err = |files: &[(&str, u64)], need| plan("o/m", &answer(files), need).unwrap_err();
        let gguf = [("README.md", 1), ("model-q4_k_m.gguf", 1)];
        assert_eq!(
            err(&gguf, Need::Config),
            "o/m has no config.json. frugl reads a model's config.json and safetensors files, \
             as transformers does, and not GGUF files"
        );
        // The original is the way out of a copy, but not of a fine-tune.
        let mut copy = answer(&gguf);
        copy.base = Some("o/original".into());
        assert_eq!(
            plan("o/m", &copy, Need::Config).unwrap_err(),
            err(&gguf, Need::Config)
        );
        copy.quantized = true;
        assert_eq!(
            plan("o/m", &copy, Need::Config).unwrap_err(),
            "o/m has no config.json. frugl reads a model's config.json and safetensors files, \
             as transformers does, and not GGUF files. This is a smaller copy of o/original, so \
             give frugl that id. --weights q4 or q8 makes it small as it loads"
        );
        let bin = [("config.json", 1), ("pytorch_model.bin", 1)];
        assert_eq!(
            err(&bin, Need::Model),
            "o/m has no model.safetensors, so it has no weights that frugl reads"
        );
        let base = [("config.json", 1), (WEIGHTS, 1), ("tokenizer.json", 1)];
        assert_eq!(
            err(&base, Need::Model),
            "o/m has no tokenizer_config.json or chat_template.jinja, so its chat template \
             is unknown"
        );
        let base = answer(&base);
        let text = plan("o/m", &base, Need::Text).unwrap();
        assert_eq!(text, (vec!["tokenizer.json", "config.json"], false));
        // A check of a chat reads no weights.
        let small = [
            ("config.json", 1),
            ("tokenizer.json", 1),
            ("chat_template.jinja", 1),
        ];
        assert!(plan("o/m", &answer(&small), Need::Chat).is_ok());
        assert!(plan("o/m", &base, Need::Chat).is_err());
        // frugl new reads only the config.
        assert!(plan("o/m", &answer(&bin), Need::Config).is_ok());
    }

    /// The files of NemoChonk Nano, which has only those of Mistral.
    #[test]
    fn a_model_with_only_the_files_of_mistral_downloads() {
        let part = "consolidated-00001-of-00001.safetensors";
        let index = "consolidated.safetensors.index.json";
        let own = [
            (part, 1),
            (index, 1),
            ("params.json", 1),
            ("tekken.json", 1),
        ];
        let repo = answer(&own);
        assert_eq!(
            plan("o/m", &repo, Need::Config).unwrap(),
            (vec![index, "params.json"], true)
        );
        let all = vec!["tekken.json", index, "params.json"];
        for need in [Need::Chat, Need::Model, Need::Text, Need::All] {
            assert_eq!(plan("o/m", &repo, need).unwrap(), (all.clone(), true));
        }
        // With the files of both it is a model as any other.
        let both = [
            &own[..],
            &[
                ("config.json", 1),
                ("consolidated.safetensors", 1),
                (WEIGHTS, 1),
                ("tokenizer.json", 1),
                ("tokenizer_config.json", 1),
            ],
        ];
        let repo = answer(&both.concat());
        let names = ["tokenizer_config.json", "tokenizer.json", "config.json"];
        let (files, split) = plan("o/m", &repo, Need::Model).unwrap();
        assert_eq!((&files[..], split), (&names[..], false));
        assert_eq!(
            weights("o/m", &repo, split, Path::new("")).unwrap(),
            [WEIGHTS]
        );
        let bare = answer(&[("params.json", 1), ("tekken.json", 1)]);
        assert_eq!(
            plan("o/m", &bare, Need::All).unwrap_err(),
            "o/m has no consolidated.safetensors, so it has no weights that frugl reads"
        );

        let dir = std::env::temp_dir().join(format!("frugl-hub-own-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let put = |name: &str, text: &str| std::fs::write(dir.join(name), text).unwrap();
        put("params.json", "{}");
        assert_eq!(missing(&dir, Need::Config), [""; 0]);
        assert_eq!(missing(&dir, Need::Chat), ["tekken.json"]);
        put("tekken.json", "{}");
        assert_eq!(missing(&dir, Need::Chat), [""; 0]);
        assert_eq!(missing(&dir, Need::All), ["consolidated.safetensors"]);
        put(index, &format!(r#"{{"weight_map": {{"x": "{part}"}}}}"#));
        assert_eq!(missing(&dir, Need::All), [part]);
        assert_eq!(weight_files(&dir).unwrap(), [index, part]);
        let real = dir.canonicalize().unwrap();
        let model = model_name(&real.join(index));
        assert_eq!(model.as_deref(), real.to_str());
        put(part, "");
        assert!(complete(&dir, Need::Model));
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn the_index_names_the_weights_to_download() {
        let a = "model-00001-of-00002.safetensors";
        let b = "model-00002-of-00002.safetensors";
        let drive = "c:x.safetensors";
        let repo = answer(&[(a, 1), (b, 1), (drive, 1), (INDEX, 1)]);
        let index = format!(r#"{{"weight_map": {{"x": "{a}", "y": "{b}", "z": "{a}"}}}}"#);
        assert_eq!(
            shards("o/m", INDEX, index.as_bytes(), &repo).unwrap(),
            [a, b]
        );
        for (bad, why) in [
            (
                "../../.bashrc",
                "is not a .safetensors or .gguf file next to it",
            ),
            (
                "onnx/model.onnx",
                "is not a .safetensors or .gguf file next to it",
            ),
            (drive, "is not a .safetensors or .gguf file next to it"),
            ("other.safetensors", "is not a file of the model"),
        ] {
            let index = format!(r#"{{"weight_map": {{"x": "{bad}"}}}}"#);
            let e = shards("o/m", INDEX, index.as_bytes(), &repo).unwrap_err();
            assert!(e.contains(&format!("`{bad}`")) && e.ends_with(why), "{e}");
        }
    }

    #[test]
    fn a_directory_is_complete_with_every_file_its_command_reads() {
        let dir = std::env::temp_dir().join(format!("frugl-hub-complete-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let put = |f: &str, text: &str| std::fs::write(dir.join(f), text).unwrap();
        assert!(!complete(&dir, Need::Config));
        put("config.json", "{}");
        assert!(complete(&dir, Need::Config));
        put("tokenizer.json", "{}");
        put("chat_template.jinja", "");
        put(
            INDEX,
            r#"{"weight_map": {"x": "a.safetensors", "y": "b.safetensors"}}"#,
        );
        put("a.safetensors", "");
        // A partly downloaded file does not count.
        put("b.safetensors.abc.part", "");
        assert!(!complete(&dir, Need::Model));
        put("b.safetensors", "");
        assert!(complete(&dir, Need::Model));
        std::fs::remove_file(dir.join("chat_template.jinja")).unwrap();
        assert!(!complete(&dir, Need::Model));
        // A base model has all that a score of choices reads.
        assert!(complete(&dir, Need::Text));
        // Parts without their index lack that and not a whole file.
        std::fs::remove_file(dir.join(INDEX)).unwrap();
        assert_eq!(missing(&dir, Need::Text), [WEIGHTS]);
        put("model-00001-of-00002.safetensors", "");
        assert_eq!(missing(&dir, Need::Text), [INDEX]);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn hugging_face_snapshots_are_used_when_whole() {
        let hub = std::env::temp_dir().join(format!("frugl-hub-hf-{}", std::process::id()));
        let repo = hub.join("models--o--m");
        assert_eq!(hf_snapshot(&hub, "o/m", Need::Model), None);
        let whole = |d: &str| {
            let d = repo.join("snapshots").join(d);
            std::fs::create_dir_all(&d).unwrap();
            for f in [
                "config.json",
                WEIGHTS,
                "tokenizer.json",
                "tokenizer_config.json",
            ] {
                std::fs::write(d.join(f), "{}").unwrap();
            }
            d
        };
        let old = whole("aaa");
        let main = whole("bbb");
        // A snapshot without the weights, as after a download of the
        // config alone.
        let part = repo.join("snapshots/ccc");
        std::fs::create_dir_all(&part).unwrap();
        std::fs::write(part.join("config.json"), "{}").unwrap();
        assert_eq!(hf_snapshot(&hub, "o/m", Need::Model), Some(old.clone()));
        std::fs::create_dir_all(repo.join("refs")).unwrap();
        std::fs::write(repo.join("refs/main"), "bbb\n").unwrap();
        assert_eq!(hf_snapshot(&hub, "o/m", Need::Model), Some(main.clone()));
        std::fs::write(repo.join("refs/main"), "ccc\n").unwrap();
        assert_eq!(hf_snapshot(&hub, "o/m", Need::Model), Some(old));
        assert_eq!(hf_snapshot(&hub, "o/other", Need::Model), None);
        std::fs::remove_dir_all(&hub).unwrap();
    }

    #[test]
    fn a_model_is_named_by_its_id_or_its_folder() {
        let dir = std::env::temp_dir().join(format!("frugl-hub-name-{}", std::process::id()));
        let of = |folder: &str, file: &str| {
            let folder = dir.join(folder);
            std::fs::create_dir_all(&folder).unwrap();
            std::fs::write(folder.join("config.json"), "{}").unwrap();
            model_name(&folder.join(file))
        };
        // Windows writes `/` in a path as `\`.
        let shown = |folder: &str| {
            let folder = std::path::absolute(dir.join(folder)).unwrap();
            folder.to_str().map(String::from)
        };
        let id = Some("o/m--x".to_string());
        assert_eq!(of("hub/models--o--m--x/snapshots/1a", WEIGHTS), id);
        assert_eq!(of("hub/models--o--m--x/snapshots/1a", INDEX), id);
        assert_eq!(of("hub/../hub/models--o--m--x/snapshots/1a", INDEX), id);
        let old = "hub/models--gpt2/snapshots/1a";
        assert_eq!(of(old, WEIGHTS), shown(old));
        assert_eq!(of("mine", WEIGHTS), shown("mine"));
        assert_eq!(of("mine", "whole.safetensors"), None);
        assert_eq!(model_name(&dir.join(WEIGHTS)), None);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// A second lock of a model's directory waits until the first is
    /// closed.
    #[test]
    fn a_locked_directory_waits() {
        let dir = std::env::temp_dir().join(format!("frugl-hub-lock-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let first = lock(&dir, "o/m").unwrap();
        let start = std::time::Instant::now();
        let second = std::thread::scope(|s| {
            let waiter = s.spawn(|| lock(&dir, "o/m").map(|_| start.elapsed()));
            std::thread::sleep(Duration::from_millis(300));
            assert!(!waiter.is_finished());
            drop(first);
            waiter.join().unwrap().unwrap()
        });
        assert!(second >= Duration::from_millis(300), "{second:?}");
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn curl_errors_lose_their_prefix() {
        assert_eq!(
            curl_error(b"curl: (6) Could not resolve host: huggingface.co\n"),
            "Could not resolve host: huggingface.co"
        );
        assert_eq!(curl_error(b""), "no answer");
    }

    #[test]
    fn stalls_and_broken_connections_resume() {
        for (code, http) in [(7, "000"), (18, "200"), (28, "206"), (56, "200")] {
            assert!(resumes(Some(code), http), "{code}");
        }
        // An HTTP error such as 401 or 404, a server without ranges, and
        // curl stopped by a signal.
        for code in [Some(0), Some(22), Some(33), None] {
            assert!(!resumes(code, "200"), "{code:?}");
        }
        // curl 8.7.1 ends an HTTP error over HTTP/2 with the code of a
        // broken connection.
        for http in ["401", "403", "404", "500"] {
            assert!(!resumes(Some(56), http), "{http}");
        }
    }

    #[test]
    fn sizes_read_as_on_hugging_face() {
        assert_eq!(megabytes(269_060_552), "269 MB");
        assert_eq!(megabytes(1_503_300_328), "1.50 GB");
        assert_eq!(megabytes(861), "1 kB");
        assert_eq!(megabytes(0), "0 kB");
    }
}
