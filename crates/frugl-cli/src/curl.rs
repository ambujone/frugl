//! The part of the command `curl` that frugl uses, from the library of curl. A
//! fresh Ubuntu desktop has the library and not the command, and nobody should need a
//! terminal to install one. `frugl curl ARGS` takes the options that
//! [`crate::hub`] gives, and prints and exits as `curl` does.

use std::ffi::{CStr, CString, OsString, c_char, c_int, c_long, c_void};
use std::fs::File;
use std::io::{Read, Write};
use std::os::unix::ffi::OsStrExt;
use std::path::PathBuf;

unsafe extern "C" {
    fn dlopen(path: *const c_char, mode: c_int) -> *mut c_void;
    fn dlsym(lib: *mut c_void, name: *const c_char) -> *mut c_void;
}

type Write1 = extern "C" fn(*const c_char, usize, usize, *mut Output) -> usize;

/// The functions of libcurl. The two with `...` take a value whose type depends on the
/// option.
struct Library {
    init: unsafe extern "C" fn() -> *mut c_void,
    set: unsafe extern "C" fn(*mut c_void, c_int, ...) -> c_int,
    perform: unsafe extern "C" fn(*mut c_void) -> c_int,
    info: unsafe extern "C" fn(*mut c_void, c_int, ...) -> c_int,
    error: unsafe extern "C" fn(c_int) -> *const c_char,
    append: unsafe extern "C" fn(*mut c_void, *const c_char) -> *mut c_void,
}

// The options of curl.h. Those from 10000 take a pointer, from 20000 a function and from
// 30000 a number of 64 bits.
const WRITEDATA: c_int = 10001;
const URL: c_int = 10002;
const RANGE: c_int = 10007;
const ERRORBUFFER: c_int = 10010;
const USERAGENT: c_int = 10018;
const LOW_SPEED_LIMIT: c_int = 19;
const LOW_SPEED_TIME: c_int = 20;
const HTTPHEADER: c_int = 10023;
const FAILONERROR: c_int = 45;
const FOLLOWLOCATION: c_int = 52;
const CAINFO: c_int = 10065;
const CONNECTTIMEOUT: c_int = 78;
const WRITEFUNCTION: c_int = 20011;
const RESUME_FROM_LARGE: c_int = 30116;
const MAXFILESIZE_LARGE: c_int = 30117;
const EFFECTIVE_URL: c_int = 0x10_0001;
const RESPONSE_CODE: c_int = 0x20_0002;

/// The library, if this computer has it.
fn library() -> Option<Library> {
    const RTLD_NOW: c_int = 2;
    // SAFETY: the names end with a zero and the types are those of curl.h.
    unsafe {
        let lib = [c"libcurl.so.4", c"libcurl-gnutls.so.4"]
            .iter()
            .map(|n| dlopen(n.as_ptr(), RTLD_NOW))
            .find(|l| !l.is_null())?;
        let find = |name: &CStr| Some(dlsym(lib, name.as_ptr())).filter(|f| !f.is_null());
        Some(Library {
            init: std::mem::transmute::<*mut c_void, unsafe extern "C" fn() -> *mut c_void>(find(
                c"curl_easy_init",
            )?),
            set: std::mem::transmute::<
                *mut c_void,
                unsafe extern "C" fn(*mut c_void, c_int, ...) -> c_int,
            >(find(c"curl_easy_setopt")?),
            perform: std::mem::transmute::<*mut c_void, unsafe extern "C" fn(*mut c_void) -> c_int>(
                find(c"curl_easy_perform")?,
            ),
            info: std::mem::transmute::<
                *mut c_void,
                unsafe extern "C" fn(*mut c_void, c_int, ...) -> c_int,
            >(find(c"curl_easy_getinfo")?),
            error: std::mem::transmute::<*mut c_void, unsafe extern "C" fn(c_int) -> *const c_char>(
                find(c"curl_easy_strerror")?,
            ),
            append: std::mem::transmute::<
                *mut c_void,
                unsafe extern "C" fn(*mut c_void, *const c_char) -> *mut c_void,
            >(find(c"curl_slist_append")?),
        })
    }
}

pub fn is_here() -> bool {
    library().is_some()
}

/// Where the body goes: to a file that is made with its first byte, or to stdout.
struct Output {
    path: Option<PathBuf>,
    /// Whether the file goes on where it ends.
    resumes: bool,
    file: Option<File>,
}

extern "C" fn write(bytes: *const c_char, one: usize, n: usize, to: *mut Output) -> usize {
    // SAFETY: curl gives `one * n` bytes, and the pointer that `run` set.
    let (bytes, to) = unsafe {
        (
            std::slice::from_raw_parts(bytes.cast::<u8>(), one * n),
            &mut *to,
        )
    };
    let mut put = || -> std::io::Result<()> {
        let Some(path) = &to.path else {
            return std::io::stdout().write_all(bytes);
        };
        if to.file.is_none() {
            let mut open = File::options();
            open.create(true).append(to.resumes).write(true);
            to.file = Some(open.truncate(!to.resumes).open(path)?);
        }
        to.file.as_mut().unwrap().write_all(bytes)
    };
    // Fewer bytes than it gave are error 23 of curl.
    match put() {
        Ok(()) => bytes.len(),
        Err(_) => 0,
    }
}

/// `frugl curl ARGS`. Gives the exit code of curl.
pub fn command(args: &[OsString]) -> u8 {
    match run(args) {
        Ok(()) => 0,
        Err((code, e)) => {
            eprintln!("curl: ({code}) {e}");
            code
        }
    }
}

fn run(args: &[OsString]) -> Result<(), (u8, String)> {
    let usage = |e: &str| (2, e.to_string());
    let lib = library().ok_or_else(|| usage("there is no libcurl"))?;
    // SAFETY: it takes nothing.
    let easy = unsafe { (lib.init)() };
    if easy.is_null() {
        return Err(usage("libcurl did not start"));
    }
    let long = |option: c_int, n: c_long| {
        // SAFETY: each option below 10000 takes a long.
        unsafe { (lib.set)(easy, option, n) };
    };
    let text = |option: c_int, t: &std::ffi::OsStr| -> Result<(), (u8, String)> {
        let t = CString::new(t.as_bytes()).map_err(|_| usage("a zero in an option"))?;
        // SAFETY: curl copies the text.
        unsafe { (lib.set)(easy, option, t.as_ptr()) };
        Ok(())
    };
    let mut out = Output {
        path: None,
        resumes: false,
        file: None,
    };
    let (mut end, mut token) = (String::new(), false);
    let mut rest = args.iter();
    while let Some(a) = rest.next() {
        let mut value = || {
            rest.next()
                .ok_or_else(|| usage("an option without its value"))
        };
        let number = |v: &OsString| v.to_str().and_then(|v| v.parse::<i64>().ok()).unwrap_or(0);
        match a.to_str() {
            Some("--silent" | "--show-error" | "--globoff") => {}
            Some("--location") => long(FOLLOWLOCATION, 1),
            Some("--fail") => long(FAILONERROR, 1),
            Some("--connect-timeout") => long(CONNECTTIMEOUT, number(value()?) as c_long),
            Some("--speed-limit") => long(LOW_SPEED_LIMIT, number(value()?) as c_long),
            Some("--speed-time") => long(LOW_SPEED_TIME, number(value()?) as c_long),
            Some("--user-agent") => text(USERAGENT, value()?)?,
            Some("--range") => text(RANGE, value()?)?,
            Some("--max-filesize") => {
                let n = number(value()?);
                // SAFETY: this option takes 64 bits.
                unsafe { (lib.set)(easy, MAXFILESIZE_LARGE, n) };
            }
            Some("--write-out") => end = value()?.to_string_lossy().into_owned(),
            Some("--output") => out.path = Some(value()?.into()),
            Some("--continue-at") => {
                value()?;
                out.resumes = true;
            }
            Some("--config") => {
                value()?;
                token = true;
            }
            Some(o) if o.starts_with('-') => return Err(usage(&format!("unknown option {o}"))),
            _ => text(URL, a)?,
        }
    }
    if let Some(path) = out.path.as_ref().filter(|_| out.resumes) {
        let have = std::fs::metadata(path).map_or(0, |m| m.len()) as i64;
        // SAFETY: this option takes 64 bits.
        unsafe { (lib.set)(easy, RESUME_FROM_LARGE, have) };
    }
    // The command reads these two and the library does not.
    let own = ["CURL_CA_BUNDLE", "SSL_CERT_FILE"].map(std::env::var_os);
    if let Some(file) = own.into_iter().flatten().find(|f| !f.is_empty()) {
        text(CAINFO, &file)?;
    }
    if token {
        // One line: header = "Authorization: Bearer TOKEN".
        let mut line = String::new();
        let _ = std::io::stdin().read_to_string(&mut line);
        let header = (line.trim().strip_prefix("header = \""))
            .and_then(|l| l.strip_suffix('"'))
            .ok_or_else(|| usage("a header is missing"))?;
        let header = header.replace("\\\"", "\"").replace("\\\\", "\\");
        let header = CString::new(header).map_err(|_| usage("a zero in a header"))?;
        // SAFETY: curl copies the text. The list stays until the process ends.
        unsafe {
            let list = (lib.append)(std::ptr::null_mut(), header.as_ptr());
            (lib.set)(easy, HTTPHEADER, list);
        }
    }
    let mut why = [0u8; 256];
    let (mut code, mut address): (c_long, *const c_char) = (0, std::ptr::null());
    let write: Write1 = write;
    // SAFETY: `out` and `why` live until `perform` has returned, and `why` has the size that
    // curl asks for. The two infos take a pointer to a long and to a text of curl.
    let (done, went) = unsafe {
        (lib.set)(easy, WRITEFUNCTION, write);
        (lib.set)(easy, WRITEDATA, &raw mut out);
        (lib.set)(easy, ERRORBUFFER, why.as_mut_ptr());
        let done = (lib.perform)(easy);
        (lib.info)(easy, RESPONSE_CODE, &raw mut code);
        (lib.info)(easy, EFFECTIVE_URL, &raw mut address);
        let went = match address.is_null() {
            true => String::new(),
            false => CStr::from_ptr(address).to_string_lossy().into_owned(),
        };
        (done, went)
    };
    let end = end.replace("%{url_effective}", &went);
    let end = end.replace("%{http_code}", &format!("{code:03}"));
    let say = || match end.strip_prefix("%{stderr}") {
        Some(end) => eprint!("{end}"),
        None => {
            let mut stdout = std::io::stdout();
            let _ = write!(stdout, "{end}").and_then(|()| stdout.flush());
        }
    };
    if done == 0 {
        say();
        return Ok(());
    }
    let text = CStr::from_bytes_until_nul(&why).unwrap_or_default();
    let text = match text.is_empty() {
        // SAFETY: curl has a text for each code.
        true => unsafe { CStr::from_ptr((lib.error)(done)) },
        false => text,
    };
    let text = text.to_string_lossy().into_owned();
    // `curl` names the error before what `--write-out` adds.
    if end.starts_with("%{stderr}") {
        eprintln!("curl: ({done}) {text}");
        say();
        std::process::exit(done);
    }
    say();
    Err((done as u8, text))
}
