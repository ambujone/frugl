//! Compiling the kernels of a CUDA step with NVIDIA's library NVRTC. The CUDA
//! toolkit has it beside `nvcc`. Without the toolkit frugl uses the Python
//! packages of NVRTC and cuBLAS that NVIDIA publishes and PyTorch installs
//! too. frugl finds them where pip put them and loads NVRTC at run time.
//!
//! For `sm_75` the kernels of the tests in `frugl-codegen-cuda`, of tiny, of
//! `bench/gpt_3m.frugl` and of a LoRA had the same machine code from NVRTC
//! 13.5 and `nvcc` 13.5. From NVRTC 13.0 and `nvcc` 13.0 those of GPT-2 124M
//! had the same float instructions and other ones for some addresses. No
//! other version or GPU was compared.

use crate::sys;
use std::ffi::{CStr, CString, c_char, c_int, c_void};
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::Command;

/// The libraries that build a CUDA step in place of `nvcc`.
pub(crate) struct Nvrtc {
    /// `libnvrtc.so.N`.
    lib: PathBuf,
    /// The flags of `cc` that link a step to `libcublas.so.N`.
    pub(crate) link: Vec<String>,
    /// The GPU's architecture as NVRTC names it, such as `sm_75`.
    arch: String,
    /// What the code of a kernel depends on besides its text: see
    /// [`Nvrtc::describe`].
    pub(crate) id: String,
}

/// NVRTC and cuBLAS of CUDA 12 and of CUDA 13 as pip installs them.
const CUDA12: [&str; 2] = [
    "nvidia/cuda_nvrtc/lib/libnvrtc.so.12",
    "nvidia/cublas/lib/libcublas.so.12",
];
const CUDA13: [&str; 2] = [
    "nvidia/cu13/lib/libnvrtc.so.13",
    "nvidia/cu13/lib/libcublas.so.13",
];

/// The libraries that NVRTC and cuBLAS need beside them.
const BUILTINS: &str = "libnvrtc-builtins";
const CUBLAS_LT: &str = "libcublasLt";

type Program = *mut c_void;

impl Nvrtc {
    /// The packages of the Pythons in [`package_dirs`]. `driver` is the
    /// newest CUDA that the NVIDIA driver runs, such as 13000 for 13.0, and
    /// `gpu` the compute capability of the GPU, such as 75 for 7.5.
    pub(crate) fn find(driver: c_int, gpu: c_int) -> Result<Nvrtc, String> {
        let (lib, cublas) = packages(&package_dirs(), driver, gpu, &load, &|lib| {
            Ok(archs(lib)?.contains(&gpu))
        })?;
        Nvrtc::new(lib, &cublas, gpu)
    }

    /// NVRTC and cuBLAS of the CUDA toolkit that has the program `nvcc`, for
    /// `driver` and `gpu` as in [`Nvrtc::find`]. `None` if it lacks one of
    /// them or they do not run here, so that `nvcc` has to build the step.
    pub(crate) fn of_toolkit(nvcc: &Path, driver: c_int, gpu: c_int) -> Option<Nvrtc> {
        let [lib, cublas] = toolkit(nvcc).filter(|_| driver >= 13000)?;
        whole(&lib, BUILTINS, &load).ok()?;
        whole(&cublas, CUBLAS_LT, &load).ok()?;
        let compiles = archs(&lib).is_ok_and(|a| a.contains(&gpu));
        compiles.then(|| Nvrtc::new(lib, &cublas, gpu).ok())?
    }

    /// Builds steps for `gpu` with the NVRTC `lib` and with `cublas`.
    fn new(lib: PathBuf, cublas: &Path, gpu: c_int) -> Result<Nvrtc, String> {
        let text = |p: &Path| p.to_string_lossy().into_owned();
        let mut link = vec![text(cublas)];
        // Where the step finds cuBLAS when it is loaded. `-Wl` would split a
        // path at its commas.
        for arg in ["-rpath", &text(cublas.parent().unwrap())] {
            link.extend(["-Xlinker".into(), arg.into()]);
        }
        let arch = format!("sm_{gpu}");
        let id = Nvrtc::describe(&lib, version(&lib)?, &arch);
        Ok(Nvrtc {
            lib,
            link,
            arch,
            id,
        })
    }

    /// The library `lib` of NVRTC with its size, its time and the `version`
    /// that it says, the architecture of the GPU and the options. Kernels
    /// compiled with another one of these are not used again.
    pub(crate) fn describe(lib: &Path, version: (c_int, c_int), arch: &str) -> String {
        let file = std::fs::metadata(lib).map(|m| (m.len(), m.modified().ok()));
        format!(
            "NVRTC {version:?} {arch} {:?} {lib:?} {:?}",
            frugl_codegen_cuda::NVRTC_FLAGS,
            file.ok()
        )
    }

    /// Compiles `<name>.cu` in `dir`, a file of
    /// [`frugl_codegen_cuda::kernels_file`] that includes `.h` files there, to machine code for the GPU in `<name>.fatbin`.
    pub(crate) fn compile(&self, dir: &Path, name: &str) -> Result<(), String> {
        let io = |p: &Path, e| format!("{}: {}", p.display(), crate::io_message(&e));
        let read = |p: &Path| {
            let text = std::fs::read(p).map_err(|e| io(p, e))?;
            CString::new(text).map_err(|_| format!("{}: has a zero byte", p.display()))
        };
        let source = read(&dir.join(format!("{name}.cu")))?;
        let (mut texts, mut names) = (Vec::new(), Vec::new());
        for file in std::fs::read_dir(dir).map_err(|e| io(dir, e))? {
            let path = file.map_err(|e| io(dir, e))?.path();
            if path.extension().is_some_and(|x| x == "h") {
                let name = path.file_name().unwrap().as_encoded_bytes();
                names.push(CString::new(name).unwrap());
                texts.push(read(&path)?);
            }
        }
        let arch = format!("--gpu-architecture={}", self.arch);
        let options: Vec<_> = (frugl_codegen_cuda::NVRTC_FLAGS.iter().copied())
            .chain([arch.as_str()])
            .map(|o| CString::new(o).unwrap())
            .collect();
        let name_cu = CString::new(format!("{name}.cu")).unwrap();
        let code = self.run(&source, &name_cu, &texts, &names, &options)?;
        let out = dir.join(format!("{name}.fatbin"));
        std::fs::write(&out, code).map_err(|e| io(&out, e))
    }

    /// The machine code of the kernels in `source`.
    fn run(
        &self,
        source: &CStr,
        name: &CStr,
        texts: &[CString],
        names: &[CString],
        options: &[CString],
    ) -> Result<Vec<u8>, String> {
        type Create = unsafe extern "C" fn(
            *mut Program,
            *const c_char,
            *const c_char,
            c_int,
            *const *const c_char,
            *const *const c_char,
        ) -> c_int;
        type Compile = unsafe extern "C" fn(Program, c_int, *const *const c_char) -> c_int;
        type Size = unsafe extern "C" fn(Program, *mut usize) -> c_int;
        type Get = unsafe extern "C" fn(Program, *mut u8) -> c_int;
        type Destroy = unsafe extern "C" fn(*mut Program) -> c_int;
        let sym = |name: &CStr| symbol(&self.lib, name);
        let pointers = |v: &[CString]| v.iter().map(|s| s.as_ptr()).collect::<Vec<_>>();
        let (texts, names, options) = (pointers(texts), pointers(names), pointers(options));
        // SAFETY: the types are those that nvrtc.h declares for these names.
        // The strings and arrays outlive the calls, each array has the length
        // that it is passed with and each buffer the size that NVRTC gave.
        unsafe {
            let create: Create = std::mem::transmute(sym(c"nvrtcCreateProgram")?);
            let compile: Compile = std::mem::transmute(sym(c"nvrtcCompileProgram")?);
            let log_size: Size = std::mem::transmute(sym(c"nvrtcGetProgramLogSize")?);
            let log: Get = std::mem::transmute(sym(c"nvrtcGetProgramLog")?);
            let code_size: Size = std::mem::transmute(sym(c"nvrtcGetCUBINSize")?);
            let code: Get = std::mem::transmute(sym(c"nvrtcGetCUBIN")?);
            let destroy: Destroy = std::mem::transmute(sym(c"nvrtcDestroyProgram")?);
            let mut p: Program = std::ptr::null_mut();
            let e = create(
                &mut p,
                source.as_ptr(),
                name.as_ptr(),
                texts.len() as c_int,
                texts.as_ptr(),
                names.as_ptr(),
            );
            if e != 0 {
                return Err(format!("NVRTC failed with error {e}"));
            }
            let bytes = |size: Size, get: Get| {
                let mut n = 0;
                let mut v = Vec::new();
                if size(p, &mut n) == 0 {
                    v.resize(n, 0);
                    if get(p, v.as_mut_ptr()) != 0 {
                        v.clear();
                    }
                }
                v
            };
            let e = compile(p, options.len() as c_int, options.as_ptr());
            let result = match e {
                0 => Ok(bytes(code_size, code)),
                _ => {
                    let log = bytes(log_size, log);
                    let log = String::from_utf8_lossy(&log);
                    Err(format!(
                        "compiling the kernels with NVRTC failed (error {e}):\n{}",
                        log.trim_end_matches('\0')
                    ))
                }
            };
            destroy(&mut p);
            match result {
                Ok(code) if code.is_empty() => Err("NVRTC gave no code for the kernels".into()),
                result => result,
            }
        }
    }
}

/// The function `name` of NVRTC, the library `lib`.
fn symbol(lib: &Path, name: &CStr) -> Result<*mut c_void, String> {
    // The handle stays open, since the function is in use.
    // SAFETY: the library is NVIDIA's.
    let lib = unsafe { sys::open(lib) }.map_err(|e| format!("cannot load NVRTC: {e}"))?;
    // SAFETY: the library is open and nothing closes it.
    unsafe { sys::symbol(lib, name) }.map_err(|e| format!("cannot use NVRTC: {e}"))
}

/// The version of NVRTC, the library `lib`, such as 12 and 9.
fn version(lib: &Path) -> Result<(c_int, c_int), String> {
    type Version = unsafe extern "C" fn(*mut c_int, *mut c_int) -> c_int;
    let (mut major, mut minor) = (0, 0);
    // SAFETY: nvrtc.h declares this type for the name. The function writes
    // two ints.
    let e = unsafe {
        let version: Version = std::mem::transmute(symbol(lib, c"nvrtcVersion")?);
        version(&mut major, &mut minor)
    };
    match e {
        0 => Ok((major, minor)),
        _ => Err(format!("NVRTC failed with error {e}")),
    }
}

/// The compute capabilities that NVRTC, the library `lib`, compiles for,
/// such as 75 for 7.5.
fn archs(lib: &Path) -> Result<Vec<c_int>, String> {
    type Count = unsafe extern "C" fn(*mut c_int) -> c_int;
    type Archs = unsafe extern "C" fn(*mut c_int) -> c_int;
    let mut n = 0;
    // SAFETY: nvrtc.h declares these types for the names. The second
    // function writes as many ints as the first one gives.
    unsafe {
        let count: Count = std::mem::transmute(symbol(lib, c"nvrtcGetNumSupportedArchs")?);
        let get: Archs = std::mem::transmute(symbol(lib, c"nvrtcGetSupportedArchs")?);
        if count(&mut n) == 0 && n > 0 {
            let mut archs = vec![0; n as usize];
            if get(archs.as_mut_ptr()) == 0 {
                return Ok(archs);
            }
        }
    }
    Err("NVRTC names no GPU that it compiles for".into())
}

/// The directories where pip puts packages: for the Python next to frugl, as
/// in a virtual environment, for that of the environment `~/.frugl-cuda` and
/// for the one on the `PATH`.
fn package_dirs() -> Vec<PathBuf> {
    let exe = std::env::current_exe().ok();
    let beside = exe.and_then(|exe| Some(exe.parent()?.join("python3")));
    let own =
        std::env::var_os(crate::HOME).map(|home| Path::new(&home).join(".frugl-cuda/bin/python3"));
    let pythons = beside.into_iter().chain(own).chain(["python3".into()]);
    pythons.flat_map(|python| python_path(&python)).collect()
}

/// The directories where `python` looks for packages, or none if it does
/// not run.
fn python_path(python: &Path) -> Vec<PathBuf> {
    // Paths may have letters that the encoding of the terminal lacks.
    let out = Command::new(python)
        .args([
            "-X",
            "utf8",
            "-c",
            "import sys; print(*sys.path, sep='\\n')",
        ])
        .env_remove("PYTHONIOENCODING")
        .output();
    match out {
        Ok(out) if out.status.success() => {
            let text = String::from_utf8_lossy(&out.stdout);
            (text.lines().filter(|l| !l.is_empty()))
                .map(PathBuf::from)
                .collect()
        }
        _ => Vec::new(),
    }
}

/// NVRTC and cuBLAS of the toolkit that has the program `nvcc`, if it is one
/// of CUDA 13. With an older one `nvcc` compiles or says why it cannot.
fn toolkit(nvcc: &Path) -> Option<[PathBuf; 2]> {
    // A link such as /usr/bin/nvcc can be on the PATH.
    let nvcc = nvcc.canonicalize().ok()?;
    let root = nvcc.parent()?.parent()?;
    let files = ["libnvrtc.so.13", "libcublas.so.13"];
    let mut dirs = ["lib64", "lib"].map(|lib| root.join(lib)).into_iter();
    dirs.find(|dir| files.iter().all(|f| dir.join(f).exists()))
        .map(|dir| files.map(|f| dir.join(f)))
}

/// The file whose name starts with `name` in the directory of `file`.
fn beside(file: &Path, name: &str) -> Option<PathBuf> {
    let dir = file.parent().and_then(|dir| std::fs::read_dir(dir).ok());
    dir.into_iter()
        .flatten()
        .flatten()
        .find(|f| (f.file_name().as_encoded_bytes()).starts_with(name.as_bytes()))
        .map(|f| f.path())
}

/// Loads the library `lib` with `loads`, after the one beside it that it
/// needs, whose name starts with `part`.
fn whole(
    lib: &Path,
    part: &str,
    loads: &dyn Fn(&Path) -> Result<(), String>,
) -> Result<(), String> {
    match beside(lib, &format!("{part}.so.")) {
        None => Err(format!("has no {part} beside it")),
        Some(part) => loads(&part).and_then(|()| loads(lib)),
    }
}

/// Loads the library `lib`, which fails if it is damaged. It stays loaded.
fn load(lib: &Path) -> Result<(), String> {
    // A file that ends early can load and then stop the process. The table
    // that the header of an ELF file places at its end shows how long it is.
    let mut head = [0; 64];
    let file = std::fs::File::open(lib).and_then(|mut f| {
        f.read_exact(&mut head)?;
        f.metadata()
    });
    let table = u64::from_le_bytes(head[40..48].try_into().unwrap());
    let [size, rows] = [58, 60].map(|i| u64::from(u16::from_le_bytes([head[i], head[i + 1]])));
    if !file.is_ok_and(|f| f.len() >= table.saturating_add(size * rows)) {
        return Err(format!("{} is not complete", lib.display()));
    }
    // SAFETY: the library is NVIDIA's.
    unsafe { sys::open(lib) }
        .map(drop)
        .map_err(|e| format!("cannot load it: {e}"))
}

/// NVRTC and cuBLAS in `dirs`, both of the newest CUDA that runs on `driver`
/// and `gpu` (see [`Nvrtc::find`]). They can be in two of the directories.
/// An NVRTC counts only if `compiles` finds that it compiles for the GPU.
/// A package is passed over too if it lacks a file of its own or if `loads`
/// says why one is damaged.
fn packages(
    dirs: &[PathBuf],
    driver: c_int,
    gpu: c_int,
    loads: &dyn Fn(&Path) -> Result<(), String>,
    compiles: &dyn Fn(&Path) -> Result<bool, String>,
) -> Result<(PathBuf, PathBuf), String> {
    if driver < 12000 {
        return Err(format!(
            "the NVIDIA driver is too old: it runs CUDA {}.{} and frugl needs CUDA 12 or \
             newer. Update the driver to version 525.60.13 or newer, or for WSL 2 the one \
             in Windows to version 528.33 or newer",
            driver / 1000,
            driver % 1000 / 10
        ));
    }
    // CUDA 13 dropped the GPUs before Turing.
    let new = driver >= 13000 && gpu >= 75;
    let mut passed = Vec::new();
    let mut unknown = false;
    for [nvrtc, cublas] in new.then_some(CUDA13).into_iter().chain([CUDA12]) {
        let all = |file| dirs.iter().map(move |dir: &PathBuf| dir.join(file));
        let nvrtc = all(nvrtc).filter(|p| p.exists()).find(|p| {
            let why = match whole(p, BUILTINS, loads).and_then(|()| compiles(p)) {
                Ok(true) => return true,
                Ok(false) => {
                    unknown = true;
                    format!("does not compile for this GPU, sm_{gpu}")
                }
                Err(why) => why,
            };
            passed.push(format!("{}: {why}", p.display()));
            false
        });
        let cublas = all(cublas).filter(|p| p.exists()).find(|p| {
            let found = whole(p, CUBLAS_LT, loads);
            if let Err(why) = &found {
                passed.push(format!("{}: {why}", p.display()));
            }
            found.is_ok()
        });
        if let (Some(nvrtc), Some(cublas)) = (nvrtc, cublas) {
            return Ok((nvrtc, cublas));
        }
    }
    if !passed.is_empty() {
        // The newest CUDA knows GPUs that the last CUDA 12 does not.
        let (package, size) = match new && unknown {
            true => ("'nvidia-cublas==13.*'", "up to 574"),
            false => ("nvidia-cublas-cu12", "671"),
        };
        return Err(format!(
            "{}. To install them again, a download of {size} MB, run `python3 -m venv \
             ~/.frugl-cuda && ~/.frugl-cuda/bin/python3 -m pip install --force-reinstall \
             {package}`",
            passed.join(". ")
        ));
    }
    Err(
        "CUDA needs NVIDIA's compiler for the GPU and cuBLAS. To install them, a \
         download of 671 MB, run `python3 -m venv ~/.frugl-cuda && \
         ~/.frugl-cuda/bin/python3 -m pip install nvidia-cublas-cu12`. On Debian or \
         Ubuntu run `sudo apt install build-essential python3-venv` before it. `nvcc` \
         from the CUDA toolkit on the PATH works too"
            .into(),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use frugl_codegen_c::Options;
    use frugl_sched::Target;

    /// The first of `dirs` that has `file`, with it.
    fn first(dirs: &[PathBuf], file: &str) -> Option<PathBuf> {
        dirs.iter().map(|dir| dir.join(file)).find(|p| p.exists())
    }

    /// Puts empty files at `files` and the files that each package has
    /// beside NVRTC or cuBLAS.
    fn install(files: &[PathBuf]) {
        for file in files {
            let dir = file.parent().unwrap();
            std::fs::create_dir_all(dir).unwrap();
            std::fs::write(file, "").unwrap();
            for other in ["libnvrtc-builtins.so.12.9", "libcublasLt.so.12"] {
                std::fs::write(dir.join(other), "").unwrap();
            }
        }
    }

    /// Each package is found for the drivers and GPUs that it runs on, also
    /// if NVRTC and cuBLAS are in two places.
    #[test]
    fn packages_fit_the_driver_and_the_gpu() {
        let root = frugl_codegen_c::new_temp_dir("test").unwrap();
        let [old, new, nvrtc, cublas] = ["old", "new", "nvrtc", "cublas"].map(|d| root.join(d));
        install(&[
            old.join(CUDA12[0]),
            old.join(CUDA12[1]),
            new.join(CUDA13[0]),
            new.join(CUDA13[1]),
            nvrtc.join(CUDA12[0]),
            cublas.join(CUDA12[1]),
        ]);
        let find = |dirs: &[&PathBuf], driver, gpu| {
            let dirs: Vec<_> = dirs.iter().map(|d| d.to_path_buf()).collect();
            packages(&dirs, driver, gpu, &|_| Ok(()), &|_| Ok(true))
        };
        let is = |dir: &Path, files: [&str; 2]| Ok((dir.join(files[0]), dir.join(files[1])));
        assert_eq!(find(&[&old, &new], 13000, 75), is(&new, CUDA13));
        assert_eq!(find(&[&old, &new], 12080, 75), is(&old, CUDA12));
        assert_eq!(find(&[&old, &new], 12000, 75), is(&old, CUDA12));
        assert_eq!(find(&[&old, &new], 13000, 60), is(&old, CUDA12));
        assert_eq!(find(&[&old], 13000, 75), is(&old, CUDA12));
        let split = Ok((nvrtc.join(CUDA12[0]), cublas.join(CUDA12[1])));
        assert_eq!(find(&[&cublas, &nvrtc], 13000, 75), split);
        // Two versions do not go together.
        std::fs::remove_file(new.join(CUDA13[1])).unwrap();
        for (dirs, driver) in [
            (&[&cublas, &new][..], 13000),
            (&[&nvrtc], 13000),
            (&[&new], 12080),
            (&[], 13000),
        ] {
            let e = find(dirs, driver, 75).unwrap_err();
            assert!(e.contains("pip install nvidia-cublas-cu12"), "{e}");
        }
        std::fs::remove_dir_all(&root).unwrap();
    }

    /// A toolkit builds a step with its own NVRTC and cuBLAS, also if the
    /// `nvcc` on the `PATH` is a link into it. One of CUDA 12 does not.
    #[test]
    fn a_toolkit_has_nvrtc_beside_nvcc() {
        let root = frugl_codegen_c::new_temp_dir("test").unwrap();
        let [new, old] = ["13", "12"].map(|v| {
            let dir = root.join(v);
            let files = ["libnvrtc", "libcublas"].map(|f| dir.join(format!("lib64/{f}.so.{v}")));
            install(&files);
            std::fs::create_dir_all(dir.join("bin")).unwrap();
            std::fs::write(dir.join("bin/nvcc"), "").unwrap();
            (dir.join("bin/nvcc"), files)
        });
        #[cfg(unix)]
        let link = {
            let link = root.join("nvcc");
            std::os::unix::fs::symlink(&new.0, &link).unwrap();
            link
        };
        #[cfg(not(unix))]
        let link = new.0;
        let real = |files: [PathBuf; 2]| files.map(|p| p.canonicalize().unwrap());
        assert_eq!(toolkit(&link).map(real), Some(real(new.1)));
        assert_eq!(toolkit(&old.0), None);
        assert_eq!(toolkit(&root.join("none")), None);
        std::fs::remove_dir_all(&root).unwrap();
    }

    /// An NVRTC that does not know the GPU, or a package that lacks a file,
    /// does not hide a good one behind it. Without a good one the error says
    /// why each was passed over and how to install them again.
    #[test]
    fn a_package_that_cannot_build_is_passed_over() {
        let root = frugl_codegen_c::new_temp_dir("test").unwrap();
        let [old, half, good] = ["old", "half", "good"].map(|d| root.join(d));
        install(&[
            old.join(CUDA12[0]),
            half.join(CUDA12[0]),
            half.join(CUDA12[1]),
        ]);
        install(&[good.join(CUDA12[0]), good.join(CUDA12[1])]);
        std::fs::remove_file(half.join("nvidia/cublas/lib/libcublasLt.so.12")).unwrap();
        std::fs::remove_file(half.join("nvidia/cuda_nvrtc/lib/libnvrtc-builtins.so.12.9")).unwrap();
        let compiles = |lib: &Path| Ok(!lib.starts_with(&old));
        let packages = |dirs: &[PathBuf], driver, gpu, compiles: &dyn Fn(&Path) -> _| {
            packages(dirs, driver, gpu, &|_| Ok(()), compiles)
        };
        let dirs = [old.clone(), half.clone(), good.clone()];
        let found = packages(&dirs, 12080, 120, &compiles);
        assert_eq!(found, Ok((good.join(CUDA12[0]), good.join(CUDA12[1]))));
        let e = packages(&dirs[..2], 12080, 120, &compiles).unwrap_err();
        for why in [
            format!(
                "{}: does not compile for this GPU, sm_120",
                old.join(CUDA12[0]).display()
            ),
            format!(
                "{}: has no libnvrtc-builtins",
                half.join(CUDA12[0]).display()
            ),
            format!("{}: has no libcublasLt", half.join(CUDA12[1]).display()),
            "pip install --force-reinstall nvidia-cublas-cu12".into(),
        ] {
            assert!(e.contains(&why), "{e}");
        }
        std::fs::remove_dir_all(&root).unwrap();
    }

    /// A damaged file does not hide a good package behind it, and the error
    /// names it.
    #[test]
    fn a_damaged_package_is_passed_over() {
        let root = frugl_codegen_c::new_temp_dir("test").unwrap();
        let [bad, good] = ["bad", "good"].map(|d| root.join(d));
        for dir in [&bad, &good] {
            install(&[dir.join(CUDA12[0]), dir.join(CUDA12[1])]);
        }
        let dirs = [bad.clone(), good.clone()];
        // The files are empty, or end after a header that says how long an
        // ELF file is. One that ends early can load and stop the process.
        let mut head = [0; 64];
        head[40..48].copy_from_slice(&1000u64.to_le_bytes());
        let parts = [
            "nvidia/cuda_nvrtc/lib/libnvrtc-builtins.so.12.9",
            "nvidia/cublas/lib/libcublasLt.so.12",
        ];
        std::fs::write(good.join(parts[0]), head).unwrap();
        let e = packages(&dirs, 13000, 75, &load, &|_| Ok(true)).unwrap_err();
        // Windows writes a path with both kinds of slashes.
        let slashes = |s: &str| s.replace('\\', "/");
        for file in dirs.iter().flat_map(|d| parts.map(|p| d.join(p))) {
            let why = format!("{} is not complete", file.display());
            assert!(slashes(&e).contains(&slashes(&why)), "{e}");
        }
        assert!(e.contains("--force-reinstall nvidia-cublas-cu12`"), "{e}");
        // Each file counts.
        for file in [CUDA12[0], CUDA12[1], "nvidia/cublas/lib/libcublasLt.so.12"] {
            let damaged = bad.join(file);
            let loads = |lib: &Path| match lib == damaged {
                true => Err("cannot load it".to_string()),
                false => Ok(()),
            };
            let found = packages(&dirs, 13000, 75, &loads, &|_| Ok(true)).unwrap();
            let from = |i: usize| match file == CUDA12[i] || (i == 1 && file.contains("Lt")) {
                true => &good,
                false => &bad,
            };
            let want = (from(0).join(CUDA12[0]), from(1).join(CUDA12[1]));
            assert_eq!(found, want, "{file}");
        }
        std::fs::remove_dir_all(&root).unwrap();
    }

    /// A GPU that the last NVRTC of CUDA 12 does not know needs CUDA 13,
    /// if the driver runs it.
    #[test]
    fn a_newer_gpu_needs_a_newer_package() {
        let root = frugl_codegen_c::new_temp_dir("test").unwrap();
        install(&[root.join(CUDA12[0]), root.join(CUDA12[1])]);
        let dirs = [root.clone()];
        for (driver, package) in [
            (13000, "--force-reinstall 'nvidia-cublas==13.*'`"),
            (12080, "--force-reinstall nvidia-cublas-cu12`"),
        ] {
            let e = packages(&dirs, driver, 110, &|_| Ok(()), &|_| Ok(false)).unwrap_err();
            assert!(e.contains("does not compile for this GPU, sm_110"), "{e}");
            assert!(e.contains(package), "{e}");
        }
        std::fs::remove_dir_all(&root).unwrap();
    }

    /// A driver that runs none of the packages has to be updated.
    #[test]
    fn an_old_driver_is_named() {
        let e = packages(&[], 11040, 75, &|_| Ok(()), &|_| Ok(true)).unwrap_err();
        assert!(e.contains("it runs CUDA 11.4 "), "{e}");
        assert!(e.contains("Update the driver to version 525.60.13"), "{e}");
    }

    /// Kernels of another GPU, version or library are not used again.
    #[test]
    fn each_part_of_the_compiler_changes_its_description() {
        let dir = frugl_codegen_c::new_temp_dir("test").unwrap();
        let [a, b] = ["a", "b"].map(|n| dir.join(n));
        std::fs::write(&a, "1").unwrap();
        std::fs::write(&b, "1").unwrap();
        let mut all = vec![
            Nvrtc::describe(&a, (12, 9), "sm_75"),
            Nvrtc::describe(&a, (12, 9), "sm_89"),
            Nvrtc::describe(&a, (12, 8), "sm_75"),
            Nvrtc::describe(&b, (12, 9), "sm_75"),
        ];
        assert_eq!(all[0], Nvrtc::describe(&a, (12, 9), "sm_75"));
        std::fs::write(&a, "22").unwrap();
        all.push(Nvrtc::describe(&a, (12, 9), "sm_75"));
        std::fs::remove_dir_all(&dir).unwrap();
        let unique: std::collections::HashSet<_> = all.iter().collect();
        assert_eq!(unique.len(), all.len(), "{all:?}");
    }

    /// NVRTC compiles the kernels of a graph and those of frugl_cuda.h,
    /// which needs no GPU and no cuBLAS. Without NVRTC the test passes with a note, but on Linux with
    /// `FRUGL_REQUIRE_TOOLS=1` it fails.
    #[test]
    fn nvrtc_compiles_kernels() {
        let dirs = package_dirs();
        let Some(lib) = [CUDA13[0], CUDA12[0]].iter().find_map(|f| first(&dirs, f)) else {
            let required = std::env::var_os("FRUGL_REQUIRE_TOOLS").is_some_and(|v| v == "1");
            assert!(
                !(required && cfg!(target_os = "linux")),
                "no NVRTC found and FRUGL_REQUIRE_TOOLS=1 requires it. CONTRIBUTING.md says \
                 how to install it"
            );
            return eprintln!("skipped: no NVRTC found");
        };
        assert!(version(&lib).unwrap().0 >= 12);
        let nvrtc = Nvrtc {
            lib,
            link: Vec::new(),
            arch: "sm_75".into(),
            id: String::new(),
        };
        let graph = include_str!("../../frugl-codegen-cuda/tests/graphs/small_kernels.fgir");
        let graph = frugl_ir::text::parse(graph).unwrap();
        let p = frugl_sched::schedule_for(&graph, Target::Cuda).unwrap();
        let layout = frugl_plan::plan_for(&p, Target::Cuda).layout;
        let opts = Options {
            name: "small".into(),
            emit_main: false,
            driver_scalars: Vec::new(),
            split: None,
        };
        let mut files = frugl_codegen_cuda::emit(&p, &layout, &opts).unwrap().files;
        let cu = files.pop().unwrap().1;
        let kernels: Vec<_> = frugl_codegen_cuda::kernels(&cu).collect();
        for (name, header) in [("all", true), ("own", false)] {
            let texts = kernels.iter().map(|k| k.1);
            let text = frugl_codegen_cuda::kernels_file(texts, header);
            files.push((format!("{name}.cu"), text));
        }
        let dir = frugl_codegen_c::new_temp_dir("test").unwrap();
        for (file, text) in files {
            std::fs::write(dir.join(file), text).unwrap();
        }
        let codes = ["all", "own"].map(|name| {
            nvrtc.compile(&dir, name)?;
            std::fs::read(dir.join(format!("{name}.fatbin"))).map_err(|e| e.to_string())
        });
        std::fs::remove_dir_all(&dir).unwrap();
        let [all, own] = codes.map(Result::unwrap);
        let has = |code: &[u8], k: &str| code.windows(k.len()).any(|w| w == k.as_bytes());
        for code in [&all, &own] {
            assert!(code.starts_with(b"\x7fELF"));
            assert!(kernels.iter().all(|k| has(code, k.0)));
        }
        // The add of the sums of several GPUs and the kernels that sort the
        // rows of a mixture of experts are in the code of every step, once.
        for k in ["gather_k", "sort_k", "unsort_k"] {
            let k = format!("frugl_cuda_{k}");
            assert_eq!([&all, &own].map(|code| has(code, &k)), [true, false], "{k}");
        }
    }
}
