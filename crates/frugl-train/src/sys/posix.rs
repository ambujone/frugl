//! The system calls of macOS and Linux.

use std::ffi::{CStr, CString, c_char, c_int, c_void};
use std::path::Path;

#[cfg(target_os = "macos")]
const RTLD_LOCAL: c_int = 4;
#[cfg(not(target_os = "macos"))]
const RTLD_LOCAL: c_int = 0;
const RTLD_NOW: c_int = 2;

const PROT_READ: c_int = 1;
const PROT_WRITE: c_int = 2;
const MAP_PRIVATE: c_int = 2;
#[cfg(not(target_os = "linux"))]
const MAP_FIXED: c_int = 0x10;
#[cfg(target_os = "macos")]
const MAP_ANON: c_int = 0x1000;
#[cfg(not(target_os = "macos"))]
const MAP_ANON: c_int = 0x20;

unsafe extern "C" {
    fn mmap(
        addr: *mut c_void,
        len: usize,
        prot: c_int,
        flags: c_int,
        fd: c_int,
        off: i64,
    ) -> *mut c_void;
    fn munmap(addr: *mut c_void, len: usize) -> c_int;
    #[cfg(target_os = "linux")]
    fn madvise(addr: *mut c_void, len: usize, advice: c_int) -> c_int;
    fn dlopen(path: *const c_char, mode: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, name: *const c_char) -> *mut c_void;
    fn dlclose(handle: *mut c_void) -> c_int;
    fn dlerror() -> *mut c_char;
}

/// A new zeroed mapping of `bytes` bytes, or null if the system has no
/// room for it. Its pages take memory only once they are touched.
pub fn map(bytes: usize) -> *mut u8 {
    // SAFETY: the system picks the address of a new mapping, so no memory in
    // use changes.
    let ptr = unsafe {
        mmap(
            std::ptr::null_mut(),
            bytes,
            PROT_READ | PROT_WRITE,
            MAP_PRIVATE | MAP_ANON,
            -1,
            0,
        )
    };
    // MAP_FAILED is -1.
    if ptr as isize == -1 {
        std::ptr::null_mut()
    } else {
        ptr.cast()
    }
}

/// Asks Linux to back a mapping that [`map`] made with huge pages where
/// the system leaves that to each program. A large mapping then takes
/// hundreds of times fewer page faults when it is first written. It holds
/// the same bytes and pages are still taken only once they are touched.
/// Other systems and a Linux set to never or always do so stay as they are.
pub fn prefer_huge_pages(ptr: *mut u8, bytes: usize) {
    #[cfg(target_os = "linux")]
    {
        const MADV_HUGEPAGE: c_int = 14;
        // SAFETY: this only advises the system about a mapping. A failure
        // leaves the mapping as it is.
        unsafe { madvise(ptr.cast(), bytes, MADV_HUGEPAGE) };
    }
    #[cfg(not(target_os = "linux"))]
    let _ = (ptr, bytes);
}

/// Frees a mapping.
///
/// # Safety
///
/// `ptr` and `bytes` must be those of a mapping that [`map`] made and
/// nothing may use it afterwards.
pub unsafe fn unmap(ptr: *mut u8, bytes: usize) {
    // SAFETY: the caller gives a whole mapping that nothing uses any more.
    unsafe { munmap(ptr.cast(), bytes) };
}

/// Gives back the memory of whole pages of a mapping, which then read as
/// zeros.
///
/// # Safety
///
/// The `bytes` bytes at `ptr` must be whole pages of a mapping that
/// [`map`] made and nothing may hold a reference to them.
pub unsafe fn discard(ptr: *mut u8, bytes: usize) {
    // Linux clears the pages in place. If that fails, the old pages stay
    // until the mapping is freed. A failed `mmap` could leave a hole there,
    // which another mapping may fill before `unmap` frees the range.
    #[cfg(target_os = "linux")]
    {
        const MADV_DONTNEED: c_int = 4;
        // SAFETY: the caller gives whole pages of a private mapping without a
        // file. Nothing refers to them.
        unsafe { madvise(ptr.cast(), bytes, MADV_DONTNEED) };
    }
    // `madvise` does not clear pages on macOS. Fresh pages mapped over the
    // old ones replace them.
    // SAFETY: the caller gives whole pages of a mapping of `map` that nothing
    // refers to, so the new pages replace no other memory.
    #[cfg(not(target_os = "linux"))]
    unsafe {
        mmap(
            ptr.cast(),
            bytes,
            PROT_READ | PROT_WRITE,
            MAP_PRIVATE | MAP_ANON | MAP_FIXED,
            -1,
            0,
        )
    };
}

fn dl_error() -> String {
    // SAFETY: the call takes nothing.
    let e = unsafe { dlerror() };
    if e.is_null() {
        "unknown error".into()
    } else {
        // SAFETY: `e` is a C string that stays until this thread calls the
        // next `dl` function. It is copied before that.
        unsafe { CStr::from_ptr(e) }.to_string_lossy().into_owned()
    }
}

/// Loads the shared library at `path`, or the one the system finds under
/// that name. It stays loaded until [`close`].
///
/// # Safety
///
/// The code that the library runs when it is loaded must be sound to run.
pub unsafe fn open(path: &Path) -> Result<*mut c_void, String> {
    let c = CString::new(path.as_os_str().as_encoded_bytes())
        .map_err(|_| format!("{}: bad path", path.display()))?;
    // SAFETY: `c` is a C string. The caller vouches for the library.
    match unsafe { dlopen(c.as_ptr(), RTLD_NOW | RTLD_LOCAL) } {
        h if h.is_null() => Err(dl_error()),
        h => Ok(h),
    }
}

/// The address of `name` in a library that [`open`] loaded.
///
/// # Safety
///
/// `lib` must come from [`open`] and not be closed.
pub unsafe fn symbol(lib: *mut c_void, name: &CStr) -> Result<*mut c_void, String> {
    // SAFETY: the caller gives an open library. `name` is a C string.
    match unsafe { dlsym(lib, name.as_ptr()) } {
        f if f.is_null() => Err(dl_error()),
        f => Ok(f),
    }
}

/// Unloads a library.
///
/// # Safety
///
/// `lib` must come from [`open`] and nothing of the library may be used
/// afterwards.
pub unsafe fn close(lib: *mut c_void) {
    // SAFETY: the caller gives an open library that nothing uses any more.
    unsafe { dlclose(lib) };
}

/// Marks the file at `path` as used now. A failure is ignored.
pub fn touch(path: &Path) {
    if let Ok(f) = std::fs::File::open(path) {
        let _ = f.set_modified(std::time::SystemTime::now());
    }
}

/// Maps the first `bytes` bytes of `file` to read them, or gives `None` if
/// the system cannot.
#[cfg(unix)]
pub fn map_file(file: &std::fs::File, bytes: usize) -> Option<*const u8> {
    use std::os::fd::AsRawFd;
    let fd = file.as_raw_fd();
    // SAFETY: the file is open. The system picks the address of a new
    // mapping, so no memory in use changes.
    let ptr = unsafe { mmap(std::ptr::null_mut(), bytes, PROT_READ, MAP_PRIVATE, fd, 0) };
    // MAP_FAILED is -1.
    (ptr as isize != -1).then_some(ptr.cast_const().cast())
}

/// Frees a mapping of a file.
///
/// # Safety
///
/// `ptr` and `bytes` must be those of a mapping that [`map_file`] made and
/// nothing may use it afterwards.
#[cfg(unix)]
pub unsafe fn unmap_file(ptr: *const u8, bytes: usize) {
    // SAFETY: the caller gives a whole mapping that nothing uses any more.
    unsafe { munmap(ptr.cast_mut().cast(), bytes) };
}

/// Fills `buf` with the bytes of `file` from `offset` on.
#[cfg(unix)]
pub fn read_exact_at(file: &std::fs::File, buf: &mut [u8], offset: u64) -> std::io::Result<()> {
    std::os::unix::fs::FileExt::read_exact_at(file, buf, offset)
}

/// WebAssembly has no files to read from.
#[cfg(not(unix))]
pub fn read_exact_at(_: &std::fs::File, _: &mut [u8], _: u64) -> std::io::Result<()> {
    Err(std::io::ErrorKind::Unsupported.into())
}

/// The bytes of memory that this process can still take without swapping,
/// if the system says so. In a container its limit counts too.
pub fn free_memory() -> Option<u64> {
    #[cfg(target_os = "macos")]
    {
        // The percentage of the memory that is free or can be freed at once.
        let mut level: c_int = 0;
        let mut bytes = 0u64;
        // SAFETY: the types are those of the two values.
        unsafe {
            sysctl(c"kern.memorystatus_level", &mut level)?;
            sysctl(c"hw.memsize", &mut bytes)?;
        }
        Some(bytes / 100 * u64::try_from(level).ok()?)
    }
    #[cfg(not(target_os = "macos"))]
    free_in(Path::new("/"))
}

/// The model of the processor and what it can do, as the system says it.
pub fn processor() -> String {
    #[cfg(target_os = "macos")]
    {
        let mut name = [0u8; 256];
        // SAFETY: any bytes make this array.
        let _ = unsafe { sysctl(c"machdep.cpu.brand_string", &mut name) };
        let end = name.iter().position(|&b| b == 0).unwrap_or(0);
        String::from_utf8_lossy(&name[..end]).into_owned()
    }
    #[cfg(not(target_os = "macos"))]
    {
        let text = std::fs::read_to_string("/proc/cpuinfo").unwrap_or_default();
        // The first processor on x86-64, then on arm64.
        let names = [
            "model name",
            "flags",
            "CPU implementer",
            "CPU part",
            "Features",
        ];
        let line = |name| text.lines().find(|l| l.starts_with(name));
        let lines: Vec<&str> = names.into_iter().filter_map(line).collect();
        lines.join("\n")
    }
}

/// Reads the value `name` of the system into `to`, or gives `None`.
///
/// # Safety
///
/// Any bytes must make a `T`.
#[cfg(target_os = "macos")]
unsafe fn sysctl<T>(name: &CStr, to: &mut T) -> Option<()> {
    unsafe extern "C" {
        fn sysctlbyname(
            name: *const c_char,
            old: *mut c_void,
            old_len: *mut usize,
            new: *const c_void,
            new_len: usize,
        ) -> c_int;
    }
    let mut len = size_of::<T>();
    let old = std::ptr::from_mut(to).cast();
    // SAFETY: `len` is the size of `to`, so no more than that is written.
    let rc = unsafe { sysctlbyname(name.as_ptr(), old, &mut len, std::ptr::null(), 0) };
    (rc == 0).then_some(())
}

/// [`free_memory`] of the Linux whose files are in `root`.
#[cfg(not(target_os = "macos"))]
fn free_in(root: &Path) -> Option<u64> {
    let read = |file: String| std::fs::read_to_string(root.join(file)).ok();
    let field = |text: &str, name: &str| -> Option<u64> {
        let line = text.lines().find_map(|l| l.strip_prefix(name))?;
        line.split_whitespace().next()?.parse().ok()
    };
    let mut free = 1024 * field(&read("proc/meminfo".into())?, "MemAvailable:")?;
    let groups = read("proc/self/cgroup".into()).unwrap_or_default();
    for line in groups.lines() {
        // `0::/path` for version 2 of cgroups, `9:memory:/path` for 1.
        let mut parts = line.splitn(3, ':').skip(1);
        let (Some(kinds), Some(path)) = (parts.next(), parts.next()) else {
            continue;
        };
        let (dir, limit, used, cached) = match kinds {
            "" => ("", "memory.max", "memory.current", "inactive_file "),
            k if k.split(',').any(|k| k == "memory") => (
                "memory/",
                "memory.limit_in_bytes",
                "memory.usage_in_bytes",
                "total_inactive_file ",
            ),
            _ => continue,
        };
        // The limits of the groups around it hold too. A container may see
        // its own group as the root.
        for group in Path::new(path.trim_start_matches('/')).ancestors() {
            let read = |f: &str| read(format!("sys/fs/cgroup/{dir}{}/{f}", group.display()));
            let bytes = |f: &str| read(f)?.trim().parse::<u64>().ok();
            if let (Some(limit), Some(used)) = (bytes(limit), bytes(used)) {
                // Files that the system can forget count as used.
                let stat = read("memory.stat").unwrap_or_default();
                let used = used.saturating_sub(field(&stat, cached).unwrap_or(0));
                free = free.min(limit.saturating_sub(used));
            }
        }
    }
    Some(free)
}

#[cfg(all(test, not(target_os = "macos")))]
mod tests {
    use super::*;

    /// The limit of a container counts, also that of a group around it, and
    /// files that the system can forget do not.
    #[test]
    fn the_limit_of_a_container_counts() {
        let root = frugl_codegen_c::new_temp_dir("free").unwrap();
        let write = |file: &str, text: &str| {
            let path = root.join(file);
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            std::fs::write(path, text).unwrap();
        };
        assert_eq!(free_in(&root), None);
        write(
            "proc/meminfo",
            "MemTotal: 9000 kB\nMemAvailable:    8000 kB\n",
        );
        assert_eq!(free_in(&root), Some(8000 << 10));
        write("proc/self/cgroup", "0::/a/b\n");
        write("sys/fs/cgroup/a/b/memory.max", "max\n");
        write("sys/fs/cgroup/a/b/memory.current", "5000\n");
        assert_eq!(free_in(&root), Some(8000 << 10));
        write("sys/fs/cgroup/a/memory.max", "70000\n");
        write("sys/fs/cgroup/a/memory.current", "50000\n");
        write(
            "sys/fs/cgroup/a/memory.stat",
            "anon 1\ninactive_file 10000\n",
        );
        assert_eq!(free_in(&root), Some(30000));
        // Version 1, where the container sees its group as the root.
        write("proc/self/cgroup", "5:cpu:/c\n4:memory:/docker/c\n");
        write("sys/fs/cgroup/memory/memory.limit_in_bytes", "6000\n");
        write("sys/fs/cgroup/memory/memory.usage_in_bytes", "7000\n");
        write(
            "sys/fs/cgroup/memory/memory.stat",
            "total_inactive_file 2000\n",
        );
        assert_eq!(free_in(&root), Some(1000));
        std::fs::remove_dir_all(&root).unwrap();
    }
}
