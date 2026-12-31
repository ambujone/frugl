//! The system calls of Windows, from kernel32.

use std::ffi::{CStr, c_char, c_void};
use std::fs::{File, OpenOptions};
use std::io::Error;
use std::os::windows::ffi::OsStrExt;
use std::os::windows::fs::{FileExt, OpenOptionsExt};
use std::os::windows::io::AsRawHandle;
use std::path::Path;

const MEM_COMMIT: u32 = 0x1000;
const MEM_RESERVE: u32 = 0x2000;
const MEM_DECOMMIT: u32 = 0x4000;
const MEM_RELEASE: u32 = 0x8000;
const MEM_MAPPED: u32 = 0x40000;
const MEM_PRESERVE_PLACEHOLDER: u32 = 2;
const MEM_REPLACE_PLACEHOLDER: u32 = 0x4000;
const MEM_RESERVE_PLACEHOLDER: u32 = 0x40000;
const PAGE_NOACCESS: u32 = 1;
const PAGE_READONLY: u32 = 2;
const PAGE_READWRITE: u32 = 4;
const FILE_MAP_READ: u32 = 4;
const FILE_WRITE_ATTRIBUTES: u32 = 0x100;
const FILE_FLAG_DELETE_ON_CLOSE: u32 = 0x400_0000;

/// `VirtualAlloc2`, which Windows has since version 1803 of Windows 10.
type Alloc2 = unsafe extern "system" fn(
    process: *mut c_void,
    addr: *mut c_void,
    size: usize,
    kind: u32,
    protect: u32,
    more: *mut c_void,
    count: u32,
) -> *mut c_void;

/// `MapViewOfFile3`, as old as [`Alloc2`].
type Map3 = unsafe extern "system" fn(
    mapping: *mut c_void,
    process: *mut c_void,
    addr: *mut c_void,
    offset: u64,
    size: usize,
    kind: u32,
    protect: u32,
    more: *mut c_void,
    count: u32,
) -> *mut c_void;

/// `MEMORY_BASIC_INFORMATION` of winnt.h.
#[repr(C)]
struct Pages {
    at: *mut u8,
    /// The start of what one call mapped.
    start: *mut u8,
    first_protect: u32,
    bytes: usize,
    state: u32,
    protect: u32,
    kind: u32,
}

#[link(name = "kernel32")]
unsafe extern "system" {
    fn VirtualAlloc(addr: *mut c_void, size: usize, kind: u32, protect: u32) -> *mut c_void;
    fn VirtualFree(addr: *mut c_void, size: usize, kind: u32) -> i32;
    fn VirtualQuery(addr: *const c_void, out: *mut Pages, size: usize) -> usize;
    fn VirtualUnlock(addr: *mut c_void, size: usize) -> i32;
    fn FlushViewOfFile(addr: *const c_void, size: usize) -> i32;
    fn GetModuleHandleW(name: *const u16) -> *mut c_void;
    fn CreateFileMappingW(
        file: *mut c_void,
        security: *const c_void,
        protect: u32,
        size_high: u32,
        size_low: u32,
        name: *const u16,
    ) -> *mut c_void;
    fn MapViewOfFile(
        mapping: *mut c_void,
        access: u32,
        offset_high: u32,
        offset_low: u32,
        bytes: usize,
    ) -> *mut c_void;
    fn UnmapViewOfFile(addr: *const c_void) -> i32;
    fn CloseHandle(handle: *mut c_void) -> i32;
    fn LoadLibraryW(path: *const u16) -> *mut c_void;
    fn GetProcAddress(lib: *mut c_void, name: *const c_char) -> *mut c_void;
    fn FreeLibrary(lib: *mut c_void) -> i32;
    fn GetDiskFreeSpaceExW(
        dir: *const u16,
        available: *mut u64,
        all: *mut u64,
        free: *mut u64,
    ) -> i32;
    fn FileTimeToSystemTime(time: *const u64, out: *mut [u16; 8]) -> i32;
    fn SystemTimeToTzSpecificLocalTime(
        zone: *const c_void,
        time: *const [u16; 8],
        out: *mut [u16; 8],
    ) -> i32;
}

/// The year, month, day, hour, minute and second of now in the time zone of
/// the machine.
pub fn local_time() -> Option<[i64; 6]> {
    let now = std::time::SystemTime::now();
    let since = now.duration_since(std::time::UNIX_EPOCH).ok()?;
    // Windows counts 100 ns steps since 1601.
    let ticks = u64::try_from(since.as_nanos() / 100).ok()? + 116_444_736_000_000_000;
    let (mut utc, mut local) = ([0; 8], [0; 8]);
    // SAFETY: all point to memory of ours of the size that the calls want,
    // and a null zone is that of the machine.
    let done = unsafe {
        FileTimeToSystemTime(&ticks, &mut utc) != 0
            && SystemTimeToTzSpecificLocalTime(std::ptr::null(), &utc, &mut local) != 0
    };
    let [year, month, _, day, hour, minute, second, _] = local.map(i64::from);
    done.then_some([year, month, day, hour, minute, second])
}

/// The two calls that can put a file into a part of a mapping. An older Windows
/// lacks them, so a program that links them would not start there.
fn placeholders() -> Option<(Alloc2, Map3)> {
    let name: Vec<u16> = "kernelbase.dll".encode_utf16().chain([0]).collect();
    // SAFETY: the names end with a 0. The library is loaded in every process,
    // and the functions have these types.
    unsafe {
        let lib = GetModuleHandleW(name.as_ptr());
        let alloc = GetProcAddress(lib, c"VirtualAlloc2".as_ptr());
        let map = GetProcAddress(lib, c"MapViewOfFile3".as_ptr());
        if alloc.is_null() || map.is_null() {
            return None;
        }
        Some((
            std::mem::transmute::<*mut c_void, Alloc2>(alloc),
            std::mem::transmute::<*mut c_void, Map3>(map),
        ))
    }
}

/// What the system says about the pages at `ptr`.
fn pages(ptr: *const u8) -> Option<Pages> {
    let mut out = std::mem::MaybeUninit::uninit();
    // SAFETY: the call reads no memory at `ptr`. It fills `out` if it gives a
    // size other than 0.
    unsafe {
        let size = VirtualQuery(ptr.cast(), out.as_mut_ptr(), size_of::<Pages>());
        (size != 0).then(|| out.assume_init())
    }
}

/// A new zeroed mapping of `bytes` bytes, or null if the system has no
/// room for it. Its pages take memory only once they are touched, but
/// Windows promises room for all of them now. With `sparse` it only keeps the
/// addresses, and nothing may touch them before [`lay_on_disk`].
pub fn map(bytes: usize, sparse: bool) -> *mut u8 {
    let (none, any) = (std::ptr::null_mut(), std::ptr::null_mut());
    // SAFETY: the system picks the address of new pages, so no memory in use
    // changes.
    unsafe {
        if !sparse {
            return VirtualAlloc(any, bytes, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE).cast();
        }
        match placeholders() {
            Some((alloc, _)) => {
                let kind = MEM_RESERVE | MEM_RESERVE_PLACEHOLDER;
                alloc(none, any, bytes, kind, PAGE_NOACCESS, none, 0).cast()
            }
            // `lay_on_disk` then says what is missing.
            None => VirtualAlloc(any, bytes, MEM_RESERVE, PAGE_NOACCESS).cast(),
        }
    }
}

/// Opens the file at `path` as `how` says. The system deletes it when it closes,
/// which must be after the [`unmap`] of a mapping that it holds.
pub fn open_unnamed(how: &mut OpenOptions, path: &Path) -> std::io::Result<File> {
    how.custom_flags(FILE_FLAG_DELETE_ON_CLOSE).open(path)
}

/// Lets `file` hold the last `bytes` of a mapping that [`map`] made with `sparse`,
/// from `ptr` on. They read as what is in the file, and as zeros after its end. The
/// part before them becomes memory.
///
/// # Safety
///
/// These must be whole pages of the mapping, up to its end, and `ptr` must be a
/// multiple of 64 KiB. Nothing may refer to the mapping.
pub unsafe fn lay_on_disk(ptr: *mut u8, bytes: usize, file: &File) -> Result<(), Error> {
    let (alloc, map) = placeholders()
        .ok_or_else(|| Error::other("that needs Windows 10 version 1803 or a newer one"))?;
    // This takes the room on the disk. A full disk would end the process at a
    // write to the mapping.
    file.set_len(bytes as u64)?;
    let start = pages(ptr).ok_or_else(Error::last_os_error)?.start;
    let front = ptr as usize - start as usize;
    let none = std::ptr::null_mut();
    // SAFETY: the file is open and the handle of the mapping is closed once. The
    // caller gives a mapping that nothing refers to. It is split in two, and the
    // memory and the file each replace one part. No other thread can take the
    // addresses in between.
    unsafe {
        // A mapping of size 0 has the size of the file.
        let (handle, name) = (file.as_raw_handle(), std::ptr::null());
        let mapping = CreateFileMappingW(handle, none, PAGE_READWRITE, 0, 0, name);
        if mapping.is_null() {
            return Err(Error::last_os_error());
        }
        let (split, take) = (
            MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER,
            MEM_RESERVE | MEM_COMMIT | MEM_REPLACE_PLACEHOLDER,
        );
        let (start, ptr) = (start.cast(), ptr.cast());
        let (kind, protect) = (MEM_REPLACE_PLACEHOLDER, PAGE_READWRITE);
        let laid = (front == 0
            || VirtualFree(start, front, split) != 0
                && !alloc(none, start, front, take, protect, none, 0).is_null())
            && !map(mapping, none, ptr, 0, bytes, kind, protect, none, 0).is_null();
        let done = match laid {
            true => Ok(()),
            false => Err(Error::last_os_error()),
        };
        // The view keeps the mapping open.
        CloseHandle(mapping);
        done
    }
}

/// Writes `bytes` of a mapping of [`lay_on_disk`] to its file and takes them
/// out of the memory of this process. They keep their values.
///
/// # Safety
///
/// These must be whole pages of that mapping.
pub unsafe fn write_out(ptr: *mut u8, bytes: usize) -> Result<(), Error> {
    // SAFETY: the caller gives whole pages of a view of a file, which has their
    // values after the first call. To unlock pages that nobody locked fails, but
    // takes them out of the memory of the process.
    unsafe {
        if FlushViewOfFile(ptr.cast(), bytes) == 0 {
            return Err(Error::last_os_error());
        }
        VirtualUnlock(ptr.cast(), bytes);
    }
    Ok(())
}

/// Only Linux has this advice.
pub fn prefer_huge_pages(_ptr: *mut u8, _bytes: usize, _huge: bool) {}

/// Does nothing: only glibc needs it, see `sys/posix.rs`.
pub fn steady_heap() {}

/// Does nothing, as [`steady_heap`].
pub fn trim_heap() {}

/// Frees a mapping, also one with a file at its end.
///
/// # Safety
///
/// `ptr` and `bytes` must be those of a mapping that [`map`] made and nothing
/// may use it afterwards.
pub unsafe fn unmap(ptr: *mut u8, bytes: usize) {
    let mut end = ptr.wrapping_add(bytes);
    // After `lay_on_disk` it has two parts, and each is freed as a whole.
    while end > ptr {
        let Some(part) = pages(end.wrapping_sub(1)) else {
            return;
        };
        // SAFETY: the caller gives a mapping that nothing uses any more, and
        // this is the start of a part of it. A size of 0 frees all of the part.
        unsafe {
            match part.kind {
                MEM_MAPPED => UnmapViewOfFile(part.start.cast()),
                _ => VirtualFree(part.start.cast(), 0, MEM_RELEASE),
            }
        };
        end = part.start;
    }
}

/// Gives back the memory of whole pages of a mapping, which then read as
/// zeros. Pages that a file holds stay as they are.
///
/// # Safety
///
/// The `bytes` bytes at `ptr` must be whole pages of a mapping that
/// [`map`] made and nothing may hold a reference to them.
pub unsafe fn discard(ptr: *mut u8, bytes: usize) {
    // SAFETY: the caller gives whole pages of a mapping of `map` that nothing
    // refers to. The address range stays reserved in between, so no other
    // mapping can take it.
    unsafe {
        if VirtualFree(ptr.cast(), bytes, MEM_DECOMMIT) != 0 {
            let p = VirtualAlloc(ptr.cast(), bytes, MEM_COMMIT, PAGE_READWRITE);
            // Another program took the memory in between. The pages are
            // gone, so nothing can go on.
            assert!(!p.is_null(), "out of memory: {}", last_error());
        }
    }
}

fn last_error() -> String {
    crate::io_message(&Error::last_os_error())
}

/// Loads the shared library at `path`, whatever its extension. It stays
/// loaded until [`close`].
///
/// # Safety
///
/// The code that the library runs when it is loaded must be sound to run.
pub unsafe fn open(path: &Path) -> Result<*mut c_void, String> {
    // Windows looks for a bare name, such as that of the loader of Vulkan, next
    // to frugl.exe and in its own folder. A path needs backslashes, which
    // `absolute` gives.
    let bare = path.parent() == Some(Path::new(""));
    let path = match bare {
        true => path.to_path_buf(),
        false => std::path::absolute(path).map_err(|e| crate::io_message(&e))?,
    };
    let wide: Vec<u16> = path.as_os_str().encode_wide().chain([0]).collect();
    // SAFETY: `wide` ends with a 0. The caller vouches for the library.
    match unsafe { LoadLibraryW(wide.as_ptr()) } {
        h if h.is_null() => Err(format!("{}: {}", path.display(), last_error())),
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
    match unsafe { GetProcAddress(lib, name.as_ptr()) } {
        f if f.is_null() => Err(last_error()),
        f => Ok(f),
    }
}

/// Unloads a library.
///
/// # Safety
///
/// `lib` must come from [`open`] and nothing of the library may be used
/// afterwards, nor may a thread still run in it.
pub unsafe fn close(lib: *mut c_void) {
    // SAFETY: the caller gives an open library that nothing uses any more.
    unsafe { FreeLibrary(lib) };
}

/// Marks the file at `path` as used now. A failure is ignored.
pub fn touch(path: &Path) {
    // Enough to set the time, also while the library is loaded.
    let file = std::fs::OpenOptions::new()
        .access_mode(FILE_WRITE_ATTRIBUTES)
        .open(path);
    if let Ok(f) = file {
        let _ = f.set_modified(std::time::SystemTime::now());
    }
}

/// The bytes that this user can still write to the disk of `dir`, if the
/// system says.
pub fn free_bytes(dir: &Path) -> Option<u64> {
    let dir: Vec<u16> = dir.as_os_str().encode_wide().chain([0]).collect();
    let (mut available, none) = (0, std::ptr::null_mut());
    // SAFETY: the path ends in a zero and the call takes null for what is not
    // wanted.
    let ok = unsafe { GetDiskFreeSpaceExW(dir.as_ptr(), &mut available, none, none) };
    (ok != 0).then_some(available)
}

/// Maps the first `bytes` bytes of `file` to read them, or gives `None` if
/// the system cannot.
pub fn map_file(file: &File, bytes: usize) -> Option<*const u8> {
    let (file, none) = (file.as_raw_handle(), std::ptr::null());
    // SAFETY: the file is open, the system picks the address of the view and
    // the handle of the mapping is closed once.
    unsafe {
        // A mapping of size 0 has the size of the file.
        let mapping = CreateFileMappingW(file, none, PAGE_READONLY, 0, 0, std::ptr::null());
        if mapping.is_null() {
            return None;
        }
        let ptr = MapViewOfFile(mapping, FILE_MAP_READ, 0, 0, bytes);
        // The view keeps the mapping open.
        CloseHandle(mapping);
        (!ptr.is_null()).then_some(ptr.cast_const().cast())
    }
}

/// Frees a mapping of a file.
///
/// # Safety
///
/// `ptr` must be that of a mapping that [`map_file`] made and nothing may
/// use it afterwards.
pub unsafe fn unmap_file(ptr: *const u8, _bytes: usize) {
    // SAFETY: the caller gives the start of a view that nothing uses any more.
    unsafe { UnmapViewOfFile(ptr.cast()) };
}

/// Asks the system to bring bytes of a file into memory, which Windows has no
/// call for.
pub fn read_soon(_: &std::fs::File, _: u64, _: usize) {}

/// Fills `buf` with the bytes of `file` from `offset` on.
pub fn read_exact_at(file: &File, mut buf: &mut [u8], mut offset: u64) -> std::io::Result<()> {
    while !buf.is_empty() {
        match file.seek_read(buf, offset)? {
            0 => return Err(std::io::ErrorKind::UnexpectedEof.into()),
            n => {
                buf = &mut buf[n..];
                offset += n as u64;
            }
        }
    }
    Ok(())
}

/// Fills at least the first `least` bytes of `buf` with those of `file` from
/// `offset` on. It asks for all of `buf`, which may go past the end.
pub fn read_most_at(file: &File, buf: &mut [u8], offset: u64, least: usize) -> std::io::Result<()> {
    let mut have = 0;
    while have < least {
        match file.seek_read(&mut buf[have..], offset + have as u64)? {
            0 => return Err(std::io::ErrorKind::UnexpectedEof.into()),
            n => have += n,
        }
    }
    Ok(())
}

/// `file` as it is. Windows does not count its cache as memory of the program.
pub fn past_the_cache(file: File) -> File {
    file
}

/// Writes `buf` to `file` from `offset` on.
pub fn write_all_at(file: &std::fs::File, mut buf: &[u8], mut offset: u64) -> std::io::Result<()> {
    while !buf.is_empty() {
        let n = file.seek_write(buf, offset)?;
        buf = &buf[n..];
        offset += n as u64;
    }
    Ok(())
}
