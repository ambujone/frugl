//! What the page of a score says of the computer.

use std::process::Command;

/// The most bytes of memory that this process has held so far, which does not
/// count that of a graphics card. `None` where the system does not say.
pub fn peak_memory() -> Option<u64> {
    #[cfg(target_os = "linux")]
    {
        let status = std::fs::read_to_string("/proc/self/status").ok()?;
        let line = status.lines().find_map(|l| l.strip_prefix("VmHWM:"))?;
        let kib: u64 = line.trim().strip_suffix("kB")?.trim().parse().ok()?;
        Some(kib * 1024)
    }
    #[cfg(target_os = "macos")]
    {
        unsafe extern "C" {
            fn getrusage(who: std::ffi::c_int, usage: *mut [i64; 18]) -> std::ffi::c_int;
        }
        // Two times of two words, the most memory and 13 more counts.
        let mut usage = [0; 18];
        // SAFETY: 0 asks for this process and `usage` has the size of the
        // `struct rusage` that the call fills.
        let done = unsafe { getrusage(0, &mut usage) } == 0;
        done.then_some(usage[4] as u64)
    }
    #[cfg(not(any(target_os = "linux", target_os = "macos")))]
    None
}

/// The name of the processor, if the system says it.
pub fn processor() -> Option<String> {
    let name = match cfg!(target_os = "macos") {
        true => {
            let mut c = Command::new("sysctl");
            let out = c.args(["-n", "machdep.cpu.brand_string"]).output().ok()?;
            String::from_utf8(out.stdout).ok()?
        }
        false => {
            let text = std::fs::read_to_string("/proc/cpuinfo").ok()?;
            let line = text.lines().find(|l| l.starts_with("model name"))?;
            line.split_once(':')?.1.to_string()
        }
    };
    Some(name.trim().to_string()).filter(|n| !n.is_empty())
}
