//! What compiled steps and mapped token files need from the operating
//! system: memory mappings and shared libraries. Each system has a file with the same functions.

#[cfg_attr(windows, path = "sys/windows.rs")]
#[cfg_attr(not(windows), path = "sys/posix.rs")]
mod os;

pub(crate) use os::*;
pub use os::{free_bytes, steady_heap, trim_heap};
