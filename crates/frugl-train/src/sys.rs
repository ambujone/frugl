//! What the compiled steps need from the operating system: memory mappings
//! and shared libraries.

#[path = "sys/posix.rs"]
mod os;

pub(crate) use os::*;
