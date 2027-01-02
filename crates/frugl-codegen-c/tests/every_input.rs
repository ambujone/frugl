//! What one f32 decides, checked for every f32: the conversions and the math
//! functions of `frugl_rt.h` give the bits of the interpreter. It takes some
//! minutes on 4 cores:
//!
//! ```text
//! cargo test --release -p frugl-codegen-c --test every_input -- --ignored
//! ```
#![cfg(unix)]

use frugl_codegen_c::{CC, LOOP_FLAGS, RUNTIME};
use frugl_interp::{Float, dequantize, quantize, round_to, tanh_f32};
use frugl_ir::{DType, QBLOCK};
use std::ffi::{CString, c_char, c_int, c_void};
use std::process::Command;
use std::sync::atomic::{AtomicU32, Ordering};

unsafe extern "C" {
    fn dlopen(path: *const c_char, mode: c_int) -> *mut c_void;
    fn dlsym(lib: *mut c_void, name: *const c_char) -> *mut c_void;
}

/// Inputs that one call checks.
const RUN: usize = 1 << 16;

/// Each function of an f32 with what the interpreter gives. The C writes the
/// results as f32: a number that is stored is loaded again.
type Same = (&'static str, &'static str, fn(f32) -> f32);
const SAME: [Same; 10] = [
    ("bf16", "frugl_bf16_load(frugl_bf16_store(x))", |x| {
        round_to(DType::BF16, x)
    }),
    ("f16", "frugl_f16_load(frugl_f16_store(x))", |x| {
        round_to(DType::F16, x)
    }),
    ("i8", "(float)frugl_i8_store(x)", |x| round_to(DType::I8, x)),
    ("i32", "(float)frugl_f2i(x)", |x| round_to(DType::I32, x)),
    ("exp", "frugl_expf(x)", <f32 as Float>::exp),
    ("tanh", "frugl_tanhf(x)", tanh_f32),
    ("log", "frugl_logf(x)", <f32 as Float>::ln),
    ("sin", "frugl_sinf(x)", <f32 as Float>::sin),
    ("cos", "frugl_cosf(x)", <f32 as Float>::cos),
    ("root", "frugl_powf(x, 0.3f)", |x| Float::powf(x, 0.3)),
];

type Fill = unsafe extern "C" fn(u32, *mut f32);

/// The functions of [`SAME`] in C, over the f32 whose bits go up from the
/// first argument.
fn compiled() -> Vec<Fill> {
    let mut src = String::new();
    for (name, c, _) in SAME {
        src += &format!(
            "void same_{name}(uint32_t from, float *restrict y) {{\n\
             for (uint32_t i = 0; i < {RUN}u; i++) {{\n\
             float x = frugl_float(from + i);\ny[i] = {c};\n}}\n}}\n"
        );
    }
    let lib = library("f32", &src);
    // SAFETY: each function has the type `Fill`.
    let find = |(name, ..): &Same| unsafe {
        std::mem::transmute::<*mut c_void, Fill>(function(lib, &format!("same_{name}")))
    };
    SAME.iter().map(find).collect()
}

/// `src` after the runtime, compiled and open.
fn library(name: &str, src: &str) -> *mut c_void {
    let src = format!("{RUNTIME}\n{src}");
    let dir = std::env::temp_dir().join(format!("frugl-every-{name}-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let (file, lib) = (dir.join("same.c"), dir.join("same.so"));
    std::fs::write(&file, src).unwrap();
    let out = Command::new(CC)
        .args(["-std=c99", "-O3", "-w", "-fPIC", "-shared"])
        .arg("-ffp-contract=off")
        .args(LOOP_FLAGS)
        .arg("-DFRUGL_GEMM_PORTABLE")
        .arg(&file)
        .arg("-o")
        .arg(&lib)
        .args(["-lm", "-pthread"])
        .output()
        .expect("cc runs");
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let path = CString::new(lib.to_str().unwrap()).unwrap();
    // SAFETY: the library was just compiled and stays open. 2 is RTLD_NOW.
    let handle = unsafe { dlopen(path.as_ptr(), 2) };
    assert!(!handle.is_null());
    std::fs::remove_dir_all(&dir).unwrap();
    handle
}

/// The function `name` of an open library.
fn function(lib: *mut c_void, name: &str) -> *mut c_void {
    let c = CString::new(name).unwrap();
    // SAFETY: the library stays open.
    let f = unsafe { dlsym(lib, c.as_ptr()) };
    assert!(!f.is_null(), "{name}");
    f
}

/// The value of a q8, q4 or fp4 weight is decided by its code and its scale.
#[test]
fn every_code_and_scale_has_the_interpreters_bits() {
    type Load = unsafe extern "C" fn(*const u8, *mut f32);
    // The 256 bytes are every q8 code and every pair of q4 or fp4 codes.
    let src = "void q8(const uint8_t *p, float *y) {
for (int i = 0; i < 256; i++) y[i] = frugl_q8_load(p, 256, i);\n}
void q4(const uint8_t *p, float *y) {
for (int i = 0; i < 512; i++) y[i] = frugl_q4_load(p, 256, i);\n}
void ternary(const uint8_t *p, float *y) {
for (int i = 0; i < 1024; i++) y[i] = frugl_ternary_load(p, 256, i);\n}
void fp4(const uint8_t *p, float *y) {
for (int i = 0; i < 512; i++) y[i] = frugl_fp4_load(p, 256, i);\n}\n";
    let lib = library("code", src);
    let types = [
        (DType::Q8, "q8", 256),
        (DType::Q4, "q4", 512),
        (DType::Ternary, "ternary", 1024),
        (DType::Fp4, "fp4", 512),
    ];
    for (dtype, name, n) in types {
        // SAFETY: the function has this type.
        let c = unsafe { std::mem::transmute::<*mut c_void, Load>(function(lib, name)) };
        let mut y = vec![0f32; n];
        for scale in 0..=u16::MAX {
            let mut bytes: Vec<u8> = (0..=255).collect();
            for _ in 0..n / dtype.block() {
                bytes.extend(scale.to_ne_bytes());
            }
            // SAFETY: `bytes` holds `n` weights and `y` has room for them.
            unsafe { c(bytes.as_ptr(), y.as_mut_ptr()) };
            for (i, (y, want)) in y.iter().zip(dequantize(dtype, &bytes, n)).enumerate() {
                let same = y.to_bits() == want.to_bits() || y.is_nan() && want.is_nan();
                assert!(
                    same,
                    "{name} {i} times {scale:#x} is {y:e} in C and {want:e} here"
                );
            }
        }
    }
}

/// The runtime quantizes blocks to fp4 as the interpreter does: for every
/// largest value that bf16 holds, with the numbers next to it and with others
/// of any size, NaN and infinities.
#[test]
fn quantizing_to_fp4_has_the_interpreters_bits() {
    type Store = unsafe extern "C" fn(*const f32, *mut u8);
    let src = "void store(const float *x, uint8_t *p) { frugl_fp4_store(x, p, 16, 0); }\n";
    let lib = library("store", src);
    // SAFETY: the function has this type.
    let store = unsafe { std::mem::transmute::<*mut c_void, Store>(function(lib, "store")) };
    let mut seed = 1u32;
    for top in 0..=u16::MAX {
        for near in [0u32.wrapping_sub(1), 0, 1] {
            let top = f32::from_bits((u32::from(top) << 16).wrapping_add(near));
            let x: [f32; QBLOCK] = std::array::from_fn(|i| {
                seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                match i {
                    9 => top,
                    // Often a number of any size, else one below the largest.
                    20 if seed >> 30 == 0 => f32::from_bits(seed.rotate_left(9)),
                    _ => top * ((seed >> 8) as f32 / 8_388_608.0 - 1.0),
                }
            });
            let mut bytes = [0u8; 18];
            // SAFETY: a block has 32 values and 18 bytes.
            unsafe { store(x.as_ptr(), bytes.as_mut_ptr()) };
            assert_eq!(bytes[..], quantize(DType::Fp4, &x), "{x:?}");
        }
    }
}

#[test]
#[ignore = "checks all 2^32 inputs"]
fn every_f32_has_the_interpreters_bits() {
    let c = compiled();
    let next = AtomicU32::new(0);
    let runs = (1u64 << 32) / RUN as u64;
    let work = || {
        let mut y = vec![0f32; RUN];
        loop {
            let run = next.fetch_add(1, Ordering::Relaxed);
            if run as u64 >= runs {
                return;
            }
            let from = run * RUN as u32;
            for ((name, _, rust), c) in SAME.iter().zip(&c) {
                // SAFETY: `y` has room for the `RUN` results.
                unsafe { c(from, y.as_mut_ptr()) };
                for (i, y) in y.iter().enumerate() {
                    let x = f32::from_bits(from + i as u32);
                    let want = rust(x);
                    let same = y.to_bits() == want.to_bits() || y.is_nan() && want.is_nan();
                    assert!(same, "{name}({x:e}) is {y:e} in C and {want:e} here");
                }
            }
        }
    };
    std::thread::scope(|s| {
        for _ in 0..std::thread::available_parallelism().map_or(4, |n| n.get()) {
            s.spawn(work);
        }
    });
}
