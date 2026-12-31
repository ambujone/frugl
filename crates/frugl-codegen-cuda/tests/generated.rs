//! Pins the CUDA kernels of a step whose update kernels merge, of small
//! kernels that run as one, of a norm that runs as one and of scans with a
//! short state, so that a change to the passes that produce them shows up
//! as a change to the text. The golden files start at the first generated
//! kernel, so they leave out the host code before it. Set `FRUGL_BLESS=1`
//! to rewrite them.

#[cfg(target_os = "linux")]
#[path = "graphs/prompt.rs"]
mod prompt;

use frugl_codegen_c::Options;
use frugl_codegen_cuda::emit;
use frugl_ir::text;
use frugl_plan::{Waiting, plan_for, prepare_waiting, update_in_place};
use frugl_sched::{KernelProgram, Layout, Target, schedule_for};
use std::path::Path;

/// The files emitted for the graph `src`.
fn files(name: &str, src: &str) -> Vec<(String, String)> {
    let mut p = schedule_for(&text::parse(src).unwrap(), Target::Cuda).unwrap();
    update_in_place(&mut p);
    emitted(name, &p, &plan_for(&p, Target::Cuda).layout)
}

fn emitted(name: &str, p: &KernelProgram, layout: &Layout) -> Vec<(String, String)> {
    let opts = Options {
        name: name.into(),
        emit_main: false,
        driver_scalars: Vec::new(),
        split: None,
    };
    emit(p, layout, &opts).unwrap().files
}

/// Models that keep the same copies of weights in f16 at the same place have
/// one number for them, so that the next one does not make them again. Copies
/// with another scale of the LoRA update have another number and a model
/// without copies has 0.
#[test]
fn models_with_the_same_copies_of_weights_share_them() {
    let number = |rows: usize, scale: &str, room: u64| {
        let src = format!(
            "param w: q4[64,32] = zeros\nparam a: f32[4,32] = zeros\nparam b: f32[64,4] = zeros\n\
             input x: f32[{rows},32]\n%x = input(x) : f32[{rows},32]\n\
             %w = param(w) : q4[64,32]\n%wf = cast(%w) : f32[64,32]\n\
             %a = param(a) : f32[4,32]\n%b = param(b) : f32[64,4]\n\
             %y = matmul(%x, %wf, tb) : f32[{rows},64]\n%t = matmul(%x, %a, tb) : f32[{rows},4]\n\
             %u = matmul(%t, %b, tb) : f32[{rows},64]\n%c = const({scale}) : f32[{rows},64]\n\
             %s = mul(%u, %c) : f32[{rows},64]\n%z = add(%y, %s) : f32[{rows},64]\noutput z = %z\n"
        );
        let mut p = schedule_for(&text::parse(&src).unwrap(), Target::Cuda).unwrap();
        frugl_sched::unpack(&mut p, room, 64);
        assert_eq!(p.refresh.len(), (room > 0) as usize);
        let files = emitted("rows", &p, &Layout::no_reuse(&p));
        let source = &files.iter().find(|f| f.0 == "rows.cu").unwrap().1;
        let (_, call) = source.split_once("rows_persistent, ").unwrap();
        call.split_once(')').unwrap().0.to_string()
    };
    let all = number(32, "2.0", 1 << 20);
    assert_eq!(number(16, "2.0", 1 << 20), all);
    assert_ne!(number(16, "3.0", 1 << 20), all);
    assert_eq!(number(16, "2.0", 0), "0");
}

/// Checks the `.cu` file emitted for the graph `src`, from the line of its
/// first generated kernel on, against the golden file
/// `tests/golden/<name>.cu`.
fn golden(name: &str, src: &str) {
    let file = format!("{name}.cu");
    let files = files(name, src);
    let source = &files.iter().find(|f| f.0 == file).unwrap().1;
    let first = source.find("FRUGL_CUDA_KERNEL void ").unwrap();
    let got = &source[source[..first].rfind('\n').map_or(0, |i| i + 1)..];
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/golden")
        .join(&file);
    if std::env::var_os("FRUGL_BLESS").is_some() {
        std::fs::write(&path, got).unwrap();
    }
    let want = std::fs::read_to_string(&path).unwrap();
    assert_eq!(got, want, "{file} differs, rerun with FRUGL_BLESS=1");
}

#[test]
fn momentum_source_is_unchanged() {
    golden(
        "momentum",
        include_str!("../../frugl-codegen-metal/tests/graphs/momentum.fgir"),
    );
}

#[test]
fn small_kernels_source_is_unchanged() {
    golden("small", include_str!("graphs/small_kernels.fgir"));
}

#[test]
fn norm_source_is_unchanged() {
    golden("norm", include_str!("graphs/norm.fgir"));
}

#[test]
fn short_state_source_is_unchanged() {
    golden("short_state", include_str!("graphs/short_state.fgir"));
}

/// A step that reads two layers of a frozen weight in host memory and trains
/// another param.
fn waiting() -> (KernelProgram, Layout) {
    waiting_with(&[])
}

/// The same with the weight on the disk.
fn on_disk() -> (KernelProgram, Layout) {
    waiting_with(&["w"])
}

fn waiting_with(disk: &[&str]) -> (KernelProgram, Layout) {
    let src = "param w: bf16[2,64,64] = zeros\nparam t: f32[64] = zeros\ninput x: f32[32,64]\n\
               %w = param(w) : bf16[2,64,64]\n%t = param(t) : f32[64]\n%x = input(x) : f32[32,64]\n\
               %a = slice(%w, start=[0,0,0], end=[1,64,64]) : bf16[1,64,64]\n\
               %a0 = reshape(%a) : bf16[64,64]\n%a1 = cast(%a0) : f32[64,64]\n\
               %b = slice(%w, start=[1,0,0], end=[2,64,64]) : bf16[1,64,64]\n\
               %b0 = reshape(%b) : bf16[64,64]\n%b1 = cast(%b0) : f32[64,64]\n\
               %y = matmul(%x, %a1) : f32[32,64]\n%z = matmul(%y, %a1) : f32[32,64]\n\
               %u = matmul(%z, %b1) : f32[32,64]\n%v = matmul(%u, %b1) : f32[32,64]\n\
               %s = add(%t, %t) : f32[64]\n\
               output v = %v\nupdate t = %s\n";
    let g = text::parse(src).unwrap();
    let names = |of: &[&str]| of.iter().map(|n| n.to_string()).collect();
    let waiting = Waiting {
        names: names(&["w", "t"]),
        disk: names(disk),
        kept: 0,
    };
    let (p, _, plan) = prepare_waiting(&g, Target::Cuda, &waiting, 0).unwrap();
    (p, plan.layout)
}

/// A step that picks matrices of a table in host memory, of which the GPU
/// caches some.
#[cfg(target_os = "linux")]
fn caching() -> (KernelProgram, Layout) {
    let src = "param w: q4[8,32,64] = zeros\ninput i: i32[3]\ninput x: f32[3,1,64]\n\
               %w = param(w) : q4[8,32,64]\n%c = cast(%w) : f32[8,32,64]\n\
               %i = input(i) : i32[3]\n%x = input(x) : f32[3,1,64]\n\
               %g = gather(%c, %i, axis=0) : f32[3,32,64]\n\
               %y = matmul(%x, %g, tb) : f32[3,1,32]\noutput y = %y\n";
    let (mut p, ..) = frugl_plan::prepare(&text::parse(src).unwrap(), Target::Cuda).unwrap();
    let plan = frugl_plan::cache_tables(&mut p, Target::Cuda, &["w".into()], 4).unwrap();
    (p, plan.layout)
}

/// `cc` compiles the host code without a file of the CUDA toolkit, and the
/// functions that `frugl train` looks up have their names in C. Without
/// a C++ compiler the test passes with a note, unless
/// `FRUGL_REQUIRE_TOOLS=1` is set.
#[cfg(target_os = "linux")]
#[test]
fn host_code_compiles_without_the_cuda_toolkit() {
    let dir = std::env::temp_dir().join(format!("frugl-cuda-host-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("empty.cc"), "").unwrap();
    let cxx = std::process::Command::new(frugl_codegen_c::CC)
        .current_dir(&dir)
        .args(["-x", "c++", "-fsyntax-only", "empty.cc"])
        .output();
    if !cxx.is_ok_and(|o| o.status.success()) {
        std::fs::remove_dir_all(&dir).unwrap();
        let required = std::env::var_os("FRUGL_REQUIRE_TOOLS").is_some_and(|v| v == "1");
        assert!(
            !required,
            "`{}` compiles no C++ and FRUGL_REQUIRE_TOOLS=1 requires it",
            frugl_codegen_c::CC
        );
        return eprintln!("skipped: `{}` compiles no C++", frugl_codegen_c::CC);
    }
    let small = files("small", include_str!("graphs/small_kernels.fgir"));
    let (p, layout) = waiting();
    let prompt = text::parse(&prompt::attention(64, 2, 256, 256, 0)).unwrap();
    let (attention, _, plan) =
        prepare_waiting(&prompt, Target::Cuda, &Waiting::default(), 0).unwrap();
    let prompt = emitted("prompt", &attention, &plan.layout);
    let masked = text::parse(&prompt::masked(128, 24, 16)).unwrap();
    let (masked, _, plan) = frugl_plan::prepare(&masked, Target::CudaF16 { least: 0 }).unwrap();
    let masked = emitted("masked", &masked, &plan.layout);
    // Only the step with weights in host memory has code about them.
    let headers = |files: &[(String, String)]| -> String {
        let headers = files.iter().filter(|f| f.0.ends_with(".h"));
        headers.map(|f| &*f.1).collect()
    };
    let small_headers = headers(&small);
    for word in [
        "frugl_cuda_pin",
        "frugl_cuda_cache",
        "host memory:",
        "Always:",
    ] {
        assert!(!small_headers.contains(word), "{word}");
    }
    let waiting_headers = headers(&emitted("host", &p, &layout));
    assert!(waiting_headers.contains("frugl_cuda_pin("));
    assert!(!waiting_headers.contains("frugl_cuda_cache"));
    assert!(!waiting_headers.contains("frugl_cuda_read("));
    let mut errors = String::new();
    let host = emitted("host", &p, &layout);
    let (p, layout) = caching();
    let cache = emitted("cache", &p, &layout);
    assert!(headers(&cache).contains("frugl_cuda_cache"));
    let (p, layout) = on_disk();
    let disk = emitted("disk", &p, &layout);
    assert!(headers(&disk).contains("frugl_cuda_read("));
    let all = [
        ("small", small),
        ("host", host),
        ("prompt", prompt),
        ("masked", masked),
        ("cache", cache),
        ("disk", disk),
    ];
    for (name, files) in all {
        for (file, text) in files {
            std::fs::write(dir.join(file), text).unwrap();
        }
        let out = std::process::Command::new(frugl_codegen_c::CC)
            .current_dir(&dir)
            .args(frugl_codegen_cuda::host_half(name).split(' '))
            .output()
            .unwrap();
        if !out.status.success() {
            errors += &String::from_utf8_lossy(&out.stderr);
            continue;
        }
        let object = std::fs::read(dir.join(format!("{name}.cu.o"))).unwrap();
        let waits: &[&str] = match name {
            "host" | "disk" => &["read", "forget", "take"],
            _ => &[],
        };
        let always = [
            "arena_bytes",
            "create_uninit",
            "step_v",
            "error",
            "persistent_data",
            "persistent_read",
            "move",
            "output",
            "reserve",
            "release",
            "device",
        ];
        for f in always.iter().chain(waits) {
            let symbol = format!("\0{name}_{f}\0");
            if !object.windows(symbol.len()).any(|w| w == symbol.as_bytes()) {
                errors += &format!("{name}_{f} has no C name\n");
            }
        }
    }
    std::fs::remove_dir_all(&dir).unwrap();
    assert!(errors.is_empty(), "{errors}");
}

/// A frozen weight of two layers waits in host memory. One copy brings each
/// layer to the GPU for the two matmuls that read it, and the first of them
/// waits for it. The second copy starts before the matmuls of the first layer.
/// The GPU holds no more than the memory in front of the weight. The param
/// that the step trains stays there.
#[test]
fn weights_in_host_memory_come_one_layer_at_a_time() {
    let want = [
        "start", "start", "arrive", "gemm", "gemm", "arrive", "gemm", "gemm",
    ];
    let (p, layout) = waiting();
    let host: Vec<&str> = p.host.iter().map(|&b| &*p.buffer(b).name).collect();
    assert_eq!(host, ["w"]);
    let layer = 2 * 64 * 64;
    assert_eq!(layout.host_bytes, 2 * layer);
    let files = emitted("host", &p, &layout);
    let source = &files.iter().find(|f| f.0.ends_with(".cu")).unwrap().1;
    let on_gpu = frugl_codegen_c::arena_bytes(&p, &layout) - 2 * layer;
    assert!(source.contains(&format!("frugl_cuda_begin(H_, {on_gpu}, ")));
    assert!(source.contains(&format!("    if (bytes > {on_gpu})\n")));
    let step = &source[source.find("frugl_cuda_begin(H_, ").unwrap()..];
    let calls: Vec<&str> = (step.lines().map(str::trim))
        .filter_map(|l| match l {
            l if l.starts_with("frugl_cuda_start(") => Some("start"),
            l if l.starts_with("frugl_cuda_arrive(") => Some("arrive"),
            l if l.contains("frugl_cuda_gemm") => Some("gemm"),
            _ => None,
        })
        .collect();
    assert_eq!(calls, want, "{step}");
    for at in [on_gpu, on_gpu + layer] {
        let copy = format!("H_ + {at}, {layer});");
        assert_eq!(step.matches(&copy).count(), 1, "{step}");
    }
}

/// A frozen weight on the disk: the step reads each layer into a buffer and
/// locks nothing of the weight in memory.
#[test]
fn weights_on_the_disk_come_through_buffers() {
    let (p, layout) = on_disk();
    let layer = 2 * 64 * 64;
    let files = emitted("disk", &p, &layout);
    let source = &files.iter().find(|f| f.0.ends_with(".cu")).unwrap().1;
    let at = frugl_codegen_c::arena_bytes(&p, &layout) - 2 * layer;
    assert!(!source.contains("frugl_cuda_pin(m_"), "{source}");
    assert!(source.contains(&format!("frugl_cuda_unmap(H_ + {at}, {});", 2 * layer)));
    for from in [at, at + layer] {
        let read = format!("H_ + {from}, {layer}, H_ + {from}, 0, {layer});");
        assert_eq!(source.matches(&read).count(), 1, "{source}");
    }
    assert!(!source.contains("frugl_cuda_start(m_"), "{source}");
}

/// NVRTC gets the options that nvcc compiles kernels with, so a model trains
/// to the same numbers with either.
#[test]
fn nvrtc_compiles_kernels_as_nvcc_does() {
    let nvcc = &frugl_codegen_cuda::halves("step")[0];
    let options = nvcc.split(' ').filter(|o| o.starts_with('-'));
    let options: Vec<&str> = options.filter(|o| !["-fatbin", "-o"].contains(o)).collect();
    assert_eq!(options, frugl_codegen_cuda::NVRTC_FLAGS);
}

/// Every kernel that `frugl_cuda.h` starts is in the part of it that NVRTC
/// compiles. One in a part for the host is in the code of nvcc alone, and a
/// step that NVRTC compiled ends with "named symbol not found".
#[test]
fn nvrtc_gets_every_kernel_that_the_header_starts() {
    let files = files("small", include_str!("graphs/small_kernels.fgir"));
    let header = &files.iter().find(|f| f.0 == "frugl_cuda.h").unwrap().1;
    let name = |s: &str| -> String {
        let end = |c: char| !c.is_alphanumeric() && c != '_';
        s.split(end).next().unwrap().into()
    };
    let (mut compiled, mut started) = (Vec::new(), Vec::new());
    // For each open #if, whether it leaves out its lines for NVRTC.
    let mut left_out = Vec::new();
    for line in header.lines() {
        if line.starts_with("#if") {
            left_out.push(line == "#if !defined(FRUGL_KERNELS_ONLY)");
        } else if line.starts_with("#endif") {
            left_out.pop().unwrap();
        } else if let Some(k) = line.strip_prefix("FRUGL_CUDA_KERNEL void ") {
            if !left_out.contains(&true) {
                compiled.push(name(k));
            }
        } else if let Some((_, args)) = line.split_once("FRUGL_LAUNCH") {
            // The definitions of the two macros name no kernel.
            started.extend(
                args.split(", ")
                    .find(|a| a.starts_with("frugl_cuda_"))
                    .map(name),
            );
        }
    }
    assert!(left_out.is_empty());
    assert!(started.len() > 5, "{started:?}");
    started.retain(|k| !compiled.contains(k));
    assert!(started.is_empty(), "NVRTC does not get {started:?}");
}

/// The cuBLAS handle of a library is freed with its last arena. `frugl serve`
/// opens a library for each picture, and each handle holds memory of the GPU.
#[test]
fn the_last_arena_frees_the_cublas_handle() {
    let files = files("small", include_str!("graphs/small_kernels.fgir"));
    let header = &files.iter().find(|f| f.0 == "frugl_cuda.h").unwrap().1;
    let (_, release) = header.split_once("void frugl_cuda_release(").unwrap();
    let (release, _) = release.split_once("\n}\n").unwrap();
    assert!(
        release.contains("cublasDestroy(frugl_cublas);"),
        "{release}"
    );
}

/// A kernel with more threads in a block than others tells the compiler, which
/// could else give each thread more registers than the GPU has for them.
#[test]
fn a_kernel_with_long_blocks_says_so() {
    let src = "input a: f32[2,4,4096]\n\
               input b: f32[2,4096,64]\n\
               %a = input(a) : f32[2,4,4096]\n\
               %b = input(b) : f32[2,4096,64]\n\
               %c = matmul(%a, %b) : f32[2,4,64]\n\
               output c = %c\n";
    let files = files("long", src);
    let source = &files.iter().find(|f| f.0 == "long.cu").unwrap().1;
    let (_, launch) = source.split_once("FRUGL_RUN(").unwrap();
    let mut launch = launch.split(", ");
    let (name, block) = (launch.next().unwrap(), launch.nth(1).unwrap());
    assert_eq!(block, "1024", "{source}");
    let long = format!("FRUGL_CUDA_KERNEL void FRUGL_CUDA_LONG {name}(");
    assert!(source.contains(&long), "{source}");
    let names: Vec<&str> = frugl_codegen_cuda::kernels(source).map(|k| k.0).collect();
    assert_eq!(names, [name]);
}

/// A step on several GPUs that sends the sum of `t` makes its exchange in
/// the GPU's part of the arena, without the weight in host memory.
#[test]
fn the_exchange_holds_no_weight_in_host_memory() {
    let (p, layout) = waiting();
    let opts = Options {
        name: "host".into(),
        emit_main: false,
        driver_scalars: Vec::new(),
        split: None,
    };
    let t = (p.persistent.iter())
        .position(|&b| p.buffer(b).name == "t")
        .unwrap();
    let files = frugl_codegen_cuda::emit_sending(&p, &layout, &opts, Default::default(), &[t]);
    let files = files.unwrap().files;
    let source = &files.iter().find(|f| f.0.ends_with(".cu")).unwrap().1;
    let on_gpu = frugl_codegen_c::arena_bytes(&p, &layout) - layout.host_bytes;
    let exchange = format!("frugl_cuda_exchange_new((uint8_t *)arena, {on_gpu}, ");
    assert!(source.contains(&exchange), "{source}");
}
