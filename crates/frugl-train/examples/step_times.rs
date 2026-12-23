//! Times the Metal training step of a `.frugl` program and each kind of
//! kernel in it, on a Mac. It reads no weights and no data.
//!
//!     cargo run --release -p frugl-train --example step_times -- \
//!         tune.frugl [--mps]
//!
//! It builds the step as `frugl train --backend metal` does, with random
//! params and tokens, and runs it. Then it runs the kernels that do the same
//! work, such as one matmul of every layer, alone and one after another.
//! Each row of the table is the fastest of 3 such runs. Kernels that overlap
//! in the step do not overlap there, so the rows can add up to more than the
//! step. With `--mps` Metal Performance Shaders run the f32 matmuls, to
//! compare them with frugl's own.

use frugl_codegen_c::{Options, new_temp_dir};
use frugl_codegen_metal::{COMPILE_FLAGS, GemmKernel, LINK_FLAGS, describe, emit_with};
use frugl_ir::DType;
use frugl_sched::Target;
use frugl_train::{Trainer, Weights};
use std::process::{Command, ExitCode};

/// The driver. It includes the generated host to reach its tables. `KINDS`,
/// `kind` and `names` are the kinds of kernels, `CLASSES` bounds the tokens.
const MAIN: &str = r#"
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double now_ms(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec * 1e3 + t.tv_nsec * 1e-6;
}

static int by_value(const void *a, const void *b)
{
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

/* Milliseconds that the kernels of kind `which` take one after another. */
static double alone(uint8_t *arena, int which, int *count)
{
    static frugl_mtl_kernel some[sizeof kind / sizeof kind[0]];
    frugl_mtl_program p = program_;
    int i, n = 0;
    for (i = 0; i < program_.nkernels; i++)
        if (kind[i] == which) {
            some[n] = program_.kernels[i];
            some[n++].wait = 1;
        }
    p.kernels = some;
    p.nkernels = *count = n;
    @autoreleasepool {
        id<MTLBuffer> buf = frugl_mtl_buffer(&mtl_, arena, STEP_ARENA_BYTES);
        size_t base = (uintptr_t)arena - (uintptr_t)buf.contents;
        NSMutableArray *sent = [NSMutableArray array];
        double t0 = now_ms();
        id<MTLCommandBuffer> cb = [mtl_.queue commandBuffer];
        cb = frugl_mtl_encode(&mtl_, &p, cb, buf, base, 0, n, sent);
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted)
            exit(frugl_mtl_fail("a Metal command buffer failed", cb.error));
        return now_ms() - t0;
    }
}

int main(void)
{
    const void *inputs[STEP_NUM_INPUTS + 1] = {0};
    float scalars[STEP_NUM_SCALARS + 1];
    double ms[10], sum = 0.0;
    uint8_t *arena = NULL;
    step_model *m;
    uint64_t rng = 1;
    int i, s;
    size_t j;
    if (posix_memalign((void **)&arena, (size_t)getpagesize(), STEP_ARENA_BYTES))
        return 1;
    memset(arena, 0, STEP_ARENA_BYTES);
    m = step_create_uninit(arena);
    /* Bits that are small numbers in f32, in bf16 and as the codes and scales
       of q4, in far less time than step_create draws params. */
    for (i = 0; i < STEP_NUM_PERSISTENT; i++) {
        uint16_t *v = step_persistent_data(m, i);
        for (j = 0; j < step_persistent[i].bytes / 2; j++) {
            rng = rng * 6364136223846793005u + 1442695040888963407u;
            v[j] = (uint16_t)(0x3C00 | ((rng >> 33) & 0x81FF));
        }
    }
    for (i = 0; i < STEP_NUM_INPUTS; i++) {
        int32_t *v = malloc(step_inputs[i].bytes);
        for (j = 0; j < step_inputs[i].elems; j++) {
            rng = rng * 6364136223846793005u + 1442695040888963407u;
            v[j] = (int32_t)((rng >> 33) % CLASSES);
        }
        inputs[i] = v;
    }
    /* A small learning rate. As the step count it is as good as any. */
    for (i = 0; i < STEP_NUM_SCALARS; i++)
        scalars[i] = 1e-3f;
    for (s = -3; s < 10; s++) {
        double t0 = now_ms();
        step_step_v(m, inputs, scalars);
        if (step_error(m) != FRUGL_OK) {
            fprintf(stderr, "the step failed with error %d\n", step_error(m));
            return 1;
        }
        if (s >= 0)
            ms[s] = now_ms() - t0;
    }
    qsort(ms, 10, sizeof ms[0], by_value);
    printf("step: median %.1f ms, fastest %.1f ms, slowest %.1f ms, arena %.0f MiB\n",
           (ms[4] + ms[5]) / 2, ms[0], ms[9], STEP_ARENA_BYTES / 1048576.0);
    printf("%9s %8s  kernels alone\n", "ms", "count");
    for (i = 0; i < KINDS; i++) {
        int n = 0;
        double best = alone(arena, i, &n);
        for (s = 1; s < 3; s++) {
            double t = alone(arena, i, &n);
            best = t < best ? t : best;
        }
        sum += best;
        printf("%9.2f %8d  %.160s\n", best, n, names[i]);
    }
    printf("%9.2f %8d  all\n", sum, program_.nkernels);
    return 0;
}
"#;

fn run(args: &[String]) -> Result<(), String> {
    let (file, gemm) = match args {
        [file] => (file, GemmKernel::Tiled),
        [file, mps] if mps == "--mps" => (file, GemmKernel::Mps),
        _ => return Err("usage: step_times FILE.frugl [--mps]".into()),
    };
    let src = std::fs::read_to_string(file).map_err(|e| format!("{file}: {e}"))?;
    let module = frugl_front::compile(&src).map_err(|e| format!("{file}: {e:?}"))?;
    let mut t = Trainer::for_plan(&module, Weights::of(&module))?;
    t.fit_for(None, Target::Gpu).map_err(|e| e.to_string())?;
    let (p, _, plan) = frugl_plan::prepare(&t.step, Target::Gpu).map_err(|e| e.to_string())?;
    if p.inputs.iter().any(|&b| p.buffer(b).dtype != DType::I32) {
        return Err("the step has an input that is not i32 tokens".into());
    }

    let of_kernel = describe(&p, &plan.layout, gemm);
    let mut names = of_kernel.clone();
    names.sort();
    names.dedup();
    let kind = |k| names.binary_search(k).unwrap().to_string();
    let kinds: Vec<String> = of_kernel.iter().map(kind).collect();
    let quoted: Vec<String> = names.iter().map(|n| format!("{n:?}")).collect();
    let main = format!(
        "#include \"step_metal.m\"\n#define CLASSES {}\n#define KINDS {}\nstatic const int kind[] = {{{}}};\nstatic const char *const names[] = {{\n{}}};\n{MAIN}",
        t.classes(),
        names.len(),
        kinds.join(", "),
        quoted.join(",\n"),
    );
    let opts = Options {
        name: "step".into(),
        emit_main: false,
        driver_scalars: Vec::new(),
        split: None,
    };
    let src = emit_with(&p, &plan.layout, &opts, gemm).map_err(|e| e.0)?;
    let mut files = src.files;
    files.push(("main.m".into(), main));

    let dir = new_temp_dir("step-times").map_err(|(dir, e)| format!("{}: {e}", dir.display()))?;
    for (name, text) in &files {
        std::fs::write(dir.join(name), text).map_err(|e| format!("{name}: {e}"))?;
    }
    let cc = Command::new("cc")
        .current_dir(&dir)
        .args(["-O2", "-ffp-contract=off", "step.c", "main.m", "-o", "step"])
        .args(["-lm", "-pthread", "-framework", "Accelerate"])
        .args(COMPILE_FLAGS)
        .args(LINK_FLAGS)
        .status()
        .map_err(|e| format!("cannot run cc: {e}"))?;
    if !cc.success() {
        return Err(format!("cc failed in {}", dir.display()));
    }
    println!("{file}, {gemm:?} GEMM");
    let ran = Command::new(dir.join("step"))
        .status()
        .map_err(|e| format!("cannot run the step: {e}"))?;
    let _ = std::fs::remove_dir_all(&dir);
    if !ran.success() {
        return Err("the step failed".into());
    }
    Ok(())
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match run(&args) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("step_times: {e}");
            ExitCode::FAILURE
        }
    }
}
