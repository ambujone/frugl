//! Times each kernel of the training step of a `.frugl` program on an
//! NVIDIA GPU and prints a table of the kernels that take the most time.
//!
//!     cargo run --release -p frugl-codegen-cuda --example cuda_times -- \
//!         lora.frugl --weights q4 --top 40
//!
//! Options:
//!
//!     --weights W    how to store frozen params: f16, bf16, q8, q4 or f32
//!                    (default f16)
//!     --budget MIB   plan the step for this much GPU memory, as the budget
//!                    of `frugl train` does: what its GEMMs take outside
//!                    the arena is part of it
//!     --steps N      steps to time (default 10)
//!     --top N        rows of the table to print (default 40)
//!     --tokens N     give the step random tokens below N (default: all 0)
//!     --emulate      build the step as C and run it on the CPU
//!
//! The step is the one that `frugl train` runs. It needs no weights and no
//! tokens. The narrow params get random values and the others are 0. In a
//! mixture of experts that and `--tokens` with the size of the vocabulary
//! spread the tokens over the experts. With all of them on the same few
//! experts a step takes less time than a real one. Inputs of floats
//! are 1, since a loss divides by the sum of `batch.mask`. The times of the
//! kernels come from CUDA events between them, in steps after those whose
//! whole time is measured without any. Rows are sums over one step.

use frugl_codegen_c::{CSource, Options};
use frugl_codegen_cuda::{EMULATE_FLAGS, Widen, emit_with};
use frugl_plan::Fit;
use frugl_sched::Target;
use frugl_train::{Trainer, Weights};
use std::collections::BTreeMap;
use std::fmt::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode};

struct Args {
    program: PathBuf,
    weights: Weights,
    budget: Option<u64>,
    steps: usize,
    top: usize,
    tokens: usize,
    emulate: bool,
}

fn parse_args() -> Result<Args, String> {
    let mut a = Args {
        program: PathBuf::new(),
        weights: Weights::F16,
        budget: None,
        steps: 10,
        top: 40,
        tokens: 1,
        emulate: false,
    };
    let mut rest = std::env::args().skip(1);
    let mut program = None;
    while let Some(arg) = rest.next() {
        let mut value = || rest.next().ok_or(format!("{arg} needs a value"));
        let number = |v: String| v.parse::<usize>().map_err(|_| format!("bad number `{v}`"));
        match arg.as_str() {
            "--weights" => {
                a.weights = match value()?.as_str() {
                    "f32" => Weights::F32,
                    "f16" => Weights::F16,
                    "bf16" => Weights::Bf16,
                    "q8" => Weights::Q8,
                    "q4" => Weights::Q4,
                    w => return Err(format!("no weights `{w}`: write f16, bf16, q8, q4 or f32")),
                }
            }
            "--budget" => a.budget = Some((number(value()?)? as u64) << 20),
            "--steps" => a.steps = number(value()?)?.max(1),
            "--top" => a.top = number(value()?)?,
            "--tokens" => a.tokens = number(value()?)?.max(1),
            "--emulate" => a.emulate = true,
            _ if arg.starts_with('-') => return Err(format!("unknown option {arg}")),
            _ => program = Some(PathBuf::from(arg)),
        }
    }
    a.program = program.ok_or("usage: cuda_times PROGRAM.frugl [options]")?;
    Ok(a)
}

/// Declares `mark(i)`, which notes the time at which the GPU gets to it.
const MARKS: &str = r#"#include "frugl_cuda.h"
#include <time.h>
static int marking;
#if defined(FRUGL_CUDA_EMULATE)
static clock_t marks[N_MARKS];
static void mark(int i) { if (marking) marks[i] = clock(); }
static float between(int i) { return (float)(marks[i + 1] - marks[i]) * 1e3f / CLOCKS_PER_SEC; }
static void finish(void) {}
#else
static cudaEvent_t marks[N_MARKS];
static void mark(int i)
{
    if (marking && !marks[i])
        cudaEventCreate(&marks[i]);
    if (marking)
        cudaEventRecord(marks[i], 0);
}
static float between(int i)
{
    float ms = 0;
    cudaEventElapsedTime(&ms, marks[i], marks[i + 1]);
    return ms;
}
static void finish(void) { cudaDeviceSynchronize(); }
/* The MiB of GPU memory in use by all programs. The first call starts
   CUDA, which takes about 100 MiB itself. */
static size_t in_use(void)
{
    size_t free_bytes = 0, all = 0;
    cudaMemGetInfo(&free_bytes, &all);
    return (all - free_bytes) >> 20;
}
#endif
"#;

/// Runs steps without marks and then with them. Prints the time of each of
/// the first and the sum of the times of each kernel.
const MAIN: &str = r#"
static double now(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec * 1e3 + (double)t.tv_nsec * 1e-6;
}
static uint64_t seed = 88172645463325252u;
static uint64_t next(void)
{
    seed ^= seed << 13;
    seed ^= seed >> 7;
    seed ^= seed << 17;
    return seed;
}
/* Random values of about 0.02 in the narrow params. */
static void fill(uint8_t *arena)
{
    const frugl_tensor_info *t = step_persistent;
    size_t i, j;
    for (i = 0; t[i].name; i++) {
        uint8_t *p = arena + persistent_offset[i];
        int q = t[i].dtype == FRUGL_Q4 || t[i].dtype == FRUGL_Q8;
        /* The codes of q8 and q4 come before the scales of their blocks. */
        size_t codes = t[i].dtype == FRUGL_Q4 ? (t[i].elems + 1) / 2 : t[i].elems;
        for (j = 0; q && j + 8 <= codes; j += 8) {
            uint64_t x = next();
            memcpy(p + j, &x, 8);
        }
        for (j = codes; q && j < t[i].bytes; j += 2)
            *(uint16_t *)(p + j) = t[i].dtype == FRUGL_Q4 ? 0x3b80 : 0x3980;
        for (j = 0; t[i].dtype == FRUGL_BF16 && j < t[i].elems; j++)
            ((uint16_t *)p)[j] = (uint16_t)((next() >> 40 & 0x807f) | 0x3c80);
        for (j = 0; t[i].dtype == FRUGL_F16 && j < t[i].elems; j++)
            ((uint16_t *)p)[j] = (uint16_t)((next() >> 40 & 0x83ff) | 0x2400);
    }
}
int main(void)
{
    static double sums[N_MARKS];
    const void *inputs[STEP_NUM_INPUTS + 1];
    float scalars[STEP_NUM_SCALARS + 1], loss = 0.0f;
    step_model *m = step_create_uninit(calloc(1, step_arena_bytes()));
    int i, s;
    if (!m)
        return 1;
    fill((uint8_t *)m);
#if !defined(FRUGL_CUDA_EMULATE)
    size_t before = in_use();
    printf("before %zu\n", before);
#endif
    for (i = 0; i < STEP_NUM_INPUTS; i++) {
        float *x = (float *)calloc(1, step_inputs[i].bytes);
        size_t j;
        for (j = 0; step_inputs[i].dtype == FRUGL_F32 && j < step_inputs[i].bytes / 4; j++)
            x[j] = 1.0f;
        for (j = 0; step_inputs[i].dtype == FRUGL_I32 && j < step_inputs[i].bytes / 4; j++)
            ((int32_t *)x)[j] = (int32_t)(next() % TOKENS);
        inputs[i] = x;
    }
    for (i = 0; i < STEP_NUM_SCALARS; i++)
        scalars[i] = 1e-4f;
    for (s = -2; s < 2 * STEPS; s++) {
        double start = now();
        marking = s >= STEPS;
        loss = step_step_v(m, inputs, scalars);
        finish();
        if (step_error(m)) {
            fprintf(stderr, "the step failed with error %d\n", step_error(m));
#if !defined(FRUGL_CUDA_EMULATE)
            fprintf(stderr, "%zu MiB of GPU memory in use, %zu MiB before the first step\n",
                    in_use(), before);
#endif
            return 1;
        }
        if (s >= 0 && !marking)
            printf("step %f\n", now() - start);
        for (i = 0; marking && i + 1 < N_MARKS; i++)
            sums[i] += between(i);
    }
    for (i = 0; i + 1 < N_MARKS; i++)
        printf("kernel %f\n", sums[i] / STEPS);
    printf("loss %f\n", loss);
#if !defined(FRUGL_CUDA_EMULATE)
    printf("memory %zu\n", in_use());
#endif
    return 0;
}
"#;

/// What a row of the table is about.
struct Row {
    count: usize,
    ms: f64,
    first: usize,
    /// The products of the GEMMs of the row: m times n times k.
    products: f64,
}

/// The name of the row of a kernel with this `label`, which `call` runs,
/// and the products of its GEMM.
fn row(label: &str, call: &str) -> (String, f64) {
    let Some((callee, args)) = call.split_once('(') else {
        return (label.to_string(), 0.0);
    };
    // The places of m and of the batch in the arguments.
    let (m, batch) = match callee {
        "frugl_cuda_gemm"
        | "frugl_cuda_gemm_batch"
        | "frugl_cuda_gemm_half"
        | "frugl_cuda_gemm_f16" => (4, Some(3)),
        "frugl_cuda_gemm_narrow" => (6, Some(5)),
        "frugl_cuda_gemm_picked" => (5, Some(4)),
        "frugl_cuda_tiles" => (1, None),
        "frugl_cuda_gemm_tiles" | "frugl_cuda_thin" | "frugl_cuda_gemm_thin" => (2, None),
        "frugl_cuda_gemm_stored_a" => (4, None),
        "frugl_cuda_gemm_stored_b" | "frugl_cuda_gemm_halves" | "frugl_cuda_gemm_rounded" => {
            (3, None)
        }
        _ => return (label.to_string(), 0.0),
    };
    let args: Vec<&str> = args.split(", ").collect();
    let batch = batch.map_or("1", |b| args[b]);
    let dims = [batch, args[m], args[m + 1], args[m + 2]];
    let products = dims.iter().map(|d| d.parse().unwrap_or(1.0)).product();
    let [b, m, n, k] = dims;
    let callee = callee.trim_start_matches("frugl_cuda_");
    (format!("{callee} {b} x {m} x {n} x {k}"), products)
}

fn table(kernels: &[(String, String)], ms: &[f64], top: usize) {
    let mut rows: BTreeMap<String, Row> = BTreeMap::new();
    let mut gemms = 0.0;
    for (i, ((label, call), ms)) in kernels.iter().zip(ms).enumerate() {
        let (name, products) = row(label, call);
        gemms += if products > 0.0 { *ms } else { 0.0 };
        let r = rows.entry(name).or_insert(Row {
            count: 0,
            ms: 0.0,
            first: i,
            products: 0.0,
        });
        r.count += 1;
        r.ms += ms;
        r.products += products;
    }
    let all: f64 = ms.iter().sum();
    println!(
        "{:.1} ms in {} kernels: {gemms:.1} ms in GEMMs and {:.1} ms in loops",
        all,
        ms.len(),
        all - gemms
    );
    let mut rows: Vec<(String, Row)> = rows.into_iter().collect();
    rows.sort_by(|a, b| b.1.ms.total_cmp(&a.1.ms));
    println!("     ms  count  us each  first  Gprod/s  kernel");
    for (name, r) in rows.iter().take(top) {
        let each = r.ms * 1e3 / r.count as f64;
        let rate = match r.products > 0.0 {
            true => format!("{:.0}", r.products / r.ms.max(1e-9) / 1e6),
            false => String::new(),
        };
        let name: String = name.chars().take(150).collect();
        println!(
            "{:7.2}  {:5}  {each:7.1}  {:5}  {rate:>7}  {name}",
            r.ms, r.count, r.first
        );
    }
}

fn run_in(dir: &Path, program: &str, args: &[&str]) -> Result<String, String> {
    let out = Command::new(program).args(args).current_dir(dir).output();
    let out = out.map_err(|e| format!("cannot run {program}: {e}"))?;
    if !out.status.success() {
        let e = String::from_utf8_lossy(&out.stderr);
        return Err(format!("{program} failed: {e}"));
    }
    Ok(String::from_utf8_lossy(&out.stdout).into_owned())
}

/// The training step of the program and its plan. Its size, which a budget
/// holds for, counts the bytes that its GEMMs take outside the arena.
fn planned(a: &Args) -> Result<Fit, String> {
    let path = a.program.display();
    let src = std::fs::read_to_string(&a.program).map_err(|e| format!("{path}: {e}"))?;
    let module = frugl_front::compile(&src)
        .map_err(|errs| frugl_front::render_all(&errs, &path.to_string(), &src))?;
    let mut t = Trainer::for_plan(&module, a.weights)?;
    t.fit_for(a.budget, Target::Cuda).map_err(|e| e.to_string())
}

fn run(a: &Args) -> Result<(), String> {
    let fit = planned(a)?;
    let plan = fit.total_bytes() >> 20;
    println!(
        "{} with {:?} weights: planned {plan} MiB, {} MiB of it outside the arena",
        a.program.display(),
        a.weights,
        fit.outside >> 20
    );
    if let Some(h) = &fit.hosted {
        println!("{h}");
    }
    let opts = Options {
        name: "step".into(),
        emit_main: false,
        driver_scalars: Vec::new(),
        split: None,
    };
    let step = emit_with(&fit.program, &fit.plan.layout, &opts, Widen::F16Step);
    let step = step.map_err(|e| e.0)?;

    let dir = std::env::temp_dir().join(format!("frugl-cuda-times-{}", std::process::id()));
    let io = |e| format!("{}: {e}", dir.display());
    std::fs::create_dir_all(&dir).map_err(io)?;
    let timed = time(a, &step, plan, &dir);
    std::fs::remove_dir_all(&dir).map_err(io)?;
    timed
}

/// Builds `step` with its marks in `dir`, runs it and prints the times and
/// the memory in use beside the `plan` MiB planned.
fn time(a: &Args, step: &CSource, plan: u64, dir: &Path) -> Result<(), String> {
    let write = |name: &str, text: &str| {
        let to = dir.join(name);
        std::fs::write(&to, text).map_err(|e| format!("{}: {e}", to.display()))
    };
    // Each kernel comes after a comment with its number and label.
    let mut kernels: Vec<(String, String)> = Vec::new();
    // Those that only wait for copies from host memory have no number.
    let mut waits = 0;
    for (name, text) in &step.files {
        if name != "step.cu" {
            write(name, text)?;
            continue;
        }
        let mut body = String::new();
        let mut lines = text.lines();
        while let Some(line) = lines.next() {
            if line.trim_start().starts_with("frugl_cuda_arrive(") {
                writeln!(body, "    mark({});\n{line}", kernels.len()).unwrap();
                kernels.push(("wait for copies from host memory".into(), String::new()));
                waits += 1;
                continue;
            }
            let label = (line.strip_prefix("    /* k"))
                .and_then(|l| l.split_once(": "))
                .filter(|(i, _)| i.parse() == Ok(kernels.len() - waits));
            if let Some((_, label)) = label {
                let call = lines.next().unwrap_or_default();
                writeln!(body, "    mark({});\n{call}", kernels.len()).unwrap();
                kernels.push((label.trim_end_matches(" */").into(), call.trim().into()));
                continue;
            }
            if line.trim_start().starts_with("return frugl_cuda_end(") {
                writeln!(body, "    mark({});", kernels.len()).unwrap();
            }
            writeln!(body, "{line}").unwrap();
        }
        let n = kernels.len() + 1;
        let head = format!(
            "#define N_MARKS {n}\n#define STEPS {}\n#define TOKENS {}\n",
            a.steps, a.tokens
        );
        write("times.cu", &format!("{head}{MARKS}{body}{MAIN}"))?;
    }
    if a.emulate {
        let mut args = EMULATE_FLAGS.to_vec();
        args.extend(["-DFRUGL_GEMM_PORTABLE", "-O2", "-std=gnu99"]);
        args.extend(["times.cu", "-o", "times", "-lm"]);
        run_in(dir, "cc", &args)?;
    } else {
        let args = ["-O1", "--fmad=false", "times.cu", "-o", "times", "-lcublas"];
        run_in(dir, "nvcc", &args).map_err(|e| {
            format!(
                "{e}\nThe step needs `nvcc` from the CUDA toolkit. `--emulate` runs it on the CPU"
            )
        })?;
    }
    let out = run_in(dir, &dir.join("times").display().to_string(), &[])?;
    let of = |what: &str| -> Vec<f64> {
        let lines = out.lines().filter_map(|l| l.strip_prefix(what));
        lines.filter_map(|v| v.trim().parse().ok()).collect()
    };
    let mut steps = of("step ");
    steps.sort_by(f64::total_cmp);
    let (memory, before) = (of("memory "), of("before "));
    println!(
        "{} with {:?} weights: {:.1} ms a step, the median of {}, loss {}{}",
        a.program.display(),
        a.weights,
        steps[steps.len() / 2],
        steps.len(),
        of("loss ")[0],
        memory.first().map_or(String::new(), |m| format!(
            ", with {m} MiB of GPU memory in use: {plan} MiB planned and {} MiB before the first step",
            before[0]
        ))
    );
    table(&kernels, &of("kernel "), a.top);
    Ok(())
}

fn main() -> ExitCode {
    let done = parse_args().and_then(|a| run(&a));
    if let Err(e) = done {
        eprintln!("error: {e}");
        return ExitCode::FAILURE;
    }
    ExitCode::SUCCESS
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A LoRA over long texts takes memory outside its arena: an activation
    /// that a GEMM reads in f16. The budget counts it.
    #[test]
    fn a_budget_holds_for_the_memory_outside_the_arena() {
        let lora = include_str!("../../../examples/lora/lora.frugl");
        let long = lora.replace("const T = 128;", "const T = 1024;");
        assert_ne!(long, lora, "the example has no `const T = 128;`");
        let name = format!("frugl-cuda-times-test-{}.frugl", std::process::id());
        let program = std::env::temp_dir().join(name);
        std::fs::write(&program, long).unwrap();
        let mut a = Args {
            program,
            weights: Weights::F16,
            budget: None,
            steps: 1,
            top: 1,
            tokens: 1,
            emulate: true,
        };
        let free = planned(&a).unwrap();
        let l = &free.plan.layout;
        let arena = l.persistent_bytes + l.transient_bytes;
        assert!(free.outside > 1 << 20, "{} outside {arena}", free.outside);
        a.budget = Some(arena);
        let fit = planned(&a).unwrap();
        let all = fit.total_bytes();
        assert!(all <= arena, "{all} bytes in a budget of {arena}");
        // The error counts them too.
        a.budget = Some(fit.outside);
        let e = planned(&a).err().unwrap();
        assert!(e.contains("outside"), "{e}");
        std::fs::remove_file(&a.program).unwrap();
    }

    /// A mask of zeros made the loss 0 / 0. The next step then picked an
    /// expert with NaN and failed with error 1. The clock of the timed step is
    /// not on Windows, where CUDA runs in WSL 2 only.
    #[cfg(unix)]
    #[test]
    fn a_mixture_of_experts_runs_without_data() {
        let config = include_str!("../../frugl-train/tests/qwen4_moe_config.json");
        let new = frugl_train::NewOptions {
            batch: 1,
            context: 11,
            file: "moe.frugl".into(),
            sharded: false,
            lora: Some(frugl_train::Lora::new(
                2,
                frugl_train::Lora::targets("q,k,v,o").unwrap(),
            )),
            tune: frugl_train::Tune::Chat,
        };
        let name = format!("frugl-cuda-times-moe-{}.frugl", std::process::id());
        let program = std::env::temp_dir().join(name);
        let src = frugl_train::hf_program(config.as_bytes(), &new).unwrap();
        assert!(src.contains("sum(batch.mask)"));
        std::fs::write(&program, src).unwrap();
        let a = Args {
            program,
            weights: Weights::Q4,
            budget: None,
            steps: 2,
            top: 1,
            tokens: 1,
            emulate: true,
        };
        run(&a).unwrap();
        std::fs::remove_file(&a.program).unwrap();
    }
}
