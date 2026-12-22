//! Times the Metal training step of a `.frugl` program with each GEMM
//! kernel, without the training loop around it.
//!
//!     cargo run --release -p frugl-codegen-metal --example gemm_bench -- \
//!         bench/gpt_3m.frugl [--gemm tiled|reference|mps] [--steps N] \
//!         [--warmup N] [--shapes] [-o DIR]
//!
//! It builds the step as `frugl train --backend metal` does, compiles it
//! with a small driver and runs `--steps` steps (default 100) on random
//! tokens after `--warmup` steps (default 10). The driver prints the loss
//! of the first and the last step and the median, mean and fastest time of
//! a step. `--shapes` lists the step's GEMMs instead. `-o DIR` keeps the
//! generated files in DIR.

use frugl_autodiff::{StepOptions, Template, build_template_step_with};
use frugl_codegen_c::{Options, new_temp_dir};
use frugl_codegen_metal::{COMPILE_FLAGS, GemmKernel, LINK_FLAGS, emit_with};
use frugl_ir::{DType, Op};
use frugl_sched::{KernelBody, Target};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode};

const NAME: &str = "bench";

/// The driver: `STEPS` timed steps after `WARMUP` steps, on tokens below
/// `CLASSES` from a fixed generator.
const MAIN: &str = r#"#include "bench.h"

#include <stdlib.h>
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

int main(void)
{
    static double ms[STEPS];
    const void *inputs[BENCH_NUM_INPUTS + 1] = {0};
    float scalars[BENCH_NUM_SCALARS + 1] = {SCALARS};
    void *arena = malloc(bench_arena_bytes());
    bench_model *m = bench_create(arena, 0);
    uint64_t rng = 1;
    double sum = 0.0;
    float loss = 0.0f;
    int i, s;
    size_t j;
    for (i = 0; i < BENCH_NUM_INPUTS; i++) {
        int32_t *v = malloc(bench_inputs[i].bytes);
        for (j = 0; j < bench_inputs[i].elems; j++) {
            rng = rng * 6364136223846793005u + 1442695040888963407u;
            v[j] = (int32_t)((rng >> 33) % CLASSES);
        }
        inputs[i] = v;
    }
    for (s = 0; s < WARMUP + STEPS; s++) {
        double t0 = now_ms();
        scalars[STEP_SCALAR] = (float)(s + 1);
        loss = bench_step_v(m, inputs, scalars);
        if (bench_error(m) != FRUGL_OK) {
            fprintf(stderr, "step %d failed with error %d\n", s + 1, bench_error(m));
            return 1;
        }
        if (s == 0)
            printf("loss %.6f after step 1\n", (double)loss);
        if (s >= WARMUP) {
            ms[s - WARMUP] = now_ms() - t0;
            sum += ms[s - WARMUP];
        }
    }
    qsort(ms, STEPS, sizeof ms[0], by_value);
    printf("loss %.6f after step %d\n", (double)loss, WARMUP + STEPS);
    printf("%d steps: median %.3f ms, mean %.3f ms, fastest %.3f ms\n", STEPS, ms[STEPS / 2],
           sum / STEPS, ms[0]);
    return 0;
}
"#;

fn run(args: &[String]) -> Result<(), String> {
    let mut file = None;
    let mut gemm = GemmKernel::Tiled;
    let (mut steps, mut warmup) = (100usize, 10usize);
    let mut shapes = false;
    let mut out = None;
    let mut it = args.iter();
    while let Some(a) = it.next() {
        let mut value = || it.next().ok_or(format!("{a} needs a value"));
        match a.as_str() {
            "--gemm" => {
                gemm = match value()?.as_str() {
                    "tiled" => GemmKernel::Tiled,
                    "reference" => GemmKernel::Reference,
                    "mps" => GemmKernel::Mps,
                    v => return Err(format!("--gemm needs tiled, reference or mps, got {v}")),
                }
            }
            "--steps" => steps = value()?.parse().map_err(|_| "--steps needs a number")?,
            "--warmup" => warmup = value()?.parse().map_err(|_| "--warmup needs a number")?,
            "--shapes" => shapes = true,
            "-o" => out = Some(PathBuf::from(value()?)),
            _ if file.is_none() && !a.starts_with('-') => file = Some(a),
            _ => return Err(format!("unknown option {a}")),
        }
    }
    let file = file.ok_or("usage: gemm_bench FILE.frugl [options]")?;
    if steps == 0 {
        return Err("--steps needs at least 1".into());
    }
    let src = std::fs::read_to_string(file).map_err(|e| format!("{file}: {e}"))?;
    let m = frugl_front::compile(&src).map_err(|e| format!("{file}: {e:?}"))?;
    let opt = m.step.ok_or("the train block selects no optimizer")?;
    if !opt.at.is_empty() || opt.groups.iter().any(|g| !g.at.is_empty()) {
        return Err("gemm_bench runs elementwise optimizer steps only".into());
    }
    let groups: Vec<(&[String], Template)> = (opt.groups.iter())
        .map(|g| (&g.params[..], Template::Each(&g.graph)))
        .collect();
    let step = build_template_step_with(
        &m.graph,
        "loss",
        Template::Each(&opt.graph),
        &groups,
        &StepOptions::default(),
    )
    .map_err(|e| e.to_string())?;
    let classes = step
        .graph
        .nodes
        .iter()
        .filter_map(|n| match n.op {
            Op::SoftmaxXent { classes } => Some(classes),
            _ => None,
        })
        .min()
        .ok_or("the loss has no cross_entropy")?;
    let (p, _, plan) = frugl_plan::prepare(&step.graph, Target::Gpu).map_err(|e| e.to_string())?;

    if shapes {
        let mut count: BTreeMap<String, usize> = BTreeMap::new();
        for k in &p.kernels {
            if let KernelBody::Gemm(g) = &k.body {
                let t = |t| if t { "T" } else { "" };
                let shape = format!(
                    "batch {:3}  m {:5}  n {:5}  k {:5}  A{:1} B{:1}  alpha {} beta {}",
                    g.batch,
                    g.m,
                    g.n,
                    g.k,
                    t(g.ta),
                    t(g.tb),
                    g.alpha,
                    g.beta
                );
                *count.entry(shape).or_default() += 1;
            }
        }
        for (shape, n) in &count {
            println!("{n:3} x  {shape}");
        }
        let gemms: usize = count.values().sum();
        println!("{gemms} GEMMs in {} kernels", p.kernels.len());
        return Ok(());
    }

    if p.inputs.iter().any(|&b| p.buffer(b).dtype != DType::I32) {
        return Err("the step has an input that is not i32 tokens".into());
    }
    let t = &opt.graph.scalars[0].name;
    let mut values = Vec::new();
    let mut step_scalar = 0;
    for (i, &b) in p.scalars.iter().enumerate() {
        let name = &p.buffer(b).name;
        if name == t {
            step_scalar = i;
            values.push("0.0f".to_string());
        } else {
            let v = opt.values.iter().find(|v| v.0 == *name);
            let v = v.ok_or(format!("no value for the runtime scalar `{name}`"))?;
            values.push(format!("{:e}f", v.1));
        }
    }
    let opts = Options {
        name: NAME.into(),
        emit_main: false,
        driver_scalars: Vec::new(),
        split: None,
    };
    let mut files = emit_with(&p, &plan.layout, &opts, gemm)
        .map_err(|e| e.0)?
        .files;
    files.push((format!("{NAME}_main.c"), MAIN.into()));

    let failed = |dir: &Path, e: std::io::Error| format!("{}: {e}", dir.display());
    let dir = match &out {
        Some(dir) => {
            std::fs::create_dir_all(dir).map_err(|e| failed(dir, e))?;
            dir.clone()
        }
        None => new_temp_dir("gemm-bench").map_err(|(dir, e)| failed(&dir, e))?,
    };
    for (name, text) in &files {
        std::fs::write(dir.join(name), text).map_err(|e| format!("{name}: {e}"))?;
    }
    let cc = Command::new("cc")
        .current_dir(&dir)
        .args(["-O2", "-ffp-contract=off"])
        .args([
            format!("-DSTEPS={steps}"),
            format!("-DWARMUP={warmup}"),
            format!("-DCLASSES={classes}"),
            format!("-DSTEP_SCALAR={step_scalar}"),
            format!("-DSCALARS={}", values.join(",")),
        ])
        .args([
            format!("{NAME}.c"),
            format!("{NAME}_metal.m"),
            format!("{NAME}_main.c"),
        ])
        .args(["-o", NAME, "-lm", "-pthread", "-framework", "Accelerate"])
        .args(COMPILE_FLAGS)
        .args(LINK_FLAGS)
        .status()
        .map_err(|e| format!("cannot run cc: {e}"))?;
    if !cc.success() {
        return Err("cc failed".into());
    }
    println!("{file}, {gemm:?} GEMM");
    let ran = Command::new(dir.join(NAME))
        .status()
        .map_err(|e| format!("cannot run the step: {e}"))?;
    if out.is_none() {
        let _ = std::fs::remove_dir_all(&dir);
    }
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
            eprintln!("gemm_bench: {e}");
            ExitCode::FAILURE
        }
    }
}
