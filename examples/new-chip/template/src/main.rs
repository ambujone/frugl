//! The start of a backend: `backend STEP.fgir KERNEL CODE` writes the code of
//! a training step for the chip.

use frugl_plan::{plan_for, update_in_place};
use frugl_sched::{Gemm, KernelBody, KernelProgram, LoopNest, Target, schedule_for};

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [step, kernel, code] = &args[..] else {
        eprintln!("usage: backend STEP.fgir KERNEL CODE");
        std::process::exit(2);
    };
    if let Err(e) = compile(step, kernel, code) {
        eprintln!("{e}");
        std::process::exit(1);
    }
}

fn compile(step: &str, kernel: &str, code: &str) -> Result<(), String> {
    let text = std::fs::read_to_string(step).map_err(|e| format!("{step}: {e}"))?;
    let graph = frugl_ir::text::parse(&text).map_err(|e| e.to_string())?;
    let mut program = schedule_for(&graph, Target::Gpu).map_err(|e| e.to_string())?;
    update_in_place(&mut program);
    // Buffer `b` starts at byte `addr[b.index()]` of the memory of the chip.
    // The step uses the first `end` bytes.
    let (addr, end) = plan_for(&program, Target::Gpu).layout.flat();
    if kernel != "all" {
        let k: usize = kernel
            .parse()
            .map_err(|_| format!("no kernel `{kernel}`"))?;
        program.kernels = vec![program.kernels[k].clone()];
    }
    let mut out = Vec::new();
    for k in &program.kernels {
        match &k.body {
            KernelBody::Loop(l) => loops(&program, &addr, end, l, &mut out),
            KernelBody::Gemm(g) => gemm(&program, &addr, end, g, &mut out),
            _ => unreachable!("a step for Target::Gpu has only loops and GEMMs"),
        }
        .map_err(|e| format!("{}: {e}", k.label))?;
    }
    std::fs::write(code, out).map_err(|e| format!("{code}: {e}"))
}

fn loops(
    _p: &KernelProgram,
    _addr: &[u64],
    _end: u64,
    _l: &LoopNest,
    _out: &mut Vec<u8>,
) -> Result<(), String> {
    Err("loops have no code yet".into())
}

fn gemm(
    _p: &KernelProgram,
    _addr: &[u64],
    _end: u64,
    _g: &Gemm,
    _out: &mut Vec<u8>,
) -> Result<(), String> {
    Err("GEMMs have no code yet".into())
}
