//! A backend for the Coral NPU: `backend STEP.fgir KERNEL CODE` writes the
//! code of a training step for the chip.

mod asm;
mod gemm;
mod ir;
mod loops;
mod nest;

use asm::Asm;
use frugl_plan::{plan_for, update_in_place};
use frugl_sched::{KernelBody, Target, schedule_for};

/// The external memory and the instruction memory of the chip.
const MEMORY: u64 = 0x2000_0000;
const MEMORY_BYTES: u64 = 4 << 20;
const CODE_BYTES: usize = 1 << 20;
/// Ends the program.
const MPAUSE: u32 = 0x0800_0073;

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
    // The arena starts at the external memory of the chip.
    assert!(end <= MEMORY_BYTES, "the step needs {end} bytes of memory");
    let addr: Vec<u64> = addr.iter().map(|a| a + MEMORY).collect();
    let mut asm = Asm::default();
    asm.li(loops::BASE, loops::DATA + 2048);
    for k in &program.kernels {
        match &k.body {
            KernelBody::Loop(l) => loops::loops(&program, &addr, l, &mut asm),
            KernelBody::Gemm(g) => gemm::gemm(&program, &addr, g, &mut asm),
            _ => unreachable!("a step for Target::Gpu has only loops and GEMMs"),
        }
        .map_err(|e| format!("{}: {e}", k.label))?;
    }
    asm.w(MPAUSE);
    let out: Vec<u8> = asm.code.iter().flat_map(|w| w.to_le_bytes()).collect();
    if out.len() > CODE_BYTES {
        return Err(format!(
            "{} bytes of code are more than the chip holds",
            out.len()
        ));
    }
    std::fs::write(code, out).map_err(|e| format!("{code}: {e}"))
}
