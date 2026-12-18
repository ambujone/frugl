//! Writes the CUDA training step of a .frugl program and a table of its kernels.
//! dump_cuda FILE OUTDIR
use frugl_codegen_cuda::{Launch, Widen};
use frugl_ir::{BinaryOp, UnaryOp};
use frugl_sched::{Access, Inst, KernelBody, KernelProgram, Target};
use std::fmt::Write;

/// Distinct elements that an access reaches over `ext`, at most the buffer's.
fn distinct(p: &KernelProgram, a: &Access, ext: &[usize]) -> u64 {
    let mut n: u64 = 1;
    for (s, e) in a.strides.iter().zip(ext) {
        if *s != 0 {
            n *= *e as u64;
        }
    }
    if let Some(i) = &a.index {
        if i.stride == 0 || a.strides.iter().all(|s| *s == 0) {
            n = ext.iter().map(|e| *e as u64).product();
        }
    }
    n.min(p.buffer(a.buf).elems as u64)
}

fn esc(s: &str) -> String {
    s.replace('\\', "\\\\").replace('"', "\\\"")
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let src = std::fs::read_to_string(&a[1]).unwrap();
    let m = frugl_front::compile(&src).map_err(|e| format!("{e:?}")).unwrap();
    let mut t = frugl_train::Trainer::for_plan(&m, frugl_train::Weights::F16).unwrap();
    let outside = t.cuda_outside().unwrap();
    let fit = t.fit_for(None, Target::Cuda).unwrap();
    let (p, _, plan) = frugl_plan::prepare(&fit.graph, Target::Cuda).map_err(|e| e.to_string()).unwrap();
    let opts = frugl_codegen_c::Options {
        name: "frugl_train_step".into(),
        emit_main: false,
        driver_scalars: Vec::new(),
        split: None,
    };
    std::fs::create_dir_all(&a[2]).unwrap();
    let c = frugl_codegen_cuda::emit_with(&p, &plan.layout, &opts, Widen::F16Rounded).map_err(|e| e.0).unwrap();
    for (n, s) in &c.files {
        std::fs::write(format!("{}/{n}", a[2]), s).unwrap();
    }
    let q = frugl_codegen_cuda::prepared(&p, &plan.layout);
    let launches = frugl_codegen_cuda::launches(&p, &plan.layout);
    let mut out = String::new();
    for (i, k) in q.kernels.iter().enumerate() {
        let (mut rd, mut wr, mut flops, mut special) = (0u64, 0u64, 0u64, 0u64);
        let mut acc = String::new();
        let shape;
        match &k.body {
            KernelBody::Gemm(g) => {
                let n = |x: usize| x as u64;
                let batch = n(g.batch);
                flops = 2 * batch * n(g.m) * n(g.n) * n(g.k);
                let sh = |s: usize| if s > 0 { batch } else { 1 };
                let (ea, eb) = (n(g.m) * n(g.k) * sh(g.a.batch_stride), n(g.k) * n(g.n) * sh(g.b.batch_stride));
                let ec = batch * n(g.m) * n(g.n);
                rd += ea * 4 + eb * g.b.dtype.size() as u64;
                if g.beta != 0.0 {
                    rd += ec * 4;
                }
                wr += ec * 4;
                shape = format!("gemm {}x {}x{}x{} b={} beta={}", g.batch, g.m, g.n, g.k, g.b.dtype, g.beta);
            }
            KernelBody::Loop(l) => {
                let outer: u64 = l.outer.iter().map(|e| *e as u64).product();
                let mut seen: Vec<(u32, isize, Vec<isize>)> = Vec::new();
                for pass in &l.passes {
                    let ext = [&l.outer[..], &pass.inner[..]].concat();
                    let it = outer * pass.inner.iter().map(|e| *e as u64).product::<u64>();
                    for (r, inst) in &pass.insts {
                        match inst {
                            Inst::Load(a) => {
                                let b = p.buffer(a.buf);
                                let key = (a.buf.0, a.offset, a.strides.clone());
                                let d = distinct(&p, a, &ext) * b.dtype.size() as u64;
                                let again = seen.contains(&key) && a.index.is_none();
                                write!(acc, "{}{}:{} ", if again { "(again)r " } else { "r " }, b.name, d).unwrap();
                                rd += d;
                                seen.push(key);
                            }
                            Inst::Unary(op, _) => {
                                let s = !matches!(op, UnaryOp::Neg | UnaryOp::Abs);
                                if s { special += it } else { flops += it }
                            }
                            Inst::Binary(op, ..) if l.regs[r.index()] == frugl_ir::DType::F32 => {
                                if matches!(op, BinaryOp::Div | BinaryOp::Pow) { special += it } else { flops += it }
                            }
                            _ => {}
                        }
                    }
                    flops += it * pass.reductions.len() as u64;
                    for s in &pass.stores {
                        let b = p.buffer(s.access.buf);
                        let d = distinct(&p, &s.access, &ext) * b.dtype.size() as u64;
                        write!(acc, "w {}:{} ", b.name, d).unwrap();
                        wr += d;
                        if s.accumulate {
                            rd += d;
                        }
                    }
                }
                let how = match launches[i] {
                    Some(Launch::Rows { threads }) => format!("rows{threads}"),
                    Some(x) => format!("{x:?}"),
                    None => String::new(),
                };
                shape = format!("{how} outer={:?} inner={:?}", l.outer, l.passes.iter().map(|p| p.inner.clone()).collect::<Vec<_>>());
            }
        }
        writeln!(out, "k{i}\t{rd}\t{wr}\t{flops}\t{special}\t{shape}\t{}\t{acc}", k.label).unwrap();
    }
    std::fs::write(format!("{}/kernels.tsv", a[2]), out).unwrap();

    // Memory: the life of each buffer in kernels of the program as planned.
    let n = p.buffers.len();
    let (mut first, mut last) = (vec![usize::MAX; n], vec![0usize; n]);
    for (i, k) in p.kernels.iter().enumerate() {
        for b in k.reads().into_iter().chain(k.writes()) {
            first[b.index()] = first[b.index()].min(i);
            last[b.index()] = last[b.index()].max(i);
        }
    }
    let mut out = String::new();
    for (i, b) in p.buffers.iter().enumerate() {
        let (r, at) = plan.layout.place[i];
        let at0 = first[i];
        let label = if at0 < p.kernels.len() { p.kernels[at0].label.as_str() } else { "" };
        let end = if at0 < p.kernels.len() { p.kernels[last[i]].label.as_str() } else { "" };
        writeln!(out, "{i}\t{:?}\t{:?}\t{at}\t{}\t{}\t{}\t{}\t{}\t{}\t{}", b.kind, r, b.bytes(), b.dtype, at0 as i64, last[i], b.name, label, end).unwrap();
    }
    std::fs::write(format!("{}/buffers.tsv", a[2]), out).unwrap();
    println!(
        "persistent {} transient {} outside {} kernels planned {} emitted {}",
        plan.layout.persistent_bytes, plan.layout.transient_bytes, outside, p.kernels.len(), q.kernels.len()
    );
    let _ = esc;
}
