//! The generated C against the Kernel IR byte by byte: each kernel loads and
//! stores the bytes of the arena that its accesses say and no others.
//!
//! Equal results do not show that. A load past the end of a buffer whose value
//! is dropped, or a store into memory that nothing uses in this plan, gives the
//! right numbers here and wrong ones in another plan. `touches.h` sees every
//! load and store as the step runs.
//!
//! It does not see a load of the wrong one of the bytes that the kernel loads
//! anyway, or memory outside the arena, such as the stack. What depends on a
//! value may be left out: loads with a runtime index or a limit, stores of a
//! GEMM with a limit and all loads of a convolution. The results show most of
//! that. It runs the portable GEMM at `-O0` on one thread, without the vectors
//! that `-march` turns on.

use crate::run::{Failure, fail};
use crate::support::{have_cc, random_feed};
use frugl_codegen_c::{CC, Options, addresses, arena_bytes, emit_watched};
use frugl_ir::{DType, text};
use frugl_sched::{
    Access, BufferId, Inst, Kernel, KernelBody, KernelProgram, Layout, Limit, Matrix, Target,
};
use std::path::Path;
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};

const MAY_LOAD: u8 = 1;
const MAY_STORE: u8 = 2;
/// A load or store that the kernel makes whatever the values are.
const LOAD: u8 = MAY_LOAD | 4;
const STORE: u8 = MAY_STORE | 8;

/// The bytes that one kernel touches.
struct Bytes<'p> {
    p: &'p KernelProgram,
    addr: &'p [u64],
    /// What the kernel does with each byte of the arena.
    bits: &'p mut [u8],
}

impl Bytes<'_> {
    /// Element `i` of `b`, which has several places in a quantized buffer.
    fn element(&mut self, b: BufferId, i: usize, bits: u8) {
        let buf = self.p.buffer(b);
        assert!(i < buf.elems, "element {i} of `{}`", buf.name);
        let mut bytes = |from: usize, n: usize| {
            let from = self.addr[b.index()] as usize + from;
            self.bits[from..from + n]
                .iter_mut()
                .for_each(|x| *x |= bits);
        };
        let block = frugl_ir::QBLOCK;
        match buf.dtype {
            DType::Q8 => bytes(i, 1),
            DType::Q4 => bytes(i / block * (block / 2) + i % (block / 2), 1),
            d => return bytes(i * d.size(), d.size()),
        }
        let scales = buf.dtype.code_bytes(buf.elems) as usize;
        bytes(scales + i / block * 2, 2);
    }

    /// The elements `at + sum(i[k] * stride[k])` for loops of a stride and an
    /// extent each.
    fn loops(&mut self, b: BufferId, at: isize, loops: &[(isize, usize)], bits: u8) {
        match loops {
            [] => self.element(b, at as usize, bits),
            [(0, _), rest @ ..] => self.loops(b, at, rest, bits),
            [(s, n), rest @ ..] => {
                (0..*n as isize).for_each(|i| self.loops(b, at + i * s, rest, bits));
            }
        }
    }

    fn access(&mut self, a: &Access, extents: &[usize], bits: u8) {
        let mut loops: Vec<_> = (a.strides.iter().copied())
            .zip(extents.iter().copied())
            .collect();
        // Only some of what a runtime index may reach is touched.
        loops.extend(a.index.as_ref().map(|ix| (ix.stride, ix.bound)));
        let any = a
            .index
            .as_ref()
            .map_or(bits, |_| bits & (MAY_LOAD | MAY_STORE));
        self.loops(a.buf, a.offset, &loops, any);
    }

    fn matrix(&mut self, m: &Matrix, batch: usize, (rows, cols): (usize, usize), bits: u8) {
        let loops = [
            (m.batch_stride as isize, batch),
            (m.ld as isize, rows),
            (1, cols),
        ];
        self.loops(m.buf, m.offset as isize, &loops, bits);
    }

    fn limit(&mut self, l: &Limit) {
        self.element(l.buf, l.offset, LOAD);
    }

    fn kernel(&mut self, k: &Kernel) {
        match &k.body {
            KernelBody::Loop(l) => {
                for pass in &l.passes {
                    pass.limit.iter().for_each(|l| self.limit(l));
                    let extents = [&l.outer[..], &pass.inner[..]].concat();
                    // The iterations past a limit load nothing and store zeros.
                    let load = pass.limit.map_or(LOAD, |_| MAY_LOAD);
                    for (_, inst) in &pass.insts {
                        if let Inst::Load(a) = inst {
                            self.access(a, &extents, load);
                        }
                    }
                    for s in &pass.stores {
                        let load = if s.accumulate { load } else { 0 };
                        self.access(&s.access, &extents, STORE | load);
                    }
                }
            }
            KernelBody::Gemm(g) => {
                g.limits().for_each(|l| self.limit(l));
                let turned = |(r, c), t| if t { (c, r) } else { (r, c) };
                let limited = g.limits().next().is_some();
                let load = if limited { MAY_LOAD } else { LOAD };
                let store = if g.n_limit.is_some() {
                    MAY_STORE
                } else {
                    STORE
                };
                self.matrix(&g.a, g.batch, turned((g.m, g.k), g.ta), load);
                let (tables, table) = match &g.pick {
                    Some(i) => (i.bound, MAY_LOAD),
                    None => (g.batch, load),
                };
                self.matrix(&g.b, tables, turned((g.k, g.n), g.tb), table);
                self.matrix(&g.c, g.batch, (g.m, g.n), store);
                if g.beta != 0.0 {
                    self.matrix(&g.c, g.batch, (g.m, g.n), load);
                }
                if let Some(i) = &g.pick {
                    self.loops(
                        i.buf,
                        i.offset as isize,
                        &[(i.stride as isize, g.batch)],
                        LOAD,
                    );
                }
            }
            KernelBody::Conv(c) => {
                let [a, b, n] = c.elems();
                for ((buf, at), n) in c.args.into_iter().zip([a, b]) {
                    self.loops(buf, at as isize, &[(1, n)], MAY_LOAD);
                }
                self.loops(c.out, 0, &[(1, n)], STORE);
                if let Some(room) = c.room {
                    self.loops(room, 0, &[(1, c.room_elems())], MAY_STORE);
                }
            }
            KernelBody::Fetch(_) | KernelBody::Attention(_) | KernelBody::Masked(_) => {
                unreachable!("only for CUDA")
            }
        }
    }
}

/// What touches.h reads: for each kernel the number of its ranges and then the
/// start, the end and the bits of each. A 0 ends the file.
fn table(p: &KernelProgram, layout: &Layout) -> Vec<u8> {
    let addr = addresses(p, layout);
    let mut bits = vec![0; arena_bytes(p, layout) as usize];
    let mut out: Vec<u64> = Vec::new();
    for k in &p.kernels {
        Bytes {
            p,
            addr: &addr,
            bits: &mut bits,
        }
        .kernel(k);
        let count = out.len();
        out.push(0);
        let mut at = 0;
        while at < bits.len() {
            let (from, same) = (at, bits[at]);
            while bits.get(at) == Some(&same) {
                // Whole blocks first, as tests are built without optimization.
                at += if bits[at..].starts_with(&[same; 64]) {
                    64
                } else {
                    1
                };
            }
            if same != 0 {
                out.extend([from as u64, at as u64, same as u64]);
                out[count] += 1;
            }
        }
        bits.fill(0);
    }
    out.push(0);
    out.iter().flat_map(|n| n.to_ne_bytes()).collect()
}

/// Runs `steps` steps of `p` in a folder of its own in `dir`, on `feed` if it
/// takes one, and looks up each load and store. `change` may change the C.
pub fn check(
    p: &KernelProgram,
    layout: &Layout,
    dir: &Path,
    (steps, feed): (usize, &[u8]),
    change: impl Fn(&str) -> String,
) -> Result<(), Failure> {
    let dir = &dir.join("touches");
    std::fs::create_dir_all(dir).unwrap();
    // The C runs the kernels with their elementwise loops merged.
    let p = &frugl_codegen_c::merge_elementwise(p, layout);
    let opts = Options {
        name: "m".into(),
        emit_main: true,
        driver_scalars: Vec::new(),
        split: None,
    };
    let src = match emit_watched(p, layout, &opts) {
        Ok(s) => s,
        Err(e) => return fail("emit", e),
    };
    for (file, text) in src.files {
        let text = match file.as_str() {
            "m.c" => change(&text),
            "m_main.c" => {
                let (malloc, free) = ("arena = malloc(", "free(arena);");
                assert!(text.contains(malloc) && text.contains(free));
                let text = text
                    .replace(malloc, "arena = touches_arena(")
                    .replace(free, "");
                format!("#include <stddef.h>\nvoid *touches_arena(size_t size);\n{text}")
            }
            _ => text,
        };
        std::fs::write(dir.join(file), text).unwrap();
    }
    std::fs::write(dir.join("touches.h"), include_str!("touches.h")).unwrap();
    std::fs::write(dir.join("touches.bin"), table(p, layout)).unwrap();
    // An optimizer drops loads whose value nothing reads.
    let step = [
        "-O0",
        "-fsanitize=thread",
        "-include",
        "touches.h",
        "-c",
        "m.c",
    ];
    let step = [&step[..], &["-DFRUGL_GEMM_PORTABLE", "-DFRUGL_NO_THREADS"]].concat();
    let link = ["-O0", "m_main.c", "m.o", "-o", "touches", "-lm"];
    let cc = |args: &[&str]| {
        let mut cc = Command::new(CC);
        cc.arg("-std=c99").args(args);
        ("cc", cc)
    };
    let mut run = Command::new(dir.join("touches"));
    run.args(["-q", "-n", &steps.to_string()]);
    if !feed.is_empty() {
        std::fs::write(dir.join("feed.bin"), feed).unwrap();
        run.args(["--feed", "feed.bin"]);
    }
    for (kind, mut cmd) in [cc(&step), cc(&link), ("touches", run)] {
        let out = cmd.current_dir(dir).output().unwrap();
        if !out.status.success() {
            let text = String::from_utf8_lossy(&out.stderr);
            return fail(kind, format!("{}\n{text}", out.status));
        }
    }
    Ok(())
}

/// Three kernels on 6, 8 and 2 values in planned memory.
const GRAPH: &str = "\
param w: f32[4,3] = normal(1.0)
input x: f32[2,3]
%w = param(w) : f32[4,3]
%x = input(x) : f32[2,3]
%a = tanh(%x) : f32[2,3]
%y = matmul(%a, %w, tb) : f32[2,4]
%s = reduce_sum(%y, axes=[1]) : f32[2]
output y = %y
output s = %s
";

#[test]
fn a_kernel_that_leaves_its_bytes_is_found() {
    if !have_cc() {
        eprintln!("skipped, no `cc` found");
        return;
    }
    let g = text::parse(GRAPH).unwrap();
    let (p, _, plan) = frugl_plan::prepare(&g, Target::Cpu).unwrap();
    let dir = frugl_codegen_c::new_temp_dir("frugl-touches").unwrap();
    let check = |from: &str, to: &str| {
        check(&p, &plan.layout, &dir, (1, &[]), |c| {
            assert!(c.contains(from), "the C has no `{from}`");
            c.replacen(from, to, 1)
        })
    };
    assert!(check("", "").is_ok());
    for (from, to, what) in [
        // The rows that follow and the padding hide this from the results.
        ("b0[i0 * 4 + i1]", "b0[i0 * 4 + i1 - 1]", "k2 may not load"),
        ("i1 < 3;", "i1 < 4;", "k0 may not load"),
        ("b0[i0 * 4 + i1]", "b0[i0 * 4 + i1 + 1]", "k2 may not load"),
        ("i1 < 4;", "i1 < 3;", "k2 did not load"),
        (
            "/* k1 */ 192, 64, 128,",
            "/* k1 */ 192, 64, 192,",
            "k1 may not store",
        ),
        ("    k1(A_, at_ + 2);", "", "k1 did not"),
    ] {
        let e = check(from, to).err().map(|f| f.detail).unwrap_or_default();
        assert!(e.contains(&format!("touches: {what}")), "{to}: {e}");
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

/// Takes about 13 s when all tests run, as it calls a function for each load
/// and store. The random programs run more than one step.
#[test]
fn every_graph_touches_what_its_kernels_say() {
    if !have_cc() {
        eprintln!("skipped, no `cc` found");
        return;
    }
    let graphs = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/graphs");
    let files: Vec<_> = (std::fs::read_dir(graphs).unwrap())
        .map(|f| f.unwrap().path())
        .collect();
    assert!(!files.is_empty());
    let next = AtomicUsize::new(0);
    let work = || {
        let dir = frugl_codegen_c::new_temp_dir("frugl-touches").unwrap();
        while let Some(file) = files.get(next.fetch_add(1, Ordering::Relaxed)) {
            let g = text::parse(&std::fs::read_to_string(file).unwrap()).unwrap();
            let (p, _, plan) = frugl_plan::prepare(&g, Target::Cpu).unwrap();
            let scalars: Vec<_> = g.scalars.iter().map(|s| (s.name.as_str(), 0.5)).collect();
            let feed = random_feed(&g, 1, 2, &scalars);
            let done = check(&p, &plan.layout, &dir, (1, &feed), str::to_string);
            done.unwrap_or_else(|f| panic!("{}: {}: {}", file.display(), f.kind, f.detail));
        }
        std::fs::remove_dir_all(&dir).unwrap();
    };
    std::thread::scope(|s| (0..crate::threads(4)).for_each(|_| _ = s.spawn(work)));
}
