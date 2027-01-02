//! A step that runs on the tensors of its caller, such as those of a PyTorch
//! model, from a library that the caller loads.

use super::{
    CPU_SPLIT_BYTES, Device, LINUX_CPU_SPLIT_BYTES, c_compiler, compile, kept, key_of, prune,
};
use crate::native::CACHE_KEEP;
use frugl_codegen_c::{GEMM_FILE, Options, bound_bytes, emit_bound, merge_bound};
use frugl_sched::{BufferId, Kernel, KernelProgram, Layout};
use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// The `cblas_sgemm` of a step whose caller has a BLAS: it calls the
/// `sgemm_` that `step_blas` was given. The step splits a product over the
/// threads, so a library with a function that sets the threads of the calling
/// thread runs each part on one.
const BLAS: &str = "\
typedef void sgemm_fn(const char *, const char *, const int *, const int *, const int *,
                      const float *, const float *, const int *, const float *, const int *,
                      const float *, float *, const int *);
typedef int threads_fn(int);
static sgemm_fn *sgemm;
static threads_fn *threads;

void step_blas(sgemm_fn *product, threads_fn *set)
{
    sgemm = product;
    threads = set;
}

__attribute__((visibility(\"hidden\"))) void
cblas_sgemm(int order, int ta, int tb, int m, int n, int k, float alpha, const float *a, int lda,
            const float *b, int ldb, float beta, float *c, int ldc)
{
    int old = threads ? threads(1) : 0;
    (void)order;
    /* The columns of sgemm_ are the rows here, so it computes the transpose. */
    sgemm(tb == 112 ? \"T\" : \"N\", ta == 112 ? \"T\" : \"N\", &n, &m, &k, &alpha, b, &ldb, a, &lda,
          &beta, c, &ldc);
    if (threads)
        threads(old);
}
";

/// A library with the two parts of a step (see
/// [`emit_bound`](frugl_codegen_c::emit_bound)).
pub struct Bound {
    /// It has `step_part`. For a step that uses what the caller has it also
    /// has `void step_blas(sgemm_, threads)`, which takes the address of a
    /// Fortran `sgemm_` and that of a function that sets the threads that this
    /// uses on the calling thread, or null. If a kernel runs on several
    /// threads it has `void step_pool_use(team, threads)`, which takes the
    /// address of a `GOMP_parallel` and the number of threads.
    pub path: PathBuf,
    /// The bytes of the arena that the caller gives to each run.
    pub arena_bytes: u64,
    /// The other persistent tensors that the second part reads, which have to
    /// stay as they are until then.
    pub again: Vec<String>,
}

/// Compiles `p`, which `layout` lays out, into a library in the folder
/// `cache`, or finds it there. The second part of the step starts with the
/// first kernel that reads or writes one of the persistent tensors `late`, so
/// the caller need not have them before. With `caller` the step runs on the
/// threads and the BLAS of the caller and without it on its own threads and the
/// portable GEMM.
pub fn build_bound(
    p: &KernelProgram,
    layout: &Layout,
    late: &[String],
    caller: bool,
    cache: &Path,
) -> Result<Bound, String> {
    let is_late = |b: &BufferId| late.contains(&p.buffer(*b).name);
    let second = (p.kernels.iter())
        .position(|k| k.reads().iter().chain(&k.writes()).any(is_late))
        .unwrap_or(p.kernels.len());
    // The schedule stores a constant, which reads nothing, after all else. It
    // and a copy of what the first part computed can go before the second.
    let mut first = p.kernels[..second].to_vec();
    let mut rest: Vec<Arc<Kernel>> = Vec::new();
    for k in &p.kernels[second..] {
        let late = k
            .writes()
            .iter()
            .any(|b| is_late(b) || !p.buffer(*b).kind.is_persistent());
        let waits = (k.reads().iter()).any(|b| is_late(b) || rest.iter().any(|r| r.writes_to(*b)));
        match late || waits {
            true => rest.push(k.clone()),
            false => first.push(k.clone()),
        }
    }
    let second = first.len();
    first.extend(rest);
    let p = &KernelProgram {
        kernels: first,
        ..p.clone()
    };
    for b in p.kernels[second..].iter().flat_map(|k| k.writes()) {
        if p.buffer(b).kind.is_persistent() && !is_late(&b) {
            return Err(format!(
                "internal error: the second part of the step writes `{}`",
                p.buffer(b).name
            ));
        }
    }
    let reads: HashSet<BufferId> = (p.kernels[second..].iter())
        .flat_map(|k| k.reads())
        .collect();
    let again = (p.persistent.iter())
        .filter(|b| reads.contains(b) && !is_late(b))
        .map(|&b| p.buffer(b).name.clone())
        .collect();
    let (p, second) = merge_bound(p, layout, second);
    let opts = Options {
        split: Some(match cfg!(target_os = "linux") {
            true => LINUX_CPU_SPLIT_BYTES,
            false => CPU_SPLIT_BYTES,
        }),
        ..Options::named("step")
    };
    let mut files = emit_bound(&p, layout, &opts, second)
        .map_err(|e| e.0)?
        .files;
    let flags: &[&str] = match caller {
        true => &["-DFRUGL_GEMM_CBLAS", "-DFRUGL_CALLER_THREADS"],
        false => &["-DFRUGL_GEMM_PORTABLE"],
    };
    files.push(match caller {
        true => ("step_blas.c".to_string(), BLAS.to_string()),
        false => (GEMM_FILE.0.to_string(), GEMM_FILE.1.to_string()),
    });
    let flags = (flags.iter().map(|f| f.to_string()).collect(), Vec::new());
    let cc = c_compiler(Device::Cpu, false, &flags);
    let path = kept(cache, key_of(&cc, &files));
    if path.exists() {
        crate::sys::touch(&path);
    } else {
        compile(&files, &cc, Some(&path), 0, &|| true)?;
        prune(cache, "step-", ".so", CACHE_KEEP);
    }
    Ok(Bound {
        path,
        arena_bytes: bound_bytes(layout),
        again,
    })
}
