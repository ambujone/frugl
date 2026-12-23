//! Steps that run on frugl's own kernels, for a computer without a C
//! compiler.

use frugl_kernels::Step;
use frugl_sched::{KernelProgram, Layout};

/// The programs of a trainer or a sampler, ready to run.
pub(crate) struct Programs(Vec<(&'static str, Program)>);

pub(crate) struct Program {
    pub step: Step,
    /// The size of the arena that it needs.
    pub arena_bytes: usize,
}

impl Programs {
    /// The `models`, each a name, a program and its memory layout, on
    /// `threads` threads.
    pub fn new(models: &[(&'static str, &KernelProgram, &Layout)], threads: usize) -> Programs {
        let program = |&(name, p, layout): &(_, &KernelProgram, &Layout)| {
            let addr = frugl_codegen_c::addresses(p, layout);
            let program = Program {
                step: Step::new(p, &addr, threads, None),
                arena_bytes: frugl_codegen_c::arena_bytes(p, layout) as usize,
            };
            (name, program)
        };
        Programs(models.iter().map(program).collect())
    }

    pub fn get(&self, name: &str) -> Result<&Program, String> {
        (self.0.iter().find(|p| p.0 == name).map(|p| &p.1))
            .ok_or_else(|| format!("internal error: there is no program `{name}`"))
    }
}
