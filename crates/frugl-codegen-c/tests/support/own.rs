//! Runs programs on frugl's own kernels for the tests that compare the
//! generated C with the interpreter.

use frugl_kernels::{IndexError, Step};
use frugl_sched::{KernelProgram, Layout};

/// The dump that the C driver writes for `p`, from frugl's own kernels on
/// `threads` threads, which split small kernels too. The run starts from the
/// persistent tensors at the start of `dump` and reads its inputs and scalars
/// from `feed`, as the driver does. A step that fails is the last one, and
/// the dump then ends with its outputs and tensors as they are after it.
pub fn own_dump(
    (p, layout): (&KernelProgram, &Layout),
    dump: &[u8],
    feed: &[u8],
    steps: usize,
    threads: usize,
) -> (Vec<u8>, Result<(), IndexError>) {
    let addr = frugl_codegen_c::addresses(p, layout);
    let step = Step::new_split(p, &addr, threads, None);
    let words = frugl_codegen_c::arena_bytes(p, layout).div_ceil(16) as usize;
    let mut arena = vec![0u128; words];
    let arena = arena.as_mut_ptr().cast::<u8>();
    let bytes = |b: frugl_sched::BufferId| p.buffer(b).bytes() as usize;
    let tensors: Vec<(u64, usize)> = (step.persistent().iter().copied())
        .zip(p.persistent.iter().map(|&b| bytes(b)))
        .collect();
    let outputs: Vec<(u64, usize)> = (step.outputs().iter().copied())
        .zip(p.outputs.iter().map(|o| bytes(o.1)))
        .collect();
    let mut at = 0;
    for &(to, n) in &tensors {
        let from = &dump[at..at + n];
        // SAFETY: the tensor lies in the arena.
        unsafe { std::ptr::copy_nonoverlapping(from.as_ptr(), arena.add(to as usize), n) };
        at += n;
    }
    let mut out = dump[..at].to_vec();
    let mut feeds = feed.iter().copied().cycle();
    for _ in 0..steps {
        let mut take = |n: usize| feeds.by_ref().take(n).collect::<Vec<u8>>();
        let inputs: Vec<Vec<u8>> = p.inputs.iter().map(|&b| take(bytes(b))).collect();
        let scalars: Vec<f32> = (p.scalars.iter())
            .map(|_| f32::from_ne_bytes(take(4).try_into().unwrap()))
            .collect();
        let starts: Vec<_> = inputs.iter().map(|i| i.as_ptr().cast()).collect();
        // SAFETY: the arena has the size of the layout and its persistent
        // tensors are set. The inputs have the bytes of the program's.
        let done = unsafe { step.run(arena, &starts, &scalars) };
        for &(from, n) in outputs.iter().chain(&tensors) {
            // SAFETY: the tensor lies in the arena.
            out.extend(unsafe { std::slice::from_raw_parts(arena.add(from as usize), n) });
        }
        if let Err(e) = done {
            return (out, Err(e));
        }
    }
    (out, Ok(()))
}
