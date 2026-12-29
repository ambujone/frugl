//! A compiler and a chip in one for the test of the kit: the code is the step
//! itself, and frugl's own kernels run it.
//!
//! As the compiler: `host STEP.fgir KERNEL CODE`. As the chip: `host CODE
//! MEMORY RESULT`. With `HOST_WRONG=bit` the chip changes one bit, with `idle`
//! it does nothing, with `still` it updates no weight, with `rate` it updates
//! them by 5% too much, with `zero` it leaves out every store of a zero, with
//! `kept` it changes the last bit of what the kernel does not store and with
//! `range` it ignores a wrong token.

use frugl_plan::{plan_for, update_in_place};
use frugl_sched::{Target, schedule_for};
use std::fs::{read, read_to_string, write};

fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    if a[0].ends_with(".fgir") {
        let step = read_to_string(&a[0]).expect("the kit writes the step");
        return write(&a[2], format!("{}\n{step}", a[1])).expect("the code can be written");
    }
    let code = read_to_string(&a[0]).expect("the compiler wrote the code");
    let (which, step) = code.split_once('\n').expect("the kernel is the first line");
    let g = frugl_ir::text::parse(step).expect("the kit writes a valid step");
    let mut p = schedule_for(&g, Target::Gpu).expect("the kit schedules it too");
    update_in_place(&mut p);
    let (addr, _) = plan_for(&p, Target::Gpu).layout.flat();
    if let Ok(k) = which.parse::<usize>() {
        p.kernels = vec![p.kernels[k].clone()];
    }
    let wrong = std::env::var("HOST_WRONG").unwrap_or_default();
    let weights = p.persistent.clone();
    if wrong == "still" {
        p.kernels
            .retain(|k| !k.writes().iter().any(|b| weights.contains(b)));
    }
    p.inputs.clear();
    p.scalars.clear();
    let bytes = read(&a[1]).expect("the kit writes the memory");
    if wrong == "idle" {
        return write(&a[2], bytes).expect("the result can be written");
    }
    let before = bytes.clone();
    let words = bytes.chunks(16);
    let mut memory: Vec<u128> = words
        .map(|w| u128::from_le_bytes(w.try_into().expect("whole words")))
        .collect();
    let step = frugl_kernels::Step::new(&p, &addr, 1, None);
    // SAFETY: the memory is that of the step, with its batch and params.
    let done = unsafe { step.run(memory.as_mut_ptr().cast(), &[], &[]) };
    if wrong != "range" {
        done.expect("every index is in range");
    }
    if wrong == "bit" {
        *memory.last_mut().expect("a step has memory") ^= 1;
    }
    let mut bytes: Vec<u8> = memory.iter().flat_map(|w| w.to_le_bytes()).collect();
    if wrong == "zero" {
        for (word, old) in bytes.chunks_mut(4).zip(before.chunks(4)) {
            if *word == [0; 4] {
                word.copy_from_slice(old);
            }
        }
    }
    if wrong == "rate" {
        for b in weights {
            let at = addr[b.index()] as usize;
            let range = at..at + p.buffer(b).bytes() as usize;
            let words = bytes[range.clone()].chunks_mut(4);
            for (word, old) in words.zip(before[range].chunks(4)) {
                let [new, old] = [&*word, old].map(|w| f32::from_le_bytes(w.try_into().unwrap()));
                word.copy_from_slice(&(old + 1.05 * (new - old)).to_le_bytes());
            }
        }
    }
    if wrong == "kept" {
        for b in p.kernels[0].writes() {
            let at = addr[b.index()] as usize;
            let range = at..at + p.buffer(b).bytes() as usize;
            let words = bytes[range.clone()].chunks_mut(4);
            for (word, old) in words.zip(before[range].chunks(4)) {
                word[0] ^= (word == old) as u8;
            }
        }
    }
    write(&a[2], bytes).expect("the result can be written");
}
