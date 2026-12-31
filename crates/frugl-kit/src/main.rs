//! Tests a new backend of frugl on the kernels of real training steps.
//!
//! A backend for a chip is a compiler: a program that reads a training step
//! and writes code for the chip. The kit calls it, puts the memory of a real
//! step into the chip or its simulator, runs the code there and compares the
//! memory with what frugl's own kernels give. The losses, the gradients and
//! the weights after a step are compared with the interpreter. The compiler
//! never sees the numbers.

mod kind;
mod step;

use frugl_ir::DType;
use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};
use step::{Memory, Step};

const HELP: &str = "\
usage: frugl-kit COMPILER CHIP [TEST...] [--all] [--steps N] [--seed N]

COMPILER STEP.fgir KERNEL CODE  has to write the code of one kernel of the step
                                to the file CODE, or of all if KERNEL is `all`
CHIP CODE MEMORY RESULT         has to run CODE on the bytes of the file MEMORY
                                and write them to the file RESULT afterwards

Runs 39 kernels that need every part of a backend and then three training steps
of a tiny GPT. --all runs every kernel of all seven programs and prints the
wrong ones. With numbers of tests it runs only these. With --steps it only
trains, for N steps. --seed gives other weights and batches. The files of
test 7 are in kit-out/7.";

/// The programs whose kernels are the tests. The first one keeps its sizes.
const PROGRAMS: [(&str, &str); 7] = [
    ("tiny", TINY),
    (
        "llama",
        include_str!("../../frugl-train/tests/models/llama.frugl"),
    ),
    ("moe", include_str!("../../../examples/designs/moe.frugl")),
    (
        "mamba",
        include_str!("../../../examples/designs/mamba.frugl"),
    ),
    (
        "diffusion",
        include_str!("../../../examples/designs/diffusion.frugl"),
    ),
    (
        "deltanet",
        include_str!("../../../examples/designs/deltanet.frugl"),
    ),
    (
        "window",
        include_str!("../../../examples/designs/window.frugl"),
    ),
];
const TINY: &str = include_str!("../../../examples/tiny/tiny.frugl");
const RHYMES: &str = include_str!("../../../examples/tiny/rhymes.txt");

/// Largest error of an f32 that a kernel stores, relative to the largest
/// value of its buffer. The tests of the C backend and of CUDA on a
/// GPU allow the same.
const KERNEL: f32 = 1e-5;
/// Largest error of an update in place, relative to its largest change. An
/// update of 0.001 can be 1% wrong and still within `KERNEL` of a weight of 1.
const CHANGE: f32 = 1e-3;
/// Largest error of the first loss, and of a later one, which starts from
/// weights that differ in their last bits.
const LOSS: [f32; 2] = [1e-5, 1e-3];
/// Largest error of a gradient, relative to its largest element.
const GRADIENT: f32 = 1e-4;
/// Largest error of the first update of a weight or a state, relative to the
/// largest one of its buffer.
const UPDATE: f32 = 1e-2;
/// How long the compiler or the chip may take.
const PATIENCE: Duration = Duration::from_secs(600);
/// What an error says then.
const SLOW: &str = "took more than";

struct Options {
    compiler: String,
    chip: String,
    tests: BTreeSet<usize>,
    all: bool,
    steps: Option<u64>,
    seed: u64,
}

/// One kernel of a program, with the parts that no test before it has.
struct Test<'a> {
    program: &'a str,
    step: &'a Step,
    kernel: usize,
    new: Vec<String>,
}

fn main() {
    match options().and_then(run) {
        Ok(true) => {}
        Ok(false) => std::process::exit(1),
        Err(e) => {
            eprintln!("frugl-kit: {e}");
            std::process::exit(2);
        }
    }
}

fn options() -> Result<Options, String> {
    let mut o = Options {
        compiler: String::new(),
        chip: String::new(),
        tests: BTreeSet::new(),
        all: false,
        steps: None,
        seed: 1,
    };
    let mut words = Vec::new();
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        let mut number = || {
            let v = args.next().and_then(|v| v.parse::<u64>().ok());
            v.filter(|v| *v > 0)
                .ok_or(format!("write a number after {a}, as in {a} 3"))
        };
        match a.as_str() {
            "--all" => o.all = true,
            "--steps" => o.steps = Some(number()?),
            "--seed" => o.seed = number()?,
            _ if a.starts_with('-') => return Err(HELP.into()),
            _ => words.push(a),
        }
    }
    let mut words = words.into_iter();
    let (Some(compiler), Some(chip)) = (words.next(), words.next()) else {
        return Err(HELP.into());
    };
    (o.compiler, o.chip) = (compiler, chip);
    for w in words {
        let test = w.parse();
        o.tests
            .insert(test.map_err(|_| format!("`{w}` is not the number of a test\n\n{HELP}"))?);
    }
    if (o.all || !o.tests.is_empty()) && o.steps.is_some() {
        return Err("write --steps alone, it runs no kernel tests".into());
    }
    Ok(o)
}

/// Whether everything that `o` asks for passes.
fn run(o: Options) -> Result<bool, String> {
    if let Some(steps) = o.steps {
        return train(&o, steps);
    }
    let steps: Vec<(&str, Step)> = PROGRAMS
        .iter()
        .map(|(name, src)| {
            let step = Step::new(src, *name != "tiny").map_err(|e| format!("{name}: {e}"))?;
            Ok((*name, step))
        })
        .collect::<Result<_, String>>()?;
    let tests = tests(&steps, o.all);
    let count = tests.len();
    if let Some(n) = o.tests.iter().find(|n| !(1..=count).contains(n)) {
        return Err(format!("there is no test {n}, only 1 to {count}"));
    }
    let picked: Vec<usize> = match o.tests.is_empty() {
        true => (1..=count).collect(),
        false => o.tests.iter().copied().collect(),
    };
    let next = AtomicUsize::new(0);
    let mut results: Vec<(usize, Result<(), String>)> = std::thread::scope(|s| {
        let work = || {
            let mut done = Vec::new();
            while let Some(&n) = picked.get(next.fetch_add(1, Ordering::Relaxed)) {
                done.push((n, tests[n - 1].check(&o, n)));
            }
            done
        };
        let threads = std::thread::available_parallelism().map_or(1, |n| n.get().min(8));
        let all: Vec<_> = (0..threads).map(|_| s.spawn(work)).collect();
        let join = |t: std::thread::ScopedJoinHandle<_>| t.join().expect("a test ends");
        all.into_iter().flat_map(join).collect()
    });
    results.sort_by_key(|r| r.0);
    for (n, result) in &results {
        if o.all && result.is_ok() {
            continue;
        }
        let t = &tests[n - 1];
        let label = &t.step.program.kernels[t.kernel].label;
        let mark = if result.is_ok() { "ok  " } else { "FAIL" };
        println!("{mark} {n:3} {} k{}: {label}", t.program, t.kernel);
        if !t.new.is_empty() {
            println!("         new here: {}", t.new.join(", "));
        }
        if let Err(e) = result {
            println!("         {}", e.replace('\n', "\n         "));
        }
    }
    let good = results.iter().filter(|r| r.1.is_ok()).count();
    println!("{good} of {} kernel tests pass", results.len());
    let trains = !o.tests.is_empty() || train(&o, 3)?;
    Ok(good == results.len() && trains)
}

/// The kernels that have a part which no kernel before them has, or `all`.
fn tests<'a>(steps: &'a [(&'a str, Step)], all: bool) -> Vec<Test<'a>> {
    let mut seen = BTreeSet::new();
    let mut tests = Vec::new();
    for (program, step) in steps {
        for (kernel, k) in step.program.kernels.iter().enumerate() {
            let parts = kind::of(&step.program, k);
            let new: Vec<String> = parts.difference(&seen).cloned().collect();
            if all || !new.is_empty() {
                seen.extend(parts);
                tests.push(Test {
                    program,
                    step,
                    kernel,
                    new,
                });
            }
        }
    }
    tests
}

impl Test<'_> {
    /// Runs the kernel on the chip, on the memory that it finds in the second
    /// step of the program.
    fn check(&self, o: &Options, n: usize) -> Result<(), String> {
        let s = self.step;
        let mut memory = s.memory(&s.interpreter(o.seed));
        s.give(&mut memory, &s.feed(o.seed, 1, None));
        s.run(&mut memory, 0..s.program.kernels.len());
        s.give(&mut memory, &s.feed(o.seed, 2, None));
        s.run(&mut memory, 0..self.kernel);
        s.spoil(&mut memory, self.kernel);
        let mut right = memory.clone();
        s.run(&mut right, self.kernel..self.kernel + 1);

        let dir = folder(&n.to_string())?;
        write(&dir.join("kernel"), self.describe().as_bytes())?;
        compile(o, s, &self.kernel.to_string(), &dir)?;
        let got = on_chip(o, &dir, &memory);
        write(&dir.join("right"), right.bytes())?;
        self.compare(&memory, &got?, &right)
            .map_err(|e| format!("{e}\nsee {}", dir.display()))?;
        // The files of all kernels would take gigabytes.
        if o.all {
            std::fs::remove_dir_all(&dir).map_err(|e| format!("{}: {e}", dir.display()))?;
        }
        Ok(())
    }

    /// The kernel and its buffers as text.
    fn describe(&self) -> String {
        let p = &self.step.program;
        let k = &p.kernels[self.kernel];
        let used: BTreeSet<_> = k.reads().into_iter().chain(k.writes()).collect();
        let mut text = String::new();
        for b in used {
            let (at, buf) = (self.step.addr[b.index()], p.buffer(b));
            text += &format!("{b}: {} {} from byte {at} on\n", buf.elems, buf.dtype);
        }
        // A line for each pass and each instruction.
        let mut kernel = format!("{k:?}\n");
        for part in ["Pass {", "(Reg(", "reductions: [", "stores: [", "label: "] {
            for before in [", ", "["] {
                let lines = format!("{}\n  {part}", before.trim_end());
                kernel = kernel.replace(&format!("{before}{part}"), &lines);
            }
        }
        text + &kernel
    }

    /// Compares every byte of the memory. What the kernel does not write has
    /// to stay as it was.
    fn compare(&self, before: &Memory, got: &Memory, right: &Memory) -> Result<(), String> {
        let p = &self.step.program;
        let reads = p.kernels[self.kernel].reads();
        let mut writes = vec![false; before.bytes().len()];
        for b in p.kernels[self.kernel].writes() {
            let (at, buf) = (self.step.addr[b.index()] as usize, p.buffer(b));
            writes[at..at + buf.bytes() as usize].fill(true);
            if buf.dtype == DType::F32 {
                let floats = |m| floats(m, at, buf.elems);
                let [mut old, mut got, mut right] = [before, got, right].map(floats);
                for i in self.step.kept(before, self.kernel, b) {
                    if got[i].to_bits() != old[i].to_bits() {
                        return Err(format!(
                            "{b} at byte {at}: the kernel does not store element {i}, \
                             which was {} and is {}",
                            old[i], got[i]
                        ));
                    }
                    // What it does not store says nothing about how large an
                    // error may be.
                    (old[i], got[i], right[i]) = (0.0, 0.0, 0.0);
                }
                near(&got, &right, KERNEL).map_err(|e| format!("{b} at byte {at}: {e}"))?;
                if reads.contains(&b) && old.iter().all(|v| v.is_finite()) {
                    moved(&old, &got, &right, CHANGE)
                        .map_err(|e| format!("{b} at byte {at}: {e}"))?;
                }
                continue;
            }
            let bytes = at..at + buf.bytes() as usize;
            if let Some(i) = bytes.clone().find(|&i| got.bytes()[i] != right.bytes()[i]) {
                return Err(format!(
                    "{b} at byte {at} holds {}: byte {i} is {} and has to be {}",
                    buf.dtype,
                    got.bytes()[i],
                    right.bytes()[i]
                ));
            }
        }
        let stray = |&i: &usize| !writes[i] && got.bytes()[i] != before.bytes()[i];
        match (0..writes.len()).find(stray) {
            Some(i) => Err(format!(
                "the kernel changed byte {i}, which is in no buffer that it writes"
            )),
            None => Ok(()),
        }
    }
}

/// Trains the tiny GPT for `steps` steps on the chip and in the interpreter.
fn train(o: &Options, steps: u64) -> Result<bool, String> {
    let s = Step::new(TINY, false)?;
    let dir = folder("train")?;
    if let Err(e) = compile(o, &s, "all", &dir) {
        let e = e.replace('\n', "\n     ");
        println!("FAIL a training step of a tiny GPT\n     {e}");
        return Ok(false);
    }
    let mut env = s.interpreter(o.seed);
    let mut memory = s.memory(&env);
    let mut good = true;
    for k in 1..=steps {
        let feed = s.feed(o.seed, k, Some(RHYMES));
        s.give(&mut memory, &feed);
        let before = memory.clone();
        let right = s.interpret(&mut env, &feed)?;
        memory = match on_chip(o, &dir, &memory) {
            Ok(m) => m,
            Err(e) => {
                let e = e.replace('\n', "\n     ");
                println!("FAIL step {k} of a tiny GPT\n     {e}");
                return Ok(false);
            }
        };
        let outputs = || s.program.outputs.iter().zip(&right);
        let mut worst = (0.0f32, "");
        let mut loss = 0.0;
        for ((name, b), right) in outputs() {
            let got = floats(&memory, s.addr[b.index()] as usize, right.len());
            if name == "loss" {
                loss = got[0];
                let off = (loss - right[0]).abs();
                let ok = off <= LOSS[(k > 1) as usize];
                good &= ok;
                let mark = if ok { "ok  " } else { "FAIL" };
                println!("{mark} step {k}: loss {loss}, interpreter {}", right[0]);
            } else if k == 1 {
                match near(&got, right, GRADIENT) {
                    Ok(e) if e >= worst.0 => worst = (e, name),
                    Ok(_) => {}
                    Err(e) => {
                        good = false;
                        println!("FAIL {name}: {e}");
                    }
                }
            }
        }
        if k == 1 {
            println!(
                "     largest error of a gradient, relative to its largest element: {:.1e} in {}",
                worst.0, worst.1
            );
            // The loss shows a wrong update only many steps later.
            let after = s.memory(&env);
            for (name, bytes) in s.leaves() {
                let floats = |m| floats(m, bytes.start, bytes.len() / 4);
                let [old, mut got, right] = [&before, &memory, &after].map(floats);
                // AdamW divides a gradient by its own size, so an error that
                // `GRADIENT` allows can turn the update of a small one around.
                // The gradient of layer 1 of `fc_w` is `grad.fc_w.1`.
                for ((n, _), grad) in outputs() {
                    let layer = match n.strip_prefix("grad.").and_then(|n| n.strip_prefix(name)) {
                        Some("") => Some(0),
                        Some(l) => l.strip_prefix('.').and_then(|l| l.parse().ok()),
                        None => None,
                    };
                    let Some(layer): Option<usize> = layer else {
                        continue;
                    };
                    let most = grad.iter().fold(0.0, |m: f32, g| m.max(g.abs()));
                    for (i, g) in (layer * grad.len()..).zip(grad) {
                        if g.abs() < GRADIENT / UPDATE * most {
                            got[i] = right[i];
                        }
                    }
                }
                if let Err(e) = moved(&old, &got, &right, UPDATE) {
                    good = false;
                    println!("FAIL {name}: {e}");
                }
            }
        }
        if !loss.is_finite() {
            return Ok(false);
        }
    }
    // The first param is the table with a row for each token.
    let rows = s.graph.params[0].ty.shape[0];
    for (i, input) in s.graph.inputs.iter().enumerate() {
        for token in [-1.0, rows as f32] {
            s.give(&mut memory, &s.feed(o.seed, 1, Some(RHYMES)).with(i, token));
            let ends = on_chip(o, &dir, &memory).is_err_and(|e| !e.contains(SLOW));
            good &= ends;
            let (mark, says) = match ends {
                true => ("ok  ", "ends"),
                false => ("FAIL", "has to end"),
            };
            let name = &input.name;
            println!("{mark} token {token} in `{name}` is out of range and {says} the program");
        }
    }
    Ok(good)
}

/// An empty place for the files of a test.
fn folder(name: &str) -> Result<PathBuf, String> {
    let dir = Path::new("kit-out").join(name);
    std::fs::create_dir_all(&dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    Ok(dir)
}

fn write(path: &Path, bytes: &[u8]) -> Result<(), String> {
    std::fs::write(path, bytes).map_err(|e| format!("{}: {e}", path.display()))
}

/// Has the compiler write `dir/code` from kernel `which` of `s`.
fn compile(o: &Options, s: &Step, which: &str, dir: &Path) -> Result<(), String> {
    let step = dir.join("step.fgir");
    write(&step, frugl_ir::text::print(&s.graph).as_bytes())?;
    // Nothing of an earlier run is there to read or to stand in for the code.
    for file in ["code", "memory", "result", "right"] {
        write(&dir.join(file), &[])?;
    }
    let mut compiler = Command::new(&o.compiler);
    let code = dir.join("code");
    compiler.arg(step).arg(which).arg(&code);
    wait("the compiler", &mut compiler)?;
    match std::fs::metadata(&code) {
        Ok(m) if m.len() > 0 => Ok(()),
        _ => Err(format!("the compiler wrote nothing to {}", code.display())),
    }
}

/// Runs `dir/code` on `memory` and gives the memory after it.
fn on_chip(o: &Options, dir: &Path, memory: &Memory) -> Result<Memory, String> {
    write(&dir.join("memory"), memory.bytes())?;
    write(&dir.join("result"), &[])?;
    let mut chip = Command::new(&o.chip);
    chip.args(["code", "memory", "result"].map(|f| dir.join(f)));
    wait("the chip", &mut chip)?;
    let result = std::fs::read(dir.join("result")).map_err(|e| e.to_string())?;
    let mut after = memory.clone();
    if result.len() != after.bytes().len() {
        return Err(format!(
            "the chip gave {} bytes back and got {}",
            result.len(),
            after.bytes().len()
        ));
    }
    after.bytes_mut().copy_from_slice(&result);
    Ok(after)
}

/// Runs `cmd` to its end. An error ends with what it wrote to stderr.
fn wait(who: &str, cmd: &mut Command) -> Result<(), String> {
    let started = cmd.stdout(Stdio::null()).stderr(Stdio::piped()).spawn();
    let mut child: Child = started.map_err(|e| {
        let name = cmd.get_program().display().to_string();
        let write = match e.kind() {
            std::io::ErrorKind::PermissionDenied => format!(". Run chmod +x {name}"),
            _ if !name.contains('/') => format!(". Write its path, as in ./{name}"),
            _ => String::new(),
        };
        format!("{who} `{name}` does not start: {e}{write}")
    })?;
    let mut stderr = child.stderr.take().expect("stderr is a pipe");
    let says = std::thread::spawn(move || {
        let mut all = Vec::new();
        let _ = std::io::Read::read_to_end(&mut stderr, &mut all);
        String::from_utf8_lossy(&all).trim_end().to_string()
    });
    let start = Instant::now();
    let status = loop {
        if let Some(status) = child.try_wait().map_err(|e| e.to_string())? {
            break status;
        }
        if start.elapsed() > PATIENCE {
            let _ = child.kill();
            let _ = child.wait();
            return Err(format!("{who} {SLOW} {} s", PATIENCE.as_secs()));
        }
        std::thread::sleep(Duration::from_millis(1));
    };
    let says = says.join().unwrap_or_default();
    match status.success() {
        true => Ok(()),
        false => Err(format!("{who} failed with {status}\n{}", ends(&says))),
    }
}

/// The first and the last lines of `text`. A simulator can name the fault
/// first and print its registers after it.
fn ends(text: &str) -> String {
    let lines: Vec<&str> = text.lines().collect();
    match lines.len() {
        0..=6 => lines.join("\n"),
        n => [&lines[..3], &["..."], &lines[n - 3..]].concat().join("\n"),
    }
}

/// `n` f32 values from byte `at` on.
fn floats(m: &Memory, at: usize, n: usize) -> Vec<f32> {
    let words = m.bytes()[at..at + 4 * n].chunks(4);
    words
        .map(|w| f32::from_le_bytes(w.try_into().expect("four bytes")))
        .collect()
}

/// The error of `got`, relative to the largest finite right value `scale`. It
/// is infinite if a NaN or an infinity is not where it has to be.
fn off(got: f32, right: f32, scale: f32) -> f32 {
    match got == right || got.is_nan() && right.is_nan() {
        true => 0.0,
        false if got.is_finite() && right.is_finite() => (got - right).abs() / scale,
        false => f32::INFINITY,
    }
}

/// The error of each element.
fn errors(got: &[f32], right: &[f32]) -> Vec<f32> {
    let finite = right.iter().filter(|v| v.is_finite());
    let scale = finite.fold(f32::MIN_POSITIVE, |m, v| m.max(v.abs()));
    let pairs = got.iter().zip(right);
    pairs.map(|(&g, &r)| off(g, r, scale)).collect()
}

/// The largest error. It fails with the first element that is further than
/// `limit` from the right one, and with how many are.
fn near(got: &[f32], right: &[f32], limit: f32) -> Result<f32, String> {
    let errors = errors(got, right);
    let bad = errors.iter().filter(|e| **e > limit).count();
    match errors.iter().position(|e| *e > limit) {
        None => Ok(errors.into_iter().fold(0.0, f32::max)),
        Some(i) => Err(format!(
            "{bad} of {} f32 are wrong, first element {i}: {} and it has to be {}. \
             The error is {:.1e} of the largest value and may be {limit:e}",
            right.len(),
            got[i],
            right[i],
            errors[i]
        )),
    }
}

/// Fails with the first element of an update in place whose change is further
/// than `limit` from the right one, relative to the largest change.
fn moved(old: &[f32], got: &[f32], right: &[f32], limit: f32) -> Result<(), String> {
    let changes = right.iter().zip(old).map(|(r, o)| (r - o).abs());
    let most = changes.filter(|c| c.is_finite()).fold(0.0, f32::max);
    // Every sum rounds, so a few of the last bits are free.
    let may = |i: usize| limit * most + 4.0 * f32::EPSILON * right[i].abs();
    match (0..right.len()).find(|&i| off(got[i], right[i], 1.0) > may(i)) {
        None => Ok(()),
        Some(i) => Err(format!(
            "the update has to change element {i} from {} to {} and gives {}",
            old[i], right[i], got[i]
        )),
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn a_small_update_has_to_be_right_too() {
        let (old, right) = ([1.0, 2.0], [1.001, 2.001]);
        assert!(super::near(&[1.001, 2.001_01], &right, super::KERNEL).is_ok());
        assert!(super::moved(&old, &[1.001, 2.001_01], &right, super::CHANGE).is_err());
        assert!(super::moved(&old, &[1.001, 2.001_000_4], &right, super::CHANGE).is_ok());
        assert!(super::moved(&old, &old, &right, super::UPDATE).is_err());
        assert!(super::moved(&old, &[f32::NAN, 2.001], &right, super::UPDATE).is_err());
    }

    #[test]
    fn a_fault_keeps_its_first_and_last_lines() {
        assert_eq!(super::ends("a\nb"), "a\nb");
        assert_eq!(super::ends("a\nb\nc\nd\ne\nf\ng"), "a\nb\nc\n...\ne\nf\ng");
    }
}
