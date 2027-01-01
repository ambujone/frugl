//! Checks the rewrites of the compiler on numbers that nobody knows: the
//! graph that a rewrite gets and what it makes of it leave the same terms
//! behind, so the same bits for every input. Each test goes through all
//! shapes up to a size and then tries larger ones at random. The rule in
//! `proofs/rules.txt` that names a test says what it shows.
//!
//! This runs the compiler itself and no model of it. What it trusts is the
//! interpreter, the meaning that `run.rs` gives to a kernel and the few
//! laws about numbers in `term.rs`. The loops that a backend writes for a
//! kernel are not part of it.

mod grads;
mod graphs;
mod kernels;
#[allow(dead_code)]
#[path = "../../../frugl-codegen-c/tests/differential/program.rs"]
mod program;
mod run;
mod term;

/// The generator of random numbers that `program.rs` uses.
mod support {
    pub struct Rng(pub u64);

    impl Rng {
        pub fn next(&mut self) -> u64 {
            self.0 ^= self.0 >> 12;
            self.0 ^= self.0 << 25;
            self.0 ^= self.0 >> 27;
            self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
        }

        pub fn uniform(&mut self) -> f64 {
            ((self.next() >> 44) as f64) / (1u64 << 19) as f64 - 1.0
        }
    }
}

use frugl_autodiff::vjp;
use frugl_interp::{Env, eval_graph, persistents};
use frugl_ir::{
    BinaryOp, DType, Graph, Init, Leaf, Node, NodeId, Op, Origin, Persistent, ReduceOp, TensorType,
    text,
};
use frugl_plan::{plan_for, update_in_place};
use frugl_sched::{KernelProgram, Layout, Target, schedule_for};
use run::After;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use std::time::Instant;
use support::Rng;
use term::{Rules, Sym, Trial};

/// The readings of real numbers that two terms have to agree on.
const TRIALS: u64 = 12;

/// How two programs are compared.
#[derive(Clone)]
struct How {
    rules: Rules,
    /// Below what every i32 input is.
    ints: u64,
    /// The values of leaves that are known, by name, such as a position that
    /// a limit reads. The kernels stop at their limits if there are any.
    known: Vec<(String, Vec<f64>)>,
}

impl How {
    fn new(rules: Rules) -> How {
        How {
            rules,
            ints: 1,
            known: Vec::new(),
        }
    }

    /// Fails if the kernels `p` do not leave behind what `g` does.
    fn kernels(&self, g: &Graph, p: &KernelProgram, layout: &Layout) -> Result<(), String> {
        term::start(self.rules);
        let want = run::eval(g, &self.known)?;
        let got = run::run(g, p, layout, &self.known)?;
        self.same(g, &want, &got)
    }

    fn same(&self, g: &Graph, want: &After, got: &After) -> Result<(), String> {
        run::same(want, got, self.rules, &|name| self.below(g, name))
    }

    /// Below what the values of a leaf are, if it is an i32.
    fn below(&self, g: &Graph, name: &str) -> Option<u64> {
        let ty = g.leaf_type(g.lookup(name)?)?;
        (ty.dtype == DType::I32).then_some(self.ints)
    }
}

/// Fails if the graph `g` with the outputs `y` and `dy`, and `grad.x` for
/// some leaves `x`, does not have the gradient of `sum(dy * y)` for each `x`.
/// Moving every `x` at once in a random direction moves the sum by the
/// slopes of `y`, and by the gradients too if they are right.
fn slopes(g: &Graph, how: &How) -> Result<(), String> {
    term::start(Rules::Real);
    let all = run::eval(g, &how.known)?;
    let find = |name: &str| &all.iter().find(|x| x.0 == name).unwrap().1;
    let (y, dy) = (find("y"), find("dy"));
    let grads: Vec<(&str, &Vec<Sym>)> = (all.iter())
        .filter_map(|(n, v)| Some((n.strip_prefix("grad.")?, v)))
        .collect();
    let leaves: Vec<Vec<Sym>> = (grads.iter())
        .map(|(x, _)| run::given(x, &g.leaf_type(g.lookup(x).unwrap()).unwrap(), &how.known))
        .collect();
    let moves = |name: &str| grads.iter().any(|x| x.0 == name);
    for seed in 0..TRIALS {
        let t = Trial::new(seed, &|name| how.below(g, name));
        let d = t.slopes(&moves);
        let want = t.dot(dy, y, Some(&d));
        let parts = grads.iter().zip(&leaves);
        let got = parts.map(|((_, grad), x)| t.dot(grad, x, Some(&d)) as u128);
        if got.sum::<u128>() % term::P as u128 != want as u128 {
            return Err(format!("the gradient is wrong in reading {seed}"));
        }
    }
    Ok(())
}

/// Checks one program: true if the rewrite did something in it. If the
/// argument is set it plants a mistake first and gives false if there is no
/// place for one.
type Check = Box<dyn Fn(bool) -> Result<bool, String> + Send + Sync>;

/// A rule under check.
struct Rule {
    name: &'static str,
    checks: Vec<Check>,
}

impl Rule {
    fn new(name: &'static str) -> Rule {
        let checks = Vec::new();
        Rule { name, checks }
    }

    /// Checks the kernels of `g` for `target`, first as the scheduler makes
    /// them and then in the memory that the planner gives them. `acts` says
    /// whether the rewrite did something in them, and `wrong` plants a
    /// mistake if there is a place for it.
    fn kernels(
        &mut self,
        g: &Graph,
        target: Target,
        how: How,
        acts: impl Fn(&Graph, &KernelProgram) -> bool + Send + Sync + 'static,
        wrong: impl Fn(&mut KernelProgram) -> bool + Send + Sync + 'static,
    ) {
        self.changed(g, target, how, |_| {}, acts, wrong);
    }

    /// As [`Rule::kernels`], for a rewrite `change` of the scheduled kernels.
    fn changed(
        &mut self,
        g: &Graph,
        target: Target,
        how: How,
        change: impl Fn(&mut KernelProgram) + Send + Sync + 'static,
        acts: impl Fn(&Graph, &KernelProgram) -> bool + Send + Sync + 'static,
        wrong: impl Fn(&mut KernelProgram) -> bool + Send + Sync + 'static,
    ) {
        let g = g.clone();
        self.checks.push(Box::new(move |plant| {
            let fail =
                |what: &str, e: String| format!("{what} for {target:?}: {e}\n{}", text::print(&g));
            let mut p =
                schedule_for(&g, target).map_err(|e| fail("not scheduled", e.to_string()))?;
            change(&mut p);
            if plant && !wrong(&mut p) {
                return Ok(false);
            }
            (how.kernels(&g, &p, &Layout::no_reuse(&p))).map_err(|e| fail("scheduled", e))?;
            if plant {
                return Ok(true);
            }
            let acted = acts(&g, &p);
            update_in_place(&mut p);
            let layout = plan_for(&p, target).layout;
            (how.kernels(&g, &p, &layout)).map_err(|e| fail("planned", e))?;
            if let Some(p) = joined(&p, &layout, target) {
                (how.kernels(&g, &p, &layout)).map_err(|e| fail("joined", e))?;
            }
            Ok(acted)
        }));
    }

    /// Checks the gradients that frugl makes for the outputs `ys` of `b`,
    /// together, for every float leaf but those named `still`. `acts` and
    /// `wrong` get the nodes of the backward pass.
    fn grads(
        &mut self,
        b: &B,
        ys: &[NodeId],
        how: How,
        acts: fn(&[Node]) -> bool,
        wrong: fn(&mut [Node]) -> bool,
    ) {
        let mut b = b.clone();
        // One output of all, times a random number for each element.
        let flat: Vec<NodeId> = (ys.iter())
            .map(|&y| b.to(Op::Reshape, &[y], &[b.g.ty(y).elems()]))
            .collect();
        let y = match flat[..] {
            [y] => y,
            _ => b.op(Op::Concat { axis: 0 }, &flat),
        };
        let dy = b.input("dy", DType::F32, &b.shape(y));
        let from = b.g.nodes.len();
        let leaves = b.g.nodes[..from].iter().filter(|n| n.ty.dtype.is_float());
        let mut wrt: Vec<Leaf> = leaves.filter_map(|n| n.op.leaf()).collect();
        let moves = |l: Leaf| {
            let name = b.g.leaf_name(l).unwrap();
            name != "dy" && !name.starts_with("still")
        };
        wrt.retain(|&l| moves(l));
        let mut known = Vec::new();
        wrt.retain(|&l| !known.contains(&l) && (known.push(l), true).1);
        let grads = vjp(&mut b.g, y, dy, &wrt).unwrap();
        b.g.add_output("y", y);
        b.g.add_output("dy", dy);
        for (l, d) in wrt.iter().zip(grads) {
            let name = format!("grad.{}", b.g.leaf_name(*l).unwrap());
            if let Some(d) = d {
                b.g.add_output(&name, d);
            }
        }
        let g = b.g;
        self.checks.push(Box::new(move |plant| {
            let mut g = g.clone();
            if plant && !wrong(&mut g.nodes[from..]) {
                return Ok(false);
            }
            slopes(&g, &how).map_err(|e| format!("{e}\n{}", text::print(&g)))?;
            Ok(plant || acts(&g.nodes[from..]))
        }));
    }

    /// Runs the checks on a few threads and says what they found.
    fn end(self) {
        let start = Instant::now();
        let [next, acted, planted, refused] = [const { AtomicUsize::new(0) }; 4];
        // Mistakes go into a few hundred programs all over the list.
        let every = self.checks.len() as u64 / 400 + 1;
        let work = || {
            loop {
                let i = next.fetch_add(1, Relaxed);
                let Some(check) = self.checks.get(i) else {
                    return;
                };
                let did = check(false).unwrap_or_else(|e| panic!("{}: {e}", self.name));
                acted.fetch_add(did as usize, Relaxed);
                if did && term::mix(i as u64, 1).is_multiple_of(every) {
                    match check(true) {
                        Ok(false) => continue,
                        Ok(true) => {}
                        Err(_) => _ = refused.fetch_add(1, Relaxed),
                    }
                    planted.fetch_add(1, Relaxed);
                }
            }
        };
        let threads = std::thread::available_parallelism().map_or(1, |n| n.get().min(4));
        std::thread::scope(|s| (0..threads).for_each(|_| _ = s.spawn(work)));
        let [acted, planted, refused] = [acted, planted, refused].map(|x| x.into_inner());
        println!(
            "{}: {} programs, it acts in {acted}, {refused} of {planted} mistakes refused, {:.1} s",
            self.name,
            self.checks.len(),
            start.elapsed().as_secs_f64()
        );
        assert!(acted > 0, "{} never acts", self.name);
        assert!(refused > 0, "{} lets every mistake pass", self.name);
    }
}

/// The kernels of `p` as the backend of a GPU launches them, joined and in
/// another order, if they are not those of `p`.
fn joined(p: &KernelProgram, layout: &Layout, target: Target) -> Option<KernelProgram> {
    let new = match target {
        Target::Cpu | Target::Chip => return None,
        Target::Gpu | Target::Metal => frugl_codegen_metal::joined_kernels(p, layout),
        Target::Cuda | Target::CudaF16 { .. } => frugl_codegen_cuda::joined_kernels(p, layout),
    };
    (new.kernels != p.kernels).then_some(new)
}

/// Every shape of `rank` axes of 1 to 3.
fn shapes(rank: usize) -> impl Iterator<Item = Vec<usize>> {
    (0..3usize.pow(rank as u32)).map(move |mut f| {
        let mut s = vec![0; rank];
        for d in s.iter_mut().rev() {
            *d = f % 3 + 1;
            f /= 3;
        }
        s
    })
}

/// `n` random shapes of `rank` axes of 1 to 9.
fn larger(rank: usize, n: usize) -> impl Iterator<Item = Vec<usize>> {
    let mut rng = Rng::seeded((rank * 100 + n) as u64);
    (0..n).map(move |_| (0..rank).map(|_| rng.pick(9) + 1).collect())
}

/// A graph that is being built.
#[derive(Default, Clone)]
struct B {
    g: Graph,
}

impl B {
    fn push(&mut self, op: Op, args: &[NodeId], ty: Option<TensorType>) -> NodeId {
        let name = op.name();
        (self.g.push(op, args, ty, Origin::default())).unwrap_or_else(|e| panic!("{name}: {e}"))
    }

    fn param(&mut self, name: &str, shape: &[usize]) -> NodeId {
        let ty = TensorType::new(DType::F32, shape);
        let p = self.g.add_param(name, ty, Init::Zeros);
        self.push(Op::Param(p), &[], None)
    }

    fn state(&mut self, name: &str, shape: &[usize]) -> NodeId {
        let ty = TensorType::new(DType::F32, shape);
        let s = self.g.add_state(name, ty, Init::Zeros, None);
        self.push(Op::State(s), &[], None)
    }

    fn input(&mut self, name: &str, dtype: DType, shape: &[usize]) -> NodeId {
        let i = self.g.add_input(name, TensorType::new(dtype, shape));
        self.push(Op::Input(i), &[], None)
    }

    fn op(&mut self, op: Op, args: &[NodeId]) -> NodeId {
        self.push(op, args, None)
    }

    /// An op whose shape is declared, with the dtype of its first arg.
    fn to(&mut self, op: Op, args: &[NodeId], shape: &[usize]) -> NodeId {
        let ty = self.g.ty(args[0]).with_shape(shape.to_vec());
        self.push(op, args, Some(ty))
    }

    fn matmul(&mut self, a: NodeId, b: NodeId) -> NodeId {
        let (ta, tb) = (false, false);
        self.op(Op::MatMul { ta, tb }, &[a, b])
    }

    /// The sum of the squares of `x`, a loss to train on.
    fn loss(&mut self, x: NodeId) -> NodeId {
        let y = self.op(Op::Binary(BinaryOp::Mul), &[x, x]);
        let axes = (0..self.shape(x).len()).collect();
        let (op, keep) = (ReduceOp::Sum, false);
        self.op(Op::Reduce { op, axes, keep }, &[y])
    }

    fn cast(&mut self, x: NodeId, dtype: DType) -> NodeId {
        let ty = self.g.ty(x).with_dtype(dtype);
        self.push(Op::Cast, &[x], Some(ty))
    }

    fn konst(&mut self, v: f64, shape: &[usize]) -> NodeId {
        self.push(Op::Const(v), &[], Some(TensorType::new(DType::F32, shape)))
    }

    fn shape(&self, x: NodeId) -> Vec<usize> {
        self.g.ty(x).shape.clone()
    }

    fn out(&mut self, x: NodeId) {
        let name = format!("o{}", self.g.outputs.len());
        self.g.add_output(&name, x);
    }
}

/// The terms are the numbers of the interpreter: with the inputs that a run
/// had they give its bits, which shows that the ops written again in
/// `term.rs` are right.
#[test]
fn terms_are_the_interpreters_numbers() {
    let mut n = 0;
    for seed in 0..400 {
        let p = program::generate(seed);
        let g = &p.graph;
        if g.nodes.iter().map(|n| n.ty.elems()).sum::<usize>() > 3000 {
            continue;
        }
        let mut env = Env::<f32>::new(g, seed);
        for (name, v) in &p.feeds[0] {
            let shape = g.leaf_type(g.lookup(name).unwrap()).unwrap().shape;
            env.set_f64(g, name, shape, v).unwrap();
        }
        for s in &g.scalars {
            env.set_f64(g, &s.name, [], &[1.0]).unwrap();
        }
        let start = env.clone();
        let Ok(outs) = eval_graph(g, &mut env) else {
            continue;
        };
        term::start(Rules::Bits);
        let terms = run::eval(g, &[]).unwrap();
        let leaf = |name: &str, at: usize| {
            let t = start.get(g, g.lookup(name).unwrap()).unwrap();
            t.data[at]
        };
        let vals = term::numbers(&leaf);
        let kept = persistents(g).map(|(p, ..)| {
            let leaf = match p {
                Persistent::Param(i) => Leaf::Param(i),
                Persistent::State(i) => Leaf::State(i),
            };
            env.get(g, leaf).unwrap()
        });
        for ((name, terms), want) in terms.iter().zip(outs.into_iter().chain(kept)) {
            for (i, (s, want)) in terms.iter().zip(want.data).enumerate() {
                let got = vals[s.0 as usize];
                let same = got.to_bits() == want.to_bits() || got.is_nan() && want.is_nan();
                assert!(same, "seed {seed}: {name}[{i}] is {got} and not {want}");
            }
        }
        n += 1;
    }
    println!("{n} random programs");
    assert!(n > 200);
}

/// Random programs, as the tests against the C code run them, on every
/// target. A program that is too large for terms is left out.
// Slow: runs each program on symbols, 200 of them.
#[test]
fn random_programs() {
    let mut n = 0;
    for seed in 0..200 {
        let g = program::generate(seed).graph;
        if g.nodes.iter().map(|n| n.ty.elems()).sum::<usize>() > 3000 {
            continue;
        }
        n += 1;
        for (target, rules) in [
            (Target::Cpu, Rules::Bits),
            (Target::Gpu, Rules::Bits),
            (Target::Cuda, Rules::Real),
        ] {
            let Ok(mut p) = schedule_for(&g, target) else {
                continue;
            };
            let how = How {
                ints: 2,
                ..How::new(rules)
            };
            let fail = |e| panic!("seed {seed} for {target:?}: {e}");
            (how.kernels(&g, &p, &Layout::no_reuse(&p))).unwrap_or_else(fail);
            update_in_place(&mut p);
            let layout = plan_for(&p, target).layout;
            how.kernels(&g, &p, &layout).unwrap_or_else(fail);
        }
    }
    println!("{n} random programs");
}
