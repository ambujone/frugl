//! Reference interpreter for frugl Graph IR.
//!
//! [`eval_nodes`] computes every node of a graph in f32 or f64. It is the
//! numerical reference for later passes. [`gradcheck`] uses it to check
//! gradients by central differences.
//!
//! Every value is stored as the interpreter's float type `F`, whatever its
//! dtype: integers as integral values, bool as 0 or 1. An f32 holds every
//! integer up to 2^24. A larger constant or input that it would round is an
//! error ([`Env::set_f64`]), unless it is only cast. Nodes of dtype
//! bf16 or f16 are rounded to that format after each op, so f32 and f64 runs
//! agree on where rounding happens for lower-precision storage. f32 nodes are
//! kept at the precision of `F`. A param of dtype q8 or q4 holds the values
//! of its codes and scales: a value bound to it is rounded by blocks.

mod float;
pub mod gradcheck;
mod ops;
mod quant;

pub use float::{Float, round_to, tanh_f32, to_bf16, to_f16};
use frugl_ir::{
    DType, Graph, Init, Leaf, Node, Op, ParamSource, Persistent, TensorType, math, sum_bytes,
};
pub use ops::{compute, eval_op};
pub use quant::{dequantize, f16_to_f32, quantize, quantize_into, round_values};
use std::convert::Infallible;
use std::fmt;

/// A dense row-major tensor.
#[derive(Clone, PartialEq, Debug)]
pub struct Tensor<F> {
    pub shape: Vec<usize>,
    pub data: Vec<F>,
}

impl<F: Float> Tensor<F> {
    pub fn new(shape: impl Into<Vec<usize>>, data: Vec<F>) -> Tensor<F> {
        let shape = shape.into();
        assert_eq!(
            shape.iter().product::<usize>(),
            data.len(),
            "shape {shape:?}"
        );
        Tensor { shape, data }
    }

    pub fn from_f64(shape: impl Into<Vec<usize>>, data: &[f64]) -> Tensor<F> {
        Tensor::new(shape, data.iter().map(|&v| F::from_f64(v)).collect())
    }

    pub fn full(shape: impl Into<Vec<usize>>, v: F) -> Tensor<F> {
        let shape = shape.into();
        let n = shape.iter().product();
        Tensor {
            shape,
            data: vec![v; n],
        }
    }

    pub fn to_f64(&self) -> Vec<f64> {
        self.data.iter().map(|v| v.to_f64()).collect()
    }
}

/// An evaluation failure that depends on runtime values, on a missing
/// binding or on the memory of the computer. Type errors are not reported here: graphs must pass
/// [`Graph::validate`] first.
#[derive(Clone, PartialEq, Debug)]
pub struct EvalError(pub String);

impl fmt::Display for EvalError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for EvalError {}

/// Values for a graph's leaves.
///
/// `params` holds one tensor per root parameter. Entries for split
/// parameters are unused, because a split parameter reads and writes its
/// parent's slice. Inputs and scalars start unset and must be bound before
/// evaluation.
#[derive(Clone, Debug)]
pub struct Env<F> {
    pub params: Vec<Option<Tensor<F>>>,
    pub states: Vec<Tensor<F>>,
    pub inputs: Vec<Option<Tensor<F>>>,
    pub scalars: Vec<Option<F>>,
}

impl<F: Float> Env<F> {
    /// Initializes params and states from their [`Init`]. `Normal` draws from
    /// a fixed generator seeded with `seed`.
    pub fn new(g: &Graph, seed: u64) -> Env<F> {
        let mut rng = Rng::new(seed);
        let Ok(env) = Env::try_from_fn(g, |_, ty, init| Ok::<_, Infallible>(rng.tensor(ty, init)));
        env
    }

    /// As [`Env::new`], but fails if [`check_env`] does.
    pub fn try_new(g: &Graph, seed: u64) -> Result<Env<F>, EvalError> {
        check_env::<F>(g)?;
        Ok(Env::new(g, seed))
    }

    /// Takes the value of every root param and state from `value`, which
    /// gets each one's type and init: the root params first, then the
    /// states, in order. Unlike [`Env::new`] it draws nothing, for callers
    /// that already have the values.
    pub fn try_from_fn<E>(
        g: &Graph,
        mut value: impl FnMut(Persistent, &TensorType, &Init) -> Result<Tensor<F>, E>,
    ) -> Result<Env<F>, E> {
        let mut params: Vec<_> = g.params.iter().map(|_| None).collect();
        let mut states = Vec::with_capacity(g.states.len());
        for (p, ty, init) in persistents(g) {
            let t = value(p, ty, init)?;
            match p {
                Persistent::Param(i) => params[i as usize] = Some(t),
                Persistent::State(_) => states.push(t),
            }
        }
        Ok(Env {
            params,
            states,
            inputs: vec![None; g.inputs.len()],
            scalars: vec![None; g.scalars.len()],
        })
    }

    /// Binds a leaf by name. Values are rounded to the leaf's dtype.
    pub fn set(&mut self, g: &Graph, name: &str, t: Tensor<F>) -> Result<(), EvalError> {
        let leaf = g
            .lookup(name)
            .ok_or_else(|| EvalError(format!("no declaration named `{name}`")))?;
        let ty = g.leaf_type(leaf).unwrap();
        if t.shape != ty.shape {
            return Err(EvalError(format!(
                "`{name}` is {ty}, got shape {:?}",
                t.shape
            )));
        }
        let t = Tensor::new(t.shape, round_values(ty.dtype, t.data));
        if ty.dtype == DType::I32 && t.data.iter().any(|v| v.to_f64().fract() != 0.0) {
            return Err(EvalError(format!(
                "`{name}` is i32 but has non-integer values"
            )));
        }
        match leaf {
            Leaf::Param(i) => write_param(g, self, Persistent::Param(i), t),
            Leaf::State(i) => self.states[i as usize] = t,
            Leaf::Input(i) => self.inputs[i as usize] = Some(t),
            Leaf::Scalar(i) => self.scalars[i as usize] = Some(t.data[0]),
        }
        Ok(())
    }

    /// As [`Env::set`] with numbers in f64. Each one of an i32 leaf that is
    /// more than cast has to be exact in `F`.
    pub fn set_f64(
        &mut self,
        g: &Graph,
        name: &str,
        shape: impl Into<Vec<usize>>,
        vals: &[f64],
    ) -> Result<(), EvalError> {
        let leaf = g.lookup(name);
        let read = |(i, n): (usize, &Node)| n.op.leaf() == leaf && !only_cast(g, i);
        if leaf
            .and_then(|l| g.leaf_type(l))
            .is_some_and(|t| t.dtype == DType::I32)
            && g.nodes.iter().enumerate().any(read)
        {
            (vals.iter().try_for_each(|&v| exact::<F>(v)))
                .map_err(|e| EvalError(format!("`{name}` holds {e}")))?;
        }
        self.set(g, name, Tensor::from_f64(shape, vals))
    }

    /// The current value of a leaf.
    pub fn get(&self, g: &Graph, leaf: Leaf) -> Result<Tensor<F>, EvalError> {
        let name = || g.leaf_name(leaf).unwrap_or("?").to_string();
        match leaf {
            Leaf::Param(i) => match &g.params[i as usize].source {
                ParamSource::Init(_) => Ok(self.params[i as usize].clone().unwrap()),
                ParamSource::Slice { parent, index } => {
                    let p = self.params[*parent as usize].as_ref().unwrap();
                    let n = p.data.len() / p.shape[0];
                    Ok(Tensor::new(
                        &p.shape[1..],
                        p.data[index * n..(index + 1) * n].to_vec(),
                    ))
                }
            },
            Leaf::State(i) => Ok(self.states[i as usize].clone()),
            Leaf::Input(i) => self.inputs[i as usize]
                .clone()
                .ok_or_else(|| EvalError(format!("input `{}` is not bound", name()))),
            Leaf::Scalar(i) => self.scalars[i as usize]
                .map(|v| Tensor::new([], vec![v]))
                .ok_or_else(|| EvalError(format!("scalar `{}` is not bound", name()))),
        }
    }
}

/// Whether only casts read node `i`. They round an i32 as `F` does, so that
/// it need not be exact.
fn only_cast(g: &Graph, i: usize) -> bool {
    let cast = |n: &Node| matches!(n.op, Op::Cast) || n.args.iter().all(|a| a.index() != i);
    g.nodes.iter().all(cast)
        && g.outputs.iter().all(|o| o.node.index() != i)
        && g.updates.iter().all(|u| u.value.index() != i)
}

/// Checks that `F` holds the i32 `v` as it is.
fn exact<F: Float>(v: f64) -> Result<(), String> {
    if F::from_f64(v).to_f64() == v {
        return Ok(());
    }
    Err(format!(
        "{v}, which the interpreter in f32 would round: run it with `--f64`"
    ))
}

fn write_param<F: Float>(g: &Graph, env: &mut Env<F>, target: Persistent, t: Tensor<F>) {
    match target {
        Persistent::State(i) => env.states[i as usize] = t,
        Persistent::Param(i) => match &g.params[i as usize].source {
            ParamSource::Init(_) => env.params[i as usize] = Some(t),
            ParamSource::Slice { parent, index } => {
                let p = env.params[*parent as usize].as_mut().unwrap();
                let n = t.data.len();
                p.data[index * n..(index + 1) * n].copy_from_slice(&t.data);
            }
        },
    }
}

/// The root params of `g` with an initializer, then its states, with the
/// type and init of each: the tensors of an [`Env`], in order.
pub fn persistents(g: &Graph) -> impl Iterator<Item = (Persistent, &TensorType, &Init)> {
    let params = g
        .params
        .iter()
        .enumerate()
        .filter_map(|(i, p)| match &p.source {
            ParamSource::Init(init) => Some((Persistent::Param(i as u32), &p.ty, init)),
            ParamSource::Slice { .. } => None,
        });
    let states =
        (g.states.iter().enumerate()).map(|(i, s)| (Persistent::State(i as u32), &s.ty, &s.init));
    params.chain(states)
}

/// Checks that there is memory for the params and states of an [`Env`] of
/// `g`, which otherwise ends the process when it cannot allocate them.
pub fn check_env<F: Float>(g: &Graph) -> Result<(), EvalError> {
    check_memory::<F>(persistents(g).map(|(_, ty, _)| ty), "params and states")
}

/// Checks that the values of `types` can all be allocated at once. It
/// allocates the memory and gives it back without touching it. A system that
/// promises more memory than it has can still run out later.
fn check_memory<'a, F: Float>(
    types: impl Iterator<Item = &'a TensorType>,
    what: &str,
) -> Result<(), EvalError> {
    // At most 2^60 elements of at most 8 bytes.
    let sizes = types.map(|ty| ty.elems() as u64 * size_of::<F>() as u64);
    let bytes = sum_bytes(sizes).map_err(EvalError)?;
    let mut probe = Vec::<u8>::new();
    let got = usize::try_from(bytes).is_ok_and(|n| probe.try_reserve_exact(n).is_ok());
    // The compiler may leave out an allocation that nothing sees.
    std::hint::black_box(&probe);
    match got {
        true => Ok(()),
        false => Err(EvalError(format!(
            "cannot allocate {bytes} bytes for the {what} of the program"
        ))),
    }
}

/// Evaluates every node and returns the values indexed by node id. The
/// environment is not changed. Fails before it computes anything if there is
/// no memory for the values.
pub fn eval_nodes<F: Float>(g: &Graph, env: &Env<F>) -> Result<Vec<Tensor<F>>, EvalError> {
    eval_while(g, env, |_| Ok(true))
}

/// As [`eval_nodes`], but gives `go` the values so far after each node. The
/// evaluation ends early, with those values, once `go` returns false.
pub fn eval_while<F: Float>(
    g: &Graph,
    env: &Env<F>,
    mut go: impl FnMut(&[Tensor<F>]) -> Result<bool, String>,
) -> Result<Vec<Tensor<F>>, EvalError> {
    eval(g, env, |_, vals| go(vals))
}

/// As [`eval_while`], but `go` also gets the index of the node and may take
/// values that no later node reads.
fn eval<F: Float>(
    g: &Graph,
    env: &Env<F>,
    mut go: impl FnMut(usize, &mut [Tensor<F>]) -> Result<bool, String>,
) -> Result<Vec<Tensor<F>>, EvalError> {
    check_memory::<F>(g.nodes.iter().map(|n| &n.ty), "values")?;
    let mut vals: Vec<Tensor<F>> = Vec::with_capacity(g.nodes.len());
    for (i, n) in g.nodes.iter().enumerate() {
        let v = match n.op.leaf() {
            Some(leaf) => env.get(g, leaf)?,
            None => {
                if let (Op::Const(v), DType::I32) = (&n.op, n.ty.dtype)
                    && !only_cast(g, i)
                {
                    exact::<F>(*v).map_err(|e| EvalError(format!("%{i} is {e}")))?;
                }
                let args: Vec<&Tensor<F>> = n.args.iter().map(|a| &vals[a.index()]).collect();
                let mut v = ops::eval_op(&n.op, &args, &n.ty)
                    .map_err(|e| EvalError(format!("%{i} ({}): {e}", n.op.name())))?;
                if matches!(n.ty.dtype, DType::BF16 | DType::F16) {
                    v.data
                        .iter_mut()
                        .for_each(|x| *x = round_to(n.ty.dtype, *x));
                }
                v
            }
        };
        vals.push(v);
        if !go(i, &mut vals).map_err(EvalError)? {
            break;
        }
    }
    Ok(vals)
}

/// Runs one step: evaluates the graph, applies its updates to `env` and
/// returns the outputs in declaration order.
pub fn eval_graph<F: Float>(g: &Graph, env: &mut Env<F>) -> Result<Vec<Tensor<F>>, EvalError> {
    eval_graph_while(g, env, || true).map(|outs| outs.expect("an evaluation that goes on ends"))
}

/// As [`eval_graph`], but asks `go` after each node whether to go on. Gives
/// `None` and changes nothing in `env` once it says no.
pub fn eval_graph_while<F: Float>(
    g: &Graph,
    env: &mut Env<F>,
    mut go: impl FnMut() -> bool,
) -> Result<Option<Vec<Tensor<F>>>, EvalError> {
    // The last node that reads each value. The end of the step reads some.
    let mut last = vec![0; g.nodes.len()];
    for (i, n) in g.nodes.iter().enumerate() {
        n.args.iter().for_each(|a| last[a.index()] = i);
    }
    let kept = g.updates.iter().map(|u| u.value);
    for n in kept.chain(g.outputs.iter().map(|o| o.node)) {
        last[n.index()] = usize::MAX;
    }
    let mut stopped = false;
    let vals = eval(g, env, |i, vals| {
        for a in g.nodes[i].args.iter().filter(|a| last[a.index()] == i) {
            vals[a.index()].data = Vec::new();
        }
        stopped = !go();
        Ok(!stopped)
    })?;
    if stopped {
        return Ok(None);
    }
    for u in &g.updates {
        write_param(g, env, u.target, vals[u.value.index()].clone());
    }
    Ok(Some(
        g.outputs
            .iter()
            .map(|o| vals[o.node.index()].clone())
            .collect(),
    ))
}

/// A tensor of type `ty` with the values of `init`. `Normal` draws from a
/// generator seeded with `seed`, which is not the generator of
/// [`Env::new`]: it serves a tensor made on its own.
pub fn init_tensor<F: Float>(ty: &TensorType, init: &Init, seed: u64) -> Tensor<F> {
    Rng::new(seed).tensor(ty, init)
}

/// What SplitMix64 adds to its state for each number.
const GOLDEN: u64 = 0x9E37_79B9_7F4A_7C15;

/// SplitMix64 with Box-Muller, used only to initialize `Normal` tensors.
#[derive(Clone)]
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Rng {
        Rng(seed.wrapping_mul(GOLDEN) | 1)
    }

    /// Goes on as after `n` calls of [`Rng::normal`], so that threads can
    /// draw parts of a tensor.
    pub fn skip(&mut self, n: usize) {
        self.0 = (self.0).wrapping_add(GOLDEN.wrapping_mul(2 * n as u64));
    }

    /// The next tensor of type `ty` with the values of `init`.
    pub fn tensor<F: Float>(&mut self, ty: &TensorType, init: &Init) -> Tensor<F> {
        let n = ty.elems();
        let data = match init {
            Init::Zeros => vec![F::ZERO; n],
            Init::Fill(v) => vec![F::from_f64(*v); n],
            Init::Normal { std } => (0..n).map(|_| F::from_f64(self.normal() * std)).collect(),
            Init::Uniform { most } => (0..n)
                .map(|_| F::from_f64((self.next_f64() * 2.0 - 1.0) * most))
                .collect(),
            Init::Values(v) => v.iter().map(|&x| F::from_f64(x)).collect(),
        };
        Tensor::new(ty.shape.clone(), round_values(ty.dtype, data))
    }

    fn next_f64(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(GOLDEN);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        ((z >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    }

    pub fn normal(&mut self) -> f64 {
        let (u, v) = (self.next_f64(), self.next_f64());
        (-2.0 * math::log(u)).sqrt() * math::cos(2.0 * std::f64::consts::PI * v)
    }
}

#[cfg(test)]
mod tests {
    use super::Rng;

    #[test]
    fn skipping_draws_goes_on_as_after_them() {
        let (mut a, mut b) = (Rng::new(3), Rng::new(3));
        (0..1000).for_each(|_| _ = a.normal());
        b.skip(1000);
        assert_eq!(a.normal(), b.normal());
    }
}
