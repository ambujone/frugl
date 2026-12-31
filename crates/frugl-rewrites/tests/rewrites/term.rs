//! Numbers that nobody knows: a [`Sym`] is a leaf, a constant or an op on
//! such numbers. The interpreter and the kernels run on them as on f32. If
//! both end with the same term, they do the same ops on the same values in
//! the same order, so they give the same bits for every input there is.
//! Only a NaN can have other bits, since every NaN counts as the same.
//!
//! [`Rules::Real`] is for rewrites that promise only closeness. There two
//! terms are compared as formulas of real numbers, where rounding is nothing
//! and sums have no order: see [`Trial`].

use frugl_interp::{Float, Tensor, compute};
use frugl_ir::{BinaryOp, DType, Op, TINY, TensorType, UnaryOp, dropout};
use std::cell::RefCell;
use std::collections::HashMap;
use std::fmt;
use std::ops::{Add, Div, Mul, Neg, Sub};

#[derive(Copy, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub struct Sym(pub u32);

#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub enum Rules {
    Bits,
    /// As `Bits`, for a run whose values are all finite, other than the
    /// infinities that the program writes itself.
    Finite,
    Real,
}

/// What a term is.
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub enum Term {
    /// The bits of the value in f64. Every NaN is the same one.
    Const(u64),
    /// Element `.1` of the leaf `.0`.
    Leaf(String, usize),
    /// Memory that nothing wrote.
    Junk(usize),
    Op(Fun, Vec<Sym>),
}

#[derive(Copy, Clone, PartialEq, Eq, Hash, Debug)]
pub enum Fun {
    Unary(UnaryOp),
    Binary(BinaryOp),
    /// The first argument decides between the others.
    Select,
    /// A number as i32.
    ToI32,
    /// An i32 as f32.
    ToF32,
    /// A number rounded to a narrow dtype.
    Round(DType),
    /// The bits of a dropout from its seed, run, step and element.
    Random,
    /// The value after the first argument that it names.
    Pick,
    /// A term added to a sum in f64, and that sum rounded to f32.
    Wide,
    Narrow,
}

struct Arena {
    rules: Rules,
    terms: Vec<Term>,
    known: HashMap<Term, Sym>,
    /// For each term, whether it is never -0.
    plus: Vec<bool>,
    unsigned: HashMap<Sym, Sym>,
}

thread_local! {
    static ARENA: RefCell<Arena> = RefCell::new(Arena::new(Rules::Bits));
}

impl Arena {
    fn new(rules: Rules) -> Arena {
        let mut a = Arena {
            rules,
            terms: Vec::new(),
            known: HashMap::new(),
            plus: Vec::new(),
            unsigned: HashMap::new(),
        };
        // The order of the constants of `Float for Sym`.
        for v in [0.0f64, 1.0, f64::INFINITY] {
            a.add(Term::Const(v.to_bits()));
        }
        a
    }

    /// Whether `t` is 0 for each `x` that is closer to 0 than [`TINY`] and `x`
    /// for any other, so that it is never -0.
    fn no_tiny(&self, t: &Term) -> bool {
        let args = |s: Sym, f: Fun| match &self.terms[s.0 as usize] {
            Term::Op(g, args) if *g == f => Some(args),
            _ => None,
        };
        let Term::Op(Fun::Select, a) = t else {
            return false;
        };
        let Some(below) = args(a[0], Fun::Binary(BinaryOp::Lt)) else {
            return false;
        };
        a[1] == Sym::ZERO
            && args(below[0], Fun::Unary(UnaryOp::Abs)) == Some(&vec![a[2]])
            && self.terms[below[1].0 as usize] == Term::Const((TINY as f64).to_bits())
    }

    fn add(&mut self, t: Term) -> Sym {
        if let Some(&s) = self.known.get(&t) {
            return s;
        }
        let s = Sym(self.terms.len() as u32);
        let plus = is_plus(&t, |s| self.plus[s.0 as usize]) || self.no_tiny(&t);
        self.plus.push(plus);
        self.terms.push(t.clone());
        self.known.insert(t, s);
        s
    }
}

/// Forgets every term. The terms made after it follow `rules`.
pub fn start(rules: Rules) {
    ARENA.with(|a| *a.borrow_mut() = Arena::new(rules));
}

fn finite() -> bool {
    ARENA.with(|a| a.borrow().rules == Rules::Finite)
}

fn real() -> bool {
    ARENA.with(|a| a.borrow().rules == Rules::Real)
}

/// How many terms there are.
pub fn terms() -> usize {
    ARENA.with(|a| a.borrow().terms.len())
}

fn add(t: Term) -> Sym {
    ARENA.with(|a| a.borrow_mut().add(t))
}

fn term(s: Sym) -> Term {
    ARENA.with(|a| a.borrow().terms[s.0 as usize].clone())
}

pub fn konst(v: f64) -> Sym {
    let v = if v.is_nan() { f64::NAN } else { v };
    add(Term::Const(v.to_bits()))
}

pub fn leaf(name: &str, at: usize) -> Sym {
    add(Term::Leaf(name.into(), at))
}

pub fn junk() -> Sym {
    add(Term::Junk(terms()))
}

pub fn value(s: Sym) -> Option<f64> {
    ARENA.with(|a| match a.borrow().terms[s.0 as usize] {
        Term::Const(bits) => Some(f64::from_bits(bits)),
        _ => None,
    })
}

fn op(f: Fun, args: &[Sym]) -> Sym {
    add(Term::Op(f, args.to_vec()))
}

/// The value of `f` on constants, by the arithmetic of the interpreter.
/// In real numbers only small integers are folded, which f32 does not round.
fn fold1(x: Sym, f: impl Fn(f32) -> f32) -> Option<Sym> {
    let x = value(x).filter(|_| !real())?;
    Some(konst(f(x as f32) as f64))
}

fn fold2(x: Sym, y: Sym, f: impl Fn(f32, f32) -> f32) -> Option<Sym> {
    let (x, y) = (value(x)?, value(y)?);
    let small = |v: f64| v.fract() == 0.0 && v.abs() < 4096.0;
    let v = f(x as f32, y as f32) as f64;
    (!real() || small(x) && small(y) && small(v)).then(|| konst(v))
}

/// Whether a term is never -0. A sum is -0 only if both its terms are.
fn plus(s: Sym) -> bool {
    ARENA.with(|a| a.borrow().plus[s.0 as usize])
}

fn is_plus(t: &Term, plus: impl Fn(Sym) -> bool) -> bool {
    match t {
        Term::Const(c) => *c != (-0.0f64).to_bits(),
        Term::Op(Fun::Binary(BinaryOp::Add), a) => plus(a[0]) || plus(a[1]),
        Term::Op(Fun::Unary(UnaryOp::Exp | UnaryOp::Abs), _) => true,
        Term::Op(Fun::Select, a) => plus(a[1]) && plus(a[2]),
        Term::Op(Fun::Pick, a) => a[1..].iter().all(|&s| plus(s)),
        _ => false,
    }
}

/// `s` without the additions of 0, which change nothing but a -0 to 0. The
/// sum of a number that is not -0 and `s` has the same bits with it.
/// `proofs/prove.py` proves that under `sum-skips-zeros`.
fn unsigned(s: Sym) -> Sym {
    if let Some(&s) = ARENA
        .with(|a| a.borrow().unsigned.get(&s).copied())
        .as_ref()
    {
        return s;
    }
    let out = match term(s) {
        Term::Const(_) if value(s) == Some(0.0) => Sym::ZERO,
        Term::Op(f @ Fun::Binary(b @ (BinaryOp::Add | BinaryOp::Mul)), a) => {
            let (x, y) = (unsigned(a[0]), unsigned(a[1]));
            match b {
                BinaryOp::Add if x == Sym::ZERO => y,
                BinaryOp::Add if y == Sym::ZERO => x,
                BinaryOp::Mul if finite() && (x == Sym::ZERO || y == Sym::ZERO) => Sym::ZERO,
                _ => op(f, &[x, y]),
            }
        }
        _ => s,
    };
    ARENA.with(|a| a.borrow_mut().unsigned.insert(s, out));
    out
}

/// The arithmetic of the interpreter in f32.
fn binary_f32(b: BinaryOp, x: f32, y: f32) -> f32 {
    use BinaryOp::*;
    let is = |b: bool| if b { 1.0 } else { 0.0 };
    match b {
        Add => x + y,
        Sub => x - y,
        Mul => x * y,
        Div => x / y,
        Max => Float::max(x, y),
        Min => Float::min(x, y),
        Pow => Float::powf(x, y),
        Eq => is(x == y),
        Ne => is(x != y),
        Lt => is(x < y),
        Le => is(x <= y),
        Gt => is(x > y),
        Ge => is(x >= y),
    }
}

fn unary_f32(u: UnaryOp, x: f32) -> f32 {
    use UnaryOp::*;
    match u {
        Neg => -x,
        Abs => x.abs(),
        Exp => Float::exp(x),
        Log => Float::ln(x),
        Sqrt => x.sqrt(),
        Rsqrt => 1.0 / x.sqrt(),
        Recip => 1.0 / x,
        Tanh => Float::tanh(x),
        Sin => Float::sin(x),
        Cos => Float::cos(x),
    }
}

pub fn binary(b: BinaryOp, x: Sym, y: Sym) -> Sym {
    use BinaryOp::*;
    let folded = fold2(x, y, |x, y| binary_f32(b, x, y));
    if let Some(s) = folded {
        return s;
    }
    if b == Add && !real() {
        return match (plus(x), plus(y)) {
            (_, true) if unsigned(x) == Sym::ZERO => y,
            (true, _) if unsigned(y) == Sym::ZERO => x,
            (true, _) => op(Fun::Binary(Add), &[x, unsigned(y)]),
            (false, true) => op(Fun::Binary(Add), &[unsigned(x), y]),
            _ => op(Fun::Binary(Add), &[x, y]),
        };
    }
    if matches!(b, Eq | Ne) && x > y {
        return binary(b, y, x);
    }
    // What rounds to 0 there is not told from any other real number.
    if real() && b == Lt && y == konst(TINY as f64) {
        return Sym::ZERO;
    }
    // Nothing is below it, in any order of the numbers.
    if real() && b == Max && x == konst(f64::NEG_INFINITY) {
        return y;
    }
    if finite() {
        let infinite = |s: Sym| value(s).is_some_and(f64::is_infinite);
        let low = konst(f64::NEG_INFINITY);
        match b {
            Sub if infinite(x) => return x,
            Max if x == low => return y,
            Max if y == low => return x,
            // A softmax divides by a sum of exps, one of which is 1.
            Div if x == Sym::ZERO && matches!(term(y), Term::Op(Fun::Narrow, _)) => return x,
            _ => {}
        }
    }
    match (b, value(y)) {
        // The cases of the interpreter's `powf`.
        (Pow, Some(2.0)) => binary(Mul, x, x),
        (Pow, Some(1.0)) => x,
        (Pow, Some(-1.0)) => binary(Div, Sym::ONE, x),
        _ => op(Fun::Binary(b), &[x, y]),
    }
}

pub fn unary(u: UnaryOp, x: Sym) -> Sym {
    use UnaryOp::*;
    // A sign rounds nothing.
    let sign = value(x).filter(|_| u == Neg).map(|v| konst(-v));
    let folded = sign.or_else(|| fold1(x, |x| unary_f32(u, x)));
    if let Some(s) = folded {
        return s;
    }
    match u {
        Rsqrt => unary(Recip, unary(Sqrt, x)),
        Recip => binary(BinaryOp::Div, Sym::ONE, x),
        _ => op(Fun::Unary(u), &[x]),
    }
}

/// `c ? a : b`.
pub fn select(c: Sym, a: Sym, b: Sym) -> Sym {
    match value(c) {
        Some(0.0) => return b,
        Some(_) => return a,
        None if a == b => return a,
        None => {}
    }
    op(Fun::Select, &[c, a, b])
}

/// Whether a term is always 0 or 1.
fn is_bool(s: Sym) -> bool {
    match term(s) {
        Term::Const(c) => [0.0, 1.0].contains(&f64::from_bits(c)),
        Term::Op(Fun::Binary(b), _) => b.is_comparison(),
        Term::Op(Fun::Select, a) => is_bool(a[1]) && is_bool(a[2]),
        Term::Op(Fun::Pick, a) => a[1..].iter().all(|&s| is_bool(s)),
        _ => false,
    }
}

/// `x`, of dtype `from`, converted to `to`.
pub fn cast(from: DType, to: DType, x: Sym) -> Sym {
    if from == to {
        return x;
    }
    if let Some(v) = value(x) {
        return konst(to.round(v));
    }
    match to {
        DType::F32 if from == DType::I32 => op(Fun::ToF32, &[x]),
        DType::F32 => x,
        DType::Bool if is_bool(x) => x,
        DType::Bool => binary(BinaryOp::Ne, x, Sym::ZERO),
        DType::I32 if from.is_float() => op(Fun::ToI32, &[x]),
        DType::I32 => x,
        _ => {
            let x = cast(from, DType::F32, x);
            match term(x) {
                Term::Op(Fun::Round(d), _) if d == to => x,
                _ => op(Fun::Round(to), &[x]),
            }
        }
    }
}

/// The value that `at` names among `all`.
pub fn pick(at: Sym, all: &[Sym]) -> Sym {
    if let Some(i) = value(at) {
        return all[i as usize];
    }
    if all.iter().all(|&s| s == all[0]) {
        return all[0];
    }
    // Ops that differ in one argument alone are one op on the picked one.
    if let Term::Op(f, first) = term(all[0]) {
        let args = |&s: &Sym| match term(s) {
            Term::Op(g, args) if g == f && args.len() == first.len() => Some(args),
            _ => None,
        };
        if let Some(each) = all.iter().map(args).collect::<Option<Vec<_>>>() {
            let differs = |&i: &usize| each.iter().any(|a| a[i] != first[i]);
            let mut other = (0..first.len()).filter(differs);
            if let (Some(i), None) = (other.next(), other.next()) {
                let picked = pick(at, &each.iter().map(|a| a[i]).collect::<Vec<_>>());
                let mut args = first.clone();
                args[i] = picked;
                return op(f, &args);
            }
        }
    }
    op(Fun::Pick, &[&[at], all].concat())
}

/// Whether the index `at` is `i`.
pub fn names(at: Sym, i: usize) -> Sym {
    binary(BinaryOp::Eq, at, konst(i as f64))
}

pub fn random(seed: u32, run: Sym, step: Sym, element: usize) -> Sym {
    let known = value(run).zip(value(step));
    if let Some((r, s)) = known {
        let bits = dropout::bits(seed, r as i32, s as i32, element as u32);
        return konst(bits as f64);
    }
    let [seed, element] = [seed as f64, element as f64].map(konst);
    op(Fun::Random, &[seed, run, step, element])
}

/// One more term of a sum in f64, which [`narrow`] ends.
pub fn wide(sum: Sym, x: Sym) -> Sym {
    // The sum of exps is never -0.
    if x == Sym::ZERO {
        return sum;
    }
    match value(sum).zip(value(x)).filter(|_| !real()) {
        Some((s, x)) => konst(s + x),
        _ => op(Fun::Wide, &[sum, x]),
    }
}

pub fn narrow(sum: Sym) -> Sym {
    match value(sum) {
        Some(s) => konst(s as f32 as f64),
        _ => op(Fun::Narrow, &[sum]),
    }
}

/// The innermost terms where two terms part, to print.
pub fn part(a: Sym, b: Sym) -> (Sym, Sym) {
    match (term(a), term(b)) {
        (Term::Op(f, x), Term::Op(g, y)) if f == g && x.len() == y.len() => {
            match x.iter().zip(&y).find(|(a, b)| a != b) {
                Some((&a, &b)) => part(a, b),
                None => (a, b),
            }
        }
        _ => (a, b),
    }
}

/// The f32 of each term for the values that `leaf` gives the leaves.
pub fn numbers(leaf: &dyn Fn(&str, usize) -> f32) -> Vec<f32> {
    // The sums of softmaxes are f64 until they are rounded.
    let mut vals: Vec<f64> = Vec::with_capacity(terms());
    ARENA.with(|a| {
        for t in &a.borrow().terms {
            let v = match t {
                Term::Const(c) => f64::from_bits(*c),
                Term::Leaf(name, i) => leaf(name, *i) as f64,
                Term::Junk(_) => f64::NAN,
                Term::Op(f, args) => number_of(*f, args.iter().map(|s| vals[s.0 as usize])),
            };
            vals.push(v);
        }
    });
    vals.into_iter().map(|v| v as f32).collect()
}

fn number_of(f: Fun, args: impl Iterator<Item = f64>) -> f64 {
    let a: Vec<f64> = args.collect();
    let x = a[0] as f32;
    let v = match f {
        Fun::Unary(u) => unary_f32(u, x),
        Fun::Binary(b) => binary_f32(b, x, a[1] as f32),
        Fun::Select => return a[if a[0] != 0.0 { 1 } else { 2 }],
        Fun::ToI32 => return DType::I32.round(a[0]),
        Fun::ToF32 | Fun::Narrow => x,
        Fun::Round(d) => frugl_interp::round_to(d, x),
        Fun::Random => {
            return dropout::bits(a[0] as u32, a[1] as i32, a[2] as i32, a[3] as u32) as f64;
        }
        Fun::Pick => return a[a[0] as usize + 1],
        Fun::Wide => return a[0] + a[1],
    };
    v as f64
}

/// The value of a term in one trial.
#[derive(Copy, Clone, PartialEq, Eq, Hash, Debug)]
enum Val {
    /// A number of the field.
    Num(u64),
    /// An infinity, and whether it is above 0.
    Inf(bool),
    Nan,
}

/// The prime 2^61 - 1.
pub const P: u64 = (1 << 61) - 1;

fn times(a: u64, b: u64) -> u64 {
    (a as u128 * b as u128 % P as u128) as u64
}

fn power(mut a: u64, mut e: u64) -> u64 {
    let mut out = 1;
    while e > 0 {
        if e & 1 == 1 {
            out = times(out, a);
        }
        a = times(a, a);
        e >>= 1;
    }
    out
}

/// The f64 `v` in the field. It is an integer times a power of 2.
fn number(v: f64) -> u64 {
    let bits = v.to_bits();
    let (e, m) = ((bits >> 52 & 0x7ff) as i64, bits & ((1 << 52) - 1));
    let (e, m) = if e == 0 { (1, m) } else { (e, m | 1 << 52) };
    // 2^61 is 1 in this field, so a power of 2 needs its exponent mod 61.
    let n = times(m % P, 1 << (e - 1075).rem_euclid(61));
    if v < 0.0 { (P - n) % P } else { n }
}

/// One random reading of all terms. A leaf is a random number of a field with
/// 2^61 - 1 elements, whose sums, products and quotients obey the laws of the
/// real numbers. Any other function is a random one, and so is the order of
/// the numbers. A formula that holds in real numbers by these laws gives equal
/// values in each trial. Two others give equal values with a chance of about
/// 2^-50, or of the choices that they make, which is why there are many
/// trials (Schwartz 1980, Zippel 1979).
pub struct Trial {
    seed: u64,
    vals: Vec<Val>,
}

impl Trial {
    /// Reads every term so far. An i32 leaf is below `ints`.
    pub fn new(seed: u64, ints: &dyn Fn(&str) -> Option<u64>) -> Trial {
        let mut t = Trial {
            seed: mix(seed, 0x5EED),
            vals: Vec::with_capacity(terms()),
        };
        ARENA.with(|a| {
            for (i, x) in a.borrow().terms.iter().enumerate() {
                let v = t.term(i, x, ints);
                t.vals.push(v);
            }
        });
        t
    }

    pub fn same(&self, a: Sym, b: Sym) -> bool {
        self.vals[a.0 as usize] == self.vals[b.0 as usize]
    }

    /// The place of a value in the random order. The infinities are its ends.
    fn rank(&self, v: Val) -> u64 {
        match v {
            Val::Num(n) => mix(self.seed, n) >> 2 | 1,
            Val::Inf(up) => up as u64 * u64::MAX,
            Val::Nan => 0,
        }
    }

    fn any(&self, tag: u64, args: &[Val]) -> Val {
        let key = |v: &Val| match v {
            Val::Num(n) => *n,
            Val::Inf(up) => P + 1 + *up as u64,
            Val::Nan => P + 3,
        };
        let h = args.iter().fold(mix(self.seed, tag), |h, v| mix(h, key(v)));
        Val::Num(h % P)
    }

    fn term(&self, i: usize, t: &Term, ints: &dyn Fn(&str) -> Option<u64>) -> Val {
        use Val::*;
        let (f, a) = match t {
            Term::Const(c) => {
                let c = f64::from_bits(*c);
                return match c {
                    _ if c.is_nan() => Nan,
                    _ if c.is_infinite() => Inf(c > 0.0),
                    _ => Num(number(c)),
                };
            }
            Term::Leaf(name, at) => {
                let h = name
                    .bytes()
                    .fold(mix(self.seed, *at as u64), |h, b| mix(h, b as u64));
                return Num(h % ints(name).unwrap_or(P));
            }
            Term::Junk(_) => return self.any(i as u64, &[Nan]),
            Term::Op(f, args) => (f, args),
        };
        let a: Vec<Val> = a.iter().map(|s| self.vals[s.0 as usize]).collect();
        match f {
            Fun::ToF32 | Fun::Round(_) | Fun::Narrow => a[0],
            Fun::Wide => self.binary(BinaryOp::Add, a[0], a[1]),
            Fun::Binary(b) => self.binary(*b, a[0], a[1]),
            Fun::Select => a[if a[0] == Num(0) { 2 } else { 1 }],
            Fun::Pick => match a[0] {
                Num(i) if (i as usize) < a.len() - 1 => a[i as usize + 1],
                _ => Nan,
            },
            Fun::Unary(u) => match (u, a[0]) {
                (_, Nan) => Nan,
                (UnaryOp::Neg, x) => self.binary(BinaryOp::Sub, Num(0), x),
                (UnaryOp::Exp, Inf(false)) => Num(0),
                (UnaryOp::Exp, Num(0)) => Num(1),
                (_, x) => self.any(1000 + *u as u64, &[x]),
            },
            Fun::ToI32 => self.any(2000, &a),
            Fun::Random => self.any(2001, &a),
        }
    }

    fn num(&self, s: Sym) -> u64 {
        match self.vals[s.0 as usize] {
            Val::Num(n) => n,
            v => panic!("{s} is {v:?}, which has no slope"),
        }
    }

    /// The slope of each term if each leaf that `moves` moves in a random
    /// direction, by the rules of calculus for the ops of a term alone. These
    /// are the dual numbers of forward differentiation.
    pub fn slopes(&self, moves: &dyn Fn(&str) -> bool) -> Vec<u64> {
        let mut d: Vec<u64> = Vec::with_capacity(self.vals.len());
        ARENA.with(|a| {
            for (i, t) in a.borrow().terms.iter().enumerate() {
                let slope = match t {
                    Term::Leaf(name, at) if moves(name) => {
                        let h = name
                            .bytes()
                            .fold(mix(!self.seed, *at as u64), |h, b| mix(h, b as u64));
                        h % P
                    }
                    Term::Op(f, args) => self.slope(*f, args, &d, Sym(i as u32)),
                    _ => 0,
                };
                d.push(slope);
            }
        });
        d
    }

    fn slope(&self, f: Fun, a: &[Sym], d: &[u64], y: Sym) -> u64 {
        use BinaryOp::*;
        let d = |k: usize| d[a[k].0 as usize];
        if (0..a.len()).all(|k| d(k) == 0) {
            return 0;
        }
        let x = |k: usize| self.vals[a[k].0 as usize];
        let any = |u: UnaryOp| match self.any(1000 + u as u64, &[x(0)]) {
            Val::Num(n) => n,
            _ => unreachable!("a random function gives a number"),
        };
        let less = |a: u64, b: u64| (a + P - b) % P;
        match f {
            Fun::ToF32 | Fun::Round(_) | Fun::Narrow => d(0),
            Fun::Wide | Fun::Binary(Add) => (d(0) + d(1)) % P,
            Fun::Binary(Sub) => less(d(0), d(1)),
            Fun::Binary(Mul) => (times(d(0), self.num(a[1])) + times(self.num(a[0]), d(1))) % P,
            Fun::Binary(Div) => {
                let up = less(d(0), times(self.num(y), d(1)));
                times(up, power(self.num(a[1]), P - 2))
            }
            Fun::Binary(Max | Min) => d((self.vals[y.0 as usize] != x(0)) as usize),
            Fun::Select => d(if x(0) == Val::Num(0) { 2 } else { 1 }),
            Fun::Pick => d(self.num(a[0]) as usize + 1),
            Fun::Unary(UnaryOp::Neg) => less(0, d(0)),
            Fun::Unary(UnaryOp::Exp) => times(self.num(y), d(0)),
            Fun::Unary(UnaryOp::Log) => times(d(0), power(self.num(a[0]), P - 2)),
            Fun::Unary(UnaryOp::Sqrt) => times(d(0), power(2 * self.num(y) % P, P - 2)),
            Fun::Unary(UnaryOp::Tanh) => times(less(1, times(self.num(y), self.num(y))), d(0)),
            Fun::Unary(UnaryOp::Sin) => times(any(UnaryOp::Cos), d(0)),
            Fun::Unary(UnaryOp::Cos) => less(0, times(any(UnaryOp::Sin), d(0))),
            Fun::Binary(Eq | Ne | Lt | Le | Gt | Ge) | Fun::ToI32 | Fun::Random => 0,
            Fun::Unary(_) | Fun::Binary(_) => panic!("{f:?} has no slope here"),
        }
    }

    /// The sum of the products of the values `a` with `b`, or with the slopes
    /// `b` in `d` if there are any.
    pub fn dot(&self, a: &[Sym], b: &[Sym], d: Option<&[u64]>) -> u64 {
        let of = |s: &Sym| d.map_or_else(|| self.num(*s), |d| d[s.0 as usize]);
        a.iter()
            .zip(b)
            .fold(0, |sum, (a, b)| (sum + times(self.num(*a), of(b))) % P)
    }

    fn binary(&self, b: BinaryOp, x: Val, y: Val) -> Val {
        use BinaryOp::*;
        use Val::*;
        let is = |b: bool| Num(b as u64);
        let below = |x, y| self.rank(x) < self.rank(y);
        match (b, x, y) {
            (Eq, ..) => is(x == y && x != Nan),
            (Ne, ..) => is(x != y || x == Nan),
            (Lt | Le | Gt | Ge, Nan, _) | (Lt | Le | Gt | Ge, _, Nan) => is(false),
            (Lt, ..) => is(below(x, y)),
            (Gt, ..) => is(below(y, x)),
            (Le, ..) => is(!below(y, x)),
            (Ge, ..) => is(!below(x, y)),
            (_, Nan, _) | (_, _, Nan) => Nan,
            (Max, ..) => {
                if below(x, y) {
                    y
                } else {
                    x
                }
            }
            (Min, ..) => {
                if below(y, x) {
                    y
                } else {
                    x
                }
            }
            (Add, Num(x), Num(y)) => Num((x + y) % P),
            (Sub, Num(x), Num(y)) => Num((x + P - y) % P),
            (Mul, Num(x), Num(y)) => Num(times(x, y)),
            (Div, Num(_), Num(0)) => Nan,
            (Div, Num(x), Num(y)) => Num(times(x, power(y, P - 2))),
            (Div, Num(_), Inf(_)) => Num(0),
            (Add, Inf(a), Inf(b)) if a == b => x,
            (Sub, Inf(a), Inf(b)) if a != b => x,
            (Add | Sub, Inf(_), Num(_)) => x,
            (Add, Num(_), Inf(_)) => y,
            (Sub, Num(_), Inf(a)) => Inf(!a),
            (Pow, ..) => self.any(3000, &[x, y]),
            (Mul, Num(1), Inf(_)) => y,
            (Mul, Inf(_), Num(1)) => x,
            // The sign of any other number in a field says nothing.
            _ => Nan,
        }
    }
}

/// Mixes two numbers to a random one (the end of SplitMix64).
pub fn mix(a: u64, b: u64) -> u64 {
    let mut z = (a.rotate_left(23) ^ b).wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ z >> 30).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ z >> 27).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ z >> 31
}

impl fmt::Display for Sym {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fn write(s: Sym, deep: usize, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            match term(s) {
                Term::Const(c) => write!(f, "{}", f64::from_bits(c)),
                Term::Leaf(name, i) => write!(f, "{name}[{i}]"),
                Term::Junk(_) => write!(f, "junk"),
                _ if deep == 0 => write!(f, ".."),
                Term::Op(fun, args) => {
                    write!(f, "{fun:?}(")?;
                    for (k, a) in args.iter().enumerate() {
                        write!(f, "{}", if k > 0 { ", " } else { "" })?;
                        write(*a, deep - 1, f)?;
                    }
                    write!(f, ")")
                }
            }
        }
        write(*self, 4, f)
    }
}

impl Add for Sym {
    type Output = Sym;
    fn add(self, o: Sym) -> Sym {
        binary(BinaryOp::Add, self, o)
    }
}

impl Sub for Sym {
    type Output = Sym;
    fn sub(self, o: Sym) -> Sym {
        binary(BinaryOp::Sub, self, o)
    }
}

impl Mul for Sym {
    type Output = Sym;
    fn mul(self, o: Sym) -> Sym {
        binary(BinaryOp::Mul, self, o)
    }
}

impl Div for Sym {
    type Output = Sym;
    fn div(self, o: Sym) -> Sym {
        binary(BinaryOp::Div, self, o)
    }
}

impl Neg for Sym {
    type Output = Sym;
    fn neg(self) -> Sym {
        unary(UnaryOp::Neg, self)
    }
}

/// The interpreter's own code runs on terms. Only the ops that look at a
/// value, to compare it or to find a place, are written again here.
impl Float for Sym {
    const ZERO: Sym = Sym(0);
    const ONE: Sym = Sym(1);
    const INFINITY: Sym = Sym(2);

    fn from_f64(v: f64) -> Sym {
        konst(v as f32 as f64)
    }
    fn to_f64(self) -> f64 {
        value(self).expect("the interpreter looks at a value that nobody knows")
    }
    fn exp(self) -> Sym {
        unary(UnaryOp::Exp, self)
    }
    fn ln(self) -> Sym {
        unary(UnaryOp::Log, self)
    }
    fn sqrt(self) -> Sym {
        unary(UnaryOp::Sqrt, self)
    }
    fn tanh(self) -> Sym {
        unary(UnaryOp::Tanh, self)
    }
    fn sin(self) -> Sym {
        unary(UnaryOp::Sin, self)
    }
    fn cos(self) -> Sym {
        unary(UnaryOp::Cos, self)
    }
    fn abs(self) -> Sym {
        unary(UnaryOp::Abs, self)
    }
    fn powf(self, e: Sym) -> Sym {
        binary(BinaryOp::Pow, self, e)
    }
    fn max(self, o: Sym) -> Sym {
        binary(BinaryOp::Max, self, o)
    }
    fn min(self, o: Sym) -> Sym {
        binary(BinaryOp::Min, self, o)
    }
    fn no_tiny(self) -> Sym {
        if real() {
            return self;
        }
        let tiny = binary(BinaryOp::Lt, self.abs(), konst(TINY as f64));
        select(tiny, Sym::ZERO, self)
    }
    fn wide_sum(terms: impl Iterator<Item = Sym>) -> Sym {
        narrow(terms.fold(Sym::ZERO, wide))
    }

    fn eval_op(op: &Op, a: &[&Tensor<Sym>], ty: &TensorType) -> Result<Tensor<Sym>, String> {
        let (shape, n) = (&ty.shape, ty.elems());
        let each = |f: &dyn Fn(usize) -> Sym| Ok(Tensor::new(&shape[..], (0..n).map(f).collect()));
        // The elements before, along and after an axis.
        let around = |shape: &[usize], axis: usize| {
            let inner: usize = shape[axis + 1..].iter().product();
            (shape[axis], inner)
        };
        match op {
            Op::Binary(b) if b.is_comparison() => each(&|i| binary(*b, a[0].data[i], a[1].data[i])),
            Op::Where => each(&|i| select(a[0].data[i], a[1].data[i], a[2].data[i])),
            Op::Gather { axis } => {
                let (r, inner) = around(&a[0].shape, *axis);
                let j = a[1].data.len();
                each(&|i| {
                    let (p, at, s) = (i / (j * inner), i / inner % j, i % inner);
                    let row = |k| a[0].data[(p * r + k) * inner + s];
                    pick(a[1].data[at], &(0..r).map(row).collect::<Vec<_>>())
                })
            }
            Op::ScatterAdd { axis, acc } => {
                let (r, inner) = around(shape, *axis);
                let j = a[1].data.len();
                each(&|i| {
                    let (p, k, s) = (i / (r * inner), i / inner % r, i % inner);
                    let start = if *acc { a[2].data[i] } else { Sym::ZERO };
                    (0..j).fold(start, |sum, jj| {
                        let more = sum + a[0].data[(p * j + jj) * inner + s];
                        select(names(a[1].data[jj], k), more, sum)
                    })
                })
            }
            Op::PutAlongAxis { axis } => {
                let ((r, inner), w) = (around(shape, *axis), a[1].shape[*axis]);
                each(&|i| {
                    let (p, k, s) = (i / (r * inner), i / inner % r, i % inner);
                    (0..w).fold(a[0].data[i], |old, j| {
                        let at = (p * w + j) * inner + s;
                        let new = match ty.dtype.is_float() {
                            true => cast(DType::F32, ty.dtype, a[2].data[at]),
                            false => a[2].data[at],
                        };
                        select(names(a[1].data[at], k), new, old)
                    })
                })
            }
            Op::SoftmaxXent { classes } => {
                // The logit of the target comes last: `lse - x[target]`.
                let v = *a[0].shape.last().unwrap();
                let rows = a[0].data.chunks(v).zip(&a[1].data);
                let one = |(x, &t): (&[Sym], &Sym)| {
                    let x = &x[..*classes];
                    let m = x.iter().fold(-Sym::INFINITY, |m, &v| Float::max(m, v));
                    let sum = Sym::wide_sum(x.iter().map(|&v| (v - m).exp()));
                    m + sum.ln() - pick(t, x)
                };
                Ok(Tensor::new(&shape[..], rows.map(one).collect()))
            }
            Op::SoftmaxXentBwd { classes } => {
                let v = *a[0].shape.last().unwrap();
                let row = TensorType::new(ty.dtype, [*classes]);
                let mut out = Vec::with_capacity(n);
                for (i, x) in a[0].data.chunks(v).enumerate() {
                    let x = Tensor::new([*classes], x[..*classes].to_vec());
                    let p = compute(&Op::Softmax, &[&x], &row)?;
                    out.extend(p.data.iter().enumerate().map(|(j, &p)| {
                        select(names(a[1].data[i], j), p - Sym::ONE, p) * a[2].data[i]
                    }));
                    out.extend(vec![Sym::ZERO; v - classes]);
                }
                Ok(Tensor::new(&shape[..], out))
            }
            Op::Dropout { p, seed } => {
                let [step, run] = [1, 2].map(|k| cast(DType::F32, DType::I32, a[k].data[0]));
                let min = konst(dropout::threshold(*p) as f64);
                let scale = Sym::from_f64(dropout::scale(*p));
                each(&|i| {
                    let bits = random(*seed, run, step, i);
                    let keep = binary(BinaryOp::Ge, bits, min);
                    select(keep, a[0].data[i] * scale, Sym::ZERO)
                })
            }
            Op::Random { seed } => {
                let [step, run] = [0, 1].map(|k| cast(DType::F32, DType::I32, a[k].data[0]));
                let unit = Sym::from_f64(1.0 / (1u32 << 24) as f64);
                each(&|i| cast(DType::I32, DType::F32, random(*seed, run, step, i)) * unit)
            }
            Op::Cast => unreachable!("a cast needs the dtype of its argument"),
            _ => compute(op, a, ty),
        }
    }

    fn round_values(_: DType, _: Vec<Sym>) -> Vec<Sym> {
        unreachable!("no term is rounded by blocks")
    }
}
