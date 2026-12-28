//! The values of a template and what Python's operators do with them.

use super::parse::{For, Macro};
use super::text;
use crate::json::Json;
use std::cell::{Cell, RefCell};
use std::cmp::Ordering;
use std::collections::VecDeque;
use std::fmt;
use std::rc::Rc;
use std::sync::Arc;

/// What went wrong and the line of the template, or 0 until it is known.
#[derive(Debug)]
pub struct Fail {
    line: usize,
    what: String,
}

pub type Res<T> = Result<T, Fail>;

impl Fail {
    pub fn new(what: impl Into<String>) -> Fail {
        let what = what.into();
        Fail { line: 0, what }
    }

    /// Sets the line if a part of the template did not do so before.
    pub fn at(mut self, line: usize) -> Fail {
        if self.line == 0 {
            self.line = line;
        }
        self
    }
}

impl fmt::Display for Fail {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        write!(f, "line {}: {}", self.line, self.what)
    }
}

pub fn fail<T>(what: impl Into<String>) -> Res<T> {
    Err(Fail::new(what))
}

/// How deeply lists and dicts may nest, which bounds every recursion over
/// values.
const MAX_DEPTH: usize = 100;

/// The steps of one run. A step is about one value or a few bytes of text.
const STEPS: u64 = 1 << 27;

/// What one run of a template shares.
pub struct Env {
    steps: Cell<u64>,
    /// All namespaces and the scopes that macros were defined in. They can
    /// hold each other in a circle, so the end of the run empties them.
    pub spaces: RefCell<Vec<Rc<Space>>>,
    pub scopes: RefCell<Vec<Rc<Scope>>>,
}

impl Env {
    pub fn new() -> Env {
        Env {
            steps: Cell::new(STEPS),
            spaces: RefCell::default(),
            scopes: RefCell::default(),
        }
    }

    /// Takes `n` steps from what is left.
    pub fn burn(&self, n: usize) -> Res<()> {
        match self.steps.get().checked_sub(n as u64) {
            Some(left) => {
                self.steps.set(left);
                Ok(())
            }
            None => fail("the template takes too many steps"),
        }
    }

    /// Takes the steps for a text of `n` bytes.
    pub fn burn_text(&self, n: usize) -> Res<()> {
        self.burn(n / 4 + 1)
    }

    /// Takes the steps for a new list of `n` items, which are larger.
    pub fn burn_items(&self, n: usize) -> Res<()> {
        self.burn(n.saturating_mul(8))
    }
}

impl Drop for Env {
    fn drop(&mut self) {
        for s in self.spaces.borrow().iter().chain(&*self.scopes.borrow()) {
            s.vars.take();
        }
    }
}

/// The variables of a block, or the attributes of a namespace.
#[derive(Default)]
pub struct Scope {
    pub vars: RefCell<Vec<(Arc<str>, Val)>>,
    pub up: Option<Rc<Scope>>,
}

pub type Space = Scope;

impl Scope {
    pub fn inside(up: &Rc<Scope>) -> Rc<Scope> {
        Rc::new(Scope {
            vars: RefCell::default(),
            up: Some(up.clone()),
        })
    }

    pub fn set(&self, name: &Arc<str>, v: Val) {
        let mut vars = self.vars.borrow_mut();
        match vars.iter_mut().find(|m| m.0 == *name) {
            Some(m) => m.1 = v,
            None => vars.push((name.clone(), v)),
        }
    }

    pub fn own(&self, name: &str) -> Option<Val> {
        let vars = self.vars.borrow();
        vars.iter().find(|m| *m.0 == *name).map(|m| m.1.clone())
    }

    /// The variable here or in the scopes around.
    pub fn get(&self, name: &str) -> Option<Val> {
        let mut scope = self;
        loop {
            if let Some(v) = scope.own(name) {
                return Some(v);
            }
            scope = scope.up.as_ref()?;
        }
    }
}

#[derive(Clone)]
pub enum Val {
    /// Something missing, with what to say if it is used.
    Undef(Arc<str>),
    None,
    Bool(bool),
    Int(i128),
    Float(f64),
    /// A text and whether it is a `Markup`, which `safe` and `escape` make.
    Str(Arc<str>, bool),
    List(Rc<Seq>),
    Tuple(Rc<Seq>),
    Dict(Rc<Dict>),
    Range(Range),
    /// What `keys`, `values` and `items` of a dict return, with the name of
    /// its type.
    View(&'static str, Rc<Seq>),
    /// An iterator, which gives each item once.
    Iter(Rc<Iter>),
    Space(Rc<Space>),
    Macro(Rc<Closure>),
    Loop(Rc<Loop>),
    /// A method of a value.
    Method(Rc<(Val, &'static str)>),
    /// A function that every template has.
    Func(&'static str),
}

pub struct Seq {
    pub items: Vec<Val>,
    depth: usize,
}

pub struct Dict {
    pub items: Vec<(Val, Val)>,
    depth: usize,
}

pub struct Iter {
    pub items: RefCell<VecDeque<Val>>,
    depth: usize,
}

#[derive(Clone, Copy)]
pub struct Range {
    pub start: i128,
    pub stop: i128,
    pub step: i128,
}

impl Range {
    pub fn len(&self) -> usize {
        let (from, to, step) = match self.step > 0 {
            true => (self.start, self.stop, self.step),
            false => (self.stop, self.start, -self.step),
        };
        if from < to {
            ((to - from - 1) / step + 1) as usize
        } else {
            0
        }
    }

    pub fn at(&self, i: usize) -> i128 {
        self.start + i as i128 * self.step
    }
}

/// A macro and the scope around it, which it reads when it is called.
pub struct Closure {
    pub def: Arc<Macro>,
    pub scope: Rc<Scope>,
}

/// The variable `loop`.
pub struct Loop {
    pub items: Rc<Seq>,
    pub at: Cell<usize>,
    pub depth: usize,
    /// The loop and the scope around it, if it is recursive.
    pub again: Option<(Arc<For>, Rc<Scope>)>,
}

/// The arguments of a call.
#[derive(Default)]
pub struct Args {
    pub pos: Vec<Val>,
    pub named: Vec<(Arc<str>, Val)>,
}

impl Args {
    /// The arguments of `what`, which takes `names` and needs the first
    /// `need` of them. An empty name can only be given by position.
    pub fn take<const N: usize>(
        self,
        what: &str,
        names: [&str; N],
        need: usize,
    ) -> Res<[Option<Val>; N]> {
        let mut out = [const { None }; N];
        if self.pos.len() > N {
            return fail(format!("`{what}` takes at most {N} arguments"));
        }
        for (slot, v) in out.iter_mut().zip(self.pos) {
            *slot = Some(v);
        }
        for (name, v) in self.named {
            match names.iter().position(|n| *n == &*name && !n.is_empty()) {
                Some(i) if out[i].is_none() => out[i] = Some(v),
                Some(_) => return fail(format!("`{what}` got `{name}` twice")),
                None => return fail(format!("`{what}` has no argument `{name}`")),
            }
        }
        if out[..need].iter().any(Option::is_none) {
            return fail(format!("`{what}` needs {need} arguments"));
        }
        Ok(out)
    }
}

/// The depth of a value that holds `items`.
fn depth_of<'a>(items: impl Iterator<Item = &'a Val>) -> Res<usize> {
    let depth = 1 + items.map(Val::depth).max().unwrap_or(0);
    if depth > MAX_DEPTH {
        return fail("lists and dicts nest too deeply");
    }
    Ok(depth)
}

pub fn seq(items: Vec<Val>) -> Res<Rc<Seq>> {
    let depth = depth_of(items.iter())?;
    Ok(Rc::new(Seq { items, depth }))
}

pub fn list(items: Vec<Val>) -> Res<Val> {
    Ok(Val::List(seq(items)?))
}

pub fn tuple(items: Vec<Val>) -> Res<Val> {
    Ok(Val::Tuple(seq(items)?))
}

pub fn iter(items: Vec<Val>) -> Res<Val> {
    let depth = depth_of(items.iter())?;
    let items = RefCell::new(items.into());
    Ok(Val::Iter(Rc::new(Iter { items, depth })))
}

/// A dict of members with different keys.
fn unique_dict(items: Vec<(Val, Val)>) -> Res<Val> {
    let depth = depth_of(items.iter().flat_map(|(k, v)| [k, v]))?;
    Ok(Val::Dict(Rc::new(Dict { items, depth })))
}

/// A dict where a later member replaces one of the same key.
pub fn dict(env: &Env, members: Vec<(Val, Val)>) -> Res<Val> {
    let mut items: Vec<(Val, Val)> = Vec::new();
    for (k, v) in members {
        hashable(&k)?;
        match position(env, &items, &k)? {
            Some(i) => items[i].1 = v,
            None => items.push((k, v)),
        }
    }
    unique_dict(items)
}

/// The place of the key `key`.
fn position(env: &Env, items: &[(Val, Val)], key: &Val) -> Res<Option<usize>> {
    env.burn(items.len() / 8)?;
    for (i, (k, _)) in items.iter().enumerate() {
        let same = match (k, key) {
            (Val::Str(a, _), Val::Str(b, _)) => a == b,
            _ => eq(env, k, key)?,
        };
        if same {
            return Ok(Some(i));
        }
    }
    Ok(None)
}

impl Dict {
    pub fn get(&self, env: &Env, key: &Val) -> Res<Option<Val>> {
        let i = position(env, &self.items, key)?;
        Ok(i.map(|i| self.items[i].1.clone()))
    }
}

pub fn hashable(v: &Val) -> Res<()> {
    match v {
        Val::List(_) | Val::Dict(_) => fail(format!("a {} cannot be a key", v.kind())),
        Val::Tuple(t) => t.items.iter().try_for_each(hashable),
        _ => Ok(()),
    }
}

impl From<&str> for Val {
    fn from(s: &str) -> Val {
        Val::Str(s.into(), false)
    }
}

impl From<String> for Val {
    fn from(s: String) -> Val {
        Val::Str(s.into(), false)
    }
}

impl From<usize> for Val {
    fn from(n: usize) -> Val {
        Val::Int(n as i128)
    }
}

impl Val {
    pub fn from_json(v: &Json, depth: usize) -> Res<Val> {
        if depth > MAX_DEPTH {
            return fail("a variable nests too deeply");
        }
        Ok(match v {
            Json::Null => Val::None,
            Json::Bool(b) => Val::Bool(*b),
            Json::Num(n) if n.contains(['.', 'e', 'E']) => match n.parse() {
                Ok(x) => Val::Float(x),
                Err(_) => return fail(format!("bad number {n}")),
            },
            Json::Num(n) => match n.parse() {
                Ok(i) => Val::Int(i),
                Err(_) => return fail(format!("the number {n} is too large")),
            },
            Json::Str(s) => s.as_str().into(),
            Json::Arr(items) => {
                let items = items.iter().map(|v| Val::from_json(v, depth + 1));
                list(items.collect::<Res<_>>()?)?
            }
            Json::Obj(members) => {
                let item = |(k, v): &(String, Json)| {
                    Ok((k.as_str().into(), Val::from_json(v, depth + 1)?))
                };
                unique_dict(members.iter().map(item).collect::<Res<_>>()?)?
            }
        })
    }

    fn depth(&self) -> usize {
        match self {
            Val::List(s) | Val::Tuple(s) | Val::View(_, s) => s.depth,
            Val::Dict(d) => d.depth,
            Val::Iter(i) => i.depth,
            Val::Loop(l) => l.items.depth + 1,
            Val::Method(m) => m.0.depth() + 1,
            _ => 0,
        }
    }

    /// Python's name of the type.
    pub fn kind(&self) -> &'static str {
        match self {
            Val::Undef(_) => "Undefined",
            Val::None => "NoneType",
            Val::Bool(_) => "bool",
            Val::Int(_) => "int",
            Val::Float(_) => "float",
            Val::Str(_, false) => "str",
            Val::Str(_, true) => "Markup",
            Val::List(_) => "list",
            Val::Tuple(_) => "tuple",
            Val::Dict(_) => "dict",
            Val::Range(_) => "range",
            Val::View(name, _) => name,
            Val::Iter(_) => "generator",
            Val::Space(_) => "Namespace",
            Val::Macro(_) => "Macro",
            Val::Loop(_) => "LoopContext",
            Val::Method(_) | Val::Func(_) => "function",
        }
    }

    pub fn truthy(&self) -> bool {
        match self {
            Val::Undef(_) | Val::None => false,
            Val::Bool(b) => *b,
            Val::Int(i) => *i != 0,
            Val::Float(x) => *x != 0.0,
            Val::Str(s, _) => !s.is_empty(),
            Val::List(s) | Val::Tuple(s) | Val::View(_, s) => !s.items.is_empty(),
            Val::Dict(d) => !d.items.is_empty(),
            Val::Range(r) => r.len() > 0,
            _ => true,
        }
    }

    /// Python's `len`.
    pub fn len(&self) -> Res<usize> {
        Ok(match self {
            Val::Undef(_) => 0,
            Val::Str(s, _) => s.chars().count(),
            Val::List(s) | Val::Tuple(s) | Val::View(_, s) => s.items.len(),
            Val::Dict(d) => d.items.len(),
            Val::Range(r) => r.len(),
            Val::Loop(l) => l.items.items.len(),
            _ => return fail(format!("a {} has no length", self.kind())),
        })
    }

    pub fn iterable(&self) -> bool {
        use Val::*;
        matches!(
            self,
            Undef(_)
                | Str(..)
                | List(_)
                | Tuple(_)
                | Dict(_)
                | Range(_)
                | View(..)
                | Iter(_)
                | Loop(_)
        )
    }

    /// The items that a loop over the value gives. This empties an iterator.
    pub fn items(&self, env: &Env) -> Res<Rc<Seq>> {
        let items: Vec<Val> = match self {
            Val::List(s) | Val::Tuple(s) | Val::View(_, s) => return Ok(s.clone()),
            Val::Undef(_) => Vec::new(),
            Val::Str(s, _) => {
                env.burn(s.len())?;
                let mut buf = [0; 4];
                s.chars()
                    .map(|c| Val::from(&*c.encode_utf8(&mut buf)))
                    .collect()
            }
            Val::Dict(d) => d.items.iter().map(|m| m.0.clone()).collect(),
            Val::Range(r) => (0..r.len()).map(|i| Val::Int(r.at(i))).collect(),
            Val::Iter(i) => i.items.take().into(),
            _ => return fail(format!("a {} cannot be iterated", self.kind())),
        };
        env.burn_items(items.len())?;
        seq(items)
    }

    /// The value as a whole number, which a bool is too.
    pub fn int(&self) -> Res<i128> {
        match self {
            Val::Bool(b) => Ok(*b as i128),
            Val::Int(i) => Ok(*i),
            Val::Undef(what) => fail(&**what),
            _ => fail(format!("expected a whole number, not a {}", self.kind())),
        }
    }

    pub fn str(&self) -> Res<&Arc<str>> {
        match self {
            Val::Str(s, _) => Ok(s),
            Val::Undef(what) => fail(&**what),
            _ => fail(format!("expected a string, not a {}", self.kind())),
        }
    }
}

/// A number of Python. A bool counts as 0 or 1.
#[derive(Clone, Copy)]
pub enum Num {
    Int(i128),
    Float(f64),
}

pub fn num(v: &Val) -> Option<Num> {
    match v {
        Val::Bool(b) => Some(Num::Int(*b as i128)),
        Val::Int(i) => Some(Num::Int(*i)),
        Val::Float(x) => Some(Num::Float(*x)),
        _ => None,
    }
}

impl Num {
    pub fn float(self) -> f64 {
        match self {
            Num::Int(i) => i as f64,
            Num::Float(x) => x,
        }
    }
}

fn cmp_num(a: Num, b: Num) -> Option<Ordering> {
    match (a, b) {
        (Num::Int(a), Num::Int(b)) => Some(a.cmp(&b)),
        (a, b) => a.float().partial_cmp(&b.float()),
    }
}

/// Python's `==`.
pub fn eq(env: &Env, a: &Val, b: &Val) -> Res<bool> {
    env.burn(1)?;
    if let (Some(a), Some(b)) = (num(a), num(b)) {
        return Ok(cmp_num(a, b) == Some(Ordering::Equal));
    }
    Ok(match (a, b) {
        (Val::Undef(_), Val::Undef(_)) | (Val::None, Val::None) => true,
        (Val::Str(a, _), Val::Str(b, _)) => {
            env.burn(a.len().min(b.len()) / 64)?;
            a == b
        }
        (Val::List(a), Val::List(b)) | (Val::Tuple(a), Val::Tuple(b)) => {
            a.items.len() == b.items.len() && differ(env, a, b)?.is_none()
        }
        (Val::Dict(a), Val::Dict(b)) => {
            if a.items.len() != b.items.len() {
                return Ok(false);
            }
            for (k, v) in &a.items {
                match b.get(env, k)? {
                    Some(w) if eq(env, v, &w)? => {}
                    _ => return Ok(false),
                }
            }
            true
        }
        (Val::Range(a), Val::Range(b)) => {
            let n = a.len();
            n == b.len() && (n == 0 || a.start == b.start) && (n < 2 || a.at(n - 1) == b.at(n - 1))
        }
        _ => same(a, b),
    })
}

/// The first place where two lists have different items.
fn differ(env: &Env, a: &Seq, b: &Seq) -> Res<Option<usize>> {
    for (i, (a, b)) in a.items.iter().zip(&b.items).enumerate() {
        if !eq(env, a, b)? {
            return Ok(Some(i));
        }
    }
    Ok(None)
}

/// Whether two values are one object, Python's `is`.
pub fn same(a: &Val, b: &Val) -> bool {
    match (a, b) {
        (Val::None, Val::None) => true,
        (Val::Bool(a), Val::Bool(b)) => a == b,
        (Val::Int(a), Val::Int(b)) => a == b,
        (Val::Str(a, _), Val::Str(b, _)) => a == b,
        (Val::List(a), Val::List(b)) | (Val::Tuple(a), Val::Tuple(b)) => Rc::ptr_eq(a, b),
        (Val::Dict(a), Val::Dict(b)) => Rc::ptr_eq(a, b),
        (Val::Iter(a), Val::Iter(b)) => Rc::ptr_eq(a, b),
        (Val::Space(a), Val::Space(b)) => Rc::ptr_eq(a, b),
        (Val::Macro(a), Val::Macro(b)) => Rc::ptr_eq(a, b),
        (Val::Loop(a), Val::Loop(b)) => Rc::ptr_eq(a, b),
        (Val::Func(a), Val::Func(b)) => a == b,
        _ => false,
    }
}

/// The order of two values for `<` and the like. `None` is for a NaN, which
/// has no order.
pub fn cmp(env: &Env, a: &Val, b: &Val) -> Res<Option<Ordering>> {
    env.burn(1)?;
    if let (Some(a), Some(b)) = (num(a), num(b)) {
        return Ok(cmp_num(a, b));
    }
    match (a, b) {
        (Val::Undef(what), _) | (_, Val::Undef(what)) => fail(&**what),
        (Val::Str(a, _), Val::Str(b, _)) => {
            env.burn(a.len().min(b.len()) / 64)?;
            Ok(Some(a.cmp(b)))
        }
        (Val::List(a), Val::List(b)) | (Val::Tuple(a), Val::Tuple(b)) => match differ(env, a, b)? {
            Some(i) => cmp(env, &a.items[i], &b.items[i]),
            None => Ok(Some(a.items.len().cmp(&b.items.len()))),
        },
        _ => fail(format!("a {} and a {} have no order", a.kind(), b.kind())),
    }
}

/// Python's `item in all`.
pub fn contains(env: &Env, all: &Val, item: &Val) -> Res<bool> {
    match all {
        Val::Str(s, _) => {
            env.burn(s.len() / 64)?;
            Ok(s.contains(&**item.str()?))
        }
        Val::Dict(d) => {
            hashable(item)?;
            Ok(d.get(env, item)?.is_some())
        }
        _ => {
            for v in &all.items(env)?.items {
                if eq(env, v, item)? {
                    return Ok(true);
                }
            }
            Ok(false)
        }
    }
}

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Math {
    Add,
    Sub,
    Mul,
    Div,
    Floor,
    Mod,
    Pow,
}

/// Python's `a op b`.
pub fn math(env: &Env, op: Math, a: &Val, b: &Val) -> Res<Val> {
    if let (Some(a), Some(b)) = (num(a), num(b)) {
        return match (a, b) {
            (Num::Int(a), Num::Int(b)) => int_math(op, a, b),
            (a, b) => float_math(op, a.float(), b.float()).map(Val::Float),
        };
    }
    match (op, a, b) {
        (Math::Mod, Val::Str(s, safe), _) => {
            let s = text::printf(env, s, b, *safe)?;
            Ok(Val::Str(s.into(), *safe))
        }
        (_, Val::Undef(what), _) | (_, _, Val::Undef(what)) => fail(&**what),
        (Math::Add, Val::Str(s, x), Val::Str(t, y)) => {
            env.burn_text(s.len() + t.len())?;
            let (mut s, mut t) = (s.clone(), t.clone());
            // A `Markup` escapes the text that is added to it.
            if *x && !y {
                t = text::escape(&t).into();
            } else if *y && !x {
                s = text::escape(&s).into();
            }
            Ok(Val::Str([&*s, &*t].concat().into(), *x || *y))
        }
        (Math::Add, Val::List(s), Val::List(t)) | (Math::Add, Val::Tuple(s), Val::Tuple(t)) => {
            env.burn_items(s.items.len() + t.items.len())?;
            let both = seq([&s.items[..], &t.items].concat())?;
            Ok(match a {
                Val::List(_) => Val::List(both),
                _ => Val::Tuple(both),
            })
        }
        (Math::Mul, s, n) if num(n).is_some() => repeat(env, s, n.int()?),
        (Math::Mul, n, s) if num(n).is_some() => repeat(env, s, n.int()?),
        _ => fail(format!(
            "cannot compute {op:?} of a {} and a {}",
            a.kind(),
            b.kind()
        )),
    }
}

/// `+v` and `-v`, for the sign 1 or -1.
pub fn signed(sign: i128, v: &Val) -> Res<Val> {
    match (num(v), v) {
        (Some(Num::Int(i)), _) => int_math(Math::Mul, sign, i),
        (Some(Num::Float(x)), _) => Ok(Val::Float(x * sign as f64)),
        (_, Val::Undef(what)) => fail(&**what),
        _ => fail(format!("a {} has no sign", v.kind())),
    }
}

/// `v * n` for a text or a list.
fn repeat(env: &Env, v: &Val, n: i128) -> Res<Val> {
    let n = usize::try_from(n.max(0)).unwrap_or(usize::MAX);
    match v {
        Val::Str(s, safe) => {
            env.burn_text(s.len().saturating_mul(n))?;
            Ok(Val::Str(
                s.repeat(if s.is_empty() { 0 } else { n }).into(),
                *safe,
            ))
        }
        Val::List(s) | Val::Tuple(s) => {
            env.burn_items(s.items.len().saturating_mul(n))?;
            let n = if s.items.is_empty() { 0 } else { n };
            let n = n * s.items.len();
            let items = seq(s.items.iter().cycle().take(n).cloned().collect())?;
            Ok(match v {
                Val::List(_) => Val::List(items),
                _ => Val::Tuple(items),
            })
        }
        _ => fail(format!("cannot repeat a {}", v.kind())),
    }
}

fn int_math(op: Math, a: i128, b: i128) -> Res<Val> {
    if b == 0 && matches!(op, Math::Div | Math::Floor | Math::Mod) {
        return fail("division by zero");
    }
    let value = match op {
        Math::Add => a.checked_add(b),
        Math::Sub => a.checked_sub(b),
        Math::Mul => a.checked_mul(b),
        Math::Div => return Ok(Val::Float(a as f64 / b as f64)),
        // Python rounds down and the remainder has the sign of `b`.
        Math::Floor => a.checked_div(b).map(|q| {
            let down = a % b != 0 && (a < 0) != (b < 0);
            q - down as i128
        }),
        Math::Mod => a.checked_rem(b).map(|r| {
            let other = r != 0 && (r < 0) != (b < 0);
            if other { r + b } else { r }
        }),
        Math::Pow if b < 0 => return float_math(op, a as f64, b as f64).map(Val::Float),
        Math::Pow => match a {
            0 | 1 if b > 0 => Some(a),
            -1 => Some(if b % 2 == 0 { 1 } else { -1 }),
            _ => u32::try_from(b).ok().and_then(|b| a.checked_pow(b)),
        },
    };
    match value {
        Some(v) => Ok(Val::Int(v)),
        None => fail("the whole number is too large"),
    }
}

fn float_math(op: Math, a: f64, b: f64) -> Res<f64> {
    if b == 0.0 && matches!(op, Math::Div | Math::Floor | Math::Mod) {
        return fail("division by zero");
    }
    // Python's remainder has the sign of `b`.
    let rem = || {
        let r = a % b;
        if r == 0.0 {
            0f64.copysign(b)
        } else if (r < 0.0) != (b < 0.0) {
            r + b
        } else {
            r
        }
    };
    Ok(match op {
        Math::Add => a + b,
        Math::Sub => a - b,
        Math::Mul => a * b,
        Math::Div => a / b,
        Math::Mod => rem(),
        Math::Floor => {
            let q = (a - rem()) / b;
            if q == 0.0 {
                0f64.copysign(a / b)
            } else {
                q.round()
            }
        }
        Math::Pow => {
            if a == 0.0 && b < 0.0 {
                return fail("0 cannot have a negative power");
            }
            let x = a.powf(b);
            if x.is_nan() && !a.is_nan() && !b.is_nan() {
                return fail("the power is not a real number");
            }
            if x.is_infinite() && a.is_finite() && b.is_finite() {
                return fail("the power is too large");
            }
            x
        }
    })
}

/// The names of the methods of a value. The second list has those that
/// change it, which no template may use.
fn method_names(v: &Val) -> (&'static [&'static str], &'static [&'static str]) {
    match v {
        Val::Str(..) => (
            &[
                "capitalize",
                "casefold",
                "center",
                "count",
                "encode",
                "endswith",
                "expandtabs",
                "find",
                "format",
                "format_map",
                "index",
                "isalnum",
                "isalpha",
                "isascii",
                "isdecimal",
                "isdigit",
                "isidentifier",
                "islower",
                "isnumeric",
                "isprintable",
                "isspace",
                "istitle",
                "isupper",
                "join",
                "ljust",
                "lower",
                "lstrip",
                "maketrans",
                "partition",
                "removeprefix",
                "removesuffix",
                "replace",
                "rfind",
                "rindex",
                "rjust",
                "rpartition",
                "rsplit",
                "rstrip",
                "split",
                "splitlines",
                "startswith",
                "strip",
                "swapcase",
                "title",
                "translate",
                "upper",
                "zfill",
            ],
            &[],
        ),
        Val::Dict(_) => (
            &["copy", "fromkeys", "get", "items", "keys", "values"],
            &["clear", "pop", "popitem", "setdefault", "update"],
        ),
        Val::List(_) => (
            &["copy", "count", "index"],
            &[
                "append", "clear", "extend", "insert", "pop", "remove", "reverse", "sort",
            ],
        ),
        Val::Tuple(_) | Val::Range(_) => (&["count", "index"], &[]),
        Val::Loop(_) => (&["changed", "cycle"], &[]),
        _ => (&[], &[]),
    }
}

/// What Python's `getattr` finds.
fn attribute(v: &Val, name: &str) -> Option<Val> {
    let (methods, unsafe_ones) = method_names(v);
    if unsafe_ones.contains(&name) {
        let what = format!(
            "a template may not use `{name}`, which changes a {}",
            v.kind()
        );
        return Some(Val::Undef(what.into()));
    }
    if let Some(m) = methods.iter().find(|m| **m == name) {
        return Some(Val::Method(Rc::new((v.clone(), m))));
    }
    match v {
        Val::Space(s) => s.own(name),
        Val::Loop(l) => {
            let (i, n) = (l.at.get(), l.items.items.len());
            let item = |i: usize, what: &str| match l.items.items.get(i) {
                Some(v) => v.clone(),
                None => Val::Undef(format!("there is no {what} item").into()),
            };
            Some(match name {
                "index" => (i + 1).into(),
                "index0" => i.into(),
                "revindex" => (n - i).into(),
                "revindex0" => (n - i - 1).into(),
                "first" => Val::Bool(i == 0),
                "last" => Val::Bool(i + 1 == n),
                "length" => n.into(),
                "previtem" => item(i.wrapping_sub(1), "previous"),
                "nextitem" => item(i + 1, "next"),
                "depth" => (l.depth + 1).into(),
                "depth0" => l.depth.into(),
                _ => return None,
            })
        }
        _ => None,
    }
}

/// `v.name`, which looks for an attribute and then for an item.
pub fn getattr(env: &Env, v: &Val, name: &Arc<str>) -> Res<Val> {
    if let Val::Undef(what) = v {
        return fail(&**what);
    }
    if let Some(v) = attribute(v, name) {
        return Ok(v);
    }
    if let Val::Dict(d) = v
        && let Some(v) = d.get(env, &Val::Str(name.clone(), false))?
    {
        return Ok(v);
    }
    let what = format!("a {} has no attribute `{name}`", v.kind());
    Ok(Val::Undef(what.into()))
}

/// The item of `v` at the place `i`, which counts from the end if negative.
fn nth(env: &Env, v: &Val, i: i128) -> Res<Option<Val>> {
    let n = v.len()?;
    let i = if i < 0 { i + n as i128 } else { i };
    let Some(i) = usize::try_from(i).ok().filter(|i| *i < n) else {
        return Ok(None);
    };
    Ok(match v {
        Val::List(s) | Val::Tuple(s) => Some(s.items[i].clone()),
        Val::Range(r) => Some(Val::Int(r.at(i))),
        Val::Str(s, safe) => {
            env.burn(s.len() / 16)?;
            let c = s.chars().nth(i).map(|c| c.to_string());
            c.map(|c| Val::Str(c.into(), *safe))
        }
        _ => None,
    })
}

/// `v[key]`, which looks for an item and then for an attribute.
pub fn getitem(env: &Env, v: &Val, key: &Val) -> Res<Val> {
    let found = match (v, key) {
        (Val::Undef(what), _) => return fail(&**what),
        (Val::Dict(d), key) if hashable(key).is_ok() => d.get(env, key)?,
        (Val::List(_) | Val::Tuple(_) | Val::Range(_) | Val::Str(..), key) => match key {
            Val::Int(_) | Val::Bool(_) => nth(env, v, key.int()?)?,
            _ => None,
        },
        _ => None,
    };
    if let Some(v) = found {
        return Ok(v);
    }
    if let Val::Str(name, _) = key
        && let Some(v) = attribute(v, name)
    {
        return Ok(v);
    }
    let what = format!("a {} has no item {}", v.kind(), text::repr(env, key)?);
    Ok(Val::Undef(what.into()))
}

/// `v[start:stop:step]`.
pub fn slice(env: &Env, v: &Val, parts: [Option<Val>; 3]) -> Res<Val> {
    if let Val::Undef(what) = v {
        return fail(&**what);
    }
    let int = |v: &Option<Val>| match v {
        None | Some(Val::None) => Ok(None),
        Some(v) => v.int().map(Some),
    };
    let (start, stop) = (int(&parts[0])?, int(&parts[1])?);
    let step = int(&parts[2])?.unwrap_or(1);
    if step == 0 {
        return fail("the step of a slice cannot be 0");
    }
    let n = v.len()? as i128;
    let up = step > 0;
    let (low, high) = if up { (0, n) } else { (-1, n - 1) };
    let place = |i: Option<i128>, default| match i {
        None => default,
        Some(i) => (if i < 0 { i.saturating_add(n) } else { i }).clamp(low, high),
    };
    let range = Range {
        start: place(start, if up { low } else { high }),
        stop: place(stop, if up { high } else { low }),
        // No longer step makes a difference.
        step: step.clamp(-i64::MAX as i128, i64::MAX as i128),
    };
    let places = (0..range.len()).map(|i| range.at(i) as usize);
    env.burn_items(range.len())?;
    let pick = |s: &Seq| seq(places.clone().map(|i| s.items[i].clone()).collect());
    match v {
        Val::List(s) => Ok(Val::List(pick(s)?)),
        Val::Tuple(s) => Ok(Val::Tuple(pick(s)?)),
        Val::Str(s, safe) => {
            env.burn(s.len() / 16)?;
            let s: String = if s.is_ascii() {
                places.map(|i| s.as_bytes()[i] as char).collect()
            } else {
                let chars: Vec<char> = s.chars().collect();
                places.map(|i| chars[i]).collect()
            };
            Ok(Val::Str(s.into(), *safe))
        }
        Val::Range(r) => {
            // The numbers stay far from the largest one.
            let step = r.step.checked_mul(range.step);
            let Some(step) = step.filter(|s| s.unsigned_abs() < 1 << 100) else {
                return fail("the step of a range is too large");
            };
            Ok(Val::Range(Range {
                start: r.start + range.start * r.step,
                stop: r.start + range.stop * r.step,
                step,
            }))
        }
        _ => fail(format!("a {} cannot be sliced", v.kind())),
    }
}
