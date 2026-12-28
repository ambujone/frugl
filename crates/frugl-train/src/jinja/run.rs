//! Runs the statements of a template.

use super::Written;
use super::filters::{compare, filter, test};
use super::methods::{FUNCTIONS, function, method, set_attr};
use super::parse::{Block, Body, CallArgs, Expr, For, Macro, Name, Step, Stmt, Target};
use super::text::str_of;
use super::value::*;
use crate::json::Json;
use std::cell::Cell;
use std::rc::Rc;
use std::sync::Arc;

/// How deeply statements, expressions and calls of macros may nest in a
/// run. The stack of a thread has room for this many.
const MAX_CALLS: usize = 200;

/// The most bytes that a template may write. A chat of a million tokens has
/// about 4 MB.
const MAX_TEXT: usize = 16 << 20;

struct Run {
    env: Env,
    /// What the template wrote, and after it the texts that the macros and
    /// blocks which run now wrote.
    outs: Vec<String>,
    /// The start of each generation block in the first of `outs` and the
    /// number of its characters.
    marks: Vec<(usize, usize)>,
    calls: usize,
}

/// How a statement ends.
#[derive(PartialEq)]
enum Flow {
    Next,
    Break,
    Continue,
}

pub fn render(block: &Block, vars: &[(&str, Json)]) -> Res<Written> {
    let given = Scope::default();
    for (name, v) in vars {
        given.set(&(*name).into(), Val::from_json(v, 0).map_err(|e| e.at(1))?);
    }
    let mut run = Run {
        env: Env::new(),
        outs: vec![String::new()],
        marks: Vec::new(),
        calls: 0,
    };
    run.block(block, &Scope::inside(&Rc::new(given)))?;
    let text = run.outs.swap_remove(0);
    let byte = |start: usize, n: usize| {
        let i = text[start..].char_indices().nth(n).map(|c| c.0);
        i.map_or(text.len(), |i| start + i)
    };
    let marked = run.marks.iter().map(|(at, n)| *at..byte(*at, *n)).collect();
    Ok(Written { text, marked })
}

impl Run {
    /// Runs `f` one call deeper.
    fn deeper<T>(&mut self, f: impl FnOnce(&mut Self) -> Res<T>) -> Res<T> {
        self.env.burn(8)?;
        if self.calls == MAX_CALLS {
            return fail("the template calls itself too deeply");
        }
        self.calls += 1;
        let v = f(self);
        self.calls -= 1;
        v
    }

    fn write(&mut self, s: &str) -> Res<()> {
        self.env.burn_text(s.len())?;
        if let Some(out) = self.outs.last_mut() {
            if out.len() + s.len() > MAX_TEXT {
                return fail("the template writes more than 16 MB");
            }
            *out += s;
        }
        Ok(())
    }

    /// Runs `f` and returns what it wrote.
    fn capture(&mut self, f: impl FnOnce(&mut Self) -> Res<Flow>) -> Res<(String, Flow)> {
        self.outs.push(String::new());
        let flow = f(self);
        let out = self.outs.pop().unwrap_or_default();
        Ok((out, flow?))
    }

    /// Runs a block with the scope `scope`, which is new.
    fn block(&mut self, block: &Block, scope: &Rc<Scope>) -> Res<Flow> {
        for name in &block.unset {
            if scope.own(name).is_none() {
                scope.set(name, missing(name));
            }
        }
        self.body(&block.body, scope)
    }

    fn body(&mut self, body: &Body, scope: &Rc<Scope>) -> Res<Flow> {
        self.deeper(|run| {
            for (line, stmt) in body {
                let flow = run.statement(stmt, scope).map_err(|e| e.at(*line))?;
                if flow != Flow::Next {
                    return Ok(flow);
                }
            }
            Ok(Flow::Next)
        })
    }

    fn statement(&mut self, stmt: &Stmt, scope: &Rc<Scope>) -> Res<Flow> {
        match stmt {
            Stmt::Text(s) => self.write(s)?,
            Stmt::Print(e) => {
                let v = self.eval(e, scope)?;
                self.print(&v)?;
            }
            Stmt::If(tests, otherwise) => {
                for (test, body) in tests {
                    if self.eval(test, scope)?.truthy() {
                        return self.body(body, scope);
                    }
                }
                return self.body(otherwise, scope);
            }
            Stmt::For(f) => {
                let items = self.eval(&f.items, scope)?;
                return self.for_(f, &items, scope, 0);
            }
            Stmt::Set(target, e) => {
                let v = self.eval(e, scope)?;
                self.assign(target, v, scope)?;
            }
            Stmt::Break => return Ok(Flow::Break),
            Stmt::Continue => return Ok(Flow::Continue),
            _ => return self.captured(stmt, scope),
        }
        Ok(Flow::Next)
    }

    /// The statements that have a block of their own. Each has a function,
    /// as a small one takes less of the stack.
    fn captured(&mut self, stmt: &Stmt, scope: &Rc<Scope>) -> Res<Flow> {
        match stmt {
            Stmt::SetBlock(target, steps, block) => {
                self.filtered(Some(target), steps, block, scope)
            }
            Stmt::Filter(steps, block) => self.filtered(None, steps, block, scope),
            Stmt::With(vars, block) => {
                let inside = Scope::inside(scope);
                self.with(vars, scope, &inside)?;
                self.block(block, &inside)
            }
            Stmt::Generation(block) => {
                let inside = Scope::inside(scope);
                let (out, _) = self.capture(|run| run.block(block, &inside))?;
                self.marks.push((self.outs[0].len(), out.chars().count()));
                self.write(&out)?;
                Ok(Flow::Next)
            }
            Stmt::Macro(def) => {
                scope.set(&def.name, self.closure(def, scope));
                Ok(Flow::Next)
            }
            Stmt::Call(f, args, body) => {
                let f = self.eval(f, scope)?;
                let mut args = self.args(args, scope)?;
                args.named
                    .push(("caller".into(), self.closure(body, scope)));
                let v = self.call(&f, args)?;
                self.print(&v)?;
                Ok(Flow::Next)
            }
            _ => Ok(Flow::Next),
        }
    }

    fn print(&mut self, v: &Val) -> Res<()> {
        let s = str_of(&self.env, v)?;
        self.write(&s)
    }

    /// Sets `target` to what a block writes, or writes it after its filters.
    fn filtered(
        &mut self,
        target: Option<&Target>,
        steps: &[(usize, Step)],
        block: &Block,
        scope: &Rc<Scope>,
    ) -> Res<Flow> {
        let inside = Scope::inside(scope);
        let (out, flow) = self.capture(|run| run.block(block, &inside))?;
        if flow == Flow::Next {
            let v = self.steps(out.into(), steps, &inside)?;
            match target {
                Some(target) => self.assign(target, v, scope)?,
                None => self.print(&v)?,
            }
        }
        Ok(flow)
    }

    fn with(&mut self, vars: &[(Target, Expr)], scope: &Rc<Scope>, inside: &Rc<Scope>) -> Res<()> {
        for (target, e) in vars {
            let v = self.eval(e, scope)?;
            self.assign(target, v, inside)?;
        }
        Ok(())
    }

    /// A macro with the scope that it is defined in.
    fn closure(&mut self, def: &Arc<Macro>, scope: &Rc<Scope>) -> Val {
        let mut scopes = self.env.scopes.borrow_mut();
        if !scopes.last().is_some_and(|s| Rc::ptr_eq(s, scope)) {
            scopes.push(scope.clone());
        }
        Val::Macro(Rc::new(Closure {
            def: def.clone(),
            scope: scope.clone(),
        }))
    }

    fn for_(&mut self, f: &Arc<For>, items: &Val, scope: &Rc<Scope>, depth: usize) -> Res<Flow> {
        let mut items = items.items(&self.env)?;
        if let Some(test) = &f.test {
            items = self.chosen(&f.target, &items, test, scope)?;
        }
        let state = Rc::new(Loop {
            items: items.clone(),
            at: Cell::new(0),
            depth,
            again: f.recursive.then(|| (f.clone(), scope.clone())),
        });
        // As in Jinja2, a body that ends in `continue` or `break` does not
        // count as run.
        let mut ran = false;
        for (i, v) in items.items.iter().enumerate() {
            state.at.set(i);
            let inside = Scope::inside(scope);
            inside.set(&"loop".into(), Val::Loop(state.clone()));
            self.assign(&f.target, v.clone(), &inside)?;
            match self.block(&f.body, &inside)? {
                Flow::Next => ran = true,
                Flow::Continue => {}
                Flow::Break => break,
            }
        }
        if ran {
            return Ok(Flow::Next);
        }
        self.block(&f.otherwise, &Scope::inside(scope))
    }

    /// The items of a loop that pass its test.
    fn chosen(
        &mut self,
        target: &Target,
        items: &Seq,
        test: &Expr,
        scope: &Rc<Scope>,
    ) -> Res<Rc<Seq>> {
        let mut out = Vec::new();
        for v in &items.items {
            let inside = Scope::inside(scope);
            self.assign(target, v.clone(), &inside)?;
            if self.eval(test, &inside)?.truthy() {
                out.push(v.clone());
            }
        }
        seq(out)
    }

    fn assign(&mut self, target: &Target, v: Val, scope: &Rc<Scope>) -> Res<()> {
        match target {
            Target::Name(name) => scope.set(name, v),
            Target::Attr(name, attr) => match scope.get(name) {
                Some(Val::Space(space)) => set_attr(&space, attr, v)?,
                _ => return fail(format!("`{name}` is not a namespace")),
            },
            Target::Tuple(targets) => {
                let items = v.items(&self.env)?;
                if items.items.len() != targets.len() {
                    return fail(format!(
                        "cannot give {} values to {} names",
                        items.items.len(),
                        targets.len()
                    ));
                }
                for (t, v) in targets.iter().zip(&items.items) {
                    self.assign(t, v.clone(), scope)?;
                }
            }
        }
        Ok(())
    }

    fn eval(&mut self, e: &Expr, scope: &Rc<Scope>) -> Res<Val> {
        match e {
            Expr::None => Ok(Val::None),
            Expr::Bool(b) => Ok(Val::Bool(*b)),
            Expr::Int(i) => Ok(Val::Int(*i)),
            Expr::Float(x) => Ok(Val::Float(*x)),
            Expr::Str(s) => Ok(Val::Str(s.clone(), false)),
            Expr::Name(name) => self.name(name, scope),
            Expr::Post(first, steps) => self.deeper(|run| {
                let v = run.eval(first, scope)?;
                run.steps(v, steps, scope)
            }),
            _ => self.deeper(|run| run.operation(e, scope)),
        }
    }

    fn name(&mut self, name: &Name, scope: &Rc<Scope>) -> Res<Val> {
        self.env.burn(1)?;
        Ok(match scope.get(name) {
            Some(v) => v,
            None => match FUNCTIONS.iter().find(|f| ***f == **name) {
                Some(f) => Val::Func(f),
                None => missing(name),
            },
        })
    }

    fn all(&mut self, items: &[Expr], scope: &Rc<Scope>) -> Res<Vec<Val>> {
        items.iter().map(|e| self.eval(e, scope)).collect()
    }

    fn operation(&mut self, e: &Expr, scope: &Rc<Scope>) -> Res<Val> {
        match e {
            Expr::List(items) => list(self.all(items, scope)?),
            Expr::Tuple(items) => tuple(self.all(items, scope)?),
            Expr::Dict(items) => self.dict(items, scope),
            Expr::Cond(parts) => match (self.eval(&parts.0, scope)?.truthy(), &parts.2) {
                (true, _) => self.eval(&parts.1, scope),
                (false, Some(e)) => self.eval(e, scope),
                (false, None) => Ok(Val::Undef("an `if` without `else` has no value".into())),
            },
            Expr::Any(items) => self.logic(items, true, scope),
            Expr::All(items) => self.logic(items, false, scope),
            Expr::Not(e) => Ok(Val::Bool(!self.eval(e, scope)?.truthy())),
            Expr::Compare(first, rest) => self.compare(first, rest, scope),
            Expr::Math(first, rest) => self.math(first, rest, scope),
            Expr::Join(items) => {
                let items = self.all(items, scope)?;
                self.join(&items)
            }
            Expr::Neg(e) => signed(-1, &self.eval(e, scope)?),
            Expr::Pos(e) => signed(1, &self.eval(e, scope)?),
            // `eval` has the others.
            _ => Ok(Val::None),
        }
    }

    fn dict(&mut self, items: &[(Expr, Expr)], scope: &Rc<Scope>) -> Res<Val> {
        let mut members = Vec::new();
        for (k, v) in items {
            members.push((self.eval(k, scope)?, self.eval(v, scope)?));
        }
        dict(&self.env, members)
    }

    /// The first of `items` that is as `any`, or the last one.
    fn logic(&mut self, items: &[Expr], any: bool, scope: &Rc<Scope>) -> Res<Val> {
        let mut v = Val::None;
        for e in items {
            v = self.eval(e, scope)?;
            if v.truthy() == any {
                break;
            }
        }
        Ok(v)
    }

    fn compare(
        &mut self,
        first: &Expr,
        rest: &[(&'static str, Expr)],
        scope: &Rc<Scope>,
    ) -> Res<Val> {
        let mut left = self.eval(first, scope)?;
        for (op, e) in rest {
            let right = self.eval(e, scope)?;
            if !compare(&self.env, op, &left, &right)? {
                return Ok(Val::Bool(false));
            }
            left = right;
        }
        Ok(Val::Bool(true))
    }

    fn math(&mut self, first: &Expr, rest: &[(Math, Expr)], scope: &Rc<Scope>) -> Res<Val> {
        let mut left = self.eval(first, scope)?;
        for (op, e) in rest {
            let right = self.eval(e, scope)?;
            left = math(&self.env, *op, &left, &right)?;
        }
        Ok(left)
    }

    fn join(&mut self, items: &[Val]) -> Res<Val> {
        let mut out = String::new();
        for v in items {
            let s = str_of(&self.env, v)?;
            self.env.burn_text(s.len())?;
            out += &s;
        }
        Ok(out.into())
    }

    fn steps(&mut self, mut v: Val, steps: &[(usize, Step)], scope: &Rc<Scope>) -> Res<Val> {
        for (line, step) in steps {
            v = self.step(&v, step, scope).map_err(|e| e.at(*line))?;
        }
        Ok(v)
    }

    fn step(&mut self, v: &Val, step: &Step, scope: &Rc<Scope>) -> Res<Val> {
        match step {
            Step::Attr(name) => getattr(&self.env, v, name),
            Step::Item(key) => {
                let key = self.eval(key, scope)?;
                getitem(&self.env, v, &key)
            }
            Step::Slice(parts) => self.slice(v, parts, scope),
            Step::Call(args) | Step::Filter(_, args) | Step::Test(_, args, _) => {
                let args = self.args(args, scope)?;
                match step {
                    Step::Filter(name, _) => filter(&self.env, name, v, args),
                    Step::Test(name, _, wanted) => {
                        Ok(Val::Bool(test(&self.env, name, v, args)? == *wanted))
                    }
                    _ => self.call(v, args),
                }
            }
        }
    }

    fn slice(&mut self, v: &Val, parts: &[Option<Expr>; 3], scope: &Rc<Scope>) -> Res<Val> {
        let mut part = |i: usize| match &parts[i] {
            Some(e) => self.eval(e, scope).map(Some),
            None => Ok(None),
        };
        let parts = [part(0)?, part(1)?, part(2)?];
        slice(&self.env, v, parts)
    }

    fn args(&mut self, args: &CallArgs, scope: &Rc<Scope>) -> Res<Args> {
        let mut pos = self.all(&args.pos, scope)?;
        let mut named = Vec::new();
        for (name, e) in &args.named {
            named.push((name.clone(), self.eval(e, scope)?));
        }
        if let Some(e) = &args.star {
            let more = self.eval(e, scope)?.items(&self.env)?;
            self.env.burn(more.items.len())?;
            pos.extend(more.items.iter().cloned());
        }
        if let Some(e) = &args.stars {
            let Val::Dict(more) = self.eval(e, scope)? else {
                return fail("`**` needs a dict");
            };
            for (k, v) in &more.items {
                let k = k.str()?;
                if named.iter().any(|a| a.0 == *k) {
                    return fail(format!("the argument `{k}` is there twice"));
                }
                named.push((k.clone(), v.clone()));
            }
        }
        Ok(Args { pos, named })
    }

    fn call(&mut self, f: &Val, args: Args) -> Res<Val> {
        match f {
            Val::Func(name) => function(&self.env, name, args),
            Val::Method(m) => method(&self.env, &m.0, m.1, args),
            Val::Macro(m) => self.macro_(m, args),
            Val::Loop(l) => self.again(l, args),
            Val::Undef(what) => fail(&**what),
            _ => fail(format!("a {} cannot be called", f.kind())),
        }
    }

    /// Runs a recursive loop with other items.
    fn again(&mut self, l: &Loop, args: Args) -> Res<Val> {
        let [items] = args.take("loop", ["iterable"], 1)?;
        let (Some((f, scope)), Some(items)) = (&l.again, items) else {
            return fail("only a loop with `recursive` can call itself");
        };
        let (out, _) = self.capture(|run| run.for_(f, &items, scope, l.depth + 1))?;
        Ok(out.into())
    }

    fn macro_(&mut self, m: &Closure, args: Args) -> Res<Val> {
        let scope = self.bind(m, args)?;
        let (out, _) = self.capture(|run| run.block(&m.def.body, &scope))?;
        Ok(out.into())
    }

    /// The scope of a macro with its arguments.
    fn bind(&mut self, m: &Closure, args: Args) -> Res<Rc<Scope>> {
        let def = &m.def;
        let scope = Scope::inside(&m.scope);
        let Args { pos, mut named } = args;
        let given = pos.len();
        let mut pos = pos.into_iter();
        let mut take = |name: &str| {
            let i = named.iter().position(|a| *a.0 == *name)?;
            Some(named.remove(i).1)
        };
        // A default can read the parameters before it but not those after.
        let mut open = Vec::new();
        for (name, default) in &def.params {
            let v = pos.next().or_else(|| take(name));
            if v.is_none() {
                open.push((name, default));
            }
            let what = format!("the parameter `{name}` of `{}` is not given", def.name);
            scope.set(name, v.unwrap_or(Val::Undef(what.into())));
        }
        if def.caller {
            let caller = take("caller").filter(|c| !matches!(c, Val::None));
            let none = || Val::Undef("the macro has no caller".into());
            scope.set(&"caller".into(), caller.unwrap_or_else(none));
        }
        if def.kwargs {
            let named = named.drain(..).map(|(k, v)| (Val::Str(k, false), v));
            let named = dict(&self.env, named.collect())?;
            scope.set(&"kwargs".into(), named);
        }
        if let Some((name, _)) = named.first() {
            return fail(format!(
                "the macro `{}` has no parameter `{name}`",
                def.name
            ));
        }
        if def.varargs {
            scope.set(&"varargs".into(), tuple(pos.collect())?);
        } else if pos.next().is_some() {
            return fail(format!(
                "the macro `{}` takes {} arguments, not {given}",
                def.name,
                def.params.len()
            ));
        }
        for (name, default) in open {
            if let Some(e) = default {
                let v = self.eval(e, &scope)?;
                scope.set(name, v);
            }
        }
        Ok(scope)
    }
}

/// The value of a variable that is not there.
fn missing(name: &str) -> Val {
    Val::Undef(format!("`{name}` is not defined").into())
}
