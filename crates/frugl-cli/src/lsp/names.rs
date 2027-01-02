//! What a name in a program stands for.

use frugl_front::*;

/// What the name under the cursor stands for.
pub enum Target<'a> {
    /// A constant, a model, a function or an optimizer.
    Item(&'a Item),
    /// A param of a model.
    Param(&'a ParamDecl),
    /// A `let`, a parameter, a shape variable or a loop's variable.
    Local(Span),
}

/// The place that names what is at byte `at`. `None` for the parts and the
/// builtins, which have no file.
pub fn definition(program: &Program, at: usize) -> Option<Span> {
    let span = match target(program, at)? {
        Target::Item(i) => i.name().span,
        Target::Param(p) => p.name.span,
        Target::Local(span) => span,
    };
    (!span.in_part()).then_some(span)
}

/// What the name at byte `at` stands for.
pub fn target(program: &Program, at: usize) -> Option<Target<'_>> {
    let mut finder = Finder {
        program,
        at: at as u32,
        locals: Vec::new(),
        found: None,
    };
    for item in &program.items {
        if !item.name().span.in_part() {
            finder.item(item);
            finder.locals.clear();
        }
    }
    finder.found
}

struct Local<'a> {
    name: &'a str,
    span: Span,
    /// The model that it is, as in `m: GPT2`.
    model: Option<&'a str>,
}

/// Walks a program with the names in scope until it meets byte `at`.
struct Finder<'a> {
    program: &'a Program,
    at: u32,
    locals: Vec<Local<'a>>,
    found: Option<Target<'a>>,
}

impl<'a> Finder<'a> {
    fn here(&self, span: Span) -> bool {
        self.found.is_none() && span.lo <= self.at && self.at <= span.hi
    }

    fn lookup(&self, name: &str) -> Option<&'a Item> {
        let mut items = self.program.items.iter();
        items.find(|i| !matches!(i, Item::Train(_)) && i.name().name == name)
    }

    /// The use of a constant, a model, a function or an optimizer.
    fn global(&mut self, name: &Ident) {
        if self.here(name.span) {
            self.found = self.lookup(&name.name).map(Target::Item);
        }
    }

    fn declare(&mut self, name: &'a Ident, model: Option<&'a str>) {
        if self.here(name.span) {
            self.found = Some(Target::Local(name.span));
        }
        self.locals.push(Local {
            name: &name.name,
            span: name.span,
            model,
        });
    }

    fn local(&self, name: &str) -> Option<&Local<'a>> {
        self.locals.iter().rev().find(|l| l.name == name)
    }

    fn name(&mut self, name: &str, span: Span) {
        if self.here(span) {
            self.found = match self.local(name) {
                Some(l) => Some(Target::Local(l.span)),
                None => self.lookup(name).map(Target::Item),
            };
        }
    }

    /// Param `name` of model `model`.
    fn param(&mut self, model: &str, name: &Ident) {
        if self.here(name.span)
            && let Some(Item::Model(m)) = self.lookup(model)
        {
            let param = m.params.iter().find(|p| p.name.name == name.name);
            self.found = param.map(Target::Param);
        }
    }

    fn item(&mut self, item: &'a Item) {
        if self.here(item.name().span) {
            self.found = Some(Target::Item(item));
        }
        match item {
            Item::Const(c) => self.expr(&c.value),
            Item::Model(m) => {
                for p in &m.params {
                    if self.here(p.name.span) {
                        self.found = Some(Target::Param(p));
                    }
                    self.ty(&p.ty);
                    self.expr(&p.init);
                }
            }
            Item::Fn(f) => {
                f.generics.iter().for_each(|g| self.declare(&g.name, None));
                for p in &f.params {
                    self.ty(&p.ty);
                    p.default.iter().for_each(|e| self.expr(e));
                    let model = match &p.ty.kind {
                        TypeKind::Named(m) => Some(m.name.as_str()),
                        _ => None,
                    };
                    self.declare(&p.name, model);
                }
                f.ret.iter().for_each(|t| self.ty(t));
                self.block(&f.body);
            }
            Item::Optimizer(o) => {
                for p in &o.params {
                    self.ty(&p.ty);
                    p.default.iter().for_each(|e| self.expr(e));
                    self.declare(&p.name, None);
                }
                for s in &o.states {
                    self.expr(&s.init);
                    self.declare(&s.name, None);
                }
                o.generics.iter().for_each(|g| self.declare(&g.name, None));
                o.param_ty.iter().for_each(|t| self.ty(t));
                o.step_params.iter().for_each(|p| self.declare(p, None));
                self.block(&o.body);
            }
            Item::Train(t) => self.train(t),
        }
    }

    fn train(&mut self, t: &'a TrainDecl) {
        let model = t.model();
        if let Some(m) = model {
            self.global(m);
            self.locals.push(Local {
                name: "model",
                span: m.span,
                model: Some(&m.name),
            });
        }
        let params = |f: &mut Self, names: &[Ident]| {
            let model = model.map_or("", |m| &m.name);
            names.iter().for_each(|n| f.param(model, n));
        };
        // `eval` can come before the `data` that it names.
        for c in &t.clauses {
            if let ClauseKind::Data(sources) = &c.kind {
                for (name, from) in sources {
                    self.expr(from);
                    self.declare(name, None);
                }
            }
        }
        // A state can come after the line that reads it.
        for c in &t.clauses {
            if let ClauseKind::State(k) = &c.kind {
                self.expr(&k.init);
                k.ty.iter().for_each(|t| self.ty(t));
                params(self, &k.params);
                let copy = k.ty.is_none().then_some(model).flatten();
                self.declare(&k.name, copy.map(|m| &*m.name));
            }
        }
        self.clauses(&t.clauses, model);
    }

    fn clauses(&mut self, clauses: &'a [Clause], model: Option<&'a Ident>) {
        let params = |f: &mut Self, names: &'a [Ident]| {
            let model = model.map_or("", |m| &m.name);
            names.iter().for_each(|n| f.param(model, n));
        };
        // The `let`s of a step come before all that reads them.
        for c in clauses {
            if let ClauseKind::Let(s) = &c.kind {
                self.stmt(s);
            }
        }
        for c in clauses {
            match &c.kind {
                ClauseKind::Loss(e)
                | ClauseKind::Accumulate(e)
                | ClauseKind::Draft(e)
                | ClauseKind::Steps(e)
                | ClauseKind::Budget(Some((e, _))) => self.expr(e),
                ClauseKind::Eval { every, on, batches } => {
                    self.expr(every);
                    self.name(&on.name, on.span);
                    self.expr(batches);
                }
                ClauseKind::Optimizer {
                    name,
                    args,
                    only,
                    groups,
                } => {
                    self.global(name);
                    self.args(name, args);
                    params(self, only);
                    for g in groups {
                        let of = g.optimizer.as_ref().unwrap_or(name);
                        self.global(of);
                        self.args(of, &g.args);
                        params(self, &g.params);
                    }
                }
                ClauseKind::ClipGradNorm(e, only) => {
                    self.expr(e);
                    params(self, only);
                }
                ClauseKind::Batch(columns) => columns.iter().for_each(|(_, t)| self.ty(t)),
                ClauseKind::Freeze(names) => params(self, names),
                ClauseKind::Store(_, exact, own) => {
                    params(self, exact);
                    own.iter().for_each(|(_, names)| params(self, names));
                }
                ClauseKind::Sample(settings) => settings.iter().for_each(|(_, e)| self.expr(e)),
                ClauseKind::Model { .. }
                | ClauseKind::Data(_)
                | ClauseKind::Budget(None)
                | ClauseKind::Allow(_)
                | ClauseKind::Reward(_)
                | ClauseKind::State(_)
                | ClauseKind::Let(_)
                | ClauseKind::Agent(_) => {}
                ClauseKind::Log(names) => names.iter().for_each(|n| self.name(&n.name, n.span)),
                ClauseKind::Update { name, value } => {
                    self.name(&name.name, name.span);
                    self.expr(value);
                }
                ClauseKind::Step(s) => {
                    let before = self.locals.len();
                    [&s.every, &s.from]
                        .into_iter()
                        .flatten()
                        .for_each(|e| self.expr(e));
                    self.clauses(&s.clauses, model);
                    self.locals.truncate(before);
                }
            }
        }
    }

    fn ty(&mut self, t: &'a TypeExpr) {
        match &t.kind {
            TypeKind::Tensor { dims, .. } => {
                for d in dims {
                    match d {
                        Dim::Pack(n) => self.name(&n.name, n.span),
                        Dim::Expr(e) => self.expr(e),
                    }
                }
            }
            TypeKind::Named(m) => self.global(m),
            TypeKind::Int => {}
        }
    }

    fn block(&mut self, b: &'a Block) {
        let outer = self.locals.len();
        b.stmts.iter().for_each(|s| self.stmt(s));
        self.locals.truncate(outer);
    }

    fn stmt(&mut self, s: &'a Stmt) {
        match &s.kind {
            StmtKind::Let {
                name,
                more,
                ty,
                value,
                ..
            } => {
                ty.iter().for_each(|t| self.ty(t));
                self.expr(value);
                std::iter::once(name)
                    .chain(more)
                    .for_each(|n| self.declare(n, None));
            }
            StmtKind::Assign { name, value } => {
                self.name(&name.name, name.span);
                self.expr(value);
            }
            StmtKind::Return(es) => es.iter().for_each(|e| self.expr(e)),
            StmtKind::For { var, lo, hi, body } => {
                self.expr(lo);
                self.expr(hi);
                let outer = self.locals.len();
                self.declare(var, None);
                self.block(body);
                self.locals.truncate(outer);
            }
            StmtKind::If {
                cond,
                then,
                otherwise,
            } => {
                self.expr(cond);
                for b in std::iter::once(then).chain(otherwise) {
                    self.block(b);
                }
            }
        }
    }

    /// The arguments of a call of `callee`, whose names are its parameters.
    fn args(&mut self, callee: &Ident, args: &'a [Arg]) {
        for a in args {
            if let Some(name) = a.name.as_ref().filter(|n| self.here(n.span)) {
                let names: Vec<&Ident> = match self.lookup(&callee.name) {
                    Some(Item::Fn(f)) => f.params.iter().map(|p| &p.name).collect(),
                    Some(Item::Optimizer(o)) => o.params.iter().map(|p| &p.name).collect(),
                    _ => Vec::new(),
                };
                let param = names.iter().find(|p| p.name == name.name);
                self.found = param.map(|p| Target::Local(p.span));
            }
            self.expr(&a.value);
        }
    }

    fn expr(&mut self, e: &'a Expr) {
        if !self.here(e.span) {
            return;
        }
        match &e.kind {
            ExprKind::Int(_) | ExprKind::Float(_) | ExprKind::Str(_) => {}
            ExprKind::Name(n) => self.name(n, e.span),
            ExprKind::Neg(a) | ExprKind::Not(a) | ExprKind::Cast(a, _) => self.expr(a),
            ExprKind::Binary(_, a, b) => {
                self.expr(a);
                self.expr(b);
            }
            ExprKind::Call(f, args) => {
                self.global(f);
                self.args(f, args);
            }
            ExprKind::Method(x, f, args) => {
                self.expr(x);
                self.global(f);
                self.args(f, args);
            }
            ExprKind::Field(x, name) => {
                self.expr(x);
                if let ExprKind::Name(m) = &x.kind
                    && let Some(model) = self.local(m).and_then(|l| l.model)
                {
                    self.param(model, name);
                }
            }
            ExprKind::Index(x, items) => {
                self.expr(x);
                for i in items {
                    match i {
                        IndexItem::Expr(e) => self.expr(e),
                        IndexItem::Range(lo, hi) => {
                            lo.iter().chain(hi).for_each(|e| self.expr(e));
                        }
                    }
                }
            }
        }
    }
}
