//! The statements and expressions of a template.

use super::filters::{FILTERS, TESTS};
use super::lex::{Tok, tokens};
use super::value::{Fail, Math, Res, fail};
use std::collections::HashSet;
use std::sync::Arc;

pub type Name = Arc<str>;

pub enum Expr {
    None,
    Bool(bool),
    Int(i128),
    Float(f64),
    Str(Name),
    Name(Name),
    List(Vec<Expr>),
    Tuple(Vec<Expr>),
    Dict(Vec<(Expr, Expr)>),
    /// `a if test else b`, as test, a and b.
    Cond(Box<(Expr, Expr, Option<Expr>)>),
    Any(Vec<Expr>),
    All(Vec<Expr>),
    Not(Box<Expr>),
    /// `a < b <= c`.
    Compare(Box<Expr>, Vec<(&'static str, Expr)>),
    /// Operators of one level, from left to right.
    Math(Box<Expr>, Vec<(Math, Expr)>),
    /// `a ~ b ~ c`.
    Join(Vec<Expr>),
    Neg(Box<Expr>),
    Pos(Box<Expr>),
    /// A value and what follows it, with the lines.
    Post(Box<Expr>, Vec<(usize, Step)>),
}

/// What follows a value.
pub enum Step {
    Attr(Name),
    Item(Expr),
    Slice(Box<[Option<Expr>; 3]>),
    Call(CallArgs),
    Filter(Name, CallArgs),
    /// A test and whether it should pass, which `is not` turns around.
    Test(Name, CallArgs, bool),
}

#[derive(Default)]
pub struct CallArgs {
    pub pos: Vec<Expr>,
    pub named: Vec<(Name, Expr)>,
    pub star: Option<Expr>,
    pub stars: Option<Expr>,
}

pub enum Target {
    Name(Name),
    /// An attribute of a namespace.
    Attr(Name, Name),
    Tuple(Vec<Target>),
}

impl Target {
    /// The variables that it gives a value to.
    fn names(&self) -> Vec<Name> {
        match self {
            Target::Name(n) => vec![n.clone()],
            Target::Attr(..) => Vec::new(),
            Target::Tuple(items) => items.iter().flat_map(Target::names).collect(),
        }
    }
}

/// Statements with their lines.
pub type Body = Vec<(usize, Stmt)>;

/// Statements with their own variables.
pub struct Block {
    /// The variables that the block sets before it reads them. Until then
    /// they are missing, even if the template is given one of that name.
    pub unset: Vec<Name>,
    pub body: Body,
}

pub enum Stmt {
    Text(String),
    Print(Expr),
    If(Vec<(Expr, Body)>, Body),
    For(Arc<For>),
    Set(Target, Expr),
    /// `{% set x | filter %}...{% endset %}`
    SetBlock(Target, Vec<(usize, Step)>, Block),
    /// `{% filter upper %}...{% endfilter %}`
    Filter(Vec<(usize, Step)>, Block),
    With(Vec<(Target, Expr)>, Block),
    Macro(Arc<Macro>),
    /// `{% call(x) f(y) %}...{% endcall %}`, with the block as a macro.
    Call(Expr, CallArgs, Arc<Macro>),
    Generation(Block),
    Break,
    Continue,
}

pub struct For {
    pub target: Target,
    pub items: Expr,
    pub test: Option<Expr>,
    pub recursive: bool,
    pub body: Block,
    pub otherwise: Block,
}

pub struct Macro {
    pub name: Name,
    pub params: Vec<(Name, Option<Expr>)>,
    pub body: Block,
    /// Whether the body reads `varargs`, `kwargs` and `caller`, which allows
    /// more arguments.
    pub varargs: bool,
    pub kwargs: bool,
    pub caller: bool,
}

/// How deeply the source may nest.
const MAX_NEST: usize = 60;

/// The variables that one block mentions.
#[derive(Default)]
struct Names {
    seen: HashSet<Name>,
    unset: Vec<Name>,
}

struct Parser {
    toks: Vec<(usize, Tok)>,
    at: usize,
    nest: usize,
    /// The blocks around, with the template itself first.
    blocks: Vec<Names>,
    /// The number of `if` blocks around in the innermost of them.
    ifs: usize,
    /// The number of loops that `break` can leave.
    loops: usize,
    /// The names that macros around read, for the special ones.
    reads: HashSet<Name>,
    /// The first filter or test that does not exist, outside of any
    /// condition. Jinja2 allows it inside of one until it runs.
    unknown: Option<Fail>,
    marks: bool,
}

/// Parses a template and says whether it has a generation block.
pub fn template(src: &str) -> Res<(Block, bool)> {
    let mut p = Parser {
        toks: tokens(src)?,
        at: 0,
        nest: 0,
        blocks: Vec::new(),
        ifs: 0,
        loops: 0,
        reads: HashSet::new(),
        unknown: None,
        marks: false,
    };
    let block = p.block(&[], &[]).map_err(|e| e.at(p.line()))?;
    match p.unknown {
        Some(e) => Err(e),
        None => Ok((block, p.marks)),
    }
}

impl Parser {
    fn tok(&self) -> &Tok {
        &self.toks[self.at].1
    }

    fn line(&self) -> usize {
        self.toks[self.at].0
    }

    /// The next token, which stays the last one at the end.
    fn next(&mut self) -> Tok {
        let tok = self.tok().clone();
        self.at = (self.at + 1).min(self.toks.len() - 1);
        tok
    }

    fn is(&self, op: &str) -> bool {
        matches!(self.tok(), Tok::Op(o) if *o == op)
    }

    fn is_name(&self, name: &str) -> bool {
        matches!(self.tok(), Tok::Name(n) if n == name)
    }

    fn eat(&mut self, op: &str) -> bool {
        let yes = self.is(op);
        self.at += yes as usize;
        yes
    }

    fn eat_name(&mut self, name: &str) -> bool {
        let yes = self.is_name(name);
        self.at += yes as usize;
        yes
    }

    fn found(&self) -> String {
        match self.tok() {
            Tok::Text(_) => "text".into(),
            Tok::Print => "`{{`".into(),
            Tok::PrintEnd => "`}}`".into(),
            Tok::Tag => "`{%`".into(),
            Tok::TagEnd => "`%}`".into(),
            Tok::Name(n) => format!("`{n}`"),
            Tok::Str(_) => "a string".into(),
            Tok::Int(_) | Tok::Float(_) => "a number".into(),
            Tok::Op(o) => format!("`{o}`"),
            Tok::End => "the end of the template".into(),
        }
    }

    fn expected<T>(&self, what: &str) -> Res<T> {
        let found = self.found();
        Err(Fail::new(format!("expected {what}, found {found}")).at(self.line()))
    }

    fn need(&mut self, op: &str) -> Res<()> {
        match self.eat(op) {
            true => Ok(()),
            false => self.expected(&format!("`{op}`")),
        }
    }

    fn need_name(&mut self, name: &str) -> Res<()> {
        match self.eat_name(name) {
            true => Ok(()),
            false => self.expected(&format!("`{name}`")),
        }
    }

    fn need_tok(&mut self, tok: Tok, what: &str) -> Res<()> {
        if *self.tok() != tok {
            return self.expected(what);
        }
        self.next();
        Ok(())
    }

    fn name(&mut self) -> Res<Name> {
        match self.tok() {
            Tok::Name(n) => {
                let n = n.as_str().into();
                self.at += 1;
                Ok(n)
            }
            _ => self.expected("a name"),
        }
    }

    /// Runs `f` one level deeper.
    fn deeper<T>(&mut self, f: impl FnOnce(&mut Self) -> Res<T>) -> Res<T> {
        if self.nest == MAX_NEST {
            return Err(Fail::new("the template nests too deeply").at(self.line()));
        }
        self.nest += 1;
        let v = f(self);
        self.nest -= 1;
        v
    }

    /// Runs `f` in a block with its own variables and returns those that it
    /// sets before it reads them.
    fn scoped<T>(&mut self, f: impl FnOnce(&mut Self) -> Res<T>) -> Res<(T, Vec<Name>)> {
        self.blocks.push(Names::default());
        let ifs = std::mem::take(&mut self.ifs);
        let v = f(self);
        self.ifs = ifs;
        let names = self.blocks.pop().unwrap_or_default();
        Ok((v?, names.unset))
    }

    fn reads(&mut self, name: &Name) {
        self.reads.insert(name.clone());
        if !self.blocks.iter().any(|b| b.seen.contains(name))
            && let Some(block) = self.blocks.last_mut()
        {
            block.seen.insert(name.clone());
        }
    }

    fn sets(&mut self, name: &Name) {
        let known = self.blocks.iter().any(|b| b.seen.contains(name));
        if let Some(block) = self.blocks.last_mut() {
            block.seen.insert(name.clone());
            if !known && self.ifs == 0 {
                block.unset.push(name.clone());
            }
        }
    }

    fn sets_all(&mut self, target: &Target) {
        target.names().iter().for_each(|name| self.sets(name));
    }

    /// The statements up to a tag of `ends`, or up to the end of the
    /// template if there are none. The name of the tag is next.
    fn statements(&mut self, ends: &[&str]) -> Res<Body> {
        self.deeper(|p| {
            let mut body = Body::new();
            loop {
                let line = p.line();
                match p.tok() {
                    Tok::End if ends.is_empty() => return Ok(body),
                    Tok::End => return p.expected(&format!("`{{% {} %}}`", ends.join("` or `"))),
                    Tok::Text(_) => {
                        if let Tok::Text(s) = p.next() {
                            body.push((line, Stmt::Text(s)));
                        }
                    }
                    Tok::Print => {
                        p.next();
                        let e = p.tuple(true)?;
                        p.need_tok(Tok::PrintEnd, "`}}`")?;
                        body.push((line, Stmt::Print(e)));
                    }
                    _ => {
                        p.need_tok(Tok::Tag, "a tag")?;
                        if ends.iter().any(|e| p.is_name(e)) {
                            return Ok(body);
                        }
                        let stmt = p.statement()?;
                        p.need_tok(Tok::TagEnd, "`%}`")?;
                        body.push((line, stmt));
                    }
                }
            }
        })
    }

    /// The end of a tag that has a body. It may follow a `:` as in Python.
    fn head_end(&mut self) -> Res<()> {
        self.eat(":");
        self.need_tok(Tok::TagEnd, "`%}`")
    }

    /// The end of a tag, the statements after it and the name of the tag
    /// that ends them.
    fn body(&mut self, ends: &[&str]) -> Res<(Body, Name)> {
        self.head_end()?;
        let body = self.statements(ends)?;
        Ok((body, self.name()?))
    }

    /// The statements up to a tag of `ends` with their own variables, of
    /// which `given` have a value from the start.
    fn block(&mut self, given: &[Name], ends: &[&str]) -> Res<Block> {
        let (body, unset) = self.scoped(|p| {
            given.iter().for_each(|name| p.reads(name));
            p.statements(ends)
        })?;
        Ok(Block { unset, body })
    }

    /// A block after the end of its tag up to the tag `end`.
    fn block_to(&mut self, given: &[Name], end: &str) -> Res<Block> {
        self.head_end()?;
        let block = self.block(given, &[end])?;
        self.next();
        Ok(block)
    }

    /// Runs `f` for a block that `break` cannot leave.
    fn apart<T>(&mut self, f: impl FnOnce(&mut Self) -> Res<T>) -> Res<T> {
        let loops = std::mem::take(&mut self.loops);
        let v = f(self);
        self.loops = loops;
        v
    }

    fn statement(&mut self) -> Res<Stmt> {
        let line = self.line();
        let tag = self.name()?;
        match &*tag {
            "if" => self.if_(),
            "for" => self.for_(),
            "set" => self.set(),
            "macro" => {
                let name = self.name()?;
                assignable(&name)?;
                self.sets(&name);
                let params = self.params()?;
                Ok(Stmt::Macro(self.macro_(name, params, "endmacro")?))
            }
            "call" => self.call_block(),
            "generation" => {
                self.marks = true;
                let block = self.apart(|p| p.block_to(&[], "endgeneration"))?;
                Ok(Stmt::Generation(block))
            }
            "filter" => {
                let mut steps = vec![self.filter()?];
                self.filters(&mut steps)?;
                Ok(Stmt::Filter(steps, self.block_to(&[], "endfilter")?))
            }
            "with" => {
                let mut vars = Vec::new();
                while *self.tok() != Tok::TagEnd {
                    if !vars.is_empty() {
                        self.need(",")?;
                    }
                    let target = self.targets(false)?;
                    self.need("=")?;
                    vars.push((target, self.expr()?));
                }
                let given: Vec<Name> = vars.iter().flat_map(|v| v.0.names()).collect();
                Ok(Stmt::With(vars, self.block_to(&given, "endwith")?))
            }
            "break" | "continue" => {
                if self.loops == 0 {
                    return Err(Fail::new(format!("`{tag}` outside of a loop")).at(line));
                }
                Ok(match &*tag {
                    "break" => Stmt::Break,
                    _ => Stmt::Continue,
                })
            }
            _ => Err(Fail::new(format!("the tag `{tag}` is not known here")).at(line)),
        }
    }

    fn if_(&mut self) -> Res<Stmt> {
        self.ifs += 1;
        let mut tests = Vec::new();
        loop {
            let test = self.tuple(false)?;
            let (body, end) = self.body(&["elif", "else", "endif"])?;
            tests.push((test, body));
            let otherwise = match &*end {
                "elif" => continue,
                "else" => self.body(&["endif"])?.0,
                _ => Body::new(),
            };
            self.ifs -= 1;
            return Ok(Stmt::If(tests, otherwise));
        }
    }

    fn for_(&mut self) -> Res<Stmt> {
        self.loops += 1;
        let target = self.targets(false)?;
        self.need_name("in")?;
        let items = self.tuple(false)?;
        let mut test = None;
        if self.eat_name("if") {
            test = Some(self.scoped(|p| p.expr())?.0);
        }
        let recursive = self.eat_name("recursive");
        self.head_end()?;
        let body = self.block(&target.names(), &["endfor", "else"])?;
        self.loops -= 1;
        let otherwise = if self.eat_name("else") {
            self.block_to(&[], "endfor")?
        } else {
            self.next();
            Block {
                unset: Vec::new(),
                body: Body::new(),
            }
        };
        Ok(Stmt::For(Arc::new(For {
            target,
            items,
            test,
            recursive,
            body,
            otherwise,
        })))
    }

    fn set(&mut self) -> Res<Stmt> {
        let target = self.targets(true)?;
        if self.eat("=") {
            let value = self.tuple(true)?;
            self.sets_all(&target);
            return Ok(Stmt::Set(target, value));
        }
        let mut steps = Vec::new();
        self.filters(&mut steps)?;
        let block = self.block_to(&[], "endset")?;
        self.sets_all(&target);
        Ok(Stmt::SetBlock(target, steps, block))
    }

    fn params(&mut self) -> Res<Vec<(Name, Option<Expr>)>> {
        let mut params: Vec<(Name, Option<Expr>)> = Vec::new();
        self.need("(")?;
        while !self.eat(")") {
            if !params.is_empty() {
                self.need(",")?;
            }
            let name = self.name()?;
            assignable(&name)?;
            if params.iter().any(|m| m.0 == name) {
                return fail(format!("the parameter `{name}` is there twice"));
            }
            let default = self.eat("=").then(|| self.expr()).transpose()?;
            if default.is_none() && params.last().is_some_and(|l| l.1.is_some()) {
                return self.expected("a default value");
            }
            params.push((name, default));
        }
        Ok(params)
    }

    /// The rest of a macro after its parameters.
    fn macro_(
        &mut self,
        name: Name,
        params: Vec<(Name, Option<Expr>)>,
        end: &str,
    ) -> Res<Arc<Macro>> {
        let before = std::mem::take(&mut self.reads);
        let body = {
            let given: Vec<Name> = params.iter().map(|m| m.0.clone()).collect();
            self.apart(|p| p.block_to(&given, end))
        }?;
        let own = |name: &str| self.reads.contains(name) && params.iter().all(|m| *m.0 != *name);
        let (varargs, kwargs, caller) = (own("varargs"), own("kwargs"), own("caller"));
        self.reads.extend(before);
        Ok(Arc::new(Macro {
            name,
            params,
            body,
            varargs,
            kwargs,
            caller,
        }))
    }

    fn call_block(&mut self) -> Res<Stmt> {
        let params = match self.is("(") {
            true => self.params()?,
            false => Vec::new(),
        };
        let mut f = self.expr()?;
        if let Expr::Post(_, steps) = &mut f
            && let Some((_, Step::Call(args))) = steps.pop_if(|s| matches!(s.1, Step::Call(_)))
        {
            let body = self.macro_("caller".into(), params, "endcall")?;
            return Ok(Stmt::Call(f, args, body));
        }
        self.expected("a call before")
    }

    /// What `set`, `for` and `with` give a value to. Only `set` may name an
    /// attribute.
    fn targets(&mut self, attrs: bool) -> Res<Target> {
        let mut items = Vec::new();
        loop {
            items.push(self.target(attrs)?);
            if !self.eat(",") {
                break;
            }
            if self.is_name("in") || self.is("=") || self.is(")") || *self.tok() == Tok::TagEnd {
                return Ok(Target::Tuple(items));
            }
        }
        Ok(match items.pop() {
            Some(t) if items.is_empty() => t,
            last => {
                items.extend(last);
                Target::Tuple(items)
            }
        })
    }

    fn target(&mut self, attrs: bool) -> Res<Target> {
        if self.eat("(") {
            let t = self.deeper(|p| p.targets(false))?;
            self.need(")")?;
            return Ok(t);
        }
        let name = self.name()?;
        assignable(&name)?;
        if self.loops > 0 && &*name == "loop" {
            return fail("cannot give a value to `loop` in a loop");
        }
        if attrs && self.eat(".") {
            return Ok(Target::Attr(name, self.name()?));
        }
        Ok(Target::Name(name))
    }

    /// An expression, or a tuple if a comma follows it. Only some places
    /// allow `a if b else c` without parentheses.
    fn tuple(&mut self, cond: bool) -> Res<Expr> {
        let first = self.item(cond)?;
        if !self.is(",") {
            return Ok(first);
        }
        let mut items = vec![first];
        while self.eat(",") {
            let end = matches!(self.tok(), Tok::PrintEnd | Tok::TagEnd);
            if end || self.is(")") || self.is_name("recursive") {
                break;
            }
            items.push(self.item(cond)?);
        }
        Ok(Expr::Tuple(items))
    }

    fn item(&mut self, cond: bool) -> Res<Expr> {
        match cond {
            true => self.expr(),
            false => self.deeper(|p| p.logic("or")),
        }
    }

    /// Any expression.
    fn expr(&mut self) -> Res<Expr> {
        self.deeper(|p| {
            let known = p.unknown.is_none();
            let mut e = p.logic("or")?;
            for _ in 0..MAX_NEST {
                if !p.eat_name("if") {
                    return Ok(e);
                }
                let test = p.logic("or")?;
                let otherwise = p.eat_name("else").then(|| p.expr()).transpose()?;
                if known {
                    p.unknown = None;
                }
                e = Expr::Cond(Box::new((test, e, otherwise)));
            }
            fail("the template nests too deeply")
        })
    }

    /// `a or b`, `a and b` below it and `not a` below that.
    fn logic(&mut self, word: &str) -> Res<Expr> {
        let part = |p: &mut Self| match word {
            "or" => p.logic("and"),
            _ => p.not(),
        };
        let first = part(self)?;
        if !self.is_name(word) {
            return Ok(first);
        }
        let mut items = vec![first];
        while self.eat_name(word) {
            items.push(part(self)?);
        }
        Ok(match word {
            "or" => Expr::Any(items),
            _ => Expr::All(items),
        })
    }

    fn not(&mut self) -> Res<Expr> {
        if self.eat_name("not") {
            return Ok(Expr::Not(Box::new(self.deeper(|p| p.not())?)));
        }
        let first = self.math(0)?;
        let mut rest = Vec::new();
        loop {
            let op = match self.tok() {
                Tok::Op(op) if ["==", "!=", "<", "<=", ">", ">="].contains(op) => op,
                Tok::Name(n) if n == "in" => "in",
                Tok::Name(n) if n == "not" => {
                    let next = self.toks.get(self.at + 1);
                    if !next.is_some_and(|t| t.1 == Tok::Name("in".into())) {
                        break;
                    }
                    self.at += 1;
                    "not in"
                }
                _ => break,
            };
            self.at += 1;
            rest.push((op, self.math(0)?));
        }
        Ok(match rest.is_empty() {
            true => first,
            false => Expr::Compare(Box::new(first), rest),
        })
    }

    /// The operator that is next and its level. A higher level binds more.
    fn operator(&self) -> Option<(usize, Option<Math>)> {
        let Tok::Op(op) = self.tok() else {
            return None;
        };
        Some(match *op {
            "+" => (0, Some(Math::Add)),
            "-" => (0, Some(Math::Sub)),
            "~" => (1, None),
            "*" => (2, Some(Math::Mul)),
            "/" => (2, Some(Math::Div)),
            "//" => (2, Some(Math::Floor)),
            "%" => (2, Some(Math::Mod)),
            "**" => (3, Some(Math::Pow)),
            _ => return None,
        })
    }

    /// Operators of the level `min` or a higher one. All go from left to
    /// right, `**` too.
    fn math(&mut self, min: usize) -> Res<Expr> {
        let mut left = self.unary(true)?;
        for level in (min..4).rev() {
            let mut rest = Vec::new();
            while let Some((l, op)) = self.operator().filter(|o| o.0 == level) {
                self.at += 1;
                rest.push((op, self.math(l + 1)?));
            }
            if rest.is_empty() {
                continue;
            }
            left = if level == 1 {
                let mut items = vec![left];
                items.extend(rest.into_iter().map(|r| r.1));
                Expr::Join(items)
            } else {
                let rest = rest.into_iter().filter_map(|(op, e)| Some((op?, e)));
                Expr::Math(Box::new(left), rest.collect())
            };
        }
        Ok(left)
    }

    fn unary(&mut self, filters: bool) -> Res<Expr> {
        let mut steps = Vec::new();
        let first = if self.is("-") || self.is("+") {
            let neg = self.is("-");
            self.at += 1;
            let e = Box::new(self.deeper(|p| p.unary(false))?);
            if neg { Expr::Neg(e) } else { Expr::Pos(e) }
        } else {
            self.primary()?
        };
        self.postfix(&mut steps)?;
        if filters {
            self.filters(&mut steps)?;
        }
        Ok(post(first, steps))
    }

    fn primary(&mut self) -> Res<Expr> {
        match self.next() {
            Tok::Name(n) => Ok(match n.as_str() {
                "true" | "True" => Expr::Bool(true),
                "false" | "False" => Expr::Bool(false),
                "none" | "None" => Expr::None,
                n => {
                    let n = n.into();
                    self.reads(&n);
                    Expr::Name(n)
                }
            }),
            Tok::Str(mut s) => {
                while let Tok::Str(more) = self.tok() {
                    s += more;
                    self.at += 1;
                }
                Ok(Expr::Str(s.into()))
            }
            Tok::Int(i) => Ok(Expr::Int(i)),
            Tok::Float(x) => Ok(Expr::Float(x)),
            Tok::Op("(") => {
                if self.eat(")") {
                    return Ok(Expr::Tuple(Vec::new()));
                }
                let e = self.tuple(true)?;
                self.need(")")?;
                Ok(e)
            }
            Tok::Op("[") => {
                let mut items = Vec::new();
                while !self.eat("]") {
                    items.push(self.expr()?);
                    if !self.is("]") {
                        self.need(",")?;
                    }
                }
                Ok(Expr::List(items))
            }
            Tok::Op("{") => {
                let mut items = Vec::new();
                while !self.eat("}") {
                    let key = self.expr()?;
                    self.need(":")?;
                    items.push((key, self.expr()?));
                    if !self.is("}") {
                        self.need(",")?;
                    }
                }
                Ok(Expr::Dict(items))
            }
            tok => {
                // The end is not passed over.
                self.at -= (tok != Tok::End) as usize;
                self.expected("an expression")
            }
        }
    }

    /// Attributes, items and calls.
    fn postfix(&mut self, steps: &mut Vec<(usize, Step)>) -> Res<()> {
        loop {
            let line = self.line();
            let step = if self.is("(") {
                Step::Call(self.call_args()?)
            } else if self.eat("[") {
                self.subscript()?
            } else if self.eat(".") {
                match *self.tok() {
                    Tok::Int(i) => {
                        self.at += 1;
                        Step::Item(Expr::Int(i))
                    }
                    _ => Step::Attr(self.name()?),
                }
            } else {
                return Ok(());
            };
            steps.push((line, step));
        }
    }

    /// `i]`, `i, j]` or `start:stop:step]`.
    fn subscript(&mut self) -> Res<Step> {
        if !self.is(":") {
            let e = self.tuple_in_brackets()?;
            if self.eat("]") {
                return Ok(Step::Item(e));
            }
            self.need(":")?;
            return self.slice(Some(e));
        }
        self.at += 1;
        self.slice(None)
    }

    fn tuple_in_brackets(&mut self) -> Res<Expr> {
        if self.is("]") {
            return Ok(Expr::Tuple(Vec::new()));
        }
        let first = self.expr()?;
        if !self.is(",") {
            return Ok(first);
        }
        let mut items = vec![first];
        while self.eat(",") {
            items.push(self.expr()?);
        }
        Ok(Expr::Tuple(items))
    }

    /// The rest of a slice after its first `:`.
    fn slice(&mut self, start: Option<Expr>) -> Res<Step> {
        let part = |p: &mut Self| match p.is(":") || p.is("]") {
            true => Ok(None),
            false => p.expr().map(Some),
        };
        let stop = part(self)?;
        let step = match self.eat(":") {
            true => part(self)?,
            false => None,
        };
        self.need("]")?;
        Ok(Step::Slice(Box::new([start, stop, step])))
    }

    fn call_args(&mut self) -> Res<CallArgs> {
        let mut args = CallArgs::default();
        self.need("(")?;
        while !self.eat(")") {
            let named = matches!(self.tok(), Tok::Name(_))
                && self
                    .toks
                    .get(self.at + 1)
                    .is_some_and(|t| t.1 == Tok::Op("="));
            let last = args.stars.is_some();
            if last || (args.star.is_some() && !named && !self.is("**")) {
                return self.expected("`)`");
            }
            if self.eat("*") {
                args.star = Some(self.expr()?);
            } else if self.eat("**") {
                args.stars = Some(self.expr()?);
            } else if named {
                let name = self.name()?;
                self.at += 1;
                if args.named.iter().any(|a| a.0 == name) {
                    return fail(format!("the argument `{name}` is there twice"));
                }
                args.named.push((name, self.expr()?));
            } else if args.named.is_empty() {
                args.pos.push(self.expr()?);
            } else {
                return self.expected("a named argument");
            }
            if !self.is(")") {
                self.need(",")?;
            }
        }
        Ok(args)
    }

    /// Filters, tests and calls of what they return.
    fn filters(&mut self, steps: &mut Vec<(usize, Step)>) -> Res<()> {
        loop {
            let line = self.line();
            let step = if self.eat("|") {
                self.filter()?.1
            } else if self.eat_name("is") {
                self.test()?
            } else if self.is("(") {
                Step::Call(self.call_args()?)
            } else {
                return Ok(());
            };
            steps.push((line, step));
        }
    }

    /// A name of a filter or test, which Jinja2 lets have dots.
    fn dotted(&mut self, kind: &str, known: &[&str]) -> Res<Name> {
        let line = self.line();
        let mut name = self.name()?.to_string();
        while self.eat(".") {
            name = format!("{name}.{}", self.name()?);
        }
        if self.ifs == 0 && self.unknown.is_none() && !known.contains(&&*name) {
            self.unknown = Some(unknown(kind, &name).at(line));
        }
        Ok(name.into())
    }

    fn filter(&mut self) -> Res<(usize, Step)> {
        let line = self.line();
        let name = self.dotted("filter", FILTERS)?;
        let args = match self.is("(") {
            true => self.call_args()?,
            false => CallArgs::default(),
        };
        Ok((line, Step::Filter(name, args)))
    }

    fn test(&mut self) -> Res<Step> {
        let not = self.eat_name("not");
        let name = self.dotted("test", TESTS)?;
        let mut args = CallArgs::default();
        let value = match self.tok() {
            Tok::Name(n) => !["else", "or", "and"].contains(&n.as_str()),
            Tok::Str(_) | Tok::Int(_) | Tok::Float(_) => true,
            _ => self.is("[") || self.is("{"),
        };
        if self.is("(") {
            args = self.call_args()?;
        } else if self.is_name("is") {
            return self.expected("no second `is`");
        } else if value {
            let first = self.deeper(|p| p.primary())?;
            let mut steps = Vec::new();
            self.postfix(&mut steps)?;
            args.pos.push(post(first, steps));
        }
        Ok(Step::Test(name, args, !not))
    }
}

fn post(first: Expr, steps: Vec<(usize, Step)>) -> Expr {
    match steps.is_empty() {
        true => first,
        false => Expr::Post(Box::new(first), steps),
    }
}

pub fn unknown(kind: &str, name: &str) -> Fail {
    Fail::new(format!("the {kind} `{name}` is not known here"))
}

/// Fails for the names of constants.
fn assignable(name: &str) -> Res<()> {
    match name {
        "true" | "false" | "none" | "True" | "False" | "None" => {
            fail(format!("cannot give a value to `{name}`"))
        }
        _ => Ok(()),
    }
}
