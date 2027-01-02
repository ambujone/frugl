//! The `.fgir` text format for Graph IR.
//!
//! A file is a sequence of statements. Whitespace and `//` comments are
//! ignored. Declarations must come before the nodes that read them.
//!
//! ```text
//! param w: f32[3,4] = normal(0.02)       // also: zeros, ones, [v, v, ...]
//! param w.0: f32[4] = w[0]                // split view of a root param
//! state m.w: f32[3,4] = zeros for w
//! input x: i32[2,3]
//! scalar lr
//!
//! %0 = param(w) : f32[3,4]
//! %1 = matmul(%a, %0, tb) : f32[2,3] loc("fwd/l0/mlp", layer=0, phase=bwd, span=0:12..40)
//! output loss = %9
//! update w = %12
//! ```
//!
//! Node names after `%` may be any identifier and the printer numbers nodes from
//! 0. Each node states its result type, which the parser checks. Op
//! attributes follow the operands: `axis=`, `perm=`, `start=`, `end=`,
//! `axes=`, `classes=`, `fill=`, `p=`, `seed=` and the flags `keep`, `ta`
//! and `tb`.

use crate::graph::{BinaryOp, Graph, Init, NodeId, Op, ParamSource, Persistent, ReduceOp, UnaryOp};
use crate::types::{DType, Origin, Phase, Span, TensorType};
use std::collections::HashMap;
use std::fmt::{self, Write};

/// Prints `g` in the text format. `parse(&print(g))` returns a graph equal to
/// `g` for every graph that passes validation and has no NaN constants.
pub fn print(g: &Graph) -> String {
    let mut s = String::new();
    write_graph(&mut s, g).unwrap();
    s
}

fn write_f64(s: &mut String, v: f64) {
    write!(s, "{v:?}").unwrap();
}

fn write_list(s: &mut String, v: &[usize]) {
    s.push('[');
    for (i, x) in v.iter().enumerate() {
        if i > 0 {
            s.push(',');
        }
        write!(s, "{x}").unwrap();
    }
    s.push(']');
}

fn write_init(s: &mut String, init: &Init) {
    match init {
        Init::Zeros => s.push_str("zeros"),
        Init::Fill(1.0) => s.push_str("ones"),
        Init::Fill(v) => write_f64(s, *v),
        Init::Normal { std } => {
            s.push_str("normal(");
            write_f64(s, *std);
            s.push(')');
        }
        Init::Uniform { most } => {
            s.push_str("uniform(");
            write_f64(s, *most);
            s.push(')');
        }
        Init::Values(v) => {
            s.push('[');
            for (i, x) in v.iter().enumerate() {
                if i > 0 {
                    s.push_str(", ");
                }
                write_f64(s, *x);
            }
            s.push(']');
        }
    }
}

fn write_graph(s: &mut String, g: &Graph) -> fmt::Result {
    for p in &g.params {
        write!(s, "param {}: {} = ", p.name, p.ty)?;
        match &p.source {
            ParamSource::Init(init) => write_init(s, init),
            ParamSource::Slice { parent, index } => {
                write!(s, "{}[{index}]", g.params[*parent as usize].name)?
            }
        }
        match p.stored {
            Some(d) => writeln!(s, " in {d}")?,
            None => s.push('\n'),
        }
    }
    for st in &g.states {
        write!(s, "state {}: {} = ", st.name, st.ty)?;
        write_init(s, &st.init);
        if let Some(p) = st.param {
            write!(s, " for {}", g.params[p as usize].name)?;
        }
        s.push('\n');
    }
    for i in &g.inputs {
        writeln!(s, "input {}: {}", i.name, i.ty)?;
    }
    for sc in &g.scalars {
        writeln!(s, "scalar {}", sc.name)?;
    }
    if !g.nodes.is_empty() {
        s.push('\n');
    }
    for (i, n) in g.nodes.iter().enumerate() {
        write!(s, "%{i} = {}(", n.op.name())?;
        let mut parts: Vec<String> = n.args.iter().map(|a| a.to_string()).collect();
        let list = |v: &[usize]| {
            let mut t = String::new();
            write_list(&mut t, v);
            t
        };
        match &n.op {
            Op::Param(_) | Op::State(_) | Op::Input(_) | Op::Scalar(_) => {
                parts.push(g.leaf_name(n.op.leaf().unwrap()).unwrap().to_string())
            }
            Op::Const(v) => {
                let mut t = String::new();
                write_f64(&mut t, *v);
                parts.push(t);
            }
            Op::Iota { axis }
            | Op::Concat { axis }
            | Op::Gather { axis }
            | Op::ScatterAdd { axis, .. }
            | Op::PutAlongAxis { axis } => parts.push(format!("axis={axis}")),
            Op::Permute(p) => parts.push(format!("perm={}", list(p))),
            Op::Slice { start, end } => {
                parts.push(format!("start={}", list(start)));
                parts.push(format!("end={}", list(end)));
            }
            Op::Pad { start } => parts.push(format!("start={}", list(start))),
            Op::Reduce { axes, keep, .. } => {
                parts.push(format!("axes={}", list(axes)));
                if *keep {
                    parts.push("keep".into());
                }
            }
            Op::MatMul { ta, tb } | Op::MatMulAdd { ta, tb } => {
                if *ta {
                    parts.push("ta".into());
                }
                if *tb {
                    parts.push("tb".into());
                }
            }
            Op::DecayMul { reverse } | Op::DecaySolve { reverse } => {
                if *reverse {
                    parts.push("reverse".into());
                }
            }
            Op::Conv2d { stride }
            | Op::Conv2dInputBwd { stride }
            | Op::Conv2dWeightBwd { stride } => parts.push(format!("stride={stride}")),
            Op::CausalMask { fill, window } => {
                let mut t = String::from("fill=");
                write_f64(&mut t, *fill);
                parts.push(t);
                if let Some(w) = window {
                    parts.push(format!("window={w}"));
                }
            }
            Op::SoftmaxXent { classes } | Op::SoftmaxXentBwd { classes } => {
                parts.push(format!("classes={classes}"))
            }
            Op::Dropout { p, seed } => {
                let mut t = String::from("p=");
                write_f64(&mut t, *p);
                parts.push(t);
                parts.push(format!("seed={seed}"));
            }
            Op::Random { seed } => parts.push(format!("seed={seed}")),
            Op::Unary(_)
            | Op::Binary(_)
            | Op::Where
            | Op::Cast
            | Op::Reshape
            | Op::Broadcast
            | Op::Softmax
            | Op::SoftmaxBwd
            | Op::StopGradient => {}
        }
        write!(s, "{}) : {}", parts.join(", "), n.ty)?;
        write_origin(s, &n.origin)?;
        s.push('\n');
    }
    if !g.outputs.is_empty() || !g.updates.is_empty() {
        s.push('\n');
    }
    for o in &g.outputs {
        writeln!(s, "output {} = {}", o.name, o.node)?;
    }
    for u in &g.updates {
        let name = match u.target {
            Persistent::Param(p) => &g.params[p as usize].name,
            Persistent::State(p) => &g.states[p as usize].name,
        };
        writeln!(s, "update {name} = {}", u.value)?;
    }
    Ok(())
}

fn write_origin(s: &mut String, o: &Origin) -> fmt::Result {
    if o.is_default() {
        return Ok(());
    }
    s.push_str(" loc(\"");
    for c in o.scope.chars() {
        if c == '"' || c == '\\' {
            s.push('\\');
        }
        s.push(c);
    }
    s.push('"');
    if let Some(l) = o.layer {
        write!(s, ", layer={l}")?;
    }
    if o.phase != Phase::Forward {
        write!(s, ", phase={}", o.phase.name())?;
    }
    if let Some(sp) = o.span {
        write!(s, ", span={}:{}..{}", sp.file, sp.lo, sp.hi)?;
    }
    s.push(')');
    Ok(())
}

/// A syntax or type error with a 1-based line and column.
#[derive(Clone, PartialEq, Debug)]
pub struct ParseError {
    pub line: u32,
    pub col: u32,
    pub message: String,
}

impl fmt::Display for ParseError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}:{}: {}", self.line, self.col, self.message)
    }
}

impl std::error::Error for ParseError {}

#[derive(Clone, PartialEq, Debug)]
enum Tok {
    Ident(String),
    Value(String),
    Num(String),
    Str(String),
    Punct(char),
    DotDot,
    Eof,
}

impl fmt::Display for Tok {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Tok::Ident(s) | Tok::Num(s) => write!(f, "`{s}`"),
            Tok::Value(s) => write!(f, "`%{s}`"),
            Tok::Str(s) => write!(f, "\"{s}\""),
            Tok::Punct(c) => write!(f, "`{c}`"),
            Tok::DotDot => f.write_str("`..`"),
            Tok::Eof => f.write_str("end of input"),
        }
    }
}

fn is_ident(c: char) -> bool {
    c.is_ascii_alphanumeric() || c == '_' || c == '.'
}

fn lex(src: &str) -> Result<Vec<(Tok, u32, u32)>, ParseError> {
    let chars: Vec<char> = src.chars().collect();
    let (mut i, mut line, mut col) = (0, 1u32, 1u32);
    let mut out = Vec::new();
    let err = |line, col, message: String| ParseError { line, col, message };
    while i < chars.len() {
        let c = chars[i];
        let start = (line, col);
        let next = chars.get(i + 1).copied().unwrap_or('\0');
        let mut j = i + 1;
        let tok = if c == '\n' {
            line += 1;
            col = 1;
            i += 1;
            continue;
        } else if c.is_whitespace() {
            None
        } else if c == '/' && next == '/' {
            while j < chars.len() && chars[j] != '\n' {
                j += 1;
            }
            None
        } else if c.is_ascii_digit()
            || ((c == '-' || c == '+') && (next.is_ascii_digit() || next == '.'))
        {
            while j < chars.len() {
                let d = chars[j];
                let after = chars.get(j + 1).copied().unwrap_or('\0');
                if d.is_ascii_digit() || (d == '.' && after != '.') {
                    j += 1;
                } else if (d == 'e' || d == 'E')
                    && (after.is_ascii_digit() || after == '-' || after == '+')
                {
                    j += 2;
                } else {
                    break;
                }
            }
            Some(Tok::Num(chars[i..j].iter().collect()))
        } else if c.is_ascii_alphabetic() || c == '_' {
            while j < chars.len() && is_ident(chars[j]) {
                j += 1;
            }
            Some(Tok::Ident(chars[i..j].iter().collect()))
        } else if c == '%' {
            while j < chars.len() && is_ident(chars[j]) {
                j += 1;
            }
            if j == i + 1 {
                return Err(err(line, col, "expected a value name after `%`".into()));
            }
            Some(Tok::Value(chars[i + 1..j].iter().collect()))
        } else if c == '"' {
            let mut s = String::new();
            loop {
                match chars.get(j) {
                    None | Some('\n') => return Err(err(line, col, "unterminated string".into())),
                    Some('"') => break,
                    Some('\\') if j + 1 < chars.len() => {
                        s.push(chars[j + 1]);
                        j += 2;
                    }
                    Some(&ch) => {
                        s.push(ch);
                        j += 1;
                    }
                }
            }
            j += 1;
            Some(Tok::Str(s))
        } else if c == '.' && next == '.' {
            j += 1;
            Some(Tok::DotDot)
        } else if "[](){},:=-".contains(c) {
            Some(Tok::Punct(c))
        } else {
            return Err(err(line, col, format!("unexpected character `{c}`")));
        };
        if let Some(t) = tok {
            out.push((t, start.0, start.1));
        }
        col += (j - i) as u32;
        i = j;
    }
    out.push((Tok::Eof, line, col));
    Ok(out)
}

/// The token `k` after the one at `pos`. Past the end it is the last token,
/// which marks the end of input, so a lookahead is safe in a file that is cut
/// anywhere. The parser of `.frugl` files uses it too.
pub fn peek_at<T>(toks: &[T], pos: usize, k: usize) -> &T {
    &toks[(pos + k).min(toks.len() - 1)]
}

struct Parser {
    toks: Vec<(Tok, u32, u32)>,
    pos: usize,
}

type PResult<T> = Result<T, ParseError>;

impl Parser {
    fn peek(&self) -> &Tok {
        self.peek_at(0)
    }

    fn peek_at(&self, k: usize) -> &Tok {
        &peek_at(&self.toks, self.pos, k).0
    }

    fn error<T>(&self, message: impl Into<String>) -> PResult<T> {
        let (_, line, col) = *peek_at(&self.toks, self.pos, 0);
        Err(ParseError {
            line,
            col,
            message: message.into(),
        })
    }

    fn bump(&mut self) -> Tok {
        let t = self.peek().clone();
        if t != Tok::Eof {
            self.pos += 1;
        }
        t
    }

    fn eat(&mut self, c: char) -> bool {
        if *self.peek() == Tok::Punct(c) {
            self.pos += 1;
            true
        } else {
            false
        }
    }

    fn expect(&mut self, c: char) -> PResult<()> {
        if self.eat(c) {
            Ok(())
        } else {
            self.error(format!("expected `{c}`, found {}", self.peek()))
        }
    }

    fn ident(&mut self) -> PResult<String> {
        match self.peek().clone() {
            Tok::Ident(s) => {
                self.pos += 1;
                Ok(s)
            }
            t => self.error(format!("expected a name, found {t}")),
        }
    }

    fn usize(&mut self) -> PResult<usize> {
        match self.peek().clone() {
            Tok::Num(s) => match s.parse() {
                Ok(v) => {
                    self.pos += 1;
                    Ok(v)
                }
                Err(_) if s.bytes().all(|b| b.is_ascii_digit()) => {
                    self.error(format!("`{s}` is too large"))
                }
                Err(_) => self.error(format!("expected a non-negative integer, found `{s}`")),
            },
            t => self.error(format!("expected an integer, found {t}")),
        }
    }

    /// An integer that has to fit in a smaller type than `usize`.
    fn small<T: TryFrom<usize>>(&mut self, what: &str) -> PResult<T> {
        let v = self.usize()?;
        T::try_from(v).or_else(|_| {
            self.pos -= 1;
            self.error(format!("{what} out of range"))
        })
    }

    fn f64(&mut self) -> PResult<f64> {
        let neg = self.eat('-');
        let v = match self.peek().clone() {
            Tok::Num(s) => s.parse::<f64>().ok(),
            Tok::Ident(s) if s == "inf" => Some(f64::INFINITY),
            Tok::Ident(s) if s == "NaN" || s == "nan" => Some(f64::NAN),
            _ => None,
        };
        match v {
            Some(v) => {
                self.pos += 1;
                Ok(if neg { -v } else { v })
            }
            None => self.error(format!("expected a number, found {}", self.peek())),
        }
    }

    fn list<T>(&mut self, mut item: impl FnMut(&mut Self) -> PResult<T>) -> PResult<Vec<T>> {
        self.expect('[')?;
        let mut v = Vec::new();
        if !self.eat(']') {
            loop {
                v.push(item(self)?);
                if self.eat(']') {
                    break;
                }
                self.expect(',')?;
            }
        }
        Ok(v)
    }

    fn ty(&mut self) -> PResult<TensorType> {
        let start = self.pos;
        let name = self.ident()?;
        let Some(dtype) = DType::from_name(&name) else {
            self.pos -= 1;
            return self.error(format!("unknown dtype `{name}`"));
        };
        let shape = self.list(Self::usize)?;
        let ty = TensorType { dtype, shape };
        // Checked here because the validator does not know the line of a
        // declaration.
        ty.check_size().or_else(|m| {
            self.pos = start;
            self.error(m)
        })?;
        Ok(ty)
    }

    fn init(&mut self) -> PResult<Init> {
        if *self.peek() == Tok::Punct('[') {
            return Ok(Init::Values(self.list(Self::f64)?));
        }
        if matches!(self.peek(), Tok::Num(_) | Tok::Punct('-')) {
            return Ok(Init::Fill(self.f64()?));
        }
        match self.ident()?.as_str() {
            "zeros" => Ok(Init::Zeros),
            "ones" => Ok(Init::Fill(1.0)),
            "normal" => {
                self.expect('(')?;
                let std = self.f64()?;
                self.expect(')')?;
                Ok(Init::Normal { std })
            }
            "uniform" => {
                self.expect('(')?;
                let most = self.f64()?;
                self.expect(')')?;
                Ok(Init::Uniform { most })
            }
            s => {
                self.pos -= 1;
                self.error(format!("unknown initializer `{s}`"))
            }
        }
    }

    fn origin(&mut self) -> PResult<Origin> {
        let mut o = Origin::default();
        if !matches!(self.peek(), Tok::Ident(s) if s == "loc") {
            return Ok(o);
        }
        self.pos += 1;
        self.expect('(')?;
        match self.peek().clone() {
            Tok::Str(s) => o.scope = s,
            t => return self.error(format!("expected a scope string, found {t}")),
        }
        self.pos += 1;
        while self.eat(',') {
            match self.ident()?.as_str() {
                "layer" => {
                    self.expect('=')?;
                    o.layer = Some(self.small("layer")?);
                }
                "phase" => {
                    self.expect('=')?;
                    let p = self.ident()?;
                    o.phase = Phase::from_name(&p)
                        .map_or_else(|| self.error(format!("unknown phase `{p}`")), Ok)?;
                }
                "span" => {
                    self.expect('=')?;
                    let file = self.small("span")?;
                    self.expect(':')?;
                    let lo = self.small("span")?;
                    if *self.peek() != Tok::DotDot {
                        return self.error("expected `..` in span");
                    }
                    self.pos += 1;
                    let hi = self.small("span")?;
                    o.span = Some(Span { file, lo, hi });
                }
                a => return self.error(format!("unknown loc attribute `{a}`")),
            }
        }
        self.expect(')')?;
        Ok(o)
    }
}

/// Collected attributes of one op call.
#[derive(Default)]
struct Attrs {
    lists: HashMap<String, Vec<usize>>,
    ints: HashMap<String, usize>,
    floats: HashMap<String, f64>,
    flags: Vec<String>,
}

/// Parses a graph and validates it.
pub fn parse(src: &str) -> Result<Graph, ParseError> {
    let mut p = Parser {
        toks: lex(src)?,
        pos: 0,
    };
    let mut g = Graph::default();
    let mut values: HashMap<String, NodeId> = HashMap::new();
    let mut stmt_pos = Vec::new();
    loop {
        let start = p.pos;
        match p.bump() {
            Tok::Eof => break,
            Tok::Ident(kw) => match kw.as_str() {
                "param" => {
                    let name = p.ident()?;
                    p.expect(':')?;
                    let ty = p.ty()?;
                    p.expect('=')?;
                    let source = match (p.peek().clone(), p.peek_at(1)) {
                        (Tok::Ident(parent), Tok::Punct('['))
                            if !matches!(
                                parent.as_str(),
                                "zeros" | "ones" | "normal" | "uniform"
                            ) =>
                        {
                            p.pos += 1;
                            let Some(i) = g.params.iter().position(|q| q.name == parent) else {
                                p.pos -= 1;
                                return p.error(format!("unknown param `{parent}`"));
                            };
                            p.expect('[')?;
                            let index = p.usize()?;
                            p.expect(']')?;
                            ParamSource::Slice {
                                parent: i as u32,
                                index,
                            }
                        }
                        _ => ParamSource::Init(p.init()?),
                    };
                    let mut stored = None;
                    if matches!(p.peek(), Tok::Ident(s) if s == "in") {
                        p.pos += 1;
                        let name = p.ident()?;
                        let Some(d) = DType::from_name(&name) else {
                            p.pos -= 1;
                            return p.error(format!("unknown dtype `{name}`"));
                        };
                        stored = Some(d);
                    }
                    g.params.push(crate::graph::ParamInfo {
                        name,
                        ty,
                        source,
                        stored,
                    });
                }
                "state" => {
                    let name = p.ident()?;
                    p.expect(':')?;
                    let ty = p.ty()?;
                    p.expect('=')?;
                    let init = p.init()?;
                    let mut param = None;
                    if matches!(p.peek(), Tok::Ident(s) if s == "for") {
                        p.pos += 1;
                        let pname = p.ident()?;
                        match g.params.iter().position(|q| q.name == pname) {
                            Some(i) => param = Some(i as u32),
                            None => {
                                p.pos -= 1;
                                return p.error(format!("unknown param `{pname}`"));
                            }
                        }
                    }
                    g.add_state(&name, ty, init, param);
                }
                "input" => {
                    let name = p.ident()?;
                    p.expect(':')?;
                    let ty = p.ty()?;
                    g.add_input(&name, ty);
                }
                "scalar" => {
                    let name = p.ident()?;
                    g.add_scalar(&name);
                }
                "output" => {
                    let name = p.ident()?;
                    p.expect('=')?;
                    let node = value_ref(&mut p, &values)?;
                    g.add_output(&name, node);
                }
                "update" => {
                    let name = p.ident()?;
                    p.expect('=')?;
                    let node = value_ref(&mut p, &values)?;
                    let target = match g.lookup(&name) {
                        Some(crate::graph::Leaf::Param(i)) => Persistent::Param(i),
                        Some(crate::graph::Leaf::State(i)) => Persistent::State(i),
                        _ => {
                            p.pos = start + 1;
                            return p.error(format!("`{name}` is not a param or state"));
                        }
                    };
                    g.add_update(target, node);
                }
                _ => {
                    p.pos = start;
                    return p.error(format!("unknown statement `{kw}`"));
                }
            },
            Tok::Value(name) => {
                if values.contains_key(&name) {
                    p.pos = start;
                    return p.error(format!("`%{name}` is defined twice"));
                }
                p.expect('=')?;
                let (op, args) = node_op(&mut p, &g, &values)?;
                p.expect(':')?;
                let ty = p.ty()?;
                let origin = p.origin()?;
                let id = NodeId(g.nodes.len() as u32);
                g.nodes.push(crate::graph::Node {
                    op,
                    args,
                    ty,
                    origin,
                });
                values.insert(name, id);
                stmt_pos.push(start);
            }
            t => {
                p.pos = start;
                return p.error(format!("expected a statement, found {t}"));
            }
        }
    }
    if let Err(errs) = g.validate() {
        let e = &errs[0];
        let tok = match e.node {
            Some(n) => stmt_pos[n.index()],
            None => 0,
        };
        let (_, line, col) = p.toks[tok];
        return Err(ParseError {
            line,
            col,
            message: e.message.clone(),
        });
    }
    Ok(g)
}

fn value_ref(p: &mut Parser, values: &HashMap<String, NodeId>) -> PResult<NodeId> {
    match p.peek().clone() {
        Tok::Value(v) => match values.get(&v) {
            Some(id) => {
                p.pos += 1;
                Ok(*id)
            }
            None => p.error(format!("`%{v}` is not defined")),
        },
        t => p.error(format!("expected a value, found {t}")),
    }
}

fn node_op(
    p: &mut Parser,
    g: &Graph,
    values: &HashMap<String, NodeId>,
) -> PResult<(Op, Vec<NodeId>)> {
    let op_pos = p.pos;
    let name = p.ident()?;
    p.expect('(')?;
    let leaf = matches!(name.as_str(), "param" | "state" | "input" | "scalar");
    if leaf {
        let decl = p.ident()?;
        p.expect(')')?;
        let op = match (name.as_str(), g.lookup(&decl)) {
            ("param", Some(crate::graph::Leaf::Param(i))) => Op::Param(i),
            ("state", Some(crate::graph::Leaf::State(i))) => Op::State(i),
            ("input", Some(crate::graph::Leaf::Input(i))) => Op::Input(i),
            ("scalar", Some(crate::graph::Leaf::Scalar(i))) => Op::Scalar(i),
            _ => {
                p.pos -= 2;
                return p.error(format!("no {name} named `{decl}`"));
            }
        };
        return Ok((op, vec![]));
    }
    let mut args = Vec::new();
    let mut attrs = Attrs::default();
    let mut constant = None;
    if !p.eat(')') {
        loop {
            match p.peek().clone() {
                Tok::Value(_) => args.push(value_ref(p, values)?),
                Tok::Num(_) | Tok::Punct('-') if name == "const" => constant = Some(p.f64()?),
                Tok::Ident(s) if name == "const" && (s == "inf" || s == "NaN" || s == "nan") => {
                    constant = Some(p.f64()?)
                }
                Tok::Ident(key) => {
                    p.pos += 1;
                    if !p.eat('=') {
                        attrs.flags.push(key);
                    } else if *p.peek() == Tok::Punct('[') {
                        let v = p.list(Parser::usize)?;
                        attrs.lists.insert(key, v);
                    } else if key == "fill" || key == "p" {
                        let v = p.f64()?;
                        attrs.floats.insert(key, v);
                    } else {
                        let v = p.usize()?;
                        attrs.ints.insert(key, v);
                    }
                }
                t => return p.error(format!("expected an operand or attribute, found {t}")),
            }
            if p.eat(')') {
                break;
            }
            p.expect(',')?;
        }
    }
    let end = p.pos;
    p.pos = op_pos;
    let op = if let Some(u) = UnaryOp::from_name(&name) {
        Op::Unary(u)
    } else if let Some(b) = BinaryOp::from_name(&name) {
        Op::Binary(b)
    } else {
        match name.as_str() {
            "const" => match constant {
                Some(v) => Op::Const(v),
                None => return p.error("const needs a value"),
            },
            "iota" | "concat" | "gather" | "scatter_add" | "put_along_axis" => {
                let axis = take(&mut attrs.ints, p, &name, "axis")?;
                match name.as_str() {
                    "iota" => Op::Iota { axis },
                    "concat" => Op::Concat { axis },
                    "gather" => Op::Gather { axis },
                    "put_along_axis" => Op::PutAlongAxis { axis },
                    _ => Op::ScatterAdd {
                        axis,
                        acc: args.len() == 3,
                    },
                }
            }
            "where" => Op::Where,
            "cast" => Op::Cast,
            "reshape" => Op::Reshape,
            "broadcast" => Op::Broadcast,
            "permute" => Op::Permute(take_list(&mut attrs, p, &name, "perm")?),
            "slice" => Op::Slice {
                start: take_list(&mut attrs, p, &name, "start")?,
                end: take_list(&mut attrs, p, &name, "end")?,
            },
            "pad" => Op::Pad {
                start: take_list(&mut attrs, p, &name, "start")?,
            },
            "reduce_sum" | "reduce_max" => Op::Reduce {
                op: ReduceOp::from_name(&name[7..]).unwrap(),
                axes: take_list(&mut attrs, p, &name, "axes")?,
                keep: take_flag(&mut attrs.flags, "keep"),
            },
            "matmul" => Op::MatMul {
                ta: take_flag(&mut attrs.flags, "ta"),
                tb: take_flag(&mut attrs.flags, "tb"),
            },
            "matmul_add" => Op::MatMulAdd {
                ta: take_flag(&mut attrs.flags, "ta"),
                tb: take_flag(&mut attrs.flags, "tb"),
            },
            "decay_mul" => Op::DecayMul {
                reverse: take_flag(&mut attrs.flags, "reverse"),
            },
            "decay_solve" => Op::DecaySolve {
                reverse: take_flag(&mut attrs.flags, "reverse"),
            },
            "conv2d" | "conv2d_input_bwd" | "conv2d_weight_bwd" => {
                let stride = take(&mut attrs.ints, p, &name, "stride")?;
                match name.as_str() {
                    "conv2d" => Op::Conv2d { stride },
                    "conv2d_input_bwd" => Op::Conv2dInputBwd { stride },
                    _ => Op::Conv2dWeightBwd { stride },
                }
            }
            "softmax" => Op::Softmax,
            "softmax_bwd" => Op::SoftmaxBwd,
            "causal_mask" => Op::CausalMask {
                fill: take(&mut attrs.floats, p, &name, "fill")?,
                window: attrs.ints.remove("window"),
            },
            "softmax_xent" | "softmax_xent_bwd" => {
                let classes = take(&mut attrs.ints, p, &name, "classes")?;
                if name == "softmax_xent" {
                    Op::SoftmaxXent { classes }
                } else {
                    Op::SoftmaxXentBwd { classes }
                }
            }
            "dropout" => {
                let prob = take(&mut attrs.floats, p, &name, "p")?;
                let seed = take_seed(&mut attrs, p, &name)?;
                Op::Dropout { p: prob, seed }
            }
            "random" => {
                let seed = take_seed(&mut attrs, p, &name)?;
                Op::Random { seed }
            }
            "stop_gradient" => Op::StopGradient,
            _ => return p.error(format!("unknown op `{name}`")),
        }
    };
    let extra = attrs
        .lists
        .keys()
        .chain(attrs.ints.keys())
        .chain(attrs.floats.keys())
        .chain(attrs.flags.iter())
        .next();
    if let Some(k) = extra {
        return p.error(format!("{name} does not take `{k}`"));
    }
    if constant.is_some() && name != "const" {
        return p.error(format!("{name} does not take a literal"));
    }
    p.pos = end;
    Ok((op, args))
}

fn take<T>(all: &mut HashMap<String, T>, p: &Parser, name: &str, key: &str) -> PResult<T> {
    match all.remove(key) {
        Some(v) => Ok(v),
        None => p.error(format!("{name} needs `{key}=`")),
    }
}

fn take_seed(attrs: &mut Attrs, p: &Parser, name: &str) -> PResult<u32> {
    let seed = take(&mut attrs.ints, p, name, "seed")?;
    let wide = |_| p.error(format!("{name} seed {seed} does not fit in 32 bits"));
    u32::try_from(seed).or_else(wide)
}

fn take_list(attrs: &mut Attrs, p: &Parser, name: &str, key: &str) -> PResult<Vec<usize>> {
    match attrs.lists.remove(key) {
        Some(v) => Ok(v),
        None => p.error(format!("{name} needs `{key}=[..]`")),
    }
}

fn take_flag(flags: &mut Vec<String>, f: &str) -> bool {
    let before = flags.len();
    flags.retain(|x| x != f);
    flags.len() != before
}
