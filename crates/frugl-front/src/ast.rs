//! Syntax tree of a `.frugl` program. Every node keeps its source span.

use crate::diag::Span;
use frugl_ir::DType;

#[derive(Clone, PartialEq, Debug)]
pub struct Program {
    pub items: Vec<Item>,
}

#[derive(Clone, PartialEq, Debug)]
pub enum Item {
    Const(ConstDecl),
    Model(ModelDecl),
    Fn(FnDecl),
    Optimizer(OptDecl),
    Train(TrainDecl),
}

impl Item {
    pub fn name(&self) -> &Ident {
        match self {
            Item::Const(c) => &c.name,
            Item::Model(m) => &m.name,
            Item::Fn(f) => &f.name,
            Item::Optimizer(o) => &o.name,
            Item::Train(t) => &t.name,
        }
    }
}

#[derive(Clone, PartialEq, Debug)]
pub struct Ident {
    pub name: String,
    pub span: Span,
}

/// `const C = 768;`
#[derive(Clone, PartialEq, Debug)]
pub struct ConstDecl {
    pub name: Ident,
    pub value: Expr,
}

/// `model GPT2 { param wte: f32[Vp, C] = normal(0.02); ... }`
#[derive(Clone, PartialEq, Debug)]
pub struct ModelDecl {
    pub name: Ident,
    pub params: Vec<ParamDecl>,
}

#[derive(Clone, PartialEq, Debug)]
pub struct ParamDecl {
    pub name: Ident,
    pub ty: TypeExpr,
    /// `zeros`, `ones`, a number or `normal(std)`.
    pub init: Expr,
    /// The name of the param's tensor in a model file, as in
    /// `from "model.layers.{}.mlp.up_proj.weight"`. With `{}` the file has
    /// one tensor for each index of the param's first axis, and with
    /// several for each index of as many first axes.
    pub from: Option<(String, Span)>,
}

#[derive(Clone, PartialEq, Debug)]
pub struct TypeExpr {
    pub kind: TypeKind,
    pub span: Span,
}

#[derive(Clone, PartialEq, Debug)]
pub enum TypeKind {
    /// `f32[..N, D]`. A bare dtype such as `f32` is a scalar.
    Tensor { dtype: DType, dims: Vec<Dim> },
    /// A model type such as `GPT2`.
    Named(Ident),
    /// `int`: a compile-time integer, such as a layer index. Only function
    /// parameters can have it. The argument stays a number, so
    /// `w[l]` is a slice rather than a gather.
    Int,
}

#[derive(Clone, PartialEq, Debug)]
pub enum Dim {
    /// `..N`: any number of leading dims, bound to the shape variable `N`.
    Pack(Ident),
    Expr(Expr),
}

/// A shape variable of a function: `I` or the pack `..N`.
#[derive(Clone, PartialEq, Debug)]
pub struct Generic {
    pub name: Ident,
    pub pack: bool,
}

#[derive(Clone, PartialEq, Debug)]
pub struct FnParam {
    pub name: Ident,
    pub ty: TypeExpr,
    /// A value used when a call leaves this parameter out, as in `s: f32 = 1.0`.
    pub default: Option<Expr>,
}

/// `fn linear[..N, I, O](x: f32[..N, I], ...) -> f32[..N, O] { ... }`
#[derive(Clone, PartialEq, Debug)]
pub struct FnDecl {
    pub name: Ident,
    pub generics: Vec<Generic>,
    pub params: Vec<FnParam>,
    /// The types it returns, as in `-> f32[B, T], f32[]`: none for a
    /// function that gives a condition.
    pub ret: Vec<TypeExpr>,
    pub body: Block,
}

/// `optimizer AdamW(lr: f32, b1: f32 = 0.9) { state m = zeros; step(p, g, t) { ... } }`
#[derive(Clone, PartialEq, Debug)]
pub struct OptDecl {
    pub name: Ident,
    pub params: Vec<OptParam>,
    pub states: Vec<StateDecl>,
    /// The `step` keyword, for diagnostics.
    pub step_span: Span,
    /// The shape variables of `step[R, C](p: f32[R, C], g, t)`.
    pub generics: Vec<Generic>,
    /// `step(p, g, t)`: the parameter, its gradient and the step number.
    pub step_params: Vec<Ident>,
    /// The type of the parameter, as in `step[R, C](p: f32[R, C], g, t)`.
    /// A step without it is elementwise. A step with it is lowered at the
    /// type of each param it updates and may use any op.
    pub param_ty: Option<TypeExpr>,
    pub body: Block,
}

impl OptDecl {
    /// The signature of a `step` that declares its param's type, as a
    /// function of the param that returns it: `step[R, C](p: f32[R, C], g, t)`
    /// is `fn Muon[R, C](p: f32[R, C]) { return p; }`. The shape variables
    /// are checked and bound as those of a function.
    pub fn signature(&self) -> Option<FnDecl> {
        let ty = self.param_ty.clone()?;
        let p = self.step_params.first()?.clone();
        let ret = Stmt {
            kind: StmtKind::Return(vec![Expr {
                kind: ExprKind::Name(p.name.clone()),
                span: p.span,
            }]),
            span: p.span,
        };
        Some(FnDecl {
            name: self.name.clone(),
            generics: self.generics.clone(),
            params: vec![FnParam {
                name: p,
                ty,
                default: None,
            }],
            ret: Vec::new(),
            body: Block {
                stmts: vec![ret],
                span: self.step_span,
            },
        })
    }
}

/// A hyperparameter. One without a default is a runtime scalar.
#[derive(Clone, PartialEq, Debug)]
pub struct OptParam {
    pub name: Ident,
    pub ty: TypeExpr,
    pub default: Option<Expr>,
}

#[derive(Clone, PartialEq, Debug)]
pub struct StateDecl {
    pub name: Ident,
    pub init: Expr,
}

/// `train NAME { model ...; data ...; loss ...; ... }`
#[derive(Clone, PartialEq, Debug)]
pub struct TrainDecl {
    pub name: Ident,
    pub clauses: Vec<Clause>,
}

impl TrainDecl {
    /// The model that it trains.
    pub fn model(&self) -> Option<&Ident> {
        self.clauses.iter().find_map(|c| match &c.kind {
            ClauseKind::Model { name, .. } => Some(name),
            _ => None,
        })
    }

    /// The columns that its `batch` clause names.
    pub fn columns(&self) -> impl Iterator<Item = &(Ident, TypeExpr)> {
        let lists = self.clauses.iter().filter_map(|c| match &c.kind {
            ClauseKind::Batch(list) => Some(list),
            _ => None,
        });
        lists.flatten()
    }
}

#[derive(Clone, PartialEq, Debug)]
pub struct Clause {
    pub kind: ClauseKind,
    pub span: Span,
}

#[derive(Clone, PartialEq, Debug)]
pub enum ClauseKind {
    /// `model GPT2 from "gpt2_124M.bin";`
    Model { name: Ident, from: Option<String> },
    /// `data train = tokens("a.bin", B, T), val = tokens("b.bin", B, T);`
    Data(Vec<(Ident, Expr)>),
    /// `batch x: f32[B, 8], y: f32[B];`: the columns that a batch takes from
    /// the files of `columns(...)`.
    Batch(Vec<(Ident, TypeExpr)>),
    /// `loss mean(...);`
    Loss(Expr),
    /// `optimizer AdamW(lr = 1e-4);`, or with groups of params that use
    /// other values, `optimizer AdamW(lr = 1e-4, wd = 0.1) with wd = 0 for ln*, *_b;`
    Optimizer {
        name: Ident,
        args: Vec<Arg>,
        groups: Vec<OptGroup>,
    },
    /// `freeze wte, *_w;`: params that keep their values, as patterns of
    /// [`OptGroup::params`].
    Freeze(Vec<Ident>),
    /// `clip_grad_norm 1.0;`
    ClipGradNorm(Expr),
    /// `accumulate 4;`
    Accumulate(Expr),
    /// `draft 16;`
    Draft(Expr),
    /// `steps 40;`
    Steps(Expr),
    /// `eval every 10 on val batches 5;`
    Eval {
        every: Expr,
        on: Ident,
        batches: Expr,
    },
    /// `budget none;` or `budget 1 GiB;`
    Budget(Option<(Expr, Ident)>),
    /// `allow store bf16 for activations, store int8 for optimizer;`
    Allow(Vec<AllowItem>),
    /// `store q4 for frozen except router_w, *_gate;`: the params after
    /// `except`, as patterns of [`OptGroup::params`], are never quantized. The
    /// last are those of `, q8 for wte, f32 for *_norm`, which are in a type of
    /// their own.
    Store(AllowItem, Vec<Ident>, Vec<(Ident, Vec<Ident>)>),
    /// `reward "python3 -I reward.py --serve";`: the command that scores
    /// GRPO's replies.
    Reward(String),
    /// `agent "python3 agent.py";`: the command whose runs GRPO trains on.
    Agent(String),
    /// `sample group 8, tokens 200, temperature 1.0;`: how GRPO draws its
    /// replies, as named settings.
    Sample(Vec<(Ident, Expr)>),
}

/// `with wd = 0 for ln*, *_b` in an `optimizer` clause: the arguments that
/// change for the params whose names match one of the patterns.
#[derive(Clone, PartialEq, Debug)]
pub struct OptGroup {
    /// The other optimizer of `with Muon(lr = 0.02) for qkv_w`, if the
    /// group names one. Its `args` are then the arguments of that call.
    pub optimizer: Option<Ident>,
    /// Named arguments, as in `wd = 0`.
    pub args: Vec<Arg>,
    /// Param names, in which `*` matches any run of characters.
    pub params: Vec<Ident>,
}

#[derive(Clone, PartialEq, Debug)]
pub struct AllowItem {
    pub dtype: Ident,
    pub class: Ident,
}

#[derive(Clone, PartialEq, Debug)]
pub struct Block {
    pub stmts: Vec<Stmt>,
    pub span: Span,
}

#[derive(Clone, PartialEq, Debug)]
pub struct Stmt {
    pub kind: StmtKind,
    pub span: Span,
}

#[derive(Clone, PartialEq, Debug)]
pub enum StmtKind {
    /// `let x = e;` or, with `mutable`, `var x = e;`. `let x: f32[B, T] = e;`
    /// checks the type of `e`. `let a, b = f(x);` names the values of a
    /// function that returns more than one: `more` holds `b`.
    Let {
        name: Ident,
        more: Vec<Ident>,
        mutable: bool,
        ty: Option<TypeExpr>,
        value: Expr,
    },
    Assign {
        name: Ident,
        value: Expr,
    },
    /// `return x;`, or `return a, b;` in a function that returns two values.
    Return(Vec<Expr>),
    /// `for l in 0..L { ... }`, unrolled at compile time.
    For {
        var: Ident,
        lo: Expr,
        hi: Expr,
        body: Block,
    },
    /// `if c { ... } else { ... }` on a compile-time condition: only the
    /// chosen block is built. `else if` is an `else` block that holds one
    /// `if`.
    If {
        cond: Expr,
        then: Block,
        otherwise: Option<Block>,
    },
}

#[derive(Clone, PartialEq, Debug)]
pub struct Expr {
    pub kind: ExprKind,
    pub span: Span,
}

#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub enum BinOp {
    Add,
    Sub,
    Mul,
    Div,
    /// `%`, the remainder of compile-time integers
    Rem,
    /// `**`
    Pow,
    /// `@`
    MatMul,
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
    /// `and` and `or` join compile-time conditions or bool tensors.
    And,
    Or,
}

impl BinOp {
    pub fn symbol(self) -> &'static str {
        match self {
            BinOp::Add => "+",
            BinOp::Sub => "-",
            BinOp::Mul => "*",
            BinOp::Div => "/",
            BinOp::Rem => "%",
            BinOp::Pow => "**",
            BinOp::MatMul => "@",
            BinOp::Eq => "==",
            BinOp::Ne => "!=",
            BinOp::Lt => "<",
            BinOp::Le => "<=",
            BinOp::Gt => ">",
            BinOp::Ge => ">=",
            BinOp::And => "and",
            BinOp::Or => "or",
        }
    }

    pub fn is_comparison(self) -> bool {
        matches!(
            self,
            BinOp::Eq | BinOp::Ne | BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge
        )
    }
}

#[derive(Clone, PartialEq, Debug)]
pub enum ExprKind {
    Int(i64),
    Float(f64),
    Str(String),
    Name(String),
    Neg(Box<Expr>),
    /// `not c` of a compile-time condition or a bool tensor.
    Not(Box<Expr>),
    Binary(BinOp, Box<Expr>, Box<Expr>),
    /// `x as bf16`
    Cast(Box<Expr>, DType),
    /// `f(a, b, classes = V)`
    Call(Ident, Vec<Arg>),
    /// `x.f(a)`, the same as `f(x, a)`.
    Method(Box<Expr>, Ident, Vec<Arg>),
    /// `m.wte`, `batch.idx` or `x.T`.
    Field(Box<Expr>, Ident),
    /// `x[l]`, `x[:, 0:C]` or `table[idx]`.
    Index(Box<Expr>, Vec<IndexItem>),
}

/// A call argument, optionally named: `classes = V`.
#[derive(Clone, PartialEq, Debug)]
pub struct Arg {
    pub name: Option<Ident>,
    pub value: Expr,
}

#[derive(Clone, PartialEq, Debug)]
pub enum IndexItem {
    Expr(Expr),
    /// `lo:hi`, either bound optional.
    Range(Option<Expr>, Option<Expr>),
}
