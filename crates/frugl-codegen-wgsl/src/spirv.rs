//! SPIR-V for Vulkan from the WGSL that this crate writes, so that a page
//! and a graphics card run the same kernels.
//!
//! It reads the part of WGSL that the kernels and `frugl_rt.wgsl` use, in one
//! pass that writes code while it parses. It is no checker: its input is our
//! own text, so what it does not know is a panic. A `var` is a variable of
//! the function and a `let` is a value. Both sides of `&&` and `||` run, which
//! in the kernels changes no memory. Functions that `main` does not reach
//! are left out.
//!
//! The memory of a kernel is no binding: many drivers show a kernel at most 4
//! GiB of one and Mesa lavapipe 128 MiB. The module takes the address of
//! the memory as its one push constant. It is SPIR-V 1.5 and needs Vulkan 1.2
//! with `bufferDeviceAddress`, which every driver of version 1.3 has.
//!
//! Drivers also limit one piece of memory, those of AMD for Windows to 2 GiB.
//! Memory of several blocks has the addresses of its blocks in a second table,
//! and the high bits of an index say in which block an element is.

use std::collections::HashMap;
use std::fmt::Debug;

#[derive(Copy, Clone, PartialEq, Eq, Hash, Debug)]
enum Ty {
    Void,
    Bool,
    I32,
    U32,
    F32,
    /// Two to four values of a type.
    Vec(Item, u32),
    /// `mat4x4<f32>`.
    Mat,
    /// An array of a fixed length, or without one if it is 0.
    Array(Item, u32),
}

/// What a vector or an array holds.
#[derive(Copy, Clone, PartialEq, Eq, Hash, Debug)]
enum Item {
    I32,
    U32,
    F32,
    Vec4U,
    Vec4F,
}

impl Item {
    fn ty(self) -> Ty {
        match self {
            Item::I32 => Ty::I32,
            Item::U32 => Ty::U32,
            Item::F32 => Ty::F32,
            Item::Vec4U => Ty::Vec(Item::U32, 4),
            Item::Vec4F => Ty::Vec(Item::F32, 4),
        }
    }

    fn of(ty: Ty) -> Item {
        let all = [Item::I32, Item::U32, Item::F32, Item::Vec4U, Item::Vec4F];
        all.into_iter()
            .find(|i| i.ty() == ty)
            .unwrap_or_else(|| panic!("no array or vector of {ty:?}"))
    }

    fn bytes(self) -> u32 {
        match self {
            Item::Vec4U | Item::Vec4F => 16,
            _ => 4,
        }
    }
}

impl Ty {
    /// The type of an element.
    fn element(self) -> Ty {
        match self {
            Ty::Vec(i, _) | Ty::Array(i, _) => i.ty(),
            Ty::Mat => Ty::Vec(Item::F32, 4),
            _ => panic!("{self:?} has no elements"),
        }
    }

    /// The type of its numbers.
    fn scalar(self) -> Ty {
        match self {
            Ty::Vec(i, _) => i.ty(),
            Ty::Mat => Ty::F32,
            _ => self,
        }
    }
}

/// A result id and its type.
#[derive(Copy, Clone, Debug)]
struct Value {
    id: u32,
    ty: Ty,
}

/// A pointer and what is there.
#[derive(Copy, Clone, Debug)]
struct Place {
    ptr: u32,
    ty: Ty,
    class: u32,
    /// Whether it is an array that is the member of a struct.
    block: bool,
}

/// An expression so far. An abstract number has no type until it meets one.
#[derive(Copy, Clone, Debug)]
enum Expr {
    Int(i64),
    Value(Value),
    Place(Place),
}

// Storage classes.
const INPUT: u32 = 1;
const UNIFORM: u32 = 2;
const WORKGROUP: u32 = 4;
const FUNCTION: u32 = 7;
const PUSH: u32 = 9;
/// Memory that a kernel reaches by its address.
const ADDRESSED: u32 = 5349;

// Decorations.
const BLOCK: u32 = 2;
const ARRAY_STRIDE: u32 = 6;
const BUILT_IN: u32 = 11;
const BINDING: u32 = 33;
const SET: u32 = 34;
const OFFSET: u32 = 35;
const COHERENT: u32 = 23;
const NO_CONTRACTION: u32 = 42;

/// The names of the opcodes that this module writes.
mod op {
    pub const EXT_INST_IMPORT: u32 = 11;
    pub const EXT_INST: u32 = 12;
    pub const MEMORY_MODEL: u32 = 14;
    pub const ENTRY_POINT: u32 = 15;
    pub const EXECUTION_MODE: u32 = 16;
    pub const CAPABILITY: u32 = 17;
    pub const TYPE_VOID: u32 = 19;
    pub const TYPE_BOOL: u32 = 20;
    pub const TYPE_INT: u32 = 21;
    pub const TYPE_FLOAT: u32 = 22;
    pub const TYPE_VECTOR: u32 = 23;
    pub const TYPE_MATRIX: u32 = 24;
    pub const TYPE_ARRAY: u32 = 28;
    pub const TYPE_RUNTIME_ARRAY: u32 = 29;
    pub const TYPE_STRUCT: u32 = 30;
    pub const TYPE_POINTER: u32 = 32;
    pub const TYPE_FUNCTION: u32 = 33;
    pub const CONSTANT_TRUE: u32 = 41;
    pub const CONSTANT_FALSE: u32 = 42;
    pub const CONSTANT: u32 = 43;
    pub const CONSTANT_NULL: u32 = 46;
    pub const FUNCTION: u32 = 54;
    pub const FUNCTION_PARAMETER: u32 = 55;
    pub const FUNCTION_END: u32 = 56;
    pub const FUNCTION_CALL: u32 = 57;
    pub const VARIABLE: u32 = 59;
    pub const LOAD: u32 = 61;
    pub const STORE: u32 = 62;
    pub const ACCESS_CHAIN: u32 = 65;
    pub const DECORATE: u32 = 71;
    pub const MEMBER_DECORATE: u32 = 72;
    pub const VECTOR_EXTRACT_DYNAMIC: u32 = 77;
    pub const VECTOR_SHUFFLE: u32 = 79;
    pub const COMPOSITE_CONSTRUCT: u32 = 80;
    pub const COMPOSITE_EXTRACT: u32 = 81;
    pub const TRANSPOSE: u32 = 84;
    pub const CONVERT_F_TO_U: u32 = 109;
    pub const CONVERT_F_TO_S: u32 = 110;
    pub const CONVERT_S_TO_F: u32 = 111;
    pub const CONVERT_U_TO_F: u32 = 112;
    pub const BITCAST: u32 = 124;
    pub const S_NEGATE: u32 = 126;
    pub const F_NEGATE: u32 = 127;
    pub const F_ADD: u32 = 129;
    pub const VECTOR_TIMES_SCALAR: u32 = 142;
    pub const MATRIX_TIMES_MATRIX: u32 = 146;
    pub const LOGICAL_NOT: u32 = 168;
    pub const SELECT: u32 = 169;
    pub const SHIFT_RIGHT: u32 = 194;
    pub const AND: u32 = 199;
    pub const NOT: u32 = 200;
    pub const CONTROL_BARRIER: u32 = 224;
    pub const ATOMIC_LOAD: u32 = 227;
    pub const ATOMIC_STORE: u32 = 228;
    pub const ATOMIC_AND: u32 = 240;
    pub const ATOMIC_OR: u32 = 241;
    pub const LOOP_MERGE: u32 = 246;
    pub const SELECTION_MERGE: u32 = 247;
    pub const LABEL: u32 = 248;
    pub const BRANCH: u32 = 249;
    pub const BRANCH_CONDITIONAL: u32 = 250;
    pub const RETURN: u32 = 253;
    pub const RETURN_VALUE: u32 = 254;
    pub const UNREACHABLE: u32 = 255;
}

/// The opcode of a binary operator on i32, u32, f32 and bool, 0 if there is
/// none, and how tightly it binds.
fn operator(s: &str) -> Option<([u32; 4], u8)> {
    Some(match s {
        "||" => ([0, 0, 0, 166], 1),
        "&&" => ([0, 0, 0, 167], 2),
        "|" => ([197, 197, 0, 166], 3),
        "^" => ([198, 198, 0, 0], 4),
        "&" => ([199, 199, 0, 167], 5),
        "==" => ([170, 170, 180, 164], 6),
        // A NaN differs from every number.
        "!=" => ([171, 171, 183, 165], 6),
        "<" => ([177, 176, 184, 0], 7),
        ">" => ([173, 172, 186, 0], 7),
        "<=" => ([179, 178, 188, 0], 7),
        ">=" => ([175, 174, 190, 0], 7),
        "<<" => ([196, 196, 0, 0], 8),
        ">>" => ([195, 194, 0, 0], 8),
        "+" => ([128, 128, op::F_ADD, 0], 9),
        "-" => ([130, 130, 131, 0], 9),
        "*" => ([132, 132, 133, 0], 10),
        "/" => ([135, 134, 136, 0], 10),
        "%" => ([138, 137, 140, 0], 10),
        _ => return None,
    })
}

/// The numbers of GLSL.std.450 for a function on f32, i32 and u32.
fn glsl(name: &str) -> Option<[u32; 3]> {
    Some(match name {
        "abs" => [4, 5, 0],
        "sign" => [6, 7, 0],
        "fract" => [10, 0, 0],
        "sqrt" => [31, 0, 0],
        "min" => [37, 39, 38],
        "max" => [40, 42, 41],
        "clamp" => [43, 45, 44],
        _ => return None,
    })
}

#[derive(Clone, PartialEq, Debug)]
enum Token<'a> {
    Name(&'a str),
    Number(&'a str),
    Sign(&'a str),
}

fn tokens(mut s: &str) -> Vec<Token<'_>> {
    const LONG: [&str; 17] = [
        "&&", "||", "==", "!=", "<=", ">=", "<<", ">>", "++", "--", "+=", "-=", "*=", "/=", "^=",
        "|=", "->",
    ];
    let mut all = Vec::new();
    loop {
        s = s.trim_start();
        if let Some(rest) = s.strip_prefix("//") {
            s = rest.split_once('\n').map_or("", |r| r.1);
            continue;
        }
        let Some(first) = s.chars().next() else {
            return all;
        };
        let word = |c: char| c.is_ascii_alphanumeric() || c == '_';
        let n = if first.is_ascii_digit() {
            // An exponent has a sign: after `e`, or after `p` in hex.
            let hex = s.starts_with("0x");
            let mut last = ' ';
            let end = s.find(|c: char| {
                let exponent = if hex { last == 'p' } else { last == 'e' };
                let part = word(c) || c == '.' || (exponent && "+-".contains(c));
                last = c;
                !part
            });
            let n = end.unwrap_or(s.len());
            all.push(Token::Number(&s[..n]));
            n
        } else if word(first) {
            let n = s.find(|c| !word(c)).unwrap_or(s.len());
            all.push(Token::Name(&s[..n]));
            n
        } else {
            // `array<vec4<f32>>` ends in two signs.
            let types = s.starts_with(">>")
                && matches!(all.last(), Some(Token::Name("f32" | "u32" | "i32")));
            let n = match LONG.iter().any(|l| s.starts_with(l)) && !types {
                true => 2,
                false => first.len_utf8(),
            };
            all.push(Token::Sign(&s[..n]));
            n
        };
        s = &s[n..];
    }
}

/// The value of a float such as `1e-5`, `0x1.8p+3` or `2.0`.
fn float(s: &str) -> f32 {
    let Some(hex) = s.strip_prefix("0x") else {
        return s.parse().unwrap_or_else(|_| panic!("a number `{s}`"));
    };
    let (digits, exponent) = hex.split_once('p').expect("a hex float has an exponent");
    let (whole, part) = digits.split_once('.').unwrap_or((digits, ""));
    let m = u64::from_str_radix(&format!("{whole}{part}"), 16).expect("hex digits");
    let e: i32 = exponent.parse().expect("an exponent");
    (m as f64 * 2f64.powi(e - 4 * part.len() as i32)) as f32
}

#[derive(Clone, Copy)]
struct Function {
    /// Where its parameters start among the tokens.
    at: usize,
    id: u32,
    /// Whether something calls it.
    used: bool,
}

struct Compiler<'a> {
    t: Vec<Token<'a>>,
    at: usize,
    ids: u32,
    /// The words of the decorations, of the types, constants and global
    /// variables, and of the functions.
    marks: Vec<u32>,
    globals: Vec<u32>,
    code: Vec<u32>,
    types: HashMap<Ty, u32>,
    /// The array types whose elements have a stride, and the pointers.
    laid: HashMap<Ty, u32>,
    /// Whether invocations read what others of their group have stored.
    shares: bool,
    pointers: HashMap<(u32, u32), u32>,
    signatures: HashMap<Vec<u32>, u32>,
    constants: HashMap<(Ty, u32), u32>,
    glsl: u32,
    /// The type of the address of the memory.
    address: u32,
    /// The bytes of a block of the memory, if it has several.
    split: Option<u32>,
    /// The ids of the global variables.
    interface: Vec<u32>,
    functions: HashMap<&'a str, Function>,
    /// Where the declaration of each global variable starts, and the ones
    /// that a function has reached.
    declared: HashMap<&'a str, usize>,
    reached: HashMap<&'a str, Place>,
    /// The names in scope, the innermost last.
    names: Vec<(&'a str, Expr)>,
    /// The variables and the code of the function that it writes.
    vars: Vec<u32>,
    body: Vec<u32>,
    /// Whether the current block has ended.
    ended: bool,
    returns: Ty,
    /// The labels after the innermost loop and at its next iteration.
    loops: Vec<[u32; 2]>,
}

fn put(to: &mut Vec<u32>, op: u32, words: &[u32]) {
    to.push((words.len() as u32 + 1) << 16 | op);
    to.extend(words);
}

/// How an access of memory by its address says that a value lies at a multiple
/// of its size.
fn aligned(p: Place) -> Vec<u32> {
    match p.class {
        ADDRESSED => vec![2, Item::of(p.ty).bytes()],
        _ => Vec::new(),
    }
}

fn string(s: &str) -> Vec<u32> {
    let mut b = s.as_bytes().to_vec();
    b.resize((b.len() + 1).next_multiple_of(4), 0);
    b.chunks(4)
        .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
        .collect()
}

/// The most blocks of memory that a kernel finds.
pub const BLOCKS: usize = 8;

/// The table of the blocks. Each has the two halves of its address first.
const BLOCK_TABLE: &str = "blocks_";

/// The SPIR-V of a WGSL module with one entry point, `main`. `split` gives the
/// bytes of each block, a power of two, if its memory has several.
pub fn compile(wgsl: &str, split: Option<u32>) -> Vec<u32> {
    let table = format!("var<uniform> {BLOCK_TABLE}: array<vec4<u32>, {BLOCKS}>;");
    let mut t = tokens(wgsl);
    if split.is_some() {
        t.extend(tokens(&table));
    }
    let mut c = Compiler {
        t,
        at: 0,
        ids: 0,
        marks: Vec::new(),
        globals: Vec::new(),
        code: Vec::new(),
        types: HashMap::new(),
        laid: HashMap::new(),
        shares: false,
        pointers: HashMap::new(),
        signatures: HashMap::new(),
        constants: HashMap::new(),
        glsl: 0,
        address: 0,
        split,
        interface: Vec::new(),
        functions: HashMap::new(),
        declared: HashMap::new(),
        reached: HashMap::new(),
        names: Vec::new(),
        vars: Vec::new(),
        body: Vec::new(),
        ended: true,
        returns: Ty::Void,
        loops: Vec::new(),
    };
    c.glsl = c.id();
    c.outline();
    let group = c.group();
    c.function("main", true);
    let mut done = vec!["main"];
    loop {
        let next = (c.functions.iter()).filter(|(n, f)| f.used && !done.contains(n));
        // In the order of the text, so that the words are always the same.
        let Some(name) = next.min_by_key(|(_, f)| f.at).map(|(n, _)| *n) else {
            break;
        };
        c.function(name, false);
        done.push(name);
    }

    let mut m = vec![0x07230203, 0x00010500, 0, c.ids + 1, 0];
    // Shader and PhysicalStorageBufferAddresses.
    put(&mut m, op::CAPABILITY, &[1]);
    put(&mut m, op::CAPABILITY, &[5347]);
    let import = [vec![c.glsl], string("GLSL.std.450")].concat();
    put(&mut m, op::EXT_INST_IMPORT, &import);
    // Addresses of 64 bits for the memory and the memory model of GLSL.
    put(&mut m, op::MEMORY_MODEL, &[5348, 1]);
    let main = c.functions["main"].id;
    let entry = [vec![5, main], string("main"), c.interface.clone()].concat();
    put(&mut m, op::ENTRY_POINT, &entry);
    put(&mut m, op::EXECUTION_MODE, &[main, 17, group, 1, 1]);
    if c.shares {
        // The arena is the one array without a length.
        for (_, &id) in c.laid.iter().filter(|(t, _)| matches!(t, Ty::Array(_, 0))) {
            put(&mut c.marks, op::MEMBER_DECORATE, &[id, 0, COHERENT]);
        }
    }
    m.extend(c.marks);
    m.extend(c.globals);
    m.extend(c.code);
    m
}

impl<'a> Compiler<'a> {
    fn id(&mut self) -> u32 {
        self.ids += 1;
        self.ids
    }

    fn fail(&self, what: impl Debug) -> ! {
        let near = &self.t[self.at.saturating_sub(12)..self.t.len().min(self.at + 6)];
        panic!("internal error: SPIR-V from WGSL: {what:?} at the end of {near:?}")
    }

    // The tokens.

    fn next(&mut self) -> Token<'a> {
        let t = self.t[self.at].clone();
        self.at += 1;
        t
    }

    /// Whether the next token is the sign or the name `s`, which it takes.
    fn takes(&mut self, s: &str) -> bool {
        let is = matches!(self.t.get(self.at), Some(Token::Sign(t) | Token::Name(t)) if *t == s);
        self.at += usize::from(is);
        is
    }

    fn expect(&mut self, s: &str) {
        if !self.takes(s) {
            self.fail(format!("no `{s}`"));
        }
    }

    fn name(&mut self) -> &'a str {
        match self.next() {
            Token::Name(n) => n,
            t => self.fail(t),
        }
    }

    /// Skips to the token after the block that starts at the next `{`.
    fn skip_block(&mut self) {
        while !self.takes("{") {
            self.at += 1;
        }
        let mut deep = 1;
        while deep > 0 {
            match self.next() {
                Token::Sign("{") => deep += 1,
                Token::Sign("}") => deep -= 1,
                _ => {}
            }
        }
    }

    /// Finds the functions and the global variables.
    fn outline(&mut self) {
        while self.at < self.t.len() {
            if self.takes("fn") {
                let name = self.name();
                let f = Function {
                    at: self.at,
                    id: self.id(),
                    used: false,
                };
                self.functions.insert(name, f);
                self.skip_block();
            } else if self.takes("var") {
                let start = self.at;
                while !self.takes(":") {
                    self.at += 1;
                }
                let Token::Name(name) = self.t[self.at - 2] else {
                    self.fail("a variable without a name")
                };
                self.declared.insert(name, start);
                while !self.takes(";") {
                    self.at += 1;
                }
            } else {
                self.at += 1;
            }
        }
    }

    /// The invocations of a workgroup.
    fn group(&mut self) -> u32 {
        let at = (self.t.iter()).position(|t| *t == Token::Name("workgroup_size"));
        self.at = at.expect("a workgroup has a size") + 2;
        self.whole()
    }

    /// The number that comes next, which has no sign.
    fn whole(&mut self) -> u32 {
        match self.next() {
            Token::Number(n) => n.parse().unwrap_or_else(|_| self.fail(n)),
            t => self.fail(t),
        }
    }

    fn ty(&mut self) -> Ty {
        let name = self.name();
        let vec = |n| move |i| Ty::Vec(i, n);
        let of: Box<dyn Fn(Item) -> Ty> = match name {
            "bool" => return Ty::Bool,
            "i32" => return Ty::I32,
            "u32" => return Ty::U32,
            "f32" => return Ty::F32,
            // Only its functions below differ from a u32.
            "atomic" => {
                self.expect("<");
                let ty = self.ty();
                self.expect(">");
                return ty;
            }
            "vec2" => Box::new(vec(2)),
            "vec3" => Box::new(vec(3)),
            "vec4" => Box::new(vec(4)),
            "mat4x4" => Box::new(|_| Ty::Mat),
            "array" => {
                self.expect("<");
                let item = Item::of(self.ty());
                let n = if self.takes(",") { self.whole() } else { 0 };
                self.expect(">");
                return Ty::Array(item, n);
            }
            _ => self.fail(name),
        };
        self.expect("<");
        let item = Item::of(self.ty());
        self.expect(">");
        of(item)
    }

    // Types, constants and variables.

    fn global(&mut self, op: u32, words: &[u32]) -> u32 {
        let id = self.id();
        put(&mut self.globals, op, &[&[id], words].concat());
        id
    }

    fn mark(&mut self, id: u32, words: &[u32]) {
        put(&mut self.marks, op::DECORATE, &[&[id], words].concat());
    }

    fn type_id(&mut self, ty: Ty) -> u32 {
        if let Some(&id) = self.types.get(&ty) {
            return id;
        }
        let id = match ty {
            Ty::Void => self.global(op::TYPE_VOID, &[]),
            Ty::Bool => self.global(op::TYPE_BOOL, &[]),
            Ty::I32 => self.global(op::TYPE_INT, &[32, 1]),
            Ty::U32 => self.global(op::TYPE_INT, &[32, 0]),
            Ty::F32 => self.global(op::TYPE_FLOAT, &[32]),
            Ty::Vec(i, n) => {
                let i = self.type_id(i.ty());
                self.global(op::TYPE_VECTOR, &[i, n])
            }
            Ty::Mat => {
                let v = self.type_id(ty.element());
                self.global(op::TYPE_MATRIX, &[v, 4])
            }
            Ty::Array(i, n) => {
                let (i, n) = (self.type_id(i.ty()), self.constant(Ty::U32, n));
                self.global(op::TYPE_ARRAY, &[i, n])
            }
        };
        self.types.insert(ty, id);
        id
    }

    /// A struct whose one member is the array `ty`, laid out for a buffer.
    fn block(&mut self, ty: Ty) -> u32 {
        if let Some(&id) = self.laid.get(&ty) {
            return id;
        }
        let Ty::Array(item, n) = ty else {
            self.fail("a buffer without an array")
        };
        let of = self.type_id(item.ty());
        let array = match n {
            0 => self.global(op::TYPE_RUNTIME_ARRAY, &[of]),
            _ => {
                let n = self.constant(Ty::U32, n);
                self.global(op::TYPE_ARRAY, &[of, n])
            }
        };
        self.mark(array, &[ARRAY_STRIDE, item.bytes()]);
        let id = self.global(op::TYPE_STRUCT, &[array]);
        self.mark(id, &[BLOCK]);
        put(&mut self.marks, op::MEMBER_DECORATE, &[id, 0, OFFSET, 0]);
        self.laid.insert(ty, id);
        id
    }

    fn pointer(&mut self, class: u32, to: u32) -> u32 {
        if let Some(&id) = self.pointers.get(&(class, to)) {
            return id;
        }
        let id = self.global(op::TYPE_POINTER, &[class, to]);
        self.pointers.insert((class, to), id);
        id
    }

    fn constant(&mut self, ty: Ty, bits: u32) -> u32 {
        if let Some(&id) = self.constants.get(&(ty, bits)) {
            return id;
        }
        let t = self.type_id(ty);
        let id = self.id();
        match (ty, bits) {
            (Ty::Bool, 0) => put(&mut self.globals, op::CONSTANT_FALSE, &[t, id]),
            (Ty::Bool, _) => put(&mut self.globals, op::CONSTANT_TRUE, &[t, id]),
            (Ty::I32 | Ty::U32 | Ty::F32, _) => {
                put(&mut self.globals, op::CONSTANT, &[t, id, bits]);
            }
            _ => put(&mut self.globals, op::CONSTANT_NULL, &[t, id]),
        }
        self.constants.insert((ty, bits), id);
        id
    }

    fn value(&mut self, ty: Ty, bits: u32) -> Value {
        let id = self.constant(ty, bits);
        Value { id, ty }
    }

    /// The global variable `name`, which its first use declares.
    fn reach(&mut self, name: &'a str) -> Option<Place> {
        if let Some(&p) = self.reached.get(name) {
            return Some(p);
        }
        let back = std::mem::replace(&mut self.at, *self.declared.get(name)?);
        self.expect("<");
        let class = match self.name() {
            "storage" => ADDRESSED,
            "uniform" => UNIFORM,
            "workgroup" => WORKGROUP,
            c => self.fail(c),
        };
        while !self.takes(":") {
            self.at += 1;
        }
        let ty = self.ty();
        self.at = back;
        let at = match class {
            WORKGROUP => self.type_id(ty),
            _ => self.block(ty),
        };
        let t = self.pointer(class, at);
        let ptr = match class {
            ADDRESSED if self.split.is_some() => {
                self.address = t;
                0
            }
            ADDRESSED => {
                // The push constant is a struct of the pointer.
                let block = self.global(op::TYPE_STRUCT, &[t]);
                self.mark(block, &[BLOCK]);
                put(&mut self.marks, op::MEMBER_DECORATE, &[block, 0, OFFSET, 0]);
                self.address = t;
                let t = self.pointer(PUSH, block);
                self.variable(t, PUSH)
            }
            _ => self.variable(t, class),
        };
        if class == UNIFORM {
            self.mark(ptr, &[SET, 0]);
            self.mark(ptr, &[BINDING, u32::from(name == BLOCK_TABLE)]);
        }
        let place = Place {
            ptr,
            ty,
            class,
            block: class != WORKGROUP,
        };
        self.reached.insert(name, place);
        Some(place)
    }

    fn variable(&mut self, t: u32, class: u32) -> u32 {
        let ptr = self.id();
        put(&mut self.globals, op::VARIABLE, &[t, ptr, class]);
        self.interface.push(ptr);
        ptr
    }

    // Code.

    fn emit(&mut self, op: u32, words: &[u32]) {
        if !self.ended {
            put(&mut self.body, op, words);
        }
    }

    /// An instruction with a result of type `ty`.
    fn result(&mut self, op: u32, ty: Ty, words: &[u32]) -> Value {
        let (t, id) = (self.type_id(ty), self.id());
        self.emit(op, &[&[t, id], words].concat());
        Value { id, ty }
    }

    /// Ends the block with a branch to `to`, unless it has ended.
    fn branch(&mut self, to: u32) {
        self.emit(op::BRANCH, &[to]);
        self.ended = true;
    }

    fn label(&mut self, id: u32) {
        self.ended = false;
        self.emit(op::LABEL, &[id]);
    }

    fn load(&mut self, e: Expr) -> Value {
        match e {
            Expr::Value(v) => v,
            Expr::Int(v) => self.value(Ty::I32, v as i32 as u32),
            Expr::Place(p) => {
                let words = [vec![p.ptr], aligned(p)].concat();
                self.result(op::LOAD, p.ty, &words)
            }
        }
    }

    /// `e` as a value of type `ty`, if it is a number without a type.
    fn typed(&mut self, e: Expr, ty: Ty) -> Value {
        match e {
            Expr::Int(v) if ty == Ty::F32 => self.value(ty, (v as f32).to_bits()),
            Expr::Int(v) if ty == Ty::U32 => self.value(ty, v as u32),
            _ => self.load(e),
        }
    }

    /// Two operands, of which a number takes the type of the other.
    fn pair(&mut self, a: Expr, b: Expr) -> (Value, Value) {
        match (a, b) {
            (Expr::Int(_), Expr::Int(_)) => (self.load(a), self.load(b)),
            (Expr::Int(_), _) => {
                let b = self.load(b);
                (self.typed(a, b.ty.scalar()), b)
            }
            _ => {
                let a = self.load(a);
                (a, self.typed(b, a.ty.scalar()))
            }
        }
    }

    fn function(&mut self, name: &'a str, main: bool) {
        let f = self.functions[name];
        self.at = f.at;
        self.names.clear();
        (self.vars, self.body) = (Vec::new(), Vec::new());
        self.ended = false;
        self.expect("(");
        let mut params = Vec::new();
        while !self.takes(")") {
            let mut built_in = "";
            if self.takes("@") {
                self.expect("builtin");
                self.expect("(");
                built_in = self.name();
                self.expect(")");
            }
            let name = self.name();
            self.expect(":");
            let ty = self.ty();
            self.takes(",");
            if main {
                let number = match built_in {
                    "num_workgroups" => 24,
                    "workgroup_id" => 26,
                    "local_invocation_index" => 29,
                    b => self.fail(b),
                };
                let t = self.type_id(ty);
                let t = self.pointer(INPUT, t);
                let ptr = self.variable(t, INPUT);
                self.mark(ptr, &[BUILT_IN, number]);
                let v = self.result(op::LOAD, ty, &[ptr]);
                self.names.push((name, Expr::Value(v)));
            } else {
                let v = Value { id: self.id(), ty };
                params.push(v);
                self.names.push((name, Expr::Value(v)));
            }
        }
        self.returns = match self.takes("->") {
            true => self.ty(),
            false => Ty::Void,
        };
        self.expect("{");
        self.statements();
        match self.returns {
            Ty::Void => self.emit(op::RETURN, &[]),
            _ => self.emit(op::UNREACHABLE, &[]),
        }
        let returns = self.type_id(self.returns);
        let mut signature = vec![returns];
        signature.extend(params.iter().map(|p| self.type_id(p.ty)));
        let signature = match self.signatures.get(&signature) {
            Some(&id) => id,
            None => {
                let id = self.global(op::TYPE_FUNCTION, &signature);
                self.signatures.insert(signature, id);
                id
            }
        };
        put(&mut self.code, op::FUNCTION, &[returns, f.id, 0, signature]);
        for p in params {
            let t = self.type_id(p.ty);
            put(&mut self.code, op::FUNCTION_PARAMETER, &[t, p.id]);
        }
        let label = self.id();
        put(&mut self.code, op::LABEL, &[label]);
        self.code.append(&mut self.vars);
        self.code.append(&mut self.body);
        put(&mut self.code, op::FUNCTION_END, &[]);
    }

    /// The statements up to the `}` that ends their block.
    fn statements(&mut self) {
        let scope = self.names.len();
        while !self.takes("}") {
            self.statement();
        }
        self.names.truncate(scope);
    }

    fn statement(&mut self) {
        if self.takes("if") {
            return self.if_();
        }
        if self.takes("for") {
            return self.for_();
        }
        if self.takes("return") {
            if self.takes(";") {
                self.emit(op::RETURN, &[]);
            } else {
                let e = self.expr(0);
                let v = self.typed(e, self.returns);
                self.expect(";");
                self.emit(op::RETURN_VALUE, &[v.id]);
            }
            self.ended = true;
            return;
        }
        for (k, word) in ["break", "continue"].into_iter().enumerate() {
            if self.takes(word) {
                let to = self.loops.last().expect("a loop around it")[k];
                self.branch(to);
                return self.expect(";");
            }
        }
        self.simple();
        self.expect(";");
    }

    /// A declaration, an assignment or a call.
    fn simple(&mut self) {
        if self.takes("let") {
            let name = self.name();
            self.expect("=");
            let e = self.expr(0);
            let v = self.load(e);
            self.names.push((name, Expr::Value(v)));
            return;
        }
        if self.takes("var") {
            let name = self.name();
            self.expect("=");
            let e = self.expr(0);
            let v = self.load(e);
            let t = self.type_id(v.ty);
            let t = self.pointer(FUNCTION, t);
            let ptr = self.id();
            put(&mut self.vars, op::VARIABLE, &[t, ptr, FUNCTION]);
            self.emit(op::STORE, &[ptr, v.id]);
            let place = Place {
                ptr,
                ty: v.ty,
                class: FUNCTION,
                block: false,
            };
            self.names.push((name, Expr::Place(place)));
            return;
        }
        let to = self.postfix();
        let Expr::Place(p) = to else {
            // A call, such as one of a barrier.
            return;
        };
        let v = if self.takes("=") {
            let e = self.expr(0);
            self.typed(e, p.ty)
        } else if self.takes("++") {
            self.binary("+", to, Expr::Int(1))
        } else {
            let Token::Sign(s) = self.next() else {
                self.fail("no assignment")
            };
            let e = self.expr(0);
            let s = s.strip_suffix('=').unwrap_or_else(|| self.fail(s));
            self.binary(s, to, e)
        };
        self.emit(op::STORE, &[vec![p.ptr, v.id], aligned(p)].concat());
    }

    fn if_(&mut self) {
        self.expect("(");
        let e = self.expr(0);
        let test = self.load(e);
        self.expect(")");
        self.expect("{");
        let [yes, no, after] = [self.id(), self.id(), self.id()];
        self.emit(op::SELECTION_MERGE, &[after, 0]);
        self.emit(op::BRANCH_CONDITIONAL, &[test.id, yes, no]);
        let unreachable = self.ended;
        self.label(yes);
        self.ended = unreachable;
        self.statements();
        self.branch(after);
        self.label(no);
        self.ended = unreachable;
        if self.takes("else") {
            self.expect("{");
            self.statements();
        }
        self.branch(after);
        self.label(after);
        self.ended = unreachable;
    }

    fn for_(&mut self) {
        let scope = self.names.len();
        self.expect("(");
        self.simple();
        self.expect(";");
        let [head, test, body, next, after] = [(); 5].map(|()| self.id());
        self.branch(head);
        self.label(head);
        self.emit(op::LOOP_MERGE, &[after, next, 0]);
        self.branch(test);
        self.label(test);
        let e = self.expr(0);
        let go = self.load(e);
        self.expect(";");
        self.emit(op::BRANCH_CONDITIONAL, &[go.id, body, after]);
        // What runs between two iterations stands before the body.
        let update = self.at;
        while !self.takes("{") {
            self.at += 1;
        }
        self.label(body);
        self.loops.push([after, next]);
        self.statements();
        self.loops.pop();
        self.branch(next);
        let end = std::mem::replace(&mut self.at, update);
        self.label(next);
        self.simple();
        self.expect(")");
        self.at = end;
        self.branch(head);
        self.label(after);
        self.names.truncate(scope);
    }

    /// An expression of operators that bind tighter than `least`. A browser takes a
    /// shift only of operands without operators outside parentheses, and `&`, `|` and
    /// `^` only with themselves, so anything else fails here too.
    fn expr(&mut self, least: u8) -> Expr {
        let mut a = self.unary();
        let mut last = "";
        loop {
            let next = match self.t.get(self.at) {
                Some(&Token::Sign(s)) => operator(s).map(|o| (s, o.1)),
                _ => None,
            };
            let bits = |s| matches!(s, "&" | "|" | "^");
            let shift = |s| matches!(s, "<<" | ">>");
            let mixed = match next {
                Some((s, _)) if bits(last) || bits(s) => s != last && !last.is_empty(),
                Some((s, binds)) if shift(last) || shift(s) => !last.is_empty() && binds > 7,
                _ => false,
            };
            if mixed || bits(last) && least > 0 {
                self.fail("operators that need parentheses");
            }
            let Some((s, binds)) = next.filter(|o| o.1 > least) else {
                return a;
            };
            last = s;
            self.at += 1;
            let b = match bits(s) || shift(s) {
                true => self.unary(),
                false => self.expr(binds),
            };
            a = match (a, b, s) {
                (Expr::Int(x), Expr::Int(y), "+") => Expr::Int(x + y),
                (Expr::Int(x), Expr::Int(y), "-") => Expr::Int(x - y),
                (Expr::Int(x), Expr::Int(y), "*") => Expr::Int(x * y),
                (Expr::Int(x), Expr::Int(y), "/") => Expr::Int(x / y),
                (Expr::Int(x), Expr::Int(y), "%") => Expr::Int(x % y),
                _ => Expr::Value(self.binary(s, a, b)),
            };
        }
    }

    fn binary(&mut self, s: &str, a: Expr, b: Expr) -> Value {
        let (ops, binds) = operator(s).unwrap_or_else(|| self.fail(s));
        let (a, b) = self.pair(a, b);
        match (a.ty, b.ty, s) {
            (Ty::Mat, Ty::Mat, "*") => {
                return self.result(op::MATRIX_TIMES_MATRIX, Ty::Mat, &[a.id, b.id]);
            }
            (Ty::Mat, Ty::Mat, "+") => {
                let mut columns = [0; 4];
                for (k, c) in columns.iter_mut().enumerate() {
                    let ty = Ty::Mat.element();
                    let [x, y] = [a, b]
                        .map(|m| self.result(op::COMPOSITE_EXTRACT, ty, &[m.id, k as u32]).id);
                    *c = self.result(op::F_ADD, ty, &[x, y]).id;
                }
                return self.result(op::COMPOSITE_CONSTRUCT, Ty::Mat, &columns);
            }
            (Ty::F32, Ty::Vec(..), "*") => {
                return self.result(op::VECTOR_TIMES_SCALAR, b.ty, &[b.id, a.id]);
            }
            (Ty::Vec(..), Ty::F32, "*") => {
                return self.result(op::VECTOR_TIMES_SCALAR, a.ty, &[a.id, b.id]);
            }
            _ => {}
        }
        let shift = matches!(s, "<<" | ">>");
        if a.ty != b.ty && !shift {
            self.fail((a.ty, s, b.ty));
        }
        let kind = match a.ty.scalar() {
            Ty::I32 => 0,
            Ty::U32 => 1,
            Ty::F32 => 2,
            Ty::Bool => 3,
            t => self.fail(t),
        };
        if ops[kind] == 0 {
            self.fail((a.ty, s));
        }
        let ty = if (6..=7).contains(&binds) {
            Ty::Bool
        } else {
            a.ty
        };
        let v = self.result(ops[kind], ty, &[a.id, b.id]);
        // A sum and a product of numbers round on their own, as in the
        // interpreter. Those of vectors are the matrix product, where a
        // card may round once for both.
        if ty == Ty::F32 && !self.ended {
            self.mark(v.id, &[NO_CONTRACTION]);
        }
        v
    }

    fn unary(&mut self) -> Expr {
        for s in ["-", "~", "!"] {
            if self.takes(s) {
                let e = self.unary();
                if let (Expr::Int(v), "-") = (e, s) {
                    return Expr::Int(-v);
                }
                let v = self.load(e);
                let op = match (s, v.ty.scalar()) {
                    ("-", Ty::F32) => op::F_NEGATE,
                    ("-", Ty::I32) => op::S_NEGATE,
                    ("~", Ty::I32 | Ty::U32) => op::NOT,
                    ("!", Ty::Bool) => op::LOGICAL_NOT,
                    t => self.fail(t),
                };
                return Expr::Value(self.result(op, v.ty, &[v.id]));
            }
        }
        self.postfix()
    }

    /// A number, a name, a call or an expression in parentheses, with the
    /// elements that are taken from it.
    fn postfix(&mut self) -> Expr {
        let mut e = if self.takes("(") {
            let e = self.expr(0);
            self.expect(")");
            e
        } else {
            match self.next() {
                Token::Number(n) => self.number(n),
                Token::Name("true") => Expr::Value(self.value(Ty::Bool, 1)),
                Token::Name("false") => Expr::Value(self.value(Ty::Bool, 0)),
                Token::Name(n) => match self.names.iter().rev().find(|(m, _)| *m == n) {
                    Some(&(_, e)) => e,
                    None => match self.reach(n) {
                        Some(p) => Expr::Place(p),
                        None => self.call(n),
                    },
                },
                t => self.fail(t),
            }
        };
        loop {
            if self.takes(".") {
                let k = match self.name() {
                    "x" => 0,
                    "y" => 1,
                    "z" => 2,
                    "w" => 3,
                    n => self.fail(n),
                };
                let v = self.load(e);
                let ty = v.ty.element();
                e = Expr::Value(self.result(op::COMPOSITE_EXTRACT, ty, &[v.id, k]));
            } else if self.takes("[") {
                let i = self.expr(0);
                self.expect("]");
                e = self.element(e, i);
            } else {
                return e;
            }
        }
    }

    /// The address of the block of the memory that has element `i` of `bytes`
    /// bytes, and which of its elements that is.
    fn block_of(&mut self, i: Value, bytes: u32, split: u32) -> (u32, Value) {
        let i = match i.ty {
            Ty::U32 => i,
            _ => self.result(op::BITCAST, Ty::U32, &[i.id]),
        };
        let each = split / bytes;
        let shift = self.constant(Ty::U32, each.trailing_zeros());
        let mask = self.constant(Ty::U32, each - 1);
        let block = self.result(op::SHIFT_RIGHT, Ty::U32, &[i.id, shift]);
        let within = self.result(op::AND, Ty::U32, &[i.id, mask]);
        let table = self.reach(BLOCK_TABLE).expect("it is declared");
        let row = self.element(Expr::Place(table), Expr::Value(block));
        let row = self.load(row).id;
        let halves = Ty::Vec(Item::U32, 2);
        let halves = self.result(op::VECTOR_SHUFFLE, halves, &[row, row, 0, 1]);
        let address = self.id();
        self.emit(op::BITCAST, &[self.address, address, halves.id]);
        (address, within)
    }

    fn element(&mut self, e: Expr, i: Expr) -> Expr {
        match (e, i) {
            (Expr::Place(p), _) => {
                let mut i = self.load(i);
                let ty = p.ty.element();
                let t = self.type_id(ty);
                let t = self.pointer(p.class, t);
                let mut from = p.ptr;
                let first = self.constant(Ty::U32, 0);
                let memory = p.block && p.class == ADDRESSED;
                if memory && let Some(split) = self.split {
                    (from, i) = self.block_of(i, Item::of(ty).bytes(), split);
                } else if memory {
                    let at = self.pointer(PUSH, self.address);
                    let [member, address] = [self.id(), self.id()];
                    self.emit(op::ACCESS_CHAIN, &[at, member, from, first]);
                    self.emit(op::LOAD, &[self.address, address, member]);
                    from = address;
                }
                let ptr = self.id();
                match p.block {
                    true => self.emit(op::ACCESS_CHAIN, &[t, ptr, from, first, i.id]),
                    false => self.emit(op::ACCESS_CHAIN, &[t, ptr, from, i.id]),
                }
                Expr::Place(Place {
                    ptr,
                    ty,
                    class: p.class,
                    block: false,
                })
            }
            (Expr::Value(v), Expr::Int(k)) => {
                let ty = v.ty.element();
                Expr::Value(self.result(op::COMPOSITE_EXTRACT, ty, &[v.id, k as u32]))
            }
            (Expr::Value(v), i) => {
                let i = self.load(i);
                let ty = v.ty.element();
                Expr::Value(self.result(op::VECTOR_EXTRACT_DYNAMIC, ty, &[v.id, i.id]))
            }
            (Expr::Int(_), _) => self.fail("a number has no elements"),
        }
    }

    fn number(&mut self, n: &str) -> Expr {
        let hex = n.strip_prefix("0x").filter(|h| !h.contains('p'));
        if let Some(h) = hex {
            let (h, unsigned) = h.strip_suffix('u').map_or((h, false), |h| (h, true));
            let v = i64::from_str_radix(h, 16).unwrap_or_else(|_| self.fail(n));
            return match unsigned {
                true => Expr::Value(self.value(Ty::U32, v as u32)),
                false => Expr::Int(v),
            };
        }
        if let Some(u) = n.strip_suffix('u') {
            let v = u.parse().unwrap_or_else(|_| self.fail(n));
            return Expr::Value(self.value(Ty::U32, v));
        }
        match n.strip_suffix('f') {
            Some(f) => Expr::Value(self.value(Ty::F32, float(f).to_bits())),
            None => Expr::Int(n.parse().unwrap_or_else(|_| self.fail(n))),
        }
    }

    /// The arguments of a call.
    fn args(&mut self) -> Vec<Expr> {
        self.expect("(");
        let mut all = Vec::new();
        while !self.takes(")") {
            all.push(self.expr(0));
            self.takes(",");
        }
        all
    }

    fn call(&mut self, name: &'a str) -> Expr {
        if let Some(f) = self.functions.get_mut(name) {
            f.used = true;
            let f = *f;
            // The types of its parameters and of its result.
            let back = std::mem::replace(&mut self.at, f.at + 1);
            let mut params = Vec::new();
            while !self.takes(")") {
                self.name();
                self.expect(":");
                params.push(self.ty());
                self.takes(",");
            }
            let returns = match self.takes("->") {
                true => self.ty(),
                false => Ty::Void,
            };
            self.at = back;
            let args = self.args();
            assert_eq!(args.len(), params.len(), "the arguments of `{name}`");
            let mut words = vec![f.id];
            for (a, ty) in args.into_iter().zip(params) {
                let v = self.typed(a, ty);
                assert_eq!(v.ty, ty, "an argument of `{name}`");
                words.push(v.id);
            }
            return Expr::Value(self.result(op::FUNCTION_CALL, returns, &words));
        }
        match name {
            "workgroupBarrier" | "storageBarrier" => {
                self.args();
                // The workgroup waits, and sees what its invocations have
                // stored in the memory of the group or in a buffer.
                let memory = if name == "workgroupBarrier" {
                    0x108
                } else {
                    self.shares = true;
                    0x48
                };
                let [group, memory] = [2, memory].map(|v| self.constant(Ty::U32, v));
                self.emit(op::CONTROL_BARRIER, &[group, group, memory]);
                return Expr::Value(Value {
                    id: 0,
                    ty: Ty::Void,
                });
            }
            "bitcast" => {
                self.expect("<");
                let to = self.ty();
                self.expect(">");
                let e = self.args()[0];
                let v = self.load(e);
                return Expr::Value(match v.ty == to {
                    true => v,
                    false => self.result(op::BITCAST, to, &[v.id]),
                });
            }
            "i32" | "u32" | "f32" | "bool" => {
                self.at -= 1;
                let to = self.ty();
                let e = self.args()[0];
                return Expr::Value(self.convert(e, to));
            }
            "vec2" | "vec3" | "vec4" | "mat4x4" | "array" => {
                self.at -= 1;
                let to = self.ty();
                let args = self.args();
                if args.is_empty() {
                    return Expr::Value(self.value(to, 0));
                }
                let of = to.element();
                let mut parts: Vec<_> = args.into_iter().map(|a| self.typed(a, of).id).collect();
                if let (Ty::Vec(_, n), [one]) = (to, &parts[..]) {
                    parts = vec![*one; n as usize];
                }
                return Expr::Value(self.result(op::COMPOSITE_CONSTRUCT, to, &parts));
            }
            _ => {}
        }
        if let Some(what) = name.strip_prefix("atomic") {
            self.expect("(");
            self.expect("&");
            let Expr::Place(p) = self.postfix() else {
                self.fail(name)
            };
            let value = self.takes(",").then(|| self.expr(0));
            self.expect(")");
            // For the device, in no order with other memory.
            let [device, relaxed] = [1, 0].map(|v| self.constant(Ty::U32, v));
            let mut words = vec![p.ptr, device, relaxed];
            words.extend(value.map(|v| self.typed(v, Ty::U32).id));
            let op = match what {
                "Load" => op::ATOMIC_LOAD,
                "And" => op::ATOMIC_AND,
                "Or" => op::ATOMIC_OR,
                "Store" => {
                    self.emit(op::ATOMIC_STORE, &words);
                    return Expr::Value(Value {
                        id: 0,
                        ty: Ty::Void,
                    });
                }
                _ => self.fail(name),
            };
            return Expr::Value(self.result(op, Ty::U32, &words));
        }
        let args = self.args();
        let v = match name {
            "select" => {
                let test = self.load(args[2]);
                let (no, yes) = self.pair(args[0], args[1]);
                self.result(op::SELECT, no.ty, &[test.id, yes.id, no.id])
            }
            "transpose" => {
                let v = self.load(args[0]);
                self.result(op::TRANSPOSE, v.ty, &[v.id])
            }
            _ => {
                let numbers = glsl(name).unwrap_or_else(|| self.fail(name));
                let typed = args.iter().find(|a| !matches!(a, Expr::Int(_)));
                let first = self.load(*typed.unwrap_or(&args[0]));
                let number = match first.ty.scalar() {
                    Ty::F32 => numbers[0],
                    Ty::I32 => numbers[1],
                    _ => numbers[2],
                };
                if number == 0 {
                    self.fail((name, first.ty));
                }
                let mut words = vec![self.glsl, number];
                for a in args {
                    words.push(self.typed(a, first.ty).id);
                }
                self.result(op::EXT_INST, first.ty, &words)
            }
        };
        Expr::Value(v)
    }

    fn convert(&mut self, e: Expr, to: Ty) -> Value {
        if let (Expr::Int(_), Ty::I32 | Ty::U32 | Ty::F32) = (e, to) {
            return self.typed(e, to);
        }
        let v = self.load(e);
        let op = match (v.ty, to) {
            (a, b) if a == b => return v,
            (Ty::Bool, _) => {
                let one = if to == Ty::F32 { 1f32.to_bits() } else { 1 };
                let [one, zero] = [one, 0].map(|bits| self.constant(to, bits));
                return self.result(op::SELECT, to, &[v.id, one, zero]);
            }
            (_, Ty::Bool) => {
                let zero = self.value(v.ty, 0);
                return self.binary("!=", Expr::Value(v), Expr::Value(zero));
            }
            (Ty::F32, Ty::I32) => op::CONVERT_F_TO_S,
            (Ty::F32, Ty::U32) => op::CONVERT_F_TO_U,
            (Ty::I32, Ty::F32) => op::CONVERT_S_TO_F,
            (Ty::U32, Ty::F32) => op::CONVERT_U_TO_F,
            _ => op::BITCAST,
        };
        self.result(op, to, &[v.id])
    }
}
