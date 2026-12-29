//! The code of matrix products. A block of C, a few rows of up to 32 columns,
//! stays in vector registers while the products of all `k` are added to it.
//! Each row of B is loaded once per block and multiplied with one element of
//! A per row of C.

use crate::asm::*;
use crate::loops::DATA;
use frugl_ir::DType;
use frugl_sched::{Gemm, KernelProgram, Matrix};

const T0: R = 2;
const T1: R = 3;
/// The places in B and C of the block at hand.
const B: R = 5;
const C: R = 6;
/// Counters: of `k`, of the blocks of rows, of the blocks of columns and of
/// the batch.
const KS: R = 7;
const ROWS: R = 8;
const COLS: R = 9;
const BATCH: R = 4;
/// The matrices of the batch at hand and the next index of a pick.
const A0: R = 10;
const B0: R = 11;
const C0: R = 12;
const PICK: R = 15;
/// Strides that are too large for an immediate or that a vector needs.
const B_STEP: R = 14;
const B_STRIDE: R = 13;
const C_STRIDE: R = 17;
/// The matrix B of the batch at hand, picked or packed.
const B1: R = 16;
/// The first of the places in A.
const A: R = 18;
const PLACES: usize = 13;
const ALPHA: R = 30;
const BETA: R = 31;
/// Where a packed B is.
const PACKED: i32 = DATA + 0x1_0000;
const ROOM: usize = 0xF_0000 - 0x1_0000;

/// A matrix in memory: its address and the bytes between two rows, two
/// columns and two batches.
#[derive(Copy, Clone)]
struct Mat {
    at: i64,
    row: i64,
    col: i64,
    batch: i64,
}

impl Mat {
    fn turned(self) -> Mat {
        Mat {
            row: self.col,
            col: self.row,
            ..self
        }
    }
}

#[derive(Copy, Clone)]
struct Plan {
    m: usize,
    n: usize,
    k: usize,
    a: Mat,
    b: Mat,
    c: Mat,
    /// Whether the product is that of the transposed matrices, so the table
    /// of a pick is A.
    turned: bool,
    pack: bool,
}

/// The registers in a group for `vl` elements and the rows that fit beside
/// one group for B.
fn shape(vl: usize) -> (usize, usize) {
    match vl {
        0..=4 => (1, 13),
        5..=8 => (2, 13),
        9..=16 => (4, 7),
        _ => (8, 3),
    }
}

impl Plan {
    /// The widths of the blocks of columns: how many of 32 and the last one.
    fn cols(&self) -> [(usize, usize); 2] {
        [(self.n / 32, 32), (1, self.n % 32)]
    }

    /// About how many instructions it takes.
    fn cost(&self, g: &Gemm) -> f64 {
        let mem = |vl: usize, stride: i64| 1.0 + vl as f64 / if stride == 4 { 32.0 } else { 8.0 };
        let (m, k) = (self.m as f64, self.k as f64);
        let mut sum = 0.0;
        for (times, vl) in self.cols() {
            if vl == 0 {
                continue;
            }
            let blocks = self.m.div_ceil(shape(vl).1) as f64;
            let row = mem(vl, if self.pack { 4 } else { self.b.col }) + 1.0;
            let mut one = blocks * (k * row + 10.0) + m * (2.0 * k + mem(vl, self.c.col) + 1.0);
            if self.pack {
                let once = self.b.batch == 0 && (g.pick.is_none() || self.turned);
                let share = if once { g.batch as f64 } else { 1.0 };
                one += k * (mem(vl, self.b.col) + mem(vl, 4) + 2.5) / share;
            }
            sum += times as f64 * one;
        }
        sum
    }
}

pub fn gemm(p: &KernelProgram, addr: &[u64], g: &Gemm, asm: &mut Asm) -> Result<(), String> {
    if g.factors.is_some() || [&g.a, &g.b, &g.c].iter().any(|x| x.dtype != DType::F32) {
        return Err("no code for a GEMM of other numbers than f32".into());
    }
    if g.k == 0 || g.m * g.n * g.batch == 0 {
        return Err("no code for an empty GEMM".into());
    }
    let mat = |x: &Matrix, turned: bool| {
        let (ld, one) = (x.ld as i64 * 4, 4);
        let (row, col) = if turned { (one, ld) } else { (ld, one) };
        let at = addr[x.buf.index()] as i64 + x.offset as i64 * 4;
        Mat {
            at,
            row,
            col,
            batch: x.batch_stride as i64 * 4,
        }
    };
    let (a, b, c) = (mat(&g.a, g.ta), mat(&g.b, g.tb), mat(&g.c, false));
    let plain = Plan {
        m: g.m,
        n: g.n,
        k: g.k,
        a,
        b,
        c,
        turned: false,
        pack: false,
    };
    let turned = Plan {
        m: g.n,
        n: g.m,
        a: b.turned(),
        b: a.turned(),
        c: c.turned(),
        turned: true,
        ..plain
    };
    let plans = [plain, turned]
        .into_iter()
        .flat_map(|x| [x, Plan { pack: true, ..x }]);
    let plan = plans
        .filter(|x| !x.pack || x.n * x.k * 4 <= ROOM)
        .min_by(|x, y| x.cost(g).total_cmp(&y.cost(g)))
        .unwrap();
    batches(p, addr, g, &plan, asm);
    Ok(())
}

fn batches(p: &KernelProgram, addr: &[u64], g: &Gemm, x: &Plan, asm: &mut Asm) {
    let table = if x.turned { A0 } else { B0 };
    asm.li(A0, x.a.at as i32);
    asm.li(B0, x.b.at as i32);
    asm.li(C0, x.c.at as i32);
    if x.b.col != 4 {
        asm.li(B_STRIDE, x.b.col as i32);
    }
    if x.c.col != 4 {
        asm.li(C_STRIDE, x.c.col as i32);
    }
    if x.b.row >= 2048 {
        asm.li(B_STEP, x.b.row as i32);
    }
    for (r, v) in [(ALPHA, g.alpha), (BETA, g.beta)] {
        asm.li(T0, v.to_bits() as i32);
        asm.fmv_w_x(r, T0);
    }
    if let Some(i) = &g.pick {
        debug_assert_eq!(p.buffer(i.buf).dtype, DType::I32);
        asm.li(PICK, (addr[i.buf.index()] + i.offset as u64 * 4) as i32);
    }
    // The registers that hold A and B of the batch at hand.
    let (mut a_now, mut b_now) = (A0, B0);
    let same_b = x.b.batch == 0;
    if x.pack && same_b {
        pack(x, B0, asm);
    }
    if g.batch > 1 {
        asm.li(BATCH, g.batch as i32);
    }
    let top = asm.code.len();
    if g.batch > 1 {
        asm.vt = None;
    }
    if let Some(i) = &g.pick {
        let step = if x.turned { x.a.batch } else { x.b.batch };
        asm.lw(T0, PICK, 0);
        asm.add_imm(PICK, PICK, i.stride as i64 * 4, T1);
        asm.li(T1, i.bound as i32);
        asm.check(T0, T1);
        asm.li(T1, step as i32);
        asm.mul(T0, T0, T1);
        if x.turned {
            a_now = KS;
        } else {
            b_now = B1;
        }
        asm.add(if x.turned { a_now } else { b_now }, table, T0);
    }
    if x.pack && !same_b {
        pack(x, b_now, asm);
    }
    if x.pack {
        asm.li(B1, PACKED);
        b_now = B1;
    }
    // A picked A is read at the start of each block of columns.
    if a_now == KS {
        asm.mv(BLOCK_A, KS);
        a_now = BLOCK_A;
    }
    asm.mv(B, b_now);
    asm.mv(C, C0);
    for (times, vl) in x.cols() {
        if vl == 0 || times == 0 {
            continue;
        }
        if times > 1 {
            asm.li(COLS, times as i32);
            asm.vt = None;
        }
        let top = asm.code.len();
        columns(g, x, a_now, vl, asm);
        let b = if x.pack {
            (x.k * vl * 4) as i64
        } else {
            vl as i64 * x.b.col
        };
        asm.add_imm(B, B, b, T0);
        asm.add_imm(C, C, vl as i64 * x.c.col - x.m as i64 * x.c.row, T0);
        if times > 1 {
            asm.addi(COLS, COLS, -1);
            asm.loop_back(COLS, top);
        }
    }
    if g.batch > 1 {
        for (r, m) in [(A0, x.a), (B0, x.b), (C0, x.c)] {
            if g.pick.is_none() || r != table {
                asm.add_imm(r, r, m.batch, T0);
            }
        }
        asm.addi(BATCH, BATCH, -1);
        asm.loop_back(BATCH, top);
    }
}

/// Holds a picked A, since the counter of `k` is in use inside of a block.
const BLOCK_A: R = 31;

/// Copies B so that the rows of each block of columns lie one after another.
fn pack(x: &Plan, from: R, asm: &mut Asm) {
    asm.mv(C, from);
    asm.li(B, PACKED);
    for (times, vl) in x.cols() {
        if vl == 0 || times == 0 {
            continue;
        }
        asm.vset(Vtype::e32(vl, shape(vl).0), T0);
        if times > 1 {
            asm.li(COLS, times as i32);
        }
        let top = asm.code.len();
        let row = |asm: &mut Asm| {
            asm.vmem(false, 4, 8, C, (x.b.col != 4).then_some(B_STRIDE));
            asm.vmem(true, 4, 8, B, None);
            step(asm, C, x.b.row);
            asm.addi(B, B, vl as i32 * 4);
        };
        repeat(asm, KS, x.k / 4, |asm| (0..4).for_each(|_| row(asm)));
        (0..x.k % 4).for_each(|_| row(asm));
        asm.add_imm(C, C, vl as i64 * x.b.col - x.k as i64 * x.b.row, T0);
        if times > 1 {
            asm.addi(COLS, COLS, -1);
            asm.loop_back(COLS, top);
        }
    }
}

/// Moves a place in B on by the bytes of a row.
fn step(asm: &mut Asm, r: R, by: i64) {
    if by >= 2048 {
        asm.add(r, r, B_STEP);
    } else {
        asm.addi(r, r, by as i32);
    }
}

fn repeat(asm: &mut Asm, counter: R, n: usize, mut body: impl FnMut(&mut Asm)) {
    if n == 0 {
        return;
    }
    if n > 1 {
        asm.li(counter, n as i32);
    }
    let top = asm.code.len();
    body(asm);
    if n > 1 {
        asm.addi(counter, counter, -1);
        asm.loop_back(counter, top);
    }
}

/// All rows of `vl` columns of C.
fn columns(g: &Gemm, x: &Plan, a: R, vl: usize, asm: &mut Asm) {
    let (lmul, most) = shape(vl);
    asm.vset(Vtype::e32(vl, lmul), T0);
    let most = most.min(x.m);
    // How many steps of `k` the immediates of the loads of A reach, and the
    // rows that one place in A serves.
    let unroll = (16.min(3 * 1024 / x.a.col)).max(1);
    let span = unroll * x.a.col;
    let mut places: Vec<i64> = Vec::new();
    let mut place = Vec::new();
    for r in 0..most as i64 {
        let at = r * x.a.row;
        if places.last().is_none_or(|p| at - p + span > 4092) {
            places.push(at);
        }
        place.push((places.len() - 1, at - places.last().unwrap()));
    }
    assert!(places.len() <= PLACES);
    // The immediates start at -2048 if they do not fit above 0.
    let far = place.iter().map(|p| p.1).max().unwrap() + span > 2047;
    let bias = if far { 2048 } else { 0 };
    for (i, p) in places.iter().enumerate() {
        asm.add_imm(A + i as R, a, p + bias, T0);
    }
    let block = Block {
        g,
        x,
        vl,
        lmul,
        unroll: unroll as usize,
        places: places.len(),
        place,
        bias,
    };
    repeat(asm, ROWS, x.m / most, |asm| block.rows(most, asm));
    if !x.m.is_multiple_of(most) {
        block.rows(x.m % most, asm);
    }
}

struct Block<'a> {
    g: &'a Gemm,
    x: &'a Plan,
    vl: usize,
    lmul: usize,
    unroll: usize,
    places: usize,
    /// For each row its place in A and the distance from it.
    place: Vec<(usize, i64)>,
    bias: i64,
}

impl Block<'_> {
    /// `rows` rows of the block. It moves the places in A and C on.
    fn rows(&self, rows: usize, asm: &mut Asm) {
        let (x, lmul) = (self.x, self.lmul as R);
        let sum = |r: usize| (r as R + 1) * lmul;
        // Adds the products of one `k`, `ahead` steps from the places in A.
        let add = |asm: &mut Asm, ahead: usize, first: bool| {
            if x.pack {
                asm.vmem(false, 4, 0, B, None);
                asm.addi(B, B, self.vl as i32 * 4);
            } else {
                asm.vmem(false, 4, 0, B, (x.b.col != 4).then_some(B_STRIDE));
                step(asm, B, x.b.row);
            }
            for r in 0..rows {
                let (place, off) = self.place[r];
                let off = off + ahead as i64 * x.a.col - self.bias;
                asm.flw(r as R, A + place as R, off as i32);
                let op = if first { VFMUL } else { VFMACC };
                asm.v(op, sum(r), 0, V::S(r as R));
            }
        };
        add(asm, 0, true);
        let (times, rest) = ((x.k - 1) / self.unroll, (x.k - 1) % self.unroll);
        repeat(asm, KS, times, |asm| {
            (1..=self.unroll).for_each(|u| add(asm, u, false));
            for i in 0..self.places {
                asm.add_imm(A + i as R, A + i as R, self.unroll as i64 * x.a.col, T0);
            }
        });
        (1..=rest).for_each(|u| add(asm, u, false));
        let gone = (times * self.unroll) as i64 * x.a.col;
        for i in 0..self.places {
            asm.add_imm(A + i as R, A + i as R, rows as i64 * x.a.row - gone, T0);
        }
        let width = if x.pack { self.vl as i64 * 4 } else { x.b.row };
        asm.add_imm(B, B, -width * x.k as i64, T0);
        let stride = (x.c.col != 4).then_some(C_STRIDE);
        for r in 0..rows {
            if self.g.alpha != 1.0 {
                asm.v(VFMUL, sum(r), sum(r), V::S(ALPHA));
            }
            if self.g.beta != 0.0 {
                asm.vmem(false, 4, 0, C, stride);
                asm.v(VFMACC, sum(r), 0, V::S(BETA));
            }
            asm.vmem(true, 4, sum(r), C, stride);
            asm.add_imm(C, C, x.c.row, T0);
        }
    }
}
