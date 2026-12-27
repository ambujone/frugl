//! Training data in named columns, which `columns("file.safetensors")`
//! reads: one tensor for each column and one row for each example.

use crate::encoder::Values;
use crate::learned::same_file;
use crate::native::{RunGraph, with_graph};
use crate::safetensors::{SafeTensors, TensorInfo, bf16_to_f32, f16_to_f32};
use crate::{COptions, Device, Params, Trainer, Weights, dtypes, rows_of, set, store};
use frugl_autodiff::StepOptions;
use frugl_interp::{Env, Tensor, eval_graph, round_values};
use frugl_ir::{DType, Graph, NodeId, Op, Persistent, TensorType, contiguous_strides};
use std::path::Path;

impl Values {
    pub fn to_f64(&self) -> Vec<f64> {
        match self {
            Values::F32(v) => v.iter().map(|&x| x.into()).collect(),
            Values::I32(v) => v.iter().map(|&x| x.into()).collect(),
        }
    }

    /// The rows `rows` of a column with `width` values in each.
    fn pick(&self, rows: &[usize], width: usize) -> Values {
        fn pick<T: Copy>(v: &[T], rows: &[usize], width: usize) -> Vec<T> {
            (rows.iter())
                .flat_map(|r| &v[r * width..][..width])
                .copied()
                .collect()
        }
        match self {
            Values::F32(v) => Values::F32(pick(v, rows, width)),
            Values::I32(v) => Values::I32(pick(v, rows, width)),
        }
    }
}

/// The columns of a data file, in the order of the program's `batch`
/// clause.
#[derive(Clone, PartialEq, Debug)]
pub struct Columns {
    rows: usize,
    /// Each column and how many values one of its rows has.
    values: Vec<(Values, usize)>,
}

/// What a program reads as a column.
pub(crate) struct Column<'a> {
    name: &'a str,
    /// The type of a batch of it.
    ty: &'a TensorType,
    /// What its values pick from, the smallest first.
    picks: Vec<Pick>,
}

/// What the values of a column pick from, as they are in the file.
struct Pick {
    choices: usize,
    /// What offers the choices.
    what: String,
    /// Which places of a row pick, the same in every row of a batch.
    places: Vec<bool>,
}

/// The columns that `types` declares, as the forward graph `g` reads them.
/// The graph has an input for each, in order. A program that reads tokens
/// has none.
pub(crate) fn columns<'a>(g: &Graph, types: &'a [(String, TensorType)]) -> Vec<Column<'a>> {
    if types.is_empty() {
        return Vec::new();
    }
    let mut columns: Vec<Column> = (types.iter())
        .map(|(name, ty)| Column {
            name,
            ty,
            picks: Vec::new(),
        })
        .collect();
    for n in &g.nodes {
        let (n_choices, what) = match n.op {
            Op::Gather { axis } => {
                let ty = g.ty(n.args[0]);
                let of = match g.node(n.args[0]).op {
                    Op::Param(p) => format!("param `{}`", g.params[p as usize].name),
                    _ => "the value it indexes".into(),
                };
                (ty.shape[axis], format!("{of} has {} rows", ty.shape[axis]))
            }
            Op::SoftmaxXent { classes } => {
                (classes, format!("`cross_entropy` has {classes} classes"))
            }
            _ => continue,
        };
        read_places(g, n.args[1], None, &mut |i, read| {
            let Column { ty, picks, .. } = &mut columns[i];
            // Picks from the same choices, as in a loop over the places of a
            // row, are one.
            let known = picks.iter().position(|p| p.what == what);
            let k = known.unwrap_or_else(|| {
                picks.push(Pick {
                    choices: n_choices,
                    what: what.clone(),
                    places: vec![false; ty.elems()],
                });
                picks.len() - 1
            });
            match read {
                Some(at) => at.iter().for_each(|&at| picks[k].places[at] = true),
                None => picks[k].places.fill(true),
            }
        });
    }
    for c in &mut columns {
        let width: usize = c.ty.shape[1..].iter().product();
        for p in &mut c.picks {
            // Any row can come at any place of a batch. A place that picks in
            // some rows of it only is left to the step.
            p.places = (0..width)
                .map(|k| p.places[k..].iter().step_by(width).all(|&read| read))
                .collect();
        }
        c.picks.sort_by_key(|p| p.choices);
    }
    columns
}

/// Calls `found` with each input that `n` holds values of as they are and the
/// places in it of those at the places `at` of `n`. `None` stands for all.
fn read_places(
    g: &Graph,
    n: NodeId,
    at: Option<Vec<usize>>,
    found: &mut impl FnMut(usize, Option<Vec<usize>>),
) {
    let node = g.node(n);
    let arg = node.args.first().map(|&a| (a, &g.ty(a).shape));
    // The place in the arg of place `k`, given each index of `k`.
    let through = |index: &dyn Fn(&[usize], usize) -> usize| {
        let (from, to) = (&arg.unwrap().1, &node.ty.shape);
        let (strides, to_strides) = (contiguous_strides(from), contiguous_strides(to));
        let place = |k: usize| {
            let ks: Vec<usize> = (to_strides.iter().zip(to))
                .map(|(s, size)| k / s % size)
                .collect();
            (strides.iter().enumerate())
                .map(|(axis, s)| index(&ks, axis) * s)
                .sum()
        };
        match &at {
            Some(at) => at.iter().map(|&k| place(k)).collect(),
            None => (0..node.ty.elems()).map(place).collect::<Vec<usize>>(),
        }
    };
    let next = match &node.op {
        Op::Input(i) => return found(*i as usize, at),
        Op::Reshape => at,
        // These hold every value of what they read.
        Op::Permute(_) | Op::Broadcast if at.is_none() => None,
        Op::Permute(perm) => Some(through(&|ks, axis| {
            ks[perm.iter().position(|&p| p == axis).unwrap()]
        })),
        Op::Slice { start, .. } => Some(through(&|ks, axis| ks[axis] + start[axis])),
        Op::Concat { axis } => {
            let outer: usize = node.ty.shape[..*axis].iter().product();
            let block = node.ty.elems() / outer;
            let mut from = 0;
            for &a in &node.args {
                let size = g.ty(a).elems() / outer;
                let part = at.as_ref().map(|at| {
                    (at.iter())
                        .filter(|&k| (from..from + size).contains(&(k % block)))
                        .map(|k| k / block * size + k % block - from)
                        .collect()
                });
                read_places(g, a, part, found);
                from += size;
            }
            return;
        }
        _ => return,
    };
    read_places(g, arg.unwrap().0, next, found);
}

/// How to write the file `path` with the columns `names`, also if it is no
/// safetensors file.
pub(crate) fn how_to_write<'a>(names: impl Iterator<Item = &'a str>, path: &Path) -> String {
    // `save_file` writes wrong numbers for an array that is a part of another
    // one, such as `t[:, 1]`. Its copy is whole.
    let list: Vec<String> = names.map(|n| format!("\"{n}\": {n}.copy()")).collect();
    let other = match is_safetensors(path) {
        true => "",
        false => "`columns` reads a .safetensors file. ",
    };
    format!(
        "{other}Python writes a file from NumPy arrays:\n  \
         from safetensors.numpy import save_file\n  \
         save_file({{{}}}, \"{}\")",
        list.join(", "),
        path.with_extension("safetensors").display()
    )
}

fn is_safetensors(path: &Path) -> bool {
    path.extension().is_some_and(|e| e == "safetensors")
}

impl Columns {
    /// Reads `columns` from the safetensors file `path` and checks them, so
    /// that no step meets a value that it cannot use.
    pub(crate) fn read(path: &Path, columns: &[Column]) -> Result<Columns, String> {
        let file = path.display();
        if !is_safetensors(path) {
            let names = columns.iter().map(|c| c.name);
            return Err(format!("{file}: {}", how_to_write(names, path)));
        }
        if !path.exists() {
            return Err(format!("cannot find the data file {file}"));
        }
        let mut st = SafeTensors::open(path).map_err(|e| format!("{file}: {e}"))?;
        read(&mut st, columns).map_err(|e| format!("{file}: {e}"))
    }

    /// The number of rows.
    pub fn len(&self) -> usize {
        self.rows
    }

    /// Whether there are no rows, which no file that was read has.
    pub fn is_empty(&self) -> bool {
        self.rows == 0
    }

    /// The batch of the rows `rows`, a value for each column.
    pub(crate) fn batch(&self, rows: &[usize]) -> Vec<Values> {
        (self.values.iter())
            .map(|(v, width)| v.pick(rows, *width))
            .collect()
    }
}

fn read(st: &mut SafeTensors<std::fs::File>, columns: &[Column]) -> Result<Columns, String> {
    // Every column is checked before the values of any are read.
    let mut infos: Vec<TensorInfo> = Vec::new();
    for c in columns {
        let t = st.get(c.name).ok_or_else(|| no_column(c, &st.tensors))?;
        check_shape(c, t)?;
        if let Some(first) = infos.first()
            && first.shape[0] != t.shape[0]
        {
            return Err(format!(
                "`{}` has {} rows and `{}` has {}, but every column needs one row for each example",
                first.name, first.shape[0], t.name, t.shape[0]
            ));
        }
        infos.push(t.clone());
    }
    let rows = infos[0].shape[0];
    if rows == 0 {
        return Err("the columns have no rows".into());
    }
    let values = (columns.iter().zip(&infos))
        .map(|(c, t)| {
            let width = c.ty.shape[1..].iter().product();
            Ok((read_values(st, c, t, width)?, width))
        })
        .collect::<Result<_, String>>()?;
    Ok(Columns { rows, values })
}

/// The error for a file that holds `tensors` and not `c`.
fn no_column(c: &Column, tensors: &[TensorInfo]) -> String {
    const MOST: usize = 12;
    let mut has: Vec<String> = (tensors.iter().take(MOST))
        // The file may come from anyone, so its names are escaped.
        .map(|t| format!("{:?} ({}{:?})", t.name, t.dtype, t.shape))
        .collect();
    if tensors.len() > MOST {
        has.push(format!("{} more", tensors.len() - MOST));
    }
    match has.is_empty() {
        true => format!("no column `{}`, the file is empty", c.name),
        false => format!(
            "no column `{}`, the file has {}. Name one of them in the `batch` clause or write \
             the file again with `{}`",
            c.name,
            has.join(", "),
            c.name
        ),
    }
}

/// Fails unless each row of `t` has the shape that `c` gives it.
fn check_shape(c: &Column, t: &TensorInfo) -> Result<(), String> {
    let want = &c.ty.shape[1..];
    let dtype = c.ty.dtype.name();
    // As the program writes the type of a batch.
    let sizes = |s: &[usize]| s.iter().map(|d| format!(", {d}")).collect::<String>();
    if t.shape.get(1..) == Some(want) {
        return Ok(());
    }
    let width = |s: &[usize]| s.iter().try_fold(1usize, |n, &d| n.checked_mul(d));
    let fix = match t.shape.get(1..) {
        Some(row) if width(row) == width(want) => {
            format!("Write `{}.reshape(-1{})` to the file", c.name, sizes(want))
        }
        Some(row) => format!(
            "Write rows of that shape to the file or change the program to read `{}: {dtype}[B{}]`",
            c.name,
            sizes(row)
        ),
        None => "Write an array with a row for each example to the file".into(),
    };
    Err(format!(
        "column `{}` has the shape {:?}, but the program reads `{dtype}[B{}]`. {fix}",
        c.name,
        t.shape,
        sizes(want)
    ))
}

/// A value of a file.
#[derive(Clone, Copy)]
enum Number {
    Float(f64),
    Int(i128),
}

/// The bytes of a value and how to read it from them.
type Reader = (usize, fn(&[u8]) -> Number);

/// The reader of the safetensors dtype `dtype`, if a column can hold its
/// values.
fn reader(dtype: &str) -> Option<Reader> {
    macro_rules! int {
        ($t:ty) => {
            (size_of::<$t>(), |b| {
                Number::Int(<$t>::from_le_bytes(b.try_into().unwrap()) as i128)
            })
        };
    }
    Some(match dtype {
        "F64" => (8, |b| {
            Number::Float(f64::from_le_bytes(b.try_into().unwrap()))
        }),
        "F32" => (4, |b| {
            Number::Float(f32::from_le_bytes(b.try_into().unwrap()).into())
        }),
        "F16" => (2, |b| {
            Number::Float(f16_to_f32(u16::from_le_bytes(b.try_into().unwrap())).into())
        }),
        "BF16" => (2, |b| {
            Number::Float(bf16_to_f32(u16::from_le_bytes(b.try_into().unwrap())).into())
        }),
        "I64" => int!(i64),
        "I32" => int!(i32),
        "I16" => int!(i16),
        "I8" => int!(i8),
        "U64" => int!(u64),
        "U32" => int!(u32),
        "U16" => int!(u16),
        "U8" | "BOOL" => int!(u8),
        _ => return None,
    })
}

/// Reads the values of `c` from `t`, with `width` in each row.
fn read_values(
    st: &mut SafeTensors<std::fs::File>,
    c: &Column,
    t: &TensorInfo,
    width: usize,
) -> Result<Values, String> {
    let name = c.name;
    let Some((size, number)) = reader(&t.dtype) else {
        return Err(format!(
            "column `{name}` is {}, write `{name}.astype(\"{}\")` to the file",
            t.dtype,
            numpy(c.ty.dtype)
        ));
    };
    // `SafeTensors` checked that the file has the bytes of all values.
    let n = t.shape.iter().product();
    // The first value that cannot be used and what is wrong with it.
    let mut bad: Option<(usize, String)> = None;
    let values = if c.ty.dtype == DType::I32 {
        if matches!(number(&[0; 8][..size]), Number::Float(_)) {
            return Err(format!(
                "column `{name}` is {}, but the program reads it as i32. Write \
                 `{name}.astype(\"int32\")` to the file, or read it as f32",
                t.dtype
            ));
        }
        let mut out = Vec::with_capacity(n);
        st.read_bytes(t, |bytes| {
            for b in bytes.chunks_exact(size) {
                let Number::Int(v) = number(b) else {
                    unreachable!("a dtype has one kind of number")
                };
                let x = i32::try_from(v).unwrap_or(0);
                if bad.is_none() {
                    let place = out.len() % width;
                    // The smallest come first, so a good number ends the search.
                    let outside = (c.picks.iter())
                        .take_while(|p| v < 0 || v >= p.choices as i128)
                        .find(|p| p.places[place]);
                    let why = match outside {
                        _ if i128::from(x) != v => Some("which does not fit i32".to_string()),
                        Some(p) => Some(format!(
                            "but {}. Write a number from 0 to {}",
                            p.what,
                            p.choices - 1
                        )),
                        None => None,
                    };
                    bad = why.map(|why| (out.len(), format!("{v}, {why}")));
                }
                out.push(x);
            }
        })?;
        Values::I32(out)
    } else {
        let mut out = Vec::with_capacity(n);
        st.read_bytes(t, |bytes| {
            for b in bytes.chunks_exact(size) {
                let (v, x) = match number(b) {
                    Number::Float(v) => (v, v as f32),
                    Number::Int(v) => {
                        let x = v as f32;
                        if bad.is_none() && x as i128 != v {
                            let why = format!(
                                "{v}, which f32 rounds to {x}. Read it as i32 or, if rounded \
                                 numbers do, write `{name}.astype(\"float32\")` to the file"
                            );
                            bad = Some((out.len(), why));
                        }
                        (v as f64, x)
                    }
                };
                if bad.is_none() && !x.is_finite() {
                    let why = match v.is_finite() {
                        true => "which does not fit f32",
                        false => "which no loss can use. Write a number or leave the row out",
                    };
                    bad = Some((out.len(), format!("{v:e}, {why}")));
                }
                out.push(x);
            }
        })?;
        Values::F32(out)
    };
    match bad {
        Some((at, why)) => Err(format!(
            "row {} of `{name}`, counted from 0, holds {why}",
            at / width
        )),
        None => Ok(values),
    }
}

impl Trainer {
    /// The values that `g`, a part of [`Trainer::fwd`] with one output, gives for
    /// every row of the safetensors file `path`, which needs only the columns that
    /// `g` reads, and how many rows it has. The rows run in batches of the
    /// program's size. If the last one is not full the first rows of the file
    /// fill it, and what `g` gives for them again is left out. The frozen params
    /// are stored as `weights`, as in training. It runs compiled for the device
    /// in `on` or without one in the interpreter.
    pub fn each_row(
        &self,
        g: &Graph,
        path: &Path,
        mut params: Params,
        weights: Weights,
        on: Option<(&COptions, Device)>,
        compiling: impl FnOnce(),
    ) -> Result<(Vec<f32>, usize), String> {
        let types: Vec<(String, TensorType)> = (g.inputs.iter())
            .map(|i| {
                let name = i.name.strip_prefix("batch.").unwrap_or(&i.name);
                (name.to_string(), i.ty.clone())
            })
            .collect();
        let all = Columns::read(path, &columns(g, &types))?;
        let frozen = StepOptions {
            frozen: self.frozen.clone(),
            ..StepOptions::default()
        };
        let g = store(
            g.clone(),
            &dtypes(&[&self.step, &self.fwd], &frozen, weights),
        );
        let (b, n) = (self.shape[0], all.len());
        let each = |run: &mut RunGraph| {
            let mut out = Vec::new();
            for first in (0..n).step_by(b) {
                let rows: Vec<usize> = (first..first + b).map(|r| r % n).collect();
                let y = run(&all.batch(&rows));
                let y = y.map_err(|e| rows_of(&rows, &path.display().to_string(), &e))?;
                out.extend(&y[..y.len() / b * b.min(n - first)]);
            }
            Ok((out, n))
        };
        if let Some((opts, device)) = on {
            let compiling = Box::new(compiling);
            return with_graph(&g, params, opts, device, Weights::F32, compiling, each);
        }
        let mut env = Env::<f32>::try_from_fn(&g, |p, ty, _| {
            let Persistent::Param(k) = p else {
                return Err("internal error: a forward graph has a state".into());
            };
            let x = params.need(&g.params[k as usize].name, &ty.shape)?;
            let x = round_values(ty.dtype, x.into_data()?.into_f32());
            Ok::<_, String>(Tensor::new(ty.shape.clone(), x))
        })?;
        each(&mut |inputs| {
            for (i, v) in g.inputs.iter().zip(inputs) {
                set(&g, &mut env, &i.name, i.ty.shape.clone(), &v.to_f64())?;
            }
            Ok(eval_graph(&g, &mut env)
                .map_err(|e| e.0)?
                .swap_remove(0)
                .data)
        })
    }
}

/// The name of `dtype` in NumPy.
fn numpy(dtype: DType) -> &'static str {
    match dtype {
        DType::I32 => "int32",
        _ => "float32",
    }
}

/// Fails if `path`, the file of data source `k`, is `train`, the file of the
/// first one, whose rows train.
pub(crate) fn check_kept_back(train: &Path, path: &Path, k: usize) -> Result<(), String> {
    if k == 0 || !same_file(train, path) {
        return Ok(());
    }
    Err(format!(
        "{}: the program trains on this file, so its rows test nothing. Write the rows to test on \
         to a file of their own",
        path.display()
    ))
}
