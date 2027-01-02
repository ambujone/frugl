//! A step on the tensors of its caller, as the Python package runs it, against
//! the interpreter.

use crate::support::{push_values, read_values};
use frugl_interp::{Env, Rng, eval_graph};
use frugl_ir::{DType, Graph, Init, Leaf, TensorType};
use frugl_plan::{Allow, fit};
use frugl_train::build_bound;
use std::ffi::{CString, c_char, c_int, c_void};
use std::path::Path;

unsafe extern "C" {
    fn dlopen(path: *const c_char, flags: c_int) -> *mut c_void;
    fn dlsym(lib: *mut c_void, name: *const c_char) -> *mut c_void;
}

type Part = unsafe extern "C" fn(*mut u8, *const *mut u8, c_int) -> c_int;

fn part(library: &Path) -> Part {
    let path = CString::new(library.to_str().unwrap()).unwrap();
    // SAFETY: the library is the one of `build_bound`, which has `step_part`.
    unsafe {
        let lib = dlopen(path.as_ptr(), 2);
        assert!(!lib.is_null());
        let f = dlsym(lib, c"step_part".as_ptr());
        assert!(!f.is_null());
        std::mem::transmute::<*mut c_void, Part>(f)
    }
}

/// The step of a small net with convolutions, batch norm, a dropout mask and
/// linear layers, as `python/frugl` wrote it from PyTorch's graph.
fn step() -> Graph {
    frugl_ir::text::parse(include_str!("bound.fgir")).unwrap()
}

/// What each tensor holds before the step, in the order of the library.
fn given(g: &Graph) -> Vec<(String, TensorType, Vec<f64>)> {
    let mut rng = Rng::new(7);
    let all = (g.params.iter().map(|p| (&p.name, &p.ty)))
        .chain(g.states.iter().map(|s| (&s.name, &s.ty)));
    all.map(|(name, ty)| {
        let floats = TensorType::new(DType::F32, ty.shape.clone());
        let vals = rng
            .tensor::<f32>(&floats, &Init::Normal { std: 0.3 })
            .to_f64();
        let vals = match ty.dtype {
            DType::F32 => vals,
            DType::Bool => vals.iter().map(|&v| (v > -0.2) as u8 as f64).collect(),
            _ => vec![3.0; vals.len()],
        };
        (name.clone(), ty.clone(), vals)
    })
    .collect()
}

/// Runs the step that fits `budget` with memory of this test for each tensor
/// and compares every result with that of the interpreter.
fn runs_as_the_interpreter(budget: Option<u64>) -> f64 {
    let g = step();
    let fit = fit(&g, budget, Allow::default()).unwrap();
    let late: Vec<String> = (g.params.iter().map(|p| &p.name))
        .chain(g.states.iter().map(|s| &s.name))
        .filter(|n| n.starts_with("late") || n.starts_with("grad"))
        .cloned()
        .collect();
    let dir = std::env::temp_dir().join(format!("frugl-bound-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let b = build_bound(&fit.program, &fit.plan.layout, &late, false, &dir).unwrap();
    assert!(b.again.iter().any(|n| n == "in10"), "{:?}", b.again);

    let given = given(&g);
    let mut env = Env::<f32>::new(&g, 0);
    let mut tensors: Vec<Vec<u8>> = Vec::new();
    for (name, ty, vals) in &given {
        env.set_f64(&g, name, ty.shape.clone(), vals).unwrap();
        let mut bytes = Vec::new();
        push_values(&mut bytes, ty.dtype, vals);
        // What the forward pass must not need yet.
        if name.starts_with("late") {
            bytes.fill(0xFF);
        }
        tensors.push(bytes);
    }
    eval_graph(&g, &mut env).unwrap();

    let run = part(&b.path);
    let at: Vec<*mut u8> = tensors.iter_mut().map(|t| t.as_mut_ptr()).collect();
    let mut arena = vec![0u64; b.arena_bytes.div_ceil(8) as usize + 8];
    let arena = arena.as_mut_ptr().cast::<u8>();
    // SAFETY: the arena has 64 bytes more than the step takes, to start at a
    // multiple of 64, and each tensor has the bytes of its type.
    unsafe {
        let arena = arena.add(arena.align_offset(64));
        assert_eq!(run(arena, at.as_ptr(), 0), 0);
        let i = given.iter().position(|(n, ..)| n == "late0").unwrap();
        let mut late = Vec::new();
        push_values(&mut late, given[i].1.dtype, &given[i].2);
        std::ptr::copy_nonoverlapping(late.as_ptr(), at[i], late.len());
        assert_eq!(run(arena, at.as_ptr(), 1), 0);
    }
    for (i, s) in g.states.iter().enumerate() {
        let bytes = &tensors[g.params.len() + i];
        let got = read_values(bytes, &mut 0, s.ty.dtype, s.ty.elems());
        let want = env.get(&g, Leaf::State(i as u32)).unwrap().to_f64();
        let same =
            (got.iter().zip(&want)).all(|(a, b)| (*a as f32).to_bits() == (*b as f32).to_bits());
        assert!(same, "{} with budget {budget:?}", s.name);
    }
    fit.flops as f64 / fit.base_flops as f64
}

#[test]
fn a_step_on_the_callers_tensors_gives_the_bits_of_the_interpreter() {
    assert_eq!(runs_as_the_interpreter(None), 1.0);
}

#[test]
fn a_step_in_a_budget_gives_the_same_bits() {
    let most = fit(&step(), None, Allow::default()).unwrap().total_bytes();
    assert!(runs_as_the_interpreter(Some(most * 9 / 10)) > 1.0);
}
