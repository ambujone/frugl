//! Runs the graphs that the C, Metal and CUDA backends are tested on through
//! Vulkan and compares every output and persistent tensor with the
//! interpreter. Mesa lavapipe runs them without a card. They pass with a note
//! where there is no Vulkan driver, unless `FRUGL_REQUIRE_VULKAN=1` is set.

#[allow(dead_code, clippy::duplicate_mod)]
#[path = "../../../frugl-codegen-c/tests/support/mod.rs"]
mod support;

use super::*;
use frugl_ir::{Graph, text};
use frugl_sched::Target;
use std::path::PathBuf;
use support::*;

/// Largest error relative to the tensor's largest value, as for CUDA on a GPU:
/// `exp` and the like round differently and a GEMM adds in its own order.
const TOL: f64 = 1e-5;

fn can_run() -> bool {
    match card() {
        Ok(_) => true,
        Err(e) if std::env::var_os("FRUGL_REQUIRE_VULKAN").is_some() => panic!("{e}"),
        Err(e) => {
            eprintln!("skipped: {e}");
            false
        }
    }
}

/// The dump of `steps` steps of `g`, as the driver of the C code writes it. With
/// `split` the arena lies in as many blocks as kernels find, in place of one.
fn dump(
    p: &KernelProgram,
    case: &Case,
    g: &Graph,
    feeds: &[Feed],
    split: bool,
) -> Result<Vec<u8>, String> {
    let layout = frugl_plan::plan(p).layout;
    let bytes = frugl_codegen_c::arena_bytes(p, &layout).next_multiple_of(16);
    let block = match split {
        true => bytes.div_ceil(BLOCKS as u64).max(16),
        false => bytes,
    };
    let block = block.next_power_of_two();
    let program = Program::new(p, &layout, 2, block)?;
    let memory = Memory::in_blocks(program.arena_bytes, block)?;
    assert_eq!(memory.blocks.len() > 1, split && bytes > block);
    // A step reads nothing that it did not get or write.
    memory.upload(0, &vec![0xA5; memory.bytes as usize])?;
    let bytes = |b: &frugl_sched::BufferId| p.buffer(*b).bytes() as usize;
    let mut out = Vec::new();
    for (_, vals) in reference(g, &Case { steps: 0, ..*case }, &[]) {
        let b = p.persistent[out.len()];
        let mut data = Vec::new();
        match p.buffer(b).dtype {
            d if d.is_quantized() => {
                let vals: Vec<f32> = vals.iter().map(|&v| v as f32).collect();
                data = frugl_interp::quantize(d, &vals);
            }
            d => push_values(&mut data, d, &vals),
        }
        memory.upload(program.persistent[out.len()], &data)?;
        out.push(data);
    }
    let mut out = out.concat();
    let r = program.on(&memory)?;
    for feed in feeds {
        let inputs: Vec<Vec<u8>> = (g.inputs.iter().zip(feed))
            .map(|(i, vals)| {
                let mut data = Vec::new();
                push_values(&mut data, i.ty.dtype, vals);
                data
            })
            .collect();
        let inputs: Vec<*const c_void> = inputs.iter().map(|i| i.as_ptr().cast()).collect();
        let value = |name: &str| case.scalars.iter().find(|s| s.0 == name).unwrap().1;
        let scalars: Vec<f32> = g.scalars.iter().map(|s| value(&s.name) as f32).collect();
        // SAFETY: each input has the values of its type.
        unsafe { program.run(&memory, &r, &inputs, &scalars)? };
        let outputs = p.outputs.iter().map(|(_, b)| b).zip(&program.outputs);
        for (b, &at) in outputs.chain(p.persistent.iter().zip(&program.persistent)) {
            let start = out.len();
            out.resize(start + bytes(b), 0);
            memory.download(at, &mut out[start..])?;
        }
    }
    Ok(out)
}

fn scheduled(case: &Case) -> (Graph, KernelProgram) {
    let g = text::parse(case.src).unwrap();
    g.validate().unwrap();
    let mut p = frugl_sched::schedule_for(&g, Target::Gpu).unwrap();
    frugl_plan::update_in_place(&mut p);
    (g, p)
}

/// Runs `case` twice, which gives the same bits, and compares it with the
/// interpreter. `exact` asks for the same bits as there.
fn compare(case: Case, feeds: Option<Vec<Feed>>, exact: bool) -> Result<(), String> {
    let (g, p) = scheduled(&case);
    let mut rng = Rng(0x9E37_79B9 ^ case.seed.wrapping_add(1));
    let feeds = feeds.unwrap_or_else(|| {
        (0..case.steps)
            .map(|_| gen_feed(&g, &case, &mut rng))
            .collect()
    });
    let first = dump(&p, &case, &g, &feeds, false)?;
    assert!(
        first == dump(&p, &case, &g, &feeds, false)?,
        "{}: two runs differ",
        case.name
    );
    let got = parse_dump(&p, &first, case.steps);
    let mut worst = (0.0, String::new());
    errors(&got, &reference(&g, &case, &feeds), |what, i, v, r, e| {
        let e = match exact {
            true if (v as f32).to_bits() == (r as f32).to_bits() || v.is_nan() && r.is_nan() => 0.0,
            true => f64::INFINITY,
            false => e.norm,
        };
        if e > worst.0 {
            worst = (e, format!("{what}[{i}]: Vulkan {v}, interpreter {r}"));
        }
    });
    eprintln!("{}: largest error {:.1e}", case.name, worst.0);
    match worst.0 <= TOL {
        true => Ok(()),
        false => Err(format!("{:.1e} at {}", worst.0, worst.1)),
    }
}

/// The exclusive bounds of the i32 inputs of the graph `name`.
fn bounds(name: &str) -> &'static [(&'static str, u64)] {
    match name {
        "copies" => &[("i", 3)],
        "f16_weights" | "quant" => &[("idx", 7)],
        "gather" | "scatter_acc" => &[("idx", 5), ("idx1", 4)],
        "i32_wrap" => &[("a", 4)],
        "kv_attention" | "kv_softmax" | "kv_attention_f16" | "kv_write" => &[("pos", 8)],
        "kv_chunk" | "kv_chunk_f16" => &[("pos", 200)],
        "losses" => &[("tgt", 5), ("alt", 5)],
        "masked_softmax" => &[("pos", 700), ("at", 40)],
        "other_masks" => &[("id", 6), ("pos", 6), ("end", 6)],
        "picked" => &[("idx", 5), ("idxp", 5), ("one", 5), ("idxw", 3)],
        "put" => &[("pos", 5), ("at", 4)],
        "rows" => &[("tgt", 97)],
        "scatter_rows" => &[("idx", 70), ("few", 3)],
        "sorted" => &[("idx", 3), ("pair", 2), ("few", 4)],
        "ternary" => &[("idx", 24), ("pick", 5)],
        "xent" | "xent_narrow" => &[("tgt", 5)],
        "xent_long" => &[("tgt", 50000)],
        _ => &[],
    }
}

fn scalars(name: &str) -> &'static [(&'static str, f64)] {
    match name {
        "dropout" | "dropout_mlp" | "random" => &[("t", 5.0), ("r", 3.0)],
        "elementwise" => &[("s", -1.5)],
        "gather" | "scatter_acc" | "late_read" | "moved" => &[("lr", 0.25)],
        "names" => &[("EOF", 2.0), ("a.b", 3.0), ("a_b", 4.0)],
        "split_momentum" | "momentum" => &[("lr", 0.05), ("mu", 0.9)],
        _ => &[],
    }
}

/// The graphs that the tests of a backend run.
fn graphs(backend: &str) -> Vec<Case> {
    let dir = format!(
        "{}/../frugl-codegen-{backend}/tests/graphs",
        env!("CARGO_MANIFEST_DIR")
    );
    let files = std::fs::read_dir(dir).unwrap().map(|e| e.unwrap().path());
    let mut files: Vec<_> = files
        .filter(|f| f.extension().is_some_and(|e| e == "fgir"))
        .collect();
    files.sort();
    let case = |f: PathBuf| {
        let name: &str = f.file_stem().unwrap().to_string_lossy().into_owned().leak();
        // No graphics chip runs conv2d yet. The other one puts many values
        // at one place, and which of them stays is up to the backend.
        if ["conv2d", "one_row_put"].contains(&name) {
            return None;
        }
        Some(Case {
            name,
            src: std::fs::read_to_string(&f).unwrap().leak(),
            steps: 3,
            seed: 7,
            int_bounds: bounds(name),
            scalars: scalars(name),
        })
    };
    let mut cases: Vec<Case> = files.into_iter().filter_map(case).collect();
    // The weights in q4 of this graph in fp4 too.
    if let Some(quant) = cases.iter().find(|c| c.name == "quant") {
        let src = quant.src.replace("q4[", "fp4[").leak();
        let (name, int_bounds, scalars) = ("quant_fp4", quant.int_bounds, quant.scalars);
        cases.push(Case {
            name,
            src,
            steps: 3,
            seed: 7,
            int_bounds,
            scalars,
        });
    }
    cases
}

#[test]
fn every_graph_is_close_to_the_interpreter() {
    if !can_run() {
        return;
    }
    let mut wrong = Vec::new();
    for backend in ["c", "metal", "cuda"] {
        for case in graphs(backend) {
            if let Err(e) = compare(case, None, false) {
                wrong.push(format!("{backend} {}: {e}", case.name));
            }
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

fn one_step(name: &'static str, src: String) -> Case {
    Case {
        name,
        src: src.leak(),
        steps: 1,
        seed: 5,
        int_bounds: &[],
        scalars: &[],
    }
}

/// Products of a few rows and of whole tiles, with B in every type.
#[test]
fn products_are_close_to_the_interpreter() {
    if !can_run() {
        return;
    }
    let types = [
        (DType::F32, "f32"),
        (DType::BF16, "bf16"),
        (DType::F16, "f16"),
        (DType::Q8, "q8"),
        (DType::Q4, "q4"),
        (DType::Ternary, "ternary"),
        (DType::Fp4, "fp4"),
    ];
    for (d, name) in types {
        // A row of three values has whole blocks of 128.
        let ns = [[7, 96], [128, 256]][(d == DType::Ternary) as usize];
        let src = products(d, &[1, 3, 8, 9, 17, 33, 64], &[1, 2, 9, 65], &ns);
        compare(one_step(name, src), None, false).unwrap();
    }
}

/// Storing to bf16, f16 and i8 gives the bits of the interpreter.
#[test]
fn narrow_types_round_trip_exactly() {
    if !can_run() {
        return;
    }
    let (src, bits) = round_trip();
    let feed = bits.iter().map(|&b| f32::from_bits(b) as f64).collect();
    compare(one_step("round_trip", src), Some(vec![vec![feed]]), true).unwrap();
}

#[test]
fn max_and_min_of_nan_zeros_and_infinities() {
    if !can_run() {
        return;
    }
    let (src, feed) = max_min_pairs();
    compare(one_step("max_min", src), Some(vec![feed]), true).unwrap();
}

/// A token out of range fails the step and touches nothing else.
#[test]
fn a_bad_index_fails_the_step() {
    if !can_run() {
        return;
    }
    let src = "param t: f32[5,4] = normal(1.0)\ninput i: i32[2]\n%t = param(t) : f32[5,4]\n\
               %i = input(i) : i32[2]\n%g = gather(%t, %i, axis=0) : f32[2,4]\noutput g = %g\n";
    let case = one_step("bad_index", src.into());
    for bad in [5.0, -1.0] {
        let e = compare(case, Some(vec![vec![vec![1.0, bad]]]), false).unwrap_err();
        assert!(e.contains("a token index is out of range"), "{e}");
    }
}

/// An arena in several blocks gives the bits of one in one block.
#[test]
fn several_blocks_give_the_same_bits() {
    if !can_run() {
        return;
    }
    let types = [
        (DType::F16, "f16"),
        (DType::Q8, "q8"),
        (DType::Q4, "q4"),
        (DType::Ternary, "ternary"),
        (DType::Fp4, "fp4"),
    ];
    let products = types.map(|(d, name)| one_step(name, products(d, &[3, 9], &[2, 65], &[96])));
    for case in graphs("c").into_iter().chain(products) {
        // The driver chooses where a product and a sum round only once, and
        // lavapipe chooses another way for this graph in several blocks.
        if case.name == "picked" {
            continue;
        }
        let (g, p) = scheduled(&case);
        let feed = [gen_feed(&g, &case, &mut Rng(case.seed))];
        let run = |split| dump(&p, &case, &g, &feed, split).unwrap();
        assert!(run(false) == run(true), "{} differs", case.name);
    }
}

/// Copies cross the edges of blocks, also more than one of them.
#[test]
fn copies_go_over_the_edges_of_blocks() {
    if !can_run() {
        return;
    }
    let data: Vec<u8> = (0..256u32).map(|i| (i * 7 % 251) as u8).collect();
    let m = Memory::in_blocks(512, 64).unwrap();
    m.upload(20, &data[..200]).unwrap();
    m.copy_within(20, 300, 200).unwrap();
    let mut got = [1; 512];
    m.download(0, &mut got).unwrap();
    let mut want = [0; 512];
    want[20..220].copy_from_slice(&data[..200]);
    want[300..500].copy_from_slice(&data[..200]);
    assert_eq!(got, want);
}

/// A plan that the card cannot run ends before the driver compiles it, which
/// takes a minute, with what to change.
#[test]
fn a_plan_that_is_too_large_ends_at_once() {
    if !can_run() {
        return;
    }
    let case = one_step("large", products(DType::F32, &[4], &[4], &[4]));
    let (_, mut p) = scheduled(&case);
    let first = p.persistent[0];
    p.buffers[first.index()].elems = 3 << 32;
    let layout = frugl_plan::plan(&p).layout;
    let Err(e) = Program::new(&p, &layout, 1, 1 << 30) else {
        panic!("it compiled");
    };
    assert!(e.contains("runs at most") && e.contains("`budget`"), "{e}");
}

/// Kernels whose loops take long share no submission, however little work they
/// are for the whole card.
#[test]
fn long_loops_do_not_add_up() {
    let kernel = |turns| Dispatch {
        pipeline: 0,
        workgroups: 1,
        work: 64,
        turns,
        at: Vec::new(),
    };
    let sizes = [1, TURNS_AT_ONCE / 2, TURNS_AT_ONCE / 2, 3, MOST_TURNS, 1, 1];
    let parts = parts(&sizes.map(kernel), 65535);
    let of: Vec<Vec<usize>> = (parts.iter())
        .map(|all| all.iter().map(|p| p.kernel).collect())
        .collect();
    assert_eq!(of, [vec![0, 1], vec![2, 3], vec![4], vec![5, 6]]);
}

/// Each group of each kernel runs once and no submission has too much work.
#[test]
fn parts_cover_every_group_once() {
    let kernel = |workgroups, work| Dispatch {
        pipeline: 0,
        workgroups,
        work,
        turns: 1,
        at: Vec::new(),
    };
    let kernels = [
        kernel(1, 5),
        kernel(70_000, 70_000),
        kernel(1000, 40 * AT_ONCE),
        kernel(5_000_000, 3 * AT_ONCE),
        kernel(1, 9 * AT_ONCE),
        kernel(0, 0),
    ];
    let groups = 65535;
    let mut next = vec![0; kernels.len()];
    for part in parts(&kernels, groups) {
        let mut work = 0;
        for p in &part {
            assert_eq!(p.first, next[p.kernel]);
            assert!(p.x <= groups && p.first + p.rows <= groups);
            next[p.kernel] += p.rows;
            let k = &kernels[p.kernel];
            assert!(p.first * p.x < k.workgroups.max(1));
            work += k.work / k.workgroups.max(1) as u64 * (p.x * p.rows) as u64;
        }
        assert!(work <= AT_ONCE || part.len() == 1 && part[0].x * part[0].rows == 1);
    }
    for (k, (d, rows)) in kernels.iter().zip(next).enumerate() {
        let x = parts(&kernels, groups)
            .iter()
            .flatten()
            .find(|p| p.kernel == k)
            .unwrap()
            .x;
        assert_eq!(rows, d.workgroups.max(1).div_ceil(x), "kernel {k}");
    }
}
