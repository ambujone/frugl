//! Compiles generated C with the system `cc`, runs it for several steps and
//! compares every output and every persistent tensor (params and optimizer
//! state, including their initial values) with the f32 interpreter. Each
//! graph is built with in-place updates, the planned memory layout and both GEMM
//! implementations where both exist. Tests pass with a note when no `cc` is
//! found, unless `FRUGL_REQUIRE_TOOLS=1` is set.

mod support;

#[path = "support/own.rs"]
mod own;

use frugl_autodiff::{
    Optimizer, StepOptions, Template, build_step, build_template_step, build_template_step_with,
    hvp, split_params, vjp,
};
use frugl_codegen_c::{GemmLib, LibThreads, Options, emit, emit_external, emit_library};
use frugl_interp::{Env, Tensor, eval_graph};
use frugl_ir::{
    DType, Graph, Leaf, Op, ParamInfo, ParamSource, Persistent, Phase, TensorType, Update, text,
};
use frugl_plan::{Tier, choose, rewrite};
use frugl_sched::{
    Gemm, Kernel, KernelBody, KernelProgram, Layout, Part, Target, schedule, schedule_for,
};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;
use support::*;

/// Largest relative error accepted between C and the interpreter.
const TOL: f64 = 1e-5;

#[derive(Copy, Clone, Debug)]
enum GemmImpl {
    Portable,
    Accelerate,
    /// The library of `tools::cblas`.
    Cblas,
}

/// The warnings that a generated model compiles without.
const STRICT: [&str; 4] = ["-Wall", "-Wextra", "-Werror", "-pedantic"];

/// Builds the program `exe` from the C `sources` in `dir` with the GEMM `gemm`
/// and the flags `more`.
fn build_model(dir: &Path, more: &[&str], sources: &[&str], exe: &str, gemm: &GemmLib) {
    let strings = |flags: &[&str]| flags.iter().map(|f| f.to_string()).collect::<Vec<_>>();
    let flags = [
        strings(&["-std=c99", "-O2", "-pthread"]),
        strings(more),
        gemm.compile_flags(),
    ];
    let link = [strings(&["-lm", "-pthread"]), gemm.link_flags()];
    build_c(dir, &flags.concat(), sources, exe, &link.concat());
}

/// Compiles `<n>.c` and `<n>_main.c` in `dir`, the C of `p`, with one GEMM,
/// runs `steps` steps on `feed` and returns the driver's dump. frugl's own
/// kernels must give the same values as the portable GEMM.
#[allow(clippy::too_many_arguments)]
fn build_and_dump(
    dir: &Path,
    n: &str,
    p: (&KernelProgram, &Layout),
    steps: usize,
    seed: u64,
    scalars: &[(&str, f64)],
    feed: &Path,
    gemm: GemmImpl,
) -> Vec<u8> {
    build_and_dump_with(dir, n, p, steps, seed, scalars, feed, gemm, &[])
}

/// As [`build_and_dump`], compiled with the flags `more` too.
#[allow(clippy::too_many_arguments)]
fn build_and_dump_with(
    dir: &Path,
    n: &str,
    p: (&KernelProgram, &Layout),
    steps: usize,
    seed: u64,
    scalars: &[(&str, f64)],
    feed: &Path,
    gemm: GemmImpl,
    more: &[&str],
) -> Vec<u8> {
    let exe = format!("{n}_{gemm:?}");
    let lib = match gemm {
        GemmImpl::Portable => GemmLib::Portable,
        GemmImpl::Accelerate => GemmLib::Accelerate,
        GemmImpl::Cblas => cblas().unwrap(),
    };
    build_model(
        dir,
        &[&STRICT[..], more].concat(),
        &[&format!("{n}.c"), &format!("{n}_main.c")],
        &exe,
        &lib,
    );
    let dump = run_and_dump(dir, &exe, steps, seed, scalars, feed);
    if let GemmImpl::Portable = gemm {
        check_own(n, p, &dump, steps, feed);
    }
    dump
}

/// Runs `steps` steps of the driver `exe` in `dir` on `feed` and returns its
/// dump.
fn run_and_dump(
    dir: &Path,
    exe: &str,
    steps: usize,
    seed: u64,
    scalars: &[(&str, f64)],
    feed: &Path,
) -> Vec<u8> {
    let dump = dir.join(format!("{exe}.dump"));
    let mut prog = Command::new(dir.join(exe));
    prog.args(["-q", "-n", &steps.to_string()])
        .args(["--seed", &seed.to_string()])
        .arg("--feed")
        .arg(feed)
        .arg("--dump")
        .arg(&dump);
    for (name, v) in scalars {
        prog.args(["--scalar", &format!("{name}={v}")]);
    }
    run(&mut prog);
    std::fs::read(&dump).unwrap()
}

/// Checks that frugl's own kernels give the values of `dump`, that of
/// `steps` steps of the C of `p` with the portable GEMM on `feed`. They ignore
/// the limit of a pass, so past it they have the NaN of the interpreter where
/// the C stores a zero.
fn check_own(n: &str, p: (&KernelProgram, &Layout), dump: &[u8], steps: usize, feed: &Path) {
    let limited = p.0.kernels.iter().any(|k| match &k.body {
        KernelBody::Loop(l) => l.passes.iter().any(|pass| pass.limit.is_some()),
        _ => false,
    });
    let (own, done) = own::own_dump(p, dump, &std::fs::read(feed).unwrap(), steps, 3);
    done.unwrap();
    let [own, c] = [&own, dump].map(|d| parse_dump(p.0, d, steps));
    for (k, (own, c)) in own.iter().zip(&c).enumerate() {
        for (i, (x, y)) in own.iter().zip(c).enumerate() {
            let same = x.to_bits() == y.to_bits() || x.is_nan() && y.is_nan();
            let same = same || limited && x.is_nan() && *y == 0.0;
            assert!(same, "{n}: tensor {k}[{i}]: own kernels {x} vs C {y}");
        }
    }
}

/// Builds the graph with one GEMM and returns the largest errors. With
/// the portable GEMM each element is the interpreter's.
fn run_c(
    dir: &Path,
    p: (&KernelProgram, &Layout),
    case: &Case,
    feed: &Path,
    expect: &[(String, Vec<f64>)],
    gemm: GemmImpl,
    library: f64,
) -> Errors {
    let n = case.name;
    let dump = build_and_dump(dir, n, p, case.steps, case.seed, case.scalars, feed, gemm);
    let got = parse_dump(p.0, &dump, case.steps);
    // The portable GEMM sums in the interpreter's order, so every element
    // must match. A library sums in its own order, which only bounds the
    // error relative to the tensor's magnitude.
    errors(&got, expect, |what, i, cv, rv, e| {
        let (bound, tol) = match gemm {
            GemmImpl::Portable => (e.elem, 0.0),
            GemmImpl::Accelerate | GemmImpl::Cblas => (e.norm, library),
        };
        assert!(
            bound <= tol,
            "{n} ({gemm:?}) {what}[{i}]: C {cv} vs interpreter {rv} (relative error {:e}, to tensor max {:e})",
            e.elem,
            e.norm
        );
    })
}

fn check(case: Case) {
    check_library(case, TOL)
}

/// [`check`] with the error of a GEMM library within `library` of the
/// tensor's max.
fn check_library(case: Case, library: f64) {
    if !have_cc() {
        eprintln!("{}: skipped, no `cc` found", case.name);
        return;
    }
    let g = text::parse(case.src).unwrap_or_else(|e| panic!("{}: {e}", case.name));
    g.validate().unwrap();
    let mut p = schedule(&g).unwrap();
    frugl_plan::update_in_place(&mut p);
    let layout = frugl_plan::plan(&p).layout;
    frugl_plan::verify(&p, &layout).unwrap();
    let opts = support::options(case.name);
    let src = emit(&p, &layout, &opts).unwrap();

    let mut rng = Rng(0x9E37_79B9 ^ case.seed.wrapping_add(1));
    let feeds: Vec<Feed> = (0..case.steps)
        .map(|_| gen_feed(&g, &case, &mut rng))
        .collect();
    let feed_bytes = feed_bytes(&g, &case, &feeds);
    let expect = reference(&g, &case, &feeds);

    let dir: PathBuf =
        std::env::temp_dir().join(format!("frugl-c-{}-{}", std::process::id(), case.name));
    std::fs::create_dir_all(&dir).unwrap();
    for (file, text) in &src.files {
        std::fs::write(dir.join(file), text).unwrap();
    }
    let feed = dir.join("feed.bin");
    std::fs::write(&feed, &feed_bytes).unwrap();

    let mut gemms = vec![GemmImpl::Portable];
    if cfg!(target_os = "macos") {
        gemms.push(GemmImpl::Accelerate);
    }
    if cblas().is_some() {
        gemms.push(GemmImpl::Cblas);
    }
    for gemm in gemms {
        let err = {
            let _slot = slot();
            run_c(&dir, (&p, &layout), &case, &feed, &expect, gemm, library)
        };
        eprintln!(
            "{}: {} kernels, {} steps, {gemm:?} GEMM: max relative error {:.1e} per element, {:.1e} to tensor max",
            case.name,
            p.kernels.len(),
            case.steps,
            err.elem,
            err.norm
        );
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn mlp_trains_like_the_interpreter() {
    check(Case {
        name: "mlp",
        src: include_str!("../../../docs/compiler/mlp.fgir"),
        steps: 8,
        seed: 0,
        int_bounds: &[],
        scalars: &[("lr", 0.1)],
    });
}

/// The step of examples/muon: Muon multiplies matrices in the update of the
/// weight matrices and AdamW updates the other params. C gives the
/// interpreter's bits with the portable GEMM.
#[test]
fn muon_trains_like_the_interpreter() {
    let m = frugl_front::compile(include_str!("../../../examples/muon/muon.frugl")).unwrap();
    let opt = m.step.unwrap();
    let group = &opt.groups[0];
    assert_eq!(group.optimizer, "Muon");
    let muon = Template::At {
        name: &group.optimizer,
        steps: &group.at,
    };
    let groups = [(&group.params[..], muon)];
    let each = Template::Each(&opt.graph);
    let step = build_template_step_with(&m.graph, "loss", each, &groups, &StepOptions::default())
        .unwrap()
        .graph;
    assert!(
        (step.nodes.iter())
            .any(|n| n.origin.phase == Phase::Update && matches!(n.op, Op::MatMul { .. })),
        "the update multiplies no matrices"
    );
    // Newton-Schulz scales the small singular values of the update up by
    // about 3.4 in each of its 5 iterations, so a library that sums in
    // another order moves the update more than it moves a gradient.
    check_library(
        Case {
            name: "muon",
            src: Box::leak(text::print(&step).into_boxed_str()),
            steps: 4,
            seed: 5,
            int_bounds: &[("idx", 30), ("tgt", 30)],
            scalars: &[("lr", 3e-3), ("lr.1", 0.02), ("t", 1.0)],
        },
        5e-3,
    );
}

#[test]
fn split_params_with_momentum() {
    check(Case {
        name: "split_momentum",
        src: include_str!("graphs/split_momentum.fgir"),
        steps: 6,
        seed: 7,
        int_bounds: &[],
        scalars: &[("lr", 0.05), ("mu", 0.9)],
    });
}

#[test]
fn updates_in_place_and_copied() {
    check(Case {
        name: "late_read",
        src: include_str!("graphs/late_read.fgir"),
        steps: 4,
        seed: 0,
        int_bounds: &[],
        scalars: &[("lr", 0.25)],
    });
}

/// An update that reads other elements of its param than those it writes
/// goes through a copy. A matmul reads the new value of a slice of a param
/// where the slice lies in it.
#[test]
fn updates_of_moved_elements() {
    check(Case {
        name: "moved",
        src: include_str!("graphs/moved.fgir"),
        steps: 3,
        seed: 0,
        int_bounds: &[],
        scalars: &[("lr", 0.25)],
    });
}

#[test]
fn matmul_flags_batches_and_views() {
    check(Case {
        name: "matmul",
        src: include_str!("graphs/matmul.fgir"),
        steps: 2,
        seed: 1,
        int_bounds: &[],
        scalars: &[],
    });
}

/// A product cut along `k` has the bits of the whole one.
#[test]
fn matmul_add_goes_on_with_the_sums() {
    let src = include_str!("graphs/matmul_add.fgir");
    let g = text::parse(src).unwrap();
    let mut env = Env::<f32>::new(&g, 3);
    env.set(&g, "c", Tensor::new(vec![7, 9], vec![0.5; 63]))
        .unwrap();
    let out = eval_graph(&g, &mut env).unwrap();
    let [whole, cut, added, ..] = &out[..] else {
        panic!("{} outputs", out.len())
    };
    assert_eq!(cut, whole);
    assert_ne!(added, whole);
    let case = Case {
        name: "matmul_add",
        src,
        steps: 2,
        seed: 3,
        int_bounds: &[],
        scalars: &[],
    };
    check(case);
}

#[test]
fn large_gemm_and_parallel_loops() {
    check(Case {
        name: "big",
        src: include_str!("graphs/big.fgir"),
        steps: 1,
        seed: 9,
        int_bounds: &[],
        scalars: &[],
    });
}

#[test]
fn wide_gemm() {
    check(Case {
        name: "wide",
        src: include_str!("graphs/wide.fgir"),
        steps: 1,
        seed: 9,
        int_bounds: &[],
        scalars: &[],
    });
}

#[test]
fn elementwise_broadcast_cast_iota() {
    check(Case {
        name: "elementwise",
        src: include_str!("graphs/elementwise.fgir"),
        steps: 2,
        seed: 2,
        int_bounds: &[],
        scalars: &[("s", -1.5)],
    });
}

#[test]
fn reductions() {
    check(Case {
        name: "reduce",
        src: include_str!("graphs/reduce.fgir"),
        steps: 2,
        seed: 3,
        int_bounds: &[],
        scalars: &[],
    });
}

/// A sum over the leading axes of a product adds each column in the order
/// of the interpreter.
#[test]
fn column_sums_of_products() {
    let src = "input x: f32[6,5,7]\ninput w: f32[7]\n%x = input(x) : f32[6,5,7]\n\
               %w = input(w) : f32[7]\n%b = broadcast(%w) : f32[6,5,7]\n\
               %m = mul(%x, %b) : f32[6,5,7]\n%s = reduce_sum(%m, axes=[0,1]) : f32[7]\n\
               output s = %s\n";
    same_bits_each_step("column_sums", &text::parse(src).unwrap(), 1, &[]);
}

#[test]
fn softmax_and_causal_mask() {
    check(Case {
        name: "softmax",
        src: include_str!("graphs/softmax.fgir"),
        steps: 2,
        seed: 4,
        int_bounds: &[],
        scalars: &[],
    });
}

#[test]
fn softmax_xent_with_padding() {
    check(Case {
        name: "xent",
        src: include_str!("graphs/xent.fgir"),
        steps: 3,
        seed: 5,
        int_bounds: &[("tgt", 5)],
        scalars: &[],
    });
}

/// The gradient of a cross entropy keeps its exps in its output between
/// two passes. That output is f32 also when the logits are stored in f16
/// or bf16, so no exp is rounded and the interpreter's bits come out.
#[test]
fn softmax_xent_gradient_of_narrow_logits() {
    check(Case {
        name: "xent_narrow",
        src: include_str!("graphs/xent_narrow.fgir"),
        steps: 3,
        seed: 5,
        int_bounds: &[("tgt", 5)],
        scalars: &[],
    });
}

/// Long rows of widely spread logits, whose softmax sums lose their small
/// terms unless both backends add them in f64.
#[test]
fn softmax_xent_long_rows() {
    check(Case {
        name: "xent_long",
        src: include_str!("graphs/xent_long.fgir"),
        steps: 1,
        seed: 7,
        int_bounds: &[("tgt", 50000)],
        scalars: &[],
    });
}

/// Weights stored in q8 and q4 give the interpreter's bits with the
/// portable GEMM, from the same initial codes and scales: matmuls that read
/// them as B, transposed and as stored, with few rows of C and with many,
/// one large enough to split over threads, a layer of a stacked param, a
/// gather, an elementwise op and an output of their values.
#[test]
fn quantized_weights() {
    check(Case {
        name: "quant",
        src: include_str!("graphs/quant.fgir"),
        steps: 2,
        seed: 3,
        int_bounds: &[("idx", 7)],
        scalars: &[],
    });
}

/// Weights stored in ternary, read in the same ways.
#[test]
fn ternary_weights() {
    check(Case {
        name: "ternary",
        src: include_str!("graphs/ternary.fgir"),
        steps: 2,
        seed: 3,
        int_bounds: &[("idx", 24), ("pick", 5)],
        scalars: &[],
    });
}

/// With a CBLAS library the dot products of q8 and of f32 weights use
/// AVX2 where the compiler has it. They give the same bytes as the plain C.
#[test]
#[cfg(target_arch = "x86_64")]
fn dot_products_have_the_same_bits_with_avx2() {
    let Some(lib) = cblas().filter(|_| have_cc()) else {
        return;
    };
    if !std::arch::is_x86_feature_detected!("avx2") {
        eprintln!("avx2: skipped, this CPU has no AVX2");
        return;
    }
    let graphs = [
        ("q8_avx2", include_str!("graphs/quant.fgir")),
        ("ternary_avx2", include_str!("graphs/ternary.fgir")),
        ("f32_avx2", include_str!("graphs/few_rows.fgir")),
    ];
    for (name, src) in graphs {
        let g = text::parse(src).unwrap();
        let mut p = schedule(&g).unwrap();
        frugl_plan::update_in_place(&mut p);
        let layout = frugl_plan::plan(&p).layout;
        let opts = support::options(name);
        let dir = std::env::temp_dir().join(format!("frugl-c-{}-{name}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        for (file, text) in &emit(&p, &layout, &opts).unwrap().files {
            std::fs::write(dir.join(file), text).unwrap();
        }
        std::fs::write(dir.join("feed.bin"), random_feed(&g, 2, 5, &[])).unwrap();
        let _slot = slot();
        let sources = [format!("{name}.c"), format!("{name}_main.c")];
        let sources = [sources[0].as_str(), sources[1].as_str()];
        build_model(&dir, &[], &sources, "plain", &lib);
        build_model(&dir, &["-mavx2"], &sources, "avx2", &lib);
        let plain = dump_of(&dir, "plain", 2, Some(1));
        assert!(
            dump_of(&dir, "avx2", 2, Some(1)) == plain,
            "{name}: a build with AVX2 gives different results than one without"
        );
        std::fs::remove_dir_all(&dir).unwrap();
    }
}

/// Weights stored in f16 give the interpreter's bits with the portable
/// GEMM, which reads a copy of them in f32: matmuls that read them as B,
/// a layer of a stacked param, a gather, an elementwise op and an output
/// of their values.
#[test]
fn f16_weights() {
    check(Case {
        name: "f16_weights",
        src: include_str!("graphs/f16_weights.fgir"),
        steps: 2,
        seed: 3,
        int_bounds: &[("idx", 7)],
        scalars: &[],
    });
}

/// A param of f16 with its values in the graph: the C has the bits of each
/// in a table, rounded to nearest even as the interpreter rounds. The values
/// are ties, the largest f16, one that rounds to infinity and a few below
/// the smallest normal f16.
#[test]
fn f16_values_in_the_graph() {
    let src = "param p: f16[2,8] = [1.5, -0.1, 1.00048828125, 1.00146484375, \
        65504.0, 65519.0, -65520.0, 6.1e-5, 6.0975551605224609e-5, 5.9604644775390625e-8, \
        2.98023223876953125e-8, 8.94069671630859375e-8, -3.1e-8, 1e-9, 0.0, -2.0]\ninput x: f32[2,8]\n\
        %p = param(p) : f16[2,8]\n%y = cast(%p) : f32[2,8]\n\
        %x = input(x) : f32[2,8]\n%z = add(%x, %y) : f32[2,8]\noutput y = %y\noutput z = %z\n";
    same_bits_each_step("f16_values", &text::parse(src).unwrap(), 1, &[]);
}

/// An output that is also the new value of a param keeps its buffer.
#[test]
fn an_updated_param_is_an_output_too() {
    let src = "param p: f32[4] = [1.0, 2.0, 3.0, 4.0]\ninput x: f32[4]\n\
        %p = param(p) : f32[4]\n%x = input(x) : f32[4]\n%q = sub(%p, %x) : f32[4]\n\
        output new = %q\nupdate p = %q\n";
    same_bits_each_step("new_param", &text::parse(src).unwrap(), 3, &[]);
}

/// The step function cannot take a word of C, two equal names or one of its
/// own names, such as `in_`.
#[test]
fn inputs_that_need_another_name_in_c() {
    let src = "input int: f32[2]\ninput in_: f32[2]\ninput a.b: f32[2]\ninput a_b: f32[2]\n\
        %i = input(int) : f32[2]\n%x = input(in_) : f32[2]\n%a = input(a.b) : f32[2]\n\
        %b = input(a_b) : f32[2]\n%p = div(%i, %x) : f32[2]\n%q = sub(%a, %b) : f32[2]\n\
        %y = mul(%p, %q) : f32[2]\noutput y = %y\n";
    same_bits_each_step("input_names", &text::parse(src).unwrap(), 1, &[]);
}

/// Values may have any name: a keyword, a macro of a header or one that the
/// generated code uses itself.
#[test]
fn values_with_names_of_c() {
    let src = include_str!("graphs/names.fgir");
    let scalars = [("EOF", 0.5), ("a.b", 2.0), ("a_b", 3.0)];
    same_bits_each_step("c_names", &text::parse(src).unwrap(), 1, &scalars);
}

/// A pad of a scalar, the gradient of a slice of one, is the scalar.
#[test]
fn pad_of_a_scalar() {
    let src = "input x: f32[]\n%x = input(x) : f32[]\n%n = neg(%x) : f32[]\n\
        %p = pad(%n, start=[]) : f32[]\n%y = add(%p, %x) : f32[]\n\
        output y = %y\n";
    same_bits_each_step("scalar_pad", &text::parse(src).unwrap(), 1, &[]);
}

/// A table of one matrix leaves nothing to pick, but its indices are
/// still checked.
#[test]
fn matmuls_pick_their_b_from_a_table_of_one() {
    check(Case {
        name: "picked_one",
        src: "param t: f32[1,4,2] = normal(1.0)\ninput x: f32[3,1,2]\ninput idx: i32[3]\n\
                %t = param(t) : f32[1,4,2]\n%idx = input(idx) : i32[3]\n\
                %g = gather(%t, %idx, axis=0) : f32[3,4,2]\n%x = input(x) : f32[3,1,2]\n\
                %y = matmul(%x, %g, tb) : f32[3,1,4]\noutput y = %y\n",
        steps: 2,
        seed: 9,
        int_bounds: &[("idx", 1)],
        scalars: &[],
    });
}

/// Matmuls that read matrices gathered from a table as B give the
/// interpreter's bits with the portable GEMM, and no kernel copies the
/// matrices.
#[test]
fn matmuls_pick_their_b_from_a_table() {
    let src = include_str!("graphs/picked.fgir");
    let p = schedule(&text::parse(src).unwrap()).unwrap();
    assert!(p.kernels.iter().all(|k| !k.label.starts_with("gather")));
    check(Case {
        name: "picked",
        src,
        steps: 2,
        seed: 9,
        int_bounds: &[("idx", 5), ("idxp", 5), ("one", 5), ("idxw", 3)],
        scalars: &[],
    });
}

#[test]
fn gather_and_scatter_add() {
    check(Case {
        name: "gather",
        src: include_str!("graphs/gather.fgir"),
        steps: 4,
        seed: 6,
        int_bounds: &[("idx", 5), ("idx1", 4)],
        scalars: &[("lr", 0.25)],
    });
}

#[test]
fn scatter_add_into_an_accumulator() {
    check(Case {
        name: "scatter_acc",
        src: include_str!("graphs/scatter_acc.fgir"),
        steps: 4,
        seed: 8,
        int_bounds: &[("idx", 5), ("idx1", 4)],
        scalars: &[("lr", 0.25)],
    });
}

#[test]
fn put_along_axis() {
    check(Case {
        name: "put",
        src: include_str!("graphs/put.fgir"),
        steps: 4,
        seed: 9,
        int_bounds: &[("pos", 5), ("at", 4)],
        scalars: &[],
    });
}

/// The put writes its state in place and the other state gets the same value.
#[test]
fn two_states_take_the_value_of_one_put() {
    check(Case {
        name: "put_twice",
        src: "state a: f32[2,3] = zeros\nstate b: f32[2,3] = zeros\n\
              input at: i32[2,1]\ninput v: f32[2,1]\n\
              %a = state(a) : f32[2,3]\n%at = input(at) : i32[2,1]\n\
              %v = input(v) : f32[2,1]\n\
              %n = put_along_axis(%a, %at, %v, axis=1) : f32[2,3]\n\
              update a = %n\nupdate b = %n\n",
        steps: 3,
        seed: 0,
        int_bounds: &[("at", 3)],
        scalars: &[],
    });
}

/// The kernel of a pad stores zeros before it reads, so it cannot write
/// over what it pads, even if nothing is added around it.
#[test]
fn a_pad_of_nothing_keeps_its_param() {
    check(Case {
        name: "pad_nothing",
        src: "param w: f32[2,3] = normal(1.0)\ninput x: f32[2,3]\n\
              %w = param(w) : f32[2,3]\n%x = input(x) : f32[2,3]\n\
              %n = pad(%w, start=[0,0]) : f32[2,3]\noutput x = %x\nupdate w = %n\n",
        steps: 1,
        seed: 0,
        int_bounds: &[],
        scalars: &[],
    });
}

/// Dropout at a fixed step, like every other op.
#[test]
fn dropout_at_one_step() {
    check(Case {
        name: "dropout_fixed",
        src: include_str!("graphs/dropout.fgir"),
        steps: 2,
        seed: 10,
        int_bounds: &[],
        scalars: &[("t", 5.0), ("r", 3.0)],
    });
}

/// Runs a program where a kernel computes the new value of `w` and another
/// one computes a value from `%h`, which dies there. `body` computes `$n`
/// from other elements of `$` than the one it stores, both f32[8,8]. So
/// neither may be written over what it is computed from, in the planner's
/// `update_in_place` or its `takes_over`.
fn check_moved(name: &'static str, body: &str) {
    let [w, h] = ["%w", "%h"].map(|v| body.replace('$', v));
    let src = format!(
        "param w: f32[8,8] = normal(1.0)\ninput x: f32[8,8]\ninput idx: i32[8]\n\
         %w = param(w) : f32[8,8]\n%x = input(x) : f32[8,8]\n\
         %idx = input(idx) : i32[8]\n{w}\
         %h = matmul(%x, %x) : f32[8,8]\n{h}\
         %z = matmul(%hn, %x) : f32[8,8]\noutput z = %z\nupdate w = %wn\n"
    );
    // The two matmuls, the two bodies and the copy of `%wn` into `w`. With
    // a copy of what a body reads there would be nothing to get wrong.
    let p = schedule(&text::parse(&src).unwrap()).unwrap();
    assert_eq!(p.kernels.len(), 5, "{name}");
    check(Case {
        name,
        src: Box::leak(src.into_boxed_str()),
        steps: 3,
        seed: 0,
        int_bounds: &[("idx", 8)],
        scalars: &[],
    });
}

#[test]
fn a_value_is_not_written_over_while_a_slice_of_it_is_read() {
    let body = "$s = slice($, start=[0,0], end=[1,8]) : f32[1,8]\n\
                $b = broadcast($s) : f32[8,8]\n\
                $n = sub($, $b) : f32[8,8]\n";
    check_moved("over_slice", body);
}

#[test]
fn a_value_is_not_written_over_while_it_is_read_transposed() {
    let body = "$t = permute($, perm=[1,0]) : f32[8,8]\n\
                $n = sub($, $t) : f32[8,8]\n";
    check_moved("over_transposed", body);
}

#[test]
fn a_value_is_not_written_over_while_it_is_read_through_a_reshape() {
    let body = "$r = reshape($) : f32[2,4,8]\n\
                $s = slice($r, start=[0,0,0], end=[1,4,8]) : f32[1,4,8]\n\
                $b = broadcast($s) : f32[2,4,8]\n\
                $d = sub($r, $b) : f32[2,4,8]\n\
                $n = reshape($d) : f32[8,8]\n";
    check_moved("over_reshaped", body);
}

#[test]
fn a_value_is_not_written_over_while_it_is_read_by_index() {
    let body = "$n = gather($, %idx, axis=0) : f32[8,8]\n";
    check_moved("over_indexed", body);
}

#[test]
fn slice_pad_permute_reshape() {
    check(Case {
        name: "views",
        src: include_str!("graphs/views.fgir"),
        steps: 1,
        seed: 8,
        int_bounds: &[],
        scalars: &[],
    });
}

/// A softmax that writes over the memory of its input gets both buffers
/// through one pointer. With two `restrict` pointers a compiler may move a
/// store before a load of the same memory, which no run shows for sure. A
/// softmax that reads its input transposed has memory of its own.
#[test]
fn buffers_that_share_memory_are_not_restrict() {
    for (arg, shared) in [("%h", true), ("%t", false)] {
        let src = format!(
            "input x: f32[64,64]\n%x = input(x) : f32[64,64]\n\
             %h = matmul(%x, %x) : f32[64,64]\n\
             %t = permute(%h, perm=[1,0]) : f32[64,64]\n\
             %p = softmax({arg}) : f32[64,64]\n\
             %y = matmul(%p, %x) : f32[64,64]\n\
             output y = %y\n"
        );
        let p = schedule(&text::parse(&src).unwrap()).unwrap();
        let layout = frugl_plan::plan(&p).layout;
        let opts = Options::named("shared");
        let files = emit(&p, &layout, &opts).unwrap().files;
        let loops: Vec<&str> = (files.iter().flat_map(|f| f.1.lines()))
            .filter(|l| l.starts_with("FRUGL_KERNEL void") && l.contains("_loops("))
            .collect();
        assert_eq!(loops.len(), 1, "{arg}");
        assert_eq!(loops[0].contains("uint8_t *g0"), shared, "{}", loops[0]);
        assert_eq!(loops[0].contains("restrict"), !shared, "{}", loops[0]);
    }
}

/// The scans of `decay_mul` and `decay_solve` give the interpreter's bits,
/// with the rows of the state of 16 by 16 values run four at a time.
#[test]
fn decay_scans() {
    let g = text::parse(include_str!("graphs/decay.fgir")).unwrap();
    let p = schedule(&g).unwrap();
    let opts = Options::named("decay");
    let c = emit(&p, &Layout::no_reuse(&p), &opts).unwrap();
    let c: String = c.files.iter().map(|f| f.1.as_str()).collect();
    assert!(c.contains(" += 4) {"), "no rows run together");
    let out = same_bits_each_step("decay", &g, 2, &[]);
    // A state closer to 0 than TINY is 0, not one of the subnormal numbers that
    // many processors are slow with.
    let (_, fade) = out[0].iter().find(|(n, _)| n == "fade").unwrap();
    let last = fade.iter().rposition(|x| *x != 0.0).unwrap();
    assert_eq!(last / 2, (100.0 * 2f64.ln() / 0.5) as usize);
    assert!(fade[last] >= frugl_ir::TINY.into());
}

/// A training step through convolutions, forward and backward, gives the
/// interpreter's bits.
#[test]
fn conv2d_trains_like_the_interpreter() {
    let fwd = text::parse(include_str!("graphs/conv2d.fgir")).unwrap();
    let g = build_step(&fwd, "loss", Optimizer::Sgd).unwrap().graph;
    same_bits_each_step("conv2d", &g, 3, &[("lr", 1e-4)]);
}

/// And with sizes at which the C splits a convolution: between threads, into
/// blocks of 256 rows and 256 places, by channel and by the classes of a stride.
/// The planes of the last one are too large for the memory of a thread. The bits
/// depend on neither the width of the vectors nor whether the C unfolds images.
#[test]
fn conv2d_in_blocks_has_the_interpreters_bits() {
    let sizes = [
        ([2, 40, 19, 20], [6, 40, 3, 3], 1),
        ([3, 5, 37, 40], [70, 5, 4, 4], 2),
        ([1, 270, 34, 36], [70, 270, 4, 2], 2),
        ([2, 3, 11, 13], [4, 3, 1, 2], 3),
        ([1, 2, 9, 7], [3, 2, 9, 7], 4),
        ([1, 5, 50, 52], [20, 5, 4, 3], 1),
        ([1, 5, 100, 52], [20, 5, 4, 3], 2),
        ([1, 3, 12, 300], [30, 3, 3, 3], 1),
        ([1, 2, 3, 40000], [3, 2, 2, 2], 1),
    ];
    #[cfg_attr(not(target_arch = "x86_64"), allow(unused_mut))]
    let mut builds = vec![
        vec![],
        vec!["-DFRUGL_CONV_GEMM"],
        vec!["-DFRUGL_NO_THREADS"],
    ];
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") {
            builds.push(vec!["-mavx2", "-mfma", "-ffp-contract=off"]);
        }
        if is_x86_feature_detected!("avx512f") {
            builds.push(vec!["-mavx512f", "-mfma", "-ffp-contract=off"]);
        }
    }
    let builds = &builds;
    let step = &|i: usize, (x, w, stride): ([usize; 4], [usize; 4], usize)| {
        let y = [
            x[0],
            w[0],
            (x[2] - w[2]) / stride + 1,
            (x[3] - w[3]) / stride + 1,
        ];
        let src = format!(
            "param x: f32{x:?} = normal(0.5)\nparam w: f32{w:?} = normal(0.5)\n\
             %x = param(x) : f32{x:?}\n%w = param(w) : f32{w:?}\n\
             %y = conv2d(%x, %w, stride={stride}) : f32{y:?}\n\
             %yy = mul(%y, %y) : f32{y:?}\n\
             %loss = reduce_sum(%yy, axes=[0,1,2,3]) : f32[]\noutput loss = %loss\n"
        );
        let fwd = text::parse(&src).unwrap();
        let g = build_step(&fwd, "loss", Optimizer::Sgd).unwrap().graph;
        same_bits_in(builds, &format!("conv{i}"), &g, 1, &[("lr", 1e-4)]);
    };
    std::thread::scope(|s| {
        for (i, size) in sizes.into_iter().enumerate() {
            s.spawn(move || step(i, size));
        }
    });
}

/// The gradient of a param that both branches of a `where` read, as a step
/// with a budget computes it. With the flags of `frugl train`, GCC 13 dropped
/// the part of one branch for a CPU with AVX-512.
#[test]
fn both_branches_of_a_where_add_up() {
    let src = "input x: f32[40]\ninput y: f32[40]\ninput dy: f32[1]\n\
               %x = input(x) : f32[40]\n%y = input(y) : f32[40]\n\
               %dy = input(dy) : f32[1]\n%d = broadcast(%dy) : f32[40]\n\
               %zero = const(0.0) : f32[40]\n%c = gt(%x, %y) : bool[40]\n\
               %a = where(%c, %d, %zero) : f32[40]\n\
               %b = where(%c, %zero, %d) : f32[40]\n\
               %dp = add(%a, %b) : f32[40]\noutput dp = %dp\n";
    let native = vec!["-march=native", "-ffp-contract=off"];
    let g = text::parse(src).unwrap();
    same_bits_in(&[vec![], native], "where", &g, 1, &[]);
}

/// Sums of outputs next to each other are computed at the same time, each in the
/// order of the interpreter: of planes a step apart and of values side by side,
/// from loops that join and that do not, alone and with threads.
#[test]
fn sums_side_by_side_have_the_interpreters_bits() {
    let src = "param y: f32[6,16,8,32] = normal(0.5)\ninput x: f32[6,16,8,32]\n\
               %x = input(x) : f32[6,16,8,32]\n%y = param(y) : f32[6,16,8,32]\n\
               %xy = mul(%x, %y) : f32[6,16,8,32]\n\
               %xx = mul(%x, %x) : f32[6,16,8,32]\n%yy = mul(%y, %y) : f32[6,16,8,32]\n\
               %yx = sub(%y, %x) : f32[6,16,8,32]\n\
               %planes = reduce_sum(%xy, axes=[0,2,3]) : f32[16]\n\
               %pixels = reduce_sum(%xx, axes=[1]) : f32[6,8,32]\n\
               %rows = reduce_sum(%x, axes=[3]) : f32[6,16,8]\n\
               %images = reduce_sum(%yy, axes=[0]) : f32[16,8,32]\n\
               %columns = reduce_sum(%y, axes=[0,1,2]) : f32[32]\n\
               %mixed = reduce_sum(%yx, axes=[0,2]) : f32[16,32]\n\
               output planes = %planes\noutput pixels = %pixels\noutput rows = %rows\n\
               output images = %images\noutput columns = %columns\noutput mixed = %mixed\n";
    let g = text::parse(src).unwrap();
    let p = schedule(&g).unwrap();
    let opts = Options::named("sums");
    let files = emit(&p, &frugl_plan::plan(&p).layout, &opts).unwrap().files;
    let c = &files.iter().find(|f| f.0 == "sums.c").unwrap().1;
    for sums in ["[8] = {0.0f}", "[256] = {0.0f}"] {
        assert!(c.contains(sums), "no {sums}");
    }
    // `rows` has short sums, which run one after the other.
    assert_eq!(c.matches("[8] = {0.0f}").count(), 1);
    let builds = [vec![], vec!["-O3"], vec!["-DFRUGL_NO_THREADS"]];
    same_bits_in(&builds, "sums", &g, 1, &[]);
}

/// So does a step of `examples/cnn` on two pictures.
#[test]
fn cnn_example_trains_like_the_interpreter() {
    let batch = "const B = 32;";
    let src = include_str!("../../../examples/cnn/cnn.frugl");
    assert!(src.contains(batch), "cnn.frugl no longer has `{batch}`");
    let m = frugl_front::compile(&src.replacen(batch, "const B = 2;", 1)).unwrap();
    let g = build_step(&m.graph, "loss", Optimizer::Sgd).unwrap().graph;
    let case = Case {
        name: "cnn",
        src: Box::leak(text::print(&g).into_boxed_str()),
        steps: 2,
        seed: 1,
        int_bounds: &[("idx", 29), ("tgt", 29)],
        scalars: &[("lr", 0.01)],
    };
    check(case);
}

/// tanh is frugl's own function in the C runtime and in the interpreter:
/// both give the same bits for small, middle and large operands.
#[test]
fn tanh_has_the_interpreters_bits() {
    let g = text::parse(include_str!("graphs/tanh.fgir")).unwrap();
    let outs = same_bits_each_step("tanh", &g, 2, &[]);
    // The operands reach both formulas and the results stay in [-1, 1].
    let all = |name: &str| {
        let o = outs[0].iter().find(|o| o.0 == name).unwrap();
        o.1.clone()
    };
    assert!(all("t4").iter().any(|v| v.abs() == 1.0));
    assert!(all("t1").iter().all(|v| v.abs() < 1e-5));
    assert!(all("t3").iter().all(|v| v.abs() <= 1.0));
}

/// Powers and their gradients have the interpreter's bits, whether the C
/// compiler knows the exponent or reads it from a buffer (`w`). It makes a
/// product of an exponent of 2 that it knows and a division of one of -1,
/// whose last bit can differ from that of `powf`. The C is compiled with the
/// flags of a real step: without them Clang on macOS makes a square root of an
/// exponent of 0.5.
#[test]
fn powers_have_the_interpreters_bits() {
    const N: usize = 1 << 16;
    let mut src = format!(
        "param x: f32[{N}] = normal(1.0)\nparam w: f32[1] = ones\n\
         %x = param(x) : f32[{N}]\n%w = param(w) : f32[1]\n\
         %half = const(0.5) : f32[{N}]\n%abs = abs(%x) : f32[{N}]\n\
         %base = add(%abs, %half) : f32[{N}]\n"
    );
    let exponents = ["3.0", "2.0", "1.0", "0.0", "-1.0", "-2.0", "0.5"];
    let mut sum = String::from("%base");
    for (i, z) in exponents.iter().enumerate() {
        src += &format!(
            "%z{i} = const({z}) : f32[{N}]\n%p{i} = pow(%base, %z{i}) : f32[{N}]\n\
             %s{i} = add({sum}, %p{i}) : f32[{N}]\n\
             %c{i} = const({z}) : f32[1]\n%m{i} = mul(%w, %c{i}) : f32[1]\n\
             %v{i} = broadcast(%m{i}) : f32[{N}]\n\
             %q{i} = pow(%base, %v{i}) : f32[{N}]\n%t{i} = add(%s{i}, %q{i}) : f32[{N}]\n\
             output p{i} = %p{i}\noutput q{i} = %q{i}\n"
        );
        sum = format!("%t{i}");
    }
    src += &format!("%loss = reduce_sum({sum}, axes=[0]) : f32[]\noutput loss = %loss\n");
    let fwd = text::parse(&src).unwrap();
    let g = build_step(&fwd, "loss", Optimizer::Sgd).unwrap().graph;
    same_bits_in(&[step_flags()], "powers", &g, 1, &[("lr", 1e-2)]);
}

/// A training step through concats, forward and backward, gives the
/// interpreter's bits.
#[test]
fn concat_trains_like_the_interpreter() {
    let fwd = text::parse(include_str!("graphs/concat.fgir")).unwrap();
    let g = build_step(&fwd, "loss", Optimizer::Sgd).unwrap().graph;
    same_bits_each_step("concat", &g, 3, &[("lr", 0.01)]);
}

#[test]
fn a_pass_reads_what_the_pass_before_it_read() {
    let case = Case {
        name: "half_read",
        src: include_str!("graphs/half_read.fgir"),
        steps: 2,
        seed: 1,
        int_bounds: &[],
        scalars: &[],
    };
    check(case);
}

/// A training step whose gradients add pads gives the interpreter's bits.
/// Each add computes the pads it reads in its own kernel, zeros included.
#[test]
fn pad_sums_train_like_the_interpreter() {
    let fwd = text::parse(include_str!("graphs/pad_sum.fgir")).unwrap();
    let g = build_step(&fwd, "loss", Optimizer::Sgd).unwrap().graph;
    let p = schedule(&g).unwrap();
    assert!(p.kernels.iter().all(|k| !k.label.starts_with("pad ")));
    same_bits_each_step("pad_sum", &g, 3, &[("lr", 0.01)]);
}

/// examples/tiny differentiated twice, with random vectors as inputs: the
/// product of the Hessian of its loss with a vector, and the gradient
/// through its first AdamW step, where the update of the padding rows of the
/// embedding takes the root of 0.
fn tiny_twice() -> [(&'static str, Graph); 2] {
    let m = frugl_front::compile(include_str!("../../../examples/tiny/tiny.frugl")).unwrap();
    let vector = |g: &mut Graph, name: &str, ty: &TensorType| {
        let v = g.add_input(&format!("vec.{name}"), ty.clone());
        g.op(Op::Input(v), &[])
    };

    let mut h = split_params(&m.graph);
    let parent = |p: &ParamInfo| match p.source {
        ParamSource::Slice { parent, .. } => Some(parent),
        ParamSource::Init(_) => None,
    };
    let parents: Vec<u32> = h.params.iter().filter_map(parent).collect();
    let (mut wrt, mut v) = (Vec::new(), Vec::new());
    for (i, p) in h.params.clone().iter().enumerate() {
        if !parents.contains(&(i as u32)) {
            wrt.push(Leaf::Param(i as u32));
            v.push(vector(&mut h, &p.name, &p.ty));
        }
    }
    let loss = h.output("loss").unwrap();
    for (w, d) in wrt.iter().zip(hvp(&mut h, loss, &wrt, &v).unwrap()) {
        let name = format!("hv.{}", h.leaf_name(*w).unwrap());
        h.add_output(&name, d.unwrap());
    }

    let (mut s, _) = tiny_step();
    let wte = s.lookup("wte").unwrap();
    let update = |u: &&Update| matches!(u.target, Persistent::Param(p) if Leaf::Param(p) == wte);
    let new = s.updates.iter().find(update).unwrap().value;
    let ty = s.ty(new).clone();
    let v = vector(&mut s, "wte", &ty);
    let wrt = [wte, s.lookup("lr").unwrap()];
    let d = vjp(&mut s, new, v, &wrt).unwrap();
    s.add_output("d.wte", d[0].unwrap());
    s.add_output("d.lr", d[1].unwrap());

    [("tiny_hvp", h), ("tiny_meta", s)]
}

/// Second derivatives have the interpreter's bits with the portable GEMM and
/// no NaN.
#[test]
fn second_derivatives_have_the_interpreters_bits() {
    for (name, g) in tiny_twice() {
        g.validate().unwrap();
        for (what, vals) in &same_bits_each_step(name, &g, 1, &[("lr", 3e-3)])[0] {
            assert!(vals.iter().all(|v| v.is_finite()), "{name}: {what}");
        }
    }
}

/// Runs a step of `badidx` with an out-of-range index and exits with 0 if
/// it failed and left the table as it was, as the interpreter does.
const BAD_STEP: &str = r#"#include "badidx.h"
#include <stdlib.h>

int main(void)
{
    static float before[20], src[24];
    int32_t idx[6] = {0, 1, 2, 3, 4, 5}, idx1[3] = {0, 1, 2};
    const void *inputs[] = {idx, idx1, src};
    float lr = 0.1f;
    int i;
    badidx_model *m = badidx_create(malloc(badidx_arena_bytes()), 0);
    for (i = 0; i < 24; i++)
        src[i] = 1.0f;
    memcpy(before, badidx_persistent_data(m, 0), sizeof before);
    badidx_step_v(m, inputs, &lr);
    return badidx_error(m) != FRUGL_ERR_INDEX ||
           memcmp(before, badidx_persistent_data(m, 0), sizeof before) != 0;
}
"#;

/// An index out of range fails a step on frugl's own kernels too, and no
/// kernel after the one that reads it runs.
#[test]
fn bad_indices_fail_a_step_on_own_kernels() {
    for src in [
        include_str!("graphs/gather.fgir"),
        include_str!("graphs/picked.fgir"),
    ] {
        let g = text::parse(src).unwrap();
        let p = schedule(&g).unwrap();
        let bytes = |b: &frugl_sched::BufferId| p.buffer(*b).bytes() as usize;
        let start = vec![0u8; p.persistent.iter().map(bytes).sum()];
        for (last, fails) in [(4.0, false), (5.0, true), (-1.0, true)] {
            let mut feed = Vec::new();
            for i in &g.inputs {
                let mut values = vec![1.0; i.ty.elems()];
                if i.name == "idx" {
                    *values.last_mut().unwrap() = last;
                }
                push_values(&mut feed, i.ty.dtype, &values);
            }
            for _ in &p.scalars {
                push_values(&mut feed, DType::F32, &[0.1]);
            }
            let layout = Layout::no_reuse(&p);
            for threads in [1, 3] {
                let (dump, done) = own::own_dump((&p, &layout), &start, &feed, 1, threads);
                assert_eq!(done.is_err(), fails, "{last}");
                assert!(!fails || dump.ends_with(&start), "{last}");
            }
        }
    }
}

/// An out-of-range gather index fails the step instead of reading outside
/// the table. The step stops before it updates the table.
#[test]
fn bad_index_fails_the_step() {
    if !have_cc() {
        eprintln!("bad_index: skipped, no `cc` found");
        return;
    }
    let g = text::parse(include_str!("graphs/gather.fgir")).unwrap();
    let p = schedule(&g).unwrap();
    let opts = support::options("badidx");
    let src = emit(&p, &Layout::no_reuse(&p), &opts).unwrap();
    let dir = std::env::temp_dir().join(format!("frugl-c-{}-badidx", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    for (file, text) in &src.files {
        std::fs::write(dir.join(file), text).unwrap();
    }
    // idx = [0, 1, 2, 3, 4, 5]: the last index is out of range for 5 rows.
    let mut feed = Vec::new();
    push_values(&mut feed, DType::I32, &[0.0, 1.0, 2.0, 3.0, 4.0, 5.0]);
    push_values(&mut feed, DType::I32, &[0.0, 1.0, 2.0]);
    push_values(&mut feed, DType::F32, &[0.0; 24]);
    push_values(&mut feed, DType::F32, &[0.1]);
    std::fs::write(dir.join("feed.bin"), &feed).unwrap();
    let _slot = slot();
    build_model(
        &dir,
        &[],
        &["badidx.c", "badidx_main.c"],
        "badidx",
        &GemmLib::Portable,
    );
    let out = Command::new(dir.join("badidx"))
        .args(["--feed", "feed.bin"])
        .current_dir(&dir)
        .output()
        .unwrap();
    assert!(!out.status.success());
    assert!(String::from_utf8_lossy(&out.stderr).contains("failed with error 1"));
    std::fs::write(dir.join("bad_step.c"), BAD_STEP).unwrap();
    build_model(
        &dir,
        &[],
        &["badidx.c", "bad_step.c"],
        "bad_step",
        &GemmLib::Portable,
    );
    run(&mut Command::new(dir.join("bad_step")));
    std::fs::remove_dir_all(&dir).unwrap();
}

/// An out-of-range index of a matmul that picks its B from a table fails
/// the step instead of reading outside the table.
#[test]
fn bad_pick_fails_the_step() {
    if !have_cc() {
        eprintln!("badpick: skipped, no `cc` found");
        return;
    }
    let g = text::parse(include_str!("graphs/picked.fgir")).unwrap();
    let p = schedule(&g).unwrap();
    let opts = support::options("badpick");
    let src = emit(&p, &Layout::no_reuse(&p), &opts).unwrap();
    let dir = std::env::temp_dir().join(format!("frugl-c-{}-badpick", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    for (file, text) in &src.files {
        std::fs::write(dir.join(file), text).unwrap();
    }
    // The last index of `idx` is out of range for a table of 5 matrices.
    let mut feed = Vec::new();
    for i in &g.inputs {
        let values = match i.name.as_str() {
            "idx" => vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0],
            _ => vec![0.0; i.ty.elems()],
        };
        push_values(&mut feed, i.ty.dtype, &values);
    }
    std::fs::write(dir.join("feed.bin"), &feed).unwrap();
    let _slot = slot();
    build_model(
        &dir,
        &[],
        &["badpick.c", "badpick_main.c"],
        "badpick",
        &GemmLib::Portable,
    );
    let out = Command::new(dir.join("badpick"))
        .args(["--feed", "feed.bin"])
        .current_dir(&dir)
        .output()
        .unwrap();
    assert!(!out.status.success());
    assert!(String::from_utf8_lossy(&out.stderr).contains("failed with error 1"));
    std::fs::remove_dir_all(&dir).unwrap();
}

/// Only the mask of a KV cache lets a GEMM stop early. With one that is
/// close to it, every score that is read is computed.
#[test]
fn other_masks_read_all_scores() {
    let case = Case {
        name: "other_masks",
        src: include_str!("graphs/other_masks.fgir"),
        steps: 6,
        seed: 3,
        int_bounds: &[("id", 6), ("pos", 6), ("end", 6)],
        scalars: &[],
    };
    check(case);
}

/// The GEMMs of attention over a KV cache, as the model that generates the
/// next token runs it, stop at the filled positions and read each
/// key/value head where the cache holds it. With the portable GEMM the
/// results keep the interpreter's bits, the same as without the limits.
#[test]
fn kv_cache_attention_stops_at_the_filled_positions() {
    let src = include_str!("graphs/kv_attention.fgir");
    let case = || Case {
        name: "kv_attention",
        src,
        steps: 8,
        seed: 9,
        int_bounds: &[("pos", 8)],
        scalars: &[],
    };
    let g = text::parse(src).unwrap();
    let mut p = schedule(&g).unwrap();
    frugl_plan::update_in_place(&mut p);
    let layout = frugl_plan::plan(&p).layout;
    let gemms: Vec<&Gemm> = (p.kernels.iter())
        .filter_map(|k| match &k.body {
            KernelBody::Gemm(g) => Some(g),
            _ => None,
        })
        .collect();
    let limits: Vec<_> = (gemms.iter())
        .map(|g| (g.m, g.n_limit.is_some(), g.k_limit.is_some()))
        .collect();
    // The first half of the scores is an output, so all of it is computed.
    assert_eq!(
        limits,
        [(2, false, false), (2, true, false), (2, false, true)]
    );
    assert!(p.kernels.iter().all(|k| !k.label.starts_with("copy")));
    check(case());
    let case = case();
    if !have_cc() {
        return;
    }
    // The softmax stops at the filled positions too.
    let limited = |p: &KernelProgram| {
        let passes = p.kernels.iter().filter_map(|k| match &k.body {
            KernelBody::Loop(l) => Some(l.passes.iter().filter(|pass| pass.limit.is_some())),
            _ => None,
        });
        passes.flatten().count()
    };
    assert_eq!(limited(&p), 3);
    let mut full = p.clone();
    for k in &mut full.kernels {
        match &mut Arc::make_mut(k).body {
            KernelBody::Gemm(g) => (g.n_limit, g.k_limit) = (None, None),
            KernelBody::Loop(l) => l.passes.iter_mut().for_each(|pass| pass.limit = None),
            KernelBody::Conv(_)
            | KernelBody::Fetch(_)
            | KernelBody::Attention(_)
            | KernelBody::Masked(_) => {}
        }
    }
    same_dumps(
        "kv_limits",
        &g,
        case.steps,
        8,
        &[],
        [("limited", &p, &layout), ("full", &full, &layout)],
    );
    let mut rng = Rng(0x9E37_79B9 ^ case.seed.wrapping_add(1));
    let feeds: Vec<Feed> = (0..case.steps)
        .map(|_| gen_feed(&g, &case, &mut rng))
        .collect();
    let expect = reference(&g, &case, &feeds);
    let dir = std::env::temp_dir().join(format!("frugl-c-{}-kv_bits", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let opts = support::options("kv_bits");
    for (file, text) in &emit(&p, &layout, &opts).unwrap().files {
        if file == "kv_bits.c" {
            // Each pass of the softmax stops at the limit and the last one
            // stores the zeros past it.
            assert_eq!(text.matches(" = frugl_limit(").count(), 2 + 3);
            assert_eq!(text.matches("i4 = e2; i4 < 8; i4++").count(), 1);
            assert!(!text.contains("i4 = e0;") && !text.contains("i4 = e1;"));
        }
        std::fs::write(dir.join(file), text).unwrap();
    }
    let feed = dir.join("feed.bin");
    std::fs::write(&feed, feed_bytes(&g, &case, &feeds)).unwrap();
    let dump = {
        let _slot = slot();
        build_and_dump(
            &dir,
            "kv_bits",
            (&p, &layout),
            case.steps,
            case.seed,
            &[],
            &feed,
            GemmImpl::Portable,
        )
    };
    errors(
        &parse_dump(&p, &dump, case.steps),
        &expect,
        |what, i, cv, rv, _| {
            assert!(
                cv.to_bits() == rv.to_bits(),
                "{what}[{i}]: C {cv} vs interpreter {rv}"
            );
        },
    );
    std::fs::remove_dir_all(&dir).unwrap();
}

/// A NaN among the filled positions of a KV cache makes every place of the
/// softmax NaN in the interpreter. The C stops at the limit and stores
/// zeros past it without computing them, so there it gives 0. Without a
/// NaN the bits are the same, as the test above checks. Without a filled
/// position every place is NaN in both.
#[test]
fn a_nan_in_a_kv_cache_gives_zeros_past_the_filled_positions() {
    let src = include_str!("graphs/kv_softmax.fgir");
    let case = Case {
        name: "kv_softmax",
        src,
        steps: 3,
        seed: 3,
        int_bounds: &[("pos", 8)],
        scalars: &[],
    };
    let g = text::parse(src).unwrap();
    let mut p = schedule(&g).unwrap();
    frugl_plan::update_in_place(&mut p);
    let layout = frugl_plan::plan(&p).layout;
    let limited = p.kernels.iter().any(|k| match &k.body {
        KernelBody::Loop(l) => l.passes.iter().any(|pass| pass.limit.is_some()),
        _ => false,
    });
    assert!(limited, "the softmax has a limit");
    if !have_cc() {
        return;
    }
    // The first step has no NaN. The second has one at position 1 of 4.
    // The third has no filled position.
    let scores = |nan: bool| -> Vec<f64> {
        let at = |i: usize| {
            if nan && i == 1 {
                f64::NAN
            } else {
                i as f64 * 0.25
            }
        };
        (0..8).map(at).collect()
    };
    let feeds: Vec<Feed> = vec![
        vec![scores(false), vec![3.0]],
        vec![scores(true), vec![3.0]],
        vec![scores(false), vec![-1.0]],
    ];
    let expect = reference(&g, &case, &feeds);
    let dir = std::env::temp_dir().join(format!("frugl-c-{}-kv_softmax", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let opts = support::options("kv_softmax");
    for (file, text) in &emit(&p, &layout, &opts).unwrap().files {
        std::fs::write(dir.join(file), text).unwrap();
    }
    let feed = dir.join("feed.bin");
    std::fs::write(&feed, feed_bytes(&g, &case, &feeds)).unwrap();
    let dump = {
        let _slot = slot();
        build_and_dump(
            &dir,
            "kv_softmax",
            (&p, &layout),
            case.steps,
            case.seed,
            &[],
            &feed,
            GemmImpl::Portable,
        )
    };
    let mut seen = Vec::new();
    errors(
        &parse_dump(&p, &dump, case.steps),
        &expect,
        |_, i, cv, rv, _| seen.push((i, cv, rv)),
    );
    assert_eq!(seen.len(), 24, "three steps of 8 places");
    for (n, &(i, cv, rv)) in seen.iter().enumerate() {
        match (n / 8, i < 4) {
            (0, _) => assert!(cv.to_bits() == rv.to_bits(), "[{i}]: {cv} vs {rv}"),
            (1, false) => assert!(cv == 0.0 && rv.is_nan(), "[{i}]: {cv} vs {rv}"),
            _ => assert!(cv.is_nan() && rv.is_nan(), "[{i}]: {cv} vs {rv}"),
        }
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

/// Runs both `builds`, programs of `g` with their layouts, with the
/// portable GEMM on the same inputs and requires identical dumps. Every
/// i32 input takes values below `int_bound`.
fn same_dumps(
    name: &str,
    g: &Graph,
    steps: usize,
    int_bound: u64,
    scalars: &[(&str, f64)],
    builds: [(&str, &KernelProgram, &Layout); 2],
) {
    let dir = std::env::temp_dir().join(format!("frugl-c-{}-{name}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let feed_path = dir.join("feed.bin");
    std::fs::write(&feed_path, random_feed(g, steps, int_bound, scalars)).unwrap();
    let mut dumps = Vec::new();
    for (tag, p, layout) in builds {
        let n = format!("{name}_{tag}");
        let opts = support::options(&n);
        for (file, text) in &emit(p, layout, &opts).unwrap().files {
            std::fs::write(dir.join(file), text).unwrap();
        }
        let _slot = slot();
        dumps.push(build_and_dump(
            &dir,
            &n,
            (p, layout),
            steps,
            1,
            scalars,
            &feed_path,
            GemmImpl::Portable,
        ));
    }
    assert!(
        dumps[0] == dumps[1],
        "{name}: {} and {} give different results",
        builds[0].0,
        builds[1].0
    );
    std::fs::remove_dir_all(&dir).unwrap();
}

/// Builds `g` with in-place updates and the planned layout, and as
/// scheduled with [`Layout::no_reuse`], and requires identical dumps.
fn planned_matches_no_reuse(
    name: &str,
    g: &Graph,
    steps: usize,
    int_bound: u64,
    scalars: &[(&str, f64)],
) {
    if !have_cc() {
        eprintln!("{name}: skipped, no `cc` found");
        return;
    }
    let p = schedule(g).unwrap();
    let mut in_place = p.clone();
    let updates = frugl_plan::update_in_place(&mut in_place);
    assert_eq!(updates.done, updates.total);
    let planned = frugl_plan::plan(&in_place).layout;
    frugl_plan::verify(&in_place, &planned).unwrap();
    let no_reuse = Layout::no_reuse(&p);
    assert!(planned.transient_bytes < no_reuse.transient_bytes);
    same_dumps(
        name,
        g,
        steps,
        int_bound,
        scalars,
        [
            ("planned", &in_place, &planned),
            ("no_reuse", &p, &no_reuse),
        ],
    );
    eprintln!(
        "{name}: {steps} steps bit-identical, transient {} bytes planned, {} without reuse",
        planned.transient_bytes, no_reuse.transient_bytes
    );
}

#[test]
fn planned_layout_is_bit_identical_to_no_reuse() {
    let mlp = text::parse(include_str!("../../../docs/compiler/mlp.fgir")).unwrap();
    planned_matches_no_reuse("mlp_plan", &mlp, 4, 1, &[("lr", 0.1)]);
    let softmax = text::parse(include_str!("graphs/softmax.fgir")).unwrap();
    planned_matches_no_reuse("softmax_plan", &softmax, 2, 1, &[]);
    let split = text::parse(include_str!("graphs/split_momentum.fgir")).unwrap();
    planned_matches_no_reuse("split_plan", &split, 3, 1, &[("lr", 0.1), ("mu", 0.9)]);
    planned_matches_no_reuse("losses_plan", &losses_step(), 3, 37, &[("lr", 0.1)]);

    let (tiny, classes) = tiny_step();
    planned_matches_no_reuse(
        "tiny_gpt_plan",
        &tiny,
        3,
        classes,
        &[("lr", 1e-3), ("t", 1.0)],
    );
}

/// Runs `steps` steps of `g` in C and in the f32 interpreter on the same
/// random inputs, with the scalar `t` counting the steps from 1 and the
/// other scalars from `scalars`, and requires the same bits in every output
/// and persistent tensor. Returns the outputs of each step by name.
fn same_bits_each_step(
    name: &str,
    g: &Graph,
    steps: usize,
    scalars: &[(&str, f64)],
) -> Vec<Vec<(String, Vec<f64>)>> {
    same_bits_in(&[vec![]], name, g, steps, scalars)
}

/// As [`same_bits_each_step`], with the C built once with each of the flags
/// `builds`.
fn same_bits_in(
    builds: &[Vec<&str>],
    name: &str,
    g: &Graph,
    steps: usize,
    scalars: &[(&str, f64)],
) -> Vec<Vec<(String, Vec<f64>)>> {
    let mut p = schedule(g).unwrap();
    frugl_plan::update_in_place(&mut p);
    let layout = frugl_plan::plan(&p).layout;
    frugl_plan::verify(&p, &layout).unwrap();

    let scalar = |s: &str, step: usize| match s {
        "t" => (step + 1) as f64,
        _ => scalars.iter().find(|(n, _)| *n == s).unwrap().1,
    };
    let mut rng = Rng(0xD809 ^ steps as u64);
    let mut env = Env::<f32>::new(g, 1);
    let (mut feed, mut expect, mut outputs) = (Vec::new(), Vec::new(), Vec::new());
    let persistent = |env: &Env<f32>, expect: &mut Vec<Vec<f64>>| {
        let n = g.params.len();
        for i in (0..n).filter(|&i| env.params[i].is_some()) {
            expect.push(env.params[i].as_ref().unwrap().to_f64());
        }
        expect.extend(env.states.iter().map(|s| s.to_f64()));
    };
    persistent(&env, &mut expect);
    for step in 0..steps {
        for inp in &g.inputs {
            let vals: Vec<f64> = (0..inp.ty.elems())
                .map(|_| match inp.ty.dtype {
                    // The tokens of examples/tiny.
                    DType::I32 => rng.below(30),
                    _ => rng.uniform(),
                })
                .collect();
            push_values(&mut feed, inp.ty.dtype, &vals);
            let t = Tensor::from_f64(inp.ty.shape.clone(), &vals);
            env.set(g, &inp.name, t).unwrap();
        }
        for s in &g.scalars {
            let v = scalar(&s.name, step);
            push_values(&mut feed, DType::F32, &[v]);
            env.set(g, &s.name, Tensor::from_f64([], &[v])).unwrap();
        }
        let outs = eval_graph(g, &mut env).unwrap();
        let outs: Vec<Vec<f64>> = outs.iter().map(|t| t.to_f64()).collect();
        let names = g.outputs.iter().map(|o| o.name.clone());
        outputs.push(names.zip(outs.clone()).collect());
        expect.extend(outs);
        persistent(&env, &mut expect);
    }
    if !have_cc() {
        eprintln!("{name}: C skipped, no `cc` found");
        return outputs;
    }

    let opts = support::options(name);
    let dir = std::env::temp_dir().join(format!("frugl-c-{}-{name}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    for (file, text) in &emit(&p, &layout, &opts).unwrap().files {
        std::fs::write(dir.join(file), text).unwrap();
    }
    let feed_path = dir.join("feed.bin");
    std::fs::write(&feed_path, &feed).unwrap();
    for flags in builds {
        let dump = {
            let _slot = slot();
            let files = [format!("{name}.c"), format!("{name}_main.c")];
            let files = [files[0].as_str(), files[1].as_str()];
            let flags = [&STRICT[..], flags].concat();
            build_model(&dir, &flags, &files, name, &GemmLib::Portable);
            run_and_dump(&dir, name, steps, 1, &[], &feed_path)
        };
        check_own(name, (&p, &layout), &dump, steps, &feed_path);
        let got = parse_dump(&p, &dump, steps);
        assert_eq!(got.len(), expect.len());
        for (k, (c, r)) in got.iter().zip(&expect).enumerate() {
            for (i, (&cv, &rv)) in c.iter().zip(r).enumerate() {
                let (cb, rb) = ((cv as f32).to_bits(), (rv as f32).to_bits());
                assert!(
                    cb == rb || cv.is_nan() && rv.is_nan(),
                    "{name} {flags:?}: tensor {k}[{i}]: C {cv} ({cb:#010x}) vs interpreter {rv} ({rb:#010x})"
                );
            }
        }
    }
    std::fs::remove_dir_all(&dir).unwrap();
    outputs
}

/// Which elements of output `name` of one step are not 0.
fn kept(outputs: &[(String, Vec<f64>)], name: &str) -> Vec<bool> {
    let o = outputs.iter().find(|o| o.0 == name).unwrap();
    o.1.iter().map(|&v| v != 0.0).collect()
}

/// The C step drops the elements the interpreter drops, at every rank and
/// step. The mask changes with the step and with the run's seed. It
/// follows the row-major index of the output, whatever the strides of the
/// operand.
#[test]
fn dropout_has_the_interpreters_bits() {
    let g = text::parse(include_str!("graphs/dropout.fgir")).unwrap();
    let outs = same_bits_each_step("dropout", &g, 3, &[("r", 9.0)]);
    for step in &outs {
        assert!(kept(step, "d0").iter().all(|&k| k));
        // The transposed operand gets the mask of `d`, element for element.
        assert_eq!(kept(step, "dt"), kept(step, "d"));
        assert_ne!(kept(step, "d2"), kept(step, "d"));
        assert_ne!(kept(step, "dr"), kept(step, "d"));
    }
    for w in outs.windows(2) {
        assert_ne!(kept(&w[0], "d"), kept(&w[1], "d"));
        // `dn` runs one step ahead.
        assert_eq!(kept(&w[0], "dn"), kept(&w[1], "d"));
    }
}

/// Random numbers have the interpreter's bits at every rank and step, also
/// read through a transposed view. They lie in [0, 1) and change with the
/// step, the op's seed and the run's seed.
#[test]
fn random_has_the_interpreters_bits() {
    let g = text::parse(include_str!("graphs/random.fgir")).unwrap();
    let outs = same_bits_each_step("random", &g, 3, &[("r", 9.0)]);
    let value = |step: &[(String, Vec<f64>)], name: &str| {
        let o = step.iter().find(|o| o.0 == name).unwrap();
        o.1.clone()
    };
    for step in &outs {
        let u = value(step, "u");
        for name in ["u", "u2", "uv", "uc"] {
            assert!(value(step, name).iter().all(|v| (0.0..1.0).contains(v)));
        }
        assert_ne!(value(step, "u2"), u);
        assert_ne!(value(step, "ur"), u);
        // `ut` is `u` transposed: 8 rows of 6.
        let t = value(step, "ut");
        assert!((0..48).all(|i| t[i] == u[(i % 6) * 8 + i / 6]));
    }
    for w in outs.windows(2) {
        assert_ne!(value(&w[0], "u"), value(&w[1], "u"));
        // `un` runs one step ahead.
        assert_eq!(value(&w[0], "un"), value(&w[1], "u"));
    }
}

/// The evaluation form has no random kernel and reads no scalar. In C, as in
/// the interpreter, every dropout output has the bits of its operand.
#[test]
fn eval_mode_is_identity() {
    let g = text::parse(include_str!("graphs/dropout.fgir"))
        .unwrap()
        .eval_mode();
    g.validate().unwrap();
    let p = schedule(&g).unwrap();
    for k in &p.kernels {
        for s in &p.scalars {
            assert!(!k.reads().contains(s), "{} reads a scalar", k.label);
        }
        assert!(!k.label.contains("dropout"), "{}", k.label);
    }
    let outs = same_bits_each_step("dropout_eval", &g, 2, &[("r", 9.0)]);
    let value = |step: &[(String, Vec<f64>)], name: &str| {
        let o = step.iter().find(|o| o.0 == name).unwrap();
        o.1.clone()
    };
    for step in &outs {
        let x = value(step, "d0");
        for name in ["d", "d2", "dd", "dn", "dr"] {
            assert_eq!(value(step, name), x, "{name}");
        }
        // `dt` is the transposed operand: 8 rows of 6.
        let t = value(step, "dt");
        assert!((0..48).all(|i| t[i] == x[(i % 6) * 8 + i / 6]));
    }
}

/// The training step of an MLP with dropout: the forward graph and the
/// gradients autodiff derives, with an SGD update.
fn dropout_step() -> Graph {
    let fwd = text::parse(include_str!("graphs/dropout_mlp.fgir")).unwrap();
    build_step(&fwd, "loss", Optimizer::Sgd).unwrap().graph
}

/// A step with dropout trains to the same bits in C and in the
/// interpreter. Its hidden layer is masked differently at every step.
#[test]
fn dropout_trains_like_the_interpreter() {
    let g = dropout_step();
    let dropouts = |phase| {
        let is =
            |n: &&frugl_ir::Node| matches!(n.op, Op::Dropout { .. }) && n.origin.phase == phase;
        g.nodes.iter().filter(is).count()
    };
    // The input's dropout needs no gradient. The hidden layer's has one.
    assert_eq!(
        (dropouts(Phase::Forward), dropouts(Phase::Backward)),
        (2, 1)
    );
    let outs = same_bits_each_step("dropout_mlp", &g, 4, &[("lr", 0.01), ("r", 9.0)]);
    for w in outs.windows(2) {
        assert_ne!(kept(&w[0], "hd"), kept(&w[1], "hd"));
        assert!(w[0][0].1[0].is_finite());
    }
}

/// Recomputing the hidden layer after dropout in the backward pass makes
/// the same mask again: the step gives the same bits as one that keeps the
/// forward value, in the interpreter and in C.
#[test]
fn recomputed_dropout_gives_the_same_bits() {
    let g = dropout_step();
    let r = rewrite(&g, &choose(&g, |_| Tier::All), Target::Cpu);
    r.validate().unwrap();
    let again = |n: &&frugl_ir::Node| {
        matches!(n.op, Op::Dropout { .. }) && n.origin.phase == Phase::Recompute
    };
    assert_eq!(r.nodes.iter().filter(again).count(), 1);

    let scalars = [("lr", 0.01), ("t", 3.0), ("r", 9.0)];
    let run = |g: &Graph| {
        let mut env = Env::<f32>::new(g, 1);
        let mut rng = Rng(0xD809);
        let mut seen = Vec::new();
        for _ in 0..3 {
            for inp in &g.inputs {
                let vals: Vec<f64> = (0..inp.ty.elems()).map(|_| rng.uniform()).collect();
                let t = Tensor::from_f64(inp.ty.shape.clone(), &vals);
                env.set(g, &inp.name, t).unwrap();
            }
            for (name, v) in scalars {
                env.set(g, name, Tensor::from_f64([], &[v])).unwrap();
            }
            let outs = eval_graph(g, &mut env).unwrap();
            seen.extend(outs.into_iter().map(|t| t.data));
            seen.extend(env.params.iter().flatten().map(|t| t.data.clone()));
        }
        seen.concat()
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>()
    };
    assert_eq!(run(&g), run(&r));

    if !have_cc() {
        eprintln!("dropout_recompute: C skipped, no `cc` found");
        return;
    }
    let keep = schedule(&g).unwrap();
    let keep_layout = Layout::no_reuse(&keep);
    let mut again = schedule(&r).unwrap();
    frugl_plan::update_in_place(&mut again);
    let again_layout = frugl_plan::plan(&again).layout;
    frugl_plan::verify(&again, &again_layout).unwrap();
    same_dumps(
        "dropout_recompute",
        &g,
        3,
        1,
        &scalars,
        [
            ("keep", &keep, &keep_layout),
            ("recompute", &again, &again_layout),
        ],
    );
}

/// A SwiGLU step that computes the sigmoid and the SiLU again where the
/// backward pass reads them trains to the bits of the step that keeps them
/// and to those of the interpreter.
#[test]
fn values_computed_where_they_are_read_give_the_same_bits() {
    let [keep, inline] = swiglu_steps(Target::Cpu);
    let scalars = [("lr", 0.01)];
    let a = same_bits_each_step("swiglu_keep", &keep, 3, &scalars);
    let b = same_bits_each_step("swiglu_inline", &inline, 3, &scalars);
    assert_eq!(a, b);
    planned_matches_no_reuse("swiglu_plan", &inline, 3, 1, &scalars);
}

/// A pad of the first and last axes. Only a GPU schedule makes the middle
/// axis, which is copied whole, the outer loop.
const PAD: &str = "input x: f32[2,3,4]\n\
     %x = input(x) : f32[2,3,4]\n\
     %p = pad(%x, start=[1,0,1]) : f32[4,3,6]\n\
     output p = %p\n";

/// Two sums over two elements, one read in another shape. A GPU schedule
/// computes only the other one in its reader.
const SHORT_SUMS: &str = "input x: f32[2,3,4,2]\n\
     %x = input(x) : f32[2,3,4,2]\n\
     %s = reduce_sum(%x, axes=[3]) : f32[2,3,4]\n\
     %r = reshape(%s) : f32[4,3,2]\n\
     %a = exp(%r) : f32[4,3,2]\n\
     %t = reduce_sum(%x, axes=[0]) : f32[3,4,2]\n\
     %b = exp(%t) : f32[3,4,2]\n\
     output a = %a\noutput b = %b\n";

/// The first step of a `decay_solve` gives its `x` as it is, so -0 stays -0
/// and 1 / -0 is -inf.
const MINUS_ZERO: &str = "\
param z: f32[2,2] = zeros
input a: f32[2,1]
input g: f32[2]
%z = param(z) : f32[2,2]
%a = input(a) : f32[2,1]
%g = input(g) : f32[2]
%x = neg(%z) : f32[2,2]
%y = decay_solve(%a, %a, %x, %g) : f32[2,2]
%r = recip(%y) : f32[2,2]
output r = %r
";

/// Scheduled for a GPU, the kernels that accumulate into memory give each
/// element to one outer iteration. The C step gives the same bits as
/// when scheduled for a CPU.
#[test]
fn gpu_schedule_gives_the_same_bits() {
    let reduce = text::parse(include_str!("graphs/reduce.fgir")).unwrap();
    let gather = text::parse(include_str!("graphs/gather.fgir")).unwrap();
    let pad = text::parse(PAD).unwrap();
    let concat = text::parse(include_str!("graphs/concat.fgir")).unwrap();
    let copies = text::parse(include_str!("graphs/copies.fgir")).unwrap();
    let (tiny, classes) = tiny_step();
    let [(_, hvp), (_, meta)] = tiny_twice();
    let tiny_scalars = [("lr", 1e-3), ("t", 1.0)];
    for (name, g, steps, int_bound, scalars) in [
        ("reduce_gpu", reduce, 2, 1, &[][..]),
        ("gather_gpu", gather, 3, 4, &[("lr", 0.25)]),
        ("pad_gpu", pad, 1, 1, &[]),
        ("concat_gpu", concat, 1, 1, &[]),
        (
            "short_sums_gpu",
            text::parse(SHORT_SUMS).unwrap(),
            1,
            1,
            &[],
        ),
        ("copies_gpu", copies, 1, 4, &[]),
        (
            "minus_zero_gpu",
            text::parse(MINUS_ZERO).unwrap(),
            1,
            1,
            &[],
        ),
        ("tiny_gpt_gpu", tiny, 2, classes, &tiny_scalars),
        ("tiny_hvp_gpu", hvp, 1, classes, &[]),
        ("tiny_meta_gpu", meta, 1, classes, &tiny_scalars),
    ] {
        let program = |target| {
            let mut p = schedule_for(&g, target).unwrap();
            frugl_plan::update_in_place(&mut p);
            let layout = frugl_plan::plan(&p).layout;
            frugl_plan::verify(&p, &layout).unwrap();
            (p, layout)
        };
        let (cpu, cpu_layout) = program(Target::Cpu);
        let (gpu, gpu_layout) = program(Target::Gpu);
        assert!(cpu != gpu, "{name}: the GPU schedule is the CPU one");
        for k in &gpu.kernels {
            if let KernelBody::Loop(l) = &k.body {
                let accumulates = l
                    .passes
                    .iter()
                    .flat_map(|p| &p.stores)
                    .any(|s| s.accumulate);
                assert!(
                    !accumulates || l.parallel && !l.outer.is_empty(),
                    "{name}: {} accumulates on one thread",
                    k.label
                );
            }
        }
        if !have_cc() {
            eprintln!("{name}: skipped, no `cc` found");
            continue;
        }
        same_dumps(
            name,
            &g,
            steps,
            int_bound,
            scalars,
            [("cpu", &cpu, &cpu_layout), ("gpu", &gpu, &gpu_layout)],
        );
        eprintln!("{name}: {steps} steps bit-identical scheduled for a CPU and a GPU");
    }
}

/// The step of `examples/tiny` made large enough for the thread pool,
/// which also splits single GEMMs by tiles, its layout and a feed of
/// `steps` steps.
fn wide_tiny(steps: usize) -> (KernelProgram, Layout, Vec<u8>) {
    let mut src = include_str!("../../../examples/tiny/tiny.frugl").to_string();
    for (from, to) in [
        ("const maxT = 16;", "const maxT = 32;"),
        ("const C = 32;", "const C = 128;"),
        ("const B = 8;", "const B = 10;"),
        ("const T = 16;", "const T = 32;"),
    ] {
        assert!(src.contains(from), "tiny.frugl has no `{from}`");
        src = src.replace(from, to);
    }
    let m = frugl_front::compile(&src).unwrap();
    let step = build_template_step(&m.graph, "loss", &m.step.unwrap().graph).unwrap();
    let g = &step.graph;
    let mut p = schedule(g).unwrap();
    frugl_plan::update_in_place(&mut p);
    let layout = frugl_plan::plan(&p).layout;
    let mut rng = Rng(0x7468_7265_6164);
    let mut feed = Vec::new();
    for _ in 0..steps {
        for inp in &g.inputs {
            let vals: Vec<f64> = (0..inp.ty.elems()).map(|_| rng.below(30)).collect();
            push_values(&mut feed, inp.ty.dtype, &vals);
        }
        for s in &g.scalars {
            let v = match s.name.as_str() {
                "lr" => 1e-3,
                _ => 1.0,
            };
            push_values(&mut feed, DType::F32, &[v]);
        }
    }
    (p, layout, feed)
}

/// Runs `steps` steps of the driver `exe` in `dir` on `feed.bin` with
/// `threads` threads and returns its dump.
fn dump_of(dir: &Path, exe: &str, steps: usize, threads: Option<usize>) -> Vec<u8> {
    let dump = dir.join("dump.bin");
    let mut prog = Command::new(dir.join(exe));
    prog.current_dir(dir)
        .args([
            "-q",
            "-n",
            &steps.to_string(),
            "--feed",
            "feed.bin",
            "--dump",
        ])
        .arg(&dump);
    if let Some(n) = threads {
        prog.env("FRUGL_THREADS", n.to_string());
    }
    run(&mut prog);
    std::fs::read(&dump).unwrap()
}

/// A GPT step large enough for the thread pool, which also splits single
/// GEMMs by tiles, gives the same bytes with 1 to 4 threads as a build
/// without threads. With a CBLAS library the pool splits single GEMMs by
/// rows, one call per block. Homebrew's OpenBLAS on Apple silicon then
/// gives the same bytes with 1 to 4 threads. No library promises that, so
/// elsewhere a difference is only noted.
#[test]
fn thread_count_does_not_change_results() {
    if !have_cc() {
        eprintln!("threads: skipped, no `cc` found");
        return;
    }
    let steps = 3;
    let (p, layout, feed) = wide_tiny(steps);
    let opts = support::options("threads");
    let files = emit(&p, &layout, &opts).unwrap().files;
    let c = &files.iter().find(|f| f.0 == "threads.c").unwrap().1;
    // Kernels that run the same loops on other buffers share a function.
    let pooled = c.matches("frugl_parallel(").count();
    assert!(pooled > 20, "{pooled}");
    let loops = |k: &&Arc<Kernel>| matches!(k.body, KernelBody::Loop(_));
    let (kernels, functions) = (
        p.kernels.iter().filter(loops).count(),
        (c.lines())
            .filter(|l| l.starts_with("FRUGL_KERNEL void") && l.contains("_loops("))
            .count(),
    );
    assert!(
        functions > 0 && functions * 2 < kernels,
        "{functions} functions for {kernels} loop kernels"
    );
    assert!(c.contains("frugl_sgemm_split(&threads_pool"));

    let dir = std::env::temp_dir().join(format!("frugl-c-{}-threads", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    for (file, text) in &files {
        std::fs::write(dir.join(file), text).unwrap();
    }
    std::fs::write(dir.join("feed.bin"), &feed).unwrap();
    let _slot = slot();
    let portable = GemmLib::Portable;
    let mut builds = vec![
        ("serial", None, &portable),
        ("pool", Some(1), &portable),
        ("pool", Some(2), &portable),
        ("pool", Some(3), &portable),
        ("pool", Some(4), &portable),
    ];
    let lib = cblas();
    if let Some(lib) = &lib {
        builds.extend((1..=4).map(|n| ("cblas", Some(n), lib)));
    }
    let mut dumps = Vec::new();
    for &(exe, threads, gemm) in &builds {
        if !dir.join(exe).exists() {
            let more: &[&str] = match threads {
                None => &["-DFRUGL_NO_THREADS"],
                Some(_) => &[],
            };
            build_model(&dir, more, &["threads.c", "threads_main.c"], exe, gemm);
        }
        dumps.push((threads, dump_of(&dir, exe, steps, threads)));
    }
    for (threads, d) in &dumps[1..5] {
        assert!(
            *d == dumps[0].1,
            "{threads:?} threads give different results than a build without threads"
        );
    }
    for (threads, d) in dumps.iter().skip(6) {
        let same = *d == dumps[5].1;
        if !same {
            eprintln!("{threads:?} threads give different results than 1 thread with {lib:?}");
        }
        assert!(same || !cfg!(target_os = "macos"));
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

/// A model of one row, as the one that reads a prompt, splits the tokens of
/// its row over the pool: the first loop of its kernels has one iteration.
/// It gives the interpreter's values, and the same bytes with 1 to 4
/// threads as a build without threads.
#[test]
fn one_row_splits_its_tokens_over_the_pool() {
    one_row(
        "one_row",
        include_str!("graphs/one_row.fgir"),
        |c, kernels| {
            let split = "for (ptrdiff_t i1 = lo; i1 < hi; i1++)";
            assert_eq!(c.matches(split).count(), kernels);
            assert_eq!(c.matches(", 200);\n").count(), kernels);
            assert!(!c.contains("i0 = lo"));
        },
    );
}

/// The same for sums that run 8 outputs at the same time over the joined
/// loops of the heads and the tokens: the pool splits that loop of 256 in
/// 32 blocks of outputs.
#[test]
fn one_row_splits_its_blocks_of_sums_over_the_pool() {
    let src = include_str!("graphs/one_row_sums.fgir");
    one_row("one_row_sums", src, |c, _| {
        let split = "for (ptrdiff_t o1 = lo * 8; o1 < hi * 8; o1 += 8)";
        assert_eq!(c.matches(split).count(), 1, "{c}");
        assert_eq!(c.matches(", 32);\n").count(), 1);
        assert!(!c.contains("i0 = lo"));
    });
}

/// A put of one row whose iterations along its axis store the same element
/// runs them in order on one thread.
#[test]
fn one_row_keeps_a_put_along_its_axis_in_order() {
    let src = include_str!("graphs/one_row_put.fgir");
    one_row("one_row_put", src, |c, kernels| {
        // The kernels before the put split their tokens.
        let split = "for (ptrdiff_t i1 = lo; i1 < hi; i1++)";
        assert_eq!(c.matches(split).count(), kernels - 1, "{c}");
        assert!(!c.contains("i0 = lo"));
    });
}

/// Checks the C of the one-row graph `src` with `splits`, which gets the
/// text and the number of kernels, then the values and the thread counts.
fn one_row(name: &'static str, src: &'static str, splits: impl Fn(&str, usize)) {
    let case = Case {
        name,
        src,
        steps: 1,
        seed: 5,
        int_bounds: &[],
        scalars: &[],
    };
    let g = text::parse(src).unwrap();
    let mut p = schedule(&g).unwrap();
    frugl_plan::update_in_place(&mut p);
    let layout = frugl_plan::plan(&p).layout;
    let model = format!("{name}_pool");
    let opts = support::options(&model);
    let files = emit(&p, &layout, &opts).unwrap().files;
    let file = format!("{model}.c");
    let kernels = frugl_codegen_c::merge_elementwise(&p, &layout)
        .kernels
        .len();
    splits(&files.iter().find(|f| f.0 == file).unwrap().1, kernels);
    check(case);
    if !have_cc() {
        return;
    }
    let dir = std::env::temp_dir().join(format!("frugl-c-{}-{model}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    for (file, text) in &files {
        std::fs::write(dir.join(file), text).unwrap();
    }
    std::fs::write(dir.join("feed.bin"), random_feed(&g, 1, 1, &[])).unwrap();
    let _slot = slot();
    let main = format!("{model}_main.c");
    let sources = [file.as_str(), main.as_str()];
    build_model(
        &dir,
        &["-DFRUGL_NO_THREADS"],
        &sources,
        "serial",
        &GemmLib::Portable,
    );
    build_model(&dir, &[], &sources, "pool", &GemmLib::Portable);
    let serial = dump_of(&dir, "serial", 1, None);
    for threads in 1..=4 {
        assert!(
            dump_of(&dir, "pool", 1, Some(threads)) == serial,
            "{threads} threads give different results than a build without threads"
        );
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

/// Matmuls with a few rows of C give the interpreter's values with every
/// GEMM. With a CBLAS library frugl_rt.h computes those with a transposed
/// B itself, so 1 to 4 threads give the same bytes, and a row of A gives
/// the same bytes alone as next to other rows.
#[test]
fn few_rows_of_f32_skip_the_library() {
    let src = include_str!("graphs/few_rows.fgir");
    let case = || Case {
        name: "few_rows",
        src,
        steps: 2,
        seed: 11,
        int_bounds: &[],
        scalars: &[],
    };
    check(case());
    let Some(lib) = cblas().filter(|_| have_cc()) else {
        return;
    };
    let case = case();
    let g = text::parse(src).unwrap();
    let mut p = schedule(&g).unwrap();
    frugl_plan::update_in_place(&mut p);
    let layout = frugl_plan::plan(&p).layout;
    let opts = support::options("few_pool");
    let files = emit(&p, &layout, &opts).unwrap().files;
    let c = &files.iter().find(|f| f.0 == "few_pool.c").unwrap().1;
    // Only the two with a transposed B are GEMMs of few rows.
    assert_eq!(c.matches("frugl_sgemm_few_split(&few_pool_pool").count(), 1);
    assert_eq!(c.matches("frugl_sgemm_few(").count(), 1);
    assert_eq!(c.matches("frugl_sgemm(").count(), 1);
    let dir = std::env::temp_dir().join(format!("frugl-c-{}-few_pool", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    for (file, text) in &files {
        std::fs::write(dir.join(file), text).unwrap();
    }
    std::fs::write(dir.join("feed.bin"), random_feed(&g, case.steps, 1, &[])).unwrap();
    std::fs::write(dir.join("rows.c"), FEW_ROWS_C).unwrap();
    let _slot = slot();
    build_model(&dir, &[], &["few_pool.c", "few_pool_main.c"], "pool", &lib);
    build_model(&dir, &[], &["rows.c"], "rows", &lib);
    run(&mut Command::new(dir.join("rows")));
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") {
        build_model(&dir, &["-mavx2"], &["rows.c"], "rows_avx2", &lib);
        run(&mut Command::new(dir.join("rows_avx2")));
    }
    // The third output comes from the library, which may sum otherwise
    // with more threads.
    let dots = |dump: Vec<u8>| -> Vec<Vec<f64>> {
        let all = parse_dump(&p, &dump, case.steps);
        (all.chunks(3).flat_map(|step| step[..2].to_vec())).collect()
    };
    let one = dots(dump_of(&dir, "pool", case.steps, Some(1)));
    for threads in 2..=4 {
        assert!(
            dots(dump_of(&dir, "pool", case.steps, Some(threads))) == one,
            "{threads} threads give different results than 1 thread"
        );
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

/// Calls the GEMMs of f32, bf16, q8, q4 and ternary weights with 7 rows of A, which
/// run four rows at once and then one at a time, and with each row alone.
/// Fails unless each row of C has the same bits both times, with and
/// without alpha and beta. The rows of q8 and q4 end in half a block.
const FEW_ROWS_C: &str = r#"
#include "frugl_rt.h"
enum { M = 7, N = 21, K = 37, QK = 80, QLD = 96 };
static float a[M * QLD], c1[N], c7[M * N];
static float b[N * K];
static uint16_t bh[N * K], bs[N * QLD / 32];
static uint8_t bq[N * QLD];

static void gemm(int kind, int m, const float *x, float alpha, float beta, float *c)
{
    if (kind == 0)
        frugl_sgemm_few(0, 1, m, N, K, alpha, x, K, b, K, beta, c, N);
    else if (kind == 1)
        frugl_sgemm_bf16(0, 1, m, N, K, alpha, x, K, bh, K, beta, c, N);
    else
        frugl_sgemm_q(kind - 2, 0, 1, m, N, QK, alpha, x, QLD, bq, bs, QLD, beta, c, N);
}

int main(void)
{
    int i, kind, pass, row;
    for (i = 0; i < M * QLD; i++)
        a[i] = (float)((i * 7919) % 101) / 64.0f - 0.7f;
    for (i = 0; i < N * K; i++) {
        b[i] = (float)((i * 104729) % 211) / 128.0f - 0.8f;
        bh[i] = frugl_bf16_store(b[i]);
    }
    for (i = 0; i < N * QLD; i++)
        bq[i] = (uint8_t)((i * 31) % 251);
    for (i = 0; i < N * QLD / 32; i++)
        bs[i] = frugl_bf16_store(0.01f + (float)(i % 7) * 0.001f);
    for (kind = 0; kind < 5; kind++) {
        int lda = kind < 2 ? K : QLD;
        for (pass = 0; pass < 2; pass++) {
            float alpha = pass ? 0.75f : 1.0f, beta = pass ? 0.5f : 0.0f;
            for (i = 0; i < M * N; i++)
                c7[i] = (float)(i % N);
            gemm(kind, M, a, alpha, beta, c7);
            for (row = 0; row < M; row++) {
                for (i = 0; i < N; i++)
                    c1[i] = (float)i;
                gemm(kind, 1, a + row * lda, alpha, beta, c1);
                if (memcmp(c1, c7 + row * N, sizeof c1) != 0)
                    return 1 + kind * 2 + pass;
            }
        }
    }
    return 0;
}
"#;

/// A process that may run on one CPU, as with `taskset -c 0` or in a
/// container, counts that CPU and not all that are online. So its thread pool
/// has one thread, and with more its idle threads do not pause.
#[test]
#[cfg(target_os = "linux")]
fn the_pool_counts_the_cpus_that_it_may_use() {
    if !have_cc() {
        return;
    }
    let dir = std::env::temp_dir().join(format!("frugl-c-{}-cpus", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("frugl_rt.h"), frugl_codegen_c::RUNTIME).unwrap();
    std::fs::write(dir.join("cpus.c"), CPUS_C).unwrap();
    build_model(&dir, &[], &["cpus.c"], "cpus", &GemmLib::Portable);
    run(Command::new(dir.join("cpus")).env_remove("FRUGL_THREADS"));
    std::fs::remove_dir_all(&dir).unwrap();
}

/// Keeps the first CPU that it may use and fails unless the pool counts one.
#[cfg(target_os = "linux")]
const CPUS_C: &str = r#"
#include "frugl_rt.h"

int main(void)
{
    unsigned long set[128] = {0};
    size_t i = 0;
    if (syscall(SYS_sched_getaffinity, 0, sizeof set, set) <= 0)
        return 1;
    while (set[i] == 0)
        i++;
    set[i] &= -set[i];
    memset(set + i + 1, 0, sizeof set - (i + 1) * sizeof set[0]);
    if (syscall(SYS_sched_setaffinity, 0, sizeof set, set) != 0)
        return 2;
    return frugl_cpus() == 1 && frugl_default_threads() == 1 ? 0 : 3;
}
"#;

/// A softmax and a loss compute their exponentials FRUGL_CHUNK at a time
/// and then add them up in order. Their maximum is that of FRUGL_CHUNK
/// maximums. So a build with chunks, as for a processor whose SIMD has an
/// exp, gives the bytes of a build without. 5 does not divide the lengths
/// of the loops.
#[test]
fn sums_in_chunks_give_the_same_bits() {
    if !have_cc() {
        eprintln!("chunks: skipped, no `cc` found");
        return;
    }
    let steps = 3;
    let (p, layout, feed) = wide_tiny(steps);
    let opts = support::options("chunks");
    let files = emit(&p, &layout, &opts).unwrap().files;
    let c = &files.iter().find(|f| f.0 == "chunks.c").unwrap().1;
    let (sums, maximums) = (
        c.matches("[FRUGL_CHUNK];\n").count() - c.matches("    float m").count(),
        c.matches("    float m").count(),
    );
    assert!(sums >= 3 && maximums >= 3, "{sums} {maximums}");

    let dir = std::env::temp_dir().join(format!("frugl-c-{}-chunks", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    for (file, text) in &files {
        std::fs::write(dir.join(file), text).unwrap();
    }
    std::fs::write(dir.join("feed.bin"), &feed).unwrap();
    let _slot = slot();
    // The last one has all flags of a step, with its size of a chunk.
    let dumps = [
        ("one", vec![]),
        ("five", vec!["-DFRUGL_CHUNK=5"]),
        ("many", vec!["-DFRUGL_CHUNK=16"]),
        ("step", step_flags()),
    ]
    .map(|(exe, chunk)| {
        let more = [&["-DFRUGL_NO_THREADS"], &chunk[..]].concat();
        let sources = ["chunks.c", "chunks_main.c"];
        build_model(&dir, &more, &sources, exe, &GemmLib::Portable);
        dump_of(&dir, exe, steps, None)
    });
    assert!(dumps[1] == dumps[0], "chunks of 5 give other results");
    assert!(dumps[2] == dumps[0], "chunks of 16 give other results");
    assert!(
        dumps[3] == dumps[0],
        "the flags of a step give other results"
    );
    std::fs::remove_dir_all(&dir).unwrap();
}

/// A step split over several files, each compiled on its own with the
/// strictest warnings, runs its parallel kernels on one shared pool and
/// gives the same bytes as the step in one file. So does one whose parts
/// call the GEMMs of one more file instead of each compiling its own. Its
/// files also compile with some kernels left to another file, as on Metal.
#[test]
fn split_step_matches_one_file() {
    if !have_cc() {
        eprintln!("split: skipped, no `cc` found");
        return;
    }
    let steps = 3;
    let (p, layout, feed) = wide_tiny(steps);
    let opts = |split| Options {
        name: "split".into(),
        emit_main: true,
        driver_scalars: Vec::new(),
        split,
    };
    let files = |split| emit(&p, &layout, &opts(split)).unwrap().files;
    let (one, parts) = (files(None), files(Some(8 << 10)));
    let external: Vec<bool> = (0..p.kernels.len()).map(|i| i % 7 == 3).collect();
    let gpu = emit_external(&p, &layout, &opts(Some(8 << 10)), &external)
        .unwrap()
        .files;
    let mut shared = parts.clone();
    let (name, text) = frugl_codegen_c::GEMM_FILE;
    shared.push((name.to_string(), text.to_string()));
    let sources = |files: &[(String, String)]| -> Vec<String> {
        let names = files.iter().map(|f| f.0.clone());
        names.filter(|f| f.ends_with(".c")).collect()
    };
    assert_eq!(sources(&one), ["split.c", "split_main.c"]);
    let names = sources(&parts);
    assert!(
        names.len() > 4 && parts.iter().any(|f| f.0 == "split_parts.h"),
        "{names:?}"
    );

    let dir = std::env::temp_dir().join(format!("frugl-c-{}-split", std::process::id()));
    let _slot = slot();
    let mut dumps = Vec::new();
    for (exe, files) in [
        ("one", &one),
        ("parts", &parts),
        ("shared", &shared),
        ("gpu", &gpu),
    ] {
        let at = dir.join(exe);
        std::fs::create_dir_all(&at).unwrap();
        for (file, text) in files {
            std::fs::write(at.join(file), text).unwrap();
        }
        std::fs::write(at.join("feed.bin"), &feed).unwrap();
        let mut flags = vec![
            "-std=c99",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-pedantic",
            "-O2",
            "-DFRUGL_GEMM_PORTABLE",
        ];
        if exe == "shared" {
            flags.push(frugl_codegen_c::GEMM_EXTERN_FLAG);
        }
        for file in sources(files) {
            run(Command::new(frugl_codegen_c::CC)
                .current_dir(&at)
                .args(&flags)
                .args(["-c", &file, "-o", &format!("{file}.o")]));
        }
        // Nothing defines split_external.
        if exe == "gpu" {
            continue;
        }
        run(Command::new(frugl_codegen_c::CC)
            .current_dir(&at)
            .args(sources(files).iter().map(|file| format!("{file}.o")))
            .args(["-o", exe, "-lm", "-pthread"]));
        dumps.push(dump_of(&at, exe, steps, Some(4)));
    }
    assert!(dumps[0] == dumps[1], "the split step gives other results");
    assert!(dumps[0] == dumps[2], "shared GEMMs give other results");
    std::fs::remove_dir_all(&dir).unwrap();
}

/// Runs the models `one`, `first` and `next` side by side from the same
/// params on the feed of `wide_tiny` and fails if they differ.
const LIBRARY_MAIN: &str = r#"
#include "first.h"
#include "next.h"
#include "one.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int main(void)
{
    static float in[1 << 16];
    void *a = calloc(1, one_arena_bytes());
    void *models[2] = {calloc(1, first_arena_bytes()), calloc(1, next_arena_bytes())};
    FILE *f = fopen("feed.bin", "rb");
    one_create(a, 7);
    first_create_uninit(models[0]);
    next_create_uninit(models[1]);
    for (int i = 0; i < ONE_NUM_PERSISTENT; i++) {
        size_t n = one_persistent[i].bytes;
        memcpy(first_persistent_data(models[0], i), one_persistent_data(a, i), n);
        memcpy(next_persistent_data(models[1], i), one_persistent_data(a, i), n);
    }
    for (int s = 0; s < STEPS; s++) {
        const void *inputs[ONE_NUM_INPUTS];
        char *at = (char *)in;
        for (int i = 0; i < ONE_NUM_INPUTS; i++) {
            inputs[i] = at;
            if (fread(at, 1, one_inputs[i].bytes, f) != one_inputs[i].bytes)
                return 2;
            at += one_inputs[i].bytes;
        }
        float *scalars = (float *)at;
        if (fread(scalars, sizeof(float), ONE_NUM_SCALARS, f) != ONE_NUM_SCALARS)
            return 2;
        float loss = one_step_v(a, inputs, scalars);
        float losses[2] = {first_step_v(models[0], inputs, scalars),
                           next_step_v(models[1], inputs, scalars)};
        for (int m = 0; m < 2; m++)
            if (loss != losses[m])
                return 3;
    }
    for (int i = 0; i < ONE_NUM_PERSISTENT; i++) {
        size_t n = one_persistent[i].bytes;
        if (memcmp(first_persistent_data(models[0], i), one_persistent_data(a, i), n) ||
            memcmp(next_persistent_data(models[1], i), one_persistent_data(a, i), n))
            return 4;
    }
    return 0;
}
"#;

/// The models of a library share the functions of their kernels and one
/// thread pool, and each gives the same bytes as the model on its own.
#[test]
fn models_of_a_library_share_functions() {
    if !have_cc() {
        eprintln!("library: skipped, no `cc` found");
        return;
    }
    let (p, layout, feed) = wide_tiny(3);
    for split in [None, Some(8 << 10)] {
        let opts = |name: &str| Options {
            name: name.into(),
            emit_main: false,
            driver_scalars: Vec::new(),
            split,
        };
        let models = ["first", "next"].map(|n| (&p, &layout, opts(n)));
        let mut files = emit_library(&models, |_| false).unwrap().files;
        let next = &files.iter().find(|f| f.0 == "next.c").unwrap().1;
        assert!(!next.contains("restrict"), "{next}");
        assert!(!files.iter().any(|f| f.0 == "next_1.c"));
        let pools = files.iter().filter(|f| f.1.contains("\nFRUGL_POOL("));
        assert_eq!(pools.count(), 1);
        files.extend(emit(&p, &layout, &opts("one")).unwrap().files);
        files.push(("main.c".into(), LIBRARY_MAIN.into()));

        let dir = std::env::temp_dir().join(format!("frugl-c-{}-library", std::process::id()));
        let _slot = slot();
        std::fs::create_dir_all(&dir).unwrap();
        for (file, text) in &files {
            std::fs::write(dir.join(file), text).unwrap();
        }
        std::fs::write(dir.join("feed.bin"), &feed).unwrap();
        let sources = files.iter().map(|f| f.0.as_str());
        let sources: Vec<&str> = sources.filter(|f| f.ends_with(".c")).collect();
        let flags = [&STRICT[..], &["-DSTEPS=3"]].concat();
        build_model(&dir, &flags, &sources, "library", &GemmLib::Portable);
        run(Command::new(dir.join("library")).current_dir(&dir));
        std::fs::remove_dir_all(&dir).unwrap();
    }
}

/// Max and min give the interpreter's bits on NaN, signed zeros and
/// infinities: a NaN operand gives the other one and -0 is below +0 in
/// either order.
#[test]
fn max_and_min_of_nan_zeros_and_infinities() {
    if !have_cc() {
        eprintln!("max_min: skipped, no `cc` found");
        return;
    }
    let (mut src, feed) = max_min_pairs();
    // 0 - 0 is +0 and a clamp keeps it, so `0 - x` must not become `-x`.
    src += "%zero = const(0.0) : f32[49]\n\
            %low = const(-4.0) : f32[49]\n\
            %neg = sub(%zero, %a) : f32[49]\n\
            %above = gt(%neg, %low) : bool[49]\n\
            %clamp = where(%above, %neg, %low) : f32[49]\n\
            output clamp = %clamp\n";
    let g = text::parse(&src).unwrap();
    let p = schedule(&g).unwrap();
    let case = Case {
        name: "max_min",
        src: "",
        steps: 1,
        seed: 0,
        int_bounds: &[],
        scalars: &[],
    };
    let expect = reference(&g, &case, std::slice::from_ref(&feed));
    let opts = support::options(case.name);
    let layout = frugl_plan::plan(&p).layout;
    let dir = std::env::temp_dir().join(format!("frugl-c-{}-max-min", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    for (file, text) in &emit(&p, &layout, &opts).unwrap().files {
        std::fs::write(dir.join(file), text).unwrap();
    }
    let mut feed_bytes = Vec::new();
    for v in &feed {
        push_values(&mut feed_bytes, DType::F32, v);
    }
    let feed_path = dir.join("feed.bin");
    std::fs::write(&feed_path, &feed_bytes).unwrap();
    let dump = {
        let _slot = slot();
        build_and_dump(
            &dir,
            case.name,
            (&p, &layout),
            1,
            0,
            &[],
            &feed_path,
            GemmImpl::Portable,
        )
    };
    let got = parse_dump(&p, &dump, 1);
    assert_eq!(got.len(), expect.len());
    for (c, (what, r)) in got.iter().zip(&expect) {
        for (i, (&cv, &rv)) in c.iter().zip(r).enumerate() {
            let (cb, rb) = ((cv as f32).to_bits(), (rv as f32).to_bits());
            let (a, b) = (feed[0][i], feed[1][i]);
            assert!(
                cb == rb || cv.is_nan() && rv.is_nan(),
                "{what} of {a} and {b}: C {cb:#010x} vs interpreter {rb:#010x}"
            );
        }
    }
    // The pairs are (a, b) = (v[i / 7], v[i % 7]) with NaN, 0 and -0 first.
    let bits = |o: usize, i: usize| (got[o][i] as f32).to_bits();
    assert!(got[0][0].is_nan() && got[1][0].is_nan());
    assert_eq!((got[0][3], got[0][3 * 7]), (1.0, 1.0));
    let neg = 0x8000_0000;
    let (zero_neg, neg_zero) = (7 + 2, 2 * 7 + 1);
    assert_eq!((bits(0, zero_neg), bits(0, neg_zero)), (0, 0));
    assert_eq!((bits(1, zero_neg), bits(1, neg_zero)), (neg, neg));
    let rz: Vec<u32> = (0..4).map(|i| bits(2, i)).collect();
    assert_eq!(rz, [0, 0, neg, neg]);
    // A maximum of 16 maximums, as a build with chunks takes it, is the same.
    let chunks = {
        let _slot = slot();
        let sources = ["max_min.c", "max_min_main.c"];
        let more = ["-DFRUGL_CHUNK=16"];
        build_model(&dir, &more, &sources, "chunks", &GemmLib::Portable);
        let mut prog = Command::new(dir.join("chunks"));
        prog.args(["-q", "-n", "1", "--seed", "0", "--feed"])
            .arg(&feed_path)
            .arg("--dump")
            .arg(dir.join("chunks.dump"));
        run(&mut prog);
        std::fs::read(dir.join("chunks.dump")).unwrap()
    };
    assert!(chunks == dump, "chunks of 16 give other results");
    std::fs::remove_dir_all(&dir).unwrap();
}

/// A maximum over rows of 70 values, which a step takes as that of 64
/// running maximums, gives the interpreter's bits with the flags of a
/// step: over rows of NaN only, of zeros of both signs with the +0 at every
/// place, of infinities and of random values with NaN among them. Rows of
/// their first 7 values use 7 running maximums and give its bits too.
#[test]
fn maxima_in_lanes_give_the_interpreters_bits() {
    if !have_cc() {
        eprintln!("max_lanes: skipped, no `cc` found");
        return;
    }
    const N: usize = 70;
    let mut rows: Vec<Vec<f32>> = vec![vec![f32::NAN; N], vec![-0.0; N]];
    // One +0 among -0, at each place.
    rows.extend((0..N).map(|at| (0..N).map(|i| if i == at { 0.0 } else { -0.0 }).collect()));
    rows.push(vec![f32::NEG_INFINITY; N]);
    rows.push((0..N).map(|i| [f32::NAN, -0.0][i % 2]).collect());
    rows.push(
        (0..N)
            .map(|i| [f32::NEG_INFINITY, f32::INFINITY][(i == 69) as usize])
            .collect(),
    );
    let mut rng = Rng(0x5EED);
    for _ in 0..40 {
        let bits = |r: &mut Rng| f32::from_bits(r.next() as u32);
        rows.push((0..N).map(|_| bits(&mut rng)).collect());
        rows.push(
            (0..N)
                .map(|_| (rng.next() % 2000) as f32 / 100.0 - 10.0)
                .collect(),
        );
    }
    let m = rows.len();
    let src = format!(
        "input x: f32[{m},{N}]\ninput s: f32[{m},7]\n\
         %x = input(x) : f32[{m},{N}]\n\
         %y = reduce_max(%x, axes=[1]) : f32[{m}]\n\
         output y = %y\n\
         %s = input(s) : f32[{m},7]\n\
         %t = reduce_max(%s, axes=[1]) : f32[{m}]\n\
         output t = %t\n"
    );
    let g = text::parse(&src).unwrap();
    let p = schedule(&g).unwrap();
    let case = Case {
        name: "max_lanes",
        src: "",
        steps: 1,
        seed: 0,
        int_bounds: &[],
        scalars: &[],
    };
    let values = |n: usize| -> Vec<f64> {
        let short = rows.iter().flat_map(|r| &r[..n]);
        short.map(|&v| v as f64).collect()
    };
    let feed = vec![values(N), values(7)];
    let expect = reference(&g, &case, std::slice::from_ref(&feed));
    let opts = support::options(case.name);
    let layout = frugl_plan::plan(&p).layout;
    let dir = std::env::temp_dir().join(format!("frugl-c-{}-max-lanes", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let files = emit(&p, &layout, &opts).unwrap().files;
    let c = &files.iter().find(|f| f.0 == "max_lanes.c").unwrap().1;
    assert!(c.contains("[FRUGL_CHUNK];"), "no lanes:\n{c}");
    let short = "< (7 < FRUGL_CHUNK ? 7 : FRUGL_CHUNK); ";
    assert!(c.contains(short), "a short row uses every lane:\n{c}");
    for (file, text) in &files {
        std::fs::write(dir.join(file), text).unwrap();
    }
    let mut feed_bytes = Vec::new();
    for v in &feed {
        push_values(&mut feed_bytes, DType::F32, v);
    }
    let feed_path = dir.join("feed.bin");
    std::fs::write(&feed_path, &feed_bytes).unwrap();
    let dump = {
        let _slot = slot();
        let gemm = GemmImpl::Portable;
        build_and_dump_with(
            &dir,
            case.name,
            (&p, &layout),
            1,
            0,
            &[],
            &feed_path,
            gemm,
            &step_flags(),
        )
    };
    let got = parse_dump(&p, &dump, 1);
    assert_eq!((got.len(), got[0].len(), got[1].len()), (2, m, m));
    for (c, (what, r)) in got.iter().zip(&expect) {
        for (i, (&cv, &rv)) in c.iter().zip(r).enumerate() {
            let (cb, rb) = ((cv as f32).to_bits(), (rv as f32).to_bits());
            assert_eq!(cb, rb, "{what}, row {i}: C {cv} vs interpreter {rv}");
        }
    }
    // No NaN comes out, -0 only where every value is -0 and +0 otherwise.
    let bits: Vec<u32> = got[0].iter().map(|&v| (v as f32).to_bits()).collect();
    assert_eq!(bits[0], f32::NEG_INFINITY.to_bits());
    assert_eq!(bits[1], 0x8000_0000);
    assert!(bits[2..2 + N].iter().all(|&b| b == 0));
    assert_eq!(bits[2 + N..5 + N], [0xFF80_0000, 0x8000_0000, 0x7F80_0000]);
    std::fs::remove_dir_all(&dir).unwrap();
}

/// A maximum over the first axis reads values that are a row apart, so it
/// takes one running maximum and no lanes.
#[test]
fn maxima_over_the_first_axis_use_no_lanes() {
    let src = "input x: f32[70,9]\n%x = input(x) : f32[70,9]\n\
               %y = reduce_max(%x, axes=[0]) : f32[9]\noutput y = %y\n";
    let p = schedule(&text::parse(src).unwrap()).unwrap();
    let opts = Options::named("max_first");
    let files = emit(&p, &frugl_plan::plan(&p).layout, &opts).unwrap().files;
    let c = &files.iter().find(|f| f.0 == "max_first.c").unwrap().1;
    assert!(c.contains("frugl_topf("), "no maximum:\n{c}");
    assert!(!c.contains("[FRUGL_CHUNK];"), "lanes:\n{c}");
}

/// `pow` gives the interpreter's bits when the C is compiled with the flags
/// of a real step, which let a compiler replace a `powf` it knows: with a
/// constant exponent of 2, 0.5, 1.5, 0.25, -0.5 and 3, with an exponent
/// that is only known when the step runs, and for the square of a
/// difference. A square is a multiply on both sides and the C calls no
/// `powf` for it.
#[test]
fn pow_has_the_interpreters_bits_with_the_flags_of_a_step() {
    if !have_cc() {
        eprintln!("pow: skipped, no `cc` found");
        return;
    }
    const EXPONENTS: [f32; 8] = [2.0, 0.5, 1.5, 0.25, -0.5, 3.0, 1.0, -1.0];
    let mut x: Vec<f32> = vec![f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 0.0, -0.0];
    x.extend([1.0, -1.0, 4.0, 1e-30, 1e30, f32::MIN_POSITIVE, 1e-45, -2.5]);
    let mut rng = Rng(0x0005_EED5);
    // Positive values of every size, then values near 1 and negative ones.
    x.extend((0..6000).map(|_| f32::from_bits(rng.next() as u32 & 0x7FFF_FFFF)));
    x.extend((0..6000).map(|_| (rng.uniform() * 3.0).exp() as f32));
    x.extend((0..500).map(|_| rng.uniform() as f32 * 8.0));
    let n = x.len();
    // The exponents of the last output: the constants in turn and others.
    let y: Vec<f32> = (0..n)
        .map(|i| match i % 10 {
            k @ 0..8 => EXPONENTS[k],
            _ => rng.uniform() as f32 * 4.0,
        })
        .collect();
    let mut src = format!(
        "input x: f32[{n}]\ninput y: f32[{n}]\n\
         %x = input(x) : f32[{n}]\n%y = input(y) : f32[{n}]\n"
    );
    for (k, e) in EXPONENTS.iter().enumerate() {
        src += &format!("%c{k} = const({e:?}) : f32[{n}]\n%p{k} = pow(%x, %c{k}) : f32[{n}]\n");
    }
    src += &format!(
        "%d = sub(%x, %y) : f32[{n}]\n%sq = pow(%d, %c0) : f32[{n}]\n\
         %any = pow(%x, %y) : f32[{n}]\n"
    );
    for k in 0..EXPONENTS.len() {
        src += &format!("output p{k} = %p{k}\n");
    }
    src += "output sq = %sq\noutput any = %any\n";
    let g = text::parse(&src).unwrap();
    let p = schedule(&g).unwrap();
    let case = Case {
        name: "pow_bits",
        src: "",
        steps: 1,
        seed: 0,
        int_bounds: &[],
        scalars: &[],
    };
    let feed: Feed = [&x, &y]
        .map(|v| v.iter().map(|&v| v as f64).collect())
        .into();
    let expect = reference(&g, &case, std::slice::from_ref(&feed));
    let opts = support::options(case.name);
    let layout = frugl_plan::plan(&p).layout;
    let dir = std::env::temp_dir().join(format!("frugl-c-{}-pow", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    for (file, text) in &emit(&p, &layout, &opts).unwrap().files {
        std::fs::write(dir.join(file), text).unwrap();
    }
    let mut feed_bytes = Vec::new();
    for v in &feed {
        push_values(&mut feed_bytes, DType::F32, v);
    }
    let feed_path = dir.join("feed.bin");
    std::fs::write(&feed_path, &feed_bytes).unwrap();
    let flags = step_flags();
    let dump = {
        let _slot = slot();
        let gemm = GemmImpl::Portable;
        build_and_dump_with(
            &dir,
            case.name,
            (&p, &layout),
            1,
            0,
            &[],
            &feed_path,
            gemm,
            &flags,
        )
    };
    let got = parse_dump(&p, &dump, 1);
    assert_eq!(got.len(), expect.len());
    for (c, (what, r)) in got.iter().zip(&expect) {
        assert_eq!(c.len(), n);
        for (i, (&cv, &rv)) in c.iter().zip(r).enumerate() {
            let (cb, rb) = ((cv as f32).to_bits(), (rv as f32).to_bits());
            assert!(
                cb == rb || cv.is_nan() && rv.is_nan(),
                "{what} of x = {:e} (y = {:e}): C {cb:#010x} vs interpreter {rb:#010x}",
                x[i],
                y[i]
            );
        }
    }
    // A model of squares calls no powf, and neither does their gradient,
    // which autodiff writes as a power of 2 - 1.
    let src = format!(
        "input x: f32[{n}]\ninput y: f32[{n}]\n\
         %x = input(x) : f32[{n}]\n%y = input(y) : f32[{n}]\n\
         %two = const(2.0) : f32[{n}]\n%d = sub(%x, %y) : f32[{n}]\n\
         %sq = pow(%d, %two) : f32[{n}]\noutput sq = %sq\n\
         %one = const(1.0) : f32[{n}]\n%e = sub(%two, %one) : f32[{n}]\n\
         %g = pow(%d, %e) : f32[{n}]\noutput g = %g\n"
    );
    let p = schedule(&text::parse(&src).unwrap()).unwrap();
    let opts = Options::named("pow_sq");
    for (file, text) in &emit(&p, &frugl_plan::plan(&p).layout, &opts).unwrap().files {
        std::fs::write(dir.join(file), text).unwrap();
    }
    let _slot = slot();
    run(Command::new(frugl_codegen_c::CC)
        .current_dir(&dir)
        .args([
            "-std=c99", "-O2", "-pthread", "-c", "pow_sq.c", "-o", "pow_sq.o",
        ])
        .args(&flags));
    let object = std::fs::read(dir.join("pow_sq.o")).unwrap();
    assert!(
        !object.windows(4).any(|w| w == b"powf"),
        "a square calls powf"
    );
    std::fs::remove_dir_all(&dir).unwrap();
}

/// `nvcc` reads `frugl_rt.h` once for the host and once for the GPU, both with
/// `__CUDACC__`. The host code draws the same weights and has the same `exp`,
/// `log`, `sin`, `cos` and `pow` as a build without CUDA. This needs no `nvcc`.
#[test]
fn the_host_code_of_nvcc_has_the_same_functions() {
    if !have_cc() {
        eprintln!("nvcc host code: skipped, no `cc` found");
        return;
    }
    let dir = std::env::temp_dir().join(format!("frugl-c-{}-nvcc", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("frugl_rt.h"), frugl_codegen_c::RUNTIME).unwrap();
    std::fs::write(dir.join("draws.c"), DRAWS_C).unwrap();
    let missing = "-Werror=implicit-function-declaration";
    run(Command::new(frugl_codegen_c::CC)
        .current_dir(&dir)
        .args(["-std=c99", "-fsyntax-only", missing, "-DFRUGL_NO_THREADS"])
        .args(["-DFRUGL_GEMM_PORTABLE", "-D__CUDACC__"])
        .args(["-D__CUDA_ARCH__=800", "draws.c"]));
    let draws = |more: &[&str], exe: &str| {
        let flags = [
            &[missing, "-ffp-contract=off", "-DFRUGL_NO_THREADS"][..],
            more,
        ]
        .concat();
        build_model(&dir, &flags, &["draws.c"], exe, &GemmLib::Portable);
        let out = Command::new(dir.join(exe)).output().unwrap();
        assert!(out.status.success(), "{exe}: {out:?}");
        String::from_utf8(out.stdout).unwrap()
    };
    let plain = draws(&[], "plain");
    assert_eq!(plain.lines().count(), 1000);
    assert_eq!(draws(&["-D__CUDACC__"], "nvcc"), plain);
    std::fs::remove_dir_all(&dir).unwrap();
}

/// Prints the bits of 1000 normal random numbers and of each function there.
const DRAWS_C: &str = r#"
#include "frugl_rt.h"

int main(void)
{
    frugl_rng r = frugl_rng_seed(7);
    int i;
    for (i = 0; i < 1000; i++) {
        double d = frugl_rng_normal(&r);
        float x = (float)d * 20.0f;
        uint64_t u;
        memcpy(&u, &d, 8);
        printf("%llx %x %x %x %x %x\n", (unsigned long long)u, (unsigned)frugl_bits(frugl_expf(x)),
               (unsigned)frugl_bits(frugl_logf(fabsf(x))), (unsigned)frugl_bits(frugl_sinf(x)),
               (unsigned)frugl_bits(frugl_cosf(x)), (unsigned)frugl_bits(frugl_powf(fabsf(x), 0.3f)));
    }
    return 0;
}
"#;

/// What a mask left out has a score far below the others. Its `exp` is 0
/// without a product that underflows, which can take three times as long.
#[test]
fn exp_of_a_masked_score_does_not_underflow() {
    if !have_cc() {
        eprintln!("masked exp: skipped, no `cc` found");
        return;
    }
    let dir = std::env::temp_dir().join(format!("frugl-c-{}-masked", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("frugl_rt.h"), frugl_codegen_c::RUNTIME).unwrap();
    std::fs::write(dir.join("masked.c"), MASKED_C).unwrap();
    build_model(&dir, &[], &["masked.c"], "masked", &GemmLib::Portable);
    run(&mut Command::new(dir.join("masked")));
    std::fs::remove_dir_all(&dir).unwrap();
}

/// Fails unless the exp of each score is 0 and nothing underflowed, and unless
/// a result that has to underflow shows that the test can see it.
const MASKED_C: &str = r#"
#include "frugl_rt.h"
#include <fenv.h>

int main(void)
{
    volatile float x[5] = {-104.0f, -104.5f, -1e9f, -3e38f, -INFINITY}, y;
    int i;
    feclearexcept(FE_ALL_EXCEPT);
    for (i = 0; i < 5; i++) {
        y = frugl_expf(x[i]);
        if (y != 0.0f || fetestexcept(FE_UNDERFLOW))
            return 1 + i;
    }
    x[0] = -100.0f;
    y = frugl_expf(x[0]);
    return y > 0.0f && fetestexcept(FE_UNDERFLOW) ? 0 : 9;
}
"#;

/// `exp` gives the interpreter's bits with the flags of a step: on NaN,
/// infinities, zeros, the ends of its range, where the result overflows or
/// becomes subnormal, on random bit patterns and on values spread over the
/// range. So do `sin` and `cos` of one value, also around multiples of pi/2:
/// without `errno` a compiler may compute both with one call of `sincosf`.
#[test]
fn exp_sin_and_cos_have_the_interpreters_bits() {
    if !have_cc() {
        eprintln!("exp: skipped, no `cc` found");
        return;
    }
    let mut x: Vec<f32> = vec![f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 0.0, -0.0];
    x.extend([
        1.0,
        -1.0,
        1e-30,
        -1e-30,
        f32::MIN_POSITIVE,
        1e-45,
        0.5,
        -0.5,
    ]);
    // Around the largest finite result, the first zero and the clamps.
    for edge in [88.72284_f32, -87.33655, -103.97208, -104.0, 89.0, 0.3465736] {
        let bits = edge.to_bits();
        x.extend((bits - 3..=bits + 3).map(f32::from_bits));
    }
    let mut rng = Rng(0x00C0_FFEE);
    x.extend((0..2000).map(|_| f32::from_bits(rng.next() as u32)));
    x.extend((0..2000).map(|i| -110.0 + 205.0 * i as f32 / 2000.0));
    for k in 0..200 {
        let bits = (k as f32 * std::f32::consts::FRAC_PI_2).to_bits();
        x.extend((bits.saturating_sub(2)..=bits + 2).map(f32::from_bits));
    }
    let n = x.len();
    let src = format!(
        "input x: f32[{n}]\n\
         %x = input(x) : f32[{n}]\n\
         %y = exp(%x) : f32[{n}]\n\
         %s = sin(%x) : f32[{n}]\n\
         %c = cos(%x) : f32[{n}]\n\
         output y = %y\noutput s = %s\noutput c = %c\n"
    );
    let g = text::parse(&src).unwrap();
    let p = schedule(&g).unwrap();
    let case = Case {
        name: "exp_bits",
        src: "",
        steps: 1,
        seed: 0,
        int_bounds: &[],
        scalars: &[],
    };
    let feed = vec![x.iter().map(|&v| v as f64).collect::<Vec<f64>>()];
    let expect = reference(&g, &case, std::slice::from_ref(&feed));
    let opts = support::options(case.name);
    let layout = frugl_plan::plan(&p).layout;
    let dir = std::env::temp_dir().join(format!("frugl-c-{}-exp", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    for (file, text) in &emit(&p, &layout, &opts).unwrap().files {
        std::fs::write(dir.join(file), text).unwrap();
    }
    let mut feed_bytes = Vec::new();
    push_values(&mut feed_bytes, DType::F32, &feed[0]);
    let feed_path = dir.join("feed.bin");
    std::fs::write(&feed_path, &feed_bytes).unwrap();
    let dump = {
        let _slot = slot();
        let gemm = GemmImpl::Portable;
        build_and_dump_with(
            &dir,
            case.name,
            (&p, &layout),
            1,
            0,
            &[],
            &feed_path,
            gemm,
            &step_flags(),
        )
    };
    let got = parse_dump(&p, &dump, 1);
    assert_eq!((got.len(), got[0].len()), (3, n));
    for (c, (what, r)) in got.iter().zip(&expect) {
        for (i, (&cv, &rv)) in c.iter().zip(r).enumerate() {
            let (cb, rb) = ((cv as f32).to_bits(), (rv as f32).to_bits());
            assert!(
                cb == rb || cv.is_nan() && rv.is_nan(),
                "{what} of {:e}: C {cb:#010x} vs interpreter {rb:#010x}",
                x[i]
            );
        }
    }
    // NaN, infinity, -infinity, 0 and -0.
    assert!(got[0][0].is_nan());
    assert_eq!(got[0][1..5], [f64::INFINITY, 0.0, 1.0, 1.0]);
    std::fs::remove_dir_all(&dir).unwrap();
}

/// Storing to bf16 and f16 rounds to nearest, ties to even, and loading
/// widens exactly, in C as in the interpreter: on ties, values just past a
/// tie, the largest finite values, infinities, NaN, signed zeros and
/// subnormals of f32, bf16 and f16, then random bit patterns. The bf16
/// copy is also read through a transposed view. Storing to i8 truncates
/// and saturates, with NaN stored as 0.
#[test]
fn bf16_f16_and_i8_round_trip_exactly() {
    let (src, bits) = round_trip();
    let g = text::parse(&src).unwrap();
    g.validate().unwrap();
    let p = schedule(&g).unwrap();
    let narrow: Vec<DType> = p
        .buffers
        .iter()
        .map(|b| b.dtype)
        .filter(|d| matches!(d, DType::BF16 | DType::F16 | DType::I8))
        .collect();
    assert_eq!(narrow, [DType::BF16, DType::F16, DType::I8]);
    if !have_cc() {
        eprintln!("round trip: skipped, no `cc` found");
        return;
    }

    let feed: Vec<f64> = bits.iter().map(|&b| f32::from_bits(b) as f64).collect();
    let mut feed_bytes = Vec::new();
    push_values(&mut feed_bytes, DType::F32, &feed);
    let case = Case {
        name: "round_trip",
        src: "",
        steps: 1,
        seed: 0,
        int_bounds: &[],
        scalars: &[],
    };
    let expect = reference(&g, &case, &[vec![feed.clone()]]);

    let opts = support::options(case.name);
    let layout = frugl_plan::plan(&p).layout;
    let files = emit(&p, &layout, &opts).unwrap().files;
    let dir = std::env::temp_dir().join(format!("frugl-c-{}-round-trip", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    for (file, text) in &files {
        std::fs::write(dir.join(file), text).unwrap();
    }
    let feed_path = dir.join("feed.bin");
    std::fs::write(&feed_path, &feed_bytes).unwrap();
    let dump = {
        let _slot = slot();
        build_and_dump(
            &dir,
            case.name,
            (&p, &layout),
            1,
            0,
            &[],
            &feed_path,
            GemmImpl::Portable,
        )
    };
    let got = parse_dump(&p, &dump, 1);
    assert_eq!(got.len(), expect.len());
    for (c, (what, r)) in got.iter().zip(&expect) {
        for (i, (&cv, &rv)) in c.iter().zip(r).enumerate() {
            let (cb, rb) = ((cv as f32).to_bits(), (rv as f32).to_bits());
            assert!(
                cb == rb || cv.is_nan() && rv.is_nan(),
                "{what}[{i}]: C {cb:#010x} vs interpreter {rb:#010x}"
            );
        }
    }
    // The values the C step stored, against rounding done by hand.
    let y = &got[got.len() - 4];
    let z = &got[got.len() - 2];
    let i = &got[got.len() - 1];
    let at = |v: &Vec<f64>, b: u32| v[bits.iter().position(|&x| x == b).unwrap()] as f32;
    assert_eq!(at(y, 0x3F80_8000), 1.0);
    assert_eq!(at(y, 0x3F81_8000).to_bits(), 0x3F82_0000);
    assert_eq!(at(y, 0x7F7F_FFFF), f32::INFINITY);
    assert_eq!(at(y, 0x7F7F_7FFF).to_bits(), 0x7F7F_0000);
    assert_eq!(at(y, 0x8000_0000).to_bits(), 0x8000_0000);
    assert_eq!(at(y, 0x0000_8000).to_bits(), 0);
    assert_eq!(at(y, 0x0001_8000).to_bits(), 0x0002_0000);
    assert_eq!(at(y, 0x007F_FFFF).to_bits(), 0x0080_0000);
    assert!(at(y, 0x7F80_0001).is_nan());
    assert_eq!(at(z, 0x3F80_1000), 1.0);
    assert_eq!(at(z, 0x477F_EFFF), 65504.0);
    assert_eq!(at(z, 0x477F_F000), f32::INFINITY);
    assert_eq!(at(z, 0x387F_F000), 2f32.powi(-14));
    assert_eq!(at(z, 0x3300_0000), 0.0);
    assert_eq!(at(z, 0x3300_0001), 2f32.powi(-24));
    assert_eq!(at(z, 0x33C0_0000), 2f32.powi(-23));
    assert_eq!(at(z, 0x3420_0000), 2f32.powi(-23));
    assert!(at(z, 0x7FC0_0000).is_nan());
    assert_eq!(at(i, 0xC02C_CCCD), -2.0);
    assert_eq!(at(i, 0x42FE_0000), 127.0);
    assert_eq!(at(i, 0x4300_0000), 127.0);
    assert_eq!(at(i, 0xC300_0000), -128.0);
    assert_eq!(at(i, 0xC301_0000), -128.0);
    assert_eq!(at(i, 0x7F80_0000), 127.0);
    assert_eq!(at(i, 0x7FC0_0000), 0.0);
    std::fs::remove_dir_all(&dir).unwrap();
}

/// A cast to i32 truncates, saturates and gives 0 for NaN.
#[test]
fn cast_to_i32_of_nan_and_large_values() {
    let src = "param x: f32[8] = [NaN, inf, -inf, 2147483648.0, -2147483904.0, 2.7, -2.7, -0.0]\ninput s: f32[1]\n\
        %x = param(x) : f32[8]\n%i = cast(%x) : i32[8]\noutput i = %i\n";
    let g = text::parse(src).unwrap();
    let out = same_bits_each_step("cast_i32", &g, 1, &[]);
    // The interpreter keeps the largest i32 as an f32, which rounds it.
    let (min, max) = (i32::MIN as f64, i32::MAX as f32 as f64);
    assert_eq!(out[0][0].1, [0.0, max, min, max, min, 2.0, -2.0, 0.0]);
}

/// A product of 0 with an infinity or NaN is NaN, so a matmul cannot leave
/// out the zeros of A.
#[test]
fn matmul_of_zeros_and_infinities() {
    let src = "param a: f32[3,2] = [0.0, 1.0, -0.0, 0.0, 1.0, 2.0]\n\
        param b: f32[2,3] = [inf, 1.0, NaN, 1.0, -inf, 2.0]\ninput s: f32[1]\n\
        %a = param(a) : f32[3,2]\n%b = param(b) : f32[2,3]\n\
        %y = matmul(%a, %b) : f32[3,3]\noutput y = %y\n";
    let out = same_bits_each_step("inf_matmul", &text::parse(src).unwrap(), 1, &[]);
    let nan: Vec<bool> = out[0][0].1.iter().map(|v| v.is_nan()).collect();
    let (t, f) = (true, false);
    assert_eq!(nan, [t, f, t, t, t, t, f, f, t]);
}

/// Quantized params store the interpreter's codes and scales for values
/// halfway between two codes, which a division by the scale finds and a
/// product with its inverse can miss. A block of zeros stores +0, as does one
/// whose scale is closer to 0 than `TINY`.
#[test]
fn quantized_ties_and_zeros() {
    let list = |v: &[f32]| {
        let v: Vec<String> = v.iter().map(|x| format!("{x:?}")).collect();
        v.join(", ")
    };
    let (mut x8, mut x4) = (vec![0.0; 32], vec![0.0; 32]);
    // Scales that bf16 holds and whose inverse f32 does not.
    for s in [1.1015625f32, 1.3046875, 1.6484375, 1.9921875] {
        for block in 0..8 {
            x8.push(127.0 * s);
            x8.extend((0..31).map(|j| ((block * 31 + j) as f32 - 123.5) * s));
        }
        x4.push(-8.0 * s);
        x4.extend((0..31).map(|j| ((j % 14) as f32 - 6.5) * s));
    }
    // The smallest scale that a block keeps and the largest that counts as 0.
    for s in [frugl_ir::TINY, frugl_ir::TINY * (1.0 - 1.0 / 256.0)] {
        x8.extend((0..32).map(|j| (127 - 8 * j) as f32 * s));
        x4.extend((0..32).map(|j| (j % 15 - 8) as f32 * s));
    }
    let (n8, n4) = (x8.len(), x4.len());
    let src = format!(
        "param a: q8[{n8}] = [{}]\nparam b: q4[{n4}] = [{}]\ninput s: f32[1]\n\
         %a = param(a) : q8[{n8}]\n%af = cast(%a) : f32[{n8}]\noutput a = %af\n\
         %b = param(b) : q4[{n4}]\n%bf = cast(%b) : f32[{n4}]\noutput b = %bf\n",
        list(&x8),
        list(&x4)
    );
    let out = same_bits_each_step("quant_ties", &text::parse(&src).unwrap(), 1, &[]);
    for (_, v) in &out[0] {
        assert!(v[..32].iter().all(|v| v.to_bits() == 0));
        let [.., kept, none] = v.as_chunks::<32>().0 else {
            unreachable!()
        };
        assert!(kept[0] != 0.0);
        assert!(none.iter().all(|v| v.to_bits() == 0));
    }
}

/// Counts the calls of the library, from any thread, in a file of its own,
/// where the name still means the library's function.
const COUNTED_SGEMM: &str = r#"
void cblas_sgemm(int order, int ta, int tb, int m, int n, int k, float alpha, const float *a,
                 int lda, const float *b, int ldb, float beta, float *c, int ldc);
int calls;
void counted_sgemm(int order, int ta, int tb, int m, int n, int k, float alpha, const float *a,
                   int lda, const float *b, int ldb, float beta, float *c, int ldc)
{
    __atomic_fetch_add(&calls, 1, __ATOMIC_RELAXED);
    cblas_sgemm(order, ta, tb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
}
"#;

/// The builds of a test that counts those calls. frugl multiplies a prompt
/// itself with FMA on x86 Linux, which some compilers use without a flag. So
/// one build leaves every product to the library, and one for each width of
/// vectors that this processor has expects frugl's own kernel. The products
/// with AMX have a test of their own.
fn counted_builds() -> Vec<Vec<&'static str>> {
    #[cfg(target_arch = "x86_64")]
    {
        let mut builds = vec![vec!["-DFRUGL_NO_AMX", "-mno-fma"]];
        let own = [
            "-DFRUGL_NO_AMX",
            "-DOWN_KERNEL",
            "-mavx2",
            "-mfma",
            "-mavx512f",
        ];
        if cfg!(target_os = "linux")
            && is_x86_feature_detected!("avx2")
            && is_x86_feature_detected!("fma")
        {
            builds.push(own[..4].to_vec());
            if is_x86_feature_detected!("avx512f") {
                builds.push(own.to_vec());
            }
        }
        builds
    }
    #[cfg(not(target_arch = "x86_64"))]
    vec![vec![]]
}

/// Whether frugl's own kernels must run a product of more than 8 rows of C, in
/// C after `frugl_rt.h`: those of a prompt or the GEMM of the file, which packs
/// the weights.
const OWN_KERNEL: &str = r#"
static int own_kernel(void)
{
#if defined(OWN_KERNEL)
    return 1;
#else
    return 0;
#endif
}
"#;

/// A product with bf16 weights whose rows of op(B) are long, as in the
/// gradient of a tied LM head, gives the library blocks of 64 columns of C,
/// or as many as 16 MiB hold: it reads all of A for each block. The blocks
/// give the product of the widened weights, also where the block does not
/// divide the columns, and write nothing past a row of C. So do frugl's own
/// kernels, which take them all without the library on x86-64 Linux with FMA.
#[test]
fn a_bf16_product_with_long_rows_runs_in_wide_blocks() {
    const MAIN: &str = r#"
#define cblas_sgemm counted_sgemm
#include "frugl_rt.h"
#include "own.h"
extern int calls;
enum { M = 9, N = 200, LDC = N + 3, K = 70000 };
static float a[M * K], wide[N * K], c[M * LDC];
static uint16_t half[N * K];
int main(void)
{
    /* Columns, the length of a row of op(B) and the blocks. 64 columns of
       70000 values are more than 16 MiB, which hold 59. */
    static const int cases[7][3] = {{1, 3000, 1}, {63, 3000, 1}, {64, 3000, 1}, {65, 3000, 2},
                                    {N, 3000, 4},  {59, K, 1},     {64, K, 2}};
    uint32_t x = 1;
    int s, tb, i, j, l;
    for (i = 0; i < M * K; i++) {
        x = x * 1664525u + 1013904223u;
        a[i] = (float)(int32_t)x / 1e9f;
    }
    for (i = 0; i < N * K; i++) {
        x = x * 1664525u + 1013904223u;
        half[i] = frugl_bf16_store((float)(int32_t)x / 1e9f);
        wide[i] = frugl_bf16_load(half[i]);
    }
    for (s = 0; s < 7; s++)
        for (tb = 0; tb < 2; tb++) {
            int n = cases[s][0], k = cases[s][1], ldb = tb ? k : n;
            for (i = 0; i < M * LDC; i++)
                c[i] = 7.0f;
            calls = 0;
            frugl_sgemm_bf16(0, tb, M, n, k, 1.0f, a, k, half, ldb, 0.0f, c, LDC);
            if (calls != (own_kernel() ? 0 : cases[s][2])) {
                printf("%d columns of %d, tb %d: %d calls of the library\n", n, k, tb, calls);
                return 1;
            }
            for (i = 0; i < M; i++)
                for (j = 0; j < LDC; j++) {
                    /* The sum in double and the size of its terms, which
                       bounds what the order of an f32 sum can change. */
                    double want = 0.0, size = 0.0;
                    float got = c[i * LDC + j];
                    for (l = 0; l < k && j < n; l++) {
                        double t = (double)a[i * k + l] * (double)wide[tb ? j * k + l : l * n + j];
                        want += t, size += fabs(t);
                    }
                    if (j >= n ? got != 7.0f : !(fabs(got - want) <= 1e-6 * size)) {
                        printf("%d columns of %d, tb %d: C[%d][%d] is %g, not %g\n", n, k, tb, i, j,
                               got, want);
                        return 1;
                    }
                }
        }
    return 0;
}
"#;
    let Some(lib) = cblas() else {
        eprintln!("bf16_blocks: skipped, no CBLAS library found");
        return;
    };
    let dir = std::env::temp_dir().join(format!("frugl-c-{}-bf16-blocks", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("frugl_rt.h"), frugl_codegen_c::RUNTIME).unwrap();
    std::fs::write(dir.join("blocks.c"), MAIN).unwrap();
    std::fs::write(dir.join("count.c"), COUNTED_SGEMM).unwrap();
    std::fs::write(dir.join("own.h"), OWN_KERNEL).unwrap();
    let _slot = slot();
    for flags in counted_builds() {
        build_model(&dir, &flags, &["blocks.c", "count.c"], "blocks", &lib);
        run(&mut Command::new(dir.join("blocks")));
        eprintln!("bf16_blocks: right calls and values with {flags:?}");
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

/// A product with bf16, q8, q4 or ternary weights that the pool splits for a library
/// widens runs of rows of B of at most 4 MiB and gives the library each run
/// once for each block of rows of C. Under 64 rows of C for each of several
/// threads, and runs of under 64 rows of B that are not all of B, stay in
/// blocks of columns. Up to 8 rows of C are dot products as before.
/// On x86-64 Linux with FMA frugl's own kernels take them all.
/// Each is the product of the widened weights for both ways to store A and
/// B, an alpha and a beta, and writes nothing past a row of C.
#[test]
fn a_split_product_with_narrow_weights_runs_in_runs_of_rows() {
    const MAIN: &str = r#"
#define cblas_sgemm counted_sgemm
#include "frugl_rt.h"
#include "own.h"
extern int calls;
FRUGL_POOL(pool)
enum { M = 130, N = 17000, K = 70000, B = (K + 1) * 38 };
static float a[(M + 2) * (K + 2)], wide[B], c[M * (N + 3)];
static uint16_t half[B], scales[B / FRUGL_QBLOCK + 1];
static uint8_t codes[B];
int main(void)
{
    /* Rows and columns of C, the length of a row of op(B) and what the
       library gets without and with tb: that many runs, each a call for
       every thread, or below zero that many blocks of columns. 127 rows
       are too few for 2 threads but not for one. 4 MiB hold 28339 rows of
       37 values, so 70000 terms for 37 columns are 3 runs without tb. With
       tb they hold 14 rows of 70000 values, under 64 and not all 37, which
       stay in blocks: here one, of up to 59 columns. 70 terms for 16384
       columns are runs of 64 and 6 without tb. For 17000 columns a run
       would be 61, so they stay in 19 blocks of 936 columns, which are 256
       KiB. With tb 65 rows of 16384 values are runs of 64 and 1, and 4 MiB
       hold 63 of the 64 rows of 16385 values, which stay in one block. 8
       rows of C are dot products without the library with tb, which need
       rows of whole blocks of codes, so these are 64 apart. Without tb
       they are one block. */
    static const int cases[9][5] = {{127, 37, K, 3, -1},     {128, 5, 9, 1, 1},
                                    {130, 37, K, 3, -1},     {130, 37, 30000, 2, -1},
                                    {130, 16384, 70, 2, 2},  {130, N, 70, -19, 2},
                                    {130, 65, 16384, 2, 2},  {130, 64, 16385, 2, -1},
                                    {8, 37, 63, -1, 0}};
    int threads = frugl_pool_threads(&pool), want_calls;
    uint32_t x = 1;
    int s, kind, ta, tb, i, j, l;
    for (i = 0; i < (M + 2) * (K + 2); i++) {
        x = x * 1664525u + 1013904223u;
        a[i] = (float)(int32_t)x / 1e9f;
    }
    for (i = 0; i < B; i++) {
        x = x * 1664525u + 1013904223u;
        half[i] = frugl_bf16_store((float)(int32_t)x / 1e9f);
        codes[i] = (uint8_t)(x >> 24);
    }
    for (i = 0; i < B / FRUGL_QBLOCK + 1; i++)
        scales[i] = frugl_bf16_store(0.01f + (float)(i % 7) * 0.003f);
    for (s = 0; s < 9; s++)
        for (kind = 0; kind < 4; kind++)
            for (ta = 0; ta < 2; ta++)
                for (tb = 0; tb < 2; tb++) {
                    int m = cases[s][0], n = cases[s][1], k = cases[s][2], ldc = n + 3;
                    int lda = (ta ? m : k) + 2, ldb = (tb ? k : n) + 1;
                    int size = (tb ? n : k) * ldb;
                    for (i = 0; i < size; i++)
                        wide[i] = kind == 0   ? frugl_bf16_load(half[i])
                                  : kind == 1 ? frugl_q8_at(codes, scales, i)
                                  : kind == 2 ? frugl_q4_at(codes, scales, i)
                                              : frugl_ternary_at(codes, scales, i);
                    for (i = 0; i < m * ldc; i++)
                        c[i] = 7.0f;
                    calls = 0;
                    if (kind == 0)
                        frugl_sgemm_bf16_split(&pool, ta, tb, m, n, k, 2.0f, a, lda, half, ldb,
                                               0.5f, c, ldc);
                    else
                        frugl_sgemm_q_split(&pool, kind - 1, ta, tb, m, n, k, 2.0f, a, lda, codes,
                                            scales, ldb, 0.5f, c, ldc);
                    want_calls = cases[s][3 + tb];
                    if (own_kernel())
                        want_calls = 0;
                    want_calls = want_calls <= 0                  ? -want_calls
                                 : threads > 1 && m < 64 * threads ? 1
                                                                   : want_calls * threads;
                    if (calls != want_calls) {
                        printf("kind %d, %d by %d of %d, ta %d, tb %d: %d calls of the library\n",
                               kind, m, n, k, ta, tb, calls);
                        return 1;
                    }
                    for (i = 0; i < m; i++)
                        for (j = 0; j < ldc; j++) {
                            /* The sum in double and the size of its terms,
                               which bounds what the order of an f32 sum
                               can change. */
                            double want = 3.5, size = 3.5;
                            float got = c[i * ldc + j];
                            /* Of a large product only the first and the
                               last row and those where the first block
                               of rows ends, to keep the test short. */
                            if (j < n && n * k > 1000 && i != 0 && i != 64 && i != 65 && i != m - 1)
                                continue;
                            for (l = 0; l < k && j < n; l++) {
                                double t = 2.0 * (double)a[ta ? l * lda + i : i * lda + l] *
                                           (double)wide[tb ? j * ldb + l : l * ldb + j];
                                want += t, size += fabs(t);
                            }
                            if (j >= n ? got != 7.0f : fabs(got - want) > 1e-6 * size) {
                                printf("kind %d, %d by %d of %d, ta %d, tb %d: C[%d][%d] is %g, "
                                       "not %g\n",
                                       kind, m, n, k, ta, tb, i, j, got, want);
                                return 1;
                            }
                        }
                }
    return 0;
}
"#;
    let Some(lib) = cblas() else {
        eprintln!("narrow_runs: skipped, no CBLAS library found");
        return;
    };
    let dir = frugl_codegen_c::new_temp_dir("c-narrow-runs").unwrap();
    std::fs::write(dir.join("frugl_rt.h"), frugl_codegen_c::RUNTIME).unwrap();
    std::fs::write(dir.join("runs.c"), MAIN).unwrap();
    std::fs::write(dir.join("count.c"), COUNTED_SGEMM).unwrap();
    std::fs::write(dir.join("own.h"), OWN_KERNEL).unwrap();
    let _slot = slot();
    for flags in counted_builds() {
        build_model(&dir, &flags, &["runs.c", "count.c"], "runs", &lib);
        for threads in ["1", "2"] {
            run(Command::new(dir.join("runs")).env("FRUGL_THREADS", threads));
        }
        eprintln!("narrow_runs: right calls and values with {flags:?}");
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

/// With a CBLAS library and FMA the products of a prompt, 9 to 256 rows of C
/// with a transposed B in bf16, q8, q4 or ternary, run without the library, and so do
/// those of more rows, in the GEMM that packs the weights. Each is the product
/// of the widened weights, with an alpha and a beta, for sizes that end inside
/// a vector, a loop and a block. It writes nothing past a row of C. 1 and 3
/// threads give the same bits, and so do runs without memory for the widened
/// rows, up to rounding.
#[cfg(target_arch = "x86_64")]
#[test]
fn a_prompt_multiplies_narrow_weights_without_the_library() {
    const MAIN: &str = r#"
#include <stdlib.h>
#if defined(NO_MEMORY)
#define malloc(size) ((void)(size), NULL)
#endif
#define cblas_sgemm counted_sgemm
#include "frugl_rt.h"
#undef malloc
extern int calls;
FRUGL_POOL(pool)
enum { M = 257, N = 133, K = 3109, LDB = 3136, SIZES = 7 };
static float a[M * (K + 2)], wide[N * LDB], c[M * (N + 3)], one[M * (N + 3)];
static uint16_t half[N * LDB], scales[N * LDB / FRUGL_QBLOCK];
static uint8_t codes[N * LDB];
static void product(int kind, frugl_pool *on, int m, int n, int k, int ldb, float beta, float *to)
{
    int i;
    for (i = 0; i < m * (n + 3); i++)
        to[i] = beta != 0.0f ? 7.0f : NAN;
    if (kind == 0)
        frugl_sgemm_bf16_split(on, 0, 1, m, n, k, 2.0f, a, k + 2, half, ldb, beta, to, n + 3);
    else
        frugl_sgemm_q_split(on, kind - 1, 0, 1, m, n, k, 2.0f, a, k + 2, codes, scales, ldb, beta,
                            to, n + 3);
}
int main(void)
{
    /* The last has a row too many for a prompt and the one before it fewer
       columns than a loop. Both go to the GEMM that packs the weights. */
    static const int cases[SIZES][3] = {{9, 4, 1},      {12, 67, 37}, {64, 64, 64}, {256, 133, 96},
                                        {11, 70, 3109}, {10, 1, 40},  {257, 9, 33}};
    uint32_t x = 1;
    int s, kind, p, i, j, l;
    for (i = 0; i < M * (K + 2); i++) {
        x = x * 1664525u + 1013904223u;
        a[i] = (float)(int32_t)x / 1e9f;
    }
    for (i = 0; i < N * LDB; i++) {
        x = x * 1664525u + 1013904223u;
        half[i] = frugl_bf16_store((float)(int32_t)x / 1e9f);
        codes[i] = (uint8_t)(x >> 24);
    }
    for (i = 0; i < N * LDB / FRUGL_QBLOCK; i++)
        scales[i] = frugl_bf16_store(0.01f + (float)(i % 7) * 0.003f);
    for (s = 0; s < SIZES; s++)
        for (kind = 0; kind < 4; kind++)
            for (p = 0; p < 2; p++) {
                int m = cases[s][0], n = cases[s][1], k = cases[s][2], ldc = n + 3;
                int ldb = (k + FRUGL_QBLOCK - 1) / FRUGL_QBLOCK * FRUGL_QBLOCK;
                float beta = p ? 0.5f : 0.0f;
                for (i = 0; i < n * ldb; i++)
                    wide[i] = kind == 0   ? frugl_bf16_load(half[i])
                              : kind == 1 ? frugl_q8_at(codes, scales, i)
                              : kind == 2 ? frugl_q4_at(codes, scales, i)
                                          : frugl_ternary_at(codes, scales, i);
                calls = 0;
                product(kind, NULL, m, n, k, ldb, beta, one);
                product(kind, &pool, m, n, k, ldb, beta, c);
#if defined(FRUGL_GEMM_VECTORS)
                int own = 1;
#else
                /* Without the GEMM that packs the weights the last goes to
                   the library, which has no memory without the rows. */
                int own = s < SIZES - 2;
#if defined(NO_MEMORY)
                calls = s == SIZES - 1;
#endif
#endif
                if (own ? calls != 0 : s == SIZES - 1 && calls == 0) {
                    printf("%d by %d of %d: %d calls of the library\n", m, n, k, calls);
                    return 1;
                }
                if (own && memcmp(one, c, sizeof(float) * (size_t)(m * ldc))) {
                    printf("%d by %d of %d: the threads change the bits\n", m, n, k);
                    return 1;
                }
                for (i = 0; i < m; i++)
                    for (j = 0; j < ldc; j++) {
                        /* The sum in double and the size of its terms, which
                           bounds what the order of an f32 sum can change. */
                        double want = p ? 3.5 : 0.0, size = want;
                        float got = c[i * ldc + j];
                        for (l = 0; l < k && j < n; l++) {
                            double t = 2.0 * (double)a[i * (k + 2) + l] * (double)wide[j * ldb + l];
                            want += t, size += fabs(t);
                        }
                        if (j >= n ? (p ? got != 7.0f : got == got)
                                   : !(fabs(got - want) <= 1e-6 * size)) {
                            printf("kind %d, %d by %d of %d: C[%d][%d] is %g, not %g\n", kind, m, n,
                                   k, i, j, got, want);
                            return 1;
                        }
                    }
            }
    return 0;
}
"#;
    let Some(lib) = cblas() else {
        eprintln!("prompt: skipped, no CBLAS library found");
        return;
    };
    let dir = frugl_codegen_c::new_temp_dir("c-prompt").unwrap();
    std::fs::write(dir.join("frugl_rt.h"), frugl_codegen_c::RUNTIME).unwrap();
    std::fs::write(dir.join("prompt.c"), MAIN).unwrap();
    std::fs::write(dir.join("count.c"), COUNTED_SGEMM).unwrap();
    let _slot = slot();
    let mut wide = vec!["-DFRUGL_NO_AMX", "-mavx2", "-mfma"];
    for next in ["", "-mavx512f"] {
        let has = match next {
            "" => is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma"),
            _ => is_x86_feature_detected!("avx512f"),
        };
        if !has {
            break;
        }
        wide.extend((!next.is_empty()).then_some(next));
        for memory in [&[][..], &["-DNO_MEMORY"]] {
            let flags = [&wide[..], memory].concat();
            build_model(&dir, &flags, &["prompt.c", "count.c"], "prompt", &lib);
            run(Command::new(dir.join("prompt")).env("FRUGL_THREADS", "3"));
        }
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

/// GEMMs that each pick their B from a table give what they give one after
/// another, for each kind of B and both ways to store A and B: the same bits
/// with the portable GEMM and up to rounding next to a library. They write
/// nothing past a row of C, need no memory and take at most 4 MiB at once, which
/// the plan does not count. An index out of range is an error.
#[test]
fn products_that_pick_the_same_matrix_run_as_one() {
    const MAIN: &str = r#"
#include <stdlib.h>
#if defined(NO_MEMORY)
#define malloc(size) ((void)(size), NULL)
#else
static size_t largest;
static void *counted(size_t size)
{
    largest = size > largest ? size : largest;
    return malloc(size);
}
#define malloc(size) counted(size)
#endif
#include "frugl_rt.h"
#undef malloc
FRUGL_POOL(pool)
enum { BATCH = 90, M = 2, N = 64, K = 96, LD = 128, MATS = 7, C = BATCH * M * (LD + 3) };
static float a[BATCH * M * LD], wide[MATS * LD * LD], c[C], want[C];
static uint16_t half[MATS * LD * LD], scales[MATS * LD * LD / FRUGL_QBLOCK];
static uint8_t codes[MATS * LD * LD];
static int32_t ix[2 * BATCH];
int main(void)
{
    uint32_t x = 1;
    int i, p, r, j, l, kind, way, m, on, status = FRUGL_OK;
    for (i = 0; i < BATCH * M * LD; i++) {
        x = x * 1664525u + 1013904223u;
        a[i] = (float)(int32_t)x / 1e9f;
    }
    for (i = 0; i < MATS * LD * LD; i++) {
        x = x * 1664525u + 1013904223u;
        wide[i] = (float)(int32_t)x / 1e9f;
        half[i] = frugl_bf16_store(wide[i]);
        codes[i] = (uint8_t)(x >> 24);
    }
    for (i = 0; i < MATS * LD * LD / FRUGL_QBLOCK; i++)
        scales[i] = frugl_bf16_store(0.01f + (float)(i % 7) * 0.003f);
    /* Matrix 5 is picked by most batches, matrix 6 by one and matrix 2 by none. */
    for (p = 0; p < BATCH; p++)
        ix[2 * p] = p == 40 ? 6 : p % 3 ? 5 : p % 2 ? 4 : p / 6 % 2 ? 0 : 3 - 2 * (p % 4 == 0);
    for (kind = 0; kind < 5; kind++)
        for (way = 0; way < 8; way++)
            for (m = 1; m <= M; m++)
                for (on = 0; on < 2; on++) {
                    int ta = way & 1, tb = way >> 1 & 1, ldc = LD + 3;
                    int n = tb ? N : K, k = tb ? K : N;
                    float beta = way >> 2 ? 0.5f : 0.0f;
                    const void *b = kind == 0 ? (void *)wide : kind == 1 ? (void *)half : (void *)codes;
                    for (i = 0; i < C; i++)
                        c[i] = want[i] = i % ldc >= n || way >> 2 ? 7.0f : NAN;
                    for (p = 0; p < BATCH; p++)
                        for (r = 0; r < m; r++)
                            for (j = 0; j < n; j++) {
                                float sum = beta != 0.0f ? 3.5f : 0.0f;
                                for (l = 0; l < k; l++) {
                                    ptrdiff_t at = ix[2 * p] * LD * LD + (tb ? j * LD + l : l * LD + j);
                                    float v = kind == 0   ? wide[at]
                                              : kind == 1 ? frugl_bf16_load(half[at])
                                              : kind == 2 ? frugl_q8_at(codes, scales, at)
                                              : kind == 3 ? frugl_q4_at(codes, scales, at)
                                                          : frugl_ternary_at(codes, scales, at);
                                    float u = a[p * M * LD + (ta ? l * M + r : r * LD + l)];
                                    sum = sum + 2.0f * u * v;
                                }
                                want[(p * M + r) * ldc + j] = sum;
                            }
                    frugl_sgemm_picked(on ? &pool : NULL, &status, NULL, 0, 0, ix, 2, MATS, BATCH, kind, ta,
                                       tb, m, n, k, 2.0f, a, M * LD, ta ? M : LD, b, scales, LD * LD, LD, beta,
                                       c, M * ldc, ldc);
                    for (i = 0; i < C; i++) {
#if defined(FRUGL_GEMM_BLAS)
                        int same = fabsf(c[i] - want[i]) <= 1e-3f;
#else
                        int same = c[i] == want[i];
#endif
                        if (!same && !(c[i] != c[i] && want[i] != want[i])) {
                            printf("kind %d, way %d, %d rows: C[%d] is %g, not %g\n", kind, way, m, i,
                                   c[i], want[i]);
                            return 1;
                        }
                    }
                }
    if (status != FRUGL_OK)
        return 2;
    for (i = -1; i <= MATS; i += MATS + 1) {
        ix[2 * 17] = i, status = FRUGL_OK;
        frugl_sgemm_picked(&pool, &status, NULL, 0, 0, ix, 2, MATS, BATCH, 3, 0, 1, 1, N, K, 1.0f, a, M * LD, LD,
                           codes, scales, LD * LD, LD, 0.0f, c, M * (LD + 3), LD + 3);
        if (status != FRUGL_ERR_INDEX) {
            printf("index %d is no error\n", i);
            return 3;
        }
    }
#if !defined(NO_MEMORY)
    /* 9000 batches that pick one matrix do not copy all rows at once. */
    ix[0] = 5, largest = 0;
    frugl_sgemm_picked(NULL, &status, NULL, 0, 0, ix, 0, MATS, 9000, 3, 0, 1, 1, N, K, 1.0f, a, 0, LD, codes,
                       scales, LD * LD, LD, 0.0f, c, 0, LD + 3);
    if (largest > 4 << 20) {
        printf("%d bytes at once\n", (int)largest);
        return 4;
    }
#endif
    return 0;
}
"#;
    if !have_cc() {
        eprintln!("picks: skipped, no `cc` found");
        return;
    }
    let dir = frugl_codegen_c::new_temp_dir("c-picks").unwrap();
    std::fs::write(dir.join("frugl_rt.h"), frugl_codegen_c::RUNTIME).unwrap();
    std::fs::write(dir.join("picks.c"), MAIN).unwrap();
    let _slot = slot();
    for lib in [Some(GemmLib::Portable), cblas()].into_iter().flatten() {
        for flags in [&[][..], &["-DNO_MEMORY"]] {
            build_model(&dir, flags, &["picks.c"], "picks", &lib);
            run(Command::new(dir.join("picks")).env("FRUGL_THREADS", "3"));
        }
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

/// The pool gives a library blocks of rows of C, or of columns if C has too
/// few rows for all threads, as the gradient of a LoRA factor does. Each is
/// the product for both ways to store A and B, an alpha and a beta, and writes
/// nothing past a row of C.
#[test]
fn a_product_of_few_rows_is_split_by_columns() {
    const MAIN: &str = r#"
#define cblas_sgemm counted_sgemm
#include "frugl_rt.h"
extern int calls;
FRUGL_POOL(pool)
enum { M = 200, N = 600, K = 40, SIZES = 6 };
static float a[M * K], b[N * K], c[M * (N + 3)];
int main(void)
{
    /* Rows and columns of C and the calls for 3 threads. */
    static const int sizes[SIZES][3] = {{16, 600, 3}, {1, 50, 3}, {17, 33, 2},
                                        {30, 20, 1},  {200, 5, 3}, {48, 600, 3}};
    int s, way, i, j, l;
    for (i = 0; i < M * K; i++)
        a[i] = (float)(i % 37 - 18);
    for (i = 0; i < N * K; i++)
        b[i] = (float)(i % 41 - 20);
    for (s = 0; s < SIZES; s++)
        for (way = 0; way < 8; way++) {
            int m = sizes[s][0], n = sizes[s][1], ta = way & 1, tb = way >> 1 & 1, ldc = n + 3;
            float beta = way >> 2 ? 0.5f : 0.0f;
            for (i = 0; i < m * ldc; i++)
                c[i] = i % ldc >= n || way >> 2 ? 7.0f : NAN;
            calls = 0;
            frugl_sgemm_split(&pool, ta, tb, m, n, K, 2.0f, a, ta ? m : K, b, tb ? K : n, beta, c,
                              ldc);
            if (calls != sizes[s][2]) {
                printf("%d by %d, way %d: %d calls of the library\n", m, n, way, calls);
                return 1;
            }
            for (i = 0; i < m; i++)
                for (j = 0; j < ldc; j++) {
                    /* Whole numbers and halves, so every sum is exact. */
                    float want = 7.0f * beta;
                    for (l = 0; l < K && j < n; l++)
                        want += 2.0f * a[ta ? l * m + i : i * K + l] * b[tb ? j * K + l : l * n + j];
                    if (c[i * ldc + j] != (j < n ? want : 7.0f)) {
                        printf("%d by %d, way %d: C[%d][%d] is %g, not %g\n", m, n, way, i, j,
                               c[i * ldc + j], want);
                        return 1;
                    }
                }
        }
    return 0;
}
"#;
    let Some(lib) = cblas() else {
        eprintln!("split_columns: skipped, no CBLAS library found");
        return;
    };
    let dir = frugl_codegen_c::new_temp_dir("c-split-columns").unwrap();
    std::fs::write(dir.join("frugl_rt.h"), frugl_codegen_c::RUNTIME).unwrap();
    std::fs::write(dir.join("columns.c"), MAIN).unwrap();
    std::fs::write(dir.join("count.c"), COUNTED_SGEMM).unwrap();
    let _slot = slot();
    build_model(&dir, &[], &["columns.c", "count.c"], "columns", &lib);
    run(Command::new(dir.join("columns")).env("FRUGL_THREADS", "3"));
    std::fs::remove_dir_all(&dir).unwrap();
}

/// With a CBLAS library and AMX a product with bf16 weights runs in tiles,
/// without a flag for the compiler. Each is right up to the rounding of f32
/// sums, for sizes that end inside a tile, two tiles and a packed block, both
/// ways to store B and an alpha. Infinite values stay so. It writes nothing past a
/// row of C and 1 and 3 threads give the same bits. The library multiplies what
/// AMX does not take: an A that is transposed, a C that counts, a run without
/// memory to pack in and a processor without AMX. The same program runs there.
#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
#[test]
fn a_bf16_product_runs_in_the_tiles_of_amx() {
    const MAIN: &str = r#"
#include <stdlib.h>
#include <cpuid.h>
#if defined(NO_MEMORY)
#define malloc(size) ((void)(size), NULL)
#endif
#if defined(OLD_PROCESSOR)
#define __get_cpuid_count(leaf, sub, a, b, c, d) 0
#endif
#define cblas_sgemm counted_sgemm
#include "frugl_rt.h"
#undef malloc
extern int calls;
FRUGL_POOL(pool)
enum { M = 70, N = 101, K = 2085, SIZES = 9 };
static float a[M * K], wide[N * K], c[M * (N + 3)], one[M * (N + 3)];
static uint16_t half[N * K];
int main(void)
{
    static const int sizes[SIZES][3] = {{9, 1, 1},     {16, 16, 32},   {17, 33, 31},
                                        {32, 32, 64},  {33, 101, 33},  {40, 48, 1024},
                                        {32, 49, 1025}, {18, 33, 2085}, {31, 17, 100}};
#if defined(FRUGL_AMX) && !defined(NO_MEMORY)
    int tiles = frugl_amx_ready();
#else
    int tiles = 0;
#endif
    uint32_t x = 1;
    int s, way, i, j, l;
    for (i = 0; i < M * K; i++) {
        x = x * 1664525u + 1013904223u;
        a[i] = (float)(int32_t)x / 1e9f;
    }
    for (i = 0; i < N * K; i++) {
        x = x * 1664525u + 1013904223u;
        half[i] = frugl_bf16_store((float)(int32_t)x / 1e9f);
        wide[i] = frugl_bf16_load(half[i]);
    }
    for (s = 0; s < SIZES; s++)
        for (way = 0; way < 6; way++) {
            /* B as it is and transposed, then the same with A transposed and
               with a beta. */
            int m = sizes[s][0], n = sizes[s][1], k = sizes[s][2], tb = way & 1, ta = way / 2 == 1;
            int ldb = tb ? k : n, lda = ta ? m : k, ldc = n + 3, on;
            float beta = way / 2 == 2 ? 0.5f : 0.0f;
            for (on = 0; on < 2; on++) {
                for (i = 0; i < m * ldc; i++)
                    c[i] = i % ldc >= n || beta != 0.0f ? 7.0f : NAN;
                calls = 0;
                frugl_sgemm_bf16_split(on ? &pool : NULL, ta, tb, m, n, k, 2.0f, a, lda, half, ldb,
                                       beta, c, ldc);
                if (tiles && way < 2 && calls != 0) {
                    printf("%d by %d of %d, way %d: %d calls of the library\n", m, n, k, way,
                           calls);
                    return 1;
                }
                if (!on)
                    memcpy(one, c, sizeof c);
                else if (tiles && way < 2 && memcmp(one, c, sizeof(float) * (size_t)(m * ldc))) {
                    printf("%d by %d of %d, way %d: the threads change C\n", m, n, k, way);
                    return 1;
                }
                for (i = 0; i < m; i++)
                    for (j = 0; j < ldc; j++) {
                        double want = 7.0 * beta, size = fabs(want);
                        float got = c[i * ldc + j];
                        for (l = 0; l < k && j < n; l++) {
                            double t = 2.0 * (double)a[ta ? l * m + i : i * k + l] *
                                       (double)wide[tb ? j * k + l : l * n + j];
                            want += t, size += fabs(t);
                        }
                        if (j >= n ? got != 7.0f : !(fabs(got - want) <= 1e-6 * size)) {
                            printf("%d by %d of %d, way %d: C[%d][%d] is %g, not %g\n", m, n, k, way,
                                   i, j, got, want);
                            return 1;
                        }
                    }
            }
        }
    /* Rows of an infinite value, the largest one and three others. */
    for (i = 0; i < 12; i++)
        a[i] = i == 0 ? INFINITY : i == 1 ? 3.4e38f : 1.0f / (float)i;
    half[0] = frugl_bf16_store(0.5f);
    frugl_sgemm_bf16(0, 0, 12, 1, 1, 1.0f, a, 1, half, 1, 0.0f, c, 1);
    for (i = 0; i < 12; i++)
        if (i != 1 ? c[i] != 0.5f * a[i] : !(c[i] >= 1.7e38f)) {
            printf("half of %g is %g\n", a[i], c[i]);
            return 1;
        }
    printf("%d\n", tiles);
    return 0;
}
"#;
    let Some(lib) = cblas() else {
        eprintln!("amx: skipped, no CBLAS library found");
        return;
    };
    let dir = frugl_codegen_c::new_temp_dir("c-amx").unwrap();
    std::fs::write(dir.join("frugl_rt.h"), frugl_codegen_c::RUNTIME).unwrap();
    std::fs::write(dir.join("amx.c"), MAIN).unwrap();
    std::fs::write(dir.join("count.c"), COUNTED_SGEMM).unwrap();
    let _slot = slot();
    for flags in [
        &[][..],
        &["-DFRUGL_NO_THREADS"],
        &["-DOLD_PROCESSOR"],
        &["-DNO_MEMORY"],
    ] {
        build_model(&dir, flags, &["amx.c", "count.c"], "amx", &lib);
        let out = Command::new(dir.join("amx"))
            .env("FRUGL_THREADS", "3")
            .output()
            .unwrap();
        assert!(out.status.success(), "{flags:?}: {out:?}");
        let tiles = String::from_utf8_lossy(&out.stdout).trim() == "1";
        let never = flags == ["-DOLD_PROCESSOR"] || flags == ["-DNO_MEMORY"];
        assert!(!(never && tiles), "{flags:?}");
        eprintln!("amx: right values with {flags:?}, tiles {tiles}");
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

/// The portable GEMM does what `frugl_rt.h` says for every alpha and beta,
/// which the C backend's own kernels leave at 1 and 0: each element of C
/// starts from beta * C and adds the products in the order of k. With a
/// beta of 0 it does not read C, and it writes nothing past a row of C. The
/// sizes end inside a panel, a tile and a packed block. B is f32, bf16, q8 or
/// q4. The bits are the same on a pool, with the vectors of this processor, without memory to pack in and
/// with a malloc that has one block, as in a web page.
#[test]
fn portable_gemm_with_alpha_and_beta() {
    const MAIN: &str = r#"
#include <stdlib.h>
#if defined(NO_MEMORY)
#define malloc(size) ((void)(size), NULL)
#elif defined(ONE_BLOCK)
static float block[1100 * 256];
#define malloc(size) ((size) <= sizeof block ? (void *)block : NULL)
#define free(p) ((void)(p))
#endif
#include "frugl_rt.h"
#undef malloc
#undef free
FRUGL_POOL(pool)
enum { LD = 1088, ROWS = 90, SIZES = 11 };
static float a[LD * LD], b[LD * LD], wide[LD * LD], c[LD * ROWS], want[LD * ROWS];
static uint16_t half[LD * LD], scales[LD * LD / FRUGL_QBLOCK];
static uint8_t codes[LD * LD];

/* C = al * op(A) * op(B) + be * C with B as f32, bf16, q8, q4 or ternary,
   on the pool or without it. */
static void product(int kind, frugl_pool *on, int ta, int tb, int m, int n, int k, float al,
                    float be)
{
    if (kind == 0 && on)
        frugl_sgemm_split(on, ta, tb, m, n, k, al, a, LD, b, LD, be, c, LD);
    else if (kind == 0)
        frugl_sgemm(ta, tb, m, n, k, al, a, LD, b, LD, be, c, LD);
    else if (kind == 1 && on)
        frugl_sgemm_bf16_split(on, ta, tb, m, n, k, al, a, LD, half, LD, be, c, LD);
    else if (kind == 1)
        frugl_sgemm_bf16(ta, tb, m, n, k, al, a, LD, half, LD, be, c, LD);
    else if (on)
        frugl_sgemm_q_split(on, kind - 2, ta, tb, m, n, k, al, a, LD, codes, scales, LD, be, c,
                            LD);
    else
        frugl_sgemm_q(kind - 2, ta, tb, m, n, k, al, a, LD, codes, scales, LD, be, c, LD);
}

int main(void)
{
    static const int size[SIZES][3] = {{1, 1, 1},   {7, 9, 3},    {61, 17, 300},  {13, 260, 5},
                                       {2, 33, 7},  {3, 31, 256}, {5, 64, 257},   {8, 40, 2},
                                       {12, 32, 9}, {86, 45, 30}, {15, 1061, 11}};
    static const float alpha[3] = {1.0f, 0.3f, -1.5f}, beta[3] = {0.0f, 1.0f, 0.7f};
    uint32_t x = 1;
    int kind, s, t, p, i, j, l;
    for (i = 0; i < LD * LD; i++) {
        x = x * 1664525u + 1013904223u;
        a[i] = (float)(int32_t)x / 1e9f;
        x = x * 1664525u + 1013904223u;
        b[i] = (float)(int32_t)x / 1e9f;
        half[i] = frugl_bf16_store(b[i]);
        codes[i] = (uint8_t)(x >> 24);
    }
    for (i = 0; i < LD * LD / FRUGL_QBLOCK; i++)
        scales[i] = frugl_bf16_store(0.01f + (float)(i % 7) * 0.003f);
    for (kind = 0; kind < 5; kind++) {
        for (i = 0; i < LD * LD; i++)
            wide[i] = kind == 0   ? b[i]
                      : kind == 1 ? frugl_bf16_load(half[i])
                      : kind == 2 ? frugl_q8_at(codes, scales, i)
                      : kind == 3 ? frugl_q4_at(codes, scales, i)
                                  : frugl_ternary_at(codes, scales, i);
        for (s = 0; s < SIZES; s++)
            for (t = 0; t < 8; t++)
                for (p = 0; p < 9; p++) {
                    int ta = t & 1, tb = t >> 1 & 1, m = size[s][0], n = size[s][1], k = size[s][2];
                    float al = alpha[p % 3], be = beta[p / 3];
                    for (i = 0; i < LD * ROWS; i++)
                        want[i] = c[i] = be == 0.0f ? NAN : b[i];
                    for (i = 0; i < m; i++)
                        for (j = 0; j < n; j++) {
                            float sum = be == 0.0f ? 0.0f : be * c[i * LD + j];
                            for (l = 0; l < k; l++) {
                                float v = al * (ta ? a[l * LD + i] : a[i * LD + l]);
                                sum = sum + v * (tb ? wide[j * LD + l] : wide[l * LD + j]);
                            }
                            want[i * LD + j] = sum;
                        }
                    product(kind, t < 4 ? NULL : &pool, ta, tb, m, n, k, al, be);
                    if (memcmp(c, want, sizeof c)) {
                        printf("kind %d, size %d, ta %d, tb %d, alpha %g, beta %g, pool %d\n", kind, s,
                               ta, tb, al, be, t >> 2);
                        return 1;
                    }
                }
    }
    return 0;
}
"#;
    if !have_cc() {
        eprintln!("gemm: skipped, no `cc` found");
        return;
    }
    let dir = std::env::temp_dir().join(format!("frugl-c-{}-gemm", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("frugl_rt.h"), frugl_codegen_c::RUNTIME).unwrap();
    std::fs::write(dir.join("gemm.c"), MAIN).unwrap();
    let _slot = slot();
    let native: &[&str] = match cfg!(target_arch = "x86_64") {
        true => &["-march=native", "-ffp-contract=off"],
        false => &["-ffp-contract=off"],
    };
    for (exe, flags) in [
        ("gemm", &[][..]),
        ("native", native),
        // The loops of the systems other than Linux on x86-64.
        ("plain", &["-U__linux__"]),
        ("no_memory", &["-DNO_MEMORY"]),
        ("one_block", &["-DONE_BLOCK", "-DFRUGL_NO_THREADS"]),
    ] {
        build_model(&dir, flags, &["gemm.c"], exe, &GemmLib::Portable);
        run(Command::new(dir.join(exe)).env("FRUGL_THREADS", "3"));
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

/// A few rows times a B that is not transposed have the bits of the dot products
/// of the same columns, for B in bf16, q8, q4 and ternary and sizes that end inside a
/// block and a run of columns.
#[test]
fn rows_of_an_untransposed_product_have_the_bits_of_dot_products() {
    const MAIN: &str = r#"
#include "frugl_rt.h"
enum { LD = 640 };
static float a[LD * LD], c[8 * LD];
static uint16_t half[LD * LD], scales[LD * LD / FRUGL_QBLOCK];
static uint8_t codes[LD * LD];
int main(void)
{
    /* m, the first and the last column, k */
    static const int size[6][4] = {{1, 0, 1, 1},     {1, 0, 600, 37},   {3, 5, 300, 64},
                                   {8, 32, 289, 15}, {2, 255, 512, 96}, {1, 0, 256, 0}};
    uint32_t x = 1;
    int i, j, s, ta, kind;
    for (i = 0; i < LD * LD; i++) {
        x = x * 1664525u + 1013904223u;
        a[i] = (float)(int32_t)x / 1e9f;
        half[i] = frugl_bf16_store(a[i]);
        codes[i] = (uint8_t)(x >> 24);
    }
    for (i = 0; i < LD * LD / FRUGL_QBLOCK; i++)
        scales[i] = frugl_bf16_store(0.01f + (float)(i % 7) * 0.003f);
    for (kind = 0; kind < 4; kind++)
        for (ta = 0; ta < 2; ta++)
            for (s = 0; s < 6; s++) {
                int m = size[s][0], lo = size[s][1], hi = size[s][2], k = size[s][3];
                frugl_gemm g;
                frugl_gemm_init(&g, ta, 0, m, LD, k, 1.0f, a, LD, NULL, LD, 0.0f, c, LD);
                if (kind == 0)
                    g.bh = half;
                else
                    g.bq = codes, g.bs = scales, g.bits = 16 >> kind;
                for (i = 0; i < 8 * LD; i++)
                    c[i] = 7.0f;
                frugl_bf16_add_rows(&g, lo, hi);
                for (i = 0; i < 8; i++)
                    for (j = 0; j < LD; j++) {
                        float want = 7.0f;
                        if (i < m && j >= lo && j < hi)
                            want = kind ? frugl_q_dot(&g, i, j) : frugl_bf16_dot(&g, i, j);
                        if (memcmp(&want, &c[i * LD + j], sizeof want)) {
                            printf("kind %d, ta %d, size %d: C[%d][%d] is %g, not %g\n", kind, ta,
                                   s, i, j, c[i * LD + j], want);
                            return 1;
                        }
                    }
            }
    return 0;
}
"#;
    if !have_cc() {
        eprintln!("add_rows: skipped, no `cc` found");
        return;
    }
    let dir = std::env::temp_dir().join(format!("frugl-c-{}-add-rows", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("frugl_rt.h"), frugl_codegen_c::RUNTIME).unwrap();
    std::fs::write(dir.join("rows.c"), MAIN).unwrap();
    let _slot = slot();
    let native: &[&str] = match cfg!(target_arch = "x86_64") {
        true => &["-march=native"],
        false => &[],
    };
    for (exe, flags) in [("rows", &[][..]), ("native", native)] {
        build_model(&dir, flags, &["rows.c"], exe, &GemmLib::Portable);
        run(&mut Command::new(dir.join(exe)));
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

/// A model with only small kernels never starts the thread pool. OpenBLAS is
/// still on one thread whenever a product calls it, or the library's own
/// threads would take every core for products too small to split. This
/// holds with and without the pool, also after a product of bf16 or
/// quantized weights, which some processors compute without the library.
#[test]
fn a_small_product_keeps_openblas_on_one_thread() {
    const MAIN: &str = r#"
/* Calls of the library go to the function below. */
#define cblas_sgemm seen_sgemm
#include "frugl_rt.h"
int openblas_get_num_threads(void);
void openblas_set_num_threads(int n);
static int most;
void seen_sgemm(int order, int ta, int tb, int m, int n, int k, float alpha, const float *a,
                int lda, const float *b, int ldb, float beta, float *c, int ldc)
{
    int threads = openblas_get_num_threads();
    (void)order, (void)ta, (void)tb, (void)m, (void)n, (void)k, (void)alpha, (void)a;
    (void)lda, (void)b, (void)ldb, (void)beta, (void)c, (void)ldc;
    most = threads > most ? threads : most;
}
static float a[1024], b[1024], c[1024];
static uint16_t bh[1024], scale[1024];
static uint8_t bq[1024];
int main(int argc, char **argv)
{
    /* More than one, also where the machine has one processor. */
    openblas_set_num_threads(4);
    switch (argv[argc - 1][0]) {
    case 'f': break;
    case 'h': frugl_sgemm_bf16(0, 0, 16, 16, 16, 1.0f, a, 16, bh, 16, 0.0f, c, 16); break;
    default: frugl_sgemm_q(0, 0, 0, 32, 32, 32, 1.0f, a, 32, bq, scale, 32, 0.0f, c, 32);
    }
    frugl_sgemm(0, 0, 8, 8, 8, 1.0f, a, 8, b, 8, 0.0f, c, 8);
    printf("%d\n", most);
    return 0;
}
"#;
    let lib = match cblas() {
        Some(GemmLib::Cblas(lib)) if lib.threads == Some(LibThreads::OpenBlas) => lib,
        _ => {
            eprintln!("one_thread: skipped, no OpenBLAS found");
            return;
        }
    };
    let dir = std::env::temp_dir().join(format!("frugl-c-{}-one-thread", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("frugl_rt.h"), frugl_codegen_c::RUNTIME).unwrap();
    std::fs::write(dir.join("one.c"), MAIN).unwrap();
    let _slot = slot();
    for flags in [
        &["-DFRUGL_NO_AMX"][..],
        &["-DFRUGL_NO_AMX", "-DFRUGL_NO_THREADS"],
    ] {
        build_model(&dir, flags, &["one.c"], "one", &GemmLib::Cblas(lib.clone()));
        for product in ["f32", "half", "quantized"] {
            let out = Command::new(dir.join("one")).arg(product).output().unwrap();
            assert!(out.status.success(), "{product} with {flags:?}: {out:?}");
            let threads = String::from_utf8_lossy(&out.stdout);
            assert_eq!(threads.trim(), "1", "{product} with {flags:?}");
        }
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

/// The matrices fit in the memory that a computer can address, but the
/// multiply-adds of their product do not fit in 64 bits.
#[test]
fn a_matmul_of_2_pow_66_multiply_adds_is_emitted() {
    let n = 1usize << 22;
    let g = text::parse(&format!(
        "input a: f32[{n},{n}]\n%a = input(a) : f32[{n},{n}]\n\
         %b = matmul(%a, %a) : f32[{n},{n}]\noutput b = %b\n"
    ))
    .unwrap();
    let p = schedule(&g).unwrap();
    let KernelBody::Gemm(m) = &p.kernels[0].body else {
        panic!("the matmul is no GEMM");
    };
    assert_eq!(m.work(), usize::MAX);
    let opts = Options::named("wide");
    emit(&p, &Layout::no_reuse(&p), &opts).unwrap();
}

/// Two attentions of `t` tokens in 2 batches of 2 heads, whose loss trains
/// their weights. They share the keys and the values. A token of the first
/// sees those whose tiles of 64 have the same `tile` as its own, and one of
/// the second itself and those with the same `id`.
fn masked_train(t: usize, k: usize, n: usize) -> String {
    let all = format!("2,2,{t},{t}");
    let one = format!("2,1,{t},{t}");
    let c = 2 * (2 * k + k + n);
    let heads = |name: &str, first: usize, k: usize| {
        let to = first + 2 * k;
        format!(
            "%{name}0 = slice(%y, start=[0,0,{first}], end=[2,{t},{to}]) : f32[2,{t},{}]\n\
             %{name}1 = reshape(%{name}0) : f32[2,{t},2,{k}]\n\
             %{name} = permute(%{name}1, perm=[0,2,1,3]) : f32[2,2,{t},{k}]\n",
            2 * k
        )
    };
    let look = |i: usize, q: &str, mask: &str| {
        format!(
            "%s{i} = matmul(%{q}, %k, tb) : f32[{all}]\n\
             %z{i} = mul(%s{i}, %by) : f32[{all}]\n\
             %w{i} = where({mask}, %z{i}, %low) : f32[{all}]\n\
             %p{i} = softmax(%w{i}) : f32[{all}]\n\
             %o{i} = matmul(%p{i}, %v) : f32[2,2,{t},{n}]\n"
        )
    };
    let same = |name: &str, len: usize| {
        format!(
            "%{name} = input({name}) : i32[2,{len}]\n\
             %{name}q = reshape(%{name}) : i32[2,1,{len},1]\n\
             %{name}k = reshape(%{name}) : i32[2,1,1,{len}]\n\
             %{name}r = broadcast(%{name}q) : i32[2,1,{len},{len}]\n\
             %{name}c = broadcast(%{name}k) : i32[2,1,{len},{len}]\n\
             %{name}s = eq(%{name}r, %{name}c) : bool[2,1,{len},{len}]\n"
        )
    };
    let tiles = t / 64;
    format!(
        "param w: f32[{c},32] = normal(0.2)\ninput x: f32[2,{t},32]\n\
         input tile: i32[2,{tiles}]\ninput id: i32[2,{t}]\n\
         %x = input(x) : f32[2,{t},32]\n%w = param(w) : f32[{c},32]\n\
         %y = matmul(%x, %w, tb) : f32[2,{t},{c}]\n{}{}{}{}{}{}\
         %tile5 = reshape(%tiles) : bool[2,1,{tiles},1,{tiles},1]\n\
         %tile6 = broadcast(%tile5) : bool[2,1,{tiles},64,{tiles},64]\n\
         %one = reshape(%tile6) : bool[{one}]\n\
         %row = iota(axis=2) : i32[{one}]\n%col = iota(axis=3) : i32[{one}]\n\
         %self = eq(%row, %col) : bool[{one}]\n%yes = const(1) : bool[{one}]\n\
         %two = where(%self, %yes, %ids) : bool[{one}]\n\
         %ones = broadcast(%one) : bool[{all}]\n%twos = broadcast(%two) : bool[{all}]\n\
         %by = const(0.2) : f32[{all}]\n%low = const(-inf) : f32[{all}]\n{}{}\
         %o = add(%o0, %o1) : f32[2,2,{t},{n}]\n%sq = mul(%o, %o0) : f32[2,2,{t},{n}]\n\
         %loss = reduce_sum(%sq, axes=[0,1,2,3]) : f32[]\noutput loss = %loss\n",
        heads("q", 0, k),
        heads("r", 2 * k, k),
        heads("k", 4 * k, k),
        heads("v", 6 * k, n),
        same("tile", tiles),
        same("id", t),
        look(0, "q", "%ones"),
        look(1, "r", "%twos"),
    )
}

/// The C of fused masked attention, as a shape that Metal refused runs it,
/// stays within the usual error of the interpreter. The step trains two
/// attentions with masks of their own.
#[test]
fn masked_attention_learns_by_tiles() {
    if !have_cc() {
        eprintln!("masked: skipped, no `cc` found");
        return;
    }
    let (t, k, n) = (64, 8, 8);
    let fwd = text::parse(&masked_train(t, k, n)).unwrap();
    fwd.validate().unwrap();
    let g = build_step(&fwd, "loss", Optimizer::Sgd).unwrap().graph;
    let p = schedule_for(&g, Target::Metal).unwrap();
    let parts: Vec<Part> = (p.kernels.iter())
        .filter_map(|k| match &k.body {
            KernelBody::Masked(a) => Some(a.part),
            _ => None,
        })
        .collect();
    let count = |part| parts.iter().filter(|&&x| x == part).count();
    assert_eq!([Part::Values, Part::Queries, Part::Keys].map(count), [2; 3]);
    let src: &'static str = Box::leak(text::print(&g).into_boxed_str());
    masked_in_c(Case {
        name: "masked",
        src,
        steps: 1,
        seed: 23,
        int_bounds: &[("tile", 2), ("id", 9)],
        scalars: &[("lr", 1.0)],
    });
}

/// A query that the mask hides from every key gives NaN, as in the
/// interpreter.
#[test]
fn a_query_without_keys_gives_nan() {
    if !have_cc() {
        eprintln!("masked_hidden: skipped, no `cc` found");
        return;
    }
    let src = include_str!("support/masked_hidden.fgir");
    let p = schedule_for(&text::parse(src).unwrap(), Target::Metal).unwrap();
    let mut kernels = p.kernels.iter();
    assert!(kernels.any(|k| matches!(k.body, KernelBody::Masked(_))));
    let out = masked_in_c(Case {
        name: "masked_hidden",
        src,
        steps: 1,
        seed: 5,
        int_bounds: &[("id", 9)],
        scalars: &[],
    });
    // Token 5 of each of the 2 heads has 8 values.
    for (i, v) in out[0].iter().enumerate() {
        assert_eq!(v.is_nan(), i / 8 % 128 == 5, "{i}: {v}");
    }
}

/// Runs the C of `case` scheduled for Metal and compares it with the
/// interpreter, relative to each tensor's largest value because the kernels
/// by tiles add in another order. frugl's own kernels do not have these.
fn masked_in_c(case: Case) -> Vec<Vec<f64>> {
    let g = text::parse(case.src).unwrap();
    let mut p = schedule_for(&g, Target::Metal).unwrap();
    frugl_plan::update_in_place(&mut p);
    let layout = frugl_plan::plan(&p).layout;
    frugl_plan::verify(&p, &layout).unwrap();
    let n = case.name;
    let emitted = emit(&p, &layout, &support::options(n)).unwrap();
    let mut rng = Rng(0x9E37_79B9 ^ case.seed.wrapping_add(1));
    let feeds: Vec<Feed> = (0..case.steps)
        .map(|_| gen_feed(&g, &case, &mut rng))
        .collect();
    let expect = reference(&g, &case, &feeds);
    let dir: PathBuf = std::env::temp_dir().join(format!("frugl-c-{}-{n}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    for (file, text) in &emitted.files {
        std::fs::write(dir.join(file), text).unwrap();
    }
    let feed = dir.join("feed.bin");
    std::fs::write(&feed, feed_bytes(&g, &case, &feeds)).unwrap();
    let sources = [format!("{n}.c"), format!("{n}_main.c")];
    let sources = sources.each_ref().map(String::as_str);
    build_model(&dir, &STRICT, &sources, n, &GemmLib::Portable);
    let dump = run_and_dump(&dir, n, case.steps, case.seed, case.scalars, &feed);
    let got = parse_dump(&p, &dump, case.steps);
    errors(&got, &expect, |what, i, cv, rv, e| {
        assert!(
            e.norm <= TOL,
            "{n} {what}[{i}]: C {cv} vs interpreter {rv} (relative error {:e}, to tensor max {:e})",
            e.elem,
            e.norm
        );
    });
    std::fs::remove_dir_all(&dir).unwrap();
    got
}

/// With [`frugl_codegen_c::emit_on_threads`] a small step runs on threads too.
#[test]
fn a_small_step_on_threads() {
    let m = frugl_front::compile(include_str!("../../../examples/tiny/tiny.frugl")).unwrap();
    let p = schedule(&m.graph).unwrap();
    let layout = Layout::no_reuse(&p);
    let opts = Options::named("m");
    let split = |s: frugl_codegen_c::CSource| {
        let text: String = s.files.iter().map(|f| f.1.as_str()).collect();
        text.matches("_pool, ").count()
    };
    let few = split(emit_library(&[(&p, &layout, opts.clone())], |_| false).unwrap());
    let all = split(frugl_codegen_c::emit_on_threads(&p, &layout, &opts).unwrap());
    assert!(all > few, "{all} and {few} splits");
}
