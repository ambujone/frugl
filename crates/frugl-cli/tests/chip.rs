//! `frugl build --target c`: the C of a model for a chip gives the bits of the
//! interpreter, here and on a Cortex-M33 in QEMU. The tests of the chip need
//! `arm-none-eabi-gcc` and `qemu-system-arm`. frugl works without them, so
//! where one is missing they pass with a note, also with
//! `FRUGL_REQUIRE_TOOLS=1`. That fails only what misses a C compiler.

#[path = "../../frugl-codegen-c/tests/support/tools.rs"]
mod tools;

use frugl_codegen_c::{CC, cc_is_gcc, new_temp_dir};
use frugl_interp::{Env, Tensor, eval_graph};
use frugl_ir::{DType, Graph, Op, Output};
use frugl_plan::store_params;
use frugl_train::{RunOptions, Trainer, Weights};
use std::fmt::Write;
use std::path::{Path, PathBuf};
use std::process::Command;
use tools::have_cc;

/// Reads bytes of a sensor and picks one of five classes. The rows of a batch
/// and the channels have the same number.
const PICKS: &str = "
const B = 8; const T = 40; const S = 3; const C = 8; const K = 5;
model Picks {
  param a: f32[C, S, 4, 1] = normal(0.3);
  param a_b: f32[C] = normal(0.3);
  param b: f32[K, C] = normal(0.3);
  param mix: f32[K, 32] = normal(0.3);
  param back: f32[32, K] = normal(0.3);
}
fn forward(m: Picks, x: f32[B, T, S]) -> f32[B, K] {
  let h = reshape(permute(x as i8 as f32, 0, 2, 1), B, S, T, 1);
  let h = max(conv2d(h, m.a, stride = 3) / 32.0 + reshape(m.a_b, C, 1, 1), 0.0);
  let h = linear(sqrt(mean(reshape(h, B, C, 13), -1)), m.b);
  let wave = sin(arange(K) * 0.7) + 1.0;
  return tanh(h) * wave + tanh(linear(linear(h, m.back), m.mix));
}
train picks {
  model Picks;
  data train = columns(\"train.safetensors\");
  batch x: f32[B, T, S], label: i32[B];
  loss mean(cross_entropy(forward(model, batch.x), batch.label));
  optimizer AdamW(lr = 1e-3);
  steps 10;
}
";

/// Gives two numbers from two columns, one of which joins late.
const NUMBERS: &str = "
const B = 16; const H = 32;
model Numbers {
  param a: f32[H, 6] = normal(0.4);
  param b: f32[2, H] = normal(0.4);
  param bias: f32[2] = normal(0.4);
}
fn forward(m: Numbers, x: f32[B, 6], extra: f32[B, 2]) -> f32[B, 2] {
  let h = linear(x, m.a);
  return linear(h * rsqrt(mean(h * h, -1, keep) + 1e-5), m.b) + extra + m.bias;
}
fn error(a: f32[B, 2], b: f32[B, 2]) -> f32[] { return mean((a - b) ** 2.0); }
train numbers {
  model Numbers;
  data train = columns(\"train.safetensors\");
  batch x: f32[B, 6], extra: f32[B, 2], y: f32[B, 2];
  loss error(forward(model, batch.x, batch.extra), batch.y);
  optimizer AdamW(lr = 1e-3);
  steps 10;
}
";

/// Writes a text, with a table of positions that takes sin and cos.
const WRITES: &str = "
const V = 19; const C = 32; const L = 2; const NH = 4; const HS = C / NH; const R = HS / 2;
const B = 4; const T = 24;
model Writes {
  param wte: f32[V, C] = normal(0.4);
  param q_w: f32[L, C, C] = normal(0.2);
  param o_w: f32[L, C, C] = normal(0.2);
  param up_w: f32[L, 40, C] = normal(0.2);
  param down_w: f32[L, C, 40] = normal(0.2);
}
fn rope(x: f32[B, NH, T, HS], ct: f32[T, R], st: f32[T, R]) -> f32[B, NH, T, HS] {
  let a = x[:, :, :, 0:R];
  let b = x[:, :, :, R:HS];
  return concat(a * ct - b * st, b * ct + a * st, axis = -1);
}
fn forward(m: Writes, idx: i32[B, T]) -> f32[B, T, V] {
  let angle = arange(T).reshape(T, 1) * exp(arange(R) * (-log(10000.0) / R));
  var x = m.wte[idx];
  for l in 0..L {
    let h = x * rsqrt(mean(x * x, -1, keep) + 1e-5);
    let q = rope((h @ m.q_w[l].T).reshape(B, T, NH, HS).permute(0, 2, 1, 3), cos(angle), sin(angle));
    let p = softmax(causal_mask(q @ q.T * 0.5), -1);
    x = x + (p @ q).permute(0, 2, 1, 3).reshape(B, T, C) @ m.o_w[l].T;
    x = x + tanh(x @ m.up_w[l].T) @ m.down_w[l].T;
  }
  return x @ m.wte.T;
}
train writes {
  model Writes;
  data train = tokens(\"train.bin\", B, T);
  loss mean(cross_entropy(forward(model, batch.idx), batch.tgt));
  optimizer AdamW(lr = 1e-3);
  steps 10;
}
";

/// The same bits as x86-64 Linux: `exp` is frugl's own there, as on a chip.
const OWN_EXP: bool = cfg!(all(target_arch = "x86_64", target_os = "linux"));

fn frugl(dir: &Path, args: &[&str]) -> (bool, String) {
    let mut c = Command::new(env!("CARGO_BIN_EXE_frugl"));
    let out = c.args(args).current_dir(dir).output().unwrap();
    let text = [out.stdout, out.stderr].map(|t| String::from_utf8(t).unwrap());
    (out.status.success(), text.concat())
}

/// A folder with the C of `src` built with `more`, in `chip`.
fn build(name: &str, src: &str, more: &[&str]) -> PathBuf {
    let dir = new_temp_dir("chip").unwrap();
    std::fs::write(dir.join(format!("{name}.frugl")), src).unwrap();
    let file = format!("{name}.frugl");
    let args = [&["build", &file, "--target", "c", "-o", "chip"][..], more].concat();
    let (ok, text) = frugl(&dir, &args);
    assert!(ok, "{text}");
    dir
}

/// Numbers that look random, from -1 to 1.
fn noise(n: usize, seed: u64) -> Vec<f32> {
    let mut x = seed.wrapping_mul(0x9E3779B97F4A7C15) | 1;
    let mut next = || {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        (x >> 40) as f32 / (1 << 23) as f32 - 1.0
    };
    (0..n).map(|_| next()).collect()
}

/// The params of `g` that `src` starts with, `narrow` ones in `dtype`.
fn start(src: &str, g: &Graph, narrow: &[&str], dtype: DType) -> (Graph, Env<f32>) {
    let m = frugl_front::compile(src).unwrap();
    let t = Trainer::for_plan(&m, Weights::F32).unwrap();
    let from = t.start_env::<f32>(RunOptions::default()).unwrap();
    let stored = store_params(g, |p| match narrow.contains(&g.params[p].name.as_str()) {
        true => dtype,
        false => DType::F32,
    });
    let mut env = Env::new(&stored, 0);
    for (p, x) in t.step.params.iter().zip(from.params) {
        if stored.params.iter().any(|q| q.name == p.name) {
            env.set(&stored, &p.name, x.unwrap()).unwrap();
        }
    }
    (stored, env)
}

/// What a program for a chip has for each input: its name in the header, its
/// C type and the values of all calls.
type Input = (&'static str, &'static str, Vec<Vec<f32>>);

/// C that runs a model on each of the inputs and prints the bits of the `out`
/// values it gives, a line for each call.
fn driver(name: &str, inputs: &[Input], out: usize) -> String {
    let mut c = format!("#include \"{name}.h\"\n");
    c += "#include <stddef.h>\n#include <string.h>\nvoid print(const char *text);\n";
    let calls = inputs[0].2.len();
    for (input, ty, rows) in inputs {
        writeln!(
            c,
            "static const {ty} {input}[{calls}][{}] = {{",
            rows[0].len()
        )
        .unwrap();
        for row in rows {
            let values: Vec<String> = row.iter().map(|v| format!("{v:?}")).collect();
            let f = if *ty == "float" { "f" } else { "" };
            let values = values.iter().map(|v| match *ty {
                "float" => format!("{v}{f}"),
                _ => v.trim_end_matches(".0").to_string(),
            });
            writeln!(c, "{{{}}},", values.collect::<Vec<_>>().join(",")).unwrap();
        }
        c += "};\n";
    }
    let (fill, args) = match inputs[0].0 {
        "token" => (String::new(), "token[i][0], pos[i][0]".to_string()),
        _ => {
            let copy = |(input, ..): &Input| {
                format!("        memcpy({name}_{input}, {input}[i], sizeof({input}[i]));\n")
            };
            (inputs.iter().map(copy).collect(), String::new())
        }
    };
    write!(
        c,
        "int main(void)
{{
    for (int i = 0; i < {calls}; i++) {{
{fill}        const float *y = {name}_predict({args});
        if (y == NULL)
            return 1;
        for (int k = 0; k < {out}; k++) {{
            char text[10];
            uint32_t bits;
            memcpy(&bits, &y[k], 4);
            for (int d = 0; d < 8; d++)
                text[d] = \"0123456789abcdef\"[bits >> (28 - 4 * d) & 15];
            text[8] = k == {out} - 1 ? '\\n' : ' ';
            text[9] = 0;
            print(text);
        }}
    }}
    return 0;
}}
"
    )
    .unwrap();
    c
}

/// Fails unless `printed` has the bits of `want`, a line for each call.
fn same(printed: &str, want: &[Vec<f32>], how: &str) {
    assert_eq!(printed.lines().count(), want.len(), "{how}: {printed}");
    for (i, (line, row)) in printed.lines().zip(want).enumerate() {
        let bits: Vec<String> = row.iter().map(|v| format!("{:08x}", v.to_bits())).collect();
        assert_eq!(line, bits.join(" "), "{how}: call {i}");
    }
}

fn run(c: &mut Command) -> String {
    let out = c.output().unwrap();
    // QEMU prints what the chip says as errors.
    let text = [out.stdout, out.stderr].concat();
    let text = String::from_utf8_lossy(&text).into_owned();
    assert!(out.status.success(), "{c:?}: {text}");
    text
}

/// Runs the C of the folder `dir` on this computer and on a chip in QEMU and
/// compares what it prints with `want`.
fn compare(dir: &Path, name: &str, main: &str, want: &[Vec<f32>]) {
    std::fs::write(dir.join("chip/main.c"), main).unwrap();
    let chip = dir.join("chip");
    let model = format!("{name}.c");
    std::fs::write(
        chip.join("print.c"),
        "#include <stdio.h>\nvoid print(const char *t);\nvoid print(const char *t) { fputs(t, stdout); }\n",
    )
    .unwrap();
    let strict = ["-std=c99", "-Wall", "-Wextra", "-Wpedantic", "-Werror"];
    // A compiler that may fuse a product and a sum must not do it here. The
    // pragma of the file does not hold Clang, the compiler on Windows, back
    // from it with `fast`, which the file tells its reader not to use. With
    // `on` Clang fuses them unless the pragma says no.
    let contract = match cc_is_gcc() {
        true => "-ffp-contract=fast",
        false => "-ffp-contract=on",
    };
    let mut fast = vec!["-O3", "-std=gnu11", contract];
    if cfg!(target_arch = "x86_64") {
        fast.push("-march=x86-64-v3");
    }
    for flags in [vec!["-Os"], fast] {
        let (strict, all) = (strict.iter(), ["main.c", "print.c", &model]);
        run(Command::new(CC)
            .current_dir(&chip)
            .args(strict)
            .args(&flags)
            .args(all)
            .args(["-o", "here"]));
        same(&run(&mut Command::new(chip.join("here"))), want, flags[0]);
    }
    if !have_chip() {
        return;
    }
    let tests = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/chip");
    let mut cc = Command::new("arm-none-eabi-gcc");
    cc.current_dir(&chip)
        .args(["-mcpu=cortex-m33", "-mthumb", "-mfloat-abi=hard", "-Os"]);
    cc.args([
        "-std=gnu11",
        "-Wall",
        "-Wextra",
        "-Werror",
        "-nostartfiles",
        "-T",
    ]);
    cc.arg(tests.join("chip.ld")).arg(tests.join("start.c"));
    run(cc.args(["main.c", &model, "-o", "chip.elf"]));
    let mut qemu = Command::new("qemu-system-arm");
    qemu.current_dir(&chip)
        .args(["-M", "mps2-an505", "-nographic", "-kernel", "chip.elf"]);
    let printed = run(qemu.args(["-semihosting-config", "enable=on,target=native"]));
    same(&printed, want, "on a Cortex-M33");
}

fn have_chip() -> bool {
    let have = |tool: &str| Command::new(tool).arg("--version").output().is_ok();
    let both = have("arm-none-eabi-gcc") && have("qemu-system-arm");
    if !both {
        eprintln!("skipped the chip: it needs arm-none-eabi-gcc and qemu-system-arm");
    }
    both
}

/// The forward graph of `src` with one row in a batch and the value that
/// `value` picks as its only output.
fn one_row(src: &str, batch: &str, value: impl Fn(&Graph) -> frugl_ir::NodeId) -> (String, Graph) {
    let one = src.replacen(batch, "const B = 1;", 1);
    let mut g = frugl_front::compile(&one).unwrap().graph;
    let node = value(&g);
    g.outputs = vec![Output {
        name: "y".into(),
        node,
    }];
    (one, g)
}

fn rows(env: &mut Env<f32>, g: &Graph, inputs: &[(&str, &Input)]) -> Vec<Vec<f32>> {
    let calls = inputs[0].1.2.len();
    let unread = |i: &frugl_ir::InputInfo| Tensor::full(i.ty.shape.clone(), 0.0);
    for i in &g.inputs {
        env.set(g, &i.name, unread(i)).unwrap();
    }
    let call = |i: usize| {
        for (name, input) in inputs {
            let ty = &g.inputs.iter().find(|x| x.name == *name).unwrap().ty;
            let x = Tensor::new(ty.shape.clone(), input.2[i].clone());
            env.set(g, name, x).unwrap();
        }
        eval_graph(g, env).unwrap().remove(0).data
    };
    (0..calls).map(call).collect()
}

#[test]
fn a_classifier_gives_the_bits_of_the_interpreter() {
    if !have_cc() {
        return;
    }
    let logits = |g: &Graph| {
        let loss = g
            .nodes
            .iter()
            .find(|n| matches!(n.op, Op::SoftmaxXent { .. }));
        loss.unwrap().args[0]
    };
    let (one, g) = one_row(PICKS, "const B = 8;", logits);
    for (option, dtype) in [("q8", DType::Q8), ("q4", DType::Q4), ("f32", DType::F32)] {
        let dir = build("picks", PICKS, &["--weights", option]);
        let bytes = |i| noise(120, i).iter().map(|v| (v * 127.0).round()).collect();
        let x: Input = ("x", "int8_t", (1..=100).map(bytes).collect());
        let (g, mut env) = start(&one, &g, &["a", "mix"], dtype);
        let want = rows(&mut env, &g, &[("batch.x", &x)]);
        assert!(want[0] != want[1]);
        compare(&dir, "picks", &driver("picks", &[x], 5), &want);
        std::fs::remove_dir_all(dir).unwrap();
    }
}

#[test]
fn a_model_of_numbers_gives_the_bits_of_the_interpreter() {
    if !have_cc() {
        return;
    }
    // The last value of the function `forward`.
    let made = |g: &Graph| {
        let of = |n: &frugl_ir::Node| n.origin.scope.contains("forward");
        frugl_ir::NodeId(g.nodes.iter().rposition(of).unwrap() as u32)
    };
    let (one, g) = one_row(NUMBERS, "const B = 16;", made);
    let dir = build("numbers", NUMBERS, &[]);
    let x: Input = ("x", "float", (1..=100).map(|i| noise(6, i)).collect());
    let extra: Input = (
        "extra",
        "float",
        (1..=100).map(|i| noise(2, 1000 + i)).collect(),
    );
    let (g, mut env) = start(&one, &g, &["b"], DType::Q8);
    let want = rows(&mut env, &g, &[("batch.x", &x), ("batch.extra", &extra)]);
    compare(&dir, "numbers", &driver("numbers", &[x, extra], 2), &want);
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn a_model_that_writes_gives_the_bits_of_the_interpreter() {
    if !have_cc() || !OWN_EXP {
        return;
    }
    let m = frugl_front::compile(WRITES).unwrap();
    let mut t = Trainer::for_plan(&m, Weights::F32).unwrap();
    t.set_kv(&m, 1, DType::F16).unwrap();
    let mut step = t.kv.as_ref().unwrap().step.clone();
    step.outputs.retain(|o| o.name == "logits");
    let token = |i: u64| vec![(noise(1, i)[0].abs() * 18.0).round()];
    // Texts of 24 tokens, each of which starts at position 0.
    let tokens: Input = ("token", "int32_t", (1..=100).map(token).collect());
    let pos: Input = (
        "pos",
        "int32_t",
        (0..100).map(|i| vec![(i % 24) as f32]).collect(),
    );
    for (option, dtype) in [("q8", DType::Q8), ("q4", DType::Q4)] {
        let dir = build("writes", WRITES, &["--weights", option]);
        let (g, mut env) = start(WRITES, &step, &["wte", "q_w", "o_w", "up_w"], dtype);
        let want = rows(&mut env, &g, &[("idx", &tokens), ("pos", &pos)]);
        let inputs = [tokens.clone(), pos.clone()];
        compare(&dir, "writes", &driver("writes", &inputs, 19), &want);
        std::fs::remove_dir_all(dir).unwrap();
    }
}

/// Builds `src`, which fails, and gives the error.
fn refused(name: &str, src: &str, more: &[&str]) -> String {
    let dir = new_temp_dir("chip").unwrap();
    let file = format!("{name}.frugl");
    std::fs::write(dir.join(&file), src).unwrap();
    let args = [&["build", &file, "--target", "c", "-o", "chip"][..], more].concat();
    let (ok, text) = frugl(&dir, &args);
    assert!(!ok && !dir.join("chip").exists(), "{text}");
    std::fs::remove_dir_all(dir).unwrap();
    text
}

#[test]
fn the_buffer_holds_only_what_a_call_needs() {
    let dir = build("picks", PICKS, &[]);
    let header = std::fs::read_to_string(dir.join("chip/picks.h")).unwrap();
    // The status, the bytes of the sensor and the first result, 8 channels of
    // 13 places. No copy of the input, turned or in f32, and no filters.
    let ram = 4 + 40 * 3 + 4 * 8 * 13;
    assert!(
        header.contains(&format!("#define PICKS_RAM {ram} ")),
        "{header}"
    );
    assert!(header.contains("extern int8_t *const picks_x;"), "{header}");
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn a_budget_that_is_too_small_names_the_line_to_change() {
    let text = refused("picks", PICKS, &["--budget", "0.4KB"]);
    let want = "the model needs 540 bytes of RAM and the budget is 400";
    assert!(text.contains(want), "{text}");
    let want = "It fits with `const C = 4;` in line 2 instead of 8. Then train it again";
    assert!(text.contains(want), "{text}");
    // A text model keeps its weights with a shorter text.
    let text = refused("writes", WRITES, &["--budget", "2.4KB"]);
    assert!(text.contains("the text so far takes 3072"), "{text}");
    assert!(
        text.contains("`const T = 12;` in line 3 instead of 24"),
        "{text}"
    );
}

#[test]
fn what_a_chip_cannot_do_names_its_line() {
    let src = PICKS.replace("tanh(h) * wave", "sin(h) * wave");
    let text = refused("picks", &src, &[]);
    let want = "line 15: --target c has no `sin` of a value that the model computes";
    assert!(text.contains(want), "{text}");
    let src = PICKS
        .replace("const B = 8;", "")
        .replace("f32[B, ", "f32[8, ")
        .replace("[B]", "[8]");
    let src = src.replace("B, ", "8, ");
    let text = refused("picks", &src, &[]);
    assert!(
        text.contains("write the 8 rows of a batch as `const B = 8;`"),
        "{text}"
    );
    let text = refused("picks", PICKS, &["--weights", "f16"]);
    assert!(
        text.contains("--weights needs q8, q4 or f32 with --target c"),
        "{text}"
    );
}

/// Only what every C compiler brings along: no malloc, no file, no thread and
/// no math library.
#[test]
#[cfg(target_os = "linux")]
fn the_file_calls_no_library() {
    if !have_cc() {
        return;
    }
    for (name, src) in [("picks", PICKS), ("numbers", NUMBERS), ("writes", WRITES)] {
        let dir = build(name, src, &[]).join("chip");
        let file = format!("{name}.c");
        run(Command::new(CC)
            .current_dir(&dir)
            .args(["-Os", "-c", &file, "-o", "model.o"]));
        let calls = run(Command::new("nm").current_dir(&dir).args(["-u", "model.o"]));
        for call in calls.split_whitespace().filter(|c| *c != "U") {
            assert!(["memcpy", "memset"].contains(&call), "{name}: {call}");
        }
        std::fs::remove_dir_all(dir.parent().unwrap()).unwrap();
    }
}

#[test]
fn a_text_model_knows_its_characters() {
    let dir = new_temp_dir("chip").unwrap();
    // 19 characters, a line break and a space among them.
    let text = "the quick brown foxs é\n".repeat(200);
    std::fs::write(dir.join("train.txt"), text).unwrap();
    std::fs::write(
        dir.join("writes.frugl"),
        WRITES.replace("train.bin", "train.txt"),
    )
    .unwrap();
    let args = [
        "train",
        "writes.frugl",
        "--steps",
        "1",
        "--save",
        "learned.safetensors",
    ];
    let (ok, text) = frugl(&dir, &args);
    assert!(ok, "{text}");
    let args = [
        "build",
        "writes.frugl",
        "--target",
        "c",
        "--load",
        "learned.safetensors",
        "-o",
        ".",
    ];
    let (ok, text) = frugl(&dir, &args);
    assert!(ok, "{text}");
    let header = std::fs::read_to_string(dir.join("writes.h")).unwrap();
    assert!(
        header.contains("extern const uint32_t writes_chars[19];"),
        "{header}"
    );
    let source = std::fs::read_to_string(dir.join("writes.c")).unwrap();
    assert!(
        source.contains("writes_chars[19] = {10,32,98,99,"),
        "{source}"
    );
    assert!(source.contains(",120,233};"), "{source}");
    std::fs::remove_dir_all(dir).unwrap();
}

/// A regression whose forward pass and loss are `forward` and `loss`.
fn numbers(consts: &str, forward: &str, loss: &str) -> String {
    format!(
        "{consts}
model Small {{ param a: f32[8, 32] = normal(0.4); param b: f32[8, 32] = normal(0.4); }}
fn forward(m: Small, x: f32[B, 32]) -> f32[B, 8] {{ {forward} }}
train small {{
  model Small;
  data train = columns(\"train.safetensors\");
  batch x: f32[B, 32], y: f32[B, 8];
  loss {loss};
  optimizer AdamW(lr = 1e-3);
  steps 10;
}}
"
    )
}

const SQUARES: &str = "mean((forward(model, batch.x) - batch.y) ** 2.0)";

#[test]
fn a_batch_size_with_a_second_meaning_is_refused() {
    let heads =
        "let h = reshape(linear(x, m.a), B, NH, 8 / NH); return reshape(softmax(h, -1), B, 8);";
    let src = numbers("const NH = 4; const B = NH;", heads, SQUARES);
    let text = refused("small", &src, &[]);
    assert!(
        text.contains("write the 4 rows of a batch as `const B = 4;`"),
        "{text}"
    );
    let src = numbers("const NH = 4; const B = 4;", heads, SQUARES);
    std::fs::remove_dir_all(build("small", &src, &[])).unwrap();
    // The mean of a batch is not that of a row.
    let src = numbers(
        "const B = 4;",
        "let h = linear(x, m.a); return h - mean(h, 0, keep);",
        SQUARES,
    );
    let text = refused("small", &src, &[]);
    assert!(
        text.contains("compute each row from itself alone"),
        "{text}"
    );
}

#[test]
fn a_loss_has_to_tell_what_the_model_predicts() {
    let plain = "return linear(x, m.a);";
    let product = "mean(forward(model, batch.x) * batch.y)";
    let text = refused("small", &numbers("const B = 4;", plain, product), &[]);
    assert!(
        text.contains("compares no prediction with a column"),
        "{text}"
    );
    let two = "mean((forward(model, batch.x) - batch.y) ** 2.0 * linear(batch.x, model.b))";
    let text = refused("small", &numbers("const B = 4;", plain, two), &[]);
    assert!(
        text.contains("more than one value that the model predicts"),
        "{text}"
    );
}

#[test]
fn a_table_can_come_from_another() {
    let forward = "let p = sin(arange(32)); let q = p * 2.0;
      return linear(where(p > 0.0, x * p + x * q, x), m.a);";
    let src = numbers("const B = 4;", forward, SQUARES);
    let made = |g: &Graph| {
        let of = |n: &frugl_ir::Node| n.origin.scope.contains("forward");
        frugl_ir::NodeId(g.nodes.iter().rposition(of).unwrap() as u32)
    };
    let (one, g) = one_row(&src, "const B = 4;", made);
    let x: Input = ("x", "float", (1..=100).map(|i| noise(32, i)).collect());
    let (g, mut env) = start(&one, &g, &["a"], DType::Q8);
    let want = rows(&mut env, &g, &[("batch.x", &x)]);
    let dir = build("small", &src, &[]);
    if have_cc() {
        compare(&dir, "small", &driver("small", &[x], 8), &want);
    }
    std::fs::remove_dir_all(dir).unwrap();
}

/// A program may have the name of a word of C, but not of a header.
#[test]
fn a_name_does_not_clash_with_the_c_code() {
    if !have_cc() {
        return;
    }
    for name in ["int", "memcpy", "main", "A_"] {
        let dir = build(name, NUMBERS, &[]);
        let file = format!("{name}.c");
        let mut cc = Command::new(CC);
        cc.current_dir(dir.join("chip"))
            .args(["-Wall", "-Wextra", "-Werror", "-c", &file]);
        run(&mut cc);
        std::fs::remove_dir_all(dir).unwrap();
    }
    let text = refused("math", NUMBERS, &[]);
    assert!(text.contains("needs the header math.h"), "{text}");
}

#[test]
fn a_budget_keeps_the_classes() {
    // Half of the classes would do, but the rows of the data have them all.
    let src = PICKS
        .replace("const K = 5;", "const K = 64;")
        .replace("const C = 8;", "const C = 1;");
    let text = refused("picks", &src, &["--budget", "0.4KB"]);
    assert!(text.contains("the budget is 400"), "{text}");
    assert!(!text.contains("const K"), "{text}");
    let text = refused("picks", PICKS, &["--budget", "200"]);
    assert!(
        text.contains("--budget needs a size, such as 256KB"),
        "{text}"
    );
}
