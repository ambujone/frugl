//! What an editor asks of a program that is still being typed.

mod common;

use common::{Rng, repo};
use frugl_front::{Item, Span, StmtKind, Value, analyze, compile, format, render_all};

const TINY: &str = "\
const B = 2;
const T = 3;
const C = 4;
model M {
  param w: f32[C, 2*C] = ones;
}
fn half[..N, I](x: f32[..N, I]) -> f32[..N, I] {
  let y = x * 0.5;
  return y;
}
fn f(m: M, x: f32[B, T, C]) -> f32[B, T, 2*C] {
  let h = x @ m.w;
  let g = half(h);
  let s = half(x);
  let n = C / 2;
  return g;
}
";

/// The values at the first `text` of `src`, as `f32[B = 2, 3]`.
fn at(src: &str, text: &str) -> Vec<String> {
    let lo = src.find(text).unwrap();
    let a = analyze(src);
    let shown = a
        .values(Span::new(lo, lo + text.len()))
        .iter()
        .map(|v| match v {
            Value::Number(n) => n.clone(),
            Value::Tensor { ty, names } => {
                let dims: Vec<String> = (ty.shape.iter().zip(names))
                    .map(|(d, n)| n.as_ref().map_or(d.to_string(), |n| format!("{n} = {d}")))
                    .collect();
                format!("{}[{}]", ty.dtype, dims.join(", "))
            }
        });
    shown.collect()
}

fn messages(src: &str) -> Vec<String> {
    analyze(src).errors.into_iter().map(|d| d.message).collect()
}

#[test]
fn values_have_the_names_of_their_sizes() {
    assert_eq!(messages(TINY), [""; 0]);
    assert_eq!(at(TINY, "h"), [""; 0]);
    assert_eq!(at(TINY, "x @ m.w"), ["f32[B = 2, T = 3, 2*C = 8]"]);
    assert_eq!(at(TINY, "C / 2"), ["2"]);
    assert_eq!(at(TINY, "w"), ["f32[C = 4, 2*C = 8]"]);
    // A function has the values of all its calls.
    let both = ["f32[B = 2, T = 3, 2*C = 8]", "f32[B = 2, T = 3, C = 4]"];
    assert_eq!(at(TINY, "x * 0.5"), both);
}

#[test]
fn lines_before_and_after_a_mistake_keep_their_values() {
    // A line that is half typed gives one error and the rest its shapes.
    for typed in [
        "let g = ",
        "let g",
        "let g = half(",
        "let g = half(h)",
        "let g = h.",
        "'",
        "x.",
    ] {
        let src = TINY.replace("let g = half(h);", typed);
        assert_eq!(messages(&src).len(), 1, "{typed}: {:?}", messages(&src));
        assert_eq!(at(&src, "x @ m.w").len(), 1, "{typed}");
        assert_eq!(at(&src, "half(x)").len(), 1, "{typed}");
    }
    // So does a name that does not exist.
    let src = TINY.replace("half(h)", "half(hh)");
    assert_eq!(messages(&src), ["unknown name `hh`, did you mean `h`?"]);
    assert_eq!(at(&src, "x @ m.w").len(), 1);
    // A shape error ends the function that it is in.
    let src = TINY.replace("x @ m.w", "x @ m.w.T");
    assert_eq!(messages(&src).len(), 1);
    assert_eq!(at(&src, "m.w").len(), 1);
}

/// The clause of an optimizer without arguments starts no item.
#[test]
fn an_optimizer_without_arguments_has_no_error() {
    let src = "model M { param w: f32[2] = ones; }\n\
               optimizer Sgd() { step(p, g, t) { p = p - 0.1 * g; } }\n\
               train t {\n  model M;\n  data train = tokens(\"a\", 1, 2);\n  loss sum(model.w);\n  \
               optimizer Sgd();\n  steps 1;\n}\n";
    assert!(compile(src).is_ok());
    assert_eq!(messages(src), [""; 0]);
}

#[test]
fn every_item_with_an_error_in_its_text_is_named() {
    let src = "const A = ;\nfn f(x: f32[2]) -> f32[2] {\n  let a = x +;\n  return a;\n\
               fn g(x f32[2]) -> f32[2] { return x; }\nconst B = 1 # no\ntrain t {\n  steps;\n}\n";
    let lines: Vec<usize> = (analyze(src).errors.iter())
        .map(|d| src[..d.span.lo as usize].matches('\n').count() + 1)
        .collect();
    assert_eq!(lines, [6, 1, 3, 4, 5, 8]);
}

/// The errors of a program that parses are those of `frugl check`.
#[test]
fn the_errors_are_those_of_the_compiler() {
    let mut wrong = 0;
    for (k, (path, src)) in repo().into_iter().enumerate() {
        let mut rng = Rng(k as u64);
        for seed in 0..20 {
            let src = if seed == 0 {
                src.clone()
            } else {
                mutate(&src, &mut rng)
            };
            let want = match compile(&src) {
                Ok(_) => Vec::new(),
                Err(errs) => errs,
            };
            let a = analyze(&src);
            if frugl_front::parse(&src).is_ok() {
                let show = |e: &[_]| render_all(e, "a.frugl", &src);
                assert_eq!(show(&a.errors), show(&want), "{}", path.display());
            } else {
                assert!(!a.errors.is_empty(), "{}\n{src}", path.display());
            }
            wrong += usize::from(!want.is_empty());
        }
    }
    assert!(wrong > 100, "{wrong}");
}

/// A name that stands for many tensors is checked as any other.
#[test]
fn a_brace_too_many_in_a_tensor_name_is_an_error() {
    let src = "const A = 1000000; model M { param w: f32[A, A, 2] = ones from \"l.{}.w{\"; }";
    assert_eq!(messages(src).len(), 1);
    assert!(messages(src)[0].starts_with("a tensor name is not empty"));
    assert!(messages(&src.replace("w{", "w{}")).is_empty());
}

/// Every `let` of the examples in code that the loss reaches has a shape.
#[test]
fn every_let_of_the_examples_has_a_value() {
    for (path, src) in repo() {
        let a = analyze(&src);
        if !path.to_string_lossy().contains("examples/") {
            continue;
        }
        for item in &a.program.items {
            let Item::Fn(f) = item else { continue };
            for s in f.body.stmts.iter().filter(|_| !f.name.span.in_part()) {
                if let StmtKind::Let { name, .. } = &s.kind {
                    let n = a.values(name.span).len();
                    assert!(
                        n > 0,
                        "{}: {} in {}",
                        path.display(),
                        name.name,
                        f.name.name
                    );
                }
            }
        }
    }
}

/// Cuts, copies, swaps or replaces a piece of `src`.
fn mutate(src: &str, rng: &mut Rng) -> String {
    let chars: Vec<char> = src.chars().collect();
    let n = chars.len() as u64;
    let at = rng.below(n + 1) as usize;
    let end = (at + 1 + rng.below(12) as usize).min(chars.len());
    let to = rng.below(n + 1) as usize;
    let text = |c: &[char]| c.iter().collect::<String>();
    let (head, cut, tail) = (
        text(&chars[..at]),
        text(&chars[at..end]),
        text(&chars[end..]),
    );
    match rng.below(7) {
        0 => head,
        1 => head + &tail,
        2 => head + &cut + &cut + &tail,
        3 => head + &text(&chars[to.min(n as usize)..]),
        4 => {
            let new = [
                "{", "}", "(", ")", ";", "\"", "fn ", "let ", "..", "'", "é", "[", "**", "x",
            ];
            head + rng.pick(&new) + &tail
        }
        5 => {
            let new = [
                "0",
                "9",
                "-1",
                "99999999999",
                "4000000000",
                "1e300",
                "T",
                "0..L",
                "C",
            ];
            // In place of a number or a constant.
            let digit = |c: &char| c.is_ascii_digit() || c.is_ascii_uppercase();
            let k = chars[at..].iter().position(digit).map_or(at, |k| at + k);
            text(&chars[..k]) + rng.pick(&new) + &text(&chars[(k + 1).min(chars.len())..])
        }
        _ => {
            // A line in another place.
            let mut lines: Vec<&str> = src.lines().collect();
            let (a, b) = (rng.below(lines.len() as u64), rng.below(lines.len() as u64));
            let line = lines.remove(a as usize);
            lines.insert((b as usize).min(lines.len()), line);
            lines.join("\n")
        }
    }
}

/// Nothing that is typed stops the server. For a longer search set
/// `FRUGL_FUZZ_COUNT` to the number of tries for each file and
/// `FRUGL_FUZZ_SEED` to the first seed.
#[test]
fn no_text_stops_the_analysis() {
    let var = |name: &str| std::env::var(name).ok().map(|v| v.parse::<u64>().unwrap());
    let count = var("FRUGL_FUZZ_COUNT").unwrap_or(40);
    let first = var("FRUGL_FUZZ_SEED").unwrap_or(0);
    for (k, (path, src)) in repo().into_iter().enumerate() {
        for seed in first..first + count {
            let mut rng = Rng(seed * 1000 + k as u64);
            let mut src = src.clone();
            for _ in 0..1 + rng.below(4) {
                if !src.is_empty() {
                    src = mutate(&src, &mut rng);
                }
            }
            let begin = std::time::Instant::now();
            let tried = std::panic::catch_unwind(|| {
                analyze(&src);
                let _ = format(&src);
            });
            let took = begin.elapsed().as_secs();
            let name = path.display();
            assert!(
                tried.is_ok() && took < 20,
                "{name}, seed {seed}, {took} s\n{src}"
            );
        }
    }
}

/// Text that nests as deep as a tree gets and loops that would not end.
#[test]
fn deep_and_endless_programs() {
    let long = |a: &str, b: &str, c: &str| format!("{}{b}{}", a.repeat(20_000), c.repeat(20_000));
    let body =
        |text: &str| format!("fn f(x: f32[2]) -> f32[2] {{ var y = x;\n{text}\nreturn y; }}\n");
    let texts = [
        format!("const A = {};", long("(", "1", ")")),
        format!("const A = {};", long("-", "1", "")),
        format!("const A = {};", long("1 + ", "1", "")),
        body(&format!("y = {};", long("sum(", "x", ")"))),
        body(&format!("y = {};", long("", "x", ".T"))),
        body(&format!("y = {};", long("", "x", " as f32"))),
        body(&format!("y = {};", long("x[", "1", "]"))),
        body(&long("for l in 0..1 {", "", "}")),
        body(&format!("if {}1 == 1 {{ }}", "not ".repeat(20_000))),
        body(&format!(
            "if 1 == 1 {{ }}{}",
            " else if 1 == 1 { }".repeat(20_000)
        )),
        body("for l in 0..4000000000 { y = y * 0.5 + x; }"),
        body("for l in 0..4000000000 { }"),
        // As deep as it may be.
        body(&format!("y = {}x{};", "(".repeat(4990), ")".repeat(4990))),
        body(&format!("y = x{};", " * 1.0".repeat(4990))),
        body(&format!(
            "{}{}",
            "for l in 0..1 {".repeat(199),
            "}".repeat(199)
        )),
        body(&format!("if {}1 == 1 {{ }}", "not ".repeat(4990))),
        body(&format!(
            "if 1 == 1 {{ }}{}",
            " else if 1 == 1 { }".repeat(198)
        )),
    ];
    for (k, src) in texts.into_iter().enumerate() {
        let work = move || {
            let errors = analyze(&src).errors.len();
            assert_eq!(errors, usize::from(k < 10), "{k}: {}", &src[..60]);
            assert_eq!(format(&src).is_ok(), k >= 10, "{k}");
        };
        let thread = std::thread::Builder::new().stack_size(frugl_front::STACK);
        thread.spawn(work).unwrap().join().unwrap();
    }
}

/// An editor gets the same help for `//` as `frugl check`.
#[test]
fn floor_division_is_explained() {
    let got = messages("const L = 4;\nconst H = L // 2;\n");
    assert!(got[0].ends_with("write `floor(L / 2)`"), "{got:?}");
}

/// A program that is too long or too deep for the stack is an error with its
/// place, also where nothing else bounds it.
#[test]
fn a_program_that_is_too_deep_to_compile() {
    let of = |a: &str, n: usize, b: &str, k: usize, c: &str| {
        let (a, b, c) = (a.repeat(n), b.repeat(k), c.repeat(n));
        format!("fn f(x: f32[2]) -> f32[2] {{ var y = x;\n{a}y = x{b};{c}\nreturn y; }}\n")
    };
    let inner = |a: &str, n: usize, k: usize| {
        let (a, b, c) = (a.repeat(n), " * 1.0".repeat(k), ")".repeat(n));
        format!("fn f(x: f32[2]) -> f32[2] {{\nreturn {a}x{b}{c}; }}\n")
    };
    let when = |a: &str, n: usize, b: &str| {
        let (a, b) = (a.repeat(n), b.repeat(n));
        format!(
            "fn f(x: f32[2]) -> f32[2] {{ var y = x;\nif {a}1 == 1{b} {{ y = x; }}\nreturn y; }}\n"
        )
    };
    let chain = |n: usize| {
        let ifs = "if 1 == 2 {} else ".repeat(n);
        format!("fn f(x: f32[2]) -> f32[2] {{ var y = x;\n{ifs}{{ y = x; }}\nreturn y; }}\n")
    };
    // Each function repeats its line `n` times and calls the one before.
    let calls = |fns: usize, n: usize| {
        let mut src = "fn f0(x: f32[2]) -> f32[2] { return x; }\n".to_string();
        for k in 1..=fns {
            let (last, rest) = (k - 1, " * 1.0".repeat(n));
            src += &format!("fn f{k}(x: f32[2]) -> f32[2] {{ return f{last}(x){rest}; }}\n");
        }
        src
    };
    let wide = format!(
        "fn f(x: f32[2]) -> f32[80000] {{ return concat({}axis = 0); }}\n",
        "x, ".repeat(40_000)
    );
    let params = format!(
        "fn f(a: f32[2]{}) -> f32[2] {{ return a; }}\n",
        (0..12_000)
            .map(|i| format!(", x{i}: f32[2, 3, 4, 5]"))
            .collect::<String>()
    );
    let deep =
        "this is more than 21000 levels deep, give the inner part a name with `let` or `const`";
    let total = "this is too deep together with the functions that it calls, compute a part with \
                 `let` before";
    let long = "this is too long, split it into shorter lines with `let`";
    let cases = [
        // As deep as it may be.
        (of("for l in 0..1 {", 20_900, "", 0, "}"), None),
        (inner("tanh(", 20_900, 0), None),
        (of("if 1 == 1 {", 20_900, "", 0, "}"), None),
        (chain(9_900), None),
        (when("not ", 20_900, ""), None),
        (when("", 14_000, " and 1 == 1"), None),
        (inner("(1.0 + ", 2990, 20_000), None),
        (inner("-(", 10_400, 0), None),
        (calls(3, 9_000), None),
        (wide, None),
        (params, None),
        (of("", 0, ".tanh()", 30_900, ""), None),
        (
            inner("(x + ", 2900, 0).replace("x))", &format!("x{}))", ".tanh()".repeat(20_000))),
            None,
        ),
        (of("", 0, " as f32", 45_000, ""), Some(total)),
        (calls(3, 29_000), Some(total)),
        (inner("", 0, 30_900), None),
        (of("for l in 0..1 {", 100_000, "", 0, "}"), Some(deep)),
        (inner("tanh(", 100_000, 0), Some(deep)),
        (of("if 1 == 1 {", 100_000, "", 0, "}"), Some(deep)),
        (chain(100_000), Some(long)),
        (when("not ", 50_000, ""), Some(deep)),
        (inner("-", 100_000, 0), Some(deep)),
        (inner("x ** ", 100_000, 0), Some(deep)),
        (inner("", 0, 100_000), Some(long)),
        (of("", 0, ".T", 100_000, ""), Some(long)),
    ];
    for (k, (src, want)) in cases.into_iter().enumerate() {
        let work = move || {
            let got = frugl_front::compile(&src)
                .err()
                .map(|e| e[0].message.clone());
            assert_eq!(got.as_deref(), want, "{k}");
        };
        let thread = std::thread::Builder::new().stack_size(frugl_front::STACK);
        thread.spawn(work).unwrap().join().unwrap();
    }
}
