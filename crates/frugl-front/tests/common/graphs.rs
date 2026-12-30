//! Compares the graphs of two programs.

use frugl_front::{compile_fn, render_all};

/// The forward graph of function `f` in `src`, as text without source
/// spans, so that two programs that build the same graph print the same.
pub fn graph(src: &str) -> String {
    let f = compile_fn(src, "f").unwrap_or_else(|e| panic!("{}", render_all(&e, "t.frugl", src)));
    let text = frugl_ir::text::print(&f.graph);
    let mut out = String::new();
    let mut rest = text.as_str();
    while let Some(at) = rest.find(", span=") {
        out.push_str(&rest[..at]);
        rest = &rest[at..];
        rest = &rest[rest.find(')').unwrap()..];
    }
    out.push_str(rest);
    out
}

/// Asserts that `a` and `b` build the same graph.
pub fn same(a: &str, b: &str) {
    assert_eq!(
        graph(a),
        graph(b),
        "\n{a}\nand\n{b}\nbuild different graphs"
    );
}
