//! The lines of a graph as a program to read. The graph of a model repeats
//! its layers one after the other. Here they become a loop.

use super::*;
use std::collections::{HashMap, HashSet};
use std::ops::Range;

/// Lines that repeat: `count` times `size` lines from `start` on.
#[derive(Clone)]
struct Loop {
    start: usize,
    size: usize,
    count: usize,
    /// What one pass hands to the next: the line of the first pass that makes
    /// it and the line before the loop that it starts from.
    carried: Vec<(usize, usize)>,
    /// The pieces of the first pass that read a carried value: the line, the
    /// piece and the place in `carried`.
    reads: HashMap<(usize, usize), usize>,
}

/// Params that are one tensor for each layer.
struct Stack {
    /// The name of their tensors with `{}` for the layer.
    name: String,
    shape: Vec<usize>,
    trains: bool,
    /// The layers that it holds, in order.
    held: Vec<usize>,
}

impl Stack {
    /// The name that the program gives after `from`. A list in the braces has
    /// the layers if they do not count from 0.
    fn from(&self) -> String {
        if self.held.iter().enumerate().all(|(i, &k)| i == k) {
            return self.name.clone();
        }
        let mut runs: Vec<Range<usize>> = Vec::new();
        for &k in &self.held {
            match runs.last_mut().filter(|r| r.end == k) {
                Some(r) => r.end += 1,
                None => runs.push(k..k + 1),
            }
        }
        let runs: Vec<_> = runs
            .iter()
            .map(|r| format!("{}..{}", r.start, r.end))
            .collect();
        self.name
            .replacen("{}", &format!("{{{}}}", runs.join(",")), 1)
    }
}

struct Printer<'g> {
    g: &'g Graph,
    loops: Vec<Loop>,
    stacks: Vec<Stack>,
    /// The stack of a param and its place in it.
    stacked: HashMap<usize, (usize, usize)>,
    params: Vec<String>,
    names: HashMap<usize, String>,
    taken: HashSet<String>,
    /// The variables of the loop that is written.
    vars: Vec<String>,
    /// Lines that are written where they are read.
    inlined: HashMap<usize, (u8, String)>,
    out: String,
    /// How many layers the longest loop has.
    count: Option<usize>,
}

/// The longest expression that is written where it is read.
const SHORT: usize = 64;

/// The longest line that takes in others.
const LONG: usize = 110;

/// The reader of a line whose value goes out of its lines.
const END: usize = usize::MAX;

/// `name` with `{}` in place of its number `at`.
fn holed(name: &str, at: usize) -> Option<(String, usize)> {
    let mut parts: Vec<&str> = name.split('.').collect();
    let k: usize = parts.get(at)?.parse().ok()?;
    // `{}` stands for 7 and not for 07.
    if parts[at] != k.to_string() {
        return None;
    }
    parts[at] = "{}";
    Some((parts.join("."), k))
}

impl Printer<'_> {
    /// The loops in `lines`, the longest first.
    fn find(&mut self, lines: Range<usize>, kinds: &[usize]) {
        let mut best: Option<Loop> = None;
        let rank = |l: &Loop| (l.size * l.count, usize::MAX - l.carried.len());
        for size in 1..=lines.len() / 2 {
            let mut at = lines.start;
            while at + size < lines.end {
                let more = lines.end - at - size;
                let run = (0..more).take_while(|&i| kinds[at + i] == kinds[at + i + size]);
                let run = run.count();
                let most = (run + size) / size;
                for count in (2..=most).rev() {
                    let spare = run + size - count * size;
                    if best.as_ref().is_some_and(|b| rank(b).0 > count * size) {
                        break;
                    }
                    let all = (at..=at + spare).filter_map(|s| self.checked(s, size, count));
                    // The first of those that hand on the least.
                    let found = all.min_by_key(|l| l.carried.len());
                    if let Some(l) = found {
                        if best.as_ref().is_none_or(|b| rank(&l) > rank(b)) {
                            best = Some(l);
                        }
                        break;
                    }
                }
                at += run + 1;
            }
        }
        if let Some(l) = best {
            self.stack(&l);
            let end = l.start + l.size * l.count;
            self.loops.push(l.clone());
            self.find(lines.start..l.start, kinds);
            self.find(end..lines.end, kinds);
        }
    }

    /// The loop of these lines if every pass does the same.
    fn checked(&self, start: usize, size: usize, count: usize) -> Option<Loop> {
        let lines = &self.g.lines;
        let end = start + size * count;
        let mut l = Loop {
            start,
            size,
            count,
            carried: Vec::new(),
            reads: HashMap::new(),
        };
        let mut layers = false;
        for i in start..start + size {
            for (z, piece) in lines[i].expr.pieces.iter().enumerate() {
                let at = |k: usize| &lines[i + k * size].expr.pieces[z];
                match *piece {
                    Piece::Text(_) => {}
                    Piece::Param(a) => {
                        let Piece::Param(b) = *at(1) else { return None };
                        if a == b {
                            if (2..count).any(|k| at(k) != piece) {
                                return None;
                            }
                            continue;
                        }
                        let all = (0..count).map(|k| match *at(k) {
                            Piece::Param(n) => n,
                            _ => usize::MAX,
                        });
                        self.layers(&all.collect::<Vec<_>>())?;
                        layers = true;
                    }
                    Piece::Line(a, _) => {
                        let line = |k: usize| match *at(k) {
                            Piece::Line(n, _) => n,
                            _ => usize::MAX,
                        };
                        let next = line(1);
                        if a >= start {
                            if (1..count).any(|k| line(k) != a + k * size) {
                                return None;
                            }
                        } else if next < start {
                            if (1..count).any(|k| line(k) != a) {
                                return None;
                            }
                        } else {
                            // The value that the pass before made.
                            if next >= start + size
                                || (1..count).any(|k| line(k) != next + (k - 1) * size)
                            {
                                return None;
                            }
                            let c = match l.carried.iter().position(|c| c.0 == next) {
                                Some(c) if l.carried[c].1 != a => return None,
                                Some(c) => c,
                                // The variable has one shape.
                                None if lines[next].shape != lines[a].shape => return None,
                                None => {
                                    l.carried.push((next, a));
                                    l.carried.len() - 1
                                }
                            };
                            l.reads.insert((i, z), c);
                        }
                    }
                }
            }
        }
        // After the loop only what the last pass handed on is there.
        let gone = |n: usize| {
            let last = |c: &(usize, usize)| c.0 + (count - 1) * size == n;
            (start..end).contains(&n) && !l.carried.iter().any(last)
        };
        let later = lines[end..].iter().flat_map(|l| &l.expr.pieces);
        let lost = later
            .into_iter()
            .any(|p| matches!(*p, Piece::Line(n, _) if gone(n)));
        (layers && !lost && !gone(self.g.out)).then_some(l)
    }

    /// The stack that holds the params `all` of the passes of a loop. They
    /// are the same number of places apart in it.
    fn layers(&self, all: &[usize]) -> Option<Stack> {
        let name = |n: usize| self.g.params.get(n).map(|p| &*p.name);
        let (first, second) = (name(all[0])?, name(all[1])?);
        let mut parts = first.split('.').zip(second.split('.'));
        let hole = parts.position(|(a, b)| a != b)?;
        let (stack, _) = holed(first, hole)?;
        let (shape, trains) = (&self.g.params[all[0]].shape, self.g.params[all[0]].trains);
        let mut held = Vec::new();
        for (n, p) in self.g.params.iter().enumerate() {
            if let Some((s, k)) = holed(&p.name, hole)
                && (&s, &p.shape, p.trains) == (&stack, shape, trains)
            {
                let other = self.stacked.get(&n);
                if other.is_some_and(|o| self.stacks[o.0].name != stack) {
                    return None;
                }
                held.push(k);
            }
        }
        held.sort();
        let place = |&n: &usize| {
            held.binary_search(&holed(name(n)?, hole).filter(|h| h.0 == stack)?.1)
                .ok()
        };
        let places: Vec<_> = all.iter().map(place).collect::<Option<_>>()?;
        let step = places[1].checked_sub(places[0])?;
        let even = places.windows(2).all(|w| w[1] == w[0] + step);
        even.then(|| Stack {
            name: stack,
            shape: shape.clone(),
            trains,
            held,
        })
    }

    /// Makes the stacks that the loop `l` reads.
    fn stack(&mut self, l: &Loop) {
        for i in l.start..l.start + l.size {
            for (z, piece) in self.g.lines[i].expr.pieces.iter().enumerate() {
                let Piece::Param(a) = *piece else { continue };
                let Piece::Param(b) = self.g.lines[i + l.size].expr.pieces[z] else {
                    continue;
                };
                if a == b || self.stacked.contains_key(&a) {
                    continue;
                }
                let stack = self.layers(&[a, b]).expect("checked in `checked`");
                let hole = stack.name.split('.').position(|p| p == "{}").unwrap();
                for (n, p) in self.g.params.iter().enumerate() {
                    if let Some((s, k)) = holed(&p.name, hole)
                        && (&s, &p.shape, p.trains) == (&stack.name, &stack.shape, stack.trains)
                    {
                        let place = stack.held.binary_search(&k).unwrap();
                        self.stacked.insert(n, (self.stacks.len(), place));
                    }
                }
                self.stacks.push(stack);
            }
        }
    }

    /// A free name like `wish`.
    fn fresh(&mut self, wish: &str) -> String {
        let mut name: String = (wish.chars())
            .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
            .collect();
        if !name.starts_with(|c: char| c.is_ascii_alphabetic()) {
            name.insert(0, 'v');
        }
        let long = name.clone();
        for k in 2.. {
            if self.taken.insert(name.clone()) {
                break;
            }
            name = format!("{long}_{k}");
        }
        name
    }

    /// The name of param `n`. In the loop `l` a stack gives the layer's.
    fn param(&self, n: usize, l: Option<&Loop>, next: Option<usize>) -> String {
        let Some(&(s, k)) = self.stacked.get(&n) else {
            return format!("m.{}", self.params[self.stacks.len() + n]);
        };
        let step = next.map_or(0, |b| self.stacked[&b].1 - k);
        let at = match (l, step, k) {
            (None, ..) | (_, 0, _) => k.to_string(),
            (_, 1, 0) => "l".into(),
            (_, 1, k) => format!("l + {k}"),
            (_, d, 0) => format!("{d} * l"),
            (_, d, k) => format!("{d} * l + {k}"),
        };
        format!("m.{}[{at}]", self.params[s])
    }

    /// The text of line `i`, in the first pass of `l`.
    fn text(&self, i: usize, l: Option<&Loop>) -> String {
        let mut out = String::new();
        for (z, p) in self.g.lines[i].expr.pieces.iter().enumerate() {
            match *p {
                Piece::Text(ref t) => out += t,
                Piece::Param(n) => {
                    let next = l.map(|l| &self.g.lines[i + l.size].expr.pieces[z]);
                    let next = match next {
                        Some(&Piece::Param(b)) => Some(b),
                        _ => None,
                    };
                    out += &self.param(n, l, next);
                }
                Piece::Line(n, min) => {
                    if let Some(&c) = l.and_then(|l| l.reads.get(&(i, z))) {
                        out += &self.vars[c];
                        continue;
                    }
                    match self.inlined.get(&n) {
                        Some((binds, t)) if *binds < min => out += &format!("({t})"),
                        Some((_, t)) => out += t,
                        None => out += &self.names[&n],
                    }
                }
            }
        }
        out
    }

    /// Writes `lines`, which are the first pass of `l` or outside of loops.
    /// `readers` has the lines that read each.
    fn lines(
        &mut self,
        lines: Range<usize>,
        l: Option<&Loop>,
        readers: &HashMap<usize, Vec<usize>>,
    ) {
        for i in lines.clone() {
            let mut text = self.text(i, l);
            // A line that gets too long gives back the longest that it took in.
            while text.len() > LONG {
                let took = self.g.lines[i].expr.pieces.iter().filter_map(|p| match p {
                    Piece::Line(n, _) => Some((self.inlined.get(n)?.1.len(), *n)),
                    _ => None,
                });
                let Some((_, n)) = took.max().filter(|&(len, _)| len > SHORT / 3) else {
                    break;
                };
                let (_, taken) = self.inlined.remove(&n).unwrap();
                self.named(n, &taken, readers.get(&n));
                text = self.text(i, l);
            }
            let of = readers.get(&i);
            let one = match of.map(|r| &r[..]) {
                Some(&[r]) => lines.contains(&r) || l.is_none() && r != END && !self.inside(r),
                _ => false,
            };
            if one && text.len() <= SHORT {
                let binds = self.g.lines[i].expr.binds;
                self.inlined.insert(i, (binds, text));
            } else {
                self.named(i, &text, of);
            }
        }
    }

    /// Writes line `i` as a variable.
    fn named(&mut self, i: usize, text: &str, readers: Option<&Vec<usize>>) {
        let line = &self.g.lines[i];
        // The line that ends a module with params takes the name of the
        // module, and any other that of its variable in the model's code.
        let within = |&r: &usize| match self.g.lines.get(r) {
            Some(l) => l.module.starts_with(&*line.module),
            None => false,
        };
        let inner = readers.is_some_and(|r| r.iter().any(within));
        let of = format!("{}.", line.module);
        let ends = !inner && self.g.params.iter().any(|p| p.name.starts_with(&of));
        let mut parts = line.module.split('.').rev();
        let module = parts.find(|p| p.parse::<usize>().is_err()).unwrap_or("");
        let wish = match (module, &*line.variable) {
            (m, _) if ends && !["", "self", "layer", "model"].contains(&m) => m,
            (_, "") => match &*line.op {
                "scaled_dot_product_attention" => "attended",
                "index" => "seen",
                "linalg_vector_norm" => "length",
                "relu" | "gelu" | "silu" | "sigmoid" | "tanh" => "active",
                "where" => "chosen",
                "mean" => "average",
                "add" | "sub" | "mul" | "div" | "sum" | "max" | "min" => "y",
                "matmul" | "einsum" => "product",
                "permute" | "transpose" | "view" | "reshape" => "turned",
                op => op,
            },
            (_, v) => v,
        };
        // Its param has the longer name if several modules have this one.
        let mut weights = text.split("m.").skip(1).map(|t| {
            let word = |c: char| c.is_ascii_alphanumeric() || c == '_';
            t.split(|c| !word(c)).next().unwrap_or("")
        });
        let ends_so = |w: &&str| w.ends_with(&format!("_{wish}")) && w.len() < 30;
        let wish = weights.find(ends_so).unwrap_or(wish);
        let shape = self.g.sizes.list(&line.shape);
        let name = self.fresh(wish);
        self.out += &format!("let {name} = {text};  // [{shape}]\n");
        self.names.insert(i, name);
    }

    /// Whether line `n` is in a loop.
    fn inside(&self, n: usize) -> bool {
        let of = |l: &Loop| (l.start..l.start + l.size * l.count).contains(&n);
        self.loops.iter().any(of)
    }

    fn body(&mut self) {
        let g = self.g;
        // The lines that read a line. In a loop only the first pass counts,
        // and what it hands on is read at its end.
        let mut reader: HashMap<usize, Vec<usize>> = HashMap::from([(g.out, vec![END])]);
        for (i, line) in g.lines.iter().enumerate() {
            let l = self
                .loops
                .iter()
                .find(|l| (l.start..l.start + l.size * l.count).contains(&i));
            if l.is_some_and(|l| i >= l.start + l.size) {
                continue;
            }
            for (z, p) in line.expr.pieces.iter().enumerate() {
                if let Piece::Line(n, _) = *p
                    && l.is_none_or(|l| !l.reads.contains_key(&(i, z)))
                {
                    reader.entry(n).or_default().push(i);
                }
            }
        }
        let mut loops = std::mem::take(&mut self.loops);
        loops.sort_by_key(|l| l.start);
        self.loops = loops.clone();
        let mut at = 0;
        for l in &loops {
            for &(_, from) in &l.carried {
                reader.entry(from).or_default().push(l.start);
            }
            self.lines(at..l.start, None, &reader);
            let mut vars = Vec::new();
            for (k, &(_, from)) in l.carried.iter().enumerate() {
                let start = match self.inlined.get(&from) {
                    Some((_, t)) => t.clone(),
                    None => self.names[&from].clone(),
                };
                // A line below may read an input `x`.
                let free = g.inputs.iter().all(|i| i.name != "x");
                let first = k == 0 && at == 0 && free;
                let name = if first { "x".into() } else { self.fresh("x") };
                self.out += &format!("var {name} = {start};\n");
                vars.push(name);
            }
            self.vars = vars;
            let count = if Some(l.count) == self.count {
                "L".into()
            } else {
                l.count.to_string()
            };
            self.out += &format!("for l in 0..{count} {{\n");
            let before = self.taken.clone();
            let end = l.start + l.size;
            match l.carried[..] {
                // The last line can assign the only variable.
                [(made, _)] if made == end - 1 && !reader.contains_key(&made) => {
                    self.lines(l.start..made, Some(l), &reader);
                    let text = self.text(made, Some(l));
                    self.out += &format!("{} = {text};\n", self.vars[0]);
                }
                // The variables change at the end, after all reads.
                _ => {
                    for (made, _) in &l.carried {
                        reader.entry(*made).or_default().extend([END; 2]);
                    }
                    self.lines(l.start..end, Some(l), &reader);
                    for ((made, _), var) in l.carried.iter().zip(&self.vars) {
                        self.out += &format!("{var} = {};\n", self.names[made]);
                    }
                }
            }
            self.out += "}\n";
            self.taken = before;
            for (&(made, _), var) in l.carried.iter().zip(&self.vars) {
                self.names
                    .insert(made + (l.count - 1) * l.size, var.clone());
            }
            at = l.start + l.size * l.count;
        }
        self.lines(at..g.lines.len(), None, &reader);
        self.out += &format!("return {};\n", self.names[&g.out]);
    }
}

/// Whether a param cannot have this name, since the batch or the optimizer
/// has it.
fn is_taken(name: &str) -> bool {
    let own = ["t", "lr", "b1", "b2", "eps", "wd", "idx", "tgt", "mask"];
    frugl_front::RESERVED.contains(&name) || own.contains(&name)
}

/// Names for the params: the end of the name in the model, as long as it has
/// to be to tell them apart.
fn param_names(names: &[&str], columns: &[String]) -> Vec<String> {
    let is_taken = |name: &str| is_taken(name) || columns.iter().any(|c| c == name);
    let parts = |name: &str| -> Vec<String> {
        let all = name.split('.').filter(|p| *p != "{}" && !p.is_empty());
        let mut all: Vec<_> = all.map(String::from).collect();
        if all.len() > 1 && all.last().is_some_and(|p| p == "weight") {
            all.pop();
        }
        all
    };
    let all: Vec<_> = names.iter().map(|n| parts(n)).collect();
    let end = |p: &[String], n: usize| p[p.len().saturating_sub(n)..].join("_");
    let mut taken = HashSet::new();
    (all.iter().enumerate())
        .map(|(i, p)| {
            let fits = |n: &usize| {
                let name = end(p, *n);
                let reserved = is_taken(&name);
                let others = all.iter().enumerate().filter(|(j, _)| *j != i);
                name.starts_with(|c: char| c.is_ascii_alphabetic())
                    && !reserved
                    && name != "bias"
                    && others.into_iter().all(|(_, o)| end(o, *n) != name)
            };
            let n = (1..p.len()).find(fits).unwrap_or(p.len());
            let mut name = end(p, n).replace(|c: char| !c.is_ascii_alphanumeric(), "_");
            if !name.starts_with(|c: char| c.is_ascii_alphabetic()) || is_taken(&name) {
                name.insert_str(0, "p_");
            }
            while !taken.insert(name.clone()) {
                name.push('_');
            }
            name
        })
        .collect()
}

/// The program for `g`, the graph in the file `from`, with its weights in the
/// file `weights`.
pub fn program(
    g: &Graph,
    task: Task,
    from: &str,
    weights: &str,
    sizes: Option<[usize; 2]>,
) -> String {
    let mut p = Printer {
        g,
        loops: Vec::new(),
        stacks: Vec::new(),
        stacked: HashMap::new(),
        params: Vec::new(),
        names: HashMap::new(),
        vars: Vec::new(),
        taken: ["m", "l", "x", "Model", "B", "T", "C", "L", "V", "forward"]
            .map(String::from)
            .into(),
        inlined: HashMap::new(),
        out: String::new(),
        count: None,
    };
    p.taken.extend(g.inputs.iter().map(|i| i.name.clone()));
    p.taken.extend(frugl_front::RESERVED.map(String::from));
    p.find(0..g.lines.len(), &kinds(g));
    p.count = p
        .loops
        .iter()
        .max_by_key(|l| l.size * l.count)
        .map(|l| l.count);
    let mut names: Vec<_> = p.stacks.iter().map(|s| &*s.name).collect();
    names.extend(g.params.iter().map(|p| &*p.name));
    // A param in a stack has no name of its own.
    for &n in p.stacked.keys() {
        names[p.stacks.len() + n] = "";
    }
    // The columns of a batch are inputs of the same graph as the params.
    let mut columns = Vec::from(["label", "y"].map(String::from));
    for i in &g.inputs {
        columns.extend([i.name.clone(), format!("{}_2", i.name)]);
    }
    p.params = param_names(&names, &columns);
    p.body();

    let values: usize = (g.params.iter().filter(|p| p.table.is_none()))
        .map(|p| p.shape.iter().product::<usize>())
        .sum();
    let notes: String = (g.notes.iter().map(|n| format!("//\n// {n}\n"))).collect();
    let shape = &g.lines[g.out].shape;
    let first = &g.inputs[0].shape;
    // Tokens have a batch, a context and a vocabulary.
    let context = match first[..] {
        [_, t] if task == Task::Tokens => Some(t),
        _ => g.sizes.context,
    };
    let [b, t] = sizes.unwrap_or([first[0], context.unwrap_or(0)]);
    let mut out = format!(
        "// The model of `{from}`, written by `frugl new` from what torch.export\n\
         // saved: {} params. Each names its tensor in the model with `from`. A name\n\
         // with `{{}}` stands for one tensor per layer. The shapes are those of the\n\
         // tensors that the model was exported with.\n\
         //\n{}{notes}const B = {b};",
        crate::hf::grouped(values as u64),
        task.data()
    );
    if context.is_some() {
        out += &format!("  const T = {t};");
    }
    let vocab = (task == Task::Tokens).then(|| shape[shape.len() - 1]);
    if let Some(v) = vocab {
        out += &format!("\nconst V = {v};");
    }
    if let Some(c) = g.sizes.wide {
        out += &format!("\nconst C = {c};  // the numbers in a vector between the layers");
    }
    if let Some(n) = p.count {
        out += &format!("\nconst L = {n};  // layers");
    }
    out += "\n\nmodel Model {\n";
    let mut rows = Vec::new();
    let mut seen = HashSet::new();
    for (n, param) in g.params.iter().enumerate() {
        let (name, tensor, shape) = match p.stacked.get(&n) {
            Some(&(s, _)) if !seen.insert(s) => continue,
            Some(&(s, _)) => {
                let (name, s) = (&p.params[s], &p.stacks[s]);
                let count = s.held.len();
                let count = if Some(count) == p.count {
                    "L".into()
                } else {
                    count.to_string()
                };
                let mut shape = s.shape.iter().map(|&n| g.sizes.text(n)).collect::<Vec<_>>();
                shape.insert(0, count);
                (name, s.from(), shape.join(", "))
            }
            None => (
                &p.params[p.stacks.len() + n],
                param.name.clone(),
                g.sizes.list(&param.shape),
            ),
        };
        rows.push([
            format!("{name}:"),
            if shape.is_empty() {
                "f32".into()
            } else {
                format!("f32[{shape}]")
            },
            crate::json::quote(&tensor),
        ]);
    }
    let wide = |k: usize| rows.iter().map(|r| r[k].len()).max().unwrap_or(0);
    let (a, b) = (wide(0), wide(1));
    for [name, shape, tensor] in &rows {
        if tensor == "\"table_0\"" {
            out += "  // Numbers that the model computes once, such as distances and masks.\n";
        }
        out += &format!("  param {name:a$} {shape:b$} = zeros from {tensor};\n");
    }
    out += "}\n";
    out.extend(g.functions.iter().copied());
    let named = |i: &Input| format!("{}: {}", i.name, typed(g, i, context.is_some()));
    let inputs: Vec<_> = g.inputs.iter().map(named).collect();
    let mut sizes: Vec<_> = shape.iter().map(|&n| g.sizes.text(n)).collect();
    if let (Some(_), [b, t, v]) = (vocab, &mut sizes[..]) {
        (*b, *t, *v) = ("B".into(), "T".into(), "V".into());
    }
    let result = match sizes.is_empty() {
        true => "f32".into(),
        false => format!("f32[{}]", sizes.join(", ")),
    };
    out += &format!(
        "\nfn forward(m: Model, {}) -> {result} {{\n{}}}\n",
        inputs.join(", "),
        p.out
    );
    // Without a param that trains there is nothing to train.
    let any = g.params.iter().any(|p| p.trains);
    let frozen = |p: &Param| !p.trains && (any || p.table.is_some());
    let mut names = Vec::new();
    for (n, _) in g
        .params
        .iter()
        .enumerate()
        .filter(|(_, param)| frozen(param))
    {
        let name = &p.params[(p.stacked.get(&n)).map_or(p.stacks.len() + n, |s| s.0)];
        if !names.contains(name) {
            names.push(name.clone());
        }
    }
    let train = task.train(g, weights, &|i| typed(g, i, context.is_some()));
    let freeze = format!(
        "  freeze    {};\n  store     f32 for frozen;\n  steps ",
        names.join(", ")
    );
    out += &match names.is_empty() {
        true => train,
        false => train.replacen("  steps ", &freeze, 1),
    };
    out
}

/// The type of an input, whose sizes are `B` and `T` for tokens.
fn typed(g: &Graph, i: &Input, context: bool) -> String {
    let mut sizes: Vec<_> = i.shape.iter().map(|&n| g.sizes.text(n)).collect();
    sizes[0] = "B".into();
    if context && i.kind == "i32" && sizes.len() == 2 && i.shape == g.inputs[0].shape {
        sizes[1] = "T".into();
    }
    format!("{}[{}]", i.kind, sizes.join(", "))
}

/// A number for each line that is the same for lines that do the same with
/// other values.
fn kinds(g: &Graph) -> Vec<usize> {
    let mut seen = HashMap::new();
    let kind = |l: &Line| {
        let mut key = format!("{:?} {}", l.shape, l.op);
        for p in &l.expr.pieces {
            key += &match p {
                Piece::Text(t) => format!("\0{t}"),
                Piece::Line(_, min) => format!("\x01{min}"),
                Piece::Param(n) => {
                    let p = &g.params[*n];
                    let name = p
                        .name
                        .split('.')
                        .map(|w| w.parse::<usize>().map_or(w, |_| "{}"));
                    format!("\x02{:?} {}", p.shape, name.collect::<Vec<_>>().join("."))
                }
            };
        }
        let next = seen.len();
        *seen.entry(key).or_insert(next)
    };
    g.lines.iter().map(kind).collect()
}
