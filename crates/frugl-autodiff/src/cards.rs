//! One graph on two cards: a graph for each card, cut between two layers.
//!
//! [`cut`] gives every node a home: the first card for the layers before the
//! cut and the second for those after it. A node outside the layers is at
//! home where what it reads is, and an update where its gradient is. Leaves,
//! constants and broadcasts have no home. Each card that reads one computes
//! it. A value that the other card reads is an output [`CROSS`] and its
//! number of the graph of its home, and an input of that name of the other
//! graph.
//!
//! So a param that both cards read, such as a tied embedding, is on both. Its
//! home updates it and the new value crosses. Together the cards compute each
//! value as the whole graph does.

use frugl_ir::{CROSS, Graph, InputInfo, Node, NodeId, Op, ParamInfo, ParamSource, Persistent};
use frugl_ir::{Init, Phase, StateInfo};
use std::collections::HashSet;
use std::ops::Range;

/// The graphs that [`cut`] gives.
pub struct Cards {
    pub graphs: [Graph; 2],
    /// What each card holds of the params and states of the whole graph, in
    /// the order of its own.
    pub held: [Vec<Held>; 2],
}

/// A param or state of the whole graph, or some rows of it, on a card.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Held {
    pub of: Persistent,
    /// The indices of its first axis, or `None` for all of it.
    pub rows: Option<Range<usize>>,
}

/// The phase that decides where a node is at home. What a budget recomputes
/// is part of the backward pass.
fn backward(n: &Node) -> bool {
    matches!(n.origin.phase, Phase::Backward | Phase::Recompute)
}

/// The home of each node of `g`, if it has one, with the layers from `at` on
/// the second card.
fn homes(g: &Graph, at: u16) -> Vec<Option<usize>> {
    let mut homes: Vec<Option<usize>> = Vec::with_capacity(g.nodes.len());
    for n in &g.nodes {
        let args = || (n.args.iter()).filter_map(|a| Some((g.ty(*a).elems(), homes[a.index()]?)));
        let layer = n.origin.layer.map(|l| usize::from(l >= at));
        let home = match n.op {
            Op::Broadcast => None,
            _ if n.args.is_empty() => None,
            // The largest arg, and so the gradient, stays where it is.
            _ if n.origin.phase == Phase::Update => {
                (args().max_by_key(|&(n, card)| (n, 1 - card))).map(|a| a.1)
            }
            _ if backward(n) => layer.or_else(|| args().map(|a| a.1).min()),
            // The forward pass does not go back to the first card.
            _ => args().map(|a| a.1).chain(layer).max(),
        };
        homes.push(home);
    }
    homes
}

/// Which nodes a card computes and which it receives.
struct Uses {
    computes: Vec<bool>,
    receives: Vec<bool>,
}

/// Cuts `g` before layer `at`. The params and states are split over the cards
/// as `held` says, or as the nodes of each card read them. Without it, `g` has
/// to be a step whose updates write each param and state that they change.
/// Outputs stay with their value.
pub fn cut(g: &Graph, at: u16, held: Option<&[Vec<Held>; 2]>) -> Result<Cards, String> {
    let homes = homes(g, at);
    let mut uses = [(); 2].map(|_| Uses {
        computes: vec![false; g.nodes.len()],
        receives: vec![false; g.nodes.len()],
    });
    let mut todo: Vec<(usize, NodeId)> = (g.outputs.iter())
        .map(|o| (homes[o.node.index()].unwrap_or(1), o.node))
        .collect();
    let mut updated = [(); 2].map(|_| vec![false; g.updates.len()]);
    loop {
        while let Some((card, x)) = todo.pop() {
            let i = x.index();
            match homes[i] {
                Some(home) if home != card => {
                    if !std::mem::replace(&mut uses[card].receives[i], true) {
                        todo.push((home, x));
                    }
                }
                _ => {
                    if !std::mem::replace(&mut uses[card].computes[i], true) {
                        todo.extend(g.nodes[i].args.iter().map(|&a| (card, a)));
                    }
                }
            }
        }
        // Each card that reads a param or state writes its new value, and so
        // does the home of that value, which holds it if no card reads it.
        for card in 0..2 {
            let reads = read(g, &uses[card]);
            for (u, updated) in g.updates.iter().zip(&mut updated[card]) {
                let home = homes[u.value.index()].unwrap_or(0);
                let on = card == home || reads.contains(&u.target);
                if on && !std::mem::replace(updated, true) {
                    todo.push((card, u.value));
                }
            }
        }
        if todo.is_empty() {
            break;
        }
    }
    let held = match held {
        Some(held) => held.clone(),
        None => hold(g, &uses, &updated)?,
    };
    let crossing: Vec<usize> = (0..g.nodes.len())
        .filter(|&i| uses[0].receives[i] || uses[1].receives[i])
        .collect();
    let graph = |card: usize| card_graph(g, &uses[card], &updated[card], &held[card], &crossing);
    let mut graphs = [graph(0)?, graph(1)?];
    for o in &g.outputs {
        let card = homes[o.node.index()].unwrap_or(1);
        graphs[card]
            .0
            .add_output(&o.name, graphs[card].1[o.node.index()]);
    }
    let graphs = graphs.map(|(g, _)| g);
    for g in &graphs {
        if let Err(e) = g.validate() {
            let e: Vec<String> = e.iter().map(|e| e.to_string()).collect();
            return Err(format!("internal error: {}", e.join(", ")));
        }
    }
    Ok(Cards { graphs, held })
}

/// The params and states that the nodes of a card read.
fn read(g: &Graph, uses: &Uses) -> HashSet<Persistent> {
    let computed = g.nodes.iter().zip(&uses.computes).filter(|x| *x.1);
    let leaf = |n: &Node| match n.op {
        Op::Param(p) => Some(Persistent::Param(p)),
        Op::State(s) => Some(Persistent::State(s)),
        _ => None,
    };
    computed.filter_map(|(n, _)| leaf(n)).collect()
}

/// The params and states that each card holds. Of a param with a leaf for
/// each index it holds the indices it reads. The first card holds what no
/// card reads.
fn hold(g: &Graph, uses: &[Uses; 2], updated: &[Vec<bool>; 2]) -> Result<[Vec<Held>; 2], String> {
    let on = [0, 1].map(|card| {
        let mut on = read(g, &uses[card]);
        let writes = g.updates.iter().zip(&updated[card]).filter(|x| *x.1);
        on.extend(writes.map(|(u, _)| u.target));
        on
    });
    let holds = |card: usize, x: Persistent| on[card].contains(&x);
    let mut held = [Vec::new(), Vec::new()];
    for (p, info) in g.params.iter().enumerate() {
        if matches!(info.source, ParamSource::Slice { .. }) {
            continue;
        }
        let of = Persistent::Param(p as u32);
        let mut rows = [0, 1].map(|card| {
            let read = g.params.iter().enumerate().filter_map(|(c, info)| {
                let ParamSource::Slice { parent, index } = info.source else {
                    return None;
                };
                (parent == p as u32 && holds(card, Persistent::Param(c as u32))).then_some(index)
            });
            read.fold(None, |r: Option<Range<usize>>, i| match r {
                Some(r) => Some(r.start.min(i)..r.end.max(i + 1)),
                None => Some(i..i + 1),
            })
        });
        let n = info.ty.shape.first().copied().unwrap_or(1);
        match &mut rows {
            [Some(a), Some(b)] if a.end > b.start => {
                return Err(format!(
                    "layers on both GPUs need the same rows of `{}`, as in a model that runs its \
                     layers in a loop. Make the batch or the context smaller",
                    info.name
                ));
            }
            [Some(a), Some(b)] => (a.start, a.end, b.end) = (0, b.start, n),
            [Some(a), None] => *a = 0..n,
            [None, Some(b)] => *b = 0..n,
            [None, None] => {
                let on = [holds(0, of), holds(1, of)];
                for card in (0..2).filter(|&c| on[c] || (c == 0 && !on[1])) {
                    held[card].push(Held { of, rows: None });
                }
            }
        }
        for (held, rows) in held.iter_mut().zip(rows) {
            held.extend(rows.map(|r| Held { of, rows: Some(r) }));
        }
    }
    for s in 0..g.states.len() {
        let of = Persistent::State(s as u32);
        let on = [holds(0, of), holds(1, of)];
        for card in (0..2).filter(|&c| on[c] || (c == 0 && !on[1])) {
            held[card].push(Held { of, rows: None });
        }
    }
    Ok(held)
}

/// The graph of a card and its node for each node of `g`, without the
/// outputs of `g`.
fn card_graph(
    g: &Graph,
    uses: &Uses,
    updated: &[bool],
    held: &[Held],
    crossing: &[usize],
) -> Result<(Graph, Vec<NodeId>), String> {
    let mut out = Graph {
        scalars: g.scalars.clone(),
        ..Graph::default()
    };
    let rows_of = |p: u32| held.iter().find(|h| h.of == Persistent::Param(p));
    let mut params = vec![None; g.params.len()];
    for (p, info) in g.params.iter().enumerate() {
        let mut info: ParamInfo = info.clone();
        let root = match info.source {
            ParamSource::Slice { parent, .. } => parent,
            ParamSource::Init(_) => p as u32,
        };
        let Some(Held { rows, .. }) = rows_of(root) else {
            continue;
        };
        if let Some(rows) = rows {
            match &mut info.source {
                ParamSource::Init(init) => {
                    let row = info.ty.elems() / info.ty.shape[0];
                    if let Init::Values(v) = init {
                        *v = v[rows.start * row..rows.end * row].to_vec();
                    }
                    info.ty.shape[0] = rows.len();
                }
                ParamSource::Slice { index, .. } if rows.contains(index) => *index -= rows.start,
                ParamSource::Slice { .. } => continue,
            }
        }
        if let ParamSource::Slice { parent, .. } = &mut info.source {
            *parent = params[*parent as usize].ok_or("internal error: a slice before its param")?;
        }
        params[p] = Some(out.params.len() as u32);
        out.params.push(info);
    }
    let mut states = vec![None; g.states.len()];
    for h in held {
        let Persistent::State(s) = h.of else { continue };
        let info = &g.states[s as usize];
        states[s as usize] = Some(out.states.len() as u32);
        out.states.push(StateInfo {
            param: info.param.and_then(|p| params[p as usize]),
            ..info.clone()
        });
    }
    let missing = || "internal error: a card reads what it does not hold".to_string();
    let mut inputs = vec![None; g.inputs.len()];
    let mut map = vec![NodeId(0); g.nodes.len()];
    for (i, n) in g.nodes.iter().enumerate() {
        let mut node = n.clone();
        let name = || {
            let k = crossing.binary_search(&i).expect("the value crosses");
            format!("{CROSS}{k}")
        };
        if uses.receives[i] {
            node.op = Op::Input(out.inputs.len() as u32);
            node.args.clear();
            out.inputs.push(InputInfo {
                name: name(),
                ty: n.ty.clone(),
            });
        } else if uses.computes[i] {
            match &mut node.op {
                Op::Param(p) => *p = params[*p as usize].ok_or_else(missing)?,
                Op::State(s) => *s = states[*s as usize].ok_or_else(missing)?,
                Op::Input(k) => {
                    let info = &g.inputs[*k as usize];
                    *k = *inputs[*k as usize].get_or_insert_with(|| {
                        out.inputs.push(info.clone());
                        out.inputs.len() as u32 - 1
                    });
                }
                _ => {}
            }
            for a in &mut node.args {
                *a = map[a.index()];
            }
        } else {
            continue;
        }
        out.nodes.push(node);
        map[i] = NodeId(out.nodes.len() as u32 - 1);
        // A value with a home crosses from there.
        if uses.computes[i] && crossing.binary_search(&i).is_ok() {
            out.add_output(&name(), map[i]);
        }
    }
    for (u, _) in g.updates.iter().zip(updated).filter(|x| *x.1) {
        let target = match u.target {
            Persistent::Param(p) => params[p as usize].map(Persistent::Param),
            Persistent::State(s) => states[s as usize].map(Persistent::State),
        };
        out.add_update(target.ok_or_else(missing)?, map[u.value.index()]);
    }
    Ok((out, map))
}
