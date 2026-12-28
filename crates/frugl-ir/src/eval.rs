//! The evaluation form of a graph.

use crate::graph::{Graph, NodeId, Op, ParamSource};

impl Graph {
    /// Makes every [`Op::StopGradient`] a reshape to its own type, which
    /// passes the value through as it does. Once the gradients are built
    /// nothing tells the two apart, and every backend has the reshape.
    pub fn pass_stop_gradients(&mut self) {
        for n in &mut self.nodes {
            if n.op == Op::StopGradient {
                n.op = Op::Reshape;
            }
        }
    }

    /// The graph for evaluation: every dropout is replaced by its operand,
    /// so it passes values through unchanged. A node that was only read
    /// for a dropout, such as the read of the step number, is removed, so
    /// evaluation needs neither the step nor the run's seed. Declarations, outputs and
    /// updates stay as they are.
    pub fn eval_mode(&self) -> Graph {
        let mut g = self.clone();
        g.pass_stop_gradients();
        let before = g.use_counts();
        let mut uses = before.clone();
        let mut removed = vec![false; g.nodes.len()];
        for (i, n) in g.nodes.iter().enumerate().rev() {
            if let Op::Dropout { .. } = n.op {
                // The readers of the dropout read its operand instead.
                uses[n.args[0].index()] += uses[i];
            } else if before[i] == 0 || uses[i] > 0 {
                continue;
            }
            removed[i] = true;
            for a in &n.args {
                uses[a.index()] -= 1;
            }
        }
        let nodes = std::mem::take(&mut g.nodes);
        let mut map: Vec<Option<NodeId>> = Vec::with_capacity(nodes.len());
        for (i, mut n) in nodes.into_iter().enumerate() {
            map.push(match n.op {
                Op::Dropout { .. } => map[n.args[0].index()],
                _ if removed[i] => None,
                _ => {
                    for a in &mut n.args {
                        *a = map[a.index()].expect("a kept node reads kept nodes");
                    }
                    g.nodes.push(n);
                    Some(NodeId(g.nodes.len() as u32 - 1))
                }
            });
        }
        let at = |v: NodeId| map[v.index()].expect("outputs and updates are kept");
        g.outputs.iter_mut().for_each(|o| o.node = at(o.node));
        g.updates.iter_mut().for_each(|u| u.value = at(u.value));
        g
    }

    /// A graph with the params, states, inputs and scalars of this one and
    /// nothing else.
    pub fn declarations(&self) -> Graph {
        Graph {
            params: self.params.clone(),
            states: self.states.clone(),
            inputs: self.inputs.clone(),
            scalars: self.scalars.clone(),
            ..Graph::default()
        }
    }

    /// Whether any param is a slice of param `p`.
    pub fn has_slices(&self, p: u32) -> bool {
        self.params.iter().any(|q| match q.source {
            ParamSource::Slice { parent, .. } => parent == p,
            _ => false,
        })
    }
}
