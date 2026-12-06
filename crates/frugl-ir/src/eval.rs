//! The evaluation form of a graph.

use crate::graph::{Graph, NodeId, Op};

impl Graph {
    /// The graph for evaluation: every dropout is replaced by its operand,
    /// so it passes values through unchanged. A node that was only read
    /// for a dropout, such as the read of the step number, is removed, so
    /// evaluation needs neither the step nor the run's seed. Declarations, outputs and
    /// updates stay as they are.
    pub fn eval_mode(&self) -> Graph {
        let before = self.use_counts();
        let mut uses = before.clone();
        let mut removed = vec![false; self.nodes.len()];
        for (i, n) in self.nodes.iter().enumerate().rev() {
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
        let mut out = Graph {
            params: self.params.clone(),
            states: self.states.clone(),
            inputs: self.inputs.clone(),
            scalars: self.scalars.clone(),
            ..Graph::default()
        };
        let mut map: Vec<Option<NodeId>> = Vec::with_capacity(self.nodes.len());
        for (i, n) in self.nodes.iter().enumerate() {
            map.push(match n.op {
                Op::Dropout { .. } => map[n.args[0].index()],
                _ if removed[i] => None,
                _ => {
                    let mut n = n.clone();
                    for a in &mut n.args {
                        *a = map[a.index()].expect("a kept node reads kept nodes");
                    }
                    out.nodes.push(n);
                    Some(NodeId(out.nodes.len() as u32 - 1))
                }
            });
        }
        let at = |v: NodeId| map[v.index()].expect("outputs and updates are kept");
        for o in &self.outputs {
            out.add_output(&o.name, at(o.node));
        }
        for u in &self.updates {
            out.add_update(u.target, at(u.value));
        }
        out
    }
}
