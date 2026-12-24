//! What a model learns: the columns of its data and its loss.

use super::*;

#[derive(Copy, Clone, PartialEq, Debug)]
pub enum Task {
    /// The next token at each place, from `[B, T]` to `[B, T, V]`.
    Tokens,
    /// A token for some of the places.
    Places,
    /// One class of `K` for each row.
    Classes,
    /// One class of `K` for each pixel of an image `[B, K, H, W]`.
    Pixels,
    /// A number for each row.
    Number,
    /// A vector for each row, near that of the row that fits it.
    Vectors,
    /// As `Vectors`, of any length.
    Dots,
    /// Whether each of `K` tags is right for a row.
    Tags,
    /// `K` numbers for each row.
    Numbers,
    /// How well each row fits each other, `[B, B]`.
    Pairs,
    /// The model gives its loss.
    Loss,
}

const PLACES: &str = "
// The mean over the places with a label. -100 marks one without, as in PyTorch.
fn labeled[..N, V](scores: f32[..N, V], label: i32[..N]) -> f32 {
  let there = (label != -100) as f32;
  return sum(cross_entropy(scores, where(label != -100, label, 0)) * there) / max(sum(there), 1.0);
}
";
const PAIRS: &str = "
// Row i of one side belongs to row i of the other. The other rows of the batch are
// wrong for it.
fn paired(scores: f32[B, B]) -> f32 {
  let right = arange(B) as i32;
  return 0.5 * mean(cross_entropy(scores, right)) + 0.5 * mean(cross_entropy(scores.T, right));
}
";

const TAGS: &str = "
// The mean over all tags. A label is 1 for a tag that is right and 0 for another.
fn tagged[..S](scores: f32[..S], label: f32[..S]) -> f32 {
  return mean(max(scores, 0.0) - scores * label + log(1.0 + exp(-abs(scores))));
}
";

impl Task {
    /// The task of the model `g`, by `name` or by the shape that it gives.
    pub fn of(g: &Graph, name: Option<&str>) -> Result<Task, String> {
        let (out, first) = (&g.lines[g.out].shape, &g.inputs[0]);
        let b = first.shape[0];
        Ok(match (name, &out[..]) {
            (Some("vectors"), [_, _]) => Task::Vectors,
            (Some("dots"), [_, _]) => Task::Dots,
            (Some("tags"), [_, _]) => Task::Tags,
            (Some("numbers"), &[_, n]) if n > 1 => Task::Numbers,
            (Some("pairs"), [_, _]) => Task::Pairs,
            (_, []) => Task::Loss,
            (None | Some("tokens"), &[n, t, _])
                if g.inputs.len() == 1 && first.kind == "i32" && first.shape == [n, t] =>
            {
                Task::Tokens
            }
            (_, &[n]) | (_, &[n, 1]) if n == b => Task::Number,
            (_, &[n, _]) if n == b => Task::Classes,
            (_, &[n, _, _]) if n == b => Task::Places,
            (_, &[n, _, _, _]) if n == b => Task::Pixels,
            _ => {
                return Err(format!(
                    "it gives a tensor of shape {out:?} for a batch of {b}. frugl trains on a loss, \
                     on [B, K] for a class of each row, on [B, T, V] for a token at each place or \
                     on [B, K, H, W] for a class of each pixel. Wrap your model in a module that \
                     gives one of them"
                ));
            }
        })
    }

    /// The comment that says what data it takes.
    pub fn data(self) -> &'static str {
        match self {
            Task::Tokens => {
                "// To train it write tokens to train.bin and val.bin with `frugl encode`.\n"
            }
            _ => {
                "// To train it write the columns of its `batch` clause to train.safetensors and\n\
                 // val.safetensors. The guide shows how under \"Your own columns\".\n"
            }
        }
    }

    /// The loss, the optimizer and the train block. `typed` gives the type of an
    /// input.
    pub fn train(self, g: &Graph, weights: &str, typed: &dyn Fn(&Input) -> String) -> String {
        let block = crate::hf::train_block("Model", weights, None, crate::Tune::Text, ["", ""]);
        if self == Task::Tokens {
            return block;
        }
        let read = |end: &str| {
            let all: Vec<_> = g
                .inputs
                .iter()
                .map(|i| format!("batch.{}{end}", i.name))
                .collect();
            format!("forward(model, {})", all.join(", "))
        };
        let out = &g.lines[g.out].shape;
        let sizes = |of: &[usize]| g.sizes.list(of);
        let (label, loss, function) = match self {
            Task::Tokens | Task::Loss => ("".into(), read(""), ""),
            Task::Places => (
                format!("label: i32[B, {}]", sizes(&out[1..2])),
                format!("labeled({}, batch.label)", read("")),
                PLACES,
            ),
            Task::Classes => (
                "label: i32[B]".into(),
                format!("mean(cross_entropy({}, batch.label))", read("")),
                "",
            ),
            Task::Pixels => (
                format!("label: i32[B, {}]", sizes(&out[2..])),
                format!("labeled({}.permute(0, 2, 3, 1), batch.label)", read("")),
                PLACES,
            ),
            Task::Number => (
                "y: f32[B]".into(),
                format!("mean(({}.reshape(B) - batch.y) ** 2)", read("")),
                "",
            ),
            Task::Vectors => (
                "".into(),
                format!("paired({} @ {}.T * 20.0)", read(""), read("_2")),
                PAIRS,
            ),
            Task::Dots => (
                "".into(),
                format!("paired({} @ {}.T)", read(""), read("_2")),
                PAIRS,
            ),
            Task::Tags => (
                format!("label: f32[B, {}]", sizes(&out[1..])),
                format!("tagged({}, batch.label)", read("")),
                TAGS,
            ),
            Task::Numbers => (
                format!("y: f32[B, {}]", sizes(&out[1..])),
                format!("mean(({} - batch.y) ** 2)", read("")),
                "",
            ),
            Task::Pairs => ("".into(), format!("paired({})", read("")), PAIRS),
        };
        let column = |end: &str| {
            let of = |i: &Input| format!("{}{end}: {}", i.name, typed(i));
            g.inputs.iter().map(of).collect::<Vec<_>>()
        };
        let mut columns = column("");
        if matches!(self, Task::Vectors | Task::Dots) {
            columns.extend(column("_2"));
        }
        columns.extend(Some(label).filter(|l| !l.is_empty()));
        let block = block
            .replace(
                "tokens(\"train.bin\", B, T)",
                "columns(\"train.safetensors\")",
            )
            .replace("tokens(\"val.bin\", B, T)", "columns(\"val.safetensors\")")
            .replace(
                "  loss      mean(cross_entropy(forward(model, batch.idx), batch.tgt));\n",
                &format!("  batch     {};\n  loss      {loss};\n", columns.join(", ")),
            );
        format!("{function}{block}")
    }
}
