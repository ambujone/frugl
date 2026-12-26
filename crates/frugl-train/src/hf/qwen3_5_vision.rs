//! The part of a Qwen 3.5 that reads pictures, as transformers'
//! `Qwen3_5VisionModel` computes it: a transformer over the patches of the
//! picture, each of which sees all the others. Then every 2 x 2 patches
//! become one token of the text model.
//!
//! A patch has two kinds of position. A learned table, stretched over the
//! picture, gives a vector that is added to the patch, and RoPE turns half
//! of the channels of a head by the row of the patch and half by its column.
//!
//! The shapes of a program are fixed and those of pictures are not, so the
//! program takes a power of 2 of patches. A picture fills the first ones
//! and the others are masked.

use super::gemma3::{count, positive};
use super::{adapted_block, comment, refused};
use crate::encoder::Values;
use crate::json::Json;
use frugl_image::Rgb;

/// The fewest patches that a program takes.
const FEWEST: usize = 256;
/// The queries whose scores are in memory at once.
const QUERIES: usize = 512;
/// What the processor of these models takes off each channel of a pixel,
/// from 0 to 255, and divides it by.
const HALF: f32 = 127.5;

/// The fewest pixels that the processor of these models gives a picture.
const FEWEST_PIXELS: usize = 1 << 16;

/// The vision model of a Qwen 3.5.
#[derive(Clone, PartialEq, Debug)]
pub struct Vision {
    layers: u64,
    hidden: u64,
    heads: u64,
    mlp: u64,
    /// The channels of the text model.
    out: u64,
    /// Pixels on the side of a patch.
    patch: usize,
    /// Patches on the side of a token.
    merge: usize,
    /// The frames of a video that a patch spans. A picture is the same in
    /// all of them.
    frames: u64,
    /// Rows and columns of the table of positions.
    side: usize,
    theta: f64,
}

impl Vision {
    /// Reads `config`, the bytes of a `config.json`, as transformers'
    /// `Qwen3_5VisionConfig` does.
    pub fn new(config: &[u8]) -> Result<Vision, String> {
        let whole = Json::parse(config)?;
        let is_qwen3_5 = match whole.get("architectures") {
            Some(Json::Arr(a)) => {
                matches!(&a[..], [a] if a.as_str() == Some("Qwen3_5ForConditionalGeneration"))
            }
            _ => false,
        };
        let j = match whole.get("vision_config") {
            Some(j @ Json::Obj(_)) if is_qwen3_5 => j,
            _ => return Err(super::ONLY_QWEN3_5.into()),
        };
        let at = |name: &str| format!("vision_config.{name}");
        if whole.get("quantization").is_some() {
            return Err(
                "frugl reads no pictures with the weights of MLX, which keep the vision \
                        model in another layout. Use the original model for pictures"
                    .into(),
            );
        }
        if (j.get("hidden_act")).is_some_and(|a| a.as_str() != Some("gelu_pytorch_tanh")) {
            return Err(refused(&at("hidden_act"), "is not gelu_pytorch_tanh"));
        }
        match j.get("deepstack_visual_indexes") {
            None => {}
            Some(Json::Arr(layers)) if layers.is_empty() => {}
            Some(_) => return Err(refused(&at("deepstack_visual_indexes"), "is set")),
        }
        if count(j, "in_channels", 3)? != 3 {
            return Err(refused(&at("in_channels"), "is not 3"));
        }
        let (hidden, heads) = (count(j, "hidden_size", 1152)?, count(j, "num_heads", 16)?);
        if !hidden.is_multiple_of(4 * heads) {
            return Err(refused(
                &at("num_heads"),
                &format!("is {heads}: RoPE needs a multiple of 4 of the {hidden} channels in each"),
            ));
        }
        let merge = count(j, "spatial_merge_size", 2)?;
        if !merge.is_power_of_two() || merge > 8 {
            return Err(refused(&at("spatial_merge_size"), "is not 1, 2, 4 or 8"));
        }
        let table = count(j, "num_position_embeddings", 2304)?;
        if table.isqrt().pow(2) != table {
            return Err(refused(&at("num_position_embeddings"), "is not a square"));
        }
        let rope = j.get("rope_parameters").unwrap_or(&Json::Null);
        Ok(Vision {
            layers: count(j, "depth", 27)?,
            hidden,
            heads,
            mlp: count(j, "intermediate_size", 4304)?,
            out: count(j, "out_hidden_size", 3584)?,
            patch: count(j, "patch_size", 16)? as usize,
            merge: merge as usize,
            frames: count(j, "temporal_patch_size", 2)?,
            side: table.isqrt() as usize,
            theta: positive(rope, "rope_parameters.", "rope_theta", 10_000.0)?,
        })
    }

    /// The pixels on the side of a token. The sides of a picture are
    /// multiples of it.
    pub fn cell(&self) -> usize {
        self.patch * self.merge
    }

    /// The most tokens that the processor of these models gives a picture.
    pub const MOST_TOKENS: usize = 1 << 14;

    /// The width and height that a picture is resized to for the model, as
    /// `smart_resize` of its processor computes them: about the shape that it
    /// has, with at most `tokens` tokens.
    pub fn size(&self, picture: &Rgb, tokens: usize) -> Result<[usize; 2], String> {
        let sides = [picture.width(), picture.height()];
        let (long, short) = (sides[0].max(sides[1]), sides[0].min(sides[1]));
        if long > 200 * short {
            return Err(format!(
                "the picture has {}x{} pixels, and the model reads one whose longer side is at \
                 most 200 times the other",
                sides[0], sides[1]
            ));
        }
        let cell = self.cell();
        let most = tokens * cell * cell;
        let pixels = (sides[0] * sides[1]) as f64;
        let cells = sides.map(|n| (n as f64 / cell as f64).round_ties_even() as usize);
        let area = cells[0] * cells[1] * cell * cell;
        let cells = if area > most {
            let shrink = (pixels / most as f64).sqrt();
            sides.map(|n| ((n as f64 / shrink / cell as f64) as usize).max(1))
        } else if area < FEWEST_PIXELS {
            let grow = (FEWEST_PIXELS as f64 / pixels).sqrt();
            sides.map(|n| (n as f64 * grow / cell as f64).ceil() as usize)
        } else {
            cells
        };
        if cells[0] * cells[1] > tokens {
            return Err(format!(
                "the picture takes {} tokens even when it is small, and the most is {tokens}",
                cells[0] * cells[1]
            ));
        }
        Ok(cells.map(|n| n * cell))
    }

    /// The channels of the vectors.
    pub fn channels(&self) -> usize {
        self.out as usize
    }

    /// The rows and columns of tokens that a picture of `width` by `height`
    /// pixels takes.
    pub(crate) fn grid(&self, width: usize, height: usize) -> Result<[usize; 2], String> {
        let cell = self.cell();
        if width == 0 || !width.is_multiple_of(cell) || !height.is_multiple_of(cell) || height == 0
        {
            return Err(format!(
                "the picture is {width}x{height} pixels and not a multiple of {cell} each way"
            ));
        }
        Ok([height / cell, width / cell])
    }

    /// The patches that the program for a picture of `tokens` tokens takes.
    pub(crate) fn patches(&self, tokens: usize) -> usize {
        (tokens * self.merge * self.merge)
            .next_power_of_two()
            .max(FEWEST)
    }

    /// The inputs of the program of `n` patches for `picture`, whose sides
    /// [`Vision::grid`] takes.
    pub(crate) fn inputs(&self, picture: &Rgb, n: usize) -> Vec<(&'static str, Values)> {
        let (p, m) = (self.patch, self.merge);
        let (rows, cols) = (picture.height() / p, picture.width() / p);
        let size = 3 * p * p;
        let mut patches = vec![0.0; n * size];
        let (mut corner, mut share) = (vec![0; n * 4], vec![0.0; n * 4]);
        let mut at = vec![0.0; n * 2];
        for k in 0..rows * cols {
            // The patches of a token follow each other.
            let (token, part) = (k / (m * m), k % (m * m));
            let row = token / (cols / m) * m + part / m;
            let col = token % (cols / m) * m + part % m;
            for (i, v) in patches[k * size..][..size].iter_mut().enumerate() {
                let (channel, y, x) = (i / (p * p), i / p % p, i % p);
                let pixel = (row * p + y) * picture.width() + col * p + x;
                *v = (picture.data()[pixel * 3 + channel] as f32 - HALF) / HALF;
            }
            let [(top, down), (left, right)] =
                [(row, rows), (col, cols)].map(|(i, of)| stretch(i, of, self.side));
            for c in 0..4 {
                let (y, x) = (c / 2, c % 2);
                let (r, c_) = ((top + y).min(self.side - 1), (left + x).min(self.side - 1));
                corner[k * 4 + c] = (r * self.side + c_) as i32;
                share[k * 4 + c] = [1.0 - down, down][y] * [1.0 - right, right][x];
            }
            at[k * 2] = row as f32;
            at[k * 2 + 1] = col as f32;
        }
        vec![
            ("patches", Values::F32(patches)),
            ("corner", Values::I32(corner)),
            ("share", Values::F32(share)),
            ("at", Values::F32(at)),
            ("count", Values::F32(vec![(rows * cols) as f32])),
        ]
    }

    /// The program, whose function `see` gives the vectors of the tokens of
    /// a picture of up to `n` patches, a power of 2.
    pub(crate) fn program(&self, n: usize) -> String {
        let q = n.min(QUERIES);
        let mut s = comment(&format!(
            "The part of a Qwen3_5ForConditionalGeneration that reads pictures: {} layers, \
             {} heads of {} channels, LayerNorm and a GELU MLP. It takes up to {n} patches of \
             {p} x {p} pixels, and every {m} x {m} of them give a vector for the text model.",
            self.layers,
            self.heads,
            self.hidden / self.heads,
            p = self.patch,
            m = self.merge,
        ));
        s += &format!(
            "const N = {n};   // patches\n\
             const Q = {q};   // queries whose scores are in memory at once\n\
             const C = {};  const L = {};  const H = {};  const NH = {};  const HS = C / NH;\n\
             const P = {};   // pixels on the side of a patch\n\
             const F = {};   // frames of a video in a patch\n\
             const M = {};   // patches that give a vector\n\
             const O = {};   // channels of the text model\n\
             const E = {};   // positions in the table\n\
             const R = HS / 4;   // pairs of channels that turn by the row, and by the column\n\
             const THETA = {:?};\n\n",
            self.hidden,
            self.layers,
            self.mlp,
            self.heads,
            self.patch,
            self.frames,
            self.merge * self.merge,
            self.out,
            self.side * self.side,
            self.theta,
        );
        let all = |name: &str| format!("\"model.visual.{name}\"");
        let layer = |name: &str| format!("\"model.visual.blocks.{{}}.{name}\"");
        let params = [
            (
                "patch_w",
                "f32[C, 3, F, P, P]",
                all("patch_embed.proj.weight"),
            ),
            ("patch_b", "f32[C]", all("patch_embed.proj.bias")),
            ("table", "f32[E, C]", all("pos_embed.weight")),
            ("norm1_w", "f32[L, C]", layer("norm1.weight")),
            ("norm1_b", "f32[L, C]", layer("norm1.bias")),
            ("qkv_w", "f32[L, 3 * C, C]", layer("attn.qkv.weight")),
            ("qkv_b", "f32[L, 3 * C]", layer("attn.qkv.bias")),
            ("proj_w", "f32[L, C, C]", layer("attn.proj.weight")),
            ("proj_b", "f32[L, C]", layer("attn.proj.bias")),
            ("norm2_w", "f32[L, C]", layer("norm2.weight")),
            ("norm2_b", "f32[L, C]", layer("norm2.bias")),
            ("up_w", "f32[L, H, C]", layer("mlp.linear_fc1.weight")),
            ("up_b", "f32[L, H]", layer("mlp.linear_fc1.bias")),
            ("down_w", "f32[L, C, H]", layer("mlp.linear_fc2.weight")),
            ("down_b", "f32[L, C]", layer("mlp.linear_fc2.bias")),
            ("norm_w", "f32[C]", all("merger.norm.weight")),
            ("norm_b", "f32[C]", all("merger.norm.bias")),
            (
                "join_w",
                "f32[M * C, M * C]",
                all("merger.linear_fc1.weight"),
            ),
            ("join_b", "f32[M * C]", all("merger.linear_fc1.bias")),
            ("out_w", "f32[O, M * C]", all("merger.linear_fc2.weight")),
            ("out_b", "f32[O]", all("merger.linear_fc2.bias")),
        ]
        .map(|(name, ty, from)| (name, ty, "zeros", from));
        s += &adapted_block("Vision", &params, &[]);
        let looks: Vec<String> = (0..n / q)
            .map(|i| format!("look(q[:, {i} * Q:{} * Q], k, v, count)", i + 1))
            .collect();
        s += &PROGRAM.replace(
            "LOOKS",
            &match &looks[..] {
                [one] => one.clone(),
                _ => format!("concat({}, axis = 1)", looks.join(",\n                 ")),
            },
        );
        s
    }
}

/// Row or column `i` of `n` in a table of `side` that is stretched so that
/// the first and the last of both lie on each other: the one before it and
/// how far it is on the way to the next. In f32 as transformers computes it.
fn stretch(i: usize, n: usize, side: usize) -> (usize, f32) {
    let x = i as f32 * (side - 1) as f32 / (n - 1).max(1) as f32;
    (x.floor() as usize, x - x.floor())
}

/// The functions of the program. `LOOKS` stands for the calls of `look`
/// for all queries.
const PROGRAM: &str = r#"
fn layernorm(x: f32[N, C], w: f32[C], b: f32[C]) -> f32[N, C] {
  let y = x - mean(x, -1, keep);
  return y * rsqrt(mean(y * y, -1, keep) + 1e-6) * w + b;
}

fn gelu_tanh[..S](x: f32[..S]) -> f32[..S] {
  return 0.5 * x * (1.0 + tanh(0.7978845608028654 * (x + 0.044715 * x * x * x)));
}

// x times the normal distribution's probability of a value below x. The tail
// beyond abs(x) is t * p * exp(-x * x / 2). p is a minimax polynomial that we
// fitted with Remez's algorithm to integrals of the normal density. It is
// within 3.4e-8 of the tail's value for every x before rounding to f32.
fn gelu[..S](x: f32[..S]) -> f32[..S] {
  let t = recip(1.0 + 0.25 * abs(x));
  let p = 0.05897527133 + t * (0.06369874372 + t * (-0.03171687115 + t * (0.09559641188 + t * (-0.08087693792 + t * 0.01978192325))));
  let p = 0.09973556672 + t * (0.09973643154 + t * (0.09346635736 + t * (0.08160308634 + t * p)));
  let tail = t * p * exp(-0.5 * x * x);
  return x * where(x < 0.0, tail, 1.0 - tail);
}

// RoPE: the pair (x[i], x[i + 2 * R]) of a head turns by an angle.
fn rope(x: f32[NH, N, HS], ct: f32[N, 2 * R], st: f32[N, 2 * R]) -> f32[NH, N, HS] {
  let a = x[:, :, :2 * R];
  let b = x[:, :, 2 * R:];
  return concat(a * ct - b * st, b * ct + a * st, axis = -1);
}

// What Q queries read from the first `count` patches.
fn look(q: f32[NH, Q, HS], k: f32[NH, N, HS], v: f32[NH, N, HS], count: f32[1]) -> f32[NH, Q, HS] {
  let scores = q @ k.T * (1.0 / sqrt(HS));
  return softmax(where(arange(N) < count, scores, -1e30), -1) @ v;
}

fn attention(m: Vision, x: f32[N, C], l: int, ct: f32[N, 2 * R], st: f32[N, 2 * R], count: f32[1]) -> f32[N, C] {
  let qkv = (x @ m.qkv_w[l].T + m.qkv_b[l]).reshape(N, 3, NH, HS).permute(1, 2, 0, 3);
  let q = rope(qkv[0], ct, st);
  let k = rope(qkv[1], ct, st);
  let v = qkv[2];
  let y = LOOKS;
  return y.permute(1, 0, 2).reshape(N, C) @ m.proj_w[l].T + m.proj_b[l];
}

fn mlp(m: Vision, x: f32[N, C], l: int) -> f32[N, C] {
  return gelu_tanh(x @ m.up_w[l].T + m.up_b[l]) @ m.down_w[l].T + m.down_b[l];
}

// For each patch: its pixels, from -1 to 1 and channel by channel, the 4
// positions of the table around it and the share of each, and its row and
// column. Only the first `count` patches are those of the picture.
fn see(m: Vision, patches: f32[N, 3 * P * P], corner: i32[N, 4], share: f32[N, 4], at: f32[N, 2], count: f32[1]) -> f32[N / M, O] {
  // All frames of a picture are the same.
  let w = sum(m.patch_w.reshape(C, 3, F, P * P), 2).reshape(C, 3 * P * P);
  var x = patches @ w.T + m.patch_b + sum(m.table[corner] * share.reshape(N, 4, 1), 1);
  let angle = (at.reshape(N, 2, 1) * exp(arange(R) * (-log(THETA) / R))).reshape(N, 2 * R);
  let ct = cos(angle);
  let st = sin(angle);
  for l in 0..L {
    x = x + attention(m, layernorm(x, m.norm1_w[l], m.norm1_b[l]), l, ct, st, count);
    x = x + mlp(m, layernorm(x, m.norm2_w[l], m.norm2_b[l]), l);
  }
  let y = layernorm(x, m.norm_w, m.norm_b).reshape(N / M, M * C);
  return gelu(y @ m.join_w.T + m.join_b) @ m.out_w.T + m.out_b;
}
"#;

#[cfg(test)]
mod tests {
    use super::*;
    use frugl_interp::{Env, Float, Tensor, eval_graph};
    use frugl_sched::Target;
    use std::f64::consts::PI;

    /// The config.json of the 0.8B, with what its vision model needs.
    const CONFIG: &str = r#"{"architectures": ["Qwen3_5ForConditionalGeneration"],
        "vision_config": {"deepstack_visual_indexes": [], "depth": 12,
          "hidden_act": "gelu_pytorch_tanh", "hidden_size": 768, "in_channels": 3,
          "intermediate_size": 3072, "model_type": "qwen3_5", "num_heads": 12,
          "num_position_embeddings": 2304, "out_hidden_size": 1024, "patch_size": 16,
          "spatial_merge_size": 2, "temporal_patch_size": 2}}"#;

    fn compile(v: &Vision, n: usize) -> frugl_front::Function {
        let src = v.program(n);
        frugl_front::compile_fn(&src, "see")
            .unwrap_or_else(|e| panic!("{}", frugl_front::render_all(&e, "vision.frugl", &src)))
    }

    /// The count is that of the vision tensors in the model's file.
    #[test]
    fn the_0_8bs_vision_model_compiles_with_its_param_count() {
        let v = Vision::new(CONFIG.as_bytes()).unwrap();
        assert_eq!(v.cell(), 32);
        for n in [256, 1024] {
            let g = compile(&v, n).graph;
            let params: usize = g.params.iter().map(|p| p.ty.elems()).sum();
            assert_eq!(params, 100_592_896);
            assert_eq!(g.ty(g.output("see").unwrap()).shape, [n / 4, 1024]);
        }
    }

    /// The largest relative error of the program's `gelu(-a)` for `a` in
    /// 0.02, 0.04 and so on up to `most`, computed in `F`.
    fn gelu_error<F: Float>(most: usize) -> f64 {
        let n = most * 50;
        let src = Vision::new(CONFIG.as_bytes()).unwrap().program(256)
            + &format!("\nfn run(x: f32[{n}]) -> f32[{n}] {{ return gelu(x); }}\n");
        let g = frugl_front::compile_fn(&src, "run").unwrap().graph;
        let a: Vec<f64> = (1..=n).map(|i| f64::from(i as f32 / 50.0)).collect();
        let mut env = Env::<F>::new(&g, 0);
        let x = a.iter().map(|&a| F::from_f64(-a)).collect();
        env.inputs[0] = Some(Tensor::new(vec![n], x));
        let got = eval_graph(&g, &mut env).unwrap()[0].to_f64();
        let errors = a.iter().zip(got).map(|(&a, got)| {
            // The integral of exp(-s * s / 2) from a to infinity with
            // s = a + u, by Simpson's rule up to where f(u) < 1e-13.
            let f = |u: f64| (-a * u - u * u / 2.0).exp();
            let h = 10.0 / (1.0 + a / 4.0) / 4000.0;
            let sum: f64 = (0..2000)
                .map(|i| 2.0 * i as f64 * h)
                .map(|u| f(u) + 4.0 * f(u + h) + f(u + 2.0 * h))
                .sum();
            let tail = sum * h / 3.0 * (-a * a / 2.0).exp() / (2.0 * PI).sqrt();
            (got / (-a * tail) - 1.0).abs()
        });
        errors.fold(0.0, f64::max)
    }

    #[test]
    fn gelu_is_x_times_the_normal_probability() {
        let exact = gelu_error::<f64>(30);
        assert!(exact < 3.4e-8, "{exact:e}");
        let rounded = gelu_error::<f32>(12);
        assert!(rounded < 5e-6, "{rounded:e}");
    }

    /// All scores of a layer at once would take 805 MB.
    #[test]
    fn a_large_picture_keeps_few_scores_in_memory() {
        let v = Vision::new(CONFIG.as_bytes()).unwrap();
        let g = compile(&v, 4096).graph;
        for target in [Target::Cpu, Target::Gpu] {
            let (_, _, plan) = frugl_plan::prepare(&g, target).unwrap();
            let bytes = plan.layout.transient_bytes;
            assert!(bytes < 200_000_000, "{target:?}: {bytes}");
        }
    }

    #[test]
    fn a_picture_fills_a_power_of_2_of_patches() {
        let v = Vision::new(CONFIG.as_bytes()).unwrap();
        assert_eq!(v.grid(96, 32), Ok([1, 3]));
        assert!(v.grid(96, 40).is_err());
        assert!(v.grid(0, 32).is_err());
        assert_eq!(
            [1, 64, 65, 600].map(|n| v.patches(n)),
            [256, 256, 512, 4096]
        );
    }

    /// The patches of a token follow each other, and the corners of the
    /// table lie on those of the picture.
    #[test]
    fn patches_have_their_pixels_and_positions() {
        let v = Vision::new(CONFIG.as_bytes()).unwrap();
        // A pixel's red is its patch's column, and its green the row.
        let data = (0..32 * 64).flat_map(|i| [(i % 64 / 16) as u8, (i / 64 / 16) as u8, 255]);
        let picture = Rgb::new(64, 32, data.collect()).unwrap();
        let inputs = v.inputs(&picture, 256);
        let f32s = |name: &str| match &inputs.iter().find(|i| i.0 == name).unwrap().1 {
            Values::F32(v) => v.clone(),
            Values::I32(v) => v.iter().map(|&x| x as f32).collect(),
        };
        let places = [
            [0, 0],
            [0, 1],
            [1, 0],
            [1, 1],
            [0, 2],
            [0, 3],
            [1, 2],
            [1, 3],
        ];
        assert_eq!(
            f32s("at")[..16],
            places
                .as_flattened()
                .iter()
                .map(|&x| x as f32)
                .collect::<Vec<_>>()
        );
        let patches = f32s("patches");
        for (k, [row, col]) in places.into_iter().enumerate() {
            for (channel, v) in [col as f32, row as f32, 255.0].into_iter().enumerate() {
                assert_eq!(patches[(k * 3 + channel) * 256 + 9], (v - 127.5) / 127.5);
            }
        }
        assert_eq!(f32s("count"), [8.0]);
        let (corner, share) = (f32s("corner"), f32s("share"));
        assert_eq!((corner[0], share[0]), (0.0, 1.0));
        assert_eq!((corner[7 * 4], share[7 * 4]), (2303.0, 1.0));
        // Column 1 of 4 lies at 47 / 3 of the table.
        assert_eq!(corner[4..8], [15.0, 16.0, 63.0, 64.0]);
        assert!((share[5] - 2.0 / 3.0).abs() < 1e-5 && share[6..8] == [0.0, 0.0]);
    }

    /// The sizes of `smart_resize` in transformers.
    #[test]
    fn sizes_are_those_of_the_processor() {
        let v = Vision::new(CONFIG.as_bytes()).unwrap();
        let size = |w: usize, h: usize, tokens| {
            v.size(&Rgb::new(w, h, vec![0; w * h * 3]).unwrap(), tokens)
        };
        for (w, h, tokens, want) in [
            (600, 400, 1024, [608, 384]),
            (4032, 3024, 1024, [1152, 864]),
            (4032, 3024, Vision::MOST_TOKENS, [4032, 3008]),
            (20, 14, 1024, [320, 224]),
            (1800, 60, 1024, [1792, 64]),
            (48, 80, 1024, [224, 352]),
            (3000, 15, 1024, [3648, 32]),
            (1040, 1008, 1024, [1024, 1024]),
            (720, 1280, 256, [384, 672]),
        ] {
            assert_eq!(size(w, h, tokens), Ok(want), "{w}x{h}");
        }
        assert!(size(201, 1, 1024).unwrap_err().contains("200 times"));
        assert!(size(3000, 15, 64).unwrap_err().contains("takes 114 tokens"));
    }

    #[test]
    fn refusals_name_the_field() {
        for (from, to, want) in [
            ("[]", "[5]", "`vision_config.deepstack_visual_indexes`"),
            ("gelu_pytorch_tanh", "gelu", "`vision_config.hidden_act`"),
            (
                r#""num_heads": 12"#,
                r#""num_heads": 5"#,
                "`vision_config.num_heads`",
            ),
            ("2304", "2300", "`vision_config.num_position_embeddings`"),
            (
                r#"merge_size": 2"#,
                r#"merge_size": 3"#,
                "`vision_config.spatial_merge_size`",
            ),
            ("Qwen3_5For", "Gemma3For", "reads pictures"),
        ] {
            let e = Vision::new(CONFIG.replace(from, to).as_bytes()).unwrap_err();
            assert!(e.contains(want), "{to}: {e}");
        }
    }
}
