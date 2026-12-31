//! `frugl check MODEL.gguf --like ADAPTER`: whether a GGUF file still has what a
//! LoRA adapter learned.
//!
//! It needs no run of the model. For each matrix that the adapter changes, the
//! file should have `w + d`: the base model's `w` and the update `d` of the
//! adapter. So the part of `d` that is in the file's matrix minus `w` says how
//! strong the training is there: 1 if it is whole, 0 if it is gone, and 1/2 if
//! the update was added with half its scale. The rounding of a small file is
//! much larger than `d`, but it points nowhere in particular, so over the many
//! values of a matrix next to nothing of it is left in that part.
//!
//! Rounding can still bury what was learned. LoRA reads only the few directions of
//! the input that its `a` has, so what counts is the rounding in those, next to `d`.
//! See [`BURIED`].
//!
//! The matrices are read a few rows at a time, so the check takes little memory.

use super::import::{Head, placed};
use super::*;
use crate::chat::{Message, Role, Told, template_text};
use crate::json::quote;
use crate::learned::{PEFT_CONFIG, PEFT_FILE, PEFT_PREFIX};
use crate::safetensors::{SafeTensors, TensorInfo};
use std::collections::BTreeMap;
use std::fs::File;
use std::io::Read;
use std::sync::Mutex;

/// What [`kept`] finds.
#[derive(Clone, PartialEq, Debug)]
pub struct Kept {
    /// Whether the file has all that the adapter learned.
    pub whole: bool,
    /// `kept`, `partly lost` or `lost`, why, and what to do about it.
    pub text: String,
}

/// The rounding in the directions that LoRA reads, next to the update, from which
/// on it hides what was learned.
///
/// Measured in PyTorch on small models with updates of several sizes, rounded to 8, 5, 4, 3
/// and 2 bits: how far the scores are from those of the adapter, next to how far the base
/// model's are, grows with the square of this number. Right Q4_K_M files had up to 1.3 and
/// 2 bits 1.6 to 6.5.
const BURIED: f64 = 1.5;

/// The rounding from which on it can hide a part of it. Between this and [`BURIED`] some files
/// were as good as the adapter and some no better than the base model.
const NOTICED: f64 = 0.7;

/// The rounding next to the matrix itself from which on the whole model breaks. 4 bits
/// moved the same models by up to 0.09 and 2 bits by 0.33.
const BROKEN: f64 = 0.25;

/// How far from 1 the strength of an update still counts as whole. The scores move with the
/// square of what is missing, so this is a 16th of what was learned. Good files have less than
/// 0.9 in some matrices: a merge in bf16 drops the smallest changes of the largest weights.
const NEAR_ONE: f64 = 0.25;

/// How much of an update may seem to be in a matrix that has none of it.
const NEAR_ZERO: f64 = 0.1;

/// The values of a matrix that a thread compares at once.
const VALUES: usize = 1 << 19;

/// Compares the GGUF file `file` with the PEFT adapter in the folder `adapter` and
/// the model in the folder `base` that the adapter was trained on. Fails if they do
/// not belong together.
pub fn kept(file: &Path, adapter: &Path, base: &Path) -> Result<Kept, String> {
    let (head, gguf) = Head::open(file)?;
    let is = |key: &str, value: &str| head.meta.get(key).and_then(Json::as_str) == Some(value);
    if is("general.type", "adapter") {
        return Err(
            "it has only an adapter, which llama.cpp adds to a model with --lora. Give the \
                    file of the whole model"
                .into(),
        );
    }
    if head.count("split.count").is_ok_and(|n| n > 1) {
        return Err(
            "it is one of several parts of a model. Join them with `llama-gguf-split \
                    --merge FIRST.gguf WHOLE.gguf` and give that file"
                .into(),
        );
    }
    let mut adapter_file = open(&adapter.join(PEFT_FILE))?;
    let updates = read_updates(adapter, &mut adapter_file)?;
    let index = base.join("model.safetensors.index.json");
    let weights = match index.is_file() {
        true => SafeTensors::open_index(&index).map_err(|e| format!("{}: {e}", index.display()))?,
        false => open(&base.join("model.safetensors"))?,
    };
    let own: HashMap<String, TensorInfo> = (weights.tensors.iter())
        .map(|t| (plain_name(&t.name), t.clone()))
        .collect();
    let places = Places::new(&head, base)?;
    let all = Compare {
        gguf: Mutex::new(gguf),
        weights: Mutex::new(weights),
        adapter: Mutex::new(adapter_file),
    };

    let mut r = Report::default();
    // The matrices that the adapter has as the base model has them.
    let mut same = Vec::new();
    let tied = !own.contains_key(HEAD_WEIGHT) || places.tied;
    for u in &updates {
        let from = match u.weight == HEAD_WEIGHT && tied {
            true => EMBED_WEIGHT,
            false => &u.weight,
        };
        let w = (own.get(from)).ok_or_else(|| {
            format!(
                "the adapter trained `{}`, which {} does not have. Give the model that it was \
                 trained on with --base",
                u.weight,
                base.display()
            )
        })?;
        let mut there = places.compare(&all, &head, &u.weight, w, Some(u))?;
        // A file can have one matrix for both the embedding and a head that was trained with it.
        if there.is_none() && u.weight == HEAD_WEIGHT && matches!(u.change, Update::Whole(_)) {
            there =
                (places.compare(&all, &head, EMBED_WEIGHT, w, Some(u))?).filter(|(place, s)| {
                    let f = Found::new(u, &head, place, *s, w);
                    s.dd == 0.0 || !s.dd.is_finite() || f.whole() && !f.other()
                });
        }
        let Some((place, sums)) = there else {
            if u.weight == HEAD_WEIGHT {
                r.faults.push(NO_HEAD.into());
            } else if let Some(p) = places.known.get(&u.weight) {
                r.faults.push(format!(
                    "The file has no `{}` of the size that the model gives it, and the adapter \
                     trained it. Convert the merged model again",
                    p.gguf
                ));
            } else {
                r.unread.push(u.weight.clone());
            }
            continue;
        };
        if !sums.dd.is_finite() {
            return Err(format!(
                "{}: the update of `{}` has a value that is no number, so the training went \
                 wrong. Take an adapter from an earlier step",
                adapter.join(PEFT_FILE).display(),
                u.weight
            ));
        }
        if !sums.ee.is_finite() {
            r.faults.push(no_number(&place.gguf));
        } else if sums.dd > 0.0 {
            r.found.push(Found::new(u, &head, &place, sums, w));
        } else {
            same.push(&u.weight);
        }
    }
    let trained =
        |name: &str| updates.iter().any(|u| u.weight == name) && !same.iter().any(|w| *w == name);
    if r.found.is_empty() && r.faults.is_empty() {
        return Err(match r.unread.first().map(|w| module(w)) {
            Some(m) => format!(
                "frugl does not know where a GGUF file of the kind `{}` has `{m}`, so it cannot \
                 compare them",
                places.arch
            ),
            None => format!(
                "{}: every update in it is 0, so there is no training to look for",
                adapter.join(PEFT_FILE).display()
            ),
        });
    }
    let mut lacks: Vec<&str> = (places.known.iter())
        .filter(|(weight, p)| {
            !matches!(weight.as_str(), EMBED_WEIGHT | HEAD_WEIGHT)
                && !updates.iter().any(|u| u.weight == **weight)
                && !head.tensors.contains_key(&p.gguf)
        })
        .map(|(_, p)| p.gguf.as_str())
        .collect();
    lacks.sort_unstable();
    if let Some(first) = lacks.first() {
        r.faults.push(format!(
            "The file has no `{first}`, which the model needs, and lacks {} tensors in all. \
             Convert the merged model again",
            lacks.len()
        ));
    }
    if places.heads.is_some() && places.arch != "llama" {
        r.notes.push(format!(
            "frugl does not know in which order a file of the kind `{}` has the rows of `attn_q` \
             and `attn_k`, so a wrong order is not found. Try a prompt",
            places.arch
        ));
    }
    // The embedding and the head of the base, which a file often ties wrongly.
    if !trained(HEAD_WEIGHT) && !head.tensors.contains_key(OUTPUT) {
        if !tied {
            r.faults.push(NO_HEAD_OF_BASE.into());
        } else if trained(EMBED_WEIGHT) {
            r.notes.push(TIED_EMBED.into());
        }
    }
    // What is wrong with a matrix that should be that of the base.
    let other = |weight: &str, from: &str| -> Result<Option<String>, String> {
        let (Some(w), false) = (own.get(from), trained(weight)) else {
            return Ok(None);
        };
        let Some((place, sums)) = places.compare(&all, &head, weight, w, None)? else {
            return Ok(None);
        };
        let most = rounding(head.tensors[&place.gguf].kind).powi(2) * sums.ww;
        Ok(match sums.ee.is_finite() {
            true => (sums.ee > most).then(|| other_tensor(&place.gguf)),
            false => Some(no_number(&place.gguf)),
        })
    };
    let embed = other(EMBED_WEIGHT, EMBED_WEIGHT)?;
    let output = other(HEAD_WEIGHT, if tied { EMBED_WEIGHT } else { HEAD_WEIGHT })?;
    r.other_base(base)?;
    r.faults
        .extend(embed.map(|fault| match trained(HEAD_WEIGHT) {
            true => TIED_BOTH.into(),
            false => fault,
        }));
    r.faults.extend(output);
    r.template(&head, adapter, base)?;
    Ok(r.say(&updates))
}

const EMBED_WEIGHT: &str = "model.embed_tokens.weight";
const HEAD_WEIGHT: &str = "lm_head.weight";
/// The name of the LM head in a GGUF file.
const OUTPUT: &str = "output.weight";

const NO_HEAD: &str = "The adapter trained the output layer `lm_head` and the file has no \
                       `output.weight`, so llama.cpp takes `token_embd.weight` for it, without the \
                       training. Merge with \"tie_word_embeddings\": false in config.json and \
                       lm_head.weight in the weights, then convert again";
const NO_HEAD_OF_BASE: &str = "The model has an output layer `lm_head` of its own and the file has \
                               no `output.weight`, so llama.cpp takes `token_embd.weight` for it. \
                               Set \"tie_word_embeddings\": false in the config.json of the merged \
                               model and convert again";
const TIED_BOTH: &str = "The adapter trained the output layer `lm_head` and not the embedding, and \
                         in the file `token_embd.weight` changed too: the two were tied when the \
                         adapter was merged. Merge with \"tie_word_embeddings\": false in \
                         config.json, then convert again";

const TIED_EMBED: &str = "the adapter trained the embedding, and llama.cpp also takes it for the \
                          output layer. PEFT trains with the output layer of the base model unless \
                          \"ensure_weight_tying\" is true. Try a few prompts with both";

fn no_number(name: &str) -> String {
    format!("`{name}` has a value that is no number. Convert the merged model again")
}

fn other_tensor(name: &str) -> String {
    format!(
        "`{name}` is not that of the base model, and the adapter did not train it. Convert again \
         from the base model with the adapter merged"
    )
}

/// The largest part of a matrix that rounding it to `kind` moves, with room to spare.
fn rounding(kind: Stored) -> f64 {
    use Stored::*;
    match kind {
        F32 | F16 | Bf16 => 0.01,
        Q8_0 | Q6K => 0.06,
        Q5_0 | Q5_1 | Q5K => 0.12,
        Q4_0 | Q4_1 | Q4K | Iq4Nl | Iq4Xs | Mxfp4 => 0.25,
        Q3K | Iq3Xxs | Iq3S => 0.4,
        Q1_0 | Q2_0 | Pq2_0 | Ptq1_0 | Q2K | Iq2Xxs | Iq2Xs | Iq2S | Iq1S | Iq1M => 0.7,
    }
}

fn open(path: &Path) -> Result<SafeTensors<File>, String> {
    SafeTensors::open(path).map_err(|e| format!("{}: {e}", path.display()))
}

/// The name of a tensor or a module of any model as its text model alone has it.
fn plain_name(name: &str) -> String {
    let name = name.strip_prefix(PEFT_PREFIX).unwrap_or(name);
    let name = super::super::text_name(name).unwrap_or_else(|| name.into());
    name.replace("model.unembed_tokens.", "lm_head.")
}

/// The last part of the name of the module with the weight `name`.
fn module(name: &str) -> &str {
    let name = name.strip_suffix(".weight").unwrap_or(name);
    name.rsplit('.').next().unwrap_or(name)
}

/// The number of the layer in `name`.
fn layer(name: &str) -> Option<usize> {
    let (_, rest) = name.split_once(".layers.")?;
    rest.split('.').next()?.parse().ok()
}

/// What an adapter does to one matrix.
struct Learned {
    /// The matrix, as the text model names it.
    weight: String,
    scale: f64,
    change: Update,
}

enum Update {
    /// `b @ a`, and for DoRA the length of each row of the sum.
    Lora {
        a: Box<TensorInfo>,
        b: Box<TensorInfo>,
        lengths: Option<TensorInfo>,
    },
    /// A matrix in place of the base model's, as `modules_to_save` has it.
    Whole(TensorInfo),
}

/// The updates of the adapter `st` in the folder `dir`, with the scale that PEFT gives
/// each.
fn read_updates(dir: &Path, st: &mut SafeTensors<File>) -> Result<Vec<Learned>, String> {
    let path = dir.join(PEFT_CONFIG);
    let at = |e: String| format!("{}: {e}", path.display());
    let config = std::fs::read(&path).map_err(|e| at(io_message(&e)))?;
    let j = Json::parse(&config).map_err(at)?;
    let kind = j.get("peft_type").and_then(Json::as_str).unwrap_or("LORA");
    if kind != "LORA" {
        return Err(at(format!(
            "the adapter is of the kind {kind:?}, and frugl compares those of \"LORA\""
        )));
    }
    if let Some(bias) = j
        .get("bias")
        .and_then(Json::as_str)
        .filter(|b| *b != "none")
    {
        return Err(at(format!(
            "the adapter trained biases too, \"bias\": {bias:?}, which frugl does not compare"
        )));
    }
    // These start from a base model that they change too.
    let start = j.get("init_lora_weights").and_then(Json::as_str);
    let own = ["pissa", "olora", "corda", "loftq"];
    if let Some(start) = start.filter(|s| own.iter().any(|o| s.starts_with(o))) {
        return Err(at(format!(
            "\"init_lora_weights\": {start:?} changed the base model too, so the adapter alone does \
             not say what was learned. Save it again with save_pretrained(..., \
             path_initial_model_for_weight_conversion=...) of PEFT"
        )));
    }
    let alpha = (j.get("lora_alpha").and_then(Json::as_f64)).ok_or_else(|| {
        at("it needs \"lora_alpha\", the number that the updates are scaled by".into())
    })?;
    let patterns = match j.get("alpha_pattern") {
        Some(Json::Obj(list)) => &list[..],
        _ => &[],
    };
    let plain = |c: char| c.is_ascii_alphanumeric() || matches!(c, '_' | '.' | '-');
    let text = |key: &str| key.replace("\\.", ".");
    if let Some((key, _)) = (patterns.iter()).find(|(k, _)| {
        !text(k.trim_start_matches('^').trim_end_matches('$'))
            .chars()
            .all(plain)
    }) {
        return Err(at(format!(
            "\"alpha_pattern\" has {key:?}. Write the names of the modules in its place, each with \
             its number, such as \"layers.0.self_attn.q_proj\""
        )));
    }
    let root = j.get("use_rslora") == Some(&Json::Bool(true));
    let mut out = Vec::new();
    let mut others = Vec::new();
    for t in &st.tensors {
        let name = plain_name(&t.name);
        if let Some(m) = name.strip_suffix(".lora_A.weight") {
            let of = |end: &str| {
                let from = t.name.strip_suffix("lora_A.weight").unwrap_or_default();
                st.get(&format!("{from}{end}")).cloned()
            };
            let b = of("lora_B.weight");
            let b = b.ok_or_else(|| format!("the adapter has `{}` and no lora_B", t.name))?;
            let (&[rank, _], &[_, other]) = (&t.shape[..], &b.shape[..]) else {
                return Err(format!("`{}` of the adapter is not a matrix", t.name));
            };
            if rank == 0 || rank != other {
                return Err(format!(
                    "`{}` of the adapter is {:?} and its lora_B is {:?}",
                    t.name, t.shape, b.shape
                ));
            }
            let lengths =
                of("lora_magnitude_vector").or_else(|| of("lora_magnitude_vector.weight"));
            if let Some(l) =
                (lengths.as_ref()).filter(|l| l.shape.iter().product::<usize>() != b.shape[0])
            {
                return Err(format!(
                    "`{}` of the adapter is {:?} and its lora_B is {:?}",
                    l.name, l.shape, b.shape
                ));
            }
            let alpha = match patterns.iter().find(|(key, _)| names(key, m)) {
                Some((_, a)) => a.as_f64().ok_or_else(|| {
                    at(format!(
                        "\"alpha_pattern\" gives {m} a value that is no number"
                    ))
                })?,
                None => alpha,
            };
            out.push(Learned {
                weight: format!("{m}.weight"),
                scale: alpha
                    / if root {
                        (rank as f64).sqrt()
                    } else {
                        rank as f64
                    },
                change: Update::Lora {
                    a: t.clone().into(),
                    b: b.into(),
                    lengths,
                },
            });
        } else if !name.contains(".lora_") && !name.contains(".base_layer.") {
            match t.shape.len() {
                2 if !name.contains("trainable_tokens") => out.push(Learned {
                    weight: name.replace(".modules_to_save.", "."),
                    scale: 1.0,
                    change: Update::Whole(t.clone()),
                }),
                _ => others.push(t.name.clone()),
            }
        } else if name.contains(".lora_") && !name.contains(".lora_magnitude_vector") {
            let a = (t.name.strip_suffix("lora_B.weight")).map(|m| format!("{m}lora_A.weight"));
            if a.is_none_or(|a| st.get(&a).is_none()) {
                others.push(t.name.clone());
            }
        }
    }
    if let Some(name) = others.first() {
        return Err(format!(
            "{}: frugl does not compare what the adapter trained in `{name}`. It compares \
             matrices with LoRA and whole ones",
            dir.join(PEFT_FILE).display()
        ));
    }
    if out.is_empty() {
        return Err(format!(
            "{}: it has no LoRA params",
            dir.join(PEFT_FILE).display()
        ));
    }
    Ok(out)
}

/// Whether the key of a pattern in an adapter's config is for the module `name`: the end of
/// the name, or all of it after `^`.
fn names(key: &str, name: &str) -> bool {
    let key = key.trim_end_matches('$').replace("\\.", ".");
    if let Some(key) = key.strip_prefix('^') {
        return name == key;
    }
    name == key
        || name
            .strip_suffix(&key[..])
            .is_some_and(|s| s.ends_with('.'))
}

/// Where a GGUF file has the matrices of a model.
struct Places {
    arch: String,
    /// Whether the config says that the head is the embedding.
    tied: bool,
    /// By the name of the weight, for the models that frugl writes.
    known: HashMap<String, Place>,
    /// For the others the heads of the queries and of the keys. llama.cpp orders their rows
    /// anew for some kinds.
    heads: Option<[usize; 2]>,
}

/// Where a file has a matrix.
#[derive(Clone)]
struct Place {
    gguf: String,
    /// The values of the tensor before it.
    before: usize,
    change: Change,
}

/// More names than [`LAYER`] has, of models that frugl does not write.
const MORE: [(&str, &str); 7] = [
    ("self_attn.out_proj.weight", "attn_output.weight"),
    ("self_attn.qkv_proj.weight", "attn_qkv.weight"),
    ("feed_forward.w1.weight", "ffn_gate.weight"),
    ("feed_forward.w2.weight", "ffn_down.weight"),
    ("feed_forward.w3.weight", "ffn_up.weight"),
    ("conv.in_proj.weight", "shortconv.inproj.weight"),
    ("conv.out_proj.weight", "shortconv.outproj.weight"),
];

impl Places {
    fn new(h: &Head, base: &Path) -> Result<Places, String> {
        let arch = h.get("general.architecture")?.as_str().unwrap_or_default();
        if ternary::turned(h) {
            return Err(
                "it holds ternary weights, which cannot take up an adapter. Give llama.cpp the \
                 adapter with --lora"
                    .into(),
            );
        }
        let path = base.join("config.json");
        let at = |e: String| format!("{}: {e}", path.display());
        let bytes = std::fs::read(&path).map_err(|e| at(io_message(&e)))?;
        let config = text_config(&bytes).map_err(at)?;
        let tied = config.get("tie_word_embeddings") == Some(&Json::Bool(true));
        let mut known = HashMap::new();
        let mut heads = None;
        match model(&config) {
            Ok(m) if m.kind.arch() == arch => {
                for p in wants(&m).into_iter().flat_map(|w| placed(h, w)) {
                    known.insert(
                        p.piece.hf,
                        Place {
                            gguf: p.gguf,
                            before: p.before,
                            change: p.piece.change,
                        },
                    );
                }
            }
            Ok(m) => {
                return Err(format!(
                    "the file is a model of the kind `{arch}` and {} one of `{}`. Give the model \
                     that the adapter was trained on with --base",
                    base.display(),
                    m.kind.arch()
                ));
            }
            Err(_) => {
                let count = |key: &str| h.count(&format!("{arch}.attention.{key}")).ok();
                heads = count("head_count").map(|q| {
                    let kv = count("head_count_kv").unwrap_or(q);
                    [q as usize, kv as usize]
                });
            }
        }
        Ok(Places {
            arch: arch.to_string(),
            tied,
            known,
            heads,
        })
    }

    /// The sums for `weight`, which is `w` in the base model, and where the file has it. If the
    /// order of its rows is not known, it is the one that is closer to `w`.
    fn compare(
        &self,
        all: &Compare,
        h: &Head,
        weight: &str,
        w: &TensorInfo,
        u: Option<&Learned>,
    ) -> Result<Option<(Place, Sums)>, String> {
        let Some(place) = self.find(h, weight, &w.shape) else {
            return Ok(None);
        };
        let sums = all.compare(w, u, h, &place)?;
        let heads = self
            .heads
            .and_then(|[q, kv]| match place.gguf.split_once(".attn_")?.1 {
                "q.weight" => Some(q),
                "k.weight" => Some(kv),
                _ => None,
            });
        let Some(order) = heads.and_then(|heads| turned(w.shape[0], heads)) else {
            return Ok(Some((place, sums)));
        };
        let moved = Place {
            change: Change::rows(Some(order)),
            ..place.clone()
        };
        let others = all.compare(w, u, h, &moved)?;
        // llama.cpp turns the positions of all models of the kind llama in this order.
        Ok(Some(match self.arch == "llama" || others.ee < sums.ee {
            true => (moved, others),
            false => (place, sums),
        }))
    }

    /// Where the file has `weight`, whose shape in the base model is `shape`.
    fn find(&self, h: &Head, weight: &str, shape: &[usize]) -> Option<Place> {
        let plain = |gguf: String| Place {
            gguf,
            before: 0,
            change: Change::default(),
        };
        let place = match weight {
            EMBED_WEIGHT => plain("token_embd.weight".into()),
            HEAD_WEIGHT => plain(OUTPUT.into()),
            _ => match self.known.get(weight) {
                Some(p) => p.clone(),
                None => {
                    let (l, rest) = weight.strip_prefix("model.layers.")?.split_once('.')?;
                    let name = (LAYER.iter().chain(&MORE)).find(|n| n.0 == rest)?.1;
                    plain(format!("blk.{l}.{name}"))
                }
            },
        };
        let t = h.tensors.get(&place.gguf)?;
        // The file can have more or fewer rows of tokens than the model.
        let tokens = matches!(weight, EMBED_WEIGHT | HEAD_WEIGHT);
        let rows = t.shape.iter().rev().skip(1).product::<usize>();
        // The config of the model can have other sizes than its weights.
        let whole = |order: &Option<Order>, n| order.as_ref().is_none_or(|o| o.0.len() == n);
        let fits = shape.len() == 2
            && whole(&place.change.rows, shape[0])
            && whole(&place.change.cols, shape[1])
            && t.shape.last() == Some(&shape[1])
            && (tokens || rows * shape[1] >= place.before + shape[0] * shape[1]);
        fits.then_some(place)
    }
}

/// The order of llama.cpp for the `rows` rows of `heads` heads. `None` if they are not pairs of
/// rows for each head, as with a wrong number in the file.
fn turned(rows: usize, heads: usize) -> Option<Order> {
    let each = rows.checked_div(heads)?;
    (each > 0 && each.is_multiple_of(2) && rows.is_multiple_of(heads))
        .then(|| Order::rope(rows, heads))
}

/// Sums over the values of a matrix, where `w` is the base model's, `d` the update and `e`
/// the file's matrix minus `w`.
#[derive(Clone, Copy, Default, Debug)]
struct Sums {
    ww: f64,
    dd: f64,
    ed: f64,
    ee: f64,
    /// `e` in the directions of the input that the update reads.
    read: f64,
}

impl Sums {
    fn add(&mut self, o: Sums) {
        self.ww += o.ww;
        self.dd += o.dd;
        self.ed += o.ed;
        self.ee += o.ee;
        self.read += o.read;
    }

    /// How strong the update is in the file: 1 if it is whole.
    fn strength(&self) -> f64 {
        self.ed / self.dd
    }

    /// The size of the matrix that the others are parts of.
    fn size(&self) -> f64 {
        self.ww.max(self.dd)
    }

    /// The square of what is left of `e` without the update, where `e` has the square `ee`.
    fn rest(&self, ee: f64) -> f64 {
        (ee - self.ed * self.ed / self.dd).max(0.0)
    }
}

/// The files to compare.
struct Compare {
    gguf: Mutex<File>,
    weights: Mutex<SafeTensors<File>>,
    adapter: Mutex<SafeTensors<File>>,
}

/// An update in memory.
enum Loaded {
    Lora {
        a: Vec<f32>,
        b: Vec<f32>,
        /// The rows of `a` as directions of length 1 at right angles.
        reads: Vec<f32>,
        lengths: Option<Vec<f32>>,
    },
    Whole(TensorInfo),
}

impl Compare {
    /// The sums over the matrix `w`, which `place` has in the file with the head `h`, with the
    /// update `u`.
    fn compare(
        &self,
        w: &TensorInfo,
        u: Option<&Learned>,
        h: &Head,
        place: &Place,
    ) -> Result<Sums, String> {
        let t = &h.tensors[&place.gguf];
        let (rows, cols) = (w.shape[0], w.shape[1]);
        let own = t.shape.iter().rev().skip(1).product::<usize>();
        let rows = rows.min(own);
        let scale = u.map_or(0.0, |u| u.scale);
        let loaded = match u.map(|u| (&u.weight, &u.change)) {
            None => None,
            Some((_, Update::Whole(t))) if t.shape[1] != cols || t.shape[0] < rows => {
                return Err(format!(
                    "`{}` of the adapter is {:?} and that of the base model {:?}",
                    t.name, t.shape, w.shape
                ));
            }
            Some((_, Update::Whole(t))) => Some(Loaded::Whole(t.clone())),
            Some((name, Update::Lora { a, b, lengths })) => {
                if (b.shape[0], a.shape[1]) != (w.shape[0], cols) {
                    return Err(format!(
                        "the adapter's update of `{name}` is {:?} and the matrix is {:?}. Give the \
                         model that it was trained on with --base",
                        [b.shape[0], a.shape[1]],
                        w.shape
                    ));
                }
                let mut st = self.adapter.lock().unwrap();
                let a = st.read(a)?;
                Some(Loaded::Lora {
                    reads: directions(&a, cols),
                    a,
                    b: st.read(b)?,
                    lengths: lengths.as_ref().map(|l| st.read(l)).transpose()?,
                })
            }
        };
        let file_rows = place.change.rows.as_ref().map(|o| o.inverse().0);
        let undo_cols = place.change.cols.as_ref().map(Order::inverse);
        let step = (VALUES / cols).max(1);
        let sum = Mutex::new(Ok(Sums::default()));
        let part = |from: usize| -> Result<Sums, String> {
            let to = rows.min(from + step);
            let base = (self.weights.lock().unwrap()).read_range(w, from * cols..to * cols)?;
            let mut e = Vec::with_capacity(base.len());
            let bytes = t.kind.bytes(cols);
            let mut at = from;
            while at < to {
                // Rows that follow each other in the file are read at once.
                let there = |r: usize| file_rows.as_ref().map_or(r, |o| o[r]);
                let first = there(at);
                let n = (at..to).take_while(|&r| there(r) == first + r - at).count();
                let mut buf = vec![0; n * bytes];
                let start = t.start + t.kind.bytes(place.before + first * cols) as u64;
                let mut file = self.gguf.lock().unwrap();
                (file.seek(io::SeekFrom::Start(start)))
                    .and_then(|_| file.read_exact(&mut buf))
                    .map_err(|e| format!("`{}`: {}", place.gguf, io_message(&e)))?;
                drop(file);
                e.extend(t.kind.values(&buf));
                at += n;
            }
            if let Some(order) = &undo_cols {
                e = order.apply_cols(&e);
            }
            e.iter_mut().zip(&base).for_each(|(e, w)| *e -= w);
            let d = match &loaded {
                None => Vec::new(),
                Some(Loaded::Whole(t)) => {
                    let range = from * cols..to * cols;
                    let mut d = self.adapter.lock().unwrap().read_range(t, range)?;
                    d.iter_mut().zip(&base).for_each(|(d, w)| *d -= w);
                    d
                }
                Some(Loaded::Lora { a, b, lengths, .. }) => {
                    let mut d = vec![0.0; base.len()];
                    let rank = a.len() / cols;
                    crate::lora::merge(&mut d, a, &b[from * rank..to * rank], cols, scale);
                    if let Some(lengths) = lengths {
                        let rows = d.chunks_mut(cols).zip(base.chunks(cols));
                        for ((d, w), length) in rows.zip(&lengths[from..to]) {
                            let sum = d.iter().zip(w).map(|(d, w)| f64::from(d + w).powi(2));
                            let by = f64::from(*length) / sum.sum::<f64>().sqrt();
                            let by = if by.is_finite() { by as f32 } else { 1.0 };
                            d.iter_mut()
                                .zip(w)
                                .for_each(|(d, w)| *d = (*d + w) * by - w);
                        }
                    }
                    d
                }
            };
            let mut s = Sums {
                ww: dot(&base, &base),
                dd: dot(&d, &d),
                ed: dot(&e[..d.len()], &d),
                ee: dot(&e, &e),
                read: 0.0,
            };
            if let Some(Loaded::Lora { reads, .. }) = &loaded {
                let on = (e.chunks(cols)).flat_map(|e| reads.chunks(cols).map(move |q| dot(e, q)));
                s.read = on.map(|x| x * x).sum();
            }
            Ok(s)
        };
        in_parallel((0..rows).step_by(step), |from| {
            let one = part(from);
            let mut all = sum.lock().unwrap();
            match (&mut *all, one) {
                (Ok(all), Ok(one)) => all.add(one),
                (all @ Ok(_), Err(e)) => *all = Err(e),
                (Err(_), _) => {}
            }
        });
        sum.into_inner().unwrap()
    }
}

/// The sum of the products of `a` and `b`, in f32 for a few values at a time.
fn dot(a: &[f32], b: &[f32]) -> f64 {
    let parts = a.chunks(1024).zip(b.chunks(1024));
    parts
        .map(|(a, b)| {
            let mut sums = [0f32; 16];
            let (a, a_rest) = a.as_chunks::<16>();
            let (b, b_rest) = b.as_chunks::<16>();
            for (a, b) in a.iter().zip(b) {
                for i in 0..16 {
                    sums[i] += a[i] * b[i];
                }
            }
            let rest = a_rest.iter().zip(b_rest).map(|(a, b)| a * b);
            f64::from(sums.iter().sum::<f32>() + rest.sum::<f32>())
        })
        .sum()
}

/// Directions of length 1 at right angles to each other that span the rows of `a`.
fn directions(a: &[f32], cols: usize) -> Vec<f32> {
    let mut out: Vec<f32> = Vec::with_capacity(a.len());
    for row in a.chunks(cols) {
        let mut row = row.to_vec();
        let before = dot(&row, &row);
        // Twice, as the first time leaves some rounding.
        for q in out.chunks(cols).chain(out.chunks(cols)) {
            let on = dot(&row, q) as f32;
            row.iter_mut().zip(q).for_each(|(x, q)| *x -= on * q);
        }
        let left = dot(&row, &row);
        if left > before * 1e-8 {
            let by = left.sqrt().recip() as f32;
            out.extend(row.iter().map(|x| x * by));
        }
    }
    out
}

/// An update and what the file has of it.
struct Found {
    weight: String,
    /// The tensor of the file.
    place: String,
    kind: Stored,
    sums: Sums,
    values: usize,
}

impl Found {
    fn new(u: &Learned, h: &Head, place: &Place, sums: Sums, w: &TensorInfo) -> Found {
        Found {
            weight: u.weight.clone(),
            place: place.gguf.clone(),
            kind: h.tensors[&place.gguf].kind,
            sums,
            values: w.shape.iter().product(),
        }
    }

    /// How far off the strength can be from rounding alone.
    fn unsure(&self) -> f64 {
        let s = &self.sums;
        let one = (s.rest(s.ee) / s.dd / self.values as f64).sqrt();
        10.0 * one
    }

    /// Whether it is neither the base model's matrix nor the trained one.
    fn other(&self) -> bool {
        let rest = self.off();
        rest > rounding(self.kind) && rest > 3.0 * (self.sums.dd / self.sums.size()).sqrt()
    }

    /// The part of the matrix that neither the base model nor the update explains.
    fn off(&self) -> f64 {
        (self.sums.rest(self.sums.ee) / self.sums.size()).sqrt()
    }

    fn whole(&self) -> bool {
        (self.sums.strength() - 1.0).abs() <= NEAR_ONE + self.unsure()
    }

    fn gone(&self) -> bool {
        !self.whole() && self.sums.strength().abs() <= NEAR_ZERO + self.unsure()
    }
}

#[derive(Default)]
struct Report {
    found: Vec<Found>,
    /// What is wrong besides, each with what to do.
    faults: Vec<String>,
    /// The matrices that frugl does not find in the file.
    unread: Vec<String>,
    /// What could not be compared.
    notes: Vec<String>,
}

impl Report {
    /// Fails if the file was not made from `base`: more than half of its matrices are
    /// further from it than the update and the rounding take them.
    fn other_base(&self, base: &Path) -> Result<(), String> {
        let wrong: Vec<&Found> = self.found.iter().filter(|f| f.other()).collect();
        let Some(f) = wrong.first().filter(|_| 2 * wrong.len() > self.found.len()) else {
            return Ok(());
        };
        let rest = 100.0 * f.off();
        Err(format!(
            "the file was not made from the weights in {}: without the training `{}` is {rest:.0}% \
             off, more than its rounding explains. Give the model that it was made from with \
             --base. If this is the one, the adapter was merged into rounded weights, such as \
             those of a 4-bit model: merge it into the model in bf16",
            base.display(),
            f.place
        ))
    }

    /// Compares the chat templates by what they write.
    fn template(&mut self, h: &Head, adapter: &Path, base: &Path) -> Result<(), String> {
        let of = |dir: &Path| template_text(&dir.join("tokenizer.json"));
        let Some(ours) = of(adapter)?.map_or_else(|| of(base), |t| Ok(Some(t)))? else {
            return Ok(());
        };
        let theirs = h.meta.get("tokenizer.chat_template").and_then(Json::as_str);
        let Some(theirs) = theirs else {
            self.faults.push(
                "The file has no chat template, so llama.cpp guesses one. Put the adapter's \
                 tokenizer files next to the merged model and convert again"
                    .into(),
            );
            return Ok(());
        };
        // Some tools leave out the start token, which llama.cpp adds on its own.
        let bare = |t: &str| {
            let t: String = t.split_whitespace().collect();
            t.replace("{{bos_token}}", "").replace("{{-bos_token}}", "")
        };
        if bare(&ours) == bare(theirs) {
            return Ok(());
        }
        let known = (Told::known(&ours), Told::known(theirs));
        let (Ok(a), Ok(b)) = known else {
            let (a, b) = (markers(&ours), markers(theirs));
            if let (Some(first), Some(other), false) =
                (a.first(), b.first(), a.iter().any(|m| b.contains(m)))
            {
                self.faults.push(format!(
                    "The chat template is another one: the model learned with `<{first}>` and the \
                     file writes `<{other}>`. Put the adapter's tokenizer files next to the merged \
                     model and convert again"
                ));
                return Ok(());
            }
            self.notes.push(
                "the chat template of the file has another text than that of the adapter, and \
                 frugl does not know what it writes. Compare a prompt of both"
                    .into(),
            );
            return Ok(());
        };
        // `frugl export` writes what the model learned with into the file.
        if a == b || a.learned == crate::Usual::default() && *a == *b {
            return Ok(());
        }
        let hi = [Message::new(Role::User, "Hi")];
        let write = |t: &Told| -> Result<String, String> {
            let text: String = (t.render(&hi, &[], true)?.into_iter())
                .map(|p| p.0)
                .collect();
            Ok(quote(&text))
        };
        self.faults.push(format!(
            "The chat template is another one. For \"Hi\" the model learned to read\n    {}\n  \
             and the file writes\n    {}\n  Put the adapter's tokenizer files next to the merged \
             model and convert again",
            write(&a)?,
            write(&b)?
        ));
        Ok(())
    }

    fn say(mut self, updates: &[Learned]) -> Kept {
        let (other, found): (Vec<Found>, _) = self.found.into_iter().partition(Found::other);
        self.found = found;
        for f in &other {
            self.faults.push(format!(
                "`{}` is neither the matrix of the base model nor the trained one: it is {:.0}% \
                 off, more than its rounding ({}) explains. Convert the merged model again",
                f.place,
                100.0 * f.off(),
                f.kind.name()
            ));
        }
        // So few values with so much rounding that the update could be there or not.
        let hidden: Vec<&Found> = (self.found.iter())
            .filter(|f| f.unsure() > NEAR_ONE)
            .collect();
        if let Some(f) = hidden.first() {
            self.notes.push(format!(
                "{} matrices, such as `{}`, are rounded too much to see whether their update is \
                 there. A file in Q8_0 or bf16 shows it",
                hidden.len(),
                f.place
            ));
        }
        let all_hidden = !hidden.is_empty() && hidden.len() == self.found.len();
        let seen = self.found.len() - hidden.len();
        let n = self.found.len();
        // Each matrix counts by its size, not by that of its values.
        let sum = |f: &dyn Fn(&Sums) -> f64| {
            (self.found.iter())
                .map(|x| f(&x.sums) / x.sums.size())
                .sum::<f64>()
        };
        let learned = sum(&|s| s.dd);
        let strength = sum(&|s| s.ed) / learned;
        let buried = (self.found.iter())
            .filter(|f| f.sums.read > 0.0)
            .map(|f| [f.sums.rest(f.sums.read), f.sums.dd].map(|x| x / f.sums.size()))
            .fold([0.0; 2], |a, b| [a[0] + b[0], a[1] + b[1]]);
        let buried = match buried[1] > 0.0 {
            true => (buried[0] / buried[1]).sqrt(),
            false => 0.0,
        };
        let gone = self.found.iter().filter(|f| f.gone()).count();
        let broken: Vec<&Found> = self.found.iter().filter(|f| !f.whole()).collect();
        let mut faults = Vec::new();
        let mut lost = false;
        let scale = |weight: &str| updates.iter().find(|u| u.weight == weight).map(|u| u.scale);
        // A merge in bf16 takes a little more from some matrices than from others.
        let alike = |f: &&Found| {
            !f.gone() && (f.sums.strength() - strength).abs() <= 0.5 * strength.abs() + f.unsure()
        };
        if n > 0 && gone == n {
            lost = true;
            faults.push(format!(
                "None of the {n} matrices that the adapter changes has its update: the file holds \
                 the base model. Merge the adapter into the model, as merge_and_unload() of PEFT \
                 does, and convert the merged model"
            ));
        } else if broken.len() == n && n > 1 && broken.iter().all(alike) {
            let scale = scale(&self.found[0].weight).unwrap_or(1.0);
            let hint = match (strength * scale - 1.0).abs() < NEAR_ONE {
                true => format!(
                    " That is what a merge without the scale gives, which is {scale} here \
                     (lora_alpha and r in {PEFT_CONFIG})."
                ),
                false => String::new(),
            };
            faults.push(format!(
                "The training is in the file with {} its strength, in all {n} matrices.{hint} Merge \
                 again with the adapter's own {PEFT_CONFIG} next to it, with its lora_alpha and r, \
                 and convert again",
                times(strength)
            ));
        } else if !broken.is_empty() {
            let mut kinds: BTreeMap<&str, Vec<&Found>> = BTreeMap::new();
            for &f in &broken {
                kinds.entry(module(&f.weight)).or_default().push(f);
            }
            for (name, list) in kinds {
                let of = self
                    .found
                    .iter()
                    .filter(|f| module(&f.weight) == name)
                    .count();
                faults.push(which(name, &list, of));
            }
        }
        let moved = (sum(&|s| s.rest(s.ee)) / n.max(1) as f64).sqrt();
        if gone < n && (buried >= BURIED || moved >= BROKEN || all_hidden) {
            lost |= buried >= 2.0 * BURIED || moved >= BROKEN;
            let f = (self.found.iter())
                .max_by(|a, b| a.off().total_cmp(&b.off()))
                .expect("there is a matrix");
            faults.push(format!(
                "It is quantized too far: where the adapter reads its input, the rounding is \
                 {buried:.1} times as large as what it learned. It is largest in `{}` ({}), which \
                 it moves by {:.0}%. Take a file with more bits, such as Q8_0",
                f.place,
                f.kind.name(),
                100.0 * f.off()
            ));
        } else if gone < n && buried >= NOTICED {
            self.notes.push(format!(
                "where the adapter reads its input, the rounding is {buried:.1} times as large as \
                 what it learned, which can hide a part of it. Try a few prompts, or take a file \
                 with more bits, such as Q8_0"
            ));
        }
        faults.append(&mut self.faults);
        if !self.unread.is_empty() {
            let mut modules: Vec<&str> = self.unread.iter().map(|w| module(w)).collect();
            modules.sort_unstable();
            modules.dedup();
            self.notes.push(format!(
                "{} more matrices are not compared, as frugl does not know where the file has \
                 them: {}",
                self.unread.len(),
                modules.join(", ")
            ));
        }
        let whole = faults.is_empty();
        let mut text = match (whole, lost) {
            (true, _) => format!(
                "kept: all {seen} matrices that {} have its update, with {} its strength",
                match self.unread.is_empty() && seen == n {
                    true => "the adapter changes",
                    false => "could be compared",
                },
                times(strength)
            ),
            (false, true) => "lost".into(),
            (false, false) => "partly lost".into(),
        };
        for f in faults {
            text += &format!("\n- {f}");
        }
        for n in &self.notes {
            text += &format!("\nnote: {n}");
        }
        Kept { whole, text }
    }
}

/// The names of the tokens such as `<|im_start|>` in a chat template, without the brackets.
fn markers(template: &str) -> Vec<&str> {
    let parts = template.split('<').skip(1);
    let inner = parts.filter_map(|part| Some(part.split_once('>')?.0));
    let token = |c: char| c.is_alphanumeric() || matches!(c, '|' | '_' | '/');
    inner
        .filter(|name| !name.is_empty() && name.chars().all(token))
        .collect()
}

/// `x` as people say a strength.
fn times(x: f64) -> String {
    match x < 1.5 {
        true => format!("{:.0}% of", 100.0 * x),
        false => format!("{x:.1} times"),
    }
}

/// What is wrong with the modules `name`, of which there are `of`, in the layers of
/// `list`.
fn which(name: &str, list: &[&Found], of: usize) -> String {
    let place = &list[0].place;
    let layers: Vec<String> = (list.iter().filter_map(|f| layer(&f.weight)))
        .map(|l| l.to_string())
        .collect();
    let shown = match layers.len() {
        0 => String::new(),
        n if n == of => format!(" in all {n} layers"),
        n if n > 8 => format!(" in {n} of {of} layers ({}, ...)", layers[..8].join(", ")),
        n => format!(" in {n} of {of} layers ({})", layers.join(", ")),
    };
    let has = match list.iter().all(|f| f.gone()) {
        true => "is that of the base model, without the training".to_string(),
        false => {
            let s = list.iter().map(|f| f.sums.strength()).sum::<f64>() / list.len() as f64;
            format!("has the training with {} its strength", times(s))
        }
    };
    format!(
        "`{name}`{shown} {has}: see `{place}`. Merge again with a tool that knows `{name}`, such as \
         merge_and_unload() of PEFT, and convert again"
    )
}

#[cfg(test)]
mod tests {
    use super::super::tests::{LLAMA, hf_model, hf_tensors, model_dir};
    use super::*;
    use crate::safetensors::{Out, write};
    use std::path::PathBuf;

    type Tensors = Vec<(String, Vec<usize>, Vec<f32>)>;

    /// `n` values that look like noise, of about `size`.
    fn noise(n: usize, seed: f32, size: f32) -> Vec<f32> {
        (0..n)
            .map(|i| ((i as f32 * 12.9898 + seed).sin() * 43758.547).fract() * size)
            .collect()
    }

    fn save(path: &Path, tensors: &[Out]) {
        write(&mut File::create(path).unwrap(), &[], tensors).unwrap();
    }

    const D: usize = 256;
    /// Rank 2 and `lora_alpha` 4.
    const SCALE: f64 = 2.0;

    /// A Llama of one layer with an adapter for its queries, its values and `more`.
    struct Tiny {
        dir: PathBuf,
        adapter: PathBuf,
        base: Tensors,
        /// By the weight that each changes.
        updates: Vec<(String, Vec<f32>)>,
    }

    impl Tiny {
        fn new(name: &str, size: f32, more: &[&str]) -> Tiny {
            let config = LLAMA
                .replace("\"hidden_size\": 8", "\"hidden_size\": 256")
                .replace("\"intermediate_size\": 6", "\"intermediate_size\": 32");
            let dir = model_dir(name, &config);
            let mut base = hf_model([8, D, 32, D, D / 2, D / 2], false, true);
            for (i, t) in base.iter_mut().enumerate() {
                t.2 = noise(t.2.len(), i as f32, 0.1);
            }
            save(&dir.join("model.safetensors"), &hf_tensors(&base));
            let adapter = dir.join("adapter");
            std::fs::create_dir_all(&adapter).unwrap();
            let config = r#"{"peft_type": "LORA", "r": 2, "lora_alpha": 4, "bias": "none"}"#;
            std::fs::write(adapter.join(PEFT_CONFIG), config).unwrap();
            let layer = "model.layers.0.self_attn";
            let (q, v) = (format!("{layer}.q_proj"), format!("{layer}.v_proj"));
            let (mut saved, mut updates) = (Vec::new(), Vec::new());
            let modules = [q.as_str(), v.as_str()];
            for (i, m) in modules.iter().chain(more).enumerate() {
                let from = if *m == "lm_head" {
                    EMBED_WEIGHT
                } else {
                    &format!("{m}.weight")
                };
                let rows = base.iter().find(|t| t.0 == from).unwrap().1[0];
                let a = noise(2 * D, 50.0 + i as f32, 1.0);
                let b = noise(2 * rows, 70.0 + i as f32, size);
                let mut d = vec![0.0; rows * D];
                crate::lora::merge(&mut d, &a, &b, D, SCALE);
                updates.push((format!("{m}.weight"), d));
                saved.push((format!("{PEFT_PREFIX}{m}.lora_A.weight"), vec![2, D], a));
                saved.push((format!("{PEFT_PREFIX}{m}.lora_B.weight"), vec![rows, 2], b));
            }
            save(&adapter.join(PEFT_FILE), &hf_tensors(&saved));
            Tiny {
                dir,
                adapter,
                base,
                updates,
            }
        }

        /// The model with each update times what `by` gives for its weight.
        fn merged(&self, by: impl Fn(&str) -> f32) -> Tensors {
            let mut out = self.base.clone();
            for (name, d) in &self.updates {
                if let Some(t) = out.iter_mut().find(|t| t.0 == *name) {
                    let by = by(name);
                    t.2.iter_mut().zip(d).for_each(|(x, d)| *x += by * d);
                }
            }
            out
        }

        fn check(&self, tensors: &Tensors, weights: Weights) -> Result<Kept, String> {
            let path = self.dir.join("model.gguf");
            let tensors = hf_tensors(tensors);
            let small = Small {
                base: hf_tensors(&self.base),
                reads: Vec::new(),
            };
            write_gguf(
                &path,
                &self.dir,
                &tensors,
                weights,
                Some(&small),
                &crate::Usual::default(),
            )
            .unwrap();
            kept(&path, &self.adapter, &self.dir)
        }

        /// What the check finds wrong.
        fn fault(&self, tensors: &Tensors, weights: Weights) -> String {
            let found = self.check(tensors, weights).unwrap();
            assert!(!found.whole, "{}", found.text);
            found.text
        }
    }

    #[test]
    fn a_right_file_has_kept_the_training() {
        let t = Tiny::new("kept", 0.02, &[]);
        for weights in [Weights::F16, Weights::Bf16, Weights::Q8] {
            let found = t.check(&t.merged(|_| 1.0), weights).unwrap();
            let want = "kept: all 2 matrices that the adapter changes have its update, with 100% \
                        of its strength";
            assert_eq!(
                found,
                Kept {
                    whole: true,
                    text: want.into()
                }
            );
        }
    }

    #[test]
    fn finds_an_update_that_is_weak_or_missing() {
        let t = Tiny::new("weak", 0.02, &[]);
        let text = t.fault(&t.merged(|_| 0.5), Weights::Q8);
        assert!(
            text.starts_with("partly lost\n- The training is in the file with 50%"),
            "{text}"
        );
        assert!(
            text.contains("a merge without the scale gives, which is 2 here"),
            "{text}"
        );
        // Not all of them lose the same.
        let text = t.fault(
            &t.merged(|n| if n.contains("q_proj") { 0.35 } else { 0.5 }),
            Weights::Q8,
        );
        assert!(text.contains("a merge without the scale gives"), "{text}");
        let text = t.fault(&t.merged(|n| f32::from(!n.contains("q_proj"))), Weights::Q8);
        let want = "partly lost\n- `q_proj` in all 1 layers is that of the base model, without the \
                    training: see `blk.0.attn_q.weight`.";
        assert!(text.starts_with(want), "{text}");
        let text = t.fault(&t.base, Weights::F16);
        assert!(text.starts_with("lost\n- None of the 2 matrices"), "{text}");
    }

    #[test]
    fn finds_an_output_layer_that_is_tied() {
        let t = Tiny::new("tied", 0.02, &["lm_head"]);
        let text = t.fault(&t.merged(|_| 1.0), Weights::F16);
        assert!(
            text.starts_with("partly lost\n- The adapter trained the output layer"),
            "{text}"
        );
        assert!(text.contains("no `output.weight`"), "{text}");
        // The update of the head is in the embedding, which both use.
        let mut both = t.merged(|_| 1.0);
        let d = &t.updates[2].1;
        both[0].2.iter_mut().zip(d).for_each(|(x, d)| *x += 5.0 * d);
        let text = t.fault(&both, Weights::F16);
        assert!(
            text.contains("the two were tied when the adapter was merged"),
            "{text}"
        );
    }

    /// PEFT can save the embedding and the output layer that is tied to it as whole matrices.
    #[test]
    fn a_tied_output_layer_that_was_saved_is_no_fault() {
        let t = Tiny::new("saved", 0.02, &[]);
        let path = t.adapter.join(PEFT_FILE);
        let mut st = open(&path).unwrap();
        let mut saved: Tensors = (st.tensors.clone().iter())
            .map(|i| (i.name.clone(), i.shape.clone(), st.read(i).unwrap()))
            .collect();
        let lora = saved.len();
        for size in [0.0, 0.01] {
            let mut merged = t.merged(|_| 1.0);
            let change = noise(merged[0].2.len(), 3.0, size);
            merged[0]
                .2
                .iter_mut()
                .zip(change)
                .for_each(|(x, d)| *x += d);
            saved.truncate(lora);
            for name in [EMBED_WEIGHT, HEAD_WEIGHT] {
                let (_, shape, values) = merged[0].clone();
                saved.push((format!("{PEFT_PREFIX}{name}"), shape, values));
            }
            save(&path, &hf_tensors(&saved));
            let found = t.check(&merged, Weights::F16).unwrap();
            assert!(found.whole, "{}", found.text);
        }
        let text = t.fault(&t.merged(|_| 1.0), Weights::F16);
        assert!(text.contains("no `output.weight`"), "{text}");
    }

    /// The rounding of Q8_0 is far larger than an update this small.
    #[test]
    fn finds_rounding_that_hides_the_training() {
        let t = Tiny::new("far", 1e-5, &[]);
        let all = t.merged(|_| 1.0);
        let text = t.fault(&all, Weights::Q8);
        assert!(text.contains("It is quantized too far"), "{text}");
    }

    #[test]
    fn finds_another_chat_template() {
        let t = Tiny::new("template", 0.02, &[]);
        let chatml = "{% for message in messages %}{{'<|im_start|>' + message['role'] + '\\n' + \
                      message['content'] + '<|im_end|>' + '\\n'}}{% endfor %}{% if \
                      add_generation_prompt %}{{ '<|im_start|>assistant\\n' }}{% endif %}";
        std::fs::write(t.adapter.join("chat_template.jinja"), chatml).unwrap();
        // A template that frugl cannot run is only a note.
        let found = t.check(&t.merged(|_| 1.0), Weights::F16).unwrap();
        assert!(
            found.whole && found.text.contains("\nnote: the chat template"),
            "{found:?}"
        );
        // It is a fault if they share no token.
        let gemma = t.dir.join("tokenizer_config.json");
        let text = r#"{"chat_template": "{{ '<start_of_turn>user' + messages[0] }}"}"#;
        std::fs::write(gemma, text).unwrap();
        let text = t.fault(&t.merged(|_| 1.0), Weights::F16);
        assert!(
            text.contains("learned with `<|im_start|>` and the file writes `<start_of_turn>`"),
            "{text}"
        );
        std::fs::write(t.dir.join("chat_template.jinja"), chatml).unwrap();
        let found = t.check(&t.merged(|_| 1.0), Weights::F16).unwrap();
        assert!(found.whole && !found.text.contains("note"), "{found:?}");
    }

    /// Replaces `from` by `to` in the file of the last check, which both have the same length.
    fn edit(t: &Tiny, from: &str, to: &str) {
        let path = t.dir.join("model.gguf");
        let mut bytes = std::fs::read(&path).unwrap();
        assert_eq!(from.len(), to.len());
        let mut at = 0;
        while let Some(i) = bytes[at..]
            .windows(from.len())
            .position(|w| w == from.as_bytes())
        {
            at += i;
            bytes[at..at + to.len()].copy_from_slice(to.as_bytes());
            at += to.len();
        }
        assert!(at > 0, "no {from}");
        std::fs::write(&path, bytes).unwrap();
    }

    #[test]
    fn finds_a_tensor_that_is_missing_or_no_number() {
        let t = Tiny::new("missing", 0.02, &[]);
        let right = t.merged(|_| 1.0);
        assert!(t.check(&right, Weights::F16).unwrap().whole);
        edit(&t, "blk.0.attn_q.weight", "blk.0.attn_x.weight");
        let found = kept(&t.dir.join("model.gguf"), &t.adapter, &t.dir).unwrap();
        let want = "partly lost\n- The file has no `blk.0.attn_q.weight`";
        assert!(found.text.starts_with(want), "{}", found.text);
        // One that the adapter did not train.
        t.check(&right, Weights::F16).unwrap();
        edit(&t, "blk.0.ffn_down.weight", "blk.0.ffn_dxxx.weight");
        let found = kept(&t.dir.join("model.gguf"), &t.adapter, &t.dir).unwrap();
        let want = "partly lost\n- The file has no `blk.0.ffn_down.weight`, which the model needs";
        assert!(found.text.starts_with(want), "{}", found.text);
        for at in [0, 2] {
            let mut odd = right.clone();
            odd[at].2[7] = f32::NAN;
            let text = t.fault(&odd, Weights::F32);
            assert!(text.contains("has a value that is no number"), "{text}");
        }
        let mut odd = right;
        odd[2].2 = noise(odd[2].2.len(), 9.0, 0.1);
        let text = t.fault(&odd, Weights::F16);
        let want = "`blk.0.attn_q.weight` is neither the matrix of the base model nor the trained";
        assert!(text.contains(want), "{text}");
    }

    /// llama.cpp reorders the rows of the queries of some models, and frugl does not know
    /// which of those that it does not write.
    #[test]
    fn finds_the_order_of_the_rows_of_other_models() {
        let t = Tiny::new("order", 0.02, &[]);
        assert!(t.check(&t.merged(|_| 1.0), Weights::F16).unwrap().whole);
        std::fs::write(t.dir.join("config.json"), LLAMA.replace("Llama", "Other")).unwrap();
        for kind in ["llama", "other"] {
            edit(&t, "llama", kind);
            let found = kept(&t.dir.join("model.gguf"), &t.adapter, &t.dir).unwrap();
            assert!(found.whole, "{}", found.text);
            let noted = found.text.contains("so a wrong order is not found");
            assert_eq!(noted, kind == "other", "{}", found.text);
        }
    }

    #[test]
    fn a_wrong_number_of_heads_gives_no_order() {
        assert_eq!(turned(8, 2).unwrap().0, [0, 2, 1, 3, 4, 6, 5, 7]);
        for heads in [0, 3, 8, 16, usize::MAX / 2 + 2, usize::MAX] {
            assert!(turned(8, heads).is_none(), "{heads}");
        }
        assert!(turned(0, 2).is_none());
    }

    /// The config of the base model gives its queries more rows than its weights have.
    #[test]
    fn a_config_of_other_sizes_is_no_crash() {
        let t = Tiny::new("sizes", 0.02, &[]);
        assert!(t.check(&t.merged(|_| 1.0), Weights::F16).unwrap().whole);
        let path = t.dir.join("config.json");
        let config = std::fs::read_to_string(&path).unwrap();
        let half = config.replace("\"hidden_size\": 256", "\"hidden_size\": 128");
        assert_ne!(config, half);
        std::fs::write(&path, half).unwrap();
        let found = kept(&t.dir.join("model.gguf"), &t.adapter, &t.dir).unwrap();
        assert!(!found.whole, "{}", found.text);
        assert!(
            found.text.contains("no `blk.0.attn_q.weight` of the size"),
            "{}",
            found.text
        );
    }

    #[test]
    fn says_what_does_not_belong_together() {
        let t = Tiny::new("other", 0.02, &[]);
        let mut other = t.merged(|_| 1.0);
        other
            .iter_mut()
            .filter(|t| t.1.len() == 2)
            .for_each(|t| t.2 = noise(t.2.len(), 9.0, 0.1));
        let e = t.check(&other, Weights::F16).unwrap_err();
        assert!(
            e.starts_with("the file was not made from the weights in"),
            "{e}"
        );
        assert!(e.contains("--base"), "{e}");
        let config = |text: &str| std::fs::write(t.adapter.join(PEFT_CONFIG), text).unwrap();
        let right = t.merged(|_| 1.0);
        config(r#"{"peft_type": "IA3"}"#);
        let e = t.check(&right, Weights::F16).unwrap_err();
        assert!(e.contains("of the kind \"IA3\""), "{e}");
        config(r#"{"peft_type": "LORA", "r": 2}"#);
        let e = t.check(&right, Weights::F16).unwrap_err();
        assert!(e.contains("it needs \"lora_alpha\""), "{e}");
        config(r#"{"r": 2, "lora_alpha": 4, "init_lora_weights": "pissa_niter_16"}"#);
        let e = t.check(&right, Weights::F16).unwrap_err();
        assert!(e.contains("changed the base model too"), "{e}");
        config(r#"{"r": 2, "lora_alpha": 4, "alpha_pattern": {"(q|v)_proj": 8}}"#);
        let e = t.check(&right, Weights::F16).unwrap_err();
        assert!(
            e.contains("Write the names of the modules in its place"),
            "{e}"
        );
        config(
            r#"{"r": 2, "lora_alpha": 1, "alpha_pattern": {"q_proj": 4, "^v_proj": 9, "self_attn\\.v_proj": 4}}"#,
        );
        let found = t.check(&right, Weights::F16).unwrap();
        assert!(found.whole, "{}", found.text);
    }
}
