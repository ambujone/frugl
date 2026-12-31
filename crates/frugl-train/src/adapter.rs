//! LoRA adapters that other tools trained: a folder with
//! `adapter_model.safetensors` and `adapter_config.json`, as PEFT and Unsloth
//! save it.
//!
//! [`Adapter::find`] reads what `frugl new` needs to write the program of the
//! model with the adapter: the base model, the rank, the scale and the linear
//! layers. It refuses an adapter that the program would not compute exactly.
//! [`Trainer::open_adapter`] then reads the params. A layer that the adapter
//! leaves out gets an update of zeros. That adds nothing, and since the
//! gradients of `a` and `b` are zero where both are zero, it stays so in
//! training.

use crate::checkpoint::{Params, Saved};
use crate::hf::{GATE, HEAD, text_name};
use crate::json::Json;
use crate::learned::{PEFT_CONFIG, PEFT_FILE, PEFT_PREFIX, SCALE_KEY, places};
use crate::lora::{Update, updates};
use crate::names::{INDEX, TOKENIZER, WEIGHTS, model_file, name_of};
use crate::safetensors::{SafeTensors, TensorInfo};
use crate::{Lora, Trainer, io_message};
use frugl_ir::ParamInfo;
use std::fs::File;
use std::path::{Path, PathBuf};

/// The modules that frugl adapts, by the last part of their name, with the
/// name that [`Lora`] has for each. Those of Qwen 3.5's linear attention and
/// of a Mamba-2 go with the attention of the other layers, ZAYA makes its
/// values in two modules and some tools call the LM head `unembed_tokens`.
const MODULES: [(&str, &str); 15] = [
    ("q_proj", "q"),
    ("k_proj", "k"),
    ("v_proj", "v"),
    ("v_proj_current", "v"),
    ("v_proj_delayed", "v"),
    ("in_proj_qkv", "q"),
    ("in_proj", "q"),
    ("o_proj", "o"),
    ("out_proj", "o"),
    ("gate_proj", "gate"),
    ("up_proj", "up"),
    ("down_proj", "down"),
    ("in_proj_z", GATE),
    ("lm_head", HEAD),
    ("unembed_tokens", HEAD),
];

/// The keys of `adapter_config.json` that [`read`] uses, that the tensors
/// show or that do not change what the adapter computes. `qalora_group_size`
/// counts only with `use_qalora`, which is refused. Another key that is
/// set asks for something that frugl does not do.
const KNOWN: [&str; 16] = [
    "r",
    "lora_alpha",
    "use_rslora",
    "base_model_name_or_path",
    "target_modules",
    "exclude_modules",
    "layers_to_transform",
    "layers_pattern",
    "lora_dropout",
    "task_type",
    "inference_mode",
    "auto_mapping",
    "peft_version",
    "megatron_core",
    "ensure_weight_tying",
    "qalora_group_size",
];

/// What to do with an adapter of the model `base` that frugl does not run.
fn merge(base: Option<&str>) -> String {
    let with = "with the tool that trained it, such as PEFT's merge_and_unload(), and give frugl \
                the folder of the merged model";
    // The name comes from the adapter, so only a plain one goes in a command.
    let plain = |b: &str| {
        !b.starts_with('-') && (b.chars()).all(|c| c.is_ascii_alphanumeric() || "/._-".contains(c))
    };
    match base {
        Some(b) if plain(b) => {
            format!("Merge it into {b:?} {with}. `frugl fit {b}` says if frugl runs that model")
        }
        Some(b) => format!("Merge it into {b:?} {with}"),
        None => format!("Merge it into its model {with}"),
    }
}

/// How to get the program of an adapter.
const NEW: &str = "`frugl new DIR -o FILE.frugl` writes one for the folder DIR of the adapter";

/// An adapter in a folder, for `frugl chat`, `serve` and `new`.
#[derive(Debug)]
pub struct Adapter {
    /// Its params.
    pub file: PathBuf,
    /// The base model, an id or a folder.
    pub base: String,
    /// Its rank, its scale as an alpha over the rank and its linear layers.
    pub lora: Lora,
    /// The folder's own tokenizer, if it has one.
    pub tokenizer: Option<PathBuf>,
}

impl Adapter {
    /// The adapter in the folder `dir`. `None` if it is no folder of an
    /// adapter. Fails if it has the weights of a whole model too, since
    /// other tools run those with the adapter.
    pub fn find(dir: &Path) -> Result<Option<Adapter>, String> {
        let has = |f: &str| dir.join(f).is_file();
        if !has(PEFT_CONFIG) {
            return Ok(None);
        }
        let file = dir.join(PEFT_FILE);
        let whole = [WEIGHTS, INDEX].map(|f| name_of(has, f));
        if let Some(whole) = whole.into_iter().find(|f| has(f)) {
            if !file.is_file() {
                return Ok(None);
            }
            return Err(format!(
                "{} has a whole model in {whole} and an adapter in {PEFT_FILE}. To run the \
                 adapter move it and {PEFT_CONFIG} to a folder of their own. To run the model \
                 alone move {PEFT_FILE} away",
                dir.display()
            ));
        }
        if !file.is_file() {
            let pickle = "adapter_model.bin";
            return Err(match has(pickle) {
                true => format!(
                    "{}: this is a pickle, which can run any code when it is read, so frugl does \
                     not open it. Save the adapter again with \
                     save_pretrained(DIR, safe_serialization=True)",
                    dir.join(pickle).display()
                ),
                false => format!("{} has no {PEFT_FILE}", dir.display()),
            });
        }
        let st = SafeTensors::open(&file).map_err(|e| format!("{}: {e}", file.display()))?;
        let Found { lora, base, .. } = read(&file, &st)?;
        let config = dir.join(PEFT_CONFIG);
        let write = |e: String, id: &str| {
            format!(
                "{}: {e}. Write the model that the adapter was trained on, such as \
                 \"base_model_name_or_path\": \"{id}\"",
                config.display()
            )
        };
        let base = base.ok_or_else(|| write("it names no base model".into(), "Qwen/Qwen3-8B"))?;
        // Unsloth trains on copies that bitsandbytes stored in 4 bits.
        if let Some(id) = base.strip_suffix("-bnb-4bit") {
            let id = id.strip_suffix("-unsloth").unwrap_or(id);
            let e = format!("the weights of {base:?} are in a 4-bit format that frugl cannot read");
            return Err(write(e, id));
        }
        let tokenizer = Some(model_file(dir, TOKENIZER)).filter(|t| t.is_file());
        Ok(Some(Adapter {
            file,
            base,
            lora,
            tokenizer,
        }))
    }
}

/// The base model that the config of the adapter in the folder `dir` names. Unsloth trains
/// on copies in 4 bits and merges into the model that they were made from, so this names that
/// one.
pub fn adapter_base(dir: &Path) -> Option<String> {
    let base = saved_base(&dir.join(PEFT_FILE))?;
    let whole = base.strip_suffix("-bnb-4bit");
    Some(whole.map_or(base.clone(), |b| {
        b.strip_suffix("-unsloth").unwrap_or(b).to_string()
    }))
}

/// Whether the safetensors file `path` holds LoRA params as PEFT names them,
/// which a training run can start from.
pub fn is_adapter(path: &Path) -> bool {
    let kind = path.extension().is_some_and(|e| e == "safetensors");
    kind && SafeTensors::open(path).is_ok_and(|st| is_peft(&st))
}

/// The config of the adapter in the file `path`, if the name of the file tells
/// it. A run that puts `adapter_model` aside as `adapter_model-2` gives it its
/// own in `adapter_config-2.json`.
fn saved_config(path: &Path) -> Option<PathBuf> {
    let name = path.file_stem()?.to_string_lossy();
    let number = name.strip_prefix("adapter_model")?;
    Some(path.with_file_name(format!("adapter_config{number}.json")))
}

/// The base model that the config of the adapter in the file `path` names.
pub(crate) fn saved_base(path: &Path) -> Option<String> {
    let j = Json::parse(&std::fs::read(saved_config(path)?).ok()?).ok()?;
    let base = j.get("base_model_name_or_path")?.as_str()?;
    (!base.is_empty()).then(|| base.to_string())
}

pub(crate) fn is_peft(st: &SafeTensors<File>) -> bool {
    (st.tensors.iter()).any(|t| t.name.starts_with(PEFT_PREFIX) && t.name.contains(".lora_"))
}

/// What [`read`] finds.
struct Found {
    lora: Lora,
    /// The base model, if the config names one.
    base: Option<String>,
    /// The modules that the config adapts in every layer. `None` if it does
    /// not say which layers it adapts, as with a pattern.
    every: Option<Vec<String>>,
}

/// Reads the adapter `st` in `file` and the config next to it. Fails if frugl
/// does not compute what PEFT does.
fn read(file: &Path, st: &SafeTensors<File>) -> Result<Found, String> {
    let path = saved_config(file).unwrap_or_else(|| file.with_file_name(PEFT_CONFIG));
    let at = |e: String| format!("{}: {e}", path.display());
    let bytes = std::fs::read(&path).map_err(|e| at(io_message(&e)))?;
    let j = Json::parse(&bytes).map_err(at)?;
    let Json::Obj(members) = &j else {
        return Err(at("it is not a JSON object".into()));
    };
    let base = j.get("base_model_name_or_path").and_then(Json::as_str);
    let base = base.filter(|b| !b.is_empty());
    let set = |(key, v): &&(String, Json)| match (&key[..], v) {
        // These start the adapter from other random values. The rest, such as
        // pissa, change the weights of the base model too.
        ("init_lora_weights", Json::Str(s)) => !["gaussian", "eva", "orthogonal"].contains(&&s[..]),
        ("init_lora_weights", _) => false,
        ("peft_type", Json::Str(s)) => s != "LORA",
        ("bias", Json::Str(s)) => s != "none",
        ("revision", Json::Str(s)) => s != "main",
        (key, _) if KNOWN.contains(&key) => false,
        (_, Json::Null | Json::Bool(false)) => false,
        (_, Json::Num(_)) => v.as_f64() != Some(0.0),
        (_, Json::Str(s)) => !s.is_empty(),
        (_, Json::Arr(v)) => !v.is_empty(),
        (_, Json::Obj(v)) => !v.is_empty(),
        (_, Json::Bool(true)) => true,
    };
    if let Some((key, v)) = members.iter().find(set) {
        let v = v.tojson();
        return Err(at(format!(
            "frugl does not run an adapter with {key:?}: {v}. {}",
            merge(base)
        )));
    }
    let (rank, alpha) = rank_and_alpha(&j).map_err(at)?;

    let at = |e: String| format!("{}: {e}", file.display());
    let (mut found, mut others) = (Vec::new(), Vec::new());
    for t in &st.tensors {
        let name = t.name.strip_prefix(PEFT_PREFIX).unwrap_or(&t.name);
        if copy_of_head(name) {
            continue;
        }
        let part = [("A", "B", 0), ("B", "A", 1)].into_iter().find_map(|p| {
            let module = name.strip_suffix(&format!(".lora_{}.weight", p.0))?;
            Some((module, p.1, p.2))
        });
        let target = part.and_then(|(module, ..)| {
            let last = module.rsplit('.').next()?;
            // The experts of a mixture stay frozen.
            let module = MODULES.iter().find(|m| m.0 == last);
            module.filter(|_| !name.contains(".experts."))
        });
        let (Some((module, other, axis)), Some(target)) = (part, target) else {
            // Each kind of layer once, without its number.
            let end = [".lora_", ".base_layer"]
                .iter()
                .filter_map(|p| name.find(p));
            let layer = &name[..end.min().unwrap_or(name.len())];
            let words = layer.split('.').filter(|w| w.parse::<usize>().is_err());
            let words: Vec<&str> = words.collect();
            let layer = words[words.len().saturating_sub(2)..].join(".");
            if !others.contains(&layer) {
                others.push(layer);
            }
            continue;
        };
        if t.shape.len() != 2 || t.shape[axis] != rank {
            return Err(at(format!(
                "`{}` is {:?}, which is not of the rank {rank} that {PEFT_CONFIG} gives",
                t.name, t.shape
            )));
        }
        let prefix = &t.name[..t.name.len() - name.len()];
        let other = format!("{prefix}{module}.lora_{other}.weight");
        if st.get(&other).is_none() {
            return Err(at(format!("it has `{}` and no `{other}`", t.name)));
        }
        if prefix.is_empty() {
            return Err(at(format!(
                "`{}` needs `{PEFT_PREFIX}` before it, as PEFT names the params of an adapter",
                t.name
            )));
        }
        found.push(target.1);
    }
    if !others.is_empty() {
        return Err(at(format!(
            "frugl does not run what this adapter trained in {}. It runs LoRA on q_proj, k_proj, \
             v_proj, o_proj, gate_proj, up_proj, down_proj, in_proj_z and lm_head. {}",
            others.join(", ").escape_debug(),
            merge(base)
        )));
    }
    if found.is_empty() {
        return Err(at("it has no LoRA params".into()));
    }
    let mut lora = Lora::new(rank, Vec::new());
    lora.alpha = alpha;
    for (_, target) in MODULES {
        if found.contains(&target) && !lora.targets.contains(&target) {
            lora.targets.push(target);
        }
    }
    let none = |key: &str| match j.get(key) {
        None | Some(Json::Null) => true,
        Some(Json::Arr(v)) => v.is_empty(),
        Some(Json::Str(s)) => s.is_empty(),
        _ => false,
    };
    let every = match j.get("target_modules") {
        Some(Json::Arr(v)) if none("layers_to_transform") && none("exclude_modules") => Some(
            v.iter()
                .filter_map(Json::as_str)
                .map(String::from)
                .collect(),
        ),
        Some(Json::Arr(_)) => Some(Vec::new()),
        _ => None,
    };
    Ok(Found {
        lora,
        base: base.map(String::from),
        every,
    })
}

/// The rank in the config `j` of an adapter and the alpha that divided by the
/// rank gives the scale.
fn rank_and_alpha(j: &Json) -> Result<(usize, f64), String> {
    let rank = (j.get("r").and_then(Json::as_u64)).filter(|&r| r > 0);
    let rank = rank.ok_or("it needs \"r\", the rank of the adapter")? as usize;
    // The graph has the scale in f32.
    let alpha =
        (j.get("lora_alpha").and_then(Json::as_f64)).filter(|&a| a > 0.0 && (a as f32).is_finite());
    let mut alpha = alpha.ok_or("it needs a \"lora_alpha\" above 0 that fits in f32")?;
    match j.get("use_rslora") {
        None | Some(Json::Bool(false)) => {}
        // rsLoRA scales by alpha / sqrt(r).
        Some(Json::Bool(true)) => alpha *= (rank as f64).sqrt(),
        Some(_) => return Err("\"use_rslora\" is not true or false".into()),
    }
    Ok((rank, alpha))
}

/// Fails if one of `updates` has another scale than `alpha / rank`.
fn check_scale(updates: &[Update], rank: usize, alpha: f64) -> Result<(), String> {
    // The graph has the scale in f32.
    let same = |u: &Update| (u.scale * rank as f64 / alpha - 1.0).abs() < 1e-6;
    match updates.iter().all(same) {
        true => Ok(()),
        false => Err(format!(
            "the program scales LoRA by another number than the adapter. Write \
             `const RANK = {rank};  const ALPHA = {alpha:?};`"
        )),
    }
}

/// Whether `name` is the frozen head that PEFT saves next to its LoRA.
fn copy_of_head(name: &str) -> bool {
    name == "lm_head.base_layer.weight"
}

/// The tensors of an adapter, as [`Trainer::match_adapter`] finds them.
struct Matched {
    /// Its tensors for each LoRA param of the program, by the param's index.
    /// `None` stands for a layer that the adapter leaves out.
    held: Vec<(usize, Vec<Option<TensorInfo>>)>,
    /// The copies of the head that PEFT saves next to its LoRA.
    heads: Vec<TensorInfo>,
    base: Option<String>,
    /// The linear layers that it leaves out if its config does not say which
    /// ones it adapts.
    left_out: usize,
}

impl Trainer {
    /// Fails if the adapter in the file `path` is for another program or
    /// model than this one. It needs no weights of the model.
    pub fn check_adapter(&self, path: &Path) -> Result<(), String> {
        let st = SafeTensors::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
        self.match_adapter(&st, path).map(drop)
    }

    /// The scales of the program's LoRA updates for the metadata of a file:
    /// one number if all agree and otherwise that of each update in order.
    /// `None` if it has no LoRA.
    pub(crate) fn lora_scales(&self) -> Option<String> {
        let updates = updates(&self.fwd).ok()?;
        let first = updates.first()?.scale;
        let scales: Vec<String> = match updates.iter().all(|u| u.scale == first) {
            true => vec![first.to_string()],
            false => updates.iter().map(|u| u.scale.to_string()).collect(),
        };
        Some(scales.join(" "))
    }

    /// Fails if the program scales LoRA by another number than the run that
    /// saved `st`, frugl's file at `path`.
    pub(crate) fn check_saved_scale(
        &self,
        st: &SafeTensors<File>,
        path: &Path,
    ) -> Result<(), String> {
        let at = |e: String| Err(format!("{}: {e}", path.display()));
        let updates = updates(&self.fwd).unwrap_or_default();
        let Some(saved) = st.meta(SCALE_KEY) else {
            let own = |u: &Update| st.get(&self.fwd.params[u.a.param].name).is_some();
            return match is_peft(st) || updates.iter().any(own) {
                false => Ok(()),
                true => at(format!(
                    "frugl 0.5.13 or older saved this LoRA without its scale (`{SCALE_KEY}` in \
                     the metadata), so this frugl does not load it. Train it again, or write the \
                     whole model with frugl 0.5.14, which `pip install frugl==0.5.14` gives you: \
                     `frugl export PROGRAM --load {} -o whole.safetensors`. This frugl loads \
                     that file with `--load whole.safetensors`",
                    path.display()
                )),
            };
        };
        let Ok(saved) = saved
            .split(' ')
            .map(str::parse)
            .collect::<Result<Vec<f64>, _>>()
        else {
            return at(format!(
                "`{SCALE_KEY}` in its metadata is not a list of numbers"
            ));
        };
        if saved.len() != 1 && saved.len() != updates.len() {
            return at("the run that saved it had LoRA on other layers than the program".into());
        }
        // The last bit depends on how the program writes the scale.
        let mut both = updates.iter().map(|u| u.scale).zip(saved.iter().cycle());
        match both.find(|(own, saved)| (own / *saved - 1.0).abs() > 1e-6) {
            None => Ok(()),
            Some((own, saved)) => at(format!(
                "the run that saved it scaled LoRA by {saved} and the program scales it by \
                 {own}. Write the ALPHA / RANK of that run"
            )),
        }
    }

    fn match_adapter(&self, st: &SafeTensors<File>, path: &Path) -> Result<Matched, String> {
        let at = |e: String| format!("{}: {e}", path.display());
        let Found { lora, base, every } = read(path, st)?;
        let updates = updates(&self.fwd).map_err(|_| {
            at(format!(
                "this is a LoRA adapter, but the program has no LoRA. {NEW}"
            ))
        })?;
        check_scale(&updates, lora.rank, lora.alpha).map_err(at)?;
        // By the names that the program has for them. transformers names a
        // Nemotron `model.` in memory and `backbone.` in its files.
        let backbone = (self.tensors.iter()).any(|(_, from)| from.starts_with("backbone."));
        let mut left: Vec<(String, &TensorInfo)> = (st.tensors.iter())
            .map(|t| {
                let module = t.name.strip_prefix(PEFT_PREFIX).unwrap_or(&t.name);
                let module = match text_name(module).filter(|_| !self.names_multimodal()) {
                    Some(text) => text,
                    None => module.replace("model.unembed_tokens.", "lm_head."),
                };
                let module = match module.strip_prefix("model.").filter(|_| backbone) {
                    Some(rest) => format!("backbone.{rest}"),
                    None => module,
                };
                (format!("{PEFT_PREFIX}{module}"), t)
            })
            .collect();
        if let Some(name) = self.missing(every.as_deref().unwrap_or_default(), &left) {
            return Err(at(format!(
                "it has no `{name}`, though {PEFT_CONFIG} adapts that layer. A part of the \
                 adapter is missing, so get the file again"
            )));
        }
        let (mut held, mut left_out) = (Vec::new(), 0);
        for (p, (names, shape)) in self.learned_tensors(false).into_iter().enumerate() {
            if !names[0].starts_with(PEFT_PREFIX) {
                continue;
            }
            let mut tensors = Vec::with_capacity(names.len());
            for name in names {
                let t = left.iter().position(|t| t.0 == name);
                let t = t.map(|i| left.swap_remove(i).1.clone());
                if let Some(t) = t.as_ref().filter(|t| t.shape != shape) {
                    return Err(at(format!(
                        "`{}` is {:?} and the program needs {shape:?}. The adapter is for another \
                         model",
                        t.name, t.shape
                    )));
                }
                left_out += t.is_none() as usize;
                tensors.push(t);
            }
            held.push((p, tensors));
        }
        let of_head =
            |t: &&(String, &TensorInfo)| (t.0.strip_prefix(PEFT_PREFIX)).is_some_and(copy_of_head);
        if let Some(t) = left.iter().find(|t| !of_head(t)) {
            return Err(at(format!(
                "the program has no LoRA for `{}`. The adapter is for another model, or {NEW}",
                t.1.name
            )));
        }
        let heads = left.into_iter().map(|t| t.1.clone()).collect();
        // Each layer has two tensors.
        let left_out = left_out / 2;
        Ok(Matched {
            held,
            heads,
            base,
            left_out,
        })
    }

    /// The first tensor that an adapter of all the model's `modules` needs and
    /// that `held` lacks. The experts of a mixture may be no modules of PEFT.
    fn missing(&self, modules: &[String], held: &[(String, &TensorInfo)]) -> Option<String> {
        let of_model = |p: &&ParamInfo| self.tensors.iter().any(|t| t.0 == p.name);
        let names = (self.fwd.params.iter().filter(of_model)).flat_map(|p| self.file_tensors(p).0);
        names
            .filter(|name| !name.contains(".experts."))
            .filter_map(|name| {
                let module = name.strip_suffix(".weight")?;
                let of = |m: &String| module == m || module.ends_with(&format!(".{m}"));
                (modules.iter().any(of)).then(|| format!("{PEFT_PREFIX}{module}.lora_A.weight"))
            })
            .find(|name| !held.iter().any(|t| t.0 == *name))
    }

    /// The params of the adapter `st` in the file `path`, whose config is
    /// next to it, and those of the model that the program starts from.
    pub(crate) fn open_adapter(
        &self,
        mut st: SafeTensors<File>,
        path: &Path,
    ) -> Result<Params, String> {
        let at = |e: String| format!("{}: {e}", path.display());
        let adapter = self.match_adapter(&st, path)?;
        if adapter.left_out > 0 {
            eprintln!(
                "note: {} adapts no more than its tensors show, so {} linear layers stay as they \
                 are in the model",
                path.display(),
                adapter.left_out
            );
        }
        let base = self.base_file(path, "this file has only the params of an adapter")?;
        let mut params = self.open_from(base)?;
        let mut held = Vec::with_capacity(adapter.held.len());
        for (p, tensors) in adapter.held {
            let p = &self.fwd.params[p];
            let size = p.ty.elems() / tensors.len();
            let mut data = Vec::with_capacity(p.ty.elems());
            for t in tensors {
                match t {
                    Some(t) => data.extend(st.read(&t).map_err(at)?),
                    None => data.resize(data.len() + size, 0.0),
                }
            }
            held.push(Saved {
                name: p.name.clone(),
                shape: p.ty.shape.clone(),
                data: data.into(),
            });
        }
        for t in adapter.heads {
            let mut copy = Vec::new();
            for r in places(t.shape.iter().product()) {
                copy.extend(st.read_range(&t, r).map_err(at)?);
            }
            if params.values_at_places(HEAD, 1)? != Some(copy) {
                return Err(at(format!(
                    "`{}` is not the head of {}",
                    t.name,
                    base.display()
                )));
            }
        }
        params.retain(|name| held.iter().all(|s| s.name != name));
        params.append(held.into());
        params.base_model = adapter.base;
        Ok(params)
    }
}
