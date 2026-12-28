//! The other way: a Qwen 3.5 in a GGUF file as the files of Hugging Face that
//! frugl trains from. [`wants`] says for each tensor what it is made of, and
//! each change is taken back.

use super::*;
use crate::json::quote;
use crate::safetensors::write_as;
use std::cell::RefCell;
use std::fs::File;
use std::io::{BufReader, Read};

/// The files that [`import_gguf`] writes.
const FILES: [&str; 4] = [
    "model.safetensors",
    "config.json",
    "tokenizer.json",
    "tokenizer_config.json",
];

/// Writes the model in the GGUF file `path` to the folder `dir`, as a
/// `model.safetensors`, a `config.json`, a `tokenizer.json` and a
/// `tokenizer_config.json` with its chat template. The weights are bf16 if
/// that holds them, and f32 otherwise. Fails if one of the files is
/// there or one that would say otherwise. The layers of the file that only guess
/// further tokens are left out, as they are for a model of Hugging Face.
pub fn import_gguf(path: &Path, dir: &Path) -> Result<(), String> {
    let others = ["chat_template.jinja", "generation_config.json"];
    if let Some(f) = (FILES.iter().chain(&others)).find(|f| dir.join(f).exists()) {
        return Err(format!(
            "{} is there already. Give -o a new folder, such as my-model/chat.frugl",
            dir.join(f).display()
        ));
    }
    let err = |e: String| format!("{}: {e}", path.display());
    let io = |e: io::Error| err(io_message(&e));
    let (head, file) = Head::open(path)?;
    let (config, model) = config(&head).map_err(err)?;
    let tokenizer = tokenizer(&head).map_err(err)?;
    let tokenizer_config = tokenizer_config(&head).map_err(err)?;
    let found = found(&head, &model).map_err(err)?;
    let ternary = found.iter().any(|t| t.kind.ternary());
    let basis = ternary::Basis::read(&head).map_err(err)?;
    let mut from = found.clone();
    // They are written as they are.
    from.retain(|_| !ternary);
    let file = RefCell::new(file);
    let (tensors, moved) = tensors(from, &file);
    let blocks = head.tensors.values().any(|t| t.kind.in_blocks());
    let dtype = match !blocks && in_bf16(&tensors, &moved).map_err(io)? {
        true => DType::BF16,
        false => DType::F32,
    };
    let write = || {
        for (name, text) in FILES[1..]
            .iter()
            .zip([&config, &tokenizer, &tokenizer_config])
        {
            crate::write_own(&dir.join(name), text.as_bytes())?;
        }
        let weights = dir.join(FILES[0]);
        write_file(&weights, |w| {
            if ternary {
                return ternary::write(w, &file.borrow(), found, basis.as_ref())
                    .map_err(|e| format!("{}: {e}", path.display()));
            }
            write_as(w, &[("format", "pt")], dtype, &tensors)
                .map_err(|e| format!("{}: {}", weights.display(), io_message(&e)))
        })
    };
    // None of them was there, and a part of them would stop the next try.
    write().inspect_err(|_| {
        for f in FILES {
            let _ = std::fs::remove_file(dir.join(f));
        }
    })
}

/// Whether the values of all `tensors` are those of a bf16 model. Those in `moved`
/// had another value in the file. On the way there and back they move by the
/// rounding of an f32 near 1.
fn in_bf16(tensors: &[Out], moved: &HashSet<String>) -> io::Result<bool> {
    for t in tensors {
        let off = if moved.contains(&t.name) {
            2f32.powi(-22)
        } else {
            0.0
        };
        let near = |&x: &f32| (x - bf16_to_f32(to_bf16(x))).abs() <= x.abs().max(1.0) * off;
        if !(t.data)()?.iter().all(near) {
            return Ok(false);
        }
    }
    Ok(true)
}

/// The metadata of the GGUF file `path` and the shape of each tensor, also of
/// those that are stored in a way that frugl does not read.
pub(super) fn shapes(path: &Path) -> Result<(Meta, HashMap<String, Vec<usize>>), String> {
    let err = |e: String| format!("{}: {e}", path.display());
    let file = File::open(path).map_err(|e| err(io_message(&e)))?;
    let len = file.metadata().map_err(|e| err(io_message(&e)))?.len();
    let mut r = Reader {
        file: BufReader::new(file),
        left: len,
    };
    let (meta, infos) = r.start().map_err(err)?;
    let shapes = infos.into_iter().map(|(name, shape, ..)| (name, shape));
    Ok((meta, shapes.collect()))
}

/// The metadata of a file, with numbers of f32 as the shortest text of their
/// value.
type Meta = HashMap<String, Json>;

/// For each tensor its name, its shape with the outermost axis first, the number
/// of its type and where it starts in the data.
type Infos = Vec<(String, Vec<usize>, u32, u64)>;

/// The start of a GGUF file.
pub(super) struct Head {
    pub meta: Meta,
    pub tensors: HashMap<String, Info>,
}

/// Where a tensor is and how it is stored.
pub(super) struct Info {
    /// The outermost axis first.
    pub shape: Vec<usize>,
    pub kind: Stored,
    /// Where its data starts in the file.
    pub start: u64,
}

impl Head {
    pub fn open(path: &Path) -> Result<(Head, File), String> {
        let err = |e: String| format!("{}: {e}", path.display());
        let file = File::open(path).map_err(|e| err(io_message(&e)))?;
        let len = file.metadata().map_err(|e| err(io_message(&e)))?.len();
        let head = Head::read(BufReader::new(&file), len).map_err(err)?;
        Ok((head, file))
    }

    fn read(file: impl Read, len: u64) -> Result<Head, String> {
        let mut r = Reader { file, left: len };
        let (meta, infos) = r.start()?;
        let align = match meta.get("general.alignment").map(Json::as_u64) {
            None => ALIGN as u64,
            Some(Some(n)) if n > 0 => n,
            Some(_) => return Err("`general.alignment` is not above 0".into()),
        };
        let data = (len - r.left).next_multiple_of(align);
        let (mut tensors, mut all) = (HashMap::new(), 0u64);
        for (name, shape, kind, offset) in infos {
            let Some(kind) = Stored::of(kind) else {
                return Err(format!(
                    "`{name}` is stored in a way that frugl does not read, ggml's type {kind}. \
                     Take the file of the model in bf16, f16 or Q8_0"
                ));
            };
            let elems = shape.iter().try_fold(1usize, |n, &m| n.checked_mul(m));
            // So that their bytes fit in a `usize`, also in one of 32 bits.
            let elems = elems.filter(|&n| n < usize::MAX / 16);
            if shape.last().unwrap_or(&1) % kind.block() != 0 {
                return Err(format!("the rows of `{name}` are not whole blocks"));
            }
            let end =
                elems.and_then(|n| (data.checked_add(offset)?).checked_add(kind.bytes(n) as u64));
            // Nor do they share bytes, so the model is no larger than the file.
            all = all.saturating_add(elems.map_or(0, |n| kind.bytes(n) as u64));
            if end.is_none_or(|end| end > len) || all > len {
                return Err(format!("the file ends before `{name}` does"));
            }
            let start = data + offset;
            tensors.insert(name, Info { shape, kind, start });
        }
        Ok(Head { meta, tensors })
    }

    fn tensor(&self, name: &str) -> Result<&Info, String> {
        (self.tensors.get(name)).ok_or_else(|| format!("the file has no `{name}`"))
    }

    pub fn get(&self, key: &str) -> Result<&Json, String> {
        (self.meta.get(key)).ok_or_else(|| format!("the file has no `{key}`"))
    }

    pub fn count(&self, key: &str) -> Result<u64, String> {
        (self.get(key)?.as_u64()).ok_or_else(|| format!("`{key}` is not a whole number"))
    }

    pub fn list(&self, key: &str) -> Result<&[Json], String> {
        match self.get(key)? {
            Json::Arr(list) => Ok(list),
            _ => Err(format!("`{key}` is not an array")),
        }
    }
}

/// The bytes of a file from its start.
struct Reader<R> {
    file: R,
    left: u64,
}

impl<R: Read> Reader<R> {
    /// What is before the data of the tensors.
    fn start(&mut self) -> Result<(Meta, Infos), String> {
        if self.take::<4>()? != *b"GGUF" {
            return Err("it is not a GGUF file".into());
        }
        let version = self.u32()?;
        if !matches!(version, 2 | 3) {
            return Err(format!(
                "it is a GGUF file of version {version}. frugl reads 2 and 3"
            ));
        }
        let (tensors, entries) = (self.u64()?, self.u64()?);
        let mut meta = HashMap::new();
        for _ in 0..entries {
            let key = self.string()?;
            let kind = self.u32()?;
            meta.insert(key, self.value(kind)?);
        }
        let mut infos = Vec::new();
        for _ in 0..tensors {
            let name = self.string()?;
            let axes = self.u32()?;
            if axes > 4 {
                return Err(format!("`{name}` has {axes} axes, and ggml has at most 4"));
            }
            let mut shape = (0..axes)
                .map(|_| {
                    let n = usize::try_from(self.u64()?);
                    n.map_err(|_| format!("`{name}` has an axis that is too large"))
                })
                .collect::<Result<Vec<_>, String>>()?;
            // Some tools write four axes for all tensors, the outer ones of 1.
            while shape.len() > 1 && shape.last() == Some(&1) {
                shape.pop();
            }
            if shape.contains(&0) {
                return Err(format!("`{name}` has an axis of 0"));
            }
            shape.reverse();
            infos.push((name, shape, self.u32()?, self.u64()?));
        }
        Ok((meta, infos))
    }

    fn bytes(&mut self, n: u64) -> Result<Vec<u8>, String> {
        // Before memory for them is taken.
        self.left = (self.left.checked_sub(n)).ok_or("the file ends in its header")?;
        let mut bytes = vec![0; n as usize];
        (self.file.read_exact(&mut bytes)).map_err(|e| io_message(&e))?;
        Ok(bytes)
    }

    fn take<const N: usize>(&mut self) -> Result<[u8; N], String> {
        self.left = (self.left.checked_sub(N as u64)).ok_or("the file ends in its header")?;
        let mut bytes = [0; N];
        (self.file.read_exact(&mut bytes)).map_err(|e| io_message(&e))?;
        Ok(bytes)
    }

    fn u32(&mut self) -> Result<u32, String> {
        self.take().map(u32::from_le_bytes)
    }

    fn u64(&mut self) -> Result<u64, String> {
        self.take().map(u64::from_le_bytes)
    }

    fn string(&mut self) -> Result<String, String> {
        let n = self.u64()?;
        String::from_utf8(self.bytes(n)?).map_err(|_| "a string is not UTF-8".into())
    }

    /// A metadata value of the type `kind`.
    fn value(&mut self, kind: u32) -> Result<Json, String> {
        if kind != 9 {
            return self.scalar(kind);
        }
        let (kind, n) = (self.u32()?, self.u64()?);
        (0..n)
            .map(|_| self.scalar(kind))
            .collect::<Result<_, _>>()
            .map(Json::Arr)
    }

    fn scalar(&mut self, kind: u32) -> Result<Json, String> {
        Ok(Json::Num(match kind {
            0 => u8::from_le_bytes(self.take()?).to_string(),
            1 => i8::from_le_bytes(self.take()?).to_string(),
            2 => u16::from_le_bytes(self.take()?).to_string(),
            3 => i16::from_le_bytes(self.take()?).to_string(),
            4 => self.u32()?.to_string(),
            5 => i32::from_le_bytes(self.take()?).to_string(),
            6 => f32::from_le_bytes(self.take()?).to_string(),
            7 => return Ok(Json::Bool(self.take()? != [0])),
            8 => return self.string().map(Json::Str),
            10 => self.u64()?.to_string(),
            11 => i64::from_le_bytes(self.take()?).to_string(),
            12 => f64::from_le_bytes(self.take()?).to_string(),
            _ => return Err(format!("the metadata has a value of type {kind}")),
        }))
    }
}

/// The `config.json` of the model in the file, and what [`wants`] needs.
fn config(h: &Head) -> Result<(String, Model), String> {
    let arch = h.get("general.architecture")?.as_str().unwrap_or_default();
    if arch != "qwen35" {
        return Err(format!(
            "it is a model of the kind `{arch}`, and frugl trains a GGUF file only of `qwen35`. \
             Give frugl new the model's id on Hugging Face in place of the file"
        ));
    }
    let n = |key: &str| match h.count(&format!("qwen35.{key}"))? {
        0 => Err(format!("`qwen35.{key}` is 0")),
        n => Ok(n),
    };
    // The layers at the end that guess further tokens are not trained.
    let ahead = match h.meta.contains_key("qwen35.nextn_predict_layers") {
        true => h.count("qwen35.nextn_predict_layers")?,
        false => 0,
    };
    let layers = (n("block_count")?.checked_sub(ahead))
        .filter(|&l| l > 0 && l <= h.tensors.len() as u64)
        .ok_or("`qwen35.block_count` does not fit its tensors")?;
    let full = |l: u64| match h.meta.get("qwen35.attention.recurrent_layers") {
        Some(Json::Arr(list)) => match list.get(l as usize) {
            Some(Json::Bool(recurrent)) => Ok(!recurrent),
            _ => Err("`qwen35.attention.recurrent_layers` does not have each layer".to_string()),
        },
        _ => Ok((l + 1).is_multiple_of(n("full_attention_interval").unwrap_or(4).max(1))),
    };
    let types = (0..layers)
        .map(|l| {
            Ok(match full(l)? {
                true => "\"full_attention\"",
                false => "\"linear_attention\"",
            })
        })
        .collect::<Result<Vec<_>, String>>()?;
    let embed = h.tensors.get("token_embd.weight");
    let vocab = embed.and_then(|t| t.shape.first());
    let vocab = vocab.ok_or("the file has no `token_embd.weight`")?;
    let number = |key: &str| {
        let value = h.get(&format!("qwen35.{key}"))?.as_f64();
        let value = value.filter(|x| x.is_finite());
        value.ok_or_else(|| format!("`qwen35.{key}` is not a finite number"))
    };
    let sections = h.list("qwen35.rope.dimension_sections")?;
    let sections: Vec<String> = sections.iter().take(3).map(Json::tojson).collect();
    let values = n("ssm.time_step_rank")?;
    // [`wants`] takes memory for each row of it.
    let (keys, key, inner) = (
        n("ssm.group_count")?,
        n("ssm.state_size")?,
        n("ssm.inner_size")?,
    );
    let rows = keys
        .saturating_mul(key)
        .saturating_mul(2)
        .saturating_add(inner);
    for l in 0..layers {
        let name = format!("blk.{l}.ssm_conv1d.weight");
        let t = h.tensors.get(&name);
        if !full(l)? && t.is_none_or(|t| t.shape.first() != Some(&(rows as usize))) {
            return Err(format!("the file has no `{name}` of {rows} rows"));
        }
    }
    let mut text = format!(
        r#"{{
  "architectures": ["Qwen3_5ForCausalLM"],
  "model_type": "qwen3_5_text",
  "vocab_size": {vocab},
  "hidden_size": {hidden},
  "intermediate_size": {mlp},
  "num_hidden_layers": {layers},
  "layer_types": [{types}],
  "num_attention_heads": {heads},
  "num_key_value_heads": {kv_heads},
  "head_dim": {head},
  "linear_conv_kernel_dim": {conv},
  "linear_num_key_heads": {keys},
  "linear_key_head_dim": {key},
  "linear_num_value_heads": {values},
  "linear_value_head_dim": {value},
  "hidden_act": "silu",
  "max_position_embeddings": {context},
  "rms_norm_eps": {eps},
  "rope_parameters": {{
    "rope_type": "default",
    "rope_theta": {theta},
    "partial_rotary_factor": {part},
    "mrope_interleaved": true,
    "mrope_section": [{sections}]
  }},
"#,
        hidden = n("embedding_length")?,
        mlp = n("feed_forward_length")?,
        types = types.join(", "),
        heads = n("attention.head_count")?,
        kv_heads = n("attention.head_count_kv")?,
        head = n("attention.key_length")?,
        conv = n("ssm.conv_kernel")?,
        value = inner / values,
        context = n("context_length")?,
        eps = number("attention.layer_norm_rms_epsilon")?,
        theta = number("rope.freq_base")?,
        part = n("rope.dimension_count")? as f64 / n("attention.key_length")? as f64,
        sections = sections.join(", "),
    );
    if h.meta.contains_key("qwen35.full_attention_interval") {
        let every = n("full_attention_interval")?;
        text += &format!("  \"full_attention_interval\": {every},\n");
    }
    for (kind, id) in special(h) {
        text += &format!("  \"{kind}_token_id\": {id},\n");
    }
    if h.tensors.values().any(|t| t.kind.ternary()) {
        text += "  \"quantization\": {\"group_size\": 128, \"bits\": 2},\n";
    }
    if let Some(basis) = ternary::Basis::read(h)? {
        text += &format!("  \"hadamard_block_size\": {},\n", basis.block);
    }
    let tied = !h.tensors.contains_key("output.weight");
    text += &format!("  \"tie_word_embeddings\": {tied}\n}}\n");
    let model = model(&Json::parse(text.as_bytes())?)?;
    Ok((text, model))
}

/// The special tokens that the file names, by Hugging Face's names.
fn special(h: &Head) -> impl Iterator<Item = (&'static str, u64)> {
    let names = [("bos", "bos"), ("eos", "eos"), ("pad", "padding")];
    names.into_iter().filter_map(|(hf, gguf)| {
        let id = h.count(&format!("tokenizer.ggml.{gguf}_token_id")).ok()?;
        Some((hf, id))
    })
}

/// The `tokenizer.json` of the file.
fn tokenizer(h: &Head) -> Result<String, String> {
    let name = |key: &str| Ok::<_, String>(h.get(key)?.as_str().unwrap_or_default());
    let pre = name("tokenizer.ggml.pre")?;
    if name("tokenizer.ggml.model")? != "gpt2" || pre != "qwen35" {
        return Err(format!(
            "its tokenizer splits text as `{pre}`, and frugl reads that of `qwen35`"
        ));
    }
    for key in ["add_bos_token", "add_eos_token"] {
        if h.meta.get(&format!("tokenizer.ggml.{key}")) == Some(&Json::Bool(true)) {
            return Err(format!(
                "`tokenizer.ggml.{key}` is true, which no Qwen 3.5 has"
            ));
        }
    }
    let tokens = h.list("tokenizer.ggml.tokens")?;
    let types = h.list("tokenizer.ggml.token_type")?;
    if tokens.len() != types.len() {
        return Err("`tokenizer.ggml.token_type` does not have each token".into());
    }
    let (mut vocab, mut added) = (Vec::new(), Vec::new());
    for (id, (text, kind)) in tokens.iter().zip(types).enumerate() {
        let text = quote(text.as_str().ok_or("a token is not a string")?);
        let kind = kind.as_f64().unwrap_or_default() as i32;
        match kind {
            NORMAL => vocab.push(format!("{text}:{id}")),
            CONTROL | USER => added.push(format!(
                "{{\"id\":{id},\"content\":{text},\"single_word\":false,\"lstrip\":false,\
                 \"rstrip\":false,\"normalized\":false,\"special\":{}}}",
                kind == CONTROL
            )),
            // A row of the embedding without a token.
            UNUSED => {}
            _ => return Err(format!("token {id} is of type {kind}")),
        }
    }
    let merges = h.list("tokenizer.ggml.merges")?;
    let merges: Vec<String> = merges.iter().map(Json::tojson).collect();
    let text = format!(
        r#"{{"version":"1.0","truncation":null,"padding":null,
"added_tokens":[{added}],
"normalizer":{{"type":"NFC"}},
"pre_tokenizer":{{"type":"Sequence","pretokenizers":[{{"type":"Split","pattern":{{"Regex":{split}}},"behavior":"Isolated","invert":false}},{{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":true,"use_regex":false}}]}},
"post_processor":{{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":false,"use_regex":false}},
"decoder":{{"type":"ByteLevel","add_prefix_space":true,"trim_offsets":true,"use_regex":true}},
"model":{{"type":"BPE","dropout":null,"unk_token":null,"continuing_subword_prefix":"","end_of_word_suffix":"","fuse_unk":false,"byte_fallback":false,"ignore_merges":false,
"vocab":{{{vocab}}},
"merges":[{merges}]}}}}
"#,
        added = added.join(","),
        split = quote(crate::tokenizer::QWEN35_PATTERN),
        vocab = vocab.join(","),
        merges = merges.join(","),
    );
    // A bad token or merge is an error now and not in the training.
    Tokenizer::parse_json(text.as_bytes())?;
    Ok(text)
}

/// The `tokenizer_config.json` of the file: its special tokens and its chat
/// template.
fn tokenizer_config(h: &Head) -> Result<String, String> {
    let tokens = h.list("tokenizer.ggml.tokens")?;
    let mut fields = Vec::new();
    for (kind, id) in special(h) {
        let text = tokens.get(id as usize).and_then(Json::as_str);
        let text = text.ok_or_else(|| format!("the file has no token {id}, its {kind} token"))?;
        fields.push(format!("  \"{kind}_token\": {}", quote(text)));
    }
    if let Some(t) = h.meta.get("tokenizer.chat_template").and_then(Json::as_str) {
        fields.push(format!("  \"chat_template\": {}", quote(t)));
    }
    Ok(format!("{{\n{}\n}}\n", fields.join(",\n")))
}

/// A tensor of Hugging Face's file and where the GGUF file has it.
pub(super) struct Placed {
    pub piece: Piece,
    /// The tensor that has it and the shape of that one.
    pub gguf: String,
    pub whole: Vec<usize>,
    /// The values of that tensor before it.
    pub before: usize,
}

/// Where a file has the parts of `w`. `there` says whether it has a tensor. Files from before
/// November 2026 have the two parts of a matrix of a Gated DeltaNet as two tensors.
pub(super) fn placed(there: &dyn Fn(&str) -> bool, w: Want) -> Vec<Placed> {
    let split = [
        ("attn_qkv_gate", ["attn_qkv", "attn_gate"]),
        ("ssm_beta_alpha", ["ssm_beta", "ssm_alpha"]),
    ];
    let split = (split.iter()).find(|(name, _)| w.gguf.contains(name) && !there(&w.gguf));
    let mut before = 0;
    (w.parts.into_iter().enumerate())
        .map(|(i, piece)| match split {
            Some((one, two)) => Placed {
                gguf: w.gguf.replace(one, two[i]),
                whole: piece.shape.clone(),
                before: 0,
                piece,
            },
            None => {
                let at = before;
                before += piece.shape.iter().product::<usize>();
                Placed {
                    gguf: w.gguf.clone(),
                    whole: w.shape.clone(),
                    before: at,
                    piece,
                }
            }
        })
        .collect()
}

/// A tensor of the model under Hugging Face's name and where the file has it.
#[derive(Clone)]
pub(super) struct Found {
    pub name: String,
    pub shape: Vec<usize>,
    pub change: Change,
    pub kind: Stored,
    /// Where its values start in the file.
    pub start: u64,
}

/// The tensors `found` read from `file` when they are written, and the names of
/// those that have another value there.
fn tensors(found: Vec<Found>, file: &RefCell<File>) -> (Vec<Out<'_>>, HashSet<String>) {
    let moved = found.iter().filter(|t| t.change.value.is_some());
    let moved = moved.map(|t| t.name.clone()).collect();
    let out = found.into_iter().map(|t| {
        let bytes = t.kind.bytes(t.shape.iter().product());
        Out {
            name: t.name,
            shape: t.shape,
            data: Box::new(move || {
                let mut bytes = vec![0; bytes];
                let mut file = file.borrow_mut();
                file.seek(io::SeekFrom::Start(t.start))?;
                file.read_exact(&mut bytes)?;
                Ok(t.change.undo(t.kind.values(&bytes)).into())
            }),
        }
    });
    (out.collect(), moved)
}

/// The tensors of the model `c` in the file.
fn found(h: &Head, c: &Model) -> Result<Vec<Found>, String> {
    let mut left: HashSet<&str> = h.tensors.keys().map(|k| &k[..]).collect();
    // Those of the layers that guess further tokens.
    let layer = |name: &str| name.strip_prefix("blk.")?.split('.').next()?.parse().ok();
    let ahead = h.count("qwen35.nextn_predict_layers").unwrap_or(0);
    let ahead = c.layers..c.layers.saturating_add(ahead);
    left.retain(|name| layer(name).is_none_or(|l: u64| !ahead.contains(&l)));
    let mut out = Vec::new();
    for w in wants(c) {
        for p in placed(&|name| h.tensors.contains_key(name), w) {
            let t = h.tensor(&p.gguf)?;
            left.remove(&p.gguf[..]);
            if t.shape != p.whole {
                return Err(format!(
                    "`{}` is {:?}, and the metadata gives it {:?}",
                    p.gguf, t.shape, p.whole
                ));
            }
            let Piece { hf, shape, change } = p.piece;
            out.push(Found {
                name: hf,
                shape,
                change,
                kind: t.kind,
                start: t.start + t.kind.bytes(p.before) as u64,
            });
        }
    }
    match left.into_iter().min() {
        Some(name) => Err(format!("`{name}` is not a tensor of a Qwen 3.5 model")),
        None => Ok(out),
    }
}
