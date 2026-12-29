//! The tokenizer of a GGUF file as the `tokenizer.json` of Hugging Face.

use super::import::Head;
use super::*;
use crate::json::quote;
use crate::tokenizer::{CASED_PATTERN, GROUPS_PATTERNS, LLAMA3_PATTERN, NEMOTRON3_PATTERN};
use crate::tokenizer::{QWEN2_PATTERN, QWEN35_PATTERN};

const NFC: &str = r#"{"type":"NFC"}"#;

/// How a byte-level BPE splits a text into words.
struct Words {
    /// llama.cpp's name of it.
    pre: &'static str,
    /// The normalizer before it.
    normalizer: &'static str,
    /// The patterns that split it, one after another. Without one it splits at each
    /// digit and as GPT-2 does.
    patterns: &'static [&'static str],
    /// Whether a word that is a token is that token, without merges.
    whole: bool,
    /// Whether the first token goes before a text if the file does not say.
    bos: bool,
}

const WORDS: &[Words] = &[
    Words {
        pre: "smollm",
        normalizer: "null",
        patterns: &[],
        whole: false,
        bos: false,
    },
    Words {
        pre: "qwen2",
        normalizer: NFC,
        patterns: &[QWEN2_PATTERN],
        whole: false,
        bos: false,
    },
    Words {
        pre: "llama-bpe",
        normalizer: "null",
        patterns: &[LLAMA3_PATTERN],
        whole: true,
        bos: true,
    },
    Words {
        pre: "lfm2",
        normalizer: "null",
        patterns: &[LLAMA3_PATTERN],
        whole: true,
        bos: true,
    },
    Words {
        pre: "qwen35",
        normalizer: NFC,
        patterns: &[QWEN35_PATTERN],
        whole: false,
        bos: false,
    },
    Words {
        pre: "tekken",
        normalizer: "null",
        patterns: &[NEMOTRON3_PATTERN],
        whole: true,
        bos: true,
    },
    Words {
        pre: "minicpm5",
        normalizer: "null",
        patterns: &GROUPS_PATTERNS,
        whole: false,
        bos: false,
    },
    Words {
        pre: "inkling2",
        normalizer: "null",
        patterns: &[CASED_PATTERN],
        whole: true,
        bos: false,
    },
    Words {
        pre: "llama4",
        normalizer: "null",
        patterns: &[CASED_PATTERN],
        whole: false,
        bos: false,
    },
    Words {
        pre: "qwen4",
        normalizer: NFC,
        patterns: &[QWEN35_PATTERN],
        whole: true,
        bos: false,
    },
    Words {
        pre: "dbrx",
        normalizer: "null",
        patterns: &[LLAMA3_PATTERN],
        whole: false,
        bos: false,
    },
    Words {
        pre: "smaug-bpe",
        normalizer: "null",
        patterns: &[LLAMA3_PATTERN],
        whole: false,
        bos: false,
    },
    Words {
        pre: "refact",
        normalizer: "null",
        patterns: &[],
        whole: false,
        bos: false,
    },
];

/// Tokens that llama.cpp takes as special by their names, whatever type the
/// file gives them.
const ENDS: [&str; 7] = [
    "<eos>",
    "<turn|>",
    "<|tool_response>",
    "<|im_end|>",
    "<|endoftext|>",
    "<|eot_id|>",
    "<|end_of_text|>",
];

/// The parts of a `tokenizer.json` that the kinds of BPE have in their own way.
struct Rules {
    normalizer: String,
    pre_tokenizer: String,
    decoder: String,
    /// The fields of the model but for its tokens and merges.
    model: String,
    merges: Vec<String>,
    /// Whether the vocabulary has tokens of single bytes, as SentencePiece's has.
    pieces: bool,
    /// Whether the first token goes before a text if the file does not say.
    bos: bool,
}

/// The special tokens that the file names, by Hugging Face's names.
pub(super) fn special(h: &Head) -> impl Iterator<Item = (&'static str, u64)> {
    let names = [("bos", "bos"), ("eos", "eos"), ("pad", "padding")];
    names.into_iter().filter_map(|(hf, gguf)| {
        let id = h.count(&format!("tokenizer.ggml.{gguf}_token_id")).ok()?;
        Some((hf, id))
    })
}

/// The rules of a byte-level BPE.
fn byte_level(h: &Head) -> Result<Rules, String> {
    let pre = h.get("tokenizer.ggml.pre")?.as_str().unwrap_or_default();
    let words = WORDS.iter().find(|w| w.pre == pre).ok_or_else(|| {
        let names: Vec<&str> = WORDS.iter().map(|w| w.pre).collect();
        format!(
            "its tokenizer splits text as `{pre}`, and frugl reads those of {}",
            names.join(", ")
        )
    })?;
    let gpt2 = words.patterns.is_empty();
    let digits = r#"{"type":"Digits","individual_digits":true},"#;
    let splits: String = (words.patterns.iter())
        .map(|p| {
            format!(
                r#"{{"type":"Split","pattern":{{"Regex":{}}},"behavior":"Isolated","invert":false}},"#,
                quote(p)
            )
        })
        .collect();
    Ok(Rules {
        normalizer: words.normalizer.into(),
        pre_tokenizer: format!(
            r#"{{"type":"Sequence","pretokenizers":[{}{splits}{{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":true,"use_regex":{gpt2}}}]}}"#,
            if gpt2 { digits } else { "" }
        ),
        decoder:
            r#"{"type":"ByteLevel","add_prefix_space":true,"trim_offsets":true,"use_regex":true}"#
                .into(),
        model: format!(
            r#""unk_token":null,"fuse_unk":false,"byte_fallback":false,"ignore_merges":{}"#,
            words.whole
        ),
        merges: listed_merges(h)?,
        pieces: false,
        bos: words.bos,
    })
}

/// The rules of the BPE of Gemma 4, which reads characters with `▁` for each
/// space and has a list of merges.
fn gemma4(h: &Head) -> Result<Rules, String> {
    if flag(h, "add_space_prefix", false)? {
        return Err(
            "`tokenizer.ggml.add_space_prefix` is true, which no Gemma 4 has. Take another file \
             of the model"
                .into(),
        );
    }
    Ok(Rules {
        normalizer: SPACES.into(),
        pre_tokenizer: "null".into(),
        decoder: format!(r#"{{"type":"Sequence","decoders":[{PIECES}]}}"#),
        model: pieces_model(h)?,
        merges: listed_merges(h)?,
        pieces: true,
        bos: true,
    })
}

/// The rules of SentencePiece's BPE as Llama 2 has it, which joins the two
/// neighbors that make the token with the highest score.
fn llama(h: &Head) -> Result<Rules, String> {
    let scheme = h.meta.get("tokenizer.ggml.metaspace.prepend_scheme");
    let before = flag(h, "add_space_prefix", true)?;
    let (normalizer, pre_tokenizer) = match (scheme.and_then(Json::as_str), before) {
        (_, false) => (SPACES.into(), "null"),
        (Some("first"), true) => (
            "null".into(),
            r#"{"type":"Metaspace","replacement":"▁","prepend_scheme":"first","split":false}"#,
        ),
        _ => (
            format!(
                r#"{{"type":"Sequence","normalizers":[{{"type":"Prepend","prepend":"▁"}},{SPACES}]}}"#
            ),
            "null",
        ),
    };
    let strip = match before {
        true => r#",{"type":"Strip","content":" ","start":1,"stop":0}"#,
        false => "",
    };
    Ok(Rules {
        normalizer,
        pre_tokenizer: pre_tokenizer.into(),
        decoder: format!(r#"{{"type":"Sequence","decoders":[{PIECES}{strip}]}}"#),
        model: pieces_model(h)?,
        merges: scored_merges(h)?,
        pieces: true,
        bos: true,
    })
}

/// The merges of a file with a score for each token: each two tokens that join
/// to a third, those of the token with the highest score first.
fn scored_merges(h: &Head) -> Result<Vec<String>, String> {
    let tokens = h.list("tokenizer.ggml.tokens")?;
    let scores = h.list("tokenizer.ggml.scores")?;
    let types = h.list("tokenizer.ggml.token_type")?;
    if tokens.len() != scores.len() || tokens.len() != types.len() {
        return Err("`tokenizer.ggml.scores` does not have each token".into());
    }
    let tokens: Vec<&str> = (tokens.iter())
        .map(|t| t.as_str().unwrap_or_default())
        .collect();
    let ids: HashSet<&str> = tokens.iter().copied().collect();
    let mut merges: Vec<(f64, usize, usize, (&str, &str))> = Vec::new();
    for (id, ((text, score), kind)) in tokens.iter().zip(scores).zip(types).enumerate() {
        if kind.as_f64() != Some(f64::from(NORMAL)) {
            continue;
        }
        let score = score.as_f64().filter(|s| !s.is_nan());
        let score = score.ok_or("`tokenizer.ggml.scores` has a value that is not a number")?;
        merges.extend(
            (text.char_indices().enumerate().skip(1))
                .map(|(chars, (at, _))| (score + 0.0, chars, id, text.split_at(at)))
                .filter(|m| ids.contains(m.3.0) && ids.contains(m.3.1)),
        );
    }
    // llama.cpp then joins from the left, which no list of merges says.
    if merges.len() > 1 && merges.iter().all(|m| m.0 == merges[0].0) {
        return Err(
            "`tokenizer.ggml.scores` gives all tokens one score, so its order of joining is lost. \
             Take another GGUF file of the model"
                .into(),
        );
    }
    // Of merges with one score the one with the longest left part comes first, as
    // in the tokenizer.json of such a model.
    merges.sort_by(|a, b| {
        (b.0.total_cmp(&a.0))
            .then(b.1.cmp(&a.1))
            .then(a.2.cmp(&b.2))
    });
    let pair = |(a, b): (&str, &str)| format!("[{},{}]", quote(a), quote(b));
    Ok(merges.into_iter().map(|m| pair(m.3)).collect())
}

/// The normalizer that writes `▁` for each space.
const SPACES: &str = r#"{"type":"Replace","pattern":{"String":" "},"content":"▁"}"#;

/// The decoders that join the pieces of a text.
const PIECES: &str = r#"{"type":"Replace","pattern":{"String":"▁"},"content":" "},{"type":"ByteFallback"},{"type":"Fuse"}"#;

/// The fields of a model that reads characters and, for one without a token,
/// its bytes.
fn pieces_model(h: &Head) -> Result<String, String> {
    let id = h.count("tokenizer.ggml.unknown_token_id")?;
    let token = h.list("tokenizer.ggml.tokens")?.get(id as usize);
    let token = token.and_then(Json::as_str);
    let token = token.ok_or_else(|| format!("the file has no token {id}, its unknown token"))?;
    Ok(format!(
        r#""unk_token":{},"fuse_unk":true,"byte_fallback":true,"ignore_merges":false"#,
        quote(token)
    ))
}

/// The merges that the file lists.
fn listed_merges(h: &Head) -> Result<Vec<String>, String> {
    let merges = h.list("tokenizer.ggml.merges")?;
    Ok(merges.iter().map(Json::tojson).collect())
}

/// Whether `tokenizer.ggml.KEY` is true, or `usual` if the file does not say.
fn flag(h: &Head, key: &str, usual: bool) -> Result<bool, String> {
    let key = format!("tokenizer.ggml.{key}");
    match h.meta.get(&key) {
        None => Ok(usual),
        Some(Json::Bool(b)) => Ok(*b),
        Some(_) => Err(format!("`{key}` is not true or false")),
    }
}

/// The post-processor, which puts the first token before a text with `bos`.
fn post_processor(h: &Head, bos: bool) -> Result<String, String> {
    if !bos {
        return Ok(
            r#"{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":false,"use_regex":false}"#
                .into(),
        );
    }
    let id = h.count("tokenizer.ggml.bos_token_id")?;
    let token = h.list("tokenizer.ggml.tokens")?.get(id as usize);
    let token = token.and_then(Json::as_str);
    let token = token.ok_or_else(|| format!("the file has no token {id}, its bos token"))?;
    let token = quote(token);
    Ok(format!(
        r#"{{"type":"TemplateProcessing","single":[{{"SpecialToken":{{"id":{token},"type_id":0}}}},{{"Sequence":{{"id":"A","type_id":0}}}}],"pair":[{{"SpecialToken":{{"id":{token},"type_id":0}}}},{{"Sequence":{{"id":"A","type_id":0}}}},{{"Sequence":{{"id":"B","type_id":1}}}}],"special_tokens":{{{token}:{{"id":{token},"ids":[{id}],"tokens":[{token}]}}}}}}"#
    ))
}

/// The `tokenizer.json` of the file.
pub(super) fn json(h: &Head) -> Result<String, String> {
    let model = h.get("tokenizer.ggml.model")?.as_str().unwrap_or_default();
    let rules = match model {
        "gpt2" => byte_level(h)?,
        "gemma4" => gemma4(h)?,
        "llama" => llama(h)?,
        _ => {
            return Err(format!(
                "`tokenizer.ggml.model` is `{model}`, and frugl reads gpt2, gemma4 and llama. Give frugl \
                 new the model's id on Hugging Face in place of the file"
            ));
        }
    };
    let scheme = h.meta.get("tokenizer.ggml.metaspace.prepend_scheme");
    if model != "llama" && scheme.is_some_and(|s| s.as_str() != Some("never")) {
        return Err(
            "`tokenizer.ggml.metaspace.prepend_scheme` puts a space before a text, which frugl \
             does not read from such a tokenizer. Give frugl new the model's id on Hugging Face \
             in place of the file"
                .into(),
        );
    }
    if flag(h, "add_eos_token", false)? {
        return Err(
            "`tokenizer.ggml.add_eos_token` is true, which frugl does not read yet. Give frugl \
             new the model's id on Hugging Face in place of the file"
                .into(),
        );
    }
    // llama.cpp puts it before a text for a Gemma 4 whatever the file says.
    let bos = model == "gemma4" || flag(h, "add_bos_token", rules.bos)?;
    let tokens = h.list("tokenizer.ggml.tokens")?;
    let types = h.list("tokenizer.ggml.token_type")?;
    if tokens.len() != types.len() {
        return Err("`tokenizer.ggml.token_type` does not have each token".into());
    }
    let (mut vocab, mut added) = (Vec::new(), Vec::new());
    for (id, (text, kind)) in tokens.iter().zip(types).enumerate() {
        let text = text.as_str().ok_or("a token is not a string")?;
        let kind = match ENDS.contains(&text) {
            true => CONTROL,
            false => kind.as_f64().unwrap_or_default() as i32,
        };
        let text = quote(text);
        let own = match kind {
            NORMAL => true,
            BYTE if rules.pieces => true,
            UNKNOWN | CONTROL | USER => {
                added.push(format!(
                    "{{\"id\":{id},\"content\":{text},\"single_word\":false,\"lstrip\":false,\
                     \"rstrip\":false,\"normalized\":false,\"special\":{}}}",
                    kind != USER
                ));
                // The ids of the others can start after them.
                true
            }
            // A row of the embedding without a token.
            UNUSED => false,
            _ => return Err(format!("token {id} is of type {kind}")),
        };
        if own {
            vocab.push(format!("{text}:{id}"));
        }
    }
    let text = format!(
        r#"{{"version":"1.0","truncation":null,"padding":null,
"added_tokens":[{added}],
"normalizer":{normalizer},
"pre_tokenizer":{pre_tokenizer},
"post_processor":{post_processor},
"decoder":{decoder},
"model":{{"type":"BPE","dropout":null,"continuing_subword_prefix":"","end_of_word_suffix":"",{model},
"vocab":{{{vocab}}},
"merges":[{merges}]}}}}
"#,
        added = added.join(","),
        normalizer = rules.normalizer,
        pre_tokenizer = rules.pre_tokenizer,
        post_processor = post_processor(h, bos)?,
        decoder = rules.decoder,
        model = rules.model,
        vocab = vocab.join(","),
        merges = rules.merges.join(","),
    );
    // A bad token or merge is an error now and not in the training.
    Tokenizer::parse_json(text.as_bytes())?;
    Ok(text)
}

/// The `tokenizer_config.json` of the file: its special tokens and its chat
/// template.
pub(super) fn config(h: &Head) -> Result<String, String> {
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

#[cfg(test)]
mod tests {
    use super::*;

    /// The tokenizer of a file with the metadata `meta` of its tokenizer.
    fn of(meta: &str) -> Result<Tokenizer, String> {
        let Json::Obj(meta) = Json::parse(meta.as_bytes()).unwrap() else {
            panic!("not an object")
        };
        let key = |k: String| format!("tokenizer.ggml.{k}");
        let h = Head {
            meta: meta.into_iter().map(|(k, v)| (key(k), v)).collect(),
            tensors: HashMap::new(),
            floats: HashMap::new(),
            asked: Default::default(),
        };
        Tokenizer::parse_json(json(&h)?.as_bytes())
    }

    /// Its spaces are `▁`, a character without a token becomes its bytes and
    /// `<eos>` ends a text also if the file has it as a usual token.
    #[test]
    fn a_gemma_4_reads_characters_after_its_first_token() {
        let bytes: Vec<String> = (0..256).map(|b| format!("\"<0x{b:02X}>\"")).collect();
        let meta = |more: &str| {
            format!(
                r#"{{"model": "gemma4", "tokens": ["<unk>", "<eos>", "<bos>", "a", "▁", "▁a", {}],
                "token_type": [3, 1, 3, 1, 1, 1{}], "merges": ["▁ a"], "bos_token_id": 2,
                "eos_token_id": 1, "unknown_token_id": 0{more}}}"#,
                bytes.join(","),
                ",6".repeat(256)
            )
        };
        // llama.cpp puts it there also if the file says no.
        for more in [
            "",
            r#", "add_bos_token": true"#,
            r#", "add_bos_token": false"#,
        ] {
            let tk = of(&meta(more)).unwrap();
            assert_eq!(tk.prompt("a a\n<eos>").unwrap(), [2, 3, 5, 6 + 10, 1]);
            assert_eq!((tk.start, &tk.stops[..]), (2, &[1][..]));
        }
        let e = of(&meta(r#", "add_eos_token": true"#)).unwrap_err();
        assert!(e.contains("add_eos_token"), "{e}");
    }

    /// The neighbors that make the token with the highest score join first,
    /// after a space that goes before the whole text, before each part of it or
    /// nowhere.
    #[test]
    fn a_smollm_reads_each_digit_and_another_split_is_refused() {
        let of = |pre: &str| {
            of(&format!(
                r#"{{"model": "gpt2", "pre": "{pre}", "tokens": ["1", "2", "12", "a", "b", "ab", "<|endoftext|>"],
                "token_type": [1, 1, 1, 1, 1, 1, 3], "merges": ["1 2", "a b"]}}"#
            ))
        };
        assert_eq!(of("smollm").unwrap().prompt("12ab").unwrap(), [0, 1, 5]);
        let e = of("other").err().unwrap();
        assert!(
            e.contains("splits text as `other`, and frugl reads those of smollm"),
            "{e}"
        );
    }

    #[test]
    fn a_llama_2_joins_by_the_scores() {
        let tokenizer = |scores: &str, more: &str| {
            of(&format!(
                r#"{{"model": "llama", "tokens": ["<unk>", "<s>", "</s>", "a", "b", "▁", "ab", "ba", "▁a"],
                "token_type": [2, 3, 3, 1, 1, 1, 1, 1, 1], {scores},
                "bos_token_id": 1, "eos_token_id": 2, "unknown_token_id": 0{more}}}"#
            ))
        };
        let scores = r#""scores": [0, 0, 0, -9, -9, -9, -2, -1, -3]"#;
        let of = |more: &str| tokenizer(scores, more).unwrap();
        let first = r#", "tokenizer.ggml.metaspace.prepend_scheme": "first""#;
        let first = first.replace("tokenizer.ggml.", "");
        for (more, want) in [
            (first.as_str(), [1, 8, 7, 2, 3].to_vec()),
            ("", vec![1, 8, 7, 2, 8]),
            (r#", "add_space_prefix": false"#, vec![1, 3, 7, 2, 3]),
            (
                r#", "add_space_prefix": false, "add_bos_token": false"#,
                vec![3, 7, 2, 3],
            ),
        ] {
            assert_eq!(of(more).prompt("aba</s>a").unwrap(), want, "{more}");
        }
        let e = tokenizer(r#""scores": [0, 0, 0, 0, 0, 0, 0, 0, 0]"#, "")
            .err()
            .unwrap();
        assert!(e.contains("gives all tokens one score"), "{e}");
    }
}
