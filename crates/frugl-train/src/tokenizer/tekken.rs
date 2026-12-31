//! Mistral's `tekken.json`: a byte-level BPE as tiktoken has it. The file lists
//! the bytes of each token by rank and no merges. Two neighbors merge if their
//! bytes together are a token and the one of the lowest rank merges first. The
//! special tokens have the first ids and the token of rank `r` comes `r` after
//! them.

use super::{Added, Alphabet, Bpe, Normalizer, Pattern, Split, Tokenizer};
use crate::json::Json;
use std::collections::HashMap;

/// Whether `root` is a `tekken.json` and not a `tokenizer.json`.
pub(super) fn is(root: &Json) -> bool {
    root.get("config")
        .is_some_and(|c| c.get("pattern").is_some())
}

pub(super) fn tokenizer(root: &Json) -> Result<Tokenizer, String> {
    let bad = |e: String| format!("bad tekken.json: {e}");
    let list = |name: &str| match root.get(name) {
        Some(Json::Arr(list)) => Ok(&list[..]),
        _ => Err(bad(format!(
            "no list `{name}`. Take the file of a model with a tokenizer of version v11 or newer"
        ))),
    };
    let (vocab, named) = (list("vocab")?, list("special_tokens")?);
    let config = |name: &str| {
        let n = root.get("config").and_then(|c| c.get(name)?.as_u64());
        n.ok_or_else(|| bad(format!("`{name}` in `config` is not a whole number")))
    };
    let first = named.len();
    if config("default_num_special_tokens")? != first as u64 {
        return Err(bad(format!(
            "`special_tokens` has {first} tokens and not `default_num_special_tokens`"
        )));
    }
    // The model has fewer tokens than some files list.
    let size = config("default_vocab_size")?;
    let ranks = size.checked_sub(first as u64).and_then(|n| {
        let n = usize::try_from(n).ok()?;
        vocab.get(..n)
    });
    let ranks = ranks.filter(|_| u32::try_from(size).is_ok());
    let ranks = ranks.ok_or_else(|| {
        bad(format!(
            "`default_vocab_size` is {size} and the file lists {} tokens",
            first + vocab.len()
        ))
    })?;

    let in_order = |t: &Json, i: usize| t.get("rank").and_then(Json::as_u64) == Some(i as u64);
    let mut tokens = Vec::with_capacity(size as usize);
    let (mut added, mut special_ids) = (Vec::new(), super::HashSet::new());
    for (i, t) in named.iter().enumerate() {
        let text = t.get("token_str").and_then(Json::as_str);
        let text = text.filter(|t| !t.is_empty() && in_order(&named[i], i));
        let text = text.ok_or_else(|| {
            bad(format!(
                "special token {i} has no `token_str` or `rank` {i}"
            ))
        })?;
        tokens.push(text.as_bytes().to_vec());
        added.push((text.to_string(), i as u32));
        if t.get("is_control") == Some(&Json::Bool(true)) {
            special_ids.insert(i as u32);
        }
    }
    let mut whole = HashMap::with_capacity(ranks.len());
    for (i, t) in ranks.iter().enumerate() {
        let bytes = t.get("token_bytes").and_then(Json::as_str);
        let bytes = bytes.and_then(|b| crate::base64(b.as_bytes()));
        let bytes = bytes.filter(|b| !b.is_empty() && in_order(t, i));
        let bytes = bytes.ok_or_else(|| {
            bad(format!(
                "token {i} of `vocab` has no base64 `token_bytes` or `rank` {i}"
            ))
        })?;
        if whole.insert(bytes.clone(), (first + i) as u32).is_some() {
            return Err(bad(format!("token {i} of `vocab` is there twice")));
        }
        tokens.push(bytes);
    }
    // Each two tokens that join to a third.
    let mut merges = HashMap::with_capacity(2 * ranks.len());
    for (id, token) in tokens.iter().enumerate().skip(first) {
        for at in 1..token.len() {
            let (a, b) = token.split_at(at);
            if let (Some(&a), Some(&b)) = (whole.get(a), whole.get(b)) {
                merges.insert((a, b), (id as u32, id as u32));
            }
        }
    }
    let named = |text: &str| {
        let id = added.iter().find(|a| a.0 == text).map(|a| a.1);
        id.ok_or_else(|| bad(format!("no special token {text}")))
    };
    let (start, end) = (named("<s>")?, named("</s>")?);
    let pattern = root.get("config").and_then(|c| c.get("pattern")?.as_str());
    let pattern = pattern.ok_or_else(|| bad("`pattern` in `config` is not a string".into()))?;
    let pattern = Pattern::new(pattern)
        .map_err(|e| bad(format!("frugl cannot read the `pattern` `{pattern}`: {e}")))?;
    Ok(Tokenizer {
        start,
        stops: vec![end],
        bpe: Some(Bpe {
            merges,
            alphabet: Alphabet::Bytes((0..=255u8).map(|b| whole.get(&[b][..]).copied()).collect()),
            whole: Some(whole),
            normalizer: Normalizer::None,
            split: Split::Patterns,
            patterns: vec![pattern],
            added_ids: (0..first as u32).collect(),
            raw: Added::new(added),
            normalized: Added::new(Vec::new()),
            special_ids,
            // Mistral puts `<s>` before every text.
            around: Ok((vec![start], Vec::new())),
        }),
        tokens,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A small tokenizer in the form of NemoChonk Nano's and what Mistral's library makes of
    /// texts with it, written by `tests/tekken_reference.py`.
    const FILE: &str = include_str!("../../tests/tekken.json");
    const GOLDEN: &str = include_str!("../../tests/tekken_golden.json");

    #[test]
    fn a_tekken_json_encodes_as_mistral_common_does() {
        let tk = Tokenizer::parse_json(FILE.as_bytes()).unwrap();
        let encoder = tk.encoder();
        let Ok(Json::Arr(cases)) = Json::parse(GOLDEN.as_bytes()) else {
            panic!("no list of texts");
        };
        assert_eq!(cases.len(), 27);
        for case in cases {
            let text = case.get("text").unwrap().as_str().unwrap();
            let Some(Json::Arr(want)) = case.get("ids") else {
                panic!("no ids");
            };
            let want: Vec<u32> = want.iter().map(|i| i.as_u64().unwrap() as u32).collect();
            assert_eq!(encoder.encode_text(text), Ok(want.clone()), "{text:?}");
            assert_eq!(tk.decode(&want), text);
        }
    }

    #[test]
    fn the_special_tokens_of_a_tekken_json_come_first() {
        let tk = Tokenizer::parse_json(FILE.as_bytes()).unwrap();
        assert_eq!((tk.start, &tk.stops[..]), (1, &[2][..]));
        assert_eq!(tk.prompt("a[INST]"), Ok(vec![1, 38 + 97, 3]));
        assert_eq!(tk.decode(&[1, 38 + 97, 3]), "<s>a[INST]");
        // The model writes its thoughts as text.
        assert!(tk.is_special(3) && !tk.is_special(tk.added("[THINK]").unwrap()));
    }

    #[test]
    fn a_bad_tekken_json_says_what_is_wrong() {
        for (from, to, want) in [
            (
                r#""special_tokens":"#,
                r#""more":"#,
                "no list `special_tokens`",
            ),
            (
                r#""default_num_special_tokens":38"#,
                r#""default_num_special_tokens":39"#,
                "has 38 tokens and not",
            ),
            (
                r#""default_vocab_size":"#,
                r#""default_vocab_size":9"#,
                "`default_vocab_size` is 9",
            ),
            (r#""AQ==""#, r#""AQ=""#, "token 1 of `vocab` has no base64"),
            (
                r#""AQ==""#,
                r#""AA==""#,
                "token 1 of `vocab` is there twice",
            ),
            (r#"{"rank":2,"#, r#"{"rank":3,"#, "or `rank` 2"),
            (
                r#""token_str":"<s>""#,
                r#""token_str":"<t>""#,
                "no special token <s>",
            ),
            (r"|\\s+(?!\\S)", r"|\\s+(?!\\S", "cannot read the `pattern`"),
        ] {
            assert!(FILE.contains(from), "{from}");
            let e = Tokenizer::parse_json(FILE.replacen(from, to, 1).as_bytes()).unwrap_err();
            assert!(
                e.starts_with("bad tekken.json: ") && e.contains(want),
                "{e}"
            );
        }
    }
}
