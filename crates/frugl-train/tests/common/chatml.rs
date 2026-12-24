//! The tokenizer of the tests of conversations.

/// The characters that a byte-level vocabulary writes each byte as.
fn byte_chars() -> Vec<char> {
    let prints = |b: u8| matches!(b, 33..=126 | 161..=172 | 174..=255);
    let mut next = 0x100;
    (0..=255u8)
        .map(|b| match prints(b) {
            true => b as char,
            false => {
                next += 1;
                char::from_u32(next - 1).unwrap()
            }
        })
        .collect()
}

/// A byte-level `tokenizer.json` with a token for every byte, one for each of
/// `merges` and the added tokens of ChatML.
pub fn tokenizer_json(merges: &[(&str, &str)]) -> String {
    let chars = byte_chars();
    let mut vocab: Vec<String> = chars.iter().map(|c| c.to_string()).collect();
    for (a, b) in merges {
        vocab.push(format!("{a}{b}"));
    }
    let quote = |s: &str| format!("\"{}\"", s.replace('\\', "\\\\").replace('"', "\\\""));
    let n = vocab.len();
    let vocab: Vec<String> = (vocab.iter().enumerate())
        .map(|(i, t)| format!("{}: {i}", quote(t)))
        .collect();
    let added: Vec<String> = (["<|endoftext|>", "<|im_start|>", "<|im_end|>"]
        .iter()
        .enumerate())
    .map(|(i, t)| format!(r#"{{"id": {}, "content": "{t}", "special": true}}"#, n + i))
    .collect();
    let merges: Vec<String> = merges
        .iter()
        .map(|(a, b)| quote(&format!("{a} {b}")))
        .collect();
    format!(
        r#"{{"added_tokens": [{}],
           "pre_tokenizer": {{"type": "ByteLevel", "add_prefix_space": false, "use_regex": true}},
           "model": {{"type": "BPE", "vocab": {{{}}}, "merges": [{}]}}}}"#,
        added.join(", "),
        vocab.join(", "),
        merges.join(", ")
    )
}
