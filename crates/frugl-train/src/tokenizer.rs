//! llm.c's GPT-2 tokenizer file, which turns token ids into text.

use std::path::Path;

/// The bytes of every token of a GPT-2 vocabulary, as llm.c writes them
/// to `gpt2_tokenizer.bin`. It only decodes: frugl cannot split text into
/// BPE tokens.
#[derive(Clone, PartialEq, Debug)]
pub struct Tokenizer {
    /// The bytes of token `i`.
    pub tokens: Vec<Vec<u8>>,
    /// The end-of-text token, which comes before every document.
    pub eot: u16,
}

impl Tokenizer {
    pub fn read(path: &Path) -> Result<Tokenizer, String> {
        let err = |e: String| format!("{}: {e}", path.display());
        let bytes = std::fs::read(path).map_err(|e| err(crate::io_message(&e)))?;
        Tokenizer::parse(&bytes).map_err(err)
    }

    /// Parses the format of `write_tokenizer` in llm.c's `train_gpt2.py`: a
    /// header of 256 little-endian `u32` holding the magic number 20240328,
    /// the version and the number of tokens, then each token as one byte
    /// giving its length and that many bytes. Version 2 gives the
    /// end-of-text token in the fourth word. Version 1 has none, and
    /// llm.c takes GPT-2's 50257 tokens with end-of-text 50256.
    pub fn parse(bytes: &[u8]) -> Result<Tokenizer, String> {
        const HEADER: usize = 256 * 4;
        let Some((head, mut rest)) = bytes.split_at_checked(HEADER) else {
            return Err("too short for the header of an llm.c tokenizer file".into());
        };
        let word = |i: usize| u32::from_le_bytes(head[4 * i..][..4].try_into().unwrap());
        if word(0) != 20240328 {
            return Err(format!("not an llm.c tokenizer file (magic {})", word(0)));
        }
        let n = word(2) as usize;
        let eot = match word(1) {
            1 if n == 50257 => 50256,
            1 => return Err(format!("a version 1 tokenizer has 50257 tokens, not {n}")),
            2 => word(3) as usize,
            v => return Err(format!("unknown tokenizer file version {v}")),
        };
        if n > 1 << 16 {
            return Err(format!("{n} tokens, frugl supports at most 65536"));
        }
        if eot >= n {
            return Err(format!("end-of-text token {eot} is not below {n}"));
        }
        let mut tokens = Vec::with_capacity(n);
        for i in 0..n {
            let token = rest
                .split_first()
                .and_then(|(&len, r)| r.split_at_checked(len as usize).filter(|_| len > 0));
            let Some((token, r)) = token else {
                return Err(format!("token {i} is empty or cut off"));
            };
            tokens.push(token.to_vec());
            rest = r;
        }
        if !rest.is_empty() {
            return Err(format!("{} bytes follow the last token", rest.len()));
        }
        Ok(Tokenizer {
            tokens,
            eot: eot as u16,
        })
    }

    pub fn len(&self) -> usize {
        self.tokens.len()
    }

    pub fn is_empty(&self) -> bool {
        self.tokens.is_empty()
    }

    /// The text of `tokens`. A character can span tokens, so the bytes are
    /// joined before they are read as UTF-8, and bytes that do not form
    /// UTF-8 become U+FFFD.
    pub fn decode(&self, tokens: &[u16]) -> String {
        let bytes: Vec<u8> = tokens
            .iter()
            .flat_map(|&t| &self.tokens[t as usize])
            .copied()
            .collect();
        String::from_utf8_lossy(&bytes).into_owned()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A tokenizer file with the given header words and tokens.
    fn file(header: &[u32], tokens: &[&[u8]]) -> Vec<u8> {
        let mut words = [0u32; 256];
        words[..header.len()].copy_from_slice(header);
        let mut bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        for t in tokens {
            bytes.push(t.len() as u8);
            bytes.extend_from_slice(t);
        }
        bytes
    }

    const TOKENS: [&[u8]; 5] = [b"Once", b" upon", b" a", b"\xc3", b"\xa9<|endoftext|>"];

    #[test]
    fn decodes_tokens_and_joins_split_characters() {
        let tk = Tokenizer::parse(&file(&[20240328, 2, 5, 4], &TOKENS)).unwrap();
        assert_eq!((tk.len(), tk.eot), (5, 4));
        assert_eq!(tk.decode(&[0, 1, 2]), "Once upon a");
        assert_eq!(tk.decode(&[2, 3, 4]), " a\u{e9}<|endoftext|>");
        assert_eq!(tk.decode(&[3, 0]), "\u{fffd}Once");
    }

    #[test]
    fn version_1_is_gpt2() {
        let tokens: Vec<Vec<u8>> = (0..50257)
            .map(|i: u32| i.to_string().into_bytes())
            .collect();
        let refs: Vec<&[u8]> = tokens.iter().map(|t| t.as_slice()).collect();
        let tk = Tokenizer::parse(&file(&[20240328, 1, 50257], &refs)).unwrap();
        assert_eq!(tk.eot, 50256);
        assert_eq!(tk.decode(&[12, 50256]), "1250256");
    }

    #[test]
    fn bad_files_are_rejected() {
        let error = |bytes: Vec<u8>| Tokenizer::parse(&bytes).unwrap_err();
        let cases = [
            (vec![0; 100], "too short for the header"),
            (file(&[1234, 2, 5, 4], &TOKENS), "magic 1234"),
            (file(&[20240328, 3, 5, 4], &TOKENS), "version 3"),
            (file(&[20240328, 1, 5], &TOKENS), "has 50257 tokens, not 5"),
            (file(&[20240328, 2, 5, 5], &TOKENS), "end-of-text token 5"),
            (
                file(&[20240328, 2, 6, 4], &TOKENS),
                "token 5 is empty or cut off",
            ),
            (file(&[20240328, 2, 2, 1], &[b"a", b""]), "token 1 is empty"),
            (file(&[20240328, 2, 4, 3], &TOKENS), "15 bytes follow"),
            (file(&[20240328, 2, 70000, 0], &[]), "at most 65536"),
        ];
        for (bytes, want) in cases {
            let e = error(bytes);
            assert!(e.contains(want), "{e}");
        }
    }
}
