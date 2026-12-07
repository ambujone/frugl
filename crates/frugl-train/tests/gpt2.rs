//! GPT-2's byte-pair encoding, checked against encodings from tiktoken.

use frugl_train::Tokenizer;

/// A tokenizer with GPT-2's ids for the tokens that these tests can meet.
/// `gpt2_tokens.txt` lists every GPT-2 token, as its id and its bytes in
/// hex, that two neighbors can form while the texts below are encoded.
/// With the 256 single bytes, that makes the merges of the full vocabulary.
/// Every other id gets bytes that no text holds.
fn gpt2() -> Tokenizer {
    let mut tokens: Vec<Vec<u8>> = (0..50257u32)
        .map(|i| vec![0xff, 0xff, (i >> 8) as u8, i as u8])
        .collect();
    // GPT-2 puts the printable bytes first.
    let printable = |b: &u8| matches!(b, 33..=126 | 161..=172 | 174..=255);
    let (first, last): (Vec<u8>, Vec<u8>) = (0..=255).partition(printable);
    for (i, b) in first.into_iter().chain(last).enumerate() {
        tokens[i] = vec![b];
    }
    for line in include_str!("gpt2_tokens.txt").lines() {
        let (id, hex) = line.split_once(' ').unwrap();
        let byte = |i| u8::from_str_radix(&hex[i..i + 2], 16).unwrap();
        tokens[id.parse::<usize>().unwrap()] = (0..hex.len()).step_by(2).map(byte).collect();
    }
    tokens[50256] = b"<|endoftext|>".to_vec();
    let mut words = [0u32; 256];
    words[..4].copy_from_slice(&[20240328, 2, 50257, 50256]);
    let mut bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    for t in &tokens {
        bytes.push(t.len() as u8);
        bytes.extend_from_slice(t);
    }
    Tokenizer::parse(&bytes).unwrap()
}

#[test]
fn encodes_as_tiktoken_does() {
    let cases: [(&str, &[u32]); 8] = [
        (
            "Once upon a time, there was a little girl named Lily.",
            &[
                7454, 2402, 257, 640, 11, 612, 373, 257, 1310, 2576, 3706, 20037, 13,
            ],
        ),
        (
            "\"Don't worry, we can fix it together,\" said Timmy's mom.",
            &[
                1, 3987, 470, 5490, 11, 356, 460, 4259, 340, 1978, 553, 531, 5045, 1820, 338, 1995,
                13,
            ],
        ),
        (
            "I'm sure they've said we'll go, but you're late and he'd left.",
            &[
                40, 1101, 1654, 484, 1053, 531, 356, 1183, 467, 11, 475, 345, 821, 2739, 290, 339,
                1549, 1364, 13,
            ],
        ),
        (
            "Hello, world! 3.14159 and 1,000,000 in 2026",
            &[
                15496, 11, 995, 0, 513, 13, 1415, 19707, 290, 352, 11, 830, 11, 830, 287, 1160,
                2075,
            ],
        ),
        (
            "  two  spaces\n\nand a tab\tend  ",
            &[
                220, 734, 220, 9029, 198, 198, 392, 257, 7400, 197, 437, 220, 220,
            ],
        ),
        (
            "na\u{ef}ve caf\u{e9}, \u{65e5}\u{672c}\u{8a9e}, \u{41f}\u{440}\u{438}\u{432}\u{435}\u{442} \u{1f642}",
            &[
                2616, 38776, 40304, 11, 10545, 245, 98, 17312, 105, 45739, 252, 11, 12466, 253,
                21169, 18849, 38857, 16843, 20375, 32485,
            ],
        ),
        (
            "\u{939}\u{93f}\u{928}\u{94d}\u{926}\u{940} \u{2167} \u{bd} x\u{b2}",
            &[
                11976, 117, 11976, 123, 11976, 101, 24231, 235, 11976, 99, 24231, 222, 2343, 227,
                100, 25208, 2124, 31185,
            ],
        ),
        // The text of the end-of-text token is not that token.
        ("<|endoftext|>", &[27, 91, 437, 1659, 5239, 91, 29]),
    ];
    let tk = gpt2();
    let encoder = tk.encoder();
    for (text, want) in cases {
        let got = encoder.encode(text).unwrap();
        assert_eq!(got, want, "{text:?}");
        assert_eq!(tk.decode(&got), text);
    }
    assert_eq!(encoder.encode("").unwrap(), []);
}
