//! SHA-256, the checksum that Hugging Face lists for each large file of a
//! model, as in FIPS 180-4.

use std::io::Read;
use std::path::Path;
use std::sync::mpsc::{Receiver, RecvTimeoutError};
use std::time::Duration;

const K: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
];

/// The SHA-256 of a stream of bytes, fed in pieces.
pub struct Sha256 {
    state: [u32; 8],
    /// The bytes of the block not yet hashed.
    block: [u8; 64],
    filled: usize,
    len: u64,
}

impl Sha256 {
    pub fn new() -> Sha256 {
        Sha256 {
            state: [
                0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
                0x5be0cd19,
            ],
            block: [0; 64],
            filled: 0,
            len: 0,
        }
    }

    pub fn update(&mut self, mut bytes: &[u8]) {
        self.len += bytes.len() as u64;
        if self.filled > 0 {
            let n = bytes.len().min(64 - self.filled);
            self.block[self.filled..self.filled + n].copy_from_slice(&bytes[..n]);
            self.filled += n;
            bytes = &bytes[n..];
            if self.filled < 64 {
                return;
            }
            compress(&mut self.state, &self.block);
            self.filled = 0;
        }
        let (blocks, rest) = bytes.as_chunks::<64>();
        for b in blocks {
            compress(&mut self.state, b);
        }
        self.block[..rest.len()].copy_from_slice(rest);
        self.filled = rest.len();
    }

    /// The checksum in lowercase hex, as Hugging Face lists it.
    pub fn hex(self) -> String {
        self.bytes().iter().map(|b| format!("{b:02x}")).collect()
    }

    pub fn bytes(mut self) -> [u8; 32] {
        // A bit, zeros up to the last 8 bytes of a block and the length.
        let zeros = (119 - self.filled) % 64;
        let mut end = [0; 72];
        end[0] = 0x80;
        end[1 + zeros..][..8].copy_from_slice(&(self.len * 8).to_be_bytes());
        self.update(&end[..zeros + 9]);
        let mut out = [0; 32];
        for (o, w) in out.as_chunks_mut::<4>().0.iter_mut().zip(self.state) {
            *o = w.to_be_bytes();
        }
        out
    }
}

fn compress(state: &mut [u32; 8], block: &[u8; 64]) {
    let mut w = [0u32; 64];
    for (w, c) in w.iter_mut().zip(block.as_chunks::<4>().0) {
        *w = u32::from_be_bytes(*c);
    }
    for i in 16..64 {
        let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
        let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16]
            .wrapping_add(s0)
            .wrapping_add(w[i - 7])
            .wrapping_add(s1);
    }
    let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = *state;
    for i in 0..64 {
        let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
        let ch = (e & f) ^ (!e & g);
        let t1 = h
            .wrapping_add(s1)
            .wrapping_add(ch)
            .wrapping_add(K[i])
            .wrapping_add(w[i]);
        let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
        let maj = (a & b) ^ (a & c) ^ (b & c);
        let t2 = s0.wrapping_add(maj);
        h = g;
        g = f;
        f = e;
        e = d.wrapping_add(t1);
        d = c;
        c = b;
        b = a;
        a = t1.wrapping_add(t2);
    }
    for (s, v) in state.iter_mut().zip([a, b, c, d, e, f, g, h]) {
        *s = s.wrapping_add(v);
    }
}

/// The SHA-256 of the file at `path`.
pub fn file(path: &Path) -> std::io::Result<String> {
    let mut f = std::fs::File::open(path)?;
    let mut h = Sha256::new();
    let mut buf = vec![0; 1 << 20];
    loop {
        match f.read(&mut buf)? {
            0 => return Ok(h.hex()),
            n => h.update(&buf[..n]),
        }
    }
}

/// The SHA-256 of the file at `path`, which another program still writes to its
/// end. It is whole when `whole` gives something, and `None` if that never comes.
/// A model of 250 GB takes 20 minutes to hash, which so are over when it is here.
pub fn growing(path: &Path, whole: Receiver<()>) -> std::io::Result<Option<String>> {
    let (mut f, mut h, mut over) = (None, Sha256::new(), false);
    let mut buf = vec![0; 1 << 20];
    loop {
        if f.is_none() {
            f = std::fs::File::open(path).ok();
        }
        let n = f.as_mut().map_or(Ok(0), |f| f.read(&mut buf))?;
        h.update(&buf[..n]);
        if over {
            match n {
                0 => return Ok(Some(h.hex())),
                _ => continue,
            }
        }
        let wait = Duration::from_millis(if n == 0 { 100 } else { 0 });
        match whole.recv_timeout(wait) {
            Ok(()) => over = true,
            Err(RecvTimeoutError::Timeout) => {}
            Err(RecvTimeoutError::Disconnected) => return Ok(None),
        }
    }
}

/// The SHA-256 of `text`.
pub fn text(text: &str) -> String {
    let mut h = Sha256::new();
    h.update(text.as_bytes());
    h.hex()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    fn sha(bytes: &[u8]) -> String {
        let mut h = Sha256::new();
        h.update(bytes);
        h.hex()
    }

    /// The examples of FIPS 180-4 and NIST's test vectors.
    #[test]
    fn checksums_match_the_standard() {
        assert_eq!(
            sha(b""),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            sha(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        assert_eq!(
            sha(b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"),
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
        );
        assert_eq!(
            sha(&[b'a'; 1_000_000]),
            "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0"
        );
    }

    /// A file that still grows has the checksum of the whole, and none if the
    /// download gives up.
    #[test]
    fn a_growing_file_hashes_as_the_whole() {
        let path = std::env::temp_dir().join(format!("frugl-growing-{}", std::process::id()));
        for ends in [true, false] {
            let (done, whole) = std::sync::mpsc::channel();
            let sum = std::thread::scope(|s| {
                let sum = s.spawn(|| growing(&path, whole));
                let mut f = std::fs::File::create(&path).unwrap();
                for part in [&b"ab"[..], b"c"] {
                    std::thread::sleep(Duration::from_millis(150));
                    f.write_all(part).unwrap();
                }
                match ends {
                    true => done.send(()).unwrap(),
                    false => drop(done),
                }
                sum.join().unwrap().unwrap()
            });
            assert_eq!(sum, ends.then(|| sha(b"abc")));
            std::fs::remove_file(&path).unwrap();
        }
    }

    /// Bytes fed in pieces of any size give the checksum of the whole.
    #[test]
    fn pieces_hash_as_the_whole() {
        let bytes: Vec<u8> = (0..1000u32).map(|i| (i * 7 + 3) as u8).collect();
        let whole = sha(&bytes);
        for size in [1, 3, 55, 56, 63, 64, 65, 200] {
            let mut h = Sha256::new();
            for piece in bytes.chunks(size) {
                h.update(piece);
            }
            assert_eq!(h.hex(), whole, "{size}");
        }
    }
}
