//! What the tests over all programs share.

use std::path::{Path, PathBuf};

/// The `.frugl` files below `dir`.
fn programs(dir: &Path, out: &mut Vec<PathBuf>) {
    for e in std::fs::read_dir(dir).unwrap().map(|e| e.unwrap().path()) {
        let name = e.file_name().unwrap().to_string_lossy();
        if e.is_dir() && name != "target" && !name.starts_with('.') {
            programs(&e, out);
        } else if name.ends_with(".frugl") {
            out.push(e);
        }
    }
}

/// Every `.frugl` file of the repo with its text.
pub fn repo() -> Vec<(PathBuf, String)> {
    let mut files = Vec::new();
    programs(
        &Path::new(env!("CARGO_MANIFEST_DIR")).join("../.."),
        &mut files,
    );
    files.sort();
    assert!(files.len() > 30, "{files:?}");
    (files.into_iter())
        .map(|p| {
            let src = std::fs::read_to_string(&p).unwrap();
            (p, src)
        })
        .collect()
}

/// Random numbers from a seed.
pub struct Rng(pub u64);

impl Rng {
    /// A number below `n`, from splitmix64.
    pub fn below(&mut self, n: u64) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        (z ^ (z >> 31)) % n
    }

    pub fn pick<'a>(&mut self, of: &[&'a str]) -> &'a str {
        of[self.below(of.len() as u64) as usize]
    }
}
