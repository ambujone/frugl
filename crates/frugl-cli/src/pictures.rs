//! The pictures that `frugl chat`, `frugl serve` and `frugl train` show to a
//! model.

use frugl_train::{COptions, Device, Picture, Rgb, Vision, Weights};
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// The most tokens of a picture in `frugl chat` and `frugl train` without
/// `--image-tokens`, a megapixel for Qwen 3.5. The model reads them all before
/// its first word.
pub const TOKENS: usize = 1024;

/// How the weights of the part that reads pictures are stored, as in the
/// model's files. They are small next to those of the text model.
const WEIGHTS: Weights = Weights::Bf16;

/// The part of a model that reads pictures. Its weights are in memory only
/// while it reads one.
pub struct Eyes {
    pub vision: Vision,
    /// The model file or index that has its weights.
    pub weights: PathBuf,
    /// The most tokens of a picture.
    pub most: usize,
    pub opts: COptions,
    /// Where it runs, or `None` for the interpreter.
    pub device: Option<Device>,
}

impl Eyes {
    /// The bytes of memory that reading a picture takes next to the text
    /// model: the larger of what it takes to read a file and to run the model
    /// on it. A file is not read in the memory of a CUDA GPU.
    pub fn memory(&self) -> Result<u64, String> {
        let device = self.device.unwrap_or(Device::Cpu);
        let model = self.vision.memory(self.most, device, WEIGHTS)?;
        Ok(match device {
            Device::Cuda => model,
            _ => model.max(frugl_image::MEMORY as u64),
        })
    }

    /// The bytes of the vectors of pictures that fill `tokens` tokens.
    pub fn vectors(&self, tokens: usize) -> u64 {
        match self.device {
            Some(Device::Cuda) => 0,
            _ => (tokens * self.vision.channels() * size_of::<f32>()) as u64,
        }
    }

    /// `picture` in the size that the model reads, and a note if it is
    /// smaller than the model could read it.
    pub fn fit(&self, picture: Rgb) -> Result<(Rgb, Option<String>), String> {
        let [width, height] = self.vision.size(&picture, self.most)?;
        let note =
            (self.vision.size(&picture, Vision::MOST_TOKENS)? != [width, height]).then(|| {
                format!(
                    "the picture was made smaller, from {}x{} to {width}x{height} pixels. \
                 --image-tokens N above {} keeps more of it",
                    picture.width(),
                    picture.height(),
                    self.most
                )
            });
        Ok((picture.resized(width, height), note))
    }

    /// What the text model reads for `picture`, which [`Eyes::fit`] gave.
    pub fn see(&self, picture: &Rgb) -> Result<Arc<Picture>, String> {
        let seen = match self.device {
            None => self.vision.see_interpreted::<f32>(picture, &self.weights),
            Some(device) => {
                (self.vision).see(picture, &self.weights, &self.opts, device, WEIGHTS, || {
                    eprintln!("compiling the part of the model that reads pictures...")
                })
            }
        };
        seen.map(Arc::new)
    }
}

/// Reads the picture file at `path`.
pub fn read(path: &Path) -> Result<Rgb, String> {
    let bytes = std::fs::read(path).map_err(|e| crate::file_error(path, &e))?;
    frugl_image::read(&bytes).map_err(|e| format!("{}: {e}", path.display()))
}

/// The file that the user means with `text`, typed or dropped on a terminal,
/// which puts quotes around a path or a backslash before its spaces.
pub fn typed_path(text: &str) -> PathBuf {
    let text = text.trim();
    let quoted = ['\'', '"']
        .into_iter()
        .find_map(|q| text.strip_prefix(q)?.strip_suffix(q));
    let path = PathBuf::from(quoted.unwrap_or(text));
    if quoted.is_some() || cfg!(windows) || path.exists() {
        return path;
    }
    match (text.strip_prefix("~/"), std::env::var_os("HOME")) {
        (Some(rest), Some(home)) => Path::new(&home).join(rest.replace('\\', "")),
        _ => text.replace('\\', "").into(),
    }
}

/// The bytes of the picture in the `data:` URL `url`. Nothing else is read
/// for a request: no other address and no file.
pub fn of_url(url: &str) -> Result<Vec<u8>, String> {
    const SEND: &str = "Send the picture itself as a URL like data:image/jpeg;base64,...";
    let scheme = url.split_once(':').map_or("", |(s, _)| s);
    if ["http", "https"]
        .iter()
        .any(|s| scheme.eq_ignore_ascii_case(s))
    {
        return Err(format!(
            "frugl serve fetches no pictures from the web. {SEND}"
        ));
    }
    if !scheme.eq_ignore_ascii_case("data") {
        return Err(format!("frugl serve reads no files for a request. {SEND}"));
    }
    match url.split_once(',') {
        Some((head, data)) if head.to_ascii_lowercase().ends_with(";base64") => {
            base64(data.as_bytes()).ok_or_else(|| "the picture is not valid base64".into())
        }
        _ => Err(format!("the URL of the picture has no base64 data. {SEND}")),
    }
}

/// The bytes that `text` stands for, with or without the `=` at its end.
pub fn base64(text: &[u8]) -> Option<Vec<u8>> {
    let end = text.iter().rposition(|&c| c != b'=').map_or(0, |i| i + 1);
    let (digits, padding) = text.split_at(end);
    let padded = text.len().is_multiple_of(4) && padding.len() < 3;
    if digits.len() % 4 == 1 || !(padding.is_empty() || padded) {
        return None;
    }
    let mut out = Vec::with_capacity(digits.len() / 4 * 3 + 2);
    for group in digits.chunks(4) {
        let mut bits = 0u32;
        for &c in group {
            let digit = match c {
                b'A'..=b'Z' => c - b'A',
                b'a'..=b'z' => c - b'a' + 26,
                b'0'..=b'9' => c - b'0' + 52,
                b'+' => 62,
                b'/' => 63,
                _ => return None,
            };
            bits = bits << 6 | u32::from(digit);
        }
        bits <<= 6 * (4 - group.len());
        out.extend_from_slice(&bits.to_be_bytes()[1..group.len()]);
    }
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_base64() {
        for (text, want) in [
            ("", Some("")),
            ("Zg==", Some("f")),
            ("Zm8=", Some("fo")),
            ("Zm8", Some("fo")),
            ("Zm9v", Some("foo")),
            ("Zm9vYg==", Some("foob")),
            ("Z", None),
            ("Zg=", None),
            ("====", None),
            ("Zm 8", None),
            ("Zm9v====", None),
        ] {
            let got = base64(text.as_bytes());
            assert_eq!(got.as_deref(), want.map(str::as_bytes), "{text}");
        }
        assert_eq!(base64(b"+/8A"), Some(vec![0xfb, 0xff, 0x00]));
    }

    #[test]
    fn only_data_urls_are_read() {
        assert_eq!(of_url("data:image/png;base64,Zm9v"), Ok(b"foo".to_vec()));
        assert_eq!(of_url("DATA:;BASE64,Zm9v"), Ok(b"foo".to_vec()));
        for (url, want) in [
            (
                "https://example.com/a.png",
                "fetches no pictures from the web",
            ),
            ("HTTP://127.0.0.1/a.png", "fetches no pictures from the web"),
            ("file:///etc/passwd", "reads no files for a request"),
            ("/etc/passwd", "reads no files for a request"),
            ("", "reads no files for a request"),
            ("data:image/png,abc", "has no base64 data"),
            ("data:image/png;base64,a*", "is not valid base64"),
        ] {
            let e = of_url(url).unwrap_err();
            assert!(e.contains(want), "{url}: {e}");
        }
    }

    #[test]
    fn a_dropped_file_is_found() {
        assert_eq!(typed_path(" 'my cat.jpg' "), Path::new("my cat.jpg"));
        if cfg!(unix) {
            assert_eq!(typed_path("/no/my\\ cat.jpg"), Path::new("/no/my cat.jpg"));
        }
    }
}
