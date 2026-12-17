//! The pictures that `frugl chat` shows to a model.

use frugl_train::{COptions, Device, Picture, Rgb, Vision, Weights};
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// The most tokens of a picture without `--image-tokens`, a megapixel for
/// Qwen 3.5. The model reads them all before its first word.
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_dropped_file_is_found() {
        assert_eq!(typed_path(" 'my cat.jpg' "), Path::new("my cat.jpg"));
        if cfg!(unix) {
            assert_eq!(typed_path("/no/my\\ cat.jpg"), Path::new("/no/my cat.jpg"));
        }
    }
}
