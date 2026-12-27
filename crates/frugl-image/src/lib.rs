//! Reads the pictures that a model is asked about: PNG and JPEG files, the
//! right way up, as rows of red, green and blue.
//!
//! The files may come from anyone, so nothing in them is trusted. There is
//! no unsafe code. The size of a picture is checked against [`MAX_PIXELS`]
//! and [`MEMORY`] before memory is taken for it. A file that is cut off or
//! damaged gives an error.
//!
//! The pixels are those that Pillow gives, which transformers reads pictures
//! with, but for 16-bit grey: Pillow gives 255 for every value above 255 and
//! frugl keeps the high byte, as for the other 16-bit PNGs.

#![forbid(unsafe_code)]

mod exif;
pub mod inflate;
mod jpeg;
mod png;
mod resize;

/// The most pixels of a picture. The large photos of phones have 49 million.
pub const MAX_PIXELS: usize = 50_000_000;

/// The most bytes that [`read`] takes in all, next to the file. Turning a
/// picture takes its bytes once more.
pub const MEMORY: usize = 9 * MAX_PIXELS;

/// The most pixels on a side, which is the most that a JPEG can have.
const MAX_SIDE: usize = 65_535;

/// The pixels of a picture: red, green and blue from 0 to 255 for each, row
/// by row from the top left.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Rgb {
    width: usize,
    height: usize,
    data: Vec<u8>,
}

impl Rgb {
    pub fn new(width: usize, height: usize, data: Vec<u8>) -> Result<Rgb, String> {
        let bytes = width.checked_mul(height).and_then(|n| n.checked_mul(3));
        if bytes != Some(data.len()) {
            return Err(format!(
                "a picture of {width}x{height} pixels cannot have {} bytes",
                data.len()
            ));
        }
        Ok(Rgb {
            width,
            height,
            data,
        })
    }

    pub fn width(&self) -> usize {
        self.width
    }

    pub fn height(&self) -> usize {
        self.height
    }

    pub fn data(&self) -> &[u8] {
        &self.data
    }
}

/// Reads the PNG or JPEG file `bytes`. The picture is turned as its EXIF
/// data says. Transparency is left out, so a pixel has the colour it has
/// without it, as in transformers.
pub fn read(bytes: &[u8]) -> Result<Rgb, String> {
    let (picture, turn) = if bytes.starts_with(png::SIGNATURE) {
        png::read(bytes).map_err(|e| format!("the PNG {e}"))?
    } else if bytes.starts_with(jpeg::SIGNATURE) {
        jpeg::read(bytes).map_err(|e| format!("the JPEG {e}"))?
    } else {
        return Err(other(bytes));
    };
    Ok(exif::upright(picture, turn))
}

/// Why a file that is no PNG or JPEG is refused, by what it starts with.
fn other(bytes: &[u8]) -> String {
    let at = |i: usize, s: &[u8]| bytes.get(i..).is_some_and(|b| b.starts_with(s));
    let brand = bytes.get(8..12).filter(|_| at(4, b"ftyp"));
    let name = match brand {
        Some(b"avif" | b"avis") => "an AVIF",
        Some(b"heic" | b"heix" | b"hevc" | b"hevx" | b"heim" | b"heis" | b"mif1" | b"msf1") => {
            return "the picture is a HEIC, which frugl cannot read. Save it as a JPEG or PNG. \
                    An iPhone takes JPEGs with Settings > Camera > Formats > Most Compatible"
                .into();
        }
        Some(_) => "a video",
        None if at(0, b"RIFF") && at(8, b"WEBP") => "a WebP",
        None if at(0, b"GIF8") => "a GIF",
        None if at(0, b"BM") => "a BMP",
        None if at(0, b"II*\0") || at(0, b"MM\0*") => "a TIFF",
        None if at(0, b"%PDF") => "a PDF",
        None if bytes.is_empty() => return "the file is empty".into(),
        None => return "the file is not a picture that frugl knows. It reads JPEG and PNG".into(),
    };
    format!("the picture is {name}, which frugl cannot read. Save it as a JPEG or PNG")
}

/// Checks the size that a file gives for its picture.
fn check_size(width: usize, height: usize) -> Result<(), String> {
    if width == 0 || height == 0 {
        return Err("has no pixels".into());
    }
    if width > MAX_SIDE || height > MAX_SIDE || width * height > MAX_PIXELS {
        return Err(format!(
            "has {width}x{height} pixels, and frugl reads at most {} million. Make it smaller first",
            MAX_PIXELS / 1_000_000
        ));
    }
    Ok(())
}

/// Checks what it takes to read a picture of this size when the file unpacks
/// to `unpacked` bytes.
fn check_memory(width: usize, height: usize, unpacked: usize) -> Result<(), String> {
    let needs = unpacked + 2 * (width * height * 3);
    if needs > MEMORY {
        return Err(format!(
            "with its {width}x{height} pixels takes {} MB of memory to read, and frugl takes at \
             most {}. Make it smaller first",
            needs / 1_000_000,
            MEMORY / 1_000_000
        ));
    }
    Ok(())
}

const CUT: &str = "is cut off";
const BAD: &str = "is damaged";

/// The big-endian numbers at `at`, if the file goes that far.
fn be16(bytes: &[u8], at: usize) -> Result<usize, String> {
    match bytes.get(at..).and_then(|b| b.first_chunk()) {
        Some(&b) => Ok(u16::from_be_bytes(b).into()),
        None => Err(CUT.into()),
    }
}

fn be32(bytes: &[u8], at: usize) -> Result<usize, String> {
    Ok(be16(bytes, at)? << 16 | be16(bytes, at + 2)?)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn other_files_are_refused_by_name() {
        for (bytes, want) in [
            (&b"\0\0\0\x18ftypheic\0\0"[..], "is a HEIC"),
            (b"\0\0\0\x18ftypavif\0\0", "is an AVIF"),
            (b"\0\0\0\x18ftypisom\0\0", "is a video"),
            (b"RIFF\x10\0\0\0WEBPVP8 ", "is a WebP"),
            (b"GIF89a", "is a GIF"),
            (b"II*\0", "is a TIFF"),
            (b"%PDF-1.7", "is a PDF"),
            (b"hello", "reads JPEG and PNG"),
            (b"", "is empty"),
        ] {
            let e = read(bytes).unwrap_err();
            assert!(e.contains(want), "{e}");
        }
    }
}
