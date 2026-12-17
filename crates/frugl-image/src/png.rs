//! Reads PNG files.

use crate::exif::{self, Turn};
use crate::inflate::inflate;
use crate::{CUT, Rgb, be16, be32, check_memory, check_size};

pub const SIGNATURE: &[u8] = b"\x89PNG\r\n\x1a\n";

const BAD: &str = "is damaged";

/// What the samples of a pixel are, as the file numbers it.
#[derive(Clone, Copy, PartialEq)]
enum Colour {
    Grey = 0,
    Rgb = 2,
    Palette = 3,
    GreyAlpha = 4,
    RgbAlpha = 6,
}

struct Header {
    width: usize,
    height: usize,
    /// The bits of a sample.
    depth: usize,
    colour: Colour,
    interlaced: bool,
}

impl Header {
    fn read(b: &[u8]) -> Result<Header, String> {
        let (width, height) = (be32(b, 0)?, be32(b, 4)?);
        check_size(width, height)?;
        let &[depth, colour, method, filter, interlaced] = b.get(8..13).ok_or(BAD)? else {
            return Err(BAD.into());
        };
        let colour = match (colour, depth) {
            (0, 1 | 2 | 4 | 8 | 16) => Colour::Grey,
            (2, 8 | 16) => Colour::Rgb,
            (3, 1 | 2 | 4 | 8) => Colour::Palette,
            (4, 8 | 16) => Colour::GreyAlpha,
            (6, 8 | 16) => Colour::RgbAlpha,
            _ => return Err(BAD.into()),
        };
        if method != 0 || filter != 0 || interlaced > 1 {
            return Err(BAD.into());
        }
        Ok(Header {
            width,
            height,
            depth: depth.into(),
            colour,
            interlaced: interlaced == 1,
        })
    }

    fn bits_per_pixel(&self) -> usize {
        let samples = match self.colour {
            Colour::Grey | Colour::Palette => 1,
            Colour::GreyAlpha => 2,
            Colour::Rgb => 3,
            Colour::RgbAlpha => 4,
        };
        samples * self.depth
    }

    /// The parts that the pixels come in.
    fn passes(&self) -> Vec<Pass> {
        let pass = |(x, y, dx, dy): (usize, usize, usize, usize)| Pass {
            x,
            y,
            dx,
            dy,
            width: self.width.saturating_sub(x).div_ceil(dx),
            height: self.height.saturating_sub(y).div_ceil(dy),
        };
        if !self.interlaced {
            return vec![pass((0, 0, 1, 1))];
        }
        [
            (0, 0, 8, 8),
            (4, 0, 8, 8),
            (0, 4, 4, 8),
            (2, 0, 4, 4),
            (0, 2, 2, 4),
            (1, 0, 2, 2),
            (0, 1, 1, 2),
        ]
        .map(pass)
        .into_iter()
        .filter(|p| p.width > 0 && p.height > 0)
        .collect()
    }
}

/// Every `dx`th pixel of every `dy`th row, from column `x` of row `y` on.
struct Pass {
    x: usize,
    y: usize,
    dx: usize,
    dy: usize,
    width: usize,
    height: usize,
}

/// The picture in the PNG file `bytes` and how to turn it.
pub fn read(bytes: &[u8]) -> Result<(Rgb, Option<Turn>), String> {
    let mut header = None;
    let (mut palette, mut clear) = (&[][..], None);
    let mut packed = Vec::new();
    let mut turn = None;
    let mut at = SIGNATURE.len();
    while at < bytes.len() {
        let n = be32(bytes, at)?;
        let end = n.checked_add(at + 8).ok_or(BAD)?;
        let chunk = bytes.get(at + 4..end).ok_or(CUT)?;
        let (kind, data) = chunk.split_at(4);
        // A small letter starts the name of a chunk that can be left out.
        if kind[0].is_ascii_uppercase() && be32(bytes, end)? != crc(chunk) as usize {
            return Err(BAD.into());
        }
        match kind {
            b"IHDR" if header.is_none() => header = Some(Header::read(data)?),
            _ if header.is_none() => return Err(BAD.into()),
            b"PLTE" => palette = data,
            b"tRNS" => clear = Some(data),
            b"IDAT" => packed.push(data),
            b"eXIf" => turn = exif::turn(data),
            b"IEND" => break,
            b"IHDR" => return Err(BAD.into()),
            _ if kind[0].is_ascii_uppercase() => return Err(BAD.into()),
            _ => {}
        }
        at = end + 4;
    }
    let header = header.ok_or(CUT)?;
    if header.colour == Colour::Palette && palette.is_empty() {
        return Err(BAD.into());
    }
    let colours = Colours::new(&header, palette, clear)?;
    Ok((pixels(&header, &packed, &colours)?, turn))
}

fn crc(bytes: &[u8]) -> u32 {
    const TABLE: [u32; 256] = {
        let mut table = [0; 256];
        let mut i = 0;
        while i < 256 {
            let (mut c, mut k) = (i as u32, 0);
            while k < 8 {
                c = if c & 1 == 1 {
                    0xedb8_8320 ^ c >> 1
                } else {
                    c >> 1
                };
                k += 1;
            }
            table[i] = c;
            i += 1;
        }
        table
    };
    !bytes
        .iter()
        .fold(!0, |c, b| TABLE[(c as u8 ^ b) as usize] ^ c >> 8)
}

/// Unpacks the pixels and puts them where they belong.
fn pixels(header: &Header, packed: &[&[u8]], colours: &Colours) -> Result<Rgb, String> {
    let bits = header.bits_per_pixel();
    let row = |p: &Pass| 1 + (p.width * bits).div_ceil(8);
    let passes = header.passes();
    let size = passes.iter().map(|p| row(p) * p.height).sum();
    check_memory(header.width, header.height, size)?;
    let mut raw = inflate(packed, size)?;
    let mut data = vec![0; header.width * header.height * 3];
    let mut left = &mut raw[..];
    for p in &passes {
        let n = row(p);
        let (rows, rest) = left.split_at_mut(n * p.height);
        left = rest;
        let mut above = &vec![0; n][..];
        for (y, line) in rows.chunks_exact_mut(n).enumerate() {
            unfilter(line, above, bits.div_ceil(8))?;
            let start = ((p.y + y * p.dy) * header.width + p.x) * 3;
            let places = data[start..].chunks_mut(3 * p.dx).take(p.width);
            for (x, place) in places.enumerate() {
                place[..3].copy_from_slice(&colours.at(&line[1..], x));
            }
            above = line;
        }
    }
    Rgb::new(header.width, header.height, data)
}

/// Undoes the filter of a row, whose number is the first byte. `bpp` is the
/// bytes from a sample to the same one of the pixel before.
fn unfilter(line: &mut [u8], above: &[u8], bpp: usize) -> Result<(), String> {
    let (filter, line) = line.split_first_mut().ok_or(BAD)?;
    let above = &above[1..];
    for i in 0..line.len() {
        let left = if i < bpp { 0 } else { line[i - bpp] };
        let guess = match filter {
            0 => return Ok(()),
            1 => left,
            2 => above[i],
            3 => ((u16::from(left) + u16::from(above[i])) / 2) as u8,
            4 => {
                let corner = if i < bpp { 0 } else { above[i - bpp] };
                paeth(left, above[i], corner)
            }
            _ => return Err(BAD.into()),
        };
        line[i] = line[i].wrapping_add(guess);
    }
    Ok(())
}

/// The neighbour closest to left + above - corner.
fn paeth(left: u8, above: u8, corner: u8) -> u8 {
    let (a, b, c) = (i16::from(left), i16::from(above), i16::from(corner));
    let (da, db, dc) = ((b - c).abs(), (a - c).abs(), (a + b - 2 * c).abs());
    if da <= db && da <= dc {
        left
    } else if db <= dc {
        above
    } else {
        corner
    }
}

/// Finds the colours of the pixels in a row.
struct Colours {
    colour: Colour,
    depth: usize,
    /// The colours of a palette, on white.
    palette: Vec<[u8; 3]>,
    /// The samples of the colour that is transparent.
    clear: Option<[usize; 3]>,
}

impl Colours {
    fn new(header: &Header, palette: &[u8], clear: Option<&[u8]>) -> Result<Colours, String> {
        let mut colours = Colours {
            colour: header.colour,
            depth: header.depth,
            palette: Vec::new(),
            clear: None,
        };
        match (header.colour, clear) {
            (Colour::Palette, clear) => {
                let alpha = clear.unwrap_or_default().iter().copied();
                colours.palette = palette
                    .as_chunks()
                    .0
                    .iter()
                    .zip(alpha.chain(std::iter::repeat(255)))
                    .map(|(&c, a)| on_white(c, a))
                    .collect();
                // A sample can be more than the palette has.
                colours.palette.resize(256, [0; 3]);
            }
            (Colour::Grey, Some(b)) => colours.clear = Some([be16(b, 0)?; 3]),
            (Colour::Rgb, Some(b)) => {
                colours.clear = Some([be16(b, 0)?, be16(b, 2)?, be16(b, 4)?]);
            }
            _ => {}
        }
        Ok(colours)
    }

    /// The colour of pixel `x` of `row`.
    fn at(&self, row: &[u8], x: usize) -> [u8; 3] {
        // Sample `i` of the row, and from 0 to 255.
        let sample = |i: usize| match self.depth {
            16 => usize::from(row[2 * i]) << 8 | usize::from(row[2 * i + 1]),
            8 => row[i].into(),
            n => usize::from(row[i * n / 8]) >> (8 - n - i * n % 8) & ((1 << n) - 1),
        };
        let byte = |v: usize| match self.depth {
            16 => (v >> 8) as u8,
            n => (v * 255 / ((1 << n) - 1)) as u8,
        };
        let opaque = |samples: [usize; 3]| match self.clear {
            Some(clear) if clear == samples => [255; 3],
            _ => samples.map(byte),
        };
        match self.colour {
            Colour::Grey => opaque([sample(x); 3]),
            Colour::Rgb => opaque([0, 1, 2].map(|c| sample(3 * x + c))),
            Colour::Palette => self.palette[sample(x)],
            Colour::GreyAlpha => on_white([byte(sample(2 * x)); 3], byte(sample(2 * x + 1))),
            Colour::RgbAlpha => on_white(
                [0, 1, 2].map(|c| byte(sample(4 * x + c))),
                byte(sample(4 * x + 3)),
            ),
        }
    }
}

/// `colour` of this opacity in front of white, rounded.
fn on_white(colour: [u8; 3], alpha: u8) -> [u8; 3] {
    let a = u32::from(alpha);
    colour.map(|c| ((u32::from(c) * a + 255 * (255 - a) + 127) / 255) as u8)
}
