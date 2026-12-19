//! Reads JPEG files with 8 bits for each sample, baseline and progressive,
//! to the pixels that libjpeg-turbo gives.
//!
//! The inverse cosine transform and the smooth upsampling are rewritten in Rust
//! from `jidctint.c` and `jdsample.c` of libjpeg-turbo. Their license is in
//! `README.ijg` of this crate.

use crate::exif::{self, Turn};
use crate::{CUT, Rgb, be16, check_memory, check_size};

pub const SIGNATURE: &[u8] = b"\xff\xd8\xff";

const BAD: &str = "is damaged";

/// The place in a block of the coefficients in the order of the file.
const ZIGZAG: [u8; 64] = [
    0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48, 41, 34, 27, 20,
    13, 6, 7, 14, 21, 28, 35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51, 58, 59,
    52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63,
];

type Block = [i16; 64];

/// The coded bits of a scan, up to the next marker.
struct Bits<'a> {
    data: &'a [u8],
    at: usize,
    held: u64,
    count: u32,
}

impl Bits<'_> {
    /// Holds at least 32 bits if the scan has them.
    fn fill(&mut self) {
        while self.count <= 56 {
            let byte = match self.data.get(self.at..) {
                Some([0xff, 0, ..]) => {
                    self.at += 1;
                    0xff
                }
                Some([b, ..]) if *b != 0xff => *b,
                _ => return,
            };
            self.at += 1;
            self.held = self.held << 8 | u64::from(byte);
            self.count += 8;
        }
    }

    fn skip(&mut self, n: u32) -> Result<(), String> {
        self.count = self.count.checked_sub(n).ok_or(CUT)?;
        Ok(())
    }

    /// The next `n` bits, at most 16, as a number.
    fn take(&mut self, n: u32) -> Result<i32, String> {
        if self.count < n {
            self.fill();
        }
        self.skip(n)?;
        Ok((self.held >> self.count) as i32 & ((1 << n) - 1))
    }

    /// The next number, which has `n` bits. Those that start with 0 are
    /// negative.
    fn number(&mut self, n: u32) -> Result<i32, String> {
        let v = self.take(n)?;
        Ok(if n > 0 && v >> (n - 1) == 0 {
            v - (1 << n) + 1
        } else {
            v
        })
    }

    /// Goes over a restart marker, which must be number `n`.
    fn restart(&mut self, n: usize) -> Result<(), String> {
        self.count = 0;
        match self.data.get(self.at..) {
            Some(&[0xff, m, ..]) if usize::from(m) == 0xd0 + n % 8 => self.at += 2,
            Some([_, _, ..]) => return Err(BAD.into()),
            _ => return Err(CUT.into()),
        }
        Ok(())
    }
}

/// The most scans of a picture. Most files have about 10, and one with many
/// takes long to read for its size.
const MAX_SCANS: usize = 100;

/// The codes of up to this many bits are found in one step.
const FAST: u32 = 9;

/// A Huffman code.
struct Codes {
    /// For the next [`FAST`] bits the symbol and the length of its code, or
    /// length 0 for a longer one.
    fast: Vec<(u8, u8)>,
    /// For each length the end of its codes, as if they had 16 bits, and
    /// what to add to a code for the place of its symbol.
    ends: [(u32, i32); 17],
    symbols: Vec<u8>,
}

impl Codes {
    fn new(count: &[u8; 16], symbols: &[u8]) -> Result<Codes, String> {
        let mut ends = [(0, 0); 17];
        let mut fast = vec![(0, 0); 1 << FAST];
        let (mut code, mut at) = (0u32, 0);
        for n in 1..=16 {
            ends[n as usize].1 = at as i32 - code as i32;
            for _ in 0..count[n as usize - 1] {
                if code >> n != 0 {
                    return Err(BAD.into());
                }
                if n <= FAST {
                    let start = (code << (FAST - n)) as usize;
                    fast[start..start + (1 << (FAST - n))].fill((symbols[at], n as u8));
                }
                code += 1;
                at += 1;
            }
            ends[n as usize].0 = code << (16 - n);
            code <<= 1;
        }
        Ok(Codes {
            fast,
            ends,
            symbols: symbols.to_vec(),
        })
    }

    fn read(&self, bits: &mut Bits) -> Result<u8, String> {
        if bits.count < 16 {
            bits.fill();
        }
        let next = match bits.count {
            n @ 16.. => bits.held >> (n - 16),
            n => bits.held << (16 - n),
        } as u32
            & 0xffff;
        let (symbol, n) = self.fast[(next >> (16 - FAST)) as usize];
        if n > 0 {
            bits.skip(n.into())?;
            return Ok(symbol);
        }
        for n in FAST + 1..=16 {
            let (end, shift) = self.ends[n as usize];
            if next < end {
                bits.skip(n)?;
                return Ok(self.symbols[((next >> (16 - n)) as i32 + shift) as usize]);
            }
        }
        Err(if bits.count < 16 { CUT } else { BAD }.into())
    }
}

/// The tables that the scans after them use.
#[derive(Default)]
struct Tables {
    /// By what to multiply the coefficients, in the order of a block.
    scales: [Option<[u16; 64]>; 4],
    dc: [Option<Codes>; 4],
    ac: [Option<Codes>; 4],
}

impl Tables {
    fn read_scales(&mut self, mut b: &[u8]) -> Result<(), String> {
        while let Some((&head, rest)) = b.split_first() {
            let wide = usize::from(head >> 4 != 0);
            let table = self.scales.get_mut(usize::from(head & 15)).ok_or(BAD)?;
            let values = rest.get(..64 << wide).ok_or(BAD)?;
            let mut scales = [0; 64];
            for (i, &place) in ZIGZAG.iter().enumerate() {
                scales[usize::from(place)] = match wide {
                    0 => values[i].into(),
                    _ => be16(values, 2 * i)? as u16,
                };
            }
            *table = Some(scales);
            b = &rest[64 << wide..];
        }
        Ok(())
    }

    fn read_codes(&mut self, mut b: &[u8]) -> Result<(), String> {
        while let Some((&head, rest)) = b.split_first() {
            let tables = match head >> 4 {
                0 => &mut self.dc,
                1 => &mut self.ac,
                _ => return Err(BAD.into()),
            };
            let table = tables.get_mut(usize::from(head & 15)).ok_or(BAD)?;
            let (count, rest) = rest.split_first_chunk().ok_or(BAD)?;
            let n = count.iter().map(|&n| usize::from(n)).sum();
            *table = Some(Codes::new(count, rest.get(..n).ok_or(BAD)?)?);
            b = &rest[n..];
        }
        Ok(())
    }
}

/// One of the colours of the picture, which may have fewer samples.
struct Component {
    id: u8,
    /// The blocks in a unit of a scan with all the colours.
    across: usize,
    down: usize,
    /// The table of `scales`, and its values at the first scan.
    table: usize,
    scales: Option<[u16; 64]>,
    /// The samples of the picture.
    width: usize,
    height: usize,
    /// The blocks in a row and in a column, with those that only fill up the
    /// last units.
    blocks: (usize, usize),
    /// The coefficients of a progressive picture, and how many low bits of
    /// each are still to come.
    coefficients: Vec<Block>,
    missing: [Option<u8>; 64],
    /// The samples, 8 blocks of them in each row of blocks.
    samples: Vec<u8>,
}

struct Frame {
    width: usize,
    height: usize,
    progressive: bool,
    /// The most blocks of a colour across and down in a unit.
    across: usize,
    down: usize,
    components: Vec<Component>,
}

impl Frame {
    fn read(b: &[u8], progressive: bool) -> Result<Frame, String> {
        let &[bits, _, _, _, _, n, ref rest @ ..] = b else {
            return Err(BAD.into());
        };
        let (height, width) = (be16(b, 1)?, be16(b, 3)?);
        check_size(width, height)?;
        let what = match (bits, n) {
            (8, 1 | 3) => None,
            (8, 4) => Some("has the colours of a printer (CMYK)"),
            (8, _) => return Err(BAD.into()),
            _ => Some("has more than 8 bits for each colour"),
        };
        if let Some(what) = what {
            return Err(format!("{what}, which frugl cannot read. {AGAIN}"));
        }
        let parts = rest.as_chunks::<3>().0;
        if parts.len() != n.into() {
            return Err(BAD.into());
        }
        let factors = |p: &[u8; 3]| (usize::from(p[1] >> 4), usize::from(p[1] & 15));
        let across = parts.iter().map(|p| factors(p).0).max().unwrap_or(0);
        let down = parts.iter().map(|p| factors(p).1).max().unwrap_or(0);
        let mut components = Vec::new();
        for p in parts {
            let (h, v) = factors(p);
            if !(1..=4).contains(&h) || !(1..=4).contains(&v) || p[2] > 3 {
                return Err(BAD.into());
            }
            if across % h != 0 || down % v != 0 {
                return Err(format!("{RARE}. {AGAIN}"));
            }
            components.push(Component {
                id: p[0],
                across: h,
                down: v,
                table: p[2].into(),
                scales: None,
                width: (width * h).div_ceil(across),
                height: (height * v).div_ceil(down),
                blocks: (
                    width.div_ceil(8 * across) * h,
                    height.div_ceil(8 * down) * v,
                ),
                coefficients: Vec::new(),
                missing: [None; 64],
                samples: Vec::new(),
            });
        }
        let blocks: usize = components.iter().map(|c| c.blocks.0 * c.blocks.1).sum();
        let bytes = if progressive { 3 * 64 } else { 64 };
        check_memory(width, height, blocks * bytes)?;
        for c in &mut components {
            let n = c.blocks.0 * c.blocks.1;
            match progressive {
                true => c.coefficients = vec![[0; 64]; n],
                false => c.samples = vec![0; n * 64],
            }
        }
        Ok(Frame {
            width,
            height,
            progressive,
            across,
            down,
            components,
        })
    }
}

const AGAIN: &str = "Save it again as a JPEG or PNG";
const RARE: &str = "is of a rare kind, which frugl cannot read";

/// The picture in the JPEG file `bytes` and how to turn it.
pub fn read(bytes: &[u8]) -> Result<(Rgb, Option<Turn>), String> {
    let mut tables = Tables::default();
    let mut frame: Option<Frame> = None;
    let (mut restart, mut scans) = (0, 0);
    let (mut jfif, mut adobe, mut turn) = (false, None, None);
    let mut at = 2;
    loop {
        // The next marker. What is in front of it is skipped.
        let rest = bytes.get(at..).unwrap_or_default();
        let Some(n) = rest.windows(2).position(|w| w[0] == 0xff && w[1] != 0xff) else {
            return Err(CUT.into());
        };
        let marker = rest[n + 1];
        at += n + 2;
        if matches!(marker, 0 | 1 | 0xd0..=0xd8) {
            continue;
        }
        if marker == 0xd9 {
            break;
        }
        let n = be16(bytes, at)?;
        let data = bytes.get(at + 2..at + n.max(2)).ok_or(CUT)?;
        at += n.max(2);
        match marker {
            0xc0..=0xc2 if frame.is_none() => frame = Some(Frame::read(data, marker == 0xc2)?),
            0xc4 => tables.read_codes(data)?,
            0xc0..=0xc2 => return Err(BAD.into()),
            0xc3..=0xcf => return Err(format!("{RARE}. {AGAIN}")),
            0xdb => tables.read_scales(data)?,
            0xdd => restart = be16(data, 0)?,
            0xe0 => jfif |= data.starts_with(b"JFIF\0"),
            0xe1 if turn.is_none() => {
                turn = data.strip_prefix(b"Exif\0\0").and_then(exif::turn);
            }
            0xee if data.starts_with(b"Adobe") => adobe = data.get(11).copied().or(adobe),
            0xda => {
                let frame = frame.as_mut().ok_or(BAD)?;
                scans += 1;
                if scans > MAX_SCANS {
                    return Err(format!("{RARE}. {AGAIN}"));
                }
                at += scan(frame, &tables, data, restart, &bytes[at..])?;
                let done = |c: &Component| c.scales.is_some();
                if !frame.progressive && frame.components.iter().all(done) {
                    break;
                }
            }
            _ => {}
        }
    }
    let mut frame = frame.ok_or(CUT)?;
    for c in &mut frame.components {
        let scales = c.scales.ok_or(CUT)?;
        if frame.progressive {
            c.samples = vec![0; c.coefficients.len() * 64];
            for (i, block) in std::mem::take(&mut c.coefficients).iter().enumerate() {
                c.put(i % c.blocks.0, i / c.blocks.0, block, &scales);
            }
        }
    }
    let ids = [0, 1, 2].map(|i| frame.components.get(i).map(|c| c.id));
    let rgb = match adobe {
        _ if jfif => false,
        Some(transform) => transform == 0,
        None => ids == [Some(b'R'), Some(b'G'), Some(b'B')],
    };
    Ok((picture(&frame, rgb)?, turn))
}

fn pick(tables: &[Option<Codes>; 4], n: u8) -> Option<&Codes> {
    tables.get(usize::from(n))?.as_ref()
}

/// Which bits of which coefficients a scan has.
#[derive(Clone, Copy)]
struct Part {
    first: usize,
    last: usize,
    /// The bits of them that the scans before had, if there were any.
    refines: bool,
    /// How many low bits are left for later scans.
    low: u8,
}

/// Reads the scan with the header `head` from the start of `data`. Returns
/// how far it goes.
fn scan(
    frame: &mut Frame,
    tables: &Tables,
    head: &[u8],
    restart: usize,
    data: &[u8],
) -> Result<usize, String> {
    let (&n, rest) = head.split_first().ok_or(BAD)?;
    let n = usize::from(n);
    let (chosen, rest) = rest.split_at_checked(2 * n).ok_or(BAD)?;
    let &[first, last, bits, ..] = rest else {
        return Err(BAD.into());
    };
    let part = Part {
        first: first.into(),
        last: last.into(),
        refines: bits >> 4 != 0,
        low: bits & 15,
    };
    // The colours of the scan and their codes.
    let mut parts: Vec<(usize, Option<&Codes>, Option<&Codes>)> = Vec::new();
    for c in chosen.as_chunks::<2>().0 {
        let i = frame.components.iter().position(|f| f.id == c[0]);
        let i = i.filter(|i| parts.iter().all(|p| p.0 != *i)).ok_or(BAD)?;
        parts.push((i, pick(&tables.dc, c[1] >> 4), pick(&tables.ac, c[1] & 15)));
        let c = &mut frame.components[i];
        if frame.progressive {
            c.expect(part, bits >> 4)?;
        } else if c.scales.is_some() {
            return Err(BAD.into());
        }
        if c.scales.is_none() {
            c.scales = Some(tables.scales[c.table].ok_or(BAD)?);
        }
    }
    // A scan of one colour has its blocks row by row, without those that
    // only fill up units.
    let units = match parts[..] {
        [] => return Err(BAD.into()),
        [(i, ..)] => {
            let c = &frame.components[i];
            (c.width.div_ceil(8), c.height.div_ceil(8))
        }
        _ if frame.progressive && part.first > 0 => return Err(BAD.into()),
        _ => (
            frame.width.div_ceil(8 * frame.across),
            frame.height.div_ceil(8 * frame.down),
        ),
    };
    let alone = parts.len() == 1;
    let mut bits = Bits {
        data,
        at: 0,
        held: 0,
        count: 0,
    };
    let mut before = [0i32; 3];
    let mut blank = 0;
    for unit in 0..units.0 * units.1 {
        if restart > 0 && unit > 0 && unit % restart == 0 {
            bits.restart(unit / restart - 1)?;
            before = [0; 3];
            blank = 0;
        }
        let (x, y) = (unit % units.0, unit / units.0);
        for &(i, dc, ac) in &parts {
            let c = &mut frame.components[i];
            let (across, down) = if alone { (1, 1) } else { (c.across, c.down) };
            for k in 0..across * down {
                let (x, y) = (x * across + k % across, y * down + k / across);
                if !frame.progressive {
                    let (dc, ac) = (dc.ok_or(BAD)?, ac.ok_or(BAD)?);
                    let block = whole(&mut bits, dc, ac, &mut before[i])?;
                    let scales = c.scales.ok_or(BAD)?;
                    c.put(x, y, &block, &scales);
                    continue;
                }
                let block = &mut c.coefficients[y * c.blocks.0 + x];
                match (part.first, part.refines) {
                    (0, false) => {
                        let v = difference(&mut bits, dc.ok_or(BAD)?, &mut before[i])?;
                        block[0] = (v << part.low) as i16;
                    }
                    (0, true) => block[0] |= (bits.take(1)? << part.low) as i16,
                    (_, false) => start(&mut bits, ac.ok_or(BAD)?, part, &mut blank, block)?,
                    (_, true) => refine(&mut bits, ac.ok_or(BAD)?, part, &mut blank, block)?,
                }
            }
        }
    }
    Ok(bits.at)
}

/// The first coefficient of a block, which is coded as the difference to the
/// one `before`.
fn difference(bits: &mut Bits, dc: &Codes, before: &mut i32) -> Result<i32, String> {
    let n = dc.read(bits)?;
    if n > 15 {
        return Err(BAD.into());
    }
    *before = before.wrapping_add(bits.number(n.into())?);
    Ok(*before)
}

/// A block of a baseline picture.
fn whole(bits: &mut Bits, dc: &Codes, ac: &Codes, before: &mut i32) -> Result<Block, String> {
    let mut block = [0; 64];
    block[0] = difference(bits, dc, before)? as i16;
    let mut k = 1;
    while k < 64 {
        let symbol = ac.read(bits)?;
        let (zeros, n) = (usize::from(symbol >> 4), symbol & 15);
        if n == 0 && zeros < 15 {
            break;
        }
        k += zeros;
        if n > 0 {
            let &place = ZIGZAG.get(k).ok_or(BAD)?;
            block[usize::from(place)] = bits.number(n.into())? as i16;
        }
        k += 1;
    }
    Ok(block)
}

/// The high bits of some coefficients of a block. `blank` is how many blocks
/// from here on have none.
fn start(
    bits: &mut Bits,
    ac: &Codes,
    part: Part,
    blank: &mut i32,
    block: &mut Block,
) -> Result<(), String> {
    if *blank > 0 {
        *blank -= 1;
        return Ok(());
    }
    let mut k = part.first;
    while k <= part.last {
        let symbol = ac.read(bits)?;
        let (zeros, n) = (symbol >> 4, symbol & 15);
        if n == 0 && zeros < 15 {
            *blank = (1 << zeros) + bits.take(zeros.into())? - 1;
            break;
        }
        k += usize::from(zeros);
        if n > 0 {
            if k > part.last {
                return Err(BAD.into());
            }
            block[usize::from(ZIGZAG[k])] = (bits.number(n.into())? << part.low) as i16;
        }
        k += 1;
    }
    Ok(())
}

/// The next bit of some coefficients of a block. Between those that are zero
/// so far, each of the others has a bit of its own.
fn refine(
    bits: &mut Bits,
    ac: &Codes,
    part: Part,
    blank: &mut i32,
    block: &mut Block,
) -> Result<(), String> {
    let one = 1i16 << part.low;
    let mut k = part.first;
    while k <= part.last {
        // How many zeros to pass, and what comes after them.
        let (mut zeros, mut new) = (u8::MAX, 0);
        if *blank == 0 {
            let symbol = ac.read(bits)?;
            zeros = symbol >> 4;
            if symbol & 15 != 0 {
                new = if bits.take(1)? == 1 { one } else { -one };
            } else if zeros < 15 {
                *blank = (1 << zeros) + bits.take(zeros.into())?;
                zeros = u8::MAX;
            }
        }
        while k <= part.last {
            let c = &mut block[usize::from(ZIGZAG[k])];
            k += 1;
            if *c != 0 {
                if bits.take(1)? == 1 && *c & one == 0 {
                    *c = c.wrapping_add(if *c > 0 { one } else { -one });
                }
            } else if zeros == 0 {
                *c = new;
                new = 0;
                break;
            } else {
                zeros -= 1;
            }
        }
        if new != 0 {
            return Err(BAD.into());
        }
    }
    *blank = (*blank - 1).max(0);
    Ok(())
}

impl Component {
    /// Checks that a progressive scan follows on those before it.
    fn expect(&mut self, part: Part, high: u8) -> Result<(), String> {
        let ends = if part.first == 0 {
            0..=0
        } else {
            part.first..=63
        };
        if !ends.contains(&part.last) || part.low > 13 {
            return Err(BAD.into());
        }
        for missing in &mut self.missing[part.first..=part.last] {
            let follows = match *missing {
                None => !part.refines,
                Some(low) => part.refines && low == high && low == part.low + 1,
            };
            if !follows {
                return Err(BAD.into());
            }
            *missing = Some(part.low);
        }
        Ok(())
    }

    /// Puts the samples of block `x` of row `y` in their place.
    fn put(&mut self, x: usize, y: usize, block: &Block, scales: &[u16; 64]) {
        let row = self.blocks.0 * 8;
        let start = y * 8 * row + x * 8;
        let lines = self.samples[start..].chunks_mut(row);
        for (line, samples) in lines.zip(samples(block, scales)) {
            line[..8].copy_from_slice(&samples);
        }
    }

    /// Row `y` of the picture, with every sample taken for `across` pixels
    /// and `down` rows. Where that is 2, the samples next to it have a part
    /// in it, as in libjpeg.
    fn row(&self, y: usize, across: usize, down: usize, out: &mut [u8]) {
        let line = |y: usize| &self.samples[y * self.blocks.0 * 8..][..self.width];
        let near = line(y / down);
        // The row on the other side of the pixels.
        let far = line(
            match y % 2 {
                0 => (y / 2).saturating_sub(1),
                _ => (y / 2 + 1).min(self.height - 1),
            }
            .min(self.height - 1),
        );
        let last = self.width - 1;
        let sides = |i: usize| (i.saturating_sub(1), (i + 1).min(last));
        match (across, down) {
            (1, 1) => out[..self.width].copy_from_slice(near),
            (1, 2) => {
                for (out, (&n, &f)) in out.iter_mut().zip(near.iter().zip(far)) {
                    *out = ((u16::from(n) * 3 + u16::from(f) + 1 + (y % 2) as u16) >> 2) as u8;
                }
            }
            (2, 1) if last > 1 => {
                let at = |i: usize| u16::from(near[i]);
                let pairs = out.as_chunks_mut::<2>().0;
                for (i, out) in pairs.iter_mut().take(self.width).enumerate() {
                    let (left, right) = sides(i);
                    out[0] = ((at(i) * 3 + at(left) + 1) >> 2) as u8;
                    out[1] = ((at(i) * 3 + at(right) + 2) >> 2) as u8;
                }
            }
            (2, 2) if last > 1 => {
                let at = |i: usize| u16::from(near[i]) * 3 + u16::from(far[i]);
                let pairs = out.as_chunks_mut::<2>().0;
                for (i, out) in pairs.iter_mut().take(self.width).enumerate() {
                    let (left, right) = sides(i);
                    out[0] = ((at(i) * 3 + at(left) + 8) >> 4) as u8;
                    out[1] = ((at(i) * 3 + at(right) + 7) >> 4) as u8;
                }
            }
            _ => {
                for (out, &v) in out.chunks_exact_mut(across).zip(near) {
                    out.fill(v);
                }
            }
        }
    }
}

/// The samples of a block: the inverse cosine transform with the rounding of
/// `jpeg_idct_islow` in libjpeg, which is by Loeffler, Ligtenberg and
/// Moschytz.
fn samples(block: &Block, scales: &[u16; 64]) -> [[u8; 8]; 8] {
    let mut v = [0i64; 64];
    for (v, (&c, &s)) in v.iter_mut().zip(block.iter().zip(scales)) {
        *v = i64::from(c) * i64::from(s);
    }
    for x in 0..8 {
        let column = [0, 1, 2, 3, 4, 5, 6, 7].map(|y| v[y * 8 + x]);
        for (y, s) in transform(column, 11).into_iter().enumerate() {
            v[y * 8 + x] = s;
        }
    }
    let rows = v.as_chunks::<8>().0;
    [0, 1, 2, 3, 4, 5, 6, 7].map(|y| transform(rows[y], 18).map(|s| (s + 128).clamp(0, 255) as u8))
}

/// The transform of 8 values, without the last `shift` bits.
fn transform(v: [i64; 8], shift: u32) -> [i64; 8] {
    if v[1..] == [0; 7] {
        return [((v[0] << 13) + (1 << (shift - 1))) >> shift; 8];
    }
    let z = (v[2] + v[6]) * 4433;
    let (a, b) = (z - v[6] * 15137, z + v[2] * 6270);
    let (c, d) = ((v[0] + v[4]) << 13, (v[0] - v[4]) << 13);
    let even = [c + b, d + a, d - a, c - b];

    let z = (v[7] + v[3] + v[5] + v[1]) * 9633;
    let (z1, z2) = ((v[7] + v[1]) * -7373, (v[5] + v[3]) * -20995);
    let (z3, z4) = ((v[7] + v[3]) * -16069 + z, (v[5] + v[1]) * -3196 + z);
    let odd = [
        v[1] * 12299 + z1 + z4,
        v[3] * 25172 + z2 + z3,
        v[5] * 16819 + z2 + z4,
        v[7] * 2446 + z1 + z3,
    ];
    let half = 1 << (shift - 1);
    let at = |i: usize| (even[i] + odd[i] + half) >> shift;
    let mirrored = |i: usize| (even[i] - odd[i] + half) >> shift;
    [
        at(0),
        at(1),
        at(2),
        at(3),
        mirrored(3),
        mirrored(2),
        mirrored(1),
        mirrored(0),
    ]
}

/// The pixels of all the colours together. They are red, green and blue if
/// `rgb` is set. Otherwise they are the brightness, and how blue and how red
/// it is.
fn picture(frame: &Frame, rgb: bool) -> Result<Rgb, String> {
    let (width, height) = (frame.width, frame.height);
    let mut data = Vec::with_capacity(width * height * 3);
    // Room for the pixels that the last samples of a row have too many.
    let mut lines = vec![vec![0; width + 4]; frame.components.len()];
    for y in 0..height {
        for (c, line) in frame.components.iter().zip(&mut lines) {
            c.row(y, frame.across / c.across, frame.down / c.down, line);
        }
        match &lines[..] {
            [a, b, c] => {
                let colours = a.iter().zip(b).zip(c).take(width);
                data.extend(colours.flat_map(|((&a, &b), &c)| match rgb {
                    true => [a, b, c],
                    false => colour(a, b, c),
                }));
            }
            lines => data.extend(lines[0][..width].iter().flat_map(|&v| [v; 3])),
        }
    }
    Rgb::new(width, height, data)
}

/// Red, green and blue from the brightness and how blue and red it is.
fn colour(y: u8, blue: u8, red: u8) -> [u8; 3] {
    let (y, b, r) = (i32::from(y), i32::from(blue) - 128, i32::from(red) - 128);
    const HALF: i32 = 1 << 15;
    [
        y + ((91_881 * r + HALF) >> 16),
        y + ((-22_554 * b - 46_802 * r + HALF) >> 16),
        y + ((116_130 * b + HALF) >> 16),
    ]
    .map(|v| v.clamp(0, 255) as u8)
}
