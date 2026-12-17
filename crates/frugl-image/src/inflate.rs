//! Reads zlib data, which holds the pixels of a PNG (RFC 1950 and 1951).

use crate::CUT;

const BAD: &str = "is damaged";

/// The codes of up to this many bits are found in one step.
const FAST: u32 = 9;

/// The bits of `data` and then of the parts after it, from the lowest of each
/// byte on.
struct Bits<'a> {
    data: &'a [u8],
    parts: std::slice::Iter<'a, &'a [u8]>,
    held: u64,
    count: u32,
}

impl Bits<'_> {
    /// Holds at least 32 bits if the data has them.
    fn fill(&mut self) {
        while self.count <= 56 {
            let Some((&b, rest)) = self.data.split_first() else {
                match self.parts.next() {
                    Some(data) => self.data = data,
                    None => return,
                }
                continue;
            };
            self.held |= u64::from(b) << self.count;
            self.count += 8;
            self.data = rest;
        }
    }

    fn skip(&mut self, n: u32) -> Result<(), String> {
        if n > self.count {
            return Err(CUT.into());
        }
        self.held >>= n;
        self.count -= n;
        Ok(())
    }

    /// The next `n` bits, at most 16, as a number.
    fn take(&mut self, n: u32) -> Result<usize, String> {
        self.fill();
        let v = self.held & ((1 << n) - 1);
        self.skip(n)?;
        Ok(v as usize)
    }
}

/// A Huffman code.
struct Codes {
    /// For the next [`FAST`] bits the symbol and the length of its code, or
    /// length 0 for a longer one.
    fast: Vec<(u16, u8)>,
    /// How many codes have each length, and the symbols in order.
    count: [u16; 16],
    symbols: Vec<u16>,
}

impl Codes {
    /// The code whose symbols have codes of these lengths, 0 for none.
    fn new(lengths: &[u8]) -> Result<Codes, String> {
        let mut count = [0u16; 16];
        for &n in lengths {
            count[usize::from(n)] += 1;
        }
        count[0] = 0;
        let mut left = 1i32;
        let (mut first, mut next) = ([0u16; 16], [0u16; 16]);
        let (mut code, mut at) = (0u32, 0);
        for n in 1..16 {
            left = left * 2 - i32::from(count[n]);
            if left < 0 {
                return Err(BAD.into());
            }
            first[n] = code as u16;
            next[n] = at;
            at += count[n];
            code = (code + u32::from(count[n])) << 1;
        }
        let starts = next;
        let mut symbols = vec![0; at.into()];
        let mut fast = vec![(0, 0); 1 << FAST];
        for (symbol, &n) in lengths.iter().enumerate().filter(|(_, n)| **n > 0) {
            let (k, n) = (usize::from(n), u32::from(n));
            symbols[usize::from(next[k])] = symbol as u16;
            if n <= FAST {
                let code = u32::from(first[k] + (next[k] - starts[k]));
                let reversed = code.reverse_bits() >> (32 - n);
                for i in (reversed as usize..1 << FAST).step_by(1 << n) {
                    fast[i] = (symbol as u16, n as u8);
                }
            }
            next[k] += 1;
        }
        Ok(Codes {
            fast,
            count,
            symbols,
        })
    }

    fn read(&self, bits: &mut Bits) -> Result<usize, String> {
        bits.fill();
        let (symbol, n) = self.fast[bits.held as usize & ((1 << FAST) - 1)];
        if n > 0 {
            bits.skip(n.into())?;
            return Ok(symbol.into());
        }
        // The codes of each length are numbers in a row, which start after
        // twice those of the length before.
        let (mut code, mut first, mut at) = (0, 0, 0);
        for n in 1..16 {
            code |= (bits.held >> (n - 1) & 1) as i32;
            let count = i32::from(self.count[n]);
            if code - first < count {
                bits.skip(n as u32)?;
                return Ok(self.symbols[(at + code - first) as usize].into());
            }
            at += count;
            first = (first + count) << 1;
            code <<= 1;
        }
        Err(if bits.count < 15 { CUT } else { BAD }.into())
    }
}

/// The lengths and distances that the symbols of a copy start from, and how
/// many more bits each reads.
const LENGTHS: [(u16, u8); 29] = [
    (3, 0),
    (4, 0),
    (5, 0),
    (6, 0),
    (7, 0),
    (8, 0),
    (9, 0),
    (10, 0),
    (11, 1),
    (13, 1),
    (15, 1),
    (17, 1),
    (19, 2),
    (23, 2),
    (27, 2),
    (31, 2),
    (35, 3),
    (43, 3),
    (51, 3),
    (59, 3),
    (67, 4),
    (83, 4),
    (99, 4),
    (115, 4),
    (131, 5),
    (163, 5),
    (195, 5),
    (227, 5),
    (258, 0),
];

/// Distance symbol `s`: as [`LENGTHS`], of which there is a pattern.
fn distance(s: usize) -> (usize, u32) {
    match s {
        0..4 => (s + 1, 0),
        _ => {
            let more = s / 2 - 1;
            (((2 + s % 2) << more) + 1, more as u32)
        }
    }
}

/// The most bytes that one byte of the data can stand for.
const MOST: usize = 1032;

/// The first `size` bytes that the zlib data holds which comes in `parts`.
/// Takes no memory for a size that the data is too short for.
pub fn inflate(parts: &[&[u8]], size: usize) -> Result<Vec<u8>, String> {
    let mut bits = Bits {
        data: &[],
        parts: parts.iter(),
        held: 0,
        count: 0,
    };
    let (method, flags) = (bits.take(8)?, bits.take(8)?);
    if method & 15 != 8 || !(method << 8 | flags).is_multiple_of(31) || flags & 32 != 0 {
        return Err(BAD.into());
    }
    if size / MOST > parts.iter().map(|p| p.len()).sum() {
        return Err(CUT.into());
    }
    let mut out = Vec::with_capacity(size);
    let mut last = false;
    while out.len() < size {
        if last {
            return Err(CUT.into());
        }
        last = bits.take(1)? == 1;
        match bits.take(2)? {
            0 => stored(&mut bits, &mut out, size)?,
            1 => {
                let mut lengths = [8; 288];
                lengths[144..256].fill(9);
                lengths[256..280].fill(7);
                let copies = Codes::new(&[5; 30])?;
                coded(&mut bits, &Codes::new(&lengths)?, &copies, &mut out, size)?;
            }
            2 => {
                let (symbols, copies) = codes(&mut bits)?;
                coded(&mut bits, &symbols, &copies, &mut out, size)?;
            }
            _ => return Err(BAD.into()),
        }
    }
    Ok(out)
}

/// A block of bytes as they are.
fn stored(bits: &mut Bits, out: &mut Vec<u8>, size: usize) -> Result<(), String> {
    bits.skip(bits.count % 8)?;
    let (n, check) = (bits.take(16)?, bits.take(16)?);
    if n != !check & 0xffff {
        return Err(BAD.into());
    }
    for _ in 0..n.min(size - out.len()) {
        out.push(bits.take(8)? as u8);
    }
    Ok(())
}

/// The codes that a block starts with: those of bytes and lengths, and those
/// of distances.
fn codes(bits: &mut Bits) -> Result<(Codes, Codes), String> {
    const ORDER: [usize; 19] = [
        16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15,
    ];
    let (symbols, distances) = (bits.take(5)? + 257, bits.take(5)? + 1);
    let n = bits.take(4)? + 4;
    let mut lengths = [0; 19];
    for &i in &ORDER[..n] {
        lengths[i] = bits.take(3)? as u8;
    }
    let of_lengths = Codes::new(&lengths)?;
    let mut lengths = Vec::with_capacity(symbols + distances);
    while lengths.len() < symbols + distances {
        let (length, times) = match of_lengths.read(bits)? {
            16 => {
                let before = *lengths.last().ok_or(BAD)?;
                (before, 3 + bits.take(2)?)
            }
            17 => (0, 3 + bits.take(3)?),
            18 => (0, 11 + bits.take(7)?),
            n => (n as u8, 1),
        };
        lengths.extend(std::iter::repeat_n(length, times));
    }
    if lengths.len() > symbols + distances {
        return Err(BAD.into());
    }
    let (symbols, distances) = lengths.split_at(symbols);
    Ok((Codes::new(symbols)?, Codes::new(distances)?))
}

/// The bytes and copies of a block.
fn coded(
    bits: &mut Bits,
    symbols: &Codes,
    copies: &Codes,
    out: &mut Vec<u8>,
    size: usize,
) -> Result<(), String> {
    while out.len() < size {
        match symbols.read(bits)? {
            b @ 0..256 => out.push(b as u8),
            256 => return Ok(()),
            s => {
                let &(length, more) = LENGTHS.get(s - 257).ok_or(BAD)?;
                let length = usize::from(length) + bits.take(more.into())?;
                let (back, more) = match copies.read(bits)? {
                    s @ 0..30 => distance(s),
                    _ => return Err(BAD.into()),
                };
                let back = back + bits.take(more)?;
                let start = out.len().checked_sub(back).ok_or(BAD)?;
                for i in start..start + length.min(size - out.len()) {
                    out.push(out[i]);
                }
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// What Python's zlib writes for 20 times `frugl ` at level 9, which has
    /// the fixed codes, and for `abc` at level 0.
    #[test]
    fn reads_fixed_codes_and_stored_bytes() {
        let packed = [
            120, 218, 75, 43, 42, 77, 207, 81, 72, 163, 59, 9, 0, 178, 122, 45, 1,
        ];
        let want = "frugl ".repeat(20).into_bytes();
        assert_eq!(
            inflate(&[&packed[..1], &[], &packed[1..]], 120),
            Ok(want.clone())
        );
        assert_eq!(inflate(&[&packed], 100).unwrap(), want[..100]);
        assert_eq!(inflate(&[&packed], 121), Err(CUT.into()));
        let stored = [120, 1, 1, 3, 0, 252, 255, 97, 98, 99];
        assert_eq!(inflate(&[&stored], 3), Ok(b"abc".to_vec()));
        assert_eq!(inflate(&[&stored[..9]], 3), Err(CUT.into()));
    }

    #[test]
    fn a_size_that_the_data_cannot_have_takes_no_memory() {
        assert_eq!(inflate(&[&[120, 1, 1, 3, 0]], usize::MAX), Err(CUT.into()));
    }

    #[test]
    fn the_patterns_of_distances() {
        let last: Vec<_> = [0, 3, 4, 5, 6, 29].map(distance).to_vec();
        assert_eq!(last, [(1, 0), (4, 0), (5, 1), (7, 1), (9, 2), (24_577, 13)]);
    }
}
