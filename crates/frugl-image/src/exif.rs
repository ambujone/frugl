//! The way up of a picture. Phones store a photo as the sensor saw it and
//! say in its EXIF data how to turn it.

use crate::Rgb;

/// How to turn a picture, from 1 to 8 as EXIF numbers it. 1 is as it is.
pub type Turn = u8;

/// The turn that the EXIF data `tiff` gives, if it can be read.
pub fn turn(tiff: &[u8]) -> Option<Turn> {
    let little = match tiff.first_chunk()? {
        b"II*\0" => true,
        b"MM\0*" => false,
        _ => return None,
    };
    let u16 = |at: usize| {
        let b = *tiff.get(at..)?.first_chunk()?;
        Some(match little {
            true => u16::from_le_bytes(b),
            false => u16::from_be_bytes(b),
        })
    };
    let b = *tiff.get(4..)?.first_chunk()?;
    let start = match little {
        true => u32::from_le_bytes(b),
        false => u32::from_be_bytes(b),
    } as usize;
    // Entries of 12 bytes: the tag, the type, how many and the value.
    for i in 0..u16(start)?.into() {
        let entry = start.checked_add(2 + 12 * i)?;
        if u16(entry)? == 0x112 {
            let turn = u16(entry + 8)?;
            return (u16(entry + 2)? == 3 && (1..=8).contains(&turn)).then_some(turn as Turn);
        }
    }
    None
}

/// `p` turned by `turn`.
pub fn upright(p: Rgb, turn: Option<Turn>) -> Rgb {
    let turn = turn.unwrap_or(1);
    if turn == 1 {
        return p;
    }
    let (w, h) = (p.width, p.height);
    let (width, height) = if turn < 5 { (w, h) } else { (h, w) };
    let mut data = Vec::with_capacity(p.data.len());
    for y in 0..height {
        for x in 0..width {
            let (x, y) = match turn {
                2 => (w - 1 - x, y),
                3 => (w - 1 - x, h - 1 - y),
                4 => (x, h - 1 - y),
                5 => (y, x),
                6 => (y, h - 1 - x),
                7 => (w - 1 - y, h - 1 - x),
                _ => (w - 1 - y, x),
            };
            data.extend_from_slice(&p.data[(y * w + x) * 3..][..3]);
        }
    }
    Rgb {
        width,
        height,
        data,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn finds_the_turn() {
        let little = b"II*\0\x08\0\0\0\x02\0\x00\x01\x03\0\x01\0\0\0\x05\0\0\0\x12\x01\x03\0\x01\0\0\0\x06\0\0\0";
        assert_eq!(turn(little), Some(6));
        let big = b"MM\0*\0\0\0\x08\0\x01\x01\x12\0\x03\0\0\0\x01\0\x08\0\0";
        assert_eq!(turn(big), Some(8));
        for n in 0..little.len() - 2 {
            assert_eq!(turn(&little[..n]), None);
        }
        assert_eq!(turn(b"II*\0\xff\xff\xff\xff"), None);
    }

    /// The corners of a picture of 3 by 2 pixels after each turn.
    #[test]
    fn turns_as_exif_says() {
        let p = Rgb::new(3, 2, (0..6).flat_map(|i| [i; 3]).collect()).unwrap();
        for (turn, want) in [
            (1, [0, 1, 2, 3, 4, 5]),
            (2, [2, 1, 0, 5, 4, 3]),
            (3, [5, 4, 3, 2, 1, 0]),
            (4, [3, 4, 5, 0, 1, 2]),
            (5, [0, 3, 1, 4, 2, 5]),
            (6, [3, 0, 4, 1, 5, 2]),
            (7, [5, 2, 4, 1, 3, 0]),
            (8, [2, 5, 1, 4, 0, 3]),
        ] {
            let t = upright(p.clone(), Some(turn));
            assert_eq!(t.width, if turn < 5 { 3 } else { 2 });
            let got: Vec<u8> = t.data.iter().step_by(3).copied().collect();
            assert_eq!(got, want, "{turn}");
        }
    }
}
