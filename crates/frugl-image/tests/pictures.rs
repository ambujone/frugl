//! Reads the files that `reference.py` wrote, whole and damaged.

use frugl_image::{MAX_PIXELS, Rgb, read};
use std::path::Path;

/// Each line has a file, its size, and the check sums of its pixels and of
/// those after a resize to 64x32.
const WANT: &str = include_str!("pictures.txt");

fn file(name: &str) -> Vec<u8> {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/pictures");
    std::fs::read(dir.join(name)).unwrap()
}

fn files() -> impl Iterator<Item = Vec<u8>> {
    WANT.lines().map(|l| file(l.split(' ').next().unwrap()))
}

/// The CRC-32 of zlib.
fn crc(bytes: &[u8]) -> u32 {
    !bytes.iter().fold(!0, |c, &b| {
        (0..8).fold(c ^ u32::from(b), |c, _| (c >> 1) ^ ((c & 1) * 0xedb8_8320))
    })
}

#[test]
fn has_the_pixels_of_pillow_and_torchvision() {
    let sums = |p: Rgb| {
        let (w, h, whole) = (p.width(), p.height(), crc(p.data()));
        let small = crc(p.resized(64, 32).data());
        format!("{w} {h} {whole:08x} {small:08x}")
    };
    for line in WANT.lines() {
        let (name, want) = line.split_once(' ').unwrap();
        assert_eq!(sums(read(&file(name)).unwrap()), want, "{name}");
    }
}

#[test]
fn a_cut_file_is_an_error() {
    for bytes in files() {
        for n in 0..bytes.len() {
            // Without only what comes after the pixels the picture is whole.
            if read(&bytes[..n]).is_ok() {
                assert!(n + 12 >= bytes.len(), "{n} of {}", bytes.len());
            }
        }
    }
}

/// What a damaged file gives does not matter, but it gives it.
#[test]
fn a_damaged_file_does_no_harm() {
    let mut state = 1u64;
    let mut next = |n: usize| {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1);
        (state >> 33) as usize % n
    };
    for bytes in files() {
        for _ in 0..500 {
            let mut bytes = bytes.clone();
            for _ in 0..1 + next(4) {
                let at = next(bytes.len());
                bytes[at] ^= 1 << next(8);
            }
            if bytes.starts_with(b"\x89PNG") {
                mend(&mut bytes);
            }
            let _ = read(&bytes);
        }
    }
}

/// Makes the check sums of a PNG right, so that the damage gets past them.
fn mend(bytes: &mut [u8]) {
    let mut at = 8;
    while let Some(n) = bytes.get(at..at + 4) {
        let end = at + 8 + u32::from_be_bytes(n.try_into().unwrap()) as usize;
        if bytes.len() < end + 4 {
            return;
        }
        let sum = crc(&bytes[at + 4..end]);
        bytes[end..end + 4].copy_from_slice(&sum.to_be_bytes());
        at = end + 4;
    }
}

#[test]
fn a_picture_that_is_too_large_is_refused_by_its_header() {
    let refused = |bytes: &[u8], want: &str| {
        let e = read(bytes).unwrap_err();
        assert!(e.contains(want), "{e}");
    };
    let mut png = file("alpha16-interlaced.png");
    let mut sized = |w: u32, h: u32| {
        png[16..20].copy_from_slice(&w.to_be_bytes());
        png[20..24].copy_from_slice(&h.to_be_bytes());
        mend(&mut png);
        png.clone()
    };
    refused(&sized(u32::MAX, u32::MAX), "frugl reads at most 50 million");
    refused(&sized(0, 1), "has no pixels");
    refused(&sized(MAX_PIXELS as u32, 1), "frugl reads at most");
    refused(&sized(7000, 7000), "takes 686 MB of memory to read");
    refused(&sized(4000, 4000), "is cut off");
    let mut jpeg = file("full-progressive.jpg");
    let at = jpeg.windows(2).position(|w| w == [0xff, 0xc2]).unwrap();
    jpeg[at + 5..at + 9].copy_from_slice(&[0x1b, 0x58, 0x1b, 0x58]);
    refused(&jpeg, "takes 735 MB of memory to read");
    jpeg[at + 5..at + 9].fill(0xff);
    refused(&jpeg, "frugl reads at most 50 million");
}

#[test]
fn rare_jpegs_are_refused_by_name() {
    let jpeg = file("half.jpg");
    let at = jpeg.windows(2).position(|w| w == [0xff, 0xc0]).unwrap();
    for (place, value, want) in [
        (1, 0xc3, "is of a rare kind"),
        (1, 0xc9, "is of a rare kind"),
        (4, 12, "has more than 8 bits"),
        (9, 4, "(CMYK)"),
    ] {
        let mut jpeg = jpeg.clone();
        jpeg[at + place] = value;
        let e = read(&jpeg).unwrap_err();
        assert!(e.contains(want), "{e}");
    }
}

/// A PNG of `width`x`height` pixels of colour type `kind`, from the bytes
/// of its rows, with no filters and no compression.
fn png(width: u32, height: u32, depth: u8, kind: u8, rows: &[u8]) -> Vec<u8> {
    let chunk = |kind: &[u8], data: &[u8]| {
        let mut c = [kind, data].concat();
        c.extend(crc(&c).to_be_bytes());
        [&(data.len() as u32).to_be_bytes()[..], &c].concat()
    };
    let line = rows.len() / height as usize;
    let raw: Vec<u8> = (rows.chunks(line))
        .flat_map(|r| [&[0][..], r].concat())
        .collect();
    let mut packed = vec![0x78, 1, 1];
    packed.extend((raw.len() as u16).to_le_bytes());
    packed.extend((!(raw.len() as u16)).to_le_bytes());
    packed.extend(&raw);
    let (a, b) = raw.iter().fold((1u32, 0u32), |(a, b), &v| {
        let a = (a + u32::from(v)) % 65_521;
        (a, (b + a) % 65_521)
    });
    packed.extend((b << 16 | a).to_be_bytes());
    let header = [
        &width.to_be_bytes()[..],
        &height.to_be_bytes(),
        &[depth, kind, 0, 0, 0],
    ];
    [
        &b"\x89PNG\r\n\x1a\n"[..],
        &chunk(b"IHDR", &header.concat()),
        &chunk(b"IDAT", &packed),
        &chunk(b"IEND", b""),
    ]
    .concat()
}

/// frugl keeps the high byte of a 16-bit grey sample, as it does for colour.
/// Pillow gives 255 for all above 255 there, which `reference.py` cannot
/// check.
#[test]
fn a_16_bit_grey_png_keeps_the_high_byte() {
    let rows = [0x00, 0xff, 0x01, 0x00, 0x12, 0x34, 0xff, 0xff];
    let picture = read(&png(4, 1, 16, 0, &rows)).unwrap();
    let want = [0x00, 0x01, 0x12, 0xff].map(|v| [v; 3]).concat();
    assert_eq!(picture.data(), want);
}

/// A phone photo of 12 million pixels made smaller to the about a million
/// that 1,024 tokens of Qwen 3.5 take, as torchvision makes it.
#[test]
fn a_large_picture_is_made_smaller_as_torchvision_does() {
    let (w, h) = (4000, 3000);
    // Rings that get closer from the top left, so the filter has to smooth
    // them out.
    let data = (0..h * w * 3)
        .map(|i| {
            let (x, y, c) = ((i / 3) % w, i / 3 / w, i % 3);
            ((3 * x * x + 5 * y * y + x * y + 70 * c) % 256) as u8
        })
        .collect();
    let small = Rgb::new(w, h, data).unwrap().resized(1152, 864);
    assert_eq!(format!("{:08x}", crc(small.data())), "65451b9a");
}
