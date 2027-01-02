//! Reading the first sheet of an Excel file (.xlsx), which is a zip archive of
//! XML files: the texts of its cells, row by row.
//!
//! The file may come from anyone, so nothing in it is trusted. What it unpacks
//! to is bounded by [`ALL`], each part and the texts of the cells by [`MOST`] and
//! the number of cells by [`CELLS`].

use crate::datafile::{Quotes, Record};
use frugl_image::inflate::inflate;
use std::cell::Cell;
use std::collections::{BTreeMap, HashMap};

/// The most bytes that a part of the file may unpack to and that the texts of a
/// sheet may have. Many cells can name one long text.
pub const MOST: usize = 256 << 20;

/// The most bytes that all parts may unpack to together. Many sheets can name
/// one part.
const ALL: usize = 2 * MOST;

/// The most bytes of a part that lists the sheets or the styles.
const LIST: usize = 32 << 20;

/// The most cells of a sheet, those between two filled ones too.
pub const CELLS: usize = 20_000_000;

/// The most columns that Excel has.
const COLUMNS: usize = 16_384;

/// The most rows that Excel has.
const ROWS: usize = 1 << 20;

/// The most letters that Excel takes in a cell.
const TEXT: usize = 32_767;

/// The most sheets that are looked at for a table.
const SHEETS: usize = 100;

/// The most digits of a number such as a postcode.
const DIGITS: usize = 30;

pub const LARGE: &str = "the sheet is too large. Save the table as CSV and take that file";
const DAMAGED: &str =
    "the Excel file is damaged. Open it in Excel, save it again and take that file";

/// The sheet of an Excel file that has the table.
pub struct Sheet {
    pub name: String,
    /// The part of the file that it is.
    pub path: String,
    /// The names of the other sheets that a person sees in the file.
    pub others: Vec<String>,
    /// Its rows with something in them. The line of each is its number in Excel.
    pub records: Vec<Record>,
    /// The column of merged cells and their first and last line. Only the first
    /// cell has the value.
    pub merged: Vec<(usize, usize, usize)>,
    /// The lines of the rows that Excel hides, as a filter does.
    pub hidden: Vec<usize>,
    /// The columns that it hides.
    pub unseen: Vec<usize>,
    /// The column and the line of each text that is struck out.
    pub struck: Vec<(usize, usize)>,
    /// The column and the line of each formula without its result.
    pub open: Vec<(usize, usize)>,
}

/// The error for the cell in the column `at` of `line`, one of [`Sheet::open`].
pub fn no_result(at: usize, line: usize) -> String {
    format!(
        "the cell {}{line} has a formula without its result, because another program than Excel \
         wrote it. Open the file in Excel or LibreOffice and save it",
        letters(at)
    )
}

/// The first visible sheet of the file `bytes` that has two rows with two cells or
/// more, as the first one may only say what the file is.
pub fn read(bytes: &[u8]) -> Result<Sheet, String> {
    let zip = Zip::new(bytes)?;
    let book = zip.part("xl/workbook.xml", LIST)?.ok_or(
        "this is a Word file or another one that is no Excel table. Save the table as .xlsx or CSV",
    )?;
    let links = zip
        .part("xl/_rels/workbook.xml.rels", LIST)?
        .ok_or(DAMAGED)?;
    let files: HashMap<String, String> = (Tags(&links))
        .filter(|t| t.name == "Relationship")
        .filter_map(|t| Some((t.get("Id")?, t.get("Target")?)))
        .collect();
    let mut since_1904 = false;
    let mut sheets = Vec::new();
    for t in Tags(&book) {
        match t.name {
            "workbookPr" => {
                since_1904 = matches!(t.get("date1904").as_deref(), Some("1" | "true"));
            }
            "sheet" if matches!(t.get("state").as_deref(), None | Some("visible")) => {
                let file = t.get("id").and_then(|id| files.get(&id)).ok_or(DAMAGED)?;
                // From the folder xl or from the top of the archive.
                let path = match file.strip_prefix('/') {
                    Some(path) => path.to_string(),
                    None => format!("xl/{file}"),
                };
                sheets.push((t.get("name").unwrap_or_default(), path));
            }
            _ => {}
        }
    }
    let texts = match zip.part("xl/sharedStrings.xml", MOST)? {
        Some(xml) => shared(&xml)?,
        None => Vec::new(),
    };
    let styles = match zip.part("xl/styles.xml", LIST)? {
        Some(xml) => styles(&xml),
        None => Vec::new(),
    };
    let called: Vec<String> = sheets.iter().map(|s| s.0.clone()).collect();
    let mut first = None;
    for (i, (name, path)) in sheets.into_iter().take(SHEETS).enumerate() {
        // A chart has a sheet of its own and no cells.
        let xml = zip.part(&path, MOST)?.ok_or(DAMAGED)?;
        let mut sheet = cells(&xml, &texts, &styles, since_1904)?;
        sheet.name = name;
        sheet.path = path;
        sheet.others = called.clone();
        sheet.others.remove(i);
        let filled = |r: &&Record| r.1.iter().filter(|c| !c.trim().is_empty()).count() > 1;
        let whole = sheet.records.iter().filter(filled).nth(1).is_some();
        if whole {
            return Ok(sheet);
        }
        first.get_or_insert(sheet);
    }
    first.ok_or_else(|| "the Excel file has no sheet to read".into())
}

/// Texts for cells by their line and column. The columns of a line go up.
pub type Texts = BTreeMap<usize, Vec<(usize, String)>>;

/// The Excel file `bytes` with `texts` in cells of the sheet that [`read`] reads. All else
/// stays as it is. Fails for a cell with a formula.
pub fn put(bytes: &[u8], texts: &Texts) -> Result<Vec<u8>, String> {
    let path = read(bytes)?.path.to_lowercase();
    let zip = Zip::new(bytes)?;
    let sheet = changed(&zip.part(&path, MOST)?.ok_or(DAMAGED)?, texts)?;
    let (mut out, mut list) = (Vec::new(), Vec::new());
    for &at in &zip.list {
        let name = &bytes[at + 46..at + 46 + number(bytes, at + 28, 2).ok_or(DAMAGED)?];
        let mut head = bytes[at + 8..at + 28].to_vec();
        let (_, packed, _, from) = zip.parts[&String::from_utf8_lossy(name).to_lowercase()];
        let data = if String::from_utf8_lossy(name).to_lowercase() == path {
            let size = u32::try_from(sheet.len()).map_err(|_| LARGE)?.to_le_bytes();
            // It is not packed.
            head[2..4].fill(0);
            head[8..]
                .copy_from_slice(&[crc32(sheet.as_bytes()).to_le_bytes(), size, size].concat());
            sheet.as_bytes()
        } else {
            zip.data(from, packed).ok_or(DAMAGED)?
        };
        // The sizes are in front of the data and not behind it.
        head[0] &= !8;
        let size = (name.len() as u16).to_le_bytes();
        let from = u32::try_from(out.len()).map_err(|_| LARGE)?;
        out.extend([&b"PK\x03\x04\x14\0"[..], &head, &size, &[0; 2], name, data].concat());
        list.extend([&b"PK\x01\x02\x14\0\x14\0"[..], &head, &size, &[0; 12]].concat());
        list.extend(from.to_le_bytes());
        list.extend(name);
    }
    let at = u32::try_from(out.len()).map_err(|_| LARGE)?;
    let n = (zip.list.len() as u16).to_le_bytes();
    out.extend(&list);
    out.extend([&b"PK\x05\x06\0\0\0\0"[..], &n, &n].concat());
    out.extend((list.len() as u32).to_le_bytes());
    out.extend(at.to_le_bytes());
    out.extend([0, 0]);
    Ok(out)
}

/// The sheet `xml` with `texts` in its cells. A number in a column of numbers is one too
/// and looks like the last one there.
fn changed(xml: &str, texts: &Texts) -> Result<String, String> {
    // The place of each tag with its line and the column of its cell.
    let tags = || {
        let (mut tags, mut line, mut at, mut next) = (Tags(xml), 0, 0, 0);
        std::iter::from_fn(move || {
            let t = tags
                .next()
                .filter(|t| (t.name, t.ends) != ("sheetData", true))?;
            let end = xml.len() - tags.0.len();
            let start = xml[..end].rfind('<')?;
            if (t.name, t.ends) == ("row", false) {
                let named = t.get("r").and_then(|r| r.parse::<usize>().ok());
                line = named.filter(|r| *r <= ROWS).unwrap_or(line + 1);
                next = 0;
            } else if (t.name, t.ends) == ("c", false) {
                at = t.get("r").and_then(|place| column(&place)).unwrap_or(next);
                next = at + 1;
            }
            Some((t, start, end, line, at))
        })
    };
    // Whether the last filled cell of a column is a number, and its style.
    let mut like: HashMap<usize, (bool, Option<String>)> = HashMap::new();
    let mut cell = (false, None);
    for (t, _, _, _, at) in tags() {
        match (t.name, t.ends) {
            ("c", false) => {
                cell = (
                    matches!(t.get("t").as_deref(), None | Some("n")),
                    t.get("s"),
                )
            }
            ("v" | "t", false) if !t.text.is_empty() => {
                like.insert(at, cell.clone());
            }
            _ => {}
        }
    }
    let new = |tag: &str, (at, text): &(usize, String), line: usize, style: Option<String>| {
        let like = like.get(at).filter(|l| l.0 && is_number(text));
        let style = style.or_else(|| like?.1.clone());
        let style = style.map_or(String::new(), |s| format!(" s=\"{}\"", in_xml(&s)));
        // The names have the prefix that this file writes before each one.
        let x = tag.trim_start_matches(['<', '/']);
        let x = x
            .split_once(':')
            .map_or(String::new(), |(x, _)| format!("{x}:"));
        let head = format!("<{x}c r=\"{}{line}\"{style}", letters(*at));
        let text = in_xml(&text.chars().take(TEXT).collect::<String>());
        match like {
            _ if text.is_empty() => head + "/>",
            Some(_) => format!("{head}><{x}v>{text}</{x}v></{x}c>"),
            None => format!(
                "{head} t=\"inlineStr\"><{x}is><{x}t xml:space=\"preserve\">{text}</{x}t></{x}is></{x}c>"
            ),
        }
    };
    let (mut out, mut done) = (String::new(), 0);
    let mut left: &[(usize, String)] = &[];
    // Whether the cell is one that gets another text.
    let mut within = false;
    for (t, start, end, line, at) in tags() {
        let tag = &xml[start..end];
        match (t.name, t.ends) {
            ("row", false) if !t.whole => left = texts.get(&line).map_or(&[], |t| t),
            ("c", false) | ("row", true) => {
                let before = match t.ends {
                    true => left.len(),
                    false => left.iter().take_while(|n| n.0 < at).count(),
                };
                out += &xml[done..start];
                done = start;
                for one in left[..before].iter().filter(|n| !n.1.is_empty()) {
                    out += &new(tag, one, line, None);
                }
                left = &left[before..];
                if let Some(one) = left.first().filter(|n| !t.ends && n.0 == at) {
                    out += &new(tag, one, line, t.get("s"));
                    left = &left[1..];
                    done = end;
                    within = !t.whole;
                }
            }
            ("f", false) if within => {
                return Err(format!(
                    "the empty cell {}{line} has a formula. Delete the formulas in the empty cells \
                     of this column and take the file again",
                    letters(at)
                ));
            }
            ("c", true) if std::mem::take(&mut within) => done = end,
            _ => {}
        }
    }
    Ok(out + &xml[done..])
}

/// Whether `text` is a number and no postcode such as 01067.
fn is_number(text: &str) -> bool {
    let digits = text.strip_prefix('-').unwrap_or(text);
    let zeros = digits.len() > 1 && digits.starts_with('0') && !digits.starts_with("0.");
    digits.len() < 16
        && !zeros
        && digits.starts_with(|c: char| c.is_ascii_digit())
        && digits.bytes().all(|b| b == b'.' || b.is_ascii_digit())
        && digits.parse::<f64>().is_ok()
}

/// `text` in XML, without the characters that it cannot have.
fn in_xml(text: &str) -> String {
    let mut out = String::new();
    for c in text.chars() {
        match c {
            '&' => out += "&amp;",
            '<' => out += "&lt;",
            '>' => out += "&gt;",
            '"' => out += "&quot;",
            '\t' | '\n' => out.push(c),
            c if c < ' ' || matches!(c, '\u{fffe}' | '\u{ffff}') => {}
            c => out.push(c),
        }
    }
    out
}

/// The checksum of a zip archive.
fn crc32(bytes: &[u8]) -> u32 {
    let table: [u32; 256] = std::array::from_fn(|i| {
        (0..8).fold(i as u32, |c, _| {
            (c >> 1) ^ (0xedb8_8320 & (c & 1).wrapping_neg())
        })
    });
    !bytes.iter().fold(!0, |c, &b| {
        (c >> 8) ^ table[((c ^ u32::from(b)) & 0xff) as usize]
    })
}

/// A zip archive.
struct Zip<'a> {
    bytes: &'a [u8],
    /// The method, the packed and the unpacked size and the place of each part.
    parts: HashMap<String, (usize, usize, usize, usize)>,
    /// Where the list of the parts has each one.
    list: Vec<usize>,
    /// How many bytes the parts may still unpack to.
    left: Cell<usize>,
}

/// The number of `n` bytes at `at`, the lowest byte first.
fn number(bytes: &[u8], at: usize, n: usize) -> Option<usize> {
    let bytes = bytes.get(at..at.checked_add(n)?)?;
    Some(bytes.iter().rev().fold(0, |x, &b| x << 8 | usize::from(b)))
}

impl<'a> Zip<'a> {
    /// Reads the list of the parts, which is at the end of the file.
    fn new(bytes: &'a [u8]) -> Result<Zip<'a>, String> {
        let list = || {
            // A comment of up to 64 KiB may follow the last record.
            let from = bytes.len().saturating_sub(22 + 0xffff);
            let end = bytes[from..].windows(4).rposition(|w| w == b"PK\x05\x06")? + from;
            let (count, mut at) = (number(bytes, end + 10, 2)?, number(bytes, end + 16, 4)?);
            let (mut parts, mut list) = (HashMap::new(), Vec::new());
            for _ in 0..count {
                let get = |i, n| number(bytes, at + i, n);
                if bytes.get(at..at + 4)? != b"PK\x01\x02" {
                    return None;
                }
                let (name, more, comment) = (get(28, 2)?, get(30, 2)?, get(32, 2)?);
                let part = (get(10, 2)?, get(20, 4)?, get(24, 4)?, get(42, 4)?);
                let text = String::from_utf8_lossy(bytes.get(at + 46..at + 46 + name)?);
                parts.insert(text.to_lowercase(), part);
                list.push(at);
                at += 46 + name + more + comment;
            }
            Some((parts, list))
        };
        let (parts, list) = list().ok_or(DAMAGED)?;
        let left = Cell::new(ALL);
        Ok(Zip {
            bytes,
            parts,
            list,
            left,
        })
    }

    /// The `packed` bytes of the part at `at`.
    fn data(&self, at: usize, packed: usize) -> Option<&'a [u8]> {
        let name = number(self.bytes, at + 26, 2)?;
        let more = number(self.bytes, at + 28, 2)?;
        let start = at + 30 + name + more;
        self.bytes.get(start..start.checked_add(packed)?)
    }

    /// The text of the part `name` of at most `most` bytes, if it is there.
    fn part(&self, name: &str, most: usize) -> Result<Option<String>, String> {
        let Some(&(method, packed, size, at)) = self.parts.get(&name.to_lowercase()) else {
            return Ok(None);
        };
        let left = self.left.get().checked_sub(size);
        self.left.set(left.filter(|_| size <= most).ok_or(LARGE)?);
        let data = self.data(at, packed).ok_or(DAMAGED)?;
        let text = match method {
            0 if data.len() == size => data.to_vec(),
            // The two bytes say that what follows is packed as in a PNG file.
            8 => inflate(&[b"\x78\x01", data], size).map_err(|_| DAMAGED)?,
            _ => return Err(DAMAGED.into()),
        };
        String::from_utf8(text)
            .map(Some)
            .map_err(|_| DAMAGED.into())
    }
}

/// A tag of an XML text and the text up to the next one.
struct Tag<'a> {
    /// Without the prefix that some programs write before each name.
    name: &'a str,
    /// Whether it ends an element, as `</c>` does, and whether it is a whole
    /// one, as `<c/>` is.
    ends: bool,
    whole: bool,
    rest: &'a str,
    text: &'a str,
}

/// A name without its prefix.
fn local(name: &str) -> &str {
    name.rsplit(':').next().unwrap_or(name)
}

impl Tag<'_> {
    /// The value of the attribute `name`.
    fn get(&self, name: &str) -> Option<String> {
        let mut rest = self.rest;
        loop {
            let (key, after) = rest.split_once('=')?;
            let after = after.trim_start();
            let quote = after.chars().next().filter(|c| matches!(c, '"' | '\''))?;
            let (value, after) = after[1..].split_once(quote)?;
            if local(key.trim()) == name {
                return Some(plain(value));
            }
            rest = after;
        }
    }
}

struct Tags<'a>(&'a str);

impl<'a> Iterator for Tags<'a> {
    type Item = Tag<'a>;

    fn next(&mut self) -> Option<Tag<'a>> {
        loop {
            let (_, after) = self.0.split_once('<')?;
            if let Some(after) = after.strip_prefix("!--") {
                self.0 = after.split_once("-->")?.1;
                continue;
            }
            let (tag, after) = after.split_once('>')?;
            self.0 = after;
            if tag.starts_with(['?', '!']) {
                continue;
            }
            let ends = tag.starts_with('/');
            let tag = tag.trim_start_matches('/');
            let whole = tag.ends_with('/');
            let tag = tag.trim_end_matches('/');
            let (name, rest) = tag.split_once(char::is_whitespace).unwrap_or((tag, ""));
            return Some(Tag {
                name: local(name),
                ends,
                whole,
                rest,
                text: after.split('<').next().unwrap_or(""),
            });
        }
    }
}

/// The text `xml` with its signs in place of their names, such as `&amp;`.
fn plain(xml: &str) -> String {
    let mut parts = xml.split('&');
    let mut out = parts.next().unwrap_or("").to_string();
    for part in parts {
        let named = part.split_once(';').and_then(|(name, rest)| {
            let c = match name {
                "amp" => '&',
                "lt" => '<',
                "gt" => '>',
                "quot" => '"',
                "apos" => '\'',
                _ => {
                    let n = name.strip_prefix('#')?;
                    let n = match n.strip_prefix(['x', 'X']) {
                        Some(hex) => u32::from_str_radix(hex, 16).ok()?,
                        None => n.parse().ok()?,
                    };
                    char::from_u32(n)?
                }
            };
            Some((c, rest))
        });
        match named {
            Some((c, rest)) => {
                out.push(c);
                out.push_str(rest);
            }
            None => {
                out.push('&');
                out.push_str(part);
            }
        }
    }
    // How Excel writes the line ends of other programs.
    out.replace("_x000D_", "").replace("\r\n", "\n")
}

/// Whether the tag `t` strikes a text out.
fn strikes(t: &Tag) -> bool {
    let off = || matches!(t.get("val").as_deref(), Some("0" | "false"));
    t.name == "strike" && !t.ends && !off()
}

/// The texts that the cells name by number and whether a part of each is struck out.
/// A text with several fonts comes in parts, and Japanese may have a second one that
/// says how to read it.
fn shared(xml: &str) -> Result<Vec<(String, bool)>, String> {
    let (mut all, mut one, mut aside) = (Vec::new(), (String::new(), false), false);
    for t in Tags(xml) {
        match (t.name, t.ends) {
            ("t", false) if !aside && !t.whole => one.0 += &plain(t.text),
            _ if strikes(&t) => one.1 = true,
            ("rPh", ends) => aside = !ends,
            ("si", false) if t.whole => all.push((String::new(), false)),
            ("si", true) => all.push(std::mem::take(&mut one)),
            _ => {}
        }
        if all.len() > CELLS {
            return Err(LARGE.into());
        }
    }
    Ok(all)
}

/// What a number is.
#[derive(Clone, Copy, PartialEq, Debug)]
enum Format {
    /// It has at least so many digits after the point, as in 1.50.
    Number(usize),
    Date,
    Time,
    /// The hours of a sum of times, which can be more than a day has.
    Hours,
    /// As [`Format::Number`].
    Percent(usize),
    /// A number with zeros in front up to so many digits, such as a postcode.
    Zeros(usize),
}

/// What each style says that a number is, and whether it strikes a text out.
fn styles(xml: &str) -> Vec<(Format, bool)> {
    let mut own: HashMap<String, Format> = HashMap::new();
    let (mut all, mut within) = (Vec::new(), false);
    // Whether each font strikes its text out. Rules for colors have fonts of their own.
    let (mut fonts, mut font) = (Vec::new(), false);
    for t in Tags(xml) {
        match t.name {
            "numFmt" => {
                if let (Some(id), Some(code)) = (t.get("numFmtId"), t.get("formatCode")) {
                    own.insert(id, format_of(&code));
                }
            }
            "fonts" => font = !t.ends,
            "font" if font && !t.ends => fonts.push(false),
            _ if font && strikes(&t) => fonts.iter_mut().last().into_iter().for_each(|f| *f = true),
            "cellXfs" => within = !t.ends,
            "xf" if within && !t.ends => {
                let id = t.get("numFmtId").unwrap_or_default();
                let known = match id.parse() {
                    Ok(14..=17 | 22 | 27..=31 | 36 | 50..=58) => Format::Date,
                    Ok(18..=21 | 32..=35 | 45 | 47) => Format::Time,
                    Ok(46) => Format::Hours,
                    Ok(9) => Format::Percent(0),
                    Ok(10) => Format::Percent(2),
                    Ok(2 | 4 | 7 | 8 | 39 | 40 | 43 | 44) => Format::Number(2),
                    _ => Format::Number(0),
                };
                let font = t.get("fontId").and_then(|f| f.parse::<usize>().ok());
                let struck = font.and_then(|f| fonts.get(f).copied());
                all.push((
                    own.get(&id).copied().unwrap_or(known),
                    struck.unwrap_or(false),
                ));
            }
            _ => {}
        }
    }
    all
}

/// What the format `code` shows, such as `dd/mm/yyyy`. A text in quotes or in
/// brackets, such as a color, is no part of a date.
fn format_of(code: &str) -> Format {
    let mut letters = String::new();
    let mut until = None;
    let code = code.to_lowercase();
    if code.contains("[h") {
        return Format::Hours;
    }
    let mut chars = code.chars().collect::<Vec<_>>().into_iter();
    while let Some(c) = chars.next() {
        match (until, c) {
            (Some(end), c) if c == end => until = None,
            (Some(_), _) => {}
            (None, '"') => until = Some('"'),
            (None, '[') => until = Some(']'),
            (None, '\\' | '_' | '*') => {
                chars.next();
            }
            // What follows is for negative numbers.
            (None, ';') => break,
            (None, c) => letters.push(c),
        }
    }
    let letters = letters.replace("general", "");
    // A comma after the digits counts in thousands and an `e` moves the point.
    let zeros = letters.split_once('.').map_or(0, |(_, after)| {
        let zeros = after.chars().take_while(|c| *c == '0').count();
        let plain = !after.contains([',', 'e', '/']);
        if plain { zeros.min(DIGITS) } else { 0 }
    });
    if letters.contains(['y', 'd']) {
        Format::Date
    } else if letters.contains(['h', 's', ':']) {
        Format::Time
    } else if letters.contains('m') {
        Format::Date
    } else if letters.contains('%') {
        Format::Percent(zeros)
    } else if (2..=DIGITS).contains(&letters.len()) && letters.chars().all(|c| c == '0') {
        Format::Zeros(letters.len())
    } else {
        Format::Number(zeros)
    }
}

/// The number `value` of a cell as a person sees it. Dates count the days
/// since the end of 1899, or since 1904 in old files from a Mac.
fn shown(value: &str, format: Format, since_1904: bool) -> String {
    let Ok(n) = value.parse::<f64>() else {
        return value.to_string();
    };
    // Excel keeps 15 digits. Another program may have written all those of an account.
    if format == Format::Number(0) && value.bytes().all(|b| b.is_ascii_digit()) {
        return value.to_string();
    }
    let digits = |n: f64| match format!("{n:.14e}").parse::<f64>() {
        Ok(n) => n.to_string(),
        Err(_) => value.to_string(),
    };
    // Texts next to the number have it with these zeros too.
    let padded = |n: f64, zeros: usize| {
        let text = digits(n);
        let (_, after) = text.split_once('.').unwrap_or((&text, ""));
        let more = "0".repeat(zeros.saturating_sub(after.len()));
        let point = if after.is_empty() && zeros > 0 {
            "."
        } else {
            ""
        };
        text + point + &more
    };
    match format {
        Format::Percent(zeros) => return padded(n * 100.0, zeros) + "%",
        Format::Zeros(wide) => return format!("{:0>wide$}", digits(n)),
        Format::Number(zeros) => return padded(n, zeros),
        _ if !(0.0..2_958_466.0).contains(&n) => return digits(n),
        _ => {}
    }
    let seconds = (n * 86_400.0).round() as i64;
    let (day, seconds) = (seconds / 86_400, seconds % 86_400);
    let more = if format == Format::Hours { day * 24 } else { 0 };
    let (h, m, s) = (seconds / 3600 + more, seconds / 60 % 60, seconds % 60);
    let time = match s {
        0 => format!("{h:02}:{m:02}"),
        _ => format!("{h:02}:{m:02}:{s:02}"),
    };
    if format == Format::Hours || format == Format::Time && day == 0 {
        return time;
    }
    // Excel counts a 29 February 1900, which never was.
    let day = match since_1904 {
        true => day + 1462,
        false if day < 60 => day + 1,
        false => day,
    };
    let (y, month, d) = date(day - 25_569);
    match seconds {
        0 => format!("{y:04}-{month:02}-{d:02}"),
        _ => format!("{y:04}-{month:02}-{d:02} {time}"),
    }
}

/// The year, the month and the day that is `days` after the first of 1970, in
/// years that start in March, so that a leap day is the last one.
fn date(days: i64) -> (i64, i64, i64) {
    let days = days + 719_468;
    let (era, day) = (days.div_euclid(146_097), days.rem_euclid(146_097));
    let year = (day - day / 1460 + day / 36_524 - day / 146_096) / 365;
    let day = day - (365 * year + year / 4 - year / 100);
    let month = (5 * day + 2) / 153;
    let d = day - (153 * month + 2) / 5 + 1;
    let m = if month < 10 { month + 3 } else { month - 9 };
    (year + era * 400 + i64::from(m < 3), m, d)
}

/// The name of the column `at`, such as `AB`.
pub fn letters(at: usize) -> String {
    let last = char::from(b'A' + (at % 26) as u8);
    match at / 26 {
        0 => last.into(),
        n => letters(n - 1) + &last.to_string(),
    }
}

/// The column of a cell such as `AB12`, from 0.
fn column(place: &str) -> Option<usize> {
    let letters = place.chars().take_while(char::is_ascii_alphabetic);
    let n = letters.fold(0usize, |n, c| {
        (n * 26 + (c.to_ascii_uppercase() as usize - 'A' as usize + 1)).min(COLUMNS + 1)
    });
    (1..=COLUMNS).contains(&n).then(|| n - 1)
}

/// The first column of merged cells such as `B2:C9` and their first and last line.
fn downwards(place: &str) -> Option<(usize, usize, usize)> {
    let (from, to) = place.split_once(':')?;
    let line = |place: &str| {
        let digits = place.trim_start_matches(|c: char| c.is_ascii_alphabetic());
        digits.parse::<usize>().ok().filter(|line| *line <= ROWS)
    };
    Some((column(from)?, line(from)?, line(to)?))
}

/// The sheet `xml` without its name. Its rows are those that have a filled cell, each
/// as wide as the widest one.
fn cells(
    xml: &str,
    texts: &[(String, bool)],
    styles: &[(Format, bool)],
    since_1904: bool,
) -> Result<Sheet, String> {
    let mut rows: Vec<(usize, Vec<String>)> = Vec::new();
    let (mut line, mut row) = (0, Vec::new());
    // Where the cell is, its kind and its style.
    let usual = (Format::Number(0), false);
    let (mut at, mut kind, mut style) = (0, String::new(), usual);
    // Where a formula is whose result was not there yet.
    let (mut formula, mut open) = (false, Vec::new());
    let (mut hidden, mut hides, mut aside) = (Vec::new(), false, false);
    let (mut unseen, mut struck, mut gone) = (Vec::new(), Vec::new(), false);
    let hide = |t: &Tag| t.get("hidden").is_some_and(|h| h == "1" || h == "true");
    let (mut all, mut bytes) = (0, 0);
    let mut tags = Tags(xml);
    for t in tags.by_ref() {
        match (t.name, t.ends) {
            ("col", false) if hide(&t) => {
                let at = |name| t.get(name).and_then(|n| n.parse::<usize>().ok());
                if let (Some(from @ 1..), Some(to)) = (at("min"), at("max")) {
                    unseen.extend(from - 1..to.min(16_384));
                }
            }
            ("row", false) => {
                let named = t.get("r").and_then(|r| r.parse::<usize>().ok());
                line = named.filter(|r| *r <= ROWS).unwrap_or(line + 1);
                hides = hide(&t);
                // A damaged file may start a row before the last one ends.
                all += row.len();
                row = Vec::new();
            }
            ("row", true) => {
                let row = std::mem::take(&mut row);
                all += row.len();
                if row.iter().any(|c: &String| !c.trim().is_empty()) {
                    rows.push((line, row));
                    hidden.extend(hides.then_some(line));
                }
            }
            ("c", false) => {
                at = match t.get("r") {
                    Some(place) => column(&place).ok_or(DAMAGED)?,
                    None => row.len(),
                };
                kind = t.get("t").unwrap_or_default();
                let style_at = t.get("s").and_then(|s| s.parse::<usize>().ok());
                style = (style_at.and_then(|s| styles.get(s).copied())).unwrap_or(usual);
                if row.len() <= at {
                    row.resize(at + 1, String::new());
                }
            }
            // Excel writes an empty text as a result of the kind "str".
            ("f", false) if kind != "str" => formula = true,
            ("c", true) => {
                open.extend(std::mem::take(&mut formula).then_some((at, line)));
                struck.extend(std::mem::take(&mut gone).then_some((at, line)));
            }
            // How to say a Japanese text, as in [`shared`].
            ("rPh", ends) => aside = !ends,
            _ if strikes(&t) => gone = true,
            ("v" | "t", false) if !t.whole && !aside && at < row.len() => {
                let value = plain(t.text);
                formula &= value.is_empty();
                let before = row[at].len();
                row[at] += &match kind.as_str() {
                    "s" => {
                        let text = value.trim().parse().ok().and_then(|i: usize| texts.get(i));
                        let (text, part) = text.ok_or(DAMAGED)?;
                        gone |= *part;
                        text.clone()
                    }
                    "b" => if value == "1" { "TRUE" } else { "FALSE" }.to_string(),
                    "str" | "inlineStr" | "d" => value,
                    _ => shown(&value, style.0, since_1904),
                };
                bytes += row[at].len() - before;
                gone |= style.1 && row[at].len() > before;
            }
            // Below the rows are notes on how to print the sheet and what is merged.
            ("sheetData", true) => break,
            _ => {}
        }
        if all + row.len() > CELLS || bytes > MOST {
            return Err(LARGE.into());
        }
    }
    let merged = tags.filter(|t| t.name == "mergeCell" && !t.ends);
    let merged = merged.filter_map(|t| downwards(&t.get("ref")?)).collect();
    let filled = |r: &Vec<String>| r.iter().rposition(|c| !c.trim().is_empty());
    let wide = rows.iter().filter_map(|r| filled(&r.1)).max();
    let wide = wide.map_or(0, |w| w + 1);
    if wide * rows.len() > CELLS {
        return Err(LARGE.into());
    }
    let records = (rows.into_iter())
        .map(|(line, mut row)| {
            row.resize(wide, String::new());
            (line..=line, row, Quotes::Good)
        })
        .collect();
    Ok(Sheet {
        name: String::new(),
        path: String::new(),
        others: Vec::new(),
        records,
        merged,
        hidden,
        unseen,
        struck,
        open,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::table::{Stop, Table};

    /// Only the cells that get a text change. A number in a column of numbers is one.
    #[test]
    fn new_texts_leave_the_rest_of_the_file_alone() {
        let sheet = r#"<x:worksheet><x:sheetData><x:row r="1"><x:c r="A1" t="str"><x:v>Name</x:v></x:c></x:row>
            <x:row r="3"><x:c r="A3"><x:v>46023</x:v></x:c><x:c r="C3" s="2"><x:f>A3*2</x:f><x:v>1.50</x:v></x:c></x:row>
            <x:row r="4"><x:c r="A4" s="1"><x:v>7.0</x:v></x:c><x:c r="D4"><x:v>1</x:v></x:c></x:row>
            <x:row r="5"><x:c r="A5"/><x:c r="C5" s="3"></x:c></x:row></x:sheetData><x:mergeCells/></x:worksheet>"#;
        let new = |all: &[(usize, usize, &str)]| {
            let mut texts = Texts::new();
            for &(line, at, text) in all {
                texts.entry(line).or_default().push((at, text.into()));
            }
            texts
        };
        let texts = new(&[
            (1, 4, "Did"),
            (3, 4, ""),
            (4, 1, "a < \"b\"\nm\u{fc}ll"),
            (4, 2, "2.50"),
            (4, 4, "01067"),
            (5, 2, "3"),
            (5, 3, "=1+1"),
        ]);
        let bytes = file(sheet);
        let out = put(&bytes, &texts).unwrap();
        let rows: Vec<_> = (read(&out).unwrap().records.into_iter())
            .map(|r| r.1.join("|"))
            .collect();
        assert_eq!(
            rows,
            [
                "Name||||Did",
                "46023||1.50||",
                "1900-01-07|a < \"b\"\nm\u{fc}ll|2.50|1|01067",
                "||1900-01-03|=1+1|",
            ]
        );
        let xml = changed(sheet, &texts).unwrap();
        for same in [
            r#"<x:f>A3*2</x:f><x:v>1.50</x:v>"#,
            r#"<x:c r="A4" s="1"><x:v>7.0</x:v></x:c>"#,
            r#"<x:c r="C4" s="2"><x:v>2.50</x:v></x:c><x:c r="D4">"#,
            r#"<x:c r="C5" s="3"><x:v>3</x:v></x:c>"#,
            "</x:sheetData><x:mergeCells/></x:worksheet>",
        ] {
            assert!(xml.contains(same), "{same}: {xml}");
        }
        assert_eq!(changed(sheet, &Texts::new()).unwrap(), sheet);
        // The other parts are packed as before.
        assert!(out.windows(SHARED.len()).any(|w| w == SHARED));
        assert_eq!(crc32(b"123456789"), 0xcbf4_3926);
        let e = put(&bytes, &new(&[(3, 2, "x")])).unwrap_err();
        assert!(e.starts_with("the empty cell C3 has a formula"), "{e}");
    }

    /// A zip archive with `parts`: the name of each, its method, its size and
    /// its data.
    fn zip(parts: &[(&str, u16, usize, &[u8])]) -> Vec<u8> {
        let (mut all, mut list) = (Vec::new(), Vec::new());
        for (name, method, size, data) in parts {
            let at = all.len() as u32;
            let sizes = [data.len() as u32, *size as u32]
                .map(u32::to_le_bytes)
                .concat();
            let name_size = (name.len() as u16).to_le_bytes();
            all.extend(b"PK\x03\x04\x14\0\0\0");
            all.extend(method.to_le_bytes());
            all.extend([0; 8]);
            all.extend(&sizes);
            all.extend(name_size);
            all.extend([0; 2]);
            all.extend(name.as_bytes());
            all.extend(*data);
            list.extend(b"PK\x01\x02\x14\0\x14\0\0\0");
            list.extend(method.to_le_bytes());
            list.extend([0; 8]);
            list.extend(&sizes);
            list.extend(name_size);
            list.extend([0; 12]);
            list.extend(at.to_le_bytes());
            list.extend(name.as_bytes());
        }
        let (at, size) = (all.len() as u32, list.len() as u32);
        all.extend(list);
        all.extend(b"PK\x05\x06\0\0\0\0\0\0");
        all.extend((parts.len() as u16).to_le_bytes());
        all.extend(size.to_le_bytes());
        all.extend(at.to_le_bytes());
        all.extend([0; 2]);
        all
    }

    const BOOK: &str = r#"<x:workbook><x:sheets><x:sheet name="Old" state="hidden" r:id="a"/>
        <x:sheet name="Q1 &amp; Q2" r:id="b"/><x:sheet name="Q3" r:id="a"/></x:sheets></x:workbook>"#;
    const LINKS: &str = r#"<Relationships><Relationship Id="a" Target="worksheets/sheet1.xml"/>
        <Relationship Target='/xl/worksheets/sheet2.xml' Id='b'/></Relationships>"#;
    const STYLES: &str = r#"<styleSheet><numFmts><numFmt numFmtId="164" formatCode="[Red]0.00&quot; day&quot;"/>
        <numFmt numFmtId="165" formatCode="dd/mm/yyyy"/></numFmts><cellStyleXfs><xf numFmtId="14"/></cellStyleXfs>
        <cellXfs><xf numFmtId="0"/><xf numFmtId="165"/><xf numFmtId="164"/><xf numFmtId="22"/></cellXfs></styleSheet>"#;
    /// `Item` and `Tea & milk` in several parts, packed.
    const SHARED: &[u8] =
        b"\xb3\xb1\xaf\xc8\xcd\x51\x28\x4b\x2d\x2a\xce\xcc\xcf\xb3\x55\x32\xd4\x33\
          \x50\xb2\xb7\xb3\x29\x2e\x2e\x01\x12\x99\x76\x36\x25\x76\x9e\x25\xa9\xb9\
          \x36\xfa\x40\xae\x3e\x88\x0f\xc2\x45\x20\xe1\x90\xd4\x44\x05\x88\x70\x11\
          \x44\x44\x01\x68\x8e\x55\x71\x41\x62\x72\xaa\xad\x52\x41\x51\x6a\x71\x6a\
          \x51\x59\xaa\x92\x9d\x5a\x62\x6e\x81\xb5\x42\x6e\x66\x4e\x36\x42\x71\x40\
          \x06\xc8\x80\x0a\xa8\x00\x88\x07\x36\x5a\x1f\x64\x29\x00";

    fn file(sheet: &str) -> Vec<u8> {
        let part = |name, text: &'static str| (name, 0, text.len(), text.as_bytes());
        zip(&[
            part("xl/workbook.xml", BOOK),
            part("xl/_rels/workbook.xml.rels", LINKS),
            part("xl/styles.xml", STYLES),
            ("xl/sharedStrings.xml", 8, 143, SHARED),
            part("xl/worksheets/sheet1.xml", "<worksheet/>"),
            ("xl/worksheets/sheet2.xml", 0, sheet.len(), sheet.as_bytes()),
        ])
    }

    const SHEET: &str = r#"<worksheet><cols><col/></cols><sheetData>
        <row r="2"><c r="A2" t="s"><v>0</v></c><c r="C2" t="inlineStr"><is><t>Paid</t></is></c><c r="E2" s="1"/></row>
        <row r="3"><c r="B3"/></row>
        <row r="5"><c r="A5" t="s"><v>1</v></c><c r="B5" s="1"><v>46023</v></c><c r="C5" t="b"><v>1</v></c></row>
        <row><c><f>1/0</f><v>12.300000000000001</v></c><c s="3"><v>46023.75</v></c><c t="e"><v>#N/A</v></c><c s="2"><v>2</v></c></row>
        </sheetData><c r="A9"><v>9</v></c></worksheet>"#;

    #[test]
    fn reads_the_first_visible_sheet_as_a_person_sees_it() {
        let sheet = read(&file(SHEET)).unwrap();
        assert_eq!((&sheet.name[..], sheet.others.len()), ("Q1 & Q2", 1));
        let rows: Vec<_> = (sheet.records.iter())
            .map(|r| (*r.0.start(), r.1.join("|")))
            .collect();
        let row = |line, text: &str| (line, text.to_string());
        assert_eq!(
            rows,
            [
                row(2, "Item||Paid|"),
                row(5, "Tea & milk|2026-01-01|TRUE|"),
                row(6, "12.3|2026-01-01 18:00|#N/A|2.00"),
            ]
        );
    }

    #[test]
    fn a_long_number_keeps_its_digits() {
        let plain = |value| shown(value, Format::Number(0), false);
        assert_eq!(plain("1234567890123456"), "1234567890123456");
        assert_eq!(plain("12.300000000000001"), "12.3");
    }

    /// A row that a filter hides is read and named, and what says how to read a word
    /// is no part of it.
    #[test]
    fn hidden_rows_are_named_and_reading_aids_are_left_out() {
        let row = |i: usize, more: &str, a: &str| {
            format!(
                r#"<row r="{i}"{more}><c r="A{i}" t="inlineStr"><is>{a}</is></c><c r="B{i}"><v>{i}</v></c></row>"#
            )
        };
        let rows = [
            row(1, "", "<t>text</t>"),
            row(2, r#" hidden="1""#, "<t>a</t>"),
            row(
                3,
                "",
                r#"<t>東京</t><rPh sb="0" eb="2"><t>トウキョウ</t></rPh>"#,
            ),
            r#"<row r="4" hidden="1"/>"#.into(),
        ]
        .concat();
        let cols = r#"<cols><col min="1" max="1"/><col min="2" max="3" hidden="1"/></cols>"#;
        let xml = format!("<worksheet>{cols}<sheetData>{rows}</sheetData></worksheet>");
        let sheet = cells(&xml, &[], &[], false).unwrap();
        assert_eq!(
            (&sheet.records[2].1[0][..], sheet.hidden),
            ("東京", vec![2])
        );
        assert_eq!(sheet.unseen, [1, 2]);
    }

    /// A font strikes the whole cell out, or a part of a text has one that does.
    #[test]
    fn struck_out_rows_are_named() {
        let fonts = r#"<fonts><font><sz val="11"/></font><font><strike/></font><font><strike val="0"/></font></fonts>"#;
        let xfs = r#"<cellXfs><xf fontId="0"/><xf fontId="1"/><xf fontId="2"/></cellXfs>"#;
        // A rule for colors has a font too and styles no cell.
        let rule = "<dxfs><dxf><font><strike/></font></dxf></dxfs>";
        let styles = styles(&format!("<styleSheet>{fonts}{xfs}{rule}</styleSheet>"));
        let struck: Vec<bool> = styles.iter().map(|s| s.1).collect();
        assert_eq!(struck, [false, true, false]);
        let texts = shared(
            "<sst><si><t>a</t></si><si><r><rPr><strike/></rPr><t>old</t></r><r><t> new</t></r></si></sst>",
        );
        let row = |i: usize, style: usize, text: usize| {
            format!(r#"<row r="{i}"><c r="A{i}" s="{style}" t="s"><v>{text}</v></c></row>"#)
        };
        let rows = [
            row(1, 0, 0),
            row(2, 1, 0),
            row(3, 2, 0),
            row(4, 0, 1),
            // An empty cell shows no line.
            r#"<row r="5"><c r="A5"><v>5</v></c><c r="B5" s="1"/></row>"#.into(),
        ]
        .concat();
        let xml = format!("<worksheet><sheetData>{rows}</sheetData></worksheet>");
        let sheet = cells(&xml, &texts.unwrap(), &styles, false).unwrap();
        let struck = vec![(0, 2), (0, 4)];
        assert_eq!(
            (&sheet.records[3].1[0][..], sheet.struck),
            ("old new", struck)
        );
    }

    /// Excel shows the value in each row and keeps it in the first one.
    #[test]
    fn merged_cells_have_their_value_in_each_row() {
        let table = |names: usize, ends: &str| {
            let b = |i: usize, v: &str| format!(r#"<c r="B{i}"><v>{v}</v></c>"#);
            let row = |i: usize, more: &str| {
                format!(r#"<row r="{i}"><c r="A{i}"><v>{i}</v></c>{more}</row>"#)
            };
            let name = |c: &str, n: &str| {
                let c = format!("{c}{names}");
                format!(r#"<c r="{c}" t="inlineStr"><is><t>{n}</t></is></c>"#)
            };
            let rows = [
                format!(
                    r#"<row r="{names}">{}{}</row>"#,
                    name("A", "nr"),
                    name("B", "city")
                ),
                row(3, &b(3, "70")),
                row(4, r#"<c r="B4"/>"#),
                row(5, ""),
                row(7, &b(7, "80")),
                row(8, ""),
            ];
            let merged = r#"<mergeCells><mergeCell ref="B3:B6"/><mergeCell ref="B7:C7"/>"#;
            let xml = format!("<sheetData>{}</sheetData>{merged}{ends}", rows.concat());
            let sheet = cells(&xml, &[], &[], false)?;
            match Table::of_sheet(sheet) {
                Ok(t) => Ok(t.rows.iter().map(|r| r.1.join(",")).collect::<Vec<_>>()),
                Err(Stop::Line(_, e)) => Err(e),
                Err(_) => panic!("no table"),
            }
        };
        let want = ["3,70", "4,70", "5,70", "7,80", "8,"];
        assert_eq!(table(1, "").unwrap(), want);
        // The names of the columns can be merged with an empty line below them.
        assert_eq!(table(2, r#"<mergeCell ref="B2:B3"/>"#).unwrap(), want);
        assert_eq!(table(2, r#"<mergeCell ref="B2:B8"/>"#).unwrap(), want);
        for odd in ["B1", "B1:B", "1:2", "B1:B9999999"] {
            assert_eq!(downwards(odd), None, "{odd}");
        }
        let many = r#"<mergeCell ref="B3:B1048576"/>"#.repeat(20);
        assert_eq!(table(1, &many).unwrap_err(), LARGE);
    }

    /// Its cell would be empty in the table.
    #[test]
    fn a_formula_without_a_result_is_an_error() {
        let row = |cell: &str| {
            let xml = format!(r#"<row r="7"><c r="A7"><v>1</v></c>{cell}</row>"#);
            let Sheet {
                records: rows,
                open,
                ..
            } = cells(&xml, &[], &[], false).unwrap();
            (rows[0].1.join(","), open)
        };
        for cell in [
            r#"<c r="C7"><f>1+1</f><v></v></c>"#,
            r#"<c r="C7"><f>1+1</f><v/></c>"#,
            r#"<c r="C7"><f>1+1</f></c>"#,
        ] {
            assert_eq!(row(cell), ("1".into(), vec![(2, 7)]));
        }
        for (cell, want) in [
            (r#"<c r="B7"><f>1+1</f><v>2</v></c>"#, "1,2"),
            (
                r#"<c r="B7" t="str"><f>""</f><v></v></c><c r="C7"><v>3</v></c>"#,
                "1,,3",
            ),
        ] {
            assert_eq!(row(cell), (want.into(), vec![]));
        }
        // It is one for a column that is read and for one that says which rows are good.
        let names = ["text", "length", "Accepted?"].map(String::from);
        let results = |at: usize, read: &[usize]| Table::results(&names, &[(at, 7)], read);
        assert_eq!(results(1, &[0]), Ok(()));
        let e = results(0, &[0]).unwrap_err();
        assert!(e.starts_with("the cell A7 has a formula without"), "{e}");
        assert!(results(2, &[0]).unwrap_err().starts_with("the cell C7 "));
        assert_eq!(letters(27), "AB");
    }

    /// The file may come from anyone.
    #[test]
    fn a_damaged_file_is_an_error() {
        let whole = file(SHEET);
        // The last two bytes are the length of a comment that is not there.
        for n in 0..whole.len() - 2 {
            assert!(read(&whole[..n]).is_err(), "{n}");
        }
        for i in 0..whole.len() {
            let mut one = whole.clone();
            one[i] ^= 0xff;
            let _ = read(&one);
            let _ = put(&one, &Texts::from([(5, vec![(2, "x".into())])]));
        }
        // A cell of a column that Excel does not have, and a text that is not
        // there.
        for bad in [
            r#"<c r="ZZZZZZ1"><v>1</v></c>"#,
            r#"<c r="A1" t="s"><v>7</v></c>"#,
        ] {
            let text = format!("<sheetData><row>{bad}</row></sheetData>");
            assert!(read(&file(&text)).is_err(), "{bad}");
        }
        // A long text in very many cells.
        let long = "x".repeat(30_000);
        let texts = [(long, false)];
        let row = "<row><c t=\"s\"><v>0</v></c></row>".repeat(10_000);
        assert!(cells(&row, &texts, &[], false).is_err_and(|e| e == LARGE));
        // Rows that never end, each with the last column of Excel.
        let row = "<row><c r=\"XFD1\"/>".repeat(CELLS / COLUMNS + 2);
        assert!(cells(&row, &[], &[], false).is_err_and(|e| e == LARGE));
        // A list of sheets and a part that say to be too large.
        let list = [("xl/workbook.xml", 8, LIST + 1, SHARED)];
        assert!(read(&zip(&list)).is_err_and(|e| e == LARGE));
        let file = zip(&[("a", 0, 1, &b"a"[..])]);
        let small = Zip::new(&file).unwrap();
        small.left.set(1);
        assert_eq!(small.part("a", MOST), Ok(Some("a".into())));
        assert_eq!(small.part("a", MOST), Err(LARGE.into()));
        // A line that no sheet has, and more zeros than a number is wide.
        let last = format!("<row r=\"{}\"><c><v>1</v></c></row>", usize::MAX);
        let rows = cells(&last.repeat(2), &[], &[], false).unwrap().records;
        assert_eq!(*rows[1].0.start(), 2);
        assert_eq!(format_of(&"0".repeat(70_000)), Format::Number(0));
        assert!(read(&zip(&[])).is_err_and(|e| e.contains("Word file")));
    }

    #[test]
    fn dates_are_those_of_excel() {
        let of = |n: &str, old| shown(n, Format::Date, old);
        assert_eq!(of("1", false), "1900-01-01");
        assert_eq!(of("61", false), "1900-03-01");
        assert_eq!(of("45351", false), "2024-02-29");
        assert_eq!(of("0", true), "1904-01-01");
        assert_eq!(shown("0.5", Format::Time, false), "12:00");
        assert_eq!(shown("1.25", Format::Hours, false), "30:00");
        for (n, format, want) in [
            ("0.07", Format::Percent(0), "7%"),
            ("0.015", Format::Percent(2), "1.50%"),
            ("1.5", Format::Number(2), "1.50"),
            ("-1000", Format::Number(2), "-1000.00"),
            ("0", Format::Number(0), "0"),
            // A digit that Excel hides is not lost.
            ("1.234", Format::Number(2), "1.234"),
        ] {
            assert_eq!(shown(n, format, false), want);
        }
        assert_eq!(shown("1234", Format::Zeros(5), false), "01234");
        for (code, format) in [
            ("General", Format::Number(0)),
            ("#,##0.00 \"dollars\"", Format::Number(2)),
            ("0.0#;[Red]-0.000", Format::Number(1)),
            ("0.00,", Format::Number(0)),
            ("0.00E+00", Format::Number(0)),
            ("0.0%", Format::Percent(1)),
            ("[$-409]mmm yy;@", Format::Date),
            ("[h]:mm", Format::Hours),
            ("0.00%", Format::Percent(2)),
            ("00000", Format::Zeros(5)),
            ("0", Format::Number(0)),
            ("h:mm", Format::Time),
        ] {
            assert_eq!(format_of(code), format, "{code}");
        }
    }
}
