//! The formatter behind `frugl fmt`.
//!
//! It moves tokens and never adds, drops or changes one, so the program
//! stays the same. The line breaks inside a statement are the author's and so
//! is the width of a table: `fmt` sets the indentation, the spaces between
//! tokens and the columns.

use crate::diag::Diagnostic;
use crate::parse::glued;
use std::collections::HashMap;

/// The width of the first words of the clauses of a `train` block.
const CLAUSE: usize = "optimizer".len();

/// The operators that can start a line inside a statement.
const BINARY: [&str; 15] = [
    "+", "-", "*", "/", "%", "**", "@", "==", "!=", "<", "<=", ">", ">=", "and", "or",
];

/// The words after which a value starts, so that `and` and `or` there name
/// a value.
const OPENING: [&str; 8] = ["return", "let", "var", "in", "if", "and", "or", "not"];

/// A token, or a comment on a line of its own.
struct Word<'a> {
    text: &'a str,
    /// The spaces before it, unless it starts a line.
    gap: usize,
    /// The spaces before it in the source.
    was: usize,
    /// Whether it is an operator between two values.
    binary: bool,
}

struct Comment<'a> {
    text: &'a str,
    /// Its column in the source.
    column: usize,
}

#[derive(Default)]
struct Line<'a> {
    indent: usize,
    words: Vec<Word<'a>>,
    /// The comment after the words. Without words it goes on with the
    /// comment of the line before.
    comment: Option<Comment<'a>>,
    /// Whether a blank line comes before it.
    blank: bool,
    /// The line that its statement starts on, if that is another one.
    goes_on: Option<usize>,
    /// The innermost bracket that is open at its start, as a line and a word.
    bracket: Option<(usize, usize)>,
    /// Whether it is a clause of a `train` block.
    clause: bool,
    /// The first `=` outside of brackets.
    equals: Option<usize>,
}

impl Line<'_> {
    fn first(&self) -> &str {
        self.words.first().map_or("", |w| w.text)
    }

    /// The column where word `k` starts. The end of the line is that of the
    /// word after the last.
    fn column(&self, k: usize) -> usize {
        let before: usize = (self.words[..k].iter())
            .map(|w| w.text.chars().count())
            .sum();
        let gaps: usize = self.words.iter().take(k + 1).skip(1).map(|w| w.gap).sum();
        self.indent + before + gaps
    }

    /// The column that the lines after the first of a statement line up with.
    fn value(&self) -> Option<usize> {
        let k = match self.first() {
            _ if self.clause => 1,
            "return" => 1,
            _ => self.equals? + 1,
        };
        (k < self.words.len()).then(|| self.column(k))
    }
}

/// Formats a program. It has to parse and does not have to compile.
pub fn format(src: &str) -> Result<String, Diagnostic> {
    let mut lines = split(src)?;
    columns(&mut lines);
    indent(&mut lines);
    data(&mut lines);
    comments(&mut lines);
    let mut out = String::with_capacity(src.len());
    for l in &lines {
        if l.blank {
            out.push('\n');
        }
        let mut at = 0;
        let mut put = |column: usize, text: &str| {
            out.push_str(&" ".repeat(column - at));
            out.push_str(text);
            at = column + text.chars().count();
        };
        for (k, w) in l.words.iter().enumerate() {
            put(l.column(k), w.text);
        }
        if let Some(c) = &l.comment {
            put(c.column, c.text);
        }
        out.push('\n');
    }
    // An editor on Windows may end its lines with `\r\n`.
    if src.split('\n').next().is_some_and(|l| l.ends_with('\r')) {
        out = out.replace('\n', "\r\n");
    }
    Ok(out)
}

/// A `{` that is open.
struct Block {
    /// Whether it stays on one line: `{ return x; }`.
    inline: bool,
    train: bool,
}

/// Splits a program into lines and sets the spaces between tokens.
fn split(src: &str) -> Result<Vec<Line<'_>>, Diagnostic> {
    let (toks, glued) = glued(src)?;
    let text = |k: usize| &src[toks[k].span.lo as usize..toks[k].span.hi as usize];
    // The spaces and comments before token `k`.
    let gap = |k: usize| {
        let lo = k.checked_sub(1).map_or(0, |p| toks[p].span.hi as usize);
        (lo, &src[lo..toks[k].span.lo as usize])
    };
    // `a*b` and `a * b` both stay, since they show what belongs together.
    let tight =
        |k: usize| matches!(text(k), "*" | "/") && gap(k).1.is_empty() && gap(k + 1).1.is_empty();
    // Whether the `{` at `k` stays on one line: `{ return x; }`.
    let short = |k: usize| {
        let end =
            (k + 1..toks.len()).find(|&j| matches!(text(j), "{" | "}") || gap(j).1.contains('\n'));
        end.is_some_and(|end| {
            text(end) == "}"
                && !gap(end).1.contains('\n')
                && (k + 1..end).filter(|&j| text(j) == ";").count() <= 1
        })
    };
    let mut lines: Vec<Line> = Vec::new();
    let mut blocks: Vec<Block> = Vec::new();
    // The open brackets, each with its line and its word there.
    let mut brackets: Vec<(&str, (usize, usize))> = Vec::new();
    // The line that the open statement starts on.
    let mut start: Option<usize> = None;
    // The first word of the item.
    let mut item = "";
    for k in 0..toks.len() {
        let (word, before) = (text(k), if k == 0 { "" } else { text(k - 1) });
        let (mut lo, space) = gap(k);
        let mut blank = false;
        for (n, part) in space.split('\n').enumerate() {
            let from = lo;
            lo += part.len() + 1;
            let comment = part.trim_start_matches('\u{feff}').trim();
            if comment.is_empty() {
                blank |= n > 0 && lo <= toks[k].span.lo as usize;
                continue;
            }
            let column = column_of(src, from + part.find("//").unwrap());
            let above = lines.last().and_then(|l| l.comment.as_ref());
            let below = !blank && above.is_some_and(|c| c.column == column);
            let mut line = Line {
                indent: 2 * blocks.len(),
                blank: blank && !opens(&lines),
                goes_on: start,
                bracket: brackets.last().map(|b| b.1),
                ..Line::default()
            };
            let comment = Comment {
                text: comment,
                column,
            };
            match lines.last_mut() {
                Some(l) if n == 0 && k > 0 => l.comment = Some(comment),
                _ if below => {
                    line.comment = Some(comment);
                    lines.push(line);
                }
                _ => {
                    line.words.push(Word {
                        text: comment.text,
                        gap: 0,
                        was: 0,
                        binary: false,
                    });
                    lines.push(line);
                }
            }
            blank = false;
        }
        if k + 1 == toks.len() {
            break;
        }
        let broken = space.contains('\n');
        let new_line = match (before, word) {
            ("", _) => true,
            _ if space.contains("//") => true,
            (_, "{" | ";" | ",") => false,
            ("{", _) | (_, "}") => !blocks.last().is_some_and(|b| b.inline),
            // Short constants and values share a line if the author says so.
            (";", "const" | "let") if lines.last().is_some_and(|l| l.first() == word) => broken,
            // `} else {` and `} else if`, but not a value named `else`.
            ("}", "else") if k + 1 < toks.len() && matches!(text(k + 1), "{" | "if") => false,
            (";" | "}", _) => true,
            _ => broken,
        };
        if word == "}" {
            blocks.pop();
        }
        if blocks.is_empty() && start.is_none() {
            item = word;
        }
        if new_line {
            lines.push(Line {
                indent: 2 * blocks.len(),
                blank: blank && word != "}" && !opens(&lines),
                goes_on: start,
                bracket: brackets.last().map(|b| b.1),
                clause: start.is_none() && blocks.last().is_some_and(|b| b.train),
                ..Line::default()
            });
        }
        let at = lines.len() - 1;
        let line = &mut lines[at];
        if word == "=" && brackets.is_empty() && line.equals.is_none() {
            line.equals = Some(line.words.len());
        }
        let in_index = brackets.last().is_some_and(|b| b.0 == "[");
        let joined = glued.contains(&k)
            || matches!(before, "(" | "[" | "." | "..")
            || matches!(word, ")" | "]" | "," | ";" | ".")
            || matches!(word, ".." | ":") && before != ","
            || before == ":" && in_index
            || before == "{" && word == "}"
            || tight(k)
            || k > 0 && tight(k - 1);
        line.words.push(Word {
            text: word,
            gap: match (before, word) {
                _ if joined => 0,
                (";", "const" | "let") => 2,
                _ => 1,
            },
            was: space.chars().count(),
            binary: BINARY.contains(&word)
                && !glued.contains(&(k + 1))
                && !(matches!(word, "and" | "or") && !ends_value(before)),
        });
        match word {
            "(" | "[" => brackets.push((word, (at, line.words.len() - 1))),
            ")" | "]" => {
                brackets.pop();
            }
            "{" => blocks.push(Block {
                inline: short(k),
                train: item == "train",
            }),
            _ => {}
        }
        start = match word {
            "{" | "}" | ";" => None,
            _ => start.or(Some(at)),
        };
    }
    Ok(lines)
}

/// Whether a value can end with the token `t`.
fn ends_value(t: &str) -> bool {
    let word = t.starts_with(|c: char| c.is_alphanumeric() || c == '_');
    matches!(t, ")" | "]") || word && !OPENING.contains(&t)
}

/// Whether what comes next is the first in the file or in a block.
fn opens(lines: &[Line]) -> bool {
    lines
        .last()
        .is_none_or(|l| l.comment.is_none() && l.words.last().is_some_and(|w| w.text == "{"))
}

/// The column of the byte at `at`.
fn column_of(src: &str, at: usize) -> usize {
    let line = src[..at].rfind('\n').map_or(0, |i| i + 1);
    (src[line..at].chars().filter(|&c| c != '\u{feff}')).count()
}

/// Puts word `k` of each of the `rows` in one column, at least `pad` spaces
/// after the word before it.
fn align(lines: &mut [Line], rows: &[(usize, usize)], pad: usize) {
    let start =
        |lines: &[Line], &(l, k): &(usize, usize)| lines[l].column(k) - lines[l].words[k].gap;
    let widest = rows.iter().map(|r| start(lines, r)).max().unwrap_or(0);
    for r in rows {
        lines[r.0].words[r.1].gap = widest + pad - start(lines, r);
    }
}

/// Lines up the tables: params, constants, clauses and values that the author
/// lined up.
fn columns(lines: &mut [Line]) {
    let clause = |l: &&mut Line| l.clause && l.words.len() > 1 && l.first() != "step";
    for l in lines.iter_mut().filter(clause) {
        l.words[1].gap = CLAUSE.saturating_sub(l.first().chars().count()) + 1;
    }
    let kind = |l: &Line| match l.first() {
        _ if l.goes_on.is_some() => "",
        "param" => "param",
        "const" => "const",
        "let" | "var" if l.equals != Some(1) => "let",
        "state" => "state",
        _ => "",
    };
    let mut from = 0;
    while from < lines.len() {
        let what = kind(&lines[from]);
        // The lines of a statement after its first do not end the table.
        let mut rows = vec![from];
        let mut to = from + 1;
        while let Some(l) = lines.get(to).filter(|l| !l.blank) {
            match kind(l) == what && l.goes_on.is_none() {
                true => rows.push(to),
                false if l.goes_on.is_some() || l.words.is_empty() => {}
                false => break,
            }
            to += 1;
        }
        from = to;
        let at = |lines: &[Line], find: &dyn Fn(&Line) -> Option<usize>| -> Vec<(usize, usize)> {
            rows.iter()
                .filter_map(|&r| Some((r, find(&lines[r])?)))
                .collect()
        };
        let least = |lines: &[Line], rows: &[(usize, usize)]| {
            let was = rows.iter().map(|&(l, k)| lines[l].words[k].was);
            was.min().unwrap_or(1).max(1)
        };
        let equals = |l: &Line| l.equals;
        match what {
            "param" => {
                type Find<'f> = &'f dyn Fn(&Line) -> Option<usize>;
                let types: Find = &|l| (l.words.len() > 3).then_some(3);
                let files: Find = &|l| l.words.iter().position(|w| w.text == "from");
                for find in [types, &equals, files] {
                    let cells = at(lines, find);
                    let pad = least(lines, &cells);
                    align(lines, &cells, pad);
                }
            }
            "const" => {
                let count = |l: &Line| l.words.iter().filter(|w| w.text == "const").count();
                let most = rows.iter().map(|&r| count(&lines[r])).max().unwrap();
                let cells: Vec<_> = (1..most)
                    .map(|n| {
                        at(lines, &|l| {
                            let mut each = l.words.iter().enumerate();
                            Some(each.by_ref().filter(|(_, w)| w.text == "const").nth(n)?.0)
                        })
                    })
                    .collect();
                // Two spaces between constants make no table, more do.
                let apart = |gap: fn(&Word) -> usize, lines: &[Line]| {
                    (cells.iter().flatten()).any(|&(l, k)| gap(&lines[l].words[k]) > 2)
                };
                if apart(|w| w.was, lines) {
                    for c in &cells {
                        let pad = least(lines, c);
                        align(lines, c, pad);
                    }
                    if !apart(|w| w.gap, lines) {
                        (cells.iter().flatten()).for_each(|&(l, k)| lines[l].words[k].gap = 2);
                    }
                }
            }
            "let" | "state" => {
                let cells = at(lines, &equals);
                if cells.iter().any(|&(l, k)| lines[l].words[k].was > 1) {
                    align(lines, &cells, 1);
                }
            }
            _ => {}
        }
    }
}

/// Indents the lines of a statement after its first.
fn indent(lines: &mut [Line]) {
    for i in 0..lines.len() {
        let Some(start) = lines[i].goes_on else {
            continue;
        };
        let first = lines[i].words.first();
        let indent = match (lines[i].bracket, first.map_or("", |w| w.text)) {
            (Some((open, _)), ")" | "]") => lines[open].indent,
            // What follows the bracket on its line sets the column.
            (Some((open, k)), _) if k + 1 < lines[open].words.len() => lines[open].column(k + 1),
            (Some((open, _)), _) => lines[open].indent + 2,
            // `+ b` puts its `b` below the first value.
            (None, op) => match lines[start].value() {
                Some(v) if first.is_some_and(|w| w.binary) => v.saturating_sub(op.len() + 1),
                Some(v) => v,
                None => lines[start].indent + 4,
            },
        };
        lines[i].indent = indent;
    }
}

/// Lines up the `=` of the sources of a `data` clause.
fn data(lines: &mut [Line]) {
    for i in 0..lines.len() {
        if lines[i].clause && lines[i].first() == "data" {
            let rows: Vec<_> = (i..lines.len())
                .take_while(|&l| l == i || lines[l].goes_on == Some(i))
                .filter(|&l| lines[l].bracket.is_none())
                .filter_map(|l| Some((l, lines[l].equals?)))
                .collect();
            align(lines, &rows, 1);
        }
    }
}

/// Leaves each comment after code in its column if the code leaves room for
/// it. Comments of neighboring lines that share a column move together.
fn comments(lines: &mut [Line]) {
    let mut from = 0;
    while from < lines.len() {
        let more = lines[from + 1..].iter().take_while(|l| !l.blank).count();
        let block = &mut lines[from..from + 1 + more];
        from += 1 + more;
        let mut columns: HashMap<usize, usize> = HashMap::new();
        for l in block.iter() {
            if let Some(c) = &l.comment {
                let room = match l.words.len() {
                    0 => 0,
                    n => l.column(n) + 1,
                };
                let to = columns.entry(c.column).or_insert(c.column);
                *to = room.max(*to);
            }
        }
        for c in block.iter_mut().filter_map(|l| l.comment.as_mut()) {
            c.column = columns[&c.column];
        }
    }
}
