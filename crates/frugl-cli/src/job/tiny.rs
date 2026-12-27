//! `frugl new --job tiny`: a tiny model from nothing that learns questions
//! and answers by heart or continues a text. Its tokens are characters.

use super::rows::Row;
use super::{Options, write_file};
use crate::datafile::{one_line, shuffled};
use crate::table::Over;
use crate::tune::swap;
use frugl_train::json::quote;
use frugl_train::{SEPARATORS, Vocab};
use std::collections::HashMap;

/// The program that both kinds of tiny models start from.
const PROGRAM: &str = include_str!("../../../../examples/questions/questions.frugl");

/// The most characters of a question and its answer without `--context`.
const LONGEST: usize = 512;

/// The fewest steps, and those for each question.
const STEPS: (u64, u64) = (5000, 30);

/// The fewest characters of a text to continue.
const SHORTEST: usize = 2000;

/// The rows of a batch, how often training reads the whole text and the
/// fewest and the most steps, for a text to continue.
const TEXT_BATCH: usize = 16;
const TEXT_PASSES: usize = 20;
const TEXT_STEPS: (u64, u64) = (1000, 5000);

/// The files of a tiny model and what to say of it.
pub struct Tiny {
    program: String,
    train: String,
    val: Option<String>,
    pub steps: u64,
    /// What the person should know.
    pub notes: Vec<String>,
}

impl Tiny {
    pub fn write(&self, o: &Options) -> Result<(), String> {
        write_file(&o.out, "job.frugl", &self.program)?;
        write_file(&o.out, "train.txt", &self.train)?;
        match &self.val {
            Some(val) => write_file(&o.out, "val.txt", val),
            None => Ok(()),
        }
    }
}

/// The text between the question and the answer of all `rows` that is in
/// none of them.
fn separator(rows: &[Row]) -> String {
    let fits = |sep: &String| {
        rows.iter().all(|r| {
            let line = [&r.question[..], sep, &r.answer].concat();
            // The program cuts a line where it finds the text first.
            line.split_once(sep.as_str()) == Some((&r.question, &r.answer))
                && !r.answer.contains(sep.as_str())
        })
    };
    let more = (2..).map(|n| format!(" {} ", ">".repeat(n)));
    let known = SEPARATORS.iter().filter(|s| **s != "\t");
    let mut all = known.map(|s| s.to_string()).chain(more);
    all.find(fits).expect("rows are not endless")
}

/// The model that learns the answers of `rows` by heart. It knows no more
/// than its file, so it learns every row and none is kept back.
pub fn answers(o: &Options, rows: &mut Vec<Row>, over: &Over) -> Result<Tiny, String> {
    let mut notes = Vec::new();
    let broken = |s: &str| s.contains(['\n', '\r']);
    let joined: Vec<usize> = (rows.iter())
        .filter(|r| broken(&r.question) || broken(&r.answer))
        .map(|r| r.line)
        .collect();
    if !joined.is_empty() {
        notes.push(format!(
            "Each example of a tiny model is one line, so the line breaks of {} are spaces now.",
            super::rows_on(&joined)
        ));
    }
    for r in rows.iter_mut() {
        (r.question, r.answer) = (one_line(&r.question), one_line(&r.answer));
    }
    let sep = separator(rows);
    let length = |r: &Row| {
        let count = |s: &str| s.chars().count();
        count(&r.question) + count(&sep) + count(&r.answer)
    };
    let most = o.context.unwrap_or(LONGEST);
    let mut longest = rows.iter().map(length).max().unwrap_or(0);
    if longest > most {
        let long: Vec<usize> = (rows.iter().filter(|r| length(r) > most))
            .map(|r| r.line)
            .collect();
        let merged = super::whole_lines(&long, over);
        let long = super::rows_on(&long);
        let whole = Options {
            context: Some(longest),
            ..o.clone()
        };
        let skip = Options {
            skip: true,
            ..o.clone()
        };
        if !o.skip {
            return Err(format!(
                "{long} longer than {most} characters. A tiny model learns short answers best. \
                 This reads them whole:\n  {}\nThis leaves them out:\n  {}\nFor long texts teach \
                 an open model with --job answers",
                whole.command(),
                skip.command()
            ));
        }
        notes.push(format!(
            "Left out {long} longer than {most} characters.{merged}"
        ));
        rows.retain(|r| length(r) <= most);
        super::enough(o, rows, 2)?;
        longest = rows.iter().map(length).max().unwrap_or(0);
    }
    let look_back = (o.context).unwrap_or(longest.next_multiple_of(16).max(32));
    let steps = (o.steps).unwrap_or((STEPS.1 * rows.len() as u64).max(STEPS.0));
    let train: String = (rows.iter())
        .map(|r| [&r.question[..], &sep, &r.answer, "\n"].concat())
        .collect();
    let letters = letters(&train);
    let mut src = PROGRAM.to_string();
    head(
        &mut src,
        "// A small GPT that learns the answers to the questions in train.txt, written by\n\
         // `frugl new --job tiny`. Each line there is a question and its answer.\n",
    )?;
    set(&mut src, "LETTERS", letters as u64, None)?;
    set(&mut src, "LOOK_BACK", look_back as u64, None)?;
    set(&mut src, "STEPS", steps, None)?;
    swap(
        &mut src,
        "job.frugl",
        r#"lines("questions.txt", BATCH, LOOK_BACK, answer_after = " > ")"#,
        &format!(
            r#"lines("train.txt", BATCH, LOOK_BACK, answer_after = {})"#,
            quote(&sep)
        ),
    )?;
    notes.push(format!(
        "The longest line has {longest} characters, so LOOK_BACK is {look_back}."
    ));
    notes.push(format!(
        "It trains on all {} rows and keeps none back, as a tiny model knows only the lines of \
         its file. The score shows what it remembers and not how it does on other questions.",
        rows.len()
    ));
    Ok(Tiny {
        program: src,
        train,
        val: None,
        steps,
        notes,
    })
}

/// The model that learns to continue `text`.
pub fn text(o: &Options, text: &str) -> Result<Tiny, String> {
    let text = text.replace("\r\n", "\n");
    let count = text.chars().count();
    if count < SHORTEST {
        return Err(format!(
            "{} has {count} characters. A model that continues a text needs at least {SHORTEST} \
             and 100000 work better. For questions and answers put one question and its answer \
             on each line with \" > \" between them",
            o.data
        ));
    }
    let short = {
        let lines = || text.lines().filter(|l| !l.trim().is_empty());
        count < 40 * lines().count()
    };
    let look_back = o.context.unwrap_or(if short { 64 } else { 128 });
    let (train, val) = keep_back(&text, look_back + 2);
    if train.chars().count() < look_back + 2 || val.chars().count() < look_back + 2 {
        return Err(format!(
            "{} has {count} characters, which are too few for --context {look_back}. Use a \
             smaller one",
            o.data
        ));
    }
    let steps = o.steps.unwrap_or_else(|| {
        let steps = (TEXT_PASSES * count).div_ceil(TEXT_BATCH * look_back) as u64;
        steps.clamp(TEXT_STEPS.0, TEXT_STEPS.1)
    });
    let mut src = PROGRAM.to_string();
    head(
        &mut src,
        "// A small GPT that learns to continue the text in train.txt one character at a\n\
         // time, written by `frugl new --job tiny`. val.txt has the part it never learns.\n",
    )?;
    let mut set = |name, value, note| set(&mut src, name, value, Some(note));
    let letters = letters(&text) as u64;
    set(
        "LETTERS",
        letters,
        "room for this many different characters",
    )?;
    set(
        "LOOK_BACK",
        look_back as u64,
        "how many characters it can look back",
    )?;
    set(
        "BATCH",
        TEXT_BATCH as u64,
        "pieces of the text that it reads in each step",
    )?;
    set("STEPS", steps, "more steps for more text")?;
    set("WIDTH", 128, "numbers that describe one letter")?;
    let mut swap = |from: &str, to: &str| swap(&mut src, "job.frugl", from, to);
    swap("model Answers {", "model Writer {")?;
    swap("(m: Answers,", "(m: Writer,")?;
    swap("  model     Answers;", "  model     Writer;")?;
    swap("train answers {", "train writer {")?;
    swap(
        r#"lines("questions.txt", BATCH, LOOK_BACK, answer_after = " > ");"#,
        "tokens(\"train.txt\", BATCH, LOOK_BACK),\n            \
         val   = tokens(\"val.txt\", BATCH, LOOK_BACK);",
    )?;
    swap(
        "  steps     STEPS;\n",
        &format!(
            "  steps     STEPS;\n  eval      every {} on val batches 10;\n",
            steps.div_ceil(10)
        ),
    )?;
    let notes = vec![format!(
        "It learns {} characters and {} are kept back in val.txt.",
        train.chars().count(),
        val.chars().count()
    )];
    Ok(Tiny {
        program: src,
        train,
        val: Some(val),
        steps,
        notes,
    })
}

/// Cuts about a tenth off `text`, at least `least` characters: paragraphs or
/// lines from all over it, or its end if it has few of them. A paragraph
/// that comes twice is never kept back, as the model would learn it.
fn keep_back(text: &str, least: usize) -> (String, String) {
    let count = |s: &str| s.chars().count();
    let all = count(text);
    let want = (all / 10).max(least);
    let paragraphs = {
        let mut blocks = vec![String::new()];
        for line in text.lines() {
            let block = blocks.last_mut().expect("there is one");
            match line.trim().is_empty() {
                true if block.is_empty() => {}
                true => blocks.push(String::new()),
                false => block.extend([line, "\n"]),
            }
        }
        blocks.retain(|b| !b.is_empty());
        blocks
    };
    let lines = || (text.lines().filter(|l| !l.trim().is_empty())).map(|l| format!("{l}\n"));
    let (blocks, between) = match paragraphs.len() {
        20.. => (paragraphs, "\n"),
        _ => (lines().collect(), ""),
    };
    let mut times: HashMap<&str, usize> = HashMap::new();
    for b in &blocks {
        *times.entry(b.trim()).or_default() += 1;
    }
    let once = (0..blocks.len()).filter(|&i| times[blocks[i].trim()] == 1);
    let (mut kept, mut size) = (vec![false; blocks.len()], 0);
    for i in shuffled(once.collect()) {
        let n = count(&blocks[i]);
        if size < want && size + n <= 2 * want {
            kept[i] = true;
            size += n;
        }
    }
    if blocks.len() >= 20 && size >= least {
        let part = |val: bool| {
            let mine = blocks.iter().zip(&kept).filter(|b| *b.1 == val);
            mine.map(|b| b.0.as_str()).collect::<Vec<_>>().join(between)
        };
        return (part(false), part(true));
    }
    let at = text.char_indices().nth(all.saturating_sub(want));
    let at = at.map_or(0, |(i, _)| i);
    // Not in the middle of a word.
    let at = text[..at].rfind(char::is_whitespace).map_or(at, |i| i + 1);
    (text[..at].to_string(), text[at..].to_string())
}

/// Room for the characters of `text` and for a few more.
fn letters(text: &str) -> usize {
    (Vocab::new([text, "\n"]).len())
        .next_multiple_of(16)
        .max(64)
}

/// Puts `head` in the place of the comment at the top of the program.
fn head(src: &mut String, head: &str) -> Result<(), String> {
    let at = src
        .find("const LETTERS")
        .ok_or("the program has no LETTERS")?;
    src.replace_range(..at, head);
    Ok(())
}

/// Sets the number `name` of the program, with another comment if there is
/// a `note`.
fn set(src: &mut String, name: &str, value: u64, note: Option<&str>) -> Result<(), String> {
    let start = format!("const {name} = ");
    let line = (src.lines().find(|l| l.starts_with(&start)))
        .ok_or_else(|| format!("the program has no number {name}"))?
        .to_string();
    let old = line.split_once("// ").map_or("", |l| l.1);
    let new = format!(
        "{:<39}// {}",
        format!("{start}{value};"),
        note.unwrap_or(old)
    );
    swap(src, "job.frugl", &line, &new)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn row(question: &str, answer: &str) -> Row {
        Row {
            line: 1,
            question: question.into(),
            answer: answer.into(),
            key: question.into(),
            chat: None,
            tools: false,
            offered: String::new(),
        }
    }

    #[test]
    fn the_separator_is_in_no_row() {
        assert_eq!(separator(&[row("a?", "b")]), " > ");
        assert_eq!(separator(&[row("a > b?", "c")]), " => ");
        assert_eq!(separator(&[row("a?", "b > c")]), " => ");
        // " > " would start one character early here.
        assert_eq!(separator(&[row("a >", "b")]), " => ");
        let all = [row("a > b => c -> d = e | f", "g"), row("h", "i >> j")];
        assert_eq!(separator(&all), " >>> ");
    }

    /// What is kept back is in no line to learn, and the same text gives the
    /// same part.
    #[test]
    fn keeps_a_part_of_a_text_back() {
        let names: String = (0..400).map(|i| format!("name{i}\n")).collect();
        let (train, val) = keep_back(&(names.clone() + "name7\n"), 66);
        assert_eq!(train.lines().count() + val.lines().count(), 401);
        assert!((300..700).contains(&val.len()), "{}", val.len());
        assert!(val.lines().all(|v| train.lines().all(|t| t != v)));
        assert_eq!(keep_back(&(names + "name7\n"), 66).1, val);
        let story: String = (0..60)
            .map(|i| format!("Part {i}.\nIt ends.\n\n"))
            .collect();
        let (train, val) = keep_back(&story, 66);
        assert_eq!((train.clone() + &val).matches("Part").count(), 60);
        assert!(
            val.starts_with("Part ") && val.contains("\nIt ends.\n\nPart "),
            "{val}"
        );
        // One long line has no parts, so its end is kept back.
        let long = "one two three ".repeat(300);
        let (train, val) = keep_back(&long, 130);
        assert_eq!(train.clone() + &val, long);
        assert!(train.ends_with(' ') && val.len() >= 420, "{}", val.len());
    }

    #[test]
    fn the_programs_compile() {
        let o = Options::parse("d.txt", &["--job", "tiny", "-o", "f"].map(String::from)).unwrap();
        let mut rows = vec![row("a?", "b > c\nd"), row(&"x".repeat(60), "é")];
        // 400 characters of three bytes are no long row.
        let mut japanese = vec![row(&"あ".repeat(400), "い"), row("う", "え")];
        assert!(answers(&o, &mut japanese, &Over::new()).is_ok());
        let tiny = answers(&o, &mut rows, &Over::new()).unwrap();
        assert!(tiny.train.starts_with("a? => b > c d\n"), "{}", tiny.train);
        for part in [
            "const LETTERS = 64;                    // room",
            "const LOOK_BACK = 80;                  // at least",
            "const STEPS = 5000;                    // more",
            "lines(\"train.txt\", BATCH, LOOK_BACK, answer_after = \" => \")",
        ] {
            assert!(tiny.program.contains(part), "{part}: {}", tiny.program);
        }
        frugl_front::compile(&tiny.program).unwrap();
        let story = "It was a dark and stormy night, and the rain fell.\n".repeat(60);
        let tiny = text(&o, &story).unwrap();
        assert!(
            tiny.program.contains("const LOOK_BACK = 128; "),
            "{}",
            tiny.program
        );
        assert!(
            tiny.program
                .contains("eval      every 100 on val batches 10;")
        );
        frugl_front::compile(&tiny.program).unwrap();
        assert!(text(&o, "short").is_err());
    }
}
