//! `frugl check MODEL --chat FILE`: the words of a chat that a model learns
//! from, those that it only reads and where training is not what the model
//! reads in chat.

use crate::program::{self, program_dir};
use crate::{file_error, hub, shell_arg};
use frugl_front::Module;
use frugl_train::json::Json;
use frugl_train::{Chat, ChatModel, Fault, Look, View};
use std::fmt::Write;
use std::io::{IsTerminal, Read};
use std::path::{Path, PathBuf};

#[derive(Default)]
struct Options<'a> {
    chat: Option<&'a str>,
    tool: Option<&'a str>,
    page: Option<&'a str>,
    tokenizer: Option<&'a str>,
    /// Options of the template for the answer.
    answer: Vec<(String, Json)>,
}

/// Whether `args` ask for a chat to be shown.
pub fn asked(args: &[String]) -> bool {
    args.iter().any(|a| a == "--chat")
}

fn options(args: &[String]) -> Result<Options<'_>, String> {
    let mut o = Options::default();
    let mut args = args.iter();
    while let Some(a) = args.next() {
        let mut value = || {
            let v = args.next().map(String::as_str);
            v.ok_or_else(|| format!("{a} needs a value"))
        };
        match a.as_str() {
            "--chat" => o.chat = Some(value()?),
            "--tool" => o.tool = Some(value()?),
            "--page" => o.page = Some(value()?),
            "--tokenizer" => o.tokenizer = Some(value()?),
            "--answer-with" => {
                let v = value()?;
                let (name, v) = v.split_once('=').ok_or_else(|| {
                    format!(
                        "--answer-with takes an option of the chat template and its value, as in \
                         `--answer-with enable_thinking=false`, got `{v}`"
                    )
                })?;
                let v = Json::parse(v.as_bytes()).unwrap_or_else(|_| Json::Str(v.into()));
                o.answer.push((name.into(), v));
            }
            _ => return Err(crate::help::unknown_option("check", a)),
        }
    }
    Ok(o)
}

/// Runs `frugl check` for the program or the model at `path`, a folder or a
/// Hugging Face id, whose tokenizer and chat template download if they have to.
pub fn command(name: &str, args: &[String]) -> Result<(), String> {
    let o = options(args)?;
    let path = &hub::local(name, hub::Need::Chat)?;
    let folder = Path::new(path).is_dir();
    if !folder && !path.ends_with(".frugl") {
        return Err(format!(
            "`{path}` is no .frugl program, no folder of a model and no Hugging Face id. Write \
             `frugl check FOLDER --chat FILE` with the folder that holds the model's \
             tokenizer.json, or OWNER/NAME for a model on Hugging Face"
        ));
    }
    let dir = if folder {
        Path::new(path)
    } else {
        program_dir(path)
    };
    let own = o.tokenizer.map(PathBuf::from);
    let tokenizer = own.unwrap_or_else(|| dir.join("tokenizer.json"));
    if !tokenizer.is_file() {
        return Err(format!(
            "{} is not there. Name the tokenizer.json of the model with --tokenizer FILE",
            tokenizer.display()
        ));
    }
    let context = match folder {
        true => None,
        false => context(&program::compile(path)?),
    };
    let from = o.chat.unwrap_or("-");
    let text = read(from)?;
    let named = |e: String| match from {
        "-" => format!("stdin: {e}"),
        _ => format!("{from}: {e}"),
    };
    let chat = Chat::parse(&text).map_err(named)?;
    let model = ChatModel::read(&tokenizer).map_err(|e| format!("{}: {e}", dir.display()))?;
    let look = model.look(&chat, &o.answer, context).map_err(named)?;
    let view = shown(&look, o.tool)?;
    print!(
        "{}",
        report(&model, &look, view, std::io::stdout().is_terminal())
    );
    match o.page {
        Some(file) => {
            frugl_train::write_bytes(Path::new(file), page(&model, &look, view).as_bytes())?;
            println!("\nwrote {file}. Open it in any browser or send it to someone");
        }
        None => println!(
            "\nTo share it: frugl check {} --chat {} --page learns.html",
            shell_arg(name),
            shell_arg(from)
        ),
    }
    Ok(())
}

/// The tokens of a row that the program reads.
fn context(m: &Module) -> Option<usize> {
    let tgt = m.graph.inputs.iter().find(|i| i.name == "tgt")?;
    match tgt.ty.shape[..] {
        [_, t] => Some(t),
        _ => None,
    }
}

fn read(from: &str) -> Result<String, String> {
    if from != "-" {
        return frugl_train::read_text(Path::new(from))
            .map_err(|e| file_error(Path::new(from), &e));
    }
    if std::io::stdin().is_terminal() {
        eprintln!("Paste the chat as JSON, then press Enter and Ctrl-D");
    }
    let mut text = String::new();
    let read = std::io::stdin().read_to_string(&mut text);
    read.map_err(|e| format!("stdin: {}", frugl_train::io_message(&e)))?;
    Ok(text)
}

/// The place of the view of `tool`, or of the first one.
fn shown(look: &Look, tool: Option<&str>) -> Result<usize, String> {
    let Some(tool) = tool else {
        return (!look.views.is_empty())
            .then_some(0)
            .ok_or_else(|| "no tool learns from this chat".into());
    };
    let at = (look.views.iter()).position(|v| v.tool.eq_ignore_ascii_case(tool));
    at.ok_or_else(|| {
        let have: Vec<&str> = look.views.iter().map(|v| v.tool).collect();
        let mut e = format!(
            "--tool takes {} for this chat, got `{tool}`",
            have.join(", ")
        );
        for note in &look.notes {
            e += &format!("\n{note}");
        }
        e
    })
}

/// The text of `view` in runs of tokens that are all learned or all not. A
/// character of several tokens is in the run of its last one.
fn runs(model: &ChatModel, view: &View) -> Vec<(String, bool)> {
    let mut out: Vec<(String, bool)> = Vec::new();
    let mut from = 0;
    for i in 0..view.tokens.len() {
        let text = model.tk.decode(&view.tokens[from..=i]);
        if text.ends_with('\u{fffd}') && i + 1 < view.tokens.len() && i - from < 8 {
            continue;
        }
        from = i + 1;
        match out.last_mut() {
            Some((run, learned)) if *learned == view.learned[i] => run.push_str(&text),
            _ => out.push((text, view.learned[i])),
        }
    }
    // A control character would change the terminal and no page may have one.
    let plain = |c: char| match c.is_control() && !"\n\t".contains(c) {
        true => '\u{fffd}',
        false => c,
    };
    out.iter()
        .map(|(t, l)| (t.replace("\r\n", "\n").chars().map(plain).collect(), *l))
        .collect()
}

fn counted(view: &View) -> String {
    let learned = view.learned.iter().filter(|&&l| l).count();
    format!("{learned} of {} tokens", view.tokens.len())
}

/// The faults to show with `view`: its own and, but for frugl, which writes the
/// format itself, those of the template.
fn faults<'a>(look: &'a Look, view: &'a View) -> Vec<&'a Fault> {
    let all = view.tool != "frugl";
    let shared = look.faults.iter().filter(|_| all);
    view.faults.iter().chain(shared).collect()
}

fn report(model: &ChatModel, look: &Look, at: usize, color: bool) -> String {
    let view = &look.views[at];
    let mut s = format!(
        "With {} the model learns from {}:\n\n",
        view.tool,
        counted(view)
    );
    for (text, learned) in runs(model, view) {
        let (on, off) = match (color, learned) {
            (false, _) => ("", ""),
            (true, true) => ("\x1b[1;32m", "\x1b[0m"),
            (true, false) => ("\x1b[90m", "\x1b[0m"),
        };
        let name = if learned { "learns" } else { " reads" };
        let mut name = Some(name);
        let text = text
            .strip_suffix('\n')
            .map_or(text.clone(), |t| format!("{t}\u{21b5}"));
        for line in text.split('\n') {
            _ = writeln!(s, "{} | {on}{line}{off}", name.take().unwrap_or("      "));
        }
    }
    for (i, v) in look.views.iter().enumerate().filter(|v| v.0 != at) {
        let start = if i == 0 || (at == 0 && i == 1) {
            "\n"
        } else {
            ""
        };
        _ = writeln!(
            s,
            "{start}{} learns from {}. See them with --tool {}",
            v.tool,
            counted(v),
            v.tool.to_lowercase()
        );
    }
    let mut told: Vec<&Fault> = Vec::new();
    let views = std::iter::once(view).chain(
        look.views
            .iter()
            .enumerate()
            .filter(|v| v.0 != at)
            .map(|v| v.1),
    );
    for f in views.flat_map(|v| faults(look, v)).chain(&look.axolotl) {
        if !told.contains(&f) {
            told.push(f);
            _ = write!(s, "\nwarning: {}.\n  Fix: {}.\n", f.what, f.fix);
        }
    }
    if told.is_empty() {
        s +=
            "\nok: before the last reply the model reads the same tokens in training and in chat\n";
    }
    for note in &look.notes {
        _ = write!(s, "\nnote: {note}.\n");
    }
    s
}

fn escaped(text: &str) -> String {
    let text = text
        .replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;");
    text.replace('"', "&quot;")
}

/// `text` with each part between backticks as code.
fn prose(text: &str) -> String {
    let parts = text.split('`').enumerate();
    let parts = parts.map(|(i, t)| match i % 2 {
        0 => escaped(t),
        _ => format!("<code>{}</code>", escaped(t)),
    });
    parts.collect()
}

/// A page of its own that needs no server, no script and no other file. It opens
/// with the view `at`.
fn page(model: &ChatModel, look: &Look, at: usize) -> String {
    let mut css = include_str!("learns.css").to_string();
    let (mut tabs, mut views) = (String::new(), String::new());
    for (i, view) in look.views.iter().enumerate() {
        _ = writeln!(css, "#t{i}:checked ~ #v{i} {{ display: block; }}");
        let on = if i == at { " checked" } else { "" };
        let faults = faults(look, view);
        let differ = match faults.len() {
            0 => String::new(),
            1 => " <small>1 difference</small>".into(),
            n => format!(" <small>{n} differences</small>"),
        };
        _ = writeln!(
            tabs,
            "<input type=\"radio\" name=\"tool\" id=\"t{i}\"{on}><label for=\"t{i}\">{}{differ}</label>",
            view.tool
        );
        _ = write!(
            views,
            "<section id=\"v{i}\">\n<p>With {} the model learns from {}.</p>\n<pre>",
            view.tool,
            counted(view)
        );
        // A line break right after the tag would be left out.
        views.push('\n');
        for (text, learned) in runs(model, view) {
            match learned {
                true => _ = write!(views, "<b>{}</b>", escaped(&text)),
                false => views += &escaped(&text),
            }
        }
        views += "</pre>\n";
        views += match faults.is_empty() {
            true => {
                "<p>Before the last reply the model reads the same tokens in training and in \
                 chat.</p>\n"
            }
            false => "<h2>Training and chat differ</h2>\n<ul>\n",
        };
        for f in &faults {
            _ = writeln!(
                views,
                "<li>{}.<span><b>Fix:</b> {}.</span></li>",
                prose(&f.what),
                prose(&f.fix)
            );
        }
        if !faults.is_empty() {
            views += "</ul>\n";
        }
        views += "</section>\n";
    }
    if let Some(f) = &look.axolotl {
        _ = writeln!(
            views,
            "<ul><li>{}.<span><b>Fix:</b> {}.</span></li></ul>",
            prose(&f.what),
            prose(&f.fix)
        );
    }
    let notes: String = (look.notes.iter())
        .map(|n| format!("<p>{}.</p>\n", prose(n)))
        .collect();
    format!(
        "<!DOCTYPE html>\n<html lang=\"en\">\n<meta charset=\"utf-8\">\n<meta name=\"viewport\" \
         content=\"width=device-width, initial-scale=1\">\n<title>What the model learns from this \
         chat</title>\n<style>\n{css}</style>\n<h1>What the model learns from this chat</h1>\n<p \
         class=\"key\"><b>Marked</b> words are learned. <i>Grey</i> words are only read.</p>\n\
         {tabs}{views}{notes}<p>Made with <a href=\"https://github.com/ambujone/frugl\">frugl</a>: \
         <code>frugl check MODEL --chat FILE --page OUT.html</code></p>\n</html>\n"
    )
}
