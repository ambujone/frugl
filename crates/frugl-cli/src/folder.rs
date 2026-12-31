//! The folder that `frugl new DATA --job` writes as the argument of the
//! other commands, so that `frugl train reviews` finds the files in it.

use crate::{shell_arg, table};
use frugl_train::json::{Json, quote};
use frugl_train::names::{TOKENIZER, model_file};
use std::path::{Path, PathBuf};

/// The program in such a folder.
pub const PROGRAM: &str = "job.frugl";

/// The file that the training of the folder `dir` saves: the learned params of
/// an open model, or a tiny model, which has no tokenizer.
pub fn saved(dir: &Path) -> PathBuf {
    dir.join(match model_file(dir, TOKENIZER).is_file() {
        true => "learned.safetensors",
        false => "mine.ck",
    })
}

/// The file with the name in Ollama of the model that a folder teaches.
pub const FROM_OLLAMA: &str = "ollama.txt";

/// The columns of the table that a folder was made from, so that `frugl score`
/// and `frugl predict` read the same ones of another table.
#[derive(Clone, Debug)]
pub struct Columns {
    /// Those that the model reads. With several each has its name before it.
    pub text: Vec<String>,
    /// The one with the answers or, for fields, all of them.
    pub labels: Vec<String>,
}

impl Columns {
    /// Their file in the folder.
    pub const FILE: &str = "columns.json";

    /// The content of the file.
    pub fn json(&self) -> String {
        let all = |names: &[String]| {
            let names: Vec<String> = names.iter().map(|n| quote(n)).collect();
            names.join(", ")
        };
        format!(
            "{{\"text\": [{}], \"label\": [{}]}}\n",
            all(&self.text),
            all(&self.labels)
        )
    }

    /// Those next to the program `path`. A program of another kind has none.
    pub fn beside(path: &str) -> Option<Columns> {
        let json = std::fs::read(Path::new(path).with_file_name(Columns::FILE)).ok()?;
        let json = Json::parse(&json).ok()?;
        let all = |name: &str| match json.get(name) {
            Some(Json::Arr(all)) => (all.iter())
                .map(|v| v.as_str().map(String::from))
                .collect::<Option<Vec<_>>>(),
            _ => None,
        };
        Some(Columns {
            text: all("text").filter(|t| !t.is_empty())?,
            labels: all("label")?,
        })
    }

    /// What the model reads of a row, if it learned from several columns: each
    /// of the cells `of` that is not empty after its name.
    pub fn named<'a>(of: impl Iterator<Item = (&'a String, &'a str)>) -> String {
        let all = of.map(|(name, cell)| (name, cell.trim()));
        let all = all.filter(|(_, cell)| !cell.is_empty());
        let all = all.map(|(name, cell)| format!("{name}: {cell}"));
        all.collect::<Vec<_>>().join("\n")
    }

    /// Where the columns that it reads are among `names`, if they are several.
    /// Fails if one is missing in `file`.
    pub fn several(&self, file: &str, names: &[String]) -> Result<Option<Vec<usize>>, String> {
        if self.text.len() < 2 {
            return Ok(None);
        }
        let at = |n: &String| {
            table::called(names, n).ok_or_else(|| {
                format!(
                    "the model learned to read {} together and {file} has no single column {n:?}. \
                     Its columns are {}",
                    self.shown(),
                    names.join(", ")
                )
            })
        };
        self.text.iter().map(at).collect::<Result<_, _>>().map(Some)
    }

    /// The names of the columns that it reads.
    pub fn shown(&self) -> String {
        let all: Vec<String> = self.text.iter().map(|n| format!("{n:?}")).collect();
        crate::list(&all)
    }
}

/// Fails if the columns `names` of `file` lack the `learned` one and only another kind
/// of text, such as a `message`, could be meant. The first two of the `usual` names,
/// such as `text`, say enough. If the model learned one of the others any will do.
pub fn there(
    learned: Option<&String>,
    usual: &[&str],
    file: &str,
    names: &[String],
) -> Result<(), String> {
    let has = |list: &[&str], n: &str| list.iter().any(|u| n.trim().eq_ignore_ascii_case(u));
    match learned {
        Some(n)
            if !has(usual, n)
                && !names.iter().any(|n| has(&usual[..2], n))
                && table::called(names, n).is_none() =>
        {
            Err(format!(
                "the model learned the column {n:?} and {file} has no single one with this name. \
                 Its columns are {}. Give the right one the name {n:?}",
                names.join(", ")
            ))
        }
        _ => Ok(()),
    }
}

/// The folder of the program `path` if it teaches a model of Ollama and the run
/// saves to `save` in it.
pub fn of_ollama<'a>(path: &'a str, save: &Path) -> Option<&'a Path> {
    let dir = crate::dir_of(Path::new(path));
    let full = |p: &Path| std::path::absolute(p).ok();
    let own = Path::new(path).ends_with(PROGRAM) && full(save) == full(&saved(dir));
    (own && dir.join(FROM_OLLAMA).is_file()).then_some(dir)
}

/// The arguments `args` of frugl. If they name a folder with a job after a
/// command that takes a program, they name its files instead, but for those
/// that an option gives.
pub fn files(args: Vec<String>) -> Vec<String> {
    let [cmd, dir, rest @ ..] = &args[..] else {
        return args;
    };
    let dir = Path::new(dir);
    if !dir.join(PROGRAM).is_file() {
        return args;
    }
    let text = |p: PathBuf| p.display().to_string();
    let load = ("--load", text(saved(dir)));
    let tokenizer = ("--tokenizer", text(model_file(dir, TOKENIZER)));
    let mut more = match cmd.as_str() {
        "status" => return [vec![cmd.clone(), load.1], rest.to_vec()].concat(),
        "check" | "plan" => vec![],
        "train" => vec![tokenizer, ("--save", load.1)],
        // Without that file it names the model of the record itself.
        "audit" if saved(dir).is_file() => vec![load],
        "audit" => vec![],
        "score" | "predict" | "sample" | "serve" => vec![load, tokenizer],
        "export" => vec![load],
        "chat" => {
            let mut more = vec![load, tokenizer, ("--temperature", "0".into())];
            // The model learned with these words.
            let system = system(&dir.join(PROGRAM));
            more.extend(system.map(|s| ("--system", s)));
            more
        }
        _ => return args,
    };
    more.retain(|(name, value)| {
        let given = rest.iter().any(|a| a == name);
        !given && (*name != "--tokenizer" || Path::new(value).is_file())
    });
    let more = more.into_iter().flat_map(|(name, v)| [name.into(), v]);
    [cmd.clone(), text(dir.join(PROGRAM))]
        .into_iter()
        .chain(more)
        .chain(rest.iter().cloned())
        .collect()
}

/// Fails if the command `args` names a folder with a job whose model is not that
/// of its last training.
pub fn last_model(args: &[String]) -> Result<(), String> {
    match args {
        [cmd, dir, rest @ ..]
            if ["score", "predict", "sample", "chat", "serve", "export"]
                .contains(&cmd.as_str())
                && Path::new(dir).join(PROGRAM).is_file()
                && !rest.iter().any(|a| a == "--load") =>
        {
            crate::status::is_older(&saved(Path::new(dir)))
        }
        _ => Ok(()),
    }
}

/// The system message of the first example that `program` learns.
fn learned(program: &Path) -> Option<String> {
    let mut first = String::new();
    let train = std::fs::File::open(program.with_file_name("train.jsonl")).ok()?;
    std::io::BufRead::read_line(&mut std::io::BufReader::new(train), &mut first).ok()?;
    let line = Json::parse(first.as_bytes()).ok()?;
    let Some(Json::Arr(messages)) = line.get("messages") else {
        return None;
    };
    let system =
        (messages.first()).filter(|m| m.get("role").and_then(Json::as_str) == Some("system"))?;
    Some(system.get("content")?.as_str()?.to_string())
}

/// `text` without what an editor may change, such as the line ends.
fn words(text: &str) -> String {
    text.trim().replace("\r\n", "\n")
}

/// The system message of a program that `frugl new` wrote: the system.txt next to
/// it, as the examples have it, since a space more at its end is other tokens.
pub fn system(program: &Path) -> Option<String> {
    let file = crate::serve::job_system(program)?;
    let text = std::fs::read_to_string(file).ok()?;
    let learned = learned(program).filter(|l| words(l) == words(&text));
    Some(learned.unwrap_or(text))
}

/// What the model of the program `path` of `frugl new` learned with.
pub fn learned_with(path: &str) -> frugl_train::Usual {
    frugl_train::Usual {
        system: system(Path::new(path)),
        bare: Columns::beside(path).is_some(),
    }
}

/// Fails if the system.txt that the command `args` of [`files`] goes by has
/// other words than the examples, which are what the model learns. Else one
/// command would ask with the old words and another with the new ones.
pub fn same_system(args: &[String]) -> Result<(), String> {
    let [cmd, program, rest @ ..] = args else {
        return Ok(());
    };
    let program = Path::new(program);
    let used = [
        "train", "score", "predict", "chat", "serve", "sample", "export",
    ];
    if !used.contains(&cmd.as_str()) || !program.ends_with(PROGRAM) {
        return Ok(());
    }
    let (file, train) = (
        program.with_file_name("system.txt"),
        program.with_file_name("train.jsonl"),
    );
    let Ok(text) = std::fs::read_to_string(&file) else {
        return Ok(());
    };
    // Who gives a chat other words means them.
    if cmd == "chat" && !rest.contains(&text)
        || cmd == "sample" && rest.iter().any(|a| a == "--system")
    {
        return Ok(());
    }
    let learned = learned(program);
    match learned {
        Some(learned) if words(&learned) != words(&text) => Err(format!(
            "{} has other words than the system message in {}, which is the one that the model \
             learns. Write this there again: {}. To teach it your words put them into each line \
             of train.jsonl and val.jsonl too and train it again",
            file.display(),
            train.display(),
            quote(&learned)
        )),
        _ => Ok(()),
    }
}

/// `frugl {cmd} FOLDER` if that means the program `path` with the params in
/// `load` and the tokenizer `tokenizer`.
pub fn command(cmd: &str, path: &str, load: &Path, tokenizer: Option<&Path>) -> Option<String> {
    let path = Path::new(path);
    let dir = path.parent().filter(|d| !d.as_os_str().is_empty())?;
    let own = Some(model_file(dir, TOKENIZER)).filter(|t| t.is_file());
    (path.ends_with(PROGRAM) && load == saved(dir) && tokenizer == own.as_deref())
        .then(|| format!("frugl {cmd} {}", shell_arg(&dir.display().to_string())))
}

/// The options `args` for a command after the folder `from` got the name `to`,
/// each with a space before it. What they name in the folder is in `to` then.
pub fn moved(args: Vec<String>, from: &Path, to: &Path) -> String {
    let there = |arg: String| match Path::new(&arg).strip_prefix(from) {
        Ok(rest) if rest.as_os_str().is_empty() => to.display().to_string(),
        Ok(rest) => to.join(rest).display().to_string(),
        Err(_) => arg,
    };
    args.into_iter()
        .map(|arg| format!(" {}", shell_arg(&there(arg))))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn options_move_with_their_folder() {
        let args = [
            "--steps",
            "5",
            "--log",
            "old/my run.jsonl",
            "--test",
            "older/t",
        ];
        let args = args.map(String::from).to_vec();
        let shown = moved(args, Path::new("old"), Path::new("new"));
        let log = shell_arg(&Path::new("new").join("my run.jsonl").display().to_string());
        let test = shell_arg("older/t");
        assert_eq!(shown, format!(" --steps 5 --log {log} --test {test}"));
        assert_eq!(moved(vec![], Path::new("old"), Path::new("new")), "");
    }

    #[test]
    fn an_edited_system_message_was_not_learned() {
        let dir = frugl_codegen_c::new_temp_dir("job-system").unwrap();
        let write = |name: &str, text: &str| std::fs::write(dir.join(name), text).unwrap();
        let shown = dir.display().to_string();
        let run = |args: &[&str]| {
            let args = args.iter().map(|a| a.to_string()).collect();
            same_system(&files(args))
        };
        write(PROGRAM, "");
        write(TOKENIZER, "");
        write("system.txt", "Sort it.\n");
        let used = [
            "train", "score", "predict", "chat", "serve", "sample", "export",
        ];
        let all = |good: bool| {
            for cmd in used {
                assert_eq!(run(&[cmd, &shown]).is_ok(), good, "{cmd}");
            }
        };
        // Without the examples nothing is known.
        all(true);
        let line = r#"{"messages": [{"role": "system", "content": "Sort it."}]}"#;
        write("train.jsonl", &format!("{line}\n{line}\n"));
        all(true);
        let line = line.replace("it.", "it.\\nWell.");
        write("train.jsonl", &line);
        write("system.txt", "Sort it.\r\nWell.\r\n");
        all(true);
        write("system.txt", "Write a poem.");
        all(false);
        let error = run(&["predict", &shown]).unwrap_err();
        assert!(
            error.contains(r#"Write this there again: "Sort it.\nWell.". "#),
            "{error}"
        );
        assert_eq!(run(&["chat", &shown, "--system", "Hi"]), Ok(()));
        assert_eq!(run(&["sample", &shown, "--system", "Hi"]), Ok(()));
        // The cells of a table come without the spaces around them. Chats do not.
        assert!(!learned_with(&shown).bare);
        write(Columns::FILE, r#"{"text": ["text"], "label": ["label"]}"#);
        assert!(learned_with(&dir.join(PROGRAM).display().to_string()).bare);
        assert_eq!(run(&["status", &shown]), Ok(()));
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_folder_stands_for_its_files() {
        let base = frugl_codegen_c::new_temp_dir("job-folder").unwrap();
        let dir = base.join("my job");
        let at = |name: &str| dir.join(name).display().to_string();
        let run = |args: &[&str]| files(args.iter().map(|a| a.to_string()).collect());
        let shown = dir.display().to_string();
        std::fs::create_dir(&dir).unwrap();
        // A folder of a model has no program.
        assert_eq!(run(&["chat", &shown]), ["chat", &shown]);
        std::fs::write(dir.join(PROGRAM), "").unwrap();
        let (program, ck) = (at(PROGRAM), at("mine.ck"));
        assert_eq!(
            run(&["score", &shown, "--test", "t"]),
            ["score", &program, "--load", &ck, "--test", "t"]
        );
        for name in [TOKENIZER, "system.txt"] {
            std::fs::write(dir.join(name), "Sort it.").unwrap();
        }
        let (tk, learned) = (at(TOKENIZER), at("learned.safetensors"));
        let files = ["--load", &learned, "--tokenizer", &tk];
        assert_eq!(
            run(&["train", &shown]),
            ["train", &program, "--tokenizer", &tk, "--save", &learned]
        );
        let system = ["--temperature", "0", "--system", "Sort it."];
        assert_eq!(
            run(&["chat", &shown]),
            [&["chat", &program][..], &files, &system].concat()
        );
        // An option that is given stays as it is.
        assert_eq!(
            run(&["score", &shown, "--load", "x"]),
            ["score", &program, "--tokenizer", &tk, "--load", "x"]
        );
        assert_eq!(
            run(&["status", &shown, "--wait", "9"]),
            ["status", &learned, "--wait", "9"]
        );
        // These read other things.
        assert_eq!(run(&["fit", &shown]), ["fit", &shown]);
        assert_eq!(run(&["train", &program]), ["train", &program]);

        let short = |load: &str, tk: Option<&str>| {
            command("score", &program, Path::new(load), tk.map(Path::new))
        };
        let want = format!("frugl score {}", shell_arg(&shown));
        assert_eq!(short(&learned, Some(&tk)), Some(want));
        assert_eq!(short("other.ck", Some(&tk)), None);
        assert_eq!(short(&learned, None), None);
        assert_eq!(command("score", PROGRAM, Path::new("mine.ck"), None), None);
        std::fs::remove_dir_all(&base).unwrap();
    }
}
