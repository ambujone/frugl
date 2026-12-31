//! `frugl chat` and the search for the model that it and `frugl serve` talk with.

use crate::fit::Budget;
use crate::help::unknown_option;
use crate::options::{Backend, Common, parse_image_tokens, positive};
use crate::program::program_dir;
use crate::sample::{open_params, with_logits};
use crate::{file_error, first_lines, hub, kinds, partner, pictures, predict, serve};
use frugl_front::Module;
use frugl_train::Device;
use frugl_train::names::{CONFIG, INDEX, TOKENIZER, WEIGHTS, model_file, name_of};
use std::path::Path;

/// The temperature of `frugl chat`. Small instruct models write better
/// replies when they take the likely tokens.
pub const CHAT_TEMPERATURE: f64 = 0.2;

/// The context of `frugl chat` with a model directory, if the model takes as
/// many tokens.
const CHAT_CONTEXT: usize = 1024;

/// `frugl chat`: a conversation with the model of a Hugging Face directory
/// or of a program, one message a line of stdin.
pub fn chat(path: &str, args: &[String]) -> Result<(), String> {
    let mut o = Common::new();
    o.temperature = CHAT_TEMPERATURE;
    let (mut tokens, mut system, mut context) = (512, None, None);
    let (mut images, mut image_tokens) = (Vec::new(), pictures::TOKENS);
    let mut rest = args.iter();
    while let Some(a) = rest.next() {
        if o.parse(a, &mut rest)? {
            continue;
        }
        match a.as_str() {
            "--tokens" => tokens = positive("--tokens", rest.next())? as usize,
            "--image" => {
                let file = Path::new(rest.next().ok_or("--image needs a file")?);
                images.push((file, pictures::read(file)?));
            }
            "--image-tokens" => image_tokens = parse_image_tokens(rest.next())?,
            "--system" => system = Some(rest.next().ok_or("--system needs text")?.clone()),
            "--context" => context = Some(positive("--context", rest.next())? as usize),
            _ => return Err(unknown_option("chat", a)),
        }
    }
    // A program that learned from text reads its characters from the data.
    let instruct = o.tokenizer.is_some() || !path.ends_with(".frugl");
    if o.prompt.is_some() || o.data.is_some() && instruct {
        return Err(
            "frugl chat reads the messages from stdin and takes no --prompt or --data".into(),
        );
    }
    o.pick_backend(false);
    let adapter = frugl_train::Adapter::find(Path::new(path))?;
    let path = &o.adapt(path, adapter.as_ref(), |o, model, need| {
        // Before the weights download, refuses an adapter or a model that frugl
        // cannot run and says if the model is larger than the memory.
        hub::local_checked(model, need, |dir| {
            let longest = serve::longest_context(dir)?.unwrap_or(usize::MAX);
            let context = context.unwrap_or(CHAT_CONTEXT.min(longest));
            let fit = |b: &Budget| serve::fit_serving(dir, o, Some(context), b, 0, Some(1), false);
            fit(&Budget::given(None))?.0.takes_adapter(o)?;
            match fit(&serve::serve_budget(o.device()).whole()) {
                Err(e) => {
                    // A GPU does not run a plan that is larger than its memory.
                    let how = match o.device() {
                        Device::Cpu => "",
                        _ => " with --backend c",
                    };
                    eprintln!(
                        "note: {e}\n  It can run slowly from the disk{how}. Ctrl-C stops the \
                         download"
                    );
                }
                Ok((_, fits)) if fits.experts > 0 && o.device() == Device::Cpu => eprintln!(
                    "note: the model does not fit in the memory. In 4 bits its experts stay on the \
                     disk: frugl chat $(frugl download {model} --weights q4) --weights q4. Ctrl-C \
                     stops the download"
                ),
                Ok((_, fits)) if fits.experts > 0 => eprintln!(
                    "note: the model is larger than the memory of the GPU. `frugl serve` runs it \
                     there and keeps experts in the computer's memory. Ctrl-C stops the download"
                ),
                Ok(_) => {}
            }
            Ok(())
        })
    })?;
    let shows = !images.is_empty();
    if shows && Path::new(path).is_dir() {
        context = context.or(Some(4 * image_tokens));
    }
    let most = if shows { image_tokens } else { 0 };
    let m = ChatModel::find("chat", path, &o, context, most, true)?;
    let eyes = m.eyes;
    // Before the text model is in memory.
    let mut seen = Vec::new();
    if shows {
        let eyes = eyes.as_ref().map_err(String::clone)?;
        for (file, picture) in images {
            seen.push(look(eyes, file, picture)?);
        }
    }
    o.load = Some(&m.load);
    o.tokenizer = m.tokenizer.as_deref();
    let weights = o.sampling_weights(&m.module);
    let t = o.trainer(&m.program, &m.src, &m.module, false)?;
    let template = match (&m.tokenizer, t.tokenizer()) {
        (Some(p), Some(tk)) => Some(frugl_train::Told::find(p, tk)?),
        _ => None,
    };
    let params = open_params(&t, &m.load)?;
    let (temperature, seed, device) = (o.temperature, o.seed, o.device());
    // A model that sorts texts or pulls fields out of them learned each by
    // itself, so the texts before must not sway its answer.
    let alone = template.is_some() && learned_alone(&m.program, &m.module, o.data);
    let mut dialog: Box<dyn partner::Partner> = match &template {
        Some(template) => {
            Box::new(t.dialog(template, system, temperature, seed, tokens, device)?)
        }
        None if system.is_some() => {
            return Err("--system is for an instruct model, this AI learned from text".into());
        }
        None => {
            let answers = t.answers(temperature, seed, tokens, device)?;
            if std::io::IsTerminal::is_terminal(&std::io::stdin()) {
                eprintln!(
                    "This AI knows what its text taught it and no more. Ask it something from \
                     there, such as: {}",
                    answers.first()
                );
            }
            Box::new(answers)
        }
    };
    for picture in seen {
        dialog.show(picture)?;
    }
    let show = |file: &Path| {
        let eyes = eyes.as_ref().map_err(String::clone)?;
        look(eyes, file, pictures::read(file)?)
    };
    let run = |logits: &mut frugl_train::Logits, cache: bool| {
        if !cache {
            eprintln!(
                "note: this model has no KV cache, so every token runs the whole forward model"
            );
        }
        let one = talk(&mut *dialog, logits, cache, (t.shape[1], alone), &show)?;
        if let (Some(n), true) = (one, alone) {
            eprintln!(
                "note: the model read {n} lines of stdin as {n} texts. Put a text of several lines \
                 on one line"
            );
        } else if let (Some(n), Some(_)) = (one, &template) {
            eprintln!(
                "note: the model read {n} lines of stdin as one conversation, as each line is a \
                 message. Put a text of several lines on one line and /reset on a line \
                 before each new text"
            );
        }
        Ok(())
    };
    with_logits(&o, &t, params, weights, run)
}

/// Whether the training file of `program` says that its model reads each text
/// by itself. A model without such a file reads a conversation.
fn learned_alone(program: &str, m: &Module, data: Option<&Path>) -> bool {
    let Some((_, file)) = m.train.as_ref().and_then(|t| t.data.first()) else {
        return false;
    };
    let file = frugl_train::data_path(program_dir(program), data, 0, file);
    file.is_file() && frugl_train::read_chats(&file).is_ok_and(|c| predict::alone(&c))
}

/// What a line of the chat is.
#[derive(PartialEq, Debug)]
enum Typed<'a> {
    Message(&'a str),
    Nothing,
    Reset,
    Exit,
    Help,
    Image(&'a str),
    /// No command that there is.
    Unknown(&'a str),
}

/// Reads `line`. A person at a terminal gets help for a command that does not
/// exist and leaves by the words of other programs. From a pipe those are texts.
fn typed(line: &str, terminal: bool) -> Typed<'_> {
    let word = |l: &str| l[1..].chars().all(|c| c.is_ascii_alphabetic());
    match line {
        "" => Typed::Nothing,
        "/exit" => Typed::Exit,
        "/reset" => Typed::Reset,
        "/help" | "/?" | "help" if terminal => Typed::Help,
        "/quit" | "/bye" | "exit" | "quit" if terminal => Typed::Exit,
        _ => match line.strip_prefix("/image ") {
            Some(file) => Typed::Image(file),
            None if terminal && line.starts_with('/') && word(line) => Typed::Unknown(line),
            None => Typed::Message(line),
        },
    }
}

/// The commands of the chat.
const HELP: &str = "/reset starts over, /exit or Ctrl-D ends the chat.";

/// What the text model reads for `picture`, from `file`. Says so if it was
/// made smaller.
fn look(
    eyes: &pictures::Eyes,
    file: &Path,
    picture: frugl_train::Rgb,
) -> Result<std::sync::Arc<frugl_train::Picture>, String> {
    let at = |e| format!("{}: {e}", file.display());
    let (picture, note) = eyes.fit(picture).map_err(at)?;
    if let Some(note) = note {
        eprintln!("note: {}", at(note));
    }
    eprintln!("reading {}...", file.display());
    eyes.see(&picture).map_err(at)
}

/// The files of a Hugging Face model's directory that `frugl chat` and
/// `frugl serve` read.
const MODEL_FILES: [&str; 4] = [CONFIG, WEIGHTS, TOKENIZER, "tokenizer_config.json"];

/// The bytes of `config`, the config.json of a model directory, for
/// command `cmd`.
pub fn model_config(cmd: &str, config: &Path) -> Result<Vec<u8>, String> {
    std::fs::read(config).map_err(|e| {
        format!(
            "{}: {}. frugl {cmd} takes a Hugging Face model's directory or a .frugl program",
            config.display(),
            frugl_train::io_message(&e)
        )
    })
}

/// Why a program is shown no pictures.
const PROGRAM_READS_TEXT: &str = "the program reads only text. Give the id or the directory of a \
                                  model that reads pictures, or a program that \
                                  `frugl new --chat --images` wrote";

/// The model of `frugl chat` and `frugl serve`: the program of a Hugging
/// Face model's directory and its params and tokenizer, or a program with
/// `--load` and `--tokenizer`.
pub struct ChatModel {
    pub program: String,
    pub src: String,
    pub module: Module,
    pub load: std::path::PathBuf,
    /// `None` for a program that learned from text, which only `frugl chat`
    /// takes.
    pub tokenizer: Option<std::path::PathBuf>,
    /// What reads pictures for it, or why it reads none.
    pub eyes: Result<pictures::Eyes, String>,
}

impl ChatModel {
    /// Fails if `o` loads an adapter that is not for this model, which its
    /// weights are not needed for.
    pub fn takes_adapter(&self, o: &Common) -> Result<(), String> {
        let Some(file) = o.load.filter(|_| o.lora.is_some()) else {
            return Ok(());
        };
        let dir = crate::program::program_dir(&self.program);
        frugl_train::Trainer::for_model(&self.module, dir, None)?.check_adapter(file)
    }

    /// The model at `path` for command `cmd`, which sees `context` tokens
    /// if it is a model directory. It reads pictures of up to `image_tokens`
    /// tokens if the model can, unless that is 0. The directory must have the
    /// weights if `need_weights`.
    pub fn find(
        cmd: &str,
        path: &str,
        o: &Common,
        context: Option<usize>,
        image_tokens: usize,
        need_weights: bool,
    ) -> Result<ChatModel, String> {
        let dir = Path::new(path);
        // A model directory gives the program, the params and the tokenizer.
        let (program, src, load, tokenizer, eyes);
        let (flag, without) = match cmd {
            "chat" => ("--image", "it runs without --image FILE"),
            _ => (
                "--image-tokens",
                "it was started without --image-tokens N. --image-tokens 1024 reads \
                 pictures of up to about a megapixel",
            ),
        };
        let shows_none = || format!("this frugl {cmd} reads no pictures, as {without}");
        if dir.is_dir() {
            let config = model_file(dir, CONFIG);
            let bytes = model_config(cmd, &config)?;
            let (index, whole) = (model_file(dir, INDEX), model_file(dir, WEIGHTS));
            let sharded = index.exists() && !whole.exists();
            let longest = frugl_train::hf_longest(&bytes)
                .map_err(|e| format!("{}: {e}", config.display()))?
                .unwrap_or(usize::MAX);
            let context = context.unwrap_or(CHAT_CONTEXT.min(longest));
            if context > longest {
                return Err(format!(
                    "a context of {context} tokens is longer than the {longest} that {path} \
                     takes. Use --context {longest} or less"
                ));
            }
            let new = frugl_train::NewOptions {
                batch: 1,
                context,
                file: "chat.frugl".into(),
                sharded,
                lora: o.lora.cloned(),
                tune: frugl_train::Tune::Text,
            };
            let weights = if sharded { index } else { whole };
            let vision = frugl_train::Vision::new(&bytes).and_then(|v| match image_tokens {
                0 => Err(shows_none()),
                _ => Ok(v),
            });
            // The interpreter keeps every value of the vision model in memory.
            if vision.is_ok() && o.backend == Some(Backend::Interp) {
                return Err(format!(
                    "this frugl {cmd} runs in the interpreter, which reads no pictures. Use \
                     --backend c, metal, cuda or vulkan, or leave out {flag}"
                ));
            }
            src = match vision {
                Ok(_) => frugl_train::hf_image_program(&bytes, &new),
                Err(_) => frugl_train::hf_program(&bytes, &new),
            }
            .map_err(|e| format!("{}: {e}", config.display()))?;
            crate::warn_unseen(&bytes);
            eyes = Some(vision.map(|vision| pictures::Eyes {
                vision,
                weights: weights.clone(),
                most: image_tokens,
                opts: o.c_options(),
                device: Some(o.device()),
            }));
            program = dir.join("chat.frugl").display().to_string();
            load = o.load.map_or(weights, Path::to_path_buf);
            // Qwen 4 has these files in a directory of their own.
            let compat = dir.join("tokenizer-compat/tokenizer.json");
            let own = [model_file(dir, TOKENIZER), compat];
            let own = own.iter().find(|f| f.exists()).unwrap_or(&own[0]);
            let file = o.tokenizer.unwrap_or(own).to_path_buf();
            // A tekken.json comes without one.
            let template = file.ends_with("tekken.json")
                || ["chat_template.jinja", "tokenizer_config.json"]
                    .iter()
                    .any(|f| file.with_file_name(f).exists());
            let named = |name| name_of(|f| dir.join(f).exists(), name);
            let missing: Vec<&str> = [
                (
                    !need_weights || o.load.is_some() || load.exists(),
                    named(WEIGHTS),
                ),
                (o.tokenizer.is_some() || file.exists(), named(TOKENIZER)),
                // A score of choices reads no conversations.
                (template || cmd == "score", "tokenizer_config.json"),
            ]
            .iter()
            .filter_map(|&(found, f)| (!found).then_some(f))
            .collect();
            if !missing.is_empty() {
                // Mistral's own files hold no template.
                let own = named(TOKENIZER) != TOKENIZER;
                let files = &MODEL_FILES[..if own { 3 } else { 4 }];
                let files: Vec<&str> = files.iter().map(|f| named(f)).collect();
                return Err(format!(
                    "{path} has no {}. frugl {cmd} needs these files from the model's Hugging \
                     Face page: {}. Weights split across several files need \
                     {} and every file it names",
                    missing.join(" and no "),
                    files.join(", "),
                    named(INDEX)
                ));
            }
            tokenizer = Some(file);
        } else {
            if !path.ends_with(".frugl") {
                return Err(format!(
                    "frugl {cmd} takes a Hugging Face model's directory or a .frugl program, got `{path}`"
                ));
            }
            let text = std::fs::read_to_string(path).map_err(|e| file_error(dir, &e))?;
            src = match context {
                Some(n) => with_context(&text, n).ok_or_else(|| {
                    format!(
                        "--context changes `const T = N;` in a program and {path} does not have \
                         that once. Write the context into the program"
                    )
                })?,
                None => text,
            };
            program = path.to_string();
            eyes = None;
            load = o
                .load
                .ok_or_else(|| {
                    format!(
                        "{cmd} needs --load FILE with a program, the file that `frugl train` \
                         wrote with --save"
                    )
                })?
                .to_path_buf();
            tokenizer = o.tokenizer.map(Path::to_path_buf);
        }
        let module = match frugl_front::compile(&src) {
            // The weights of a model directory are as they were published.
            Ok(m) if dir.is_dir() && o.load.is_none() && o.lora.is_none() => m.untrained(),
            Ok(m) if m.train.is_some() => m,
            Ok(_) => return Err(format!("`{program}` has no train block")),
            Err(errs) => {
                eprint!("{}", frugl_front::render_all(&errs, &program, &src));
                return Err(format!("could not compile `{program}`"));
            }
        };
        if module.train.as_ref().is_some_and(|t| !t.columns.is_empty()) {
            return Err(frugl_train::NO_TEXT.into());
        }
        // Before a tokenizer is asked for, which would not help.
        kinds::check_lines(&module, program_dir(&program), o.data, o.tokenizer)?;
        let text = || {
            let train = module.train.as_ref()?;
            let file = o.data.unwrap_or(Path::new(&train.data[0].1));
            file.extension().filter(|e| *e == "txt")
        };
        if tokenizer.is_none() && (cmd != "chat" || text().is_none()) {
            return Err(format!(
                "{cmd} needs --tokenizer with the tokenizer.json of an instruct model"
            ));
        }
        // Those of a model directory are there.
        let reads = module.graph.inputs.iter().any(|i| i.name == "image");
        let eyes = eyes.unwrap_or_else(|| match image_tokens {
            _ if !reads => Err(PROGRAM_READS_TEXT.into()),
            0 => Err(shows_none()),
            most => o.eyes(&module, program_dir(&program), most),
        });
        Ok(ChatModel {
            program,
            src,
            module,
            load,
            tokenizer,
            eyes,
        })
    }
}

/// The program `src` with a context of `n` tokens. None if it does not set
/// its context once as a number, as `frugl new` writes it.
fn with_context(src: &str, n: usize) -> Option<String> {
    let (before, rest) = src.split_once("const T = ")?;
    let (old, after) = rest.split_once(';')?;
    old.trim().parse::<usize>().ok()?;
    (!after.contains("const T = ")).then(|| format!("{before}const T = {n};{after}"))
}

/// A line that is there so soon was not typed after the reply.
const AT_ONCE: std::time::Duration = std::time::Duration::from_millis(5);

/// Reads messages from stdin, a line each, and writes the replies of
/// `dialog` to stdout as they come. `look` reads the pictures to show. At a
/// terminal it shows a prompt and how to stop. From a pipe a message that
/// gets no answer, such as one too long for the model, gets an empty line
/// and the error is returned after the last message. Gives the length of
/// the longest conversation if it came from a pipe and has several messages.
/// With `alone` each message starts over and it gives how many there were.
fn talk(
    dialog: &mut dyn partner::Partner,
    logits: &mut frugl_train::Logits,
    cache: bool,
    (context, alone): (usize, bool),
    look: &dyn Fn(&Path) -> Result<std::sync::Arc<frugl_train::Picture>, String>,
) -> Result<Option<usize>, String> {
    use std::io::{BufRead, IsTerminal, Write};
    let stdin = std::io::stdin();
    let terminal = stdin.is_terminal();
    let mut out = std::io::stdout();
    let io = |e: std::io::Error| format!("stdout: {}", frugl_train::io_message(&e));
    let help = match alone {
        true => "/exit or Ctrl-D ends the chat.",
        false => HELP,
    };
    if terminal {
        let what = match alone {
            true => "text and press Enter. It reads each one by itself.",
            false => "message and press Enter.",
        };
        eprintln!("Type a {what} {help}");
    }
    let mut lines = stdin.lock().lines();
    let (mut at, mut asked, mut unanswered) = (0, 0, Vec::new());
    // The messages since the last /reset and the most between two.
    let (mut since, mut most) = (0, 0);
    let mut pasted = false;
    loop {
        // Not before the next message, which would drop the picture for it.
        if alone && since > 0 {
            dialog.reset();
            since = 0;
        }
        if terminal {
            print!("> ");
            out.flush().map_err(io)?;
        }
        let asks = std::time::Instant::now();
        let Some(line) = lines.next() else { break };
        // Nobody types a line in this time, so the one before had more below it.
        if terminal && asked > 0 && !pasted && asks.elapsed() < AT_ONCE {
            pasted = true;
            eprintln!(
                "note: several lines came at once and each one is a {} of its own here. Put a text \
                 of several lines on one line",
                if alone { "text" } else { "message" }
            );
        }
        let line = line.map_err(|e| format!("stdin: {}", frugl_train::io_message(&e)))?;
        at += 1;
        // Notepad starts a file with this mark.
        let line = line.trim_start_matches('\u{feff}').trim();
        let line = match typed(line, terminal) {
            Typed::Message(text) => text,
            Typed::Nothing => continue,
            Typed::Exit => break,
            Typed::Reset => {
                dialog.reset();
                since = 0;
                continue;
            }
            Typed::Help => {
                eprintln!("{help}");
                continue;
            }
            Typed::Unknown(name) => {
                eprintln!("There is no {name}. {help}");
                continue;
            }
            Typed::Image(file) => {
                let shown = look(&pictures::typed_path(file)).and_then(|p| dialog.show(p));
                match shown {
                    Ok(()) => continue,
                    Err(e) if terminal => {
                        eprintln!("error: {e}");
                        continue;
                    }
                    Err(e) => return Err(e),
                }
            }
        };
        asked += 1;
        since += 1;
        most = most.max(since);
        let mut wrote = false;
        let mut write = |s: &str| {
            wrote |= !s.is_empty();
            print!("{}", crate::for_stdout(s));
            let _ = out.flush();
        };
        let reply = match dialog.say(line, logits, cache, &mut write) {
            Ok(r) => r,
            // A message too long for the context ends no conversation.
            Err(e) if terminal => {
                eprintln!("error: {e}");
                continue;
            }
            // Nor the messages after it in a pipe. Its empty line keeps
            // each answer on the line of its message.
            Err(e) if !wrote => {
                eprintln!("error: line {at}: {e}");
                println!();
                unanswered.push(at);
                continue;
            }
            Err(e) => return Err(e),
        };
        println!();
        if reply.dropped > 0 {
            eprintln!(
                "note: the conversation is longer than the {context} tokens the model reads, \
                 so its {} oldest messages were left out",
                reply.dropped
            );
        }
        match reply.end {
            frugl_train::End::Context => eprintln!(
                "note: the reply stopped where the conversation filled the {context} tokens the model reads"
            ),
            frugl_train::End::Length => {
                eprintln!("note: the reply stopped at {} tokens", reply.tokens.len())
            }
            frugl_train::End::Stop => {}
        }
        if terminal {
            println!();
        }
    }
    if !unanswered.is_empty() {
        return Err(format!(
            "{} of {asked} messages got no answer (lines {})",
            unanswered.len(),
            first_lines(&unanswered)
        ));
    }
    let many = if alone { asked } else { most };
    Ok(Some(many).filter(|&n| !terminal && n > 1))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_program_gets_the_context_asked_for() {
        let src = "const B = 4;  const T = 128;\nconst D = T / 2;\n";
        let wide = "const B = 4;  const T = 512;\nconst D = T / 2;\n";
        assert_eq!(with_context(src, 512).as_deref(), Some(wide));
        assert_eq!(with_context("const T = D * 2;", 512), None);
        assert_eq!(with_context("const T = 8; const T = 8;", 512), None);
    }

    #[test]
    fn a_person_gets_help_and_a_pipe_gets_answers() {
        for (line, person, pipe) in [
            ("/exit", Typed::Exit, Typed::Exit),
            ("/reset", Typed::Reset, Typed::Reset),
            (
                "/image a b.png",
                Typed::Image("a b.png"),
                Typed::Image("a b.png"),
            ),
            ("/help", Typed::Help, Typed::Message("/help")),
            ("exit", Typed::Exit, Typed::Message("exit")),
            ("/clear", Typed::Unknown("/clear"), Typed::Message("/clear")),
            (
                "/etc/hosts",
                Typed::Message("/etc/hosts"),
                Typed::Message("/etc/hosts"),
            ),
            (
                "exit the car",
                Typed::Message("exit the car"),
                Typed::Message("exit the car"),
            ),
        ] {
            assert_eq!(typed(line, true), person);
            assert_eq!(typed(line, false), pipe);
        }
    }
}
