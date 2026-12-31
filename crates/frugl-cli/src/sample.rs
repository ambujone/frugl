//! `frugl sample` and the running of a trained model, which `chat` and `score` do too.

use crate::help::unknown_option;
use crate::job::lines;
use crate::options::{Backend, Common, check_output, num, positive};
use crate::train::missing_line;
use crate::{file_error, from_disk};
use frugl_front::Module;
use frugl_interp::Env;
use frugl_train::{Message, Replies, Role};
use std::path::Path;
use std::time::{Duration, Instant};

pub fn sample(path: &str, src: &str, m: &Module, args: &[String]) -> Result<(), String> {
    let mut o = Common::new();
    let mut tokens = 200;
    let (mut prompts, mut rows) = (Vec::new(), None);
    let (mut file, mut samples, mut out, mut system) = (None, None, None, None);
    let mut rest = args.iter();
    while let Some(a) = rest.next() {
        match a.as_str() {
            "--tokens" => tokens = num("--tokens", rest.next())? as usize,
            "--prompt" => prompts.push(rest.next().ok_or("--prompt needs text")?.as_str()),
            "--rows" => rows = Some(positive("--rows", rest.next())? as usize),
            "--prompts" => file = Some(Path::new(rest.next().ok_or("--prompts needs a file")?)),
            "--samples" => samples = Some(positive("--samples", rest.next())? as usize),
            "--system" => system = Some(rest.next().ok_or("--system needs text")?.as_str()),
            "-o" => out = Some(Path::new(rest.next().ok_or("-o needs a file")?)),
            _ if o.parse(a, &mut rest)? => {}
            _ => return Err(unknown_option("sample", a)),
        }
    }
    let file = match file {
        Some(_) if !prompts.is_empty() => {
            return Err("--prompts reads the prompts from a file, so it takes no --prompt".into());
        }
        Some(path) => Some(PromptFile {
            path,
            samples: samples.unwrap_or(1),
            system,
            out,
        }),
        None if samples.is_some() || system.is_some() || out.is_some() => {
            return Err("--samples, --system and -o are for --prompts FILE".into());
        }
        None => None,
    };
    o.prompt = prompts.first().copied();
    let load = o.loaded("sample")?;
    let weights = o.sampling_weights(m);
    o.pick_backend(false);
    let t = o.trainer(path, src, m, false)?;
    if let Some(file) = file {
        if let Some(out) = file.out {
            check_output("-o", out, (path, m), &o, &[load, file.path])?;
        }
        return sample_prompts(&o, &t, load, weights, tokens, rows, &file);
    }
    if prompts.len() > 1 || rows.is_some() {
        return sample_rows(&o, &t, load, weights, &prompts, tokens, rows);
    }
    let s = o.sampling(&t, tokens);
    t.check_sampling(&s)?;
    if let (Err(e), None) = (&t.kv, t.draft) {
        eprintln!(
            "note: this model has no KV cache, so every token runs the whole forward model: {e}"
        );
    }
    let params = open_params(&t, load)?;
    let text = if o.backend != Some(Backend::Interp) {
        // The params go straight into the sampler's memory.
        t.sample_from(&o.build_sampler(&t, weights, &params)?, params, &s)?
    } else {
        t.sample(&interp_env(&o, &t, params, weights)?, &s)?
    };
    println!("{}{}", s.prompt, crate::for_stdout(&text));
    Ok(())
}

/// The most rows that `frugl sample` runs at once without `--rows`.
pub const SAMPLE_ROWS: usize = 16;

/// `frugl sample` with several prompts or `--rows`: generates the texts
/// several at once, each in a row of the model with its own KV cache, and
/// prints them in the order of the prompts with a line `---` between
/// them. Text `k` draws with seed `--seed + k`.
fn sample_rows(
    o: &Common,
    t: &frugl_train::Trainer,
    load: &Path,
    weights: frugl_train::Weights,
    prompts: &[&str],
    tokens: usize,
    rows: Option<usize>,
) -> Result<(), String> {
    let first = o.sampling(t, tokens);
    let mut all = vec![first.clone()];
    for (k, p) in prompts.iter().enumerate().skip(1) {
        all.push(frugl_train::Sampling {
            prompt: p.to_string(),
            seed: o.seed + k as u64,
            ..first.clone()
        });
    }
    for s in &all {
        t.check_sampling(s)?;
    }
    let rows = rows.unwrap_or(all.len().min(SAMPLE_ROWS));
    let params = open_params(t, load)?;
    let texts = with_rows(
        o,
        t,
        params,
        weights,
        rows,
        usize::MAX,
        |model| match model {
            Rows::Compiled(sampler, params) => t.sample_rows_from(sampler, params, o.seed, &all),
            Rows::Interp(env) => t.sample_rows(env, &all, rows),
        },
    )?;
    for (k, (s, text)) in all.iter().zip(texts).enumerate() {
        if k > 0 {
            println!("---");
        }
        println!("{}{}", s.prompt, crate::for_stdout(&text));
    }
    Ok(())
}

/// A model that samples several rows at once, as [`with_rows`] gives it.
enum Rows<'a> {
    /// A compiled sampler and the params to load into it.
    Compiled(&'a frugl_train::Sampler, frugl_train::Params),
    /// The interpreter with the params.
    Interp(&'a Env<f32>),
}

/// The params of the file `load`. Notes those that it does not hold.
pub fn open_params(t: &frugl_train::Trainer, load: &Path) -> Result<frugl_train::Params, String> {
    if load
        .metadata()
        .is_err_and(|e| e.kind() == std::io::ErrorKind::NotFound)
    {
        let folder = match load.parent().map(Path::display).map(|d| d.to_string()) {
            Some(d) if !d.is_empty() => crate::shell_arg(&d),
            _ => ".".into(),
        };
        let from = match load.file_name().and_then(|n| n.to_str()) {
            Some("model.safetensors") => {
                "Copy it from the folder that `frugl download MODEL` prints".into()
            }
            Some("learned.safetensors") => format!(
                "`frugl train {folder}` writes it. If that runs already wait for it with `frugl \
                 status {folder} --wait 60`"
            ),
            _ => "`frugl train` writes this file with --save".to_string(),
        };
        return Err(format!(
            "{}: No such file or directory. {from}",
            load.display()
        ));
    }
    let params = t.open_from(load)?;
    if let Some(line) = missing_line(t, &params) {
        eprintln!("note: {line}");
    }
    Ok(params)
}

/// The environment of the interpreter with `params`. It computes in f32 on
/// the values that the compiled models would hold.
pub fn interp_env(
    o: &Common,
    t: &frugl_train::Trainer,
    params: frugl_train::Params,
    weights: frugl_train::Weights,
) -> Result<Env<f32>, String> {
    let mut params = params.read()?;
    t.store_weights(&mut params, weights)?;
    t.start_env::<f32>(frugl_train::RunOptions {
        from: Some(params),
        seed: o.seed,
        ..Default::default()
    })
}

/// Runs `f` with the logits of a model of one row with `params` and whether
/// it keeps a KV cache.
pub fn with_logits<R>(
    o: &Common,
    t: &frugl_train::Trainer,
    params: frugl_train::Params,
    weights: frugl_train::Weights,
    f: impl FnOnce(&mut frugl_train::Logits, bool) -> Result<R, String>,
) -> Result<R, String> {
    if o.backend != Some(Backend::Interp) {
        t.with_sampler(&o.build_sampler(t, weights, &params)?, params, o.seed, f)
    } else {
        t.with_env(&interp_env(o, t, params, weights)?, f)
    }
}

/// Runs `f` with a sampler of `rows` and `params` for prompts of up to `longest`
/// tokens, or with `--backend interp`, with the params in the interpreter.
fn with_rows<R>(
    o: &Common,
    t: &frugl_train::Trainer,
    params: frugl_train::Params,
    weights: frugl_train::Weights,
    rows: impl Into<Replies>,
    longest: usize,
    f: impl FnOnce(Rows) -> Result<R, String>,
) -> Result<R, String> {
    let rows = rows.into();
    if t.in_turn() && rows.rows() > 1 {
        eprintln!("note: this model samples one text after another");
    }
    if o.backend != Some(Backend::Interp) {
        let opts = o.c_options();
        let sampler = t.build_row_sampler(&opts, o.device(), weights, rows, longest, || {
            o.compiling(&opts)
        })?;
        from_disk::say(t, &sampler, &params, rows.rows());
        o.say_no_blas(sampler.device, &sampler.gemm);
        f(Rows::Compiled(&sampler, params))
    } else {
        f(Rows::Interp(&interp_env(o, t, params, weights)?))
    }
}

/// Runs `f` with the logits of a model of `rows` rows at once with
/// `params`, compiled or with `--backend interp` in the interpreter. Fails
/// for a recurrent model, which runs one row.
pub fn with_row_logits<R>(
    o: &Common,
    t: &frugl_train::Trainer,
    params: frugl_train::Params,
    weights: frugl_train::Weights,
    rows: usize,
    f: impl FnOnce(&mut frugl_train::RowLogits) -> Result<R, String>,
) -> Result<R, String> {
    with_rows(
        o,
        t,
        params,
        weights,
        rows,
        usize::MAX,
        |model| match model {
            Rows::Compiled(sampler, params) => t.with_row_sampler(sampler, params, o.seed, f),
            Rows::Interp(env) => t.with_rows_env(env, rows, f),
        },
    )
}

/// Draws a reply to every prompt of `all`, `rows` at once. Gives `each` the
/// replies of a group of rows as soon as they are done. Returns how long they
/// took, without the time to compile the model.
pub fn reply_rows(
    o: &Common,
    t: &frugl_train::Trainer,
    params: frugl_train::Params,
    weights: frugl_train::Weights,
    rows: impl Into<Replies>,
    all: &[frugl_train::TokenSampling],
    each: impl FnMut(Vec<frugl_train::Sampled>) -> Result<(), String>,
) -> Result<Duration, String> {
    let rows = rows.into();
    let longest = all.iter().map(|s| s.prompt.len()).max().unwrap_or(1);
    with_rows(o, t, params, weights, rows, longest, |model| {
        let start = Instant::now();
        match model {
            Rows::Compiled(sampler, params) => {
                t.sample_tokens_from(sampler, params, o.seed, all, each)?
            }
            Rows::Interp(env) => t.sample_tokens(env, all, rows.rows(), each)?,
        }
        Ok(start.elapsed())
    })
}

/// Draws a reply to each of `all`, which has the pictures next to it. One at a
/// time, as a model that reads pictures has one row. Returns how long they
/// took, without the time to compile the model.
pub fn reply_to_pictures<'a>(
    o: &Common,
    t: &frugl_train::Trainer,
    params: frugl_train::Params,
    weights: frugl_train::Weights,
    all: impl Iterator<Item = (&'a frugl_train::TokenSampling, &'a Vec<frugl_train::Placed>)>,
    mut each: impl FnMut(Vec<frugl_train::Sampled>) -> Result<(), String>,
) -> Result<Duration, String> {
    with_logits(o, t, params, weights, |logits, cache| {
        let start = Instant::now();
        let mut context = t.context(o.device());
        for (s, pictures) in all {
            context.reset();
            context.append_with(&s.prompt, pictures.clone());
            let mut draw = frugl_train::Draw::new(s.temperature, s.tokens);
            draw.logits = s.logprob;
            let (mut rng, mut tokens) = (frugl_train::Rng(s.seed), Vec::new());
            let mut logprob = 0.0;
            let mut keep = |token, logits: Option<&[f64]>| {
                if let Some(logits) = logits {
                    logprob += frugl_train::log_softmax(logits)[token as usize];
                }
                tokens.push(token);
                true
            };
            let (end, _) = context.generate(logits, cache, &draw, &s.stops, &mut rng, &mut keep)?;
            let stop = match (end, s.stops.first()) {
                (frugl_train::End::Stop, Some(&token)) => frugl_train::Stop::Token(token),
                _ => frugl_train::Stop::Length,
            };
            each(vec![frugl_train::Sampled {
                tokens,
                stop,
                logprob,
            }])?;
        }
        Ok(start.elapsed())
    })
}

/// The prompts of `frugl sample --prompts FILE`, how many replies to draw
/// for each and where to write them.
struct PromptFile<'a> {
    path: &'a Path,
    samples: usize,
    /// The system message of the prompts that have none.
    system: Option<&'a str>,
    /// `-o FILE`, or else stdout.
    out: Option<&'a Path>,
}

/// `frugl sample --prompts FILE`: draws `file.samples` replies of up to
/// `tokens` tokens to each prompt of the file, written as the chat
/// template of the tokenizer writes it, several at once in rows of the
/// model. Writes one JSON line for each reply, in order, a group of rows
/// at a time, and says on stderr how many are done. Reply `k`, counted
/// over all prompts, draws with seed `--seed + k`.
fn sample_prompts(
    o: &Common,
    t: &frugl_train::Trainer,
    load: &Path,
    weights: frugl_train::Weights,
    tokens: usize,
    rows: Option<usize>,
    file: &PromptFile,
) -> Result<(), String> {
    use std::io::Write;
    let (Some(tk_path), Some(tk)) = (o.tokenizer, t.tokenizer()) else {
        return Err(
            "--prompts needs --tokenizer with the tokenizer.json of an instruct model".into(),
        );
    };
    let template = frugl_train::Template::find(tk_path, tk)?;
    let stops = template.stops(tk)?;
    let mut prompts = frugl_train::read_prompts(file.path)?;
    if let Some(text) = file.system {
        for p in &mut prompts {
            if p.messages[0].role != Role::System {
                p.messages.insert(0, Message::new(Role::System, text));
            }
        }
    }
    let context = t.shape[1];
    let mut all = Vec::new();
    // The lines of the prompts that leave no room for a reply.
    let (mut long, mut longest) = (Vec::new(), 0);
    for p in &prompts {
        let at = |e: String| format!("{}:{}: {e}", file.path.display(), p.line);
        let (prompt, _) = template.tokens(tk, &p.messages, &[], true).map_err(at)?;
        if prompt.len() >= context {
            long.push(p.line);
            longest = longest.max(prompt.len());
            continue;
        }
        for _ in 0..file.samples {
            all.push(frugl_train::TokenSampling {
                prompt: prompt.clone(),
                tokens,
                temperature: o.temperature,
                seed: o.seed + all.len() as u64,
                stops: stops.clone(),
                logprob: false,
            });
        }
    }
    if !long.is_empty() {
        let (them, longest_of) = match long.len() {
            1 => ("The prompt", "It has"),
            _ => ("The prompts", "The longest has"),
        };
        return Err(format!(
            "{}: {them} on {} leave{} no room for a reply in the context of {context} tokens. \
             {longest_of} {longest} tokens. Make {} shorter or set a larger T in the program",
            file.path.display(),
            lines(&long),
            if long.len() == 1 { "s" } else { "" },
            if long.len() == 1 { "it" } else { "them" },
        ));
    }
    // Open the output before the long part, so that a bad path fails first.
    let params = open_params(t, load)?;
    let mut out: Box<dyn std::io::Write> = match file.out {
        Some(path) => {
            let f = std::fs::File::create(path).map_err(|e| file_error(path, &e))?;
            Box::new(std::io::BufWriter::new(f))
        }
        None => Box::new(std::io::BufWriter::new(std::io::stdout().lock())),
    };
    let to = |e: std::io::Error| match file.out {
        Some(path) => file_error(path, &e),
        None => format!("stdout: {}", frugl_train::io_message(&e)),
    };
    // Each group of rows is written as soon as it is done, so a run that
    // stops keeps the replies before it.
    let (total, mut done, mut cut) = (all.len(), 0, 0);
    let each = |group: Vec<frugl_train::Sampled>| {
        for reply in &group {
            let (s, p) = (&all[done], &prompts[done / file.samples]);
            let line = reply_line(p, done % file.samples, s, reply, tk);
            writeln!(out, "{line}").map_err(to)?;
            cut += usize::from(reply.stop == frugl_train::Stop::Length);
            done += 1;
        }
        out.flush().map_err(to)?;
        eprintln!("sampled {done} of {total} replies");
        Ok(())
    };
    let rows = rows.unwrap_or_else(|| {
        let most = all.len().min(SAMPLE_ROWS);
        // Whole prompts, so that all replies to each run together, if that
        // leaves out a quarter of the rows at most.
        let over = most % file.samples;
        if over * 4 <= most { most - over } else { most }
    });
    // As many replies in a row of rows go to one prompt, which is then read once.
    let same = common_divisor(rows, file.samples);
    let rows = Replies {
        prompts: rows / same,
        each: same,
    };
    reply_rows(o, t, params, weights, rows, &all, each)?;
    if cut > 0 {
        eprintln!(
            "{cut} of {total} replies were cut off, with `\"end\":\"length\"`. For whole ones give a \
             larger --tokens or set a larger T in the program"
        );
    }
    Ok(())
}

/// The largest number that divides both `a` and `b`.
fn common_divisor(a: usize, b: usize) -> usize {
    match b {
        0 => a,
        _ => common_divisor(b, a % b),
    }
}

/// The JSON line of reply `k` to prompt `p`, which drew `reply` for `s`:
/// the prompt's line in its file and `id` if it has one, `k`, the seed,
/// why the reply ended (`stop` at a token that ends it, which it leaves
/// out, or `length`), its text and its tokens.
fn reply_line(
    p: &frugl_train::Prompt,
    k: usize,
    s: &frugl_train::TokenSampling,
    reply: &frugl_train::Sampled,
    tk: &frugl_train::Tokenizer,
) -> String {
    use frugl_train::json::{Json, quote};
    let id = match &p.id {
        Some(Json::Str(id)) => format!(",\"id\":{}", quote(id)),
        Some(Json::Num(id)) => format!(",\"id\":{id}"),
        _ => String::new(),
    };
    let end = match reply.stop {
        frugl_train::Stop::Token(_) => "stop",
        frugl_train::Stop::Length => "length",
    };
    let tokens: Vec<String> = reply.tokens.iter().map(u32::to_string).collect();
    format!(
        r#"{{"line":{}{id},"try":{k},"seed":{},"end":"{end}","text":{},"tokens":[{}]}}"#,
        p.line,
        s.seed,
        quote(&tk.decode_after(&s.prompt, &reply.tokens)),
        tokens.join(",")
    )
}
