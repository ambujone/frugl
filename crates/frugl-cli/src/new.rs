//! `frugl new`: a program for a model of Hugging Face or PyTorch. `job.rs` has `--job`.

use crate::help::unknown_option;
use crate::options::{base_model, count, parse_weights};
use crate::train::unused;
use crate::{dir_of, file_error, hub, job, list, shell_arg, tune};
use frugl_train::names::{CONFIG, INDEX, TOKENIZER, WEIGHTS, model_file, name_of, with_names};
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

pub fn new(path: &str, args: &[String]) -> Result<(), String> {
    if args.iter().any(|a| a == "--job") {
        return job::command(path, args);
    }
    // The files of `torch.save` get the error that says how to export.
    let kind = Path::new(path).extension().unwrap_or_default();
    if ["pt2", "pt", "pth"]
        .iter()
        .any(|e| kind.eq_ignore_ascii_case(e))
    {
        return from_torch(Path::new(path), args);
    }
    let folder = Path::new(path);
    let adapter = frugl_train::Adapter::find(folder)?;
    if job::is_data(path) {
        return Err(job::choose(path));
    }
    if folder.is_dir() && adapter.is_none() && !model_file(folder, CONFIG).exists() {
        if model_file(folder, TOKENIZER).exists() {
            return Err(format!(
                "{path} has no config.json. Copy that file of the model into it"
            ));
        }
        return Err(format!(
            "{path} has no config.json, so it is no model. {}",
            job::choose(path)
        ));
    }
    let mut o = frugl_train::NewOptions {
        batch: 4,
        context: 128,
        file: String::new(),
        sharded: false,
        lora: None,
        tune: frugl_train::Tune::Text,
    };
    let (mut out, mut lora, mut targets, mut alpha) = (None, None, None, None);
    let (mut weights, mut batch, mut chat, mut grpo) = (None, None, false, false);
    let (mut images, mut rows) = (false, None);
    let mut rest = args.iter();
    while let Some(a) = rest.next() {
        match a.as_str() {
            "-o" => out = Some(Path::new(rest.next().ok_or("-o needs a file")?)),
            "--batch" => batch = Some(count(a, rest.next())?),
            "--rows" => rows = Some(count(a, rest.next())?),
            "--context" => o.context = count(a, rest.next())?,
            "--lora" => lora = Some(count(a, rest.next())?),
            "--chat" => chat = true,
            "--images" => images = true,
            "--grpo" => grpo = true,
            "--weights" => weights = Some(parse_weights(rest.next())?),
            "--lora-targets" => {
                let v = rest
                    .next()
                    .ok_or("--lora-targets needs a list such as q,v or all")?;
                targets = Some(
                    frugl_train::Lora::targets(v)
                        .map_err(|e| format!("bad --lora-targets `{v}`: {e}"))?,
                );
            }
            "--lora-alpha" => {
                let v = rest.next().ok_or("--lora-alpha needs a number")?;
                let bad = format!("bad --lora-alpha `{v}`: expected a number above 0");
                let a = v.parse::<f64>().ok().filter(|a| a.is_finite() && *a > 0.0);
                alpha = Some(a.ok_or(bad)?);
            }
            _ => return Err(unknown_option("new", a)),
        }
    }
    if let (Some(_), true) = (
        &adapter,
        lora.is_some() || targets.is_some() || alpha.is_some(),
    ) {
        return Err(format!(
            "{path} has an adapter, which sets the rank, the scale and the layers. Leave out \
             --lora, --lora-targets and --lora-alpha"
        ));
    }
    let adapts = lora.is_some() || adapter.is_some();
    if !adapts && (targets.is_some() || alpha.is_some()) {
        return Err("--lora-targets and --lora-alpha need --lora RANK".into());
    }
    let whole = !adapts && weights.is_some();
    if whole && weights != Some(frugl_train::Weights::Bf16) {
        return Err("without --lora RANK every weight trains, which takes --weights bf16".into());
    }
    if images && !chat {
        return Err("--images needs --chat, as the pictures are in conversations".into());
    }
    // A GRPO step trains on a group of B replies, 8 by default as in
    // `frugl fit --task grpo`.
    (o.tune, o.batch) = match (chat, grpo) {
        (true, true) => return Err("--grpo trains on prompts, so it does not take --chat".into()),
        (false, true) if batch == Some(1) => {
            return Err(
                "--grpo learns from how much better a reply is than the others to the same \
                 prompt, so --batch has to be 2 or more"
                    .into(),
            );
        }
        (true, false) => (frugl_train::Tune::Chat, batch.unwrap_or(4)),
        (false, true) => (frugl_train::Tune::Grpo, batch.unwrap_or(8)),
        (false, false) => (frugl_train::Tune::Text, batch.unwrap_or(4)),
    };
    if let Some(rows) = rows {
        if grpo || images {
            return Err("--rows goes with neither --grpo nor --images".into());
        }
        if !o.batch.is_multiple_of(rows) || o.batch == rows {
            return Err(format!(
                "--rows {rows} has to divide the {} rows of --batch into two parts or more",
                o.batch
            ));
        }
    }
    let out = out.ok_or("new needs -o FILE.frugl")?;
    program_name(out)?;
    o.file = out.file_name().unwrap().to_string_lossy().into_owned();
    let id = path;
    let unpacked = match kind.eq_ignore_ascii_case("gguf") || is_gguf(folder) {
        true => Some(from_gguf(folder, out)?),
        false => None,
    };
    let path = unpacked.as_deref().unwrap_or(path);
    let model = adapter.as_ref().map_or(Ok(path), |a| base_model(path, a))?;
    let path = &hub::config(model)?;
    // Larger models split their weights across several files with an
    // index. The config's directory says which this model does.
    let dir = Path::new(path).parent().unwrap_or(Path::new("."));
    o.sharded = model_file(dir, INDEX).exists() && !model_file(dir, WEIGHTS).exists();
    let config = std::fs::read(path).map_err(|e| file_error(Path::new(path), &e))?;
    // The library of Hugging Face reads no files that only Mistral has.
    let library = path.ends_with(CONFIG);
    if library && hub::is_id(id) && !Path::new(id).exists() && !frugl_train::hf_knows(&config) {
        let own =
            |a: &&String| a.starts_with("--") && !["--batch", "--context"].contains(&a.as_str());
        if let Some(a) = args.iter().find(own) {
            return Err(format!(
                "{id}: {a} is for the language models that frugl has a program for. Leave it out"
            ));
        }
        return from_library(id, out, [o.batch, o.context]);
    }
    // LoRA on every linear layer, the MLP's too, comes closest to a full
    // fine-tune ("LoRA Without Regret", Thinking Machines, 2025). The
    // experts of a mixture get one only if the targets name them.
    o.lora = lora.map(|rank| {
        let targets = targets.unwrap_or_else(|| frugl_train::hf_lora_targets(&config));
        let mut l = frugl_train::Lora::new(rank, targets);
        l.alpha = alpha.unwrap_or(l.alpha);
        l.weights = weights;
        l
    });
    if let Some(a) = &adapter {
        let weights = weights.or(a.lora.weights);
        o.lora = Some(frugl_train::Lora {
            weights,
            ..a.lora.clone()
        });
    }
    let write = match images {
        true => frugl_train::hf_image_program,
        false => frugl_train::hf_program,
    };
    let write = |o: &frugl_train::NewOptions| match write(&config, o) {
        Ok(src) => Ok(with_names(src, dir)),
        Err(e) => Err(format!("{path}: {e}")),
    };
    let mut src = match unpacked.is_some() && lora.is_some() {
        true => lora_on_gguf(dir, &o, write)?,
        false => write(&o)?,
    };
    if unpacked.is_some() {
        src = frugl_train::beside_gguf(&src);
    }
    if whole {
        train_in_bf16(&mut src).map_err(|e| format!("{path}: {e}"))?;
    }
    if let Some(rows) = rows {
        in_rows(&mut src, o.batch, rows).map_err(|e| format!("{path}: {e}"))?;
    }
    let further = (adapter.as_ref())
        .map(|a| train_further(&mut src, a, model, out, o.sharded))
        .transpose()?;
    // A program that is there stays until the new one is whole.
    frugl_train::write_bytes(out, src.as_bytes())?;
    println!("wrote {}", out.display());
    // On stderr, as scripts read what was written.
    crate::warn_unseen(&config);
    eprintln!("{}", new_next(out, dir, &o, images, further));
    Ok(())
}

/// The program that `write` makes with the options `o` for a LoRA on the GGUF
/// file in the folder `dir`. It stores the weights as the file does, unless `o`
/// says how.
pub fn lora_on_gguf(
    dir: &Path,
    o: &frugl_train::NewOptions,
    write: impl Fn(&frugl_train::NewOptions) -> Result<String, String>,
) -> Result<String, String> {
    let src = write(o)?;
    // Those of a ternary model stay as they are.
    if src.contains("\n  store     ternary ") {
        return Ok(src);
    }
    let own = o.lora.as_ref().is_some_and(|l| l.weights.is_none());
    let mut q4 = o.clone();
    if let Some(l) = &mut q4.lora {
        l.weights = Some(frugl_train::Weights::Q4);
    }
    let stored = match own {
        true => frugl_train::store_as_gguf(&write(&q4)?, dir)?,
        false => None,
    };
    frugl_train::keep_norms(&stored.unwrap_or(src), dir)
}

/// Makes the program `src` store the params that it trains in bf16.
fn train_in_bf16(src: &mut String) -> Result<(), String> {
    // A train block takes one `store`.
    if src.lines().any(|l| l.starts_with("  store ")) {
        return Err(
            "this model needs some weights in more than 4 or 8 bits, and frugl cannot train every \
             weight of such a model in bf16 yet. Add --lora 16 to train a LoRA"
                .into(),
        );
    }
    let allow = SMALL.lines().last().unwrap_or("").replacen("// ", "", 1);
    let lines = format!("  store     bf16 for params;\n{allow}");
    tune::swap(src, "the program", SMALL, &lines)
}

/// Whether the file `path` starts as a GGUF file does. Those of Ollama have no
/// name that says so.
fn is_gguf(path: &Path) -> bool {
    let mut first = [0; 4];
    let read = std::fs::File::open(path).and_then(|mut f| f.read_exact(&mut first));
    read.is_ok() && &first == b"GGUF"
}

/// Makes each layer of the program `src` run on `rows` rows of its `batch` at a
/// time. What a layer holds between its first and last value then takes the
/// memory of so many rows. All parts run before the next layer, so the weights of
/// a layer are read once for all of them.
fn in_rows(src: &mut String, batch: usize, rows: usize) -> Result<(), String> {
    let line = |src: &str, start: &str| {
        let at = src.lines().find(|l| l.starts_with(start));
        at.map(str::to_string)
    };
    let forward = ["Qwen3_5", "Qwen4", "Mistral5", "Llama", "Qwen3"]
        .iter()
        .find_map(|m| line(src, &format!("fn forward(m: {m}, idx: i32[B, T]")));
    if let Some(forward) = &forward {
        layer_apart(src, forward);
    }
    let kinds = ["linear_layer", "full_layer", "layer"];
    let kinds = kinds.map(|k| Some((k, line(src, &format!("fn {k}("))?)));
    let kinds: Vec<_> = kinds.into_iter().flatten().collect();
    let Some(forward) = forward.filter(|_| !kinds.is_empty()) else {
        return Err(
            "--rows is for Llama, the dense Qwen3 and the text models of Qwen 3.5, Qwen4 and \
             Mistral 5 for now, leave it out"
                .into(),
        );
    };
    let whole = |line: &str| line.replace("[B, T", "[ALL, T");
    let mut each = String::new();
    for (kind, header) in kinds {
        // The names of its arguments, of which `x` has the rows.
        let args = header
            .split(['(', ','])
            .filter_map(|a| a.trim().split_once(": "));
        let args: Vec<&str> = args.map(|(name, _)| name).collect();
        let args = args.join(", ");
        let parts = (0..batch / rows).map(|p| {
            let x = format!(", x[{p} * B:{} * B], ", p + 1);
            format!("{kind}({})", args.replacen(", x, ", &x, 1))
        });
        each += &format!(
            "// {kind} on B rows at a time.\n{}\n  return concat({},\n                axis = 0);\n}}\n\n",
            whole(&header).replacen("fn ", "fn each_", 1),
            parts.collect::<Vec<_>>().join(",\n                "),
        );
        *src = src.replace(&format!(" x = {kind}("), &format!(" x = each_{kind}("));
    }
    // What Qwen4 does between the layers takes any number of rows.
    for f in ["start", "stream_norm", "mix", "add_grams"] {
        *src = src.replace(&format!("\nfn {f}("), &format!("\nfn {f}[B]("));
    }
    tune::swap(src, "the program", &forward, &(each + &whole(&forward)))?;
    let rows = format!("const ALL = {batch};  const B = {rows};");
    tune::swap(src, "the program", &format!("const B = {batch};"), &rows)?;
    // The batches that the train block reads.
    *src = src.replace("\", B, T", "\", ALL, T");
    if !src.contains(SMALL) {
        return Err("--rows trains a LoRA or in f32 for now, add --lora 16".into());
    }
    // What waits for the backward pass is then mostly the inputs of the layers.
    let allow = "  // To fit a small budget, the planner may store activations in bf16. This
  // changes the results a little.
  allow     store bf16 for activations;";
    tune::swap(src, "the program", SMALL, allow)
}

/// Moves what the loop over the layers in `forward` of `src` does into a function
/// of its own, if all layers are of one kind.
fn layer_apart(src: &mut String, forward: &str) -> Option<()> {
    let (start, end) = ("\n  for l in 0..L {\n", "\n  }\n");
    let model = forward.strip_prefix("fn forward(m: ")?.split_once(',')?.0;
    let at = src.find(forward)?;
    let from = at + src[at..].find(start)?;
    let to = from + src[from..].find(end)?;
    // The same lines with two spaces less.
    let body = src[from + start.len()..to].replace("\n  ", "\n");
    let body = body.strip_prefix("  ")?;
    let layer = format!(
        "fn layer(m: {model}, x: f32[B, T, C], l: int, ct: f32[T, R], st: f32[T, R]) -> f32[B, T, C] {{\n  \
         var x = x;\n{body}\n  return x;\n}}\n\n"
    );
    let call = "\n  for l in 0..L { x = layer(m, x, l, ct, st); }\n";
    src.replace_range(from..to + end.len(), call);
    src.insert_str(at, &layer);
    Some(())
}

/// Puts what the program `out` needs from the GGUF file `path` next to it, with
/// a link to the file. Gives the path of the model's `config.json`.
fn from_gguf(path: &Path, out: &Path) -> Result<String, String> {
    let dir = dir_of(out);
    std::fs::create_dir_all(dir).map_err(|e| file_error(dir, &e))?;
    println!(
        "reading {}. A link to it and its tokenizer go to {}",
        path.display(),
        dir.display()
    );
    frugl_train::import_gguf(path, dir)?;
    Ok(dir.join("config.json").display().to_string())
}

/// What a program says about a small budget. One that stores its params in
/// bf16 takes the line at the end.
const SMALL: &str = "  // To fit a small budget, let the planner store activations in bf16 and
  // the optimizer state in int8. This changes the results a little.
  // allow     store bf16 for activations, store int8 for optimizer;";

/// Makes the program `src` for `out` train the adapter `a` of `model` further,
/// from the files where they are after a download. Gives the command.
fn train_further(
    src: &mut String,
    a: &frugl_train::Adapter,
    model: &str,
    out: &Path,
    sharded: bool,
) -> Result<String, String> {
    let need = match a.tokenizer {
        Some(_) => hub::Need::Text,
        None => hub::Need::Model,
    };
    // Before the weights of the model download.
    let m =
        frugl_front::compile(src).map_err(|_| "internal error: the program does not compile")?;
    frugl_train::Trainer::for_model(&m, Path::new("."), None)?.check_adapter(&a.file)?;
    let dir = hub::local(model, need)?;
    let dir = Path::new(&dir);
    let full = |p: &Path| {
        let p = std::path::absolute(p).map_err(|e| file_error(p, &e))?;
        let s = p.display().to_string();
        let s = if cfg!(windows) {
            s.replace('\\', "/")
        } else {
            s
        };
        match s.contains(['"', '\\', '\n']) {
            true => Err(format!(
                "{s:?}: a program cannot name a file with a quote, a backslash or a line break. \
                 Move it"
            )),
            false => Ok(s),
        }
    };
    let weights = weights_name(dir, sharded);
    let model = full(&dir.join(weights))?;
    let from = |file: &str| format!(" from \"{file}\";\n  data ");
    tune::swap(src, "the program", &from(weights), &from(&model))?;
    let tokenizer = a
        .tokenizer
        .clone()
        .unwrap_or_else(|| model_file(dir, TOKENIZER));
    let train = format!(
        "frugl train {} --load {} --tokenizer {} --save {}",
        shell_arg(&out.display().to_string()),
        shell_arg(&full(&a.file)?),
        shell_arg(&full(&tokenizer)?),
        shell_arg(&unused(out, "ck").display().to_string())
    );
    // The header's command would start LoRA anew.
    let anew = format!(
        "//   frugl train {} --tokenizer {} --save tuned.ck\n",
        out.file_name().unwrap_or_default().to_string_lossy(),
        named(dir, TOKENIZER)
    );
    tune::swap(src, "the program", &anew, &format!("//   {train}\n"))?;
    src.insert_str(
        0,
        "// This program trains an adapter further. The files of the model and the adapter\n\
         // stay where they are, so only the data has to go in this directory.\n//\n",
    );
    Ok(train)
}

/// `frugl new MODEL.pt2`: a program for a model that PyTorch exported.
fn from_torch(path: &Path, args: &[String]) -> Result<(), String> {
    let out = match args {
        [o, out] if o == "-o" => Path::new(out),
        _ => {
            return Err(format!(
                "write `frugl new {} -o FILE.frugl`: the batch, the context and all else come \
                 from the exported model",
                shell_arg(&path.display().to_string())
            ));
        }
    };
    let weights = weights_of(out)?;
    let label = path.file_name().unwrap_or_default().to_string_lossy();
    let file = std::fs::File::open(path).map_err(|e| file_error(path, &e))?;
    let named = path.display().to_string();
    write_torch(file, [&named, &label], out, &weights, None)
}

/// The Python code that exports a model of Hugging Face.
const EXPORT: &str = include_str!("export.py");

/// `frugl new OWNER/NAME` for a model that PyTorch and its library
/// `transformers` have to load first.
fn from_library(id: &str, out: &Path, sizes: [usize; 2]) -> Result<(), String> {
    let weights = weights_of(out)?;
    eprintln!("exporting {id} with PyTorch. The first time this downloads the model");
    let file = weights.with_extension(format!("{}.pt2", std::process::id()));
    let [batch, context] = sizes.map(|n| n.to_string());
    let run = Command::new("python3")
        .args(["-c", EXPORT, id, &batch, &context])
        .arg(&file)
        .stdin(Stdio::null())
        .output();
    let done = match run {
        Ok(o) if o.status.success() => {
            let gives = String::from_utf8_lossy(&o.stdout);
            let gives = gives.lines().last().unwrap_or("").trim();
            let open = std::fs::File::open(&file).map_err(|e| file_error(&file, &e))?;
            eprintln!("writing the program and its weights");
            // The open file is enough. Without a name it goes when frugl ends.
            let _ = std::fs::remove_file(&file);
            write_torch(open, [id; 2], out, &weights, Some((gives, sizes)))
        }
        Ok(o) => {
            let said = String::from_utf8_lossy(&o.stderr);
            let last = said.lines().rfind(|l| !l.trim().is_empty());
            Err(format!("{id}: {}", last.unwrap_or("python3 stopped")))
        }
        Err(e) => Err(format!(
            "{id}: frugl reads this model with PyTorch, but python3 does not start: {e}. Install \
             Python and run `pip install torch transformers`"
        )),
    };
    let _ = std::fs::remove_file(&file);
    done
}

/// The file for the weights next to the program `out`. Neither may exist.
fn weights_of(out: &Path) -> Result<PathBuf, String> {
    program_name(out)?;
    if let Some(dir) = out
        .parent()
        .filter(|d| !d.as_os_str().is_empty() && !d.is_dir())
    {
        return Err(format!("no directory {}: create it first", dir.display()));
    }
    let weights = out.with_extension("safetensors");
    for file in [out, &weights] {
        // A name that frugl picks may not be a link either.
        if file.exists() || (file != out && file.is_symlink()) {
            return Err(format!(
                "{} exists. frugl writes the program and its weights to {} and {}, so move it \
                 or choose another -o",
                file.display(),
                out.display(),
                weights.display()
            ));
        }
    }
    let name = weights.file_name().unwrap().to_string_lossy();
    if name.contains(['"', '\\', '\n']) {
        return Err(format!(
            "{}: a program cannot name a file with a quote, a backslash or a line break. Choose \
             another -o",
            out.display()
        ));
    }
    Ok(weights)
}

/// Writes the program and the weights of the exported model `file`. An error
/// names it `label[0]` and the program `label[1]`. `asked` has what the model
/// gives and the batch and the context of the program.
fn write_torch(
    file: std::fs::File,
    label: [&str; 2],
    out: &Path,
    weights: &Path,
    asked: Option<(&str, [usize; 2])>,
) -> Result<(), String> {
    let name = weights.file_name().unwrap().to_string_lossy();
    let model = frugl_train::Torch::read(file, label[1], &name, asked)
        .map_err(|e| format!("{}: {e}", label[0]))?;
    model.write_weights(weights)?;
    if let Err(e) = std::fs::write(out, &model.program) {
        // Weights without a program would stop the next try.
        let _ = std::fs::remove_file(weights);
        return Err(file_error(out, &e));
    }
    println!("wrote {}", out.display());
    println!("wrote {}", weights.display());
    let arg = shell_arg(&out.display().to_string());
    eprintln!("see how much memory it takes: frugl plan {arg}");
    Ok(())
}

fn program_name(out: &Path) -> Result<(), String> {
    match out.extension().is_some_and(|e| e == "frugl") {
        true => Ok(()),
        false => Err(format!(
            "{}: the program needs a .frugl name",
            out.display()
        )),
    }
}

/// The name of the file `name` of the model in `dir`.
fn named(dir: &Path, name: &'static str) -> &'static str {
    name_of(|f| dir.join(f).exists(), name)
}

/// The file that a program reads the weights of the model in `dir` from.
fn weights_name(dir: &Path, sharded: bool) -> &'static str {
    named(dir, if sharded { INDEX } else { WEIGHTS })
}

/// What to do with the program `out` that `frugl new` wrote for the model in
/// `model` with the options `o`: train it, or see its memory if it has no data
/// or weights yet.
/// `further` is the command for an adapter, which has its weights.
fn new_next(
    out: &Path,
    model: &Path,
    o: &frugl_train::NewOptions,
    images: bool,
    further: Option<String>,
) -> String {
    let data: &[&str] = match o.tune {
        frugl_train::Tune::Text => &["train.bin", "val.bin"],
        frugl_train::Tune::Chat => &["train.jsonl", "val.jsonl"],
        frugl_train::Tune::Grpo => &["train.jsonl", "val.jsonl", "reward.py"],
    };
    let dir = dir_of(out);
    let mut missing = match &further {
        Some(_) => vec![],
        None => vec![weights_name(model, o.sharded), named(model, TOKENIZER)],
    };
    // It says how the model reads pictures. That of an adapter is next to the
    // model it was made for.
    missing.extend((images && further.is_none()).then_some(named(model, CONFIG)));
    missing.extend(data);
    missing.retain(|f| !dir.join(f).exists());
    let arg = |p: &Path| shell_arg(&p.display().to_string());
    let program = arg(out);
    let train = further.unwrap_or_else(|| {
        format!(
            "frugl train {program} --tokenizer {} --save {}",
            arg(&out.with_file_name(named(model, TOKENIZER))),
            arg(&unused(out, "ck"))
        )
    });
    if missing.is_empty() {
        return format!("train it: {train}");
    }
    format!(
        "To train it put {} next to it. Its first lines say where they come from. Then: {train}\n\
         see how much memory it takes: frugl plan {program}",
        list(&missing)
    )
}
