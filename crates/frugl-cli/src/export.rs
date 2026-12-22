//! `frugl export`: a trained model as a file that other programs read.

mod check;
mod llama;

use crate::chat::CHAT_TEMPERATURE;
use crate::help::unknown_option;
use crate::options::{Common, parse_weights};
use crate::program::program_dir;
use crate::{dir_of, file_error, list};
use frugl_front::Module;
use std::path::{Path, PathBuf};

pub fn export(path: &str, src: &str, m: &Module, args: &[String]) -> Result<(), String> {
    let mut o = Common::new();
    let (mut out, mut hf, mut merge, mut gguf) = (None, false, false, false);
    let (mut bf16, mut modelfile, mut system) = (None, None, None);
    let mut check = None;
    let mut rest = args.iter();
    while let Some(a) = rest.next() {
        match a.as_str() {
            "--load" | "--data" => {
                o.parse(a, &mut rest)?;
            }
            "-o" => out = Some(Path::new(rest.next().ok_or("-o needs a file")?)),
            "--hf-gpt2" => hf = true,
            "--merge-lora" => merge = true,
            "--modelfile" => {
                modelfile = Some(Path::new(rest.next().ok_or("--modelfile needs a file")?))
            }
            "--system" => system = Some(rest.next().ok_or("--system needs text")?.as_str()),
            "--weights" => {
                bf16 = Some(match parse_weights(rest.next()) {
                    Ok(frugl_train::Weights::Bf16) => true,
                    Ok(frugl_train::Weights::F32) => false,
                    _ => return Err("--weights of export needs f32 or bf16".into()),
                })
            }
            "--gguf" => gguf = true,
            "--check" => {
                let file = rest.as_slice().first().filter(|f| !f.starts_with('-'));
                check = Some(file.map(Path::new));
                if file.is_some() {
                    rest.next();
                }
            }
            _ => return Err(unknown_option("export", a)),
        }
    }
    let load = o.load.ok_or("export needs --load FILE")?;
    let out = out.ok_or("export needs -o FILE")?;
    if hf && merge {
        return Err("--merge-lora does not go with --hf-gpt2".into());
    }
    if hf && gguf {
        return Err("--gguf does not go with --hf-gpt2".into());
    }
    if bf16.is_some() && (gguf || !merge) {
        return Err("--weights goes with --merge-lora and not with --gguf".into());
    }
    if modelfile.is_some() && !gguf {
        return Err("--modelfile goes with --gguf".into());
    }
    if system.is_some() && modelfile.is_none() {
        return Err("--system goes with --modelfile".into());
    }
    if check.is_some() && !gguf {
        return Err("--check goes with --gguf".into());
    }
    let t = o.trainer(path, src, m, false)?;
    let params = t.load_from(load)?;
    // A file under Hugging Face's names, with only the model's tensors,
    // gets the files of the model it started from, so that the directory
    // loads as that model in transformers, Ollama and `frugl chat`, or a
    // GGUF file holds them.
    let model = source_model(path, m, merge).filter(|_| !hf);
    std::fs::create_dir_all(dir_of(out)).map_err(|e| file_error(dir_of(out), &e))?;
    if gguf {
        let model = model.ok_or(
            "--gguf writes the model of `model ... from FILE`, so the file needs only its \
             tensors: the params must all be named with `from`, or LoRA ones merged with --merge-lora",
        )?;
        let modelfile = modelfile.map(|path| {
            // Ollama looks for it from the folder of the Modelfile. `./`
            // works on every system, so the Modelfile can move with the
            // file. `canonicalize` would add a prefix on Windows that Ollama
            // does not read.
            let file = Path::new(out.file_name().ok_or("-o needs a file")?);
            let name = match dir_of(path) == dir_of(out) {
                true => format!("./{}", file.display()),
                false => (std::path::absolute(dir_of(out)).map_err(|e| file_error(out, &e))?)
                    .join(file)
                    .display()
                    .to_string(),
            };
            let text = frugl_train::modelfile(&model, &name, system, CHAT_TEMPERATURE)?;
            Ok::<_, String>((path, text))
        });
        let modelfile = modelfile.transpose()?;
        let check = check.map(|file| check::Check::new(file, &model, &t));
        let check = check.transpose()?;
        for line in t.write_gguf(&params, merge, &model, out)? {
            println!("merged {line}");
        }
        println!("wrote {}", out.display());
        if let Some((path, text)) = modelfile {
            std::fs::write(path, text).map_err(|e| file_error(path, &e))?;
            println!("wrote {}", path.display());
        }
        if let Some(check) = check {
            // The check reads the params again, for a model that samples.
            drop(params);
            check.run(&t, load, out)?;
        }
        return Ok(());
    }
    if merge {
        for line in t.write_merged(&params, out, bf16 == Some(true))? {
            println!("merged {line}");
        }
    } else {
        t.write_safetensors(&params, out, hf)?;
    }
    println!("wrote {}", out.display());
    if let Some(model) = model {
        let (copied, text) = copy_model_files(&model, dir_of(out))?;
        if text {
            println!("wrote config.json for the text model, without the parts that read images");
        }
        if !copied.is_empty() {
            println!("copied {} from {}", list(&copied), model.display());
        }
    }
    Ok(())
}

/// The directory of the model file of the program's `model ... from FILE`
/// when the file that export writes holds only that model's tensors under
/// its names: with `merge`, which leaves out the LoRA params, or when every
/// param is named with `from`.
fn source_model(path: &str, m: &Module, merge: bool) -> Option<PathBuf> {
    let train = m.train.as_ref()?;
    let from = program_dir(path).join(train.checkpoint.as_ref()?);
    let named = |p: &frugl_ir::ParamInfo| train.tensors.iter().any(|t| t.0 == p.name);
    (!train.tensors.is_empty() && (merge || m.graph.params.iter().all(named)))
        .then(|| dir_of(&from).to_path_buf())
}

/// The files of a Hugging Face model's directory besides its weights,
/// which transformers, Ollama and `frugl chat` read with them.
const MODEL_META: [&str; 6] = [
    "config.json",
    "generation_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "chat_template.jinja",
];

/// Copies those of [`MODEL_META`] that `src` has to `dst`, unless the two
/// are the same directory, and returns their names. The weights that frugl
/// writes for a multimodal model are its text model's, so `dst` gets the
/// `config.json` of that in place of a copy. Returns whether it did.
pub fn copy_model_files(src: &Path, dst: &Path) -> Result<(Vec<&'static str>, bool), String> {
    let same = |a: &Path, b: &Path| a.canonicalize().ok() == b.canonicalize().ok();
    if same(src, dst) {
        return Ok((Vec::new(), false));
    }
    let config = src.join("config.json");
    let text = match std::fs::read(&config) {
        Ok(bytes) => {
            frugl_train::hf_text_config(&bytes).map_err(|e| format!("{}: {e}", config.display()))?
        }
        Err(_) => None,
    };
    let mut copied = Vec::new();
    for f in MODEL_META {
        let from = src.join(f);
        if let ("config.json", Some(text)) = (f, &text) {
            std::fs::write(dst.join(f), text).map_err(|e| file_error(&dst.join(f), &e))?;
        } else if from.is_file() {
            std::fs::copy(&from, dst.join(f)).map_err(|e| file_error(&dst.join(f), &e))?;
            copied.push(f);
        }
    }
    Ok((copied, text.is_some()))
}
