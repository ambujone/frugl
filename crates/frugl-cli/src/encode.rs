//! `frugl encode`: a text as a file of tokens.

use crate::file_error;
use crate::help::unknown_option;
use std::path::Path;

pub fn encode(path: &str, args: &[String]) -> Result<(), String> {
    let (mut tokenizer, mut out) = (None, None);
    let mut rest = args.iter();
    while let Some(a) = rest.next() {
        match a.as_str() {
            "--tokenizer" => tokenizer = Some(rest.next().ok_or("--tokenizer needs a file")?),
            "-o" => out = Some(Path::new(rest.next().ok_or("-o needs a file")?)),
            _ => return Err(unknown_option("encode", a)),
        }
    }
    let tokenizer = tokenizer.ok_or("encode needs --tokenizer FILE")?;
    let out = out.ok_or("encode needs -o FILE")?;
    if [path, tokenizer]
        .iter()
        .any(|f| frugl_train::same_file(Path::new(f), out))
    {
        return Err(format!(
            "-o {} would replace a file that this command reads, so name another file",
            out.display()
        ));
    }
    let text =
        frugl_train::read_text(Path::new(path)).map_err(|e| file_error(Path::new(path), &e))?;
    let tk = frugl_train::Tokenizer::read(Path::new(tokenizer))?;
    let mut tokens = vec![tk.start];
    tokens.extend(tk.encoder().encode(&text).map_err(|c| {
        format!("{path}: the text has {c:?}, which the tokenizer has no token for")
    })?);
    frugl_train::write_tokens(out, &tokens, tk.len())?;
    println!("wrote {}: {} tokens", out.display(), tokens.len());
    Ok(())
}
