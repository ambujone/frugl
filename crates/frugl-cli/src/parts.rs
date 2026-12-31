//! `frugl parts`: the parts that come with frugl.

use crate::list;

/// `frugl parts`: the parts that come with frugl, or the source of those named.
pub fn parts(args: &[String]) -> Result<(), String> {
    let names = frugl_front::PARTS.map(|(name, _)| name);
    match args {
        [] => {
            println!("You can call these in any program without writing them:\n");
            for (_, src) in frugl_front::PARTS {
                // The first line says what the part does and the first one
                // of code how to call it.
                let code = src.lines().find(|l| !l.starts_with("//"));
                let code = code.unwrap_or_default().trim_end_matches(" {");
                println!("  {}\n  {code}\n", src.lines().next().unwrap_or_default());
            }
            println!(
                "`frugl parts attention` prints one. Copy it into your program to change it: \
                 yours is used then"
            );
            Ok(())
        }
        named => {
            let source = |name: &String| {
                let part = frugl_front::PARTS.iter().find(|(n, _)| n == name);
                part.map(|(_, src)| *src).ok_or_else(|| {
                    format!(
                        "no part is called `{name}`, there are {}. What the language has built in, \
                         such as `causal_mask(scores, window = 8)`, is in \
                         https://ambujone.github.io/frugl/language.md",
                        list(&names)
                    )
                })
            };
            let sources: Vec<&str> = named.iter().map(source).collect::<Result<_, _>>()?;
            print!("{}", sources.join("\n"));
            Ok(())
        }
    }
}
