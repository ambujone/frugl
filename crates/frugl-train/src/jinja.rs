//! Runs the chat template of a model as transformers does: the part of
//! Jinja2 that such templates use, with Python's values and texts. What a
//! template may do is what transformers' `apply_chat_template` lets it do,
//! so blocks and the start of lines are trimmed, lists and dicts cannot be
//! changed and `{% generation %}` marks what the model wrote.
//!
//! A template is untrusted. Each run has a limit on its steps and on how
//! deeply things nest, so that none hangs, fills the memory or overflows
//! the stack.

mod filters;
mod lex;
mod methods;
mod parse;
mod run;
mod text;
mod value;

use crate::json::Json;

/// A parsed template.
pub struct Jinja {
    body: parse::Block,
    marks: bool,
}

/// What a template wrote.
#[derive(Debug, PartialEq)]
pub struct Written {
    pub text: String,
    /// The byte ranges of `text` that `{% generation %}` blocks wrote, in
    /// order. As in transformers, a block inside a macro or a set block
    /// counts from the end of what the template wrote before it.
    pub marked: Vec<std::ops::Range<usize>>,
}

impl Jinja {
    /// Parses a template. Errors name the line and what is wrong.
    pub fn parse(src: &str) -> Result<Jinja, String> {
        let (body, marks) = parse::template(src).map_err(|e| e.to_string())?;
        Ok(Jinja { body, marks })
    }

    /// Whether the template has a `{% generation %}` block.
    pub fn marks(&self) -> bool {
        self.marks
    }

    /// Runs the template with the variables `vars`. Errors name the line
    /// and what is wrong, or what the template says with `raise_exception`.
    pub fn render(&self, vars: &[(&str, Json)]) -> Result<Written, String> {
        run::render(&self.body, vars).map_err(|e| e.to_string())
    }
}
