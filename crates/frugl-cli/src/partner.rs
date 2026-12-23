//! Who `frugl chat` talks to: an instruct model with its chat format, or
//! a model that learned questions and answers from text.

use frugl_train::{Answers, Dialog, End, Logits, Picture, Reply};
use std::sync::Arc;

pub trait Partner {
    /// Sends `message` and calls `out` with the text of the reply as the
    /// model writes it.
    fn say(
        &mut self,
        message: &str,
        logits: &mut Logits,
        cache: bool,
        out: &mut dyn FnMut(&str),
    ) -> Result<Reply, String>;

    /// Starts over.
    fn reset(&mut self);

    /// Shows `picture` with the next message.
    fn show(&mut self, picture: Arc<Picture>) -> Result<(), String>;
}

impl Partner for Dialog<'_> {
    fn say(
        &mut self,
        message: &str,
        logits: &mut Logits,
        cache: bool,
        out: &mut dyn FnMut(&str),
    ) -> Result<Reply, String> {
        Dialog::say(self, message, logits, cache, out)
    }

    fn reset(&mut self) {
        Dialog::reset(self)
    }

    fn show(&mut self, picture: Arc<Picture>) -> Result<(), String> {
        Dialog::show(self, picture)
    }
}

impl Partner for Answers<'_> {
    fn say(
        &mut self,
        message: &str,
        logits: &mut Logits,
        cache: bool,
        out: &mut dyn FnMut(&str),
    ) -> Result<Reply, String> {
        let read = self.read(message)?;
        let unseen = self.unseen(message);
        if !unseen.is_empty() {
            eprintln!(
                "note: this AI never saw the word {}, so its answer is a guess",
                (unseen.iter().map(|w| format!("\"{w}\"")))
                    .collect::<Vec<_>>()
                    .join(" or ")
            );
        } else if !self.learned(&read) {
            eprintln!(
                "note: this question is not in the text that this AI learned from, so its answer \
                 can be a guess"
            );
        }
        let mut reply = Answers::say(self, &read, logits, cache, out)?;
        // A whole answer may fill the context to its last character. The
        // model then has no room to end it.
        if reply.end == End::Context && self.whole(&read, &reply.text) {
            reply.end = End::Stop;
        }
        Ok(reply)
    }

    /// Every message stands alone, so there is nothing to forget.
    fn reset(&mut self) {}

    fn show(&mut self, _: Arc<Picture>) -> Result<(), String> {
        Err("this AI reads only text".into())
    }
}
