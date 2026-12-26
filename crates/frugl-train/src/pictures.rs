//! Pictures among the tokens of a conversation.
//!
//! The part of a model that reads pictures gives a vector for each token of
//! one, a [`Picture`]. The text model takes these in the place of the
//! embeddings of its image tokens. A program that can do so has two more
//! inputs for each token, [`INPUTS`]: `image`, the vector, and `at`, the
//! token's time, height and width. [`Shown`] fills them.

use frugl_ir::Graph;
use std::sync::Arc;

/// The inputs of a graph that reads pictures, `f32[B, T, C]` and
/// `f32[B, T, 3]`.
pub(crate) const INPUTS: [&str; 2] = ["image", "at"];

/// The channels of the vectors of pictures that `g` reads, or `None` if it
/// has none of the [`INPUTS`].
pub(crate) fn channels(g: &Graph) -> Option<usize> {
    let of = |name: &str| g.inputs.iter().find(|i| i.name == name);
    match (of(INPUTS[0]), of(INPUTS[1])) {
        (Some(image), _) => image.ty.shape.last().copied(),
        (None, Some(_)) => Some(0),
        (None, None) => None,
    }
}

/// A picture as a text model reads it: a grid of tokens, each a vector.
#[derive(Clone, PartialEq, Debug)]
pub struct Picture {
    rows: usize,
    cols: usize,
    /// The vectors, row by row.
    vectors: Vec<f32>,
}

impl Picture {
    /// The picture of `rows` by `cols` tokens with these `vectors`, row by
    /// row, all of the same length.
    pub fn new(rows: usize, cols: usize, vectors: Vec<f32>) -> Result<Picture, String> {
        let tokens = rows * cols;
        if tokens == 0 || vectors.is_empty() || !vectors.len().is_multiple_of(tokens) {
            return Err(format!(
                "a picture of {rows}x{cols} tokens cannot have {} values",
                vectors.len()
            ));
        }
        Ok(Picture {
            rows,
            cols,
            vectors,
        })
    }

    /// The number of tokens that the picture takes.
    pub fn tokens(&self) -> usize {
        self.rows * self.cols
    }

    pub fn vectors(&self) -> &[f32] {
        &self.vectors
    }

    /// Fails unless the vectors have the `channels` values that a model reads.
    pub(crate) fn check(&self, channels: usize) -> Result<(), String> {
        match self.vectors.len() / self.tokens() {
            n if n == channels => Ok(()),
            n => Err(format!(
                "the picture has vectors of {n} values, the model reads {channels}"
            )),
        }
    }
}

/// A picture in a conversation, whose tokens start at token `start`.
#[derive(Clone, PartialEq, Debug)]
pub struct Placed {
    pub start: usize,
    pub picture: Arc<Picture>,
}

impl Placed {
    /// The token after the picture's last one.
    pub fn end(&self) -> usize {
        self.start + self.picture.tokens()
    }
}

/// The tokens of a conversation where `tokens` has one `image` token for each
/// of `pictures`, in order. A picture takes as many of them as it has
/// vectors. Also returns where the pictures are.
pub(crate) fn place(
    tokens: &[u32],
    image: u32,
    pictures: &[Arc<Picture>],
) -> Result<(Vec<u32>, Vec<Placed>), String> {
    if tokens.iter().filter(|&&t| t == image).count() != pictures.len() {
        return Err("the text of a message has the token that stands for a picture".into());
    }
    let (mut all, mut placed) = (Vec::with_capacity(tokens.len()), Vec::new());
    let mut pictures = pictures.iter();
    for &token in tokens {
        match pictures.as_slice() {
            [picture, ..] if token == image => {
                placed.push(Placed {
                    start: all.len(),
                    picture: picture.clone(),
                });
                all.resize(all.len() + picture.tokens(), image);
                pictures.next();
            }
            _ => all.push(token),
        }
    }
    Ok((all, placed))
}

/// The time, height and width of token `p` of a conversation with the
/// pictures `placed`. They are equal for text. All tokens of a picture have
/// the time that a text token in its place would have, and their row and
/// column are added to it for the other two. The text after the picture goes
/// on from the largest of them.
fn position(placed: &[Placed], p: usize) -> [usize; 3] {
    let mut behind = 0;
    for x in placed.iter().take_while(|x| x.start <= p) {
        let (rows, cols) = (x.picture.rows, x.picture.cols);
        if p < x.end() {
            let (time, k) = (x.start - behind, p - x.start);
            return [time, time + k / cols, time + k % cols];
        }
        behind += rows * cols - rows.max(cols);
    }
    [p - behind; 3]
}

/// The pictures that a model reads among its tokens, and the values of its
/// [`INPUTS`] for the tokens of a call.
pub(crate) struct Shown {
    placed: Vec<Placed>,
    channels: usize,
    pub image: Vec<f32>,
    pub at: Vec<f32>,
}

impl Shown {
    /// For a model of graph `g`, if it reads pictures.
    pub fn of(g: &Graph) -> Option<Shown> {
        channels(g).map(|channels| Shown {
            placed: Vec::new(),
            channels,
            image: Vec::new(),
            at: Vec::new(),
        })
    }

    /// Makes `placed`, which must be in order, the pictures of the
    /// conversation.
    pub fn set(&mut self, placed: &[Placed]) -> Result<(), String> {
        for x in placed {
            x.picture.check(self.channels)?;
        }
        if placed.windows(2).any(|w| w[1].start < w[0].end()) {
            return Err("internal error: the pictures overlap".into());
        }
        self.placed = placed.to_vec();
        Ok(())
    }

    /// Sets the inputs to those of the `width` tokens from token `from`.
    pub fn fill(&mut self, from: usize, width: usize) {
        let c = self.channels;
        self.image.clear();
        self.image.resize(width * c, 0.0);
        for x in &self.placed {
            let (start, end) = (x.start.max(from), x.end().min(from + width));
            if start < end {
                self.image[(start - from) * c..(end - from) * c].copy_from_slice(
                    &x.picture.vectors[(start - x.start) * c..(end - x.start) * c],
                );
            }
        }
        self.at.clear();
        for p in from..from + width {
            let at = position(&self.placed, p);
            self.at.extend(at.map(|v| v as f32));
        }
    }
}

/// Shows `placed` to a model that reads pictures if it has `shown`, and
/// fails for another one unless there are none.
pub(crate) fn show(shown: &mut Option<Shown>, placed: &[Placed]) -> Result<(), String> {
    match shown {
        Some(shown) => shown.set(placed),
        None if placed.is_empty() => Ok(()),
        None => Err("this model does not read pictures".into()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn picture(rows: usize, cols: usize) -> Arc<Picture> {
        let vectors = (0..rows * cols * 2).map(|i| i as f32 + 1.0).collect();
        Arc::new(Picture::new(rows, cols, vectors).unwrap())
    }

    /// The positions of transformers' `get_rope_index` for 2 tokens, a
    /// picture of 2 by 3, 1 token, a picture of 3 by 1 and 2 tokens.
    #[test]
    fn text_goes_on_after_the_longer_side_of_a_picture() {
        let placed = [(2, picture(2, 3)), (9, picture(3, 1))]
            .map(|(start, picture)| Placed { start, picture });
        let mut shown = Shown {
            placed: placed.to_vec(),
            channels: 2,
            image: Vec::new(),
            at: Vec::new(),
        };
        let want = [
            [0, 0, 0],
            [1, 1, 1],
            [2, 2, 2],
            [2, 2, 3],
            [2, 2, 4],
            [2, 3, 2],
            [2, 3, 3],
            [2, 3, 4],
            [5, 5, 5],
            [6, 6, 6],
            [6, 7, 6],
            [6, 8, 6],
            [9, 9, 9],
            [10, 10, 10],
        ];
        for (from, width) in [(0, 14), (3, 1), (4, 6), (12, 2)] {
            shown.fill(from, width);
            let want: Vec<f32> = want[from..from + width]
                .as_flattened()
                .iter()
                .map(|&x| x as f32)
                .collect();
            assert_eq!(shown.at, want);
        }
        shown.fill(7, 3);
        assert_eq!(shown.image, [11.0, 12.0, 0.0, 0.0, 1.0, 2.0]);
    }

    #[test]
    fn a_picture_takes_the_place_of_its_token() {
        let (a, b) = (picture(2, 2), picture(1, 3));
        let (tokens, placed) = place(&[5, 9, 6, 9], 9, &[a.clone(), b.clone()]).unwrap();
        assert_eq!(tokens, [5, 9, 9, 9, 9, 6, 9, 9, 9]);
        let placed: Vec<_> = placed.into_iter().map(|p| (p.start, p.picture)).collect();
        assert_eq!(placed, [(1, a.clone()), (6, b)]);
        assert_eq!(place(&[5], 9, &[]), Ok((vec![5], vec![])));
        assert!(place(&[5, 9], 9, &[]).is_err());
        assert!(place(&[5], 9, &[a]).is_err());
    }

    #[test]
    fn pictures_that_do_not_fit_are_refused() {
        assert!(Picture::new(2, 2, vec![0.0; 6]).is_err());
        assert!(Picture::new(0, 2, vec![]).is_err());
        let mut shown = Shown {
            placed: Vec::new(),
            channels: 3,
            image: Vec::new(),
            at: Vec::new(),
        };
        let placed = |start| Placed {
            start,
            picture: picture(1, 2),
        };
        let e = shown.set(&[placed(0)]).unwrap_err();
        assert_eq!(e, "the picture has vectors of 2 values, the model reads 3");
        shown.channels = 2;
        assert!(shown.set(&[placed(0), placed(1)]).is_err());
        assert!(shown.set(&[placed(0), placed(2)]).is_ok());
    }
}
