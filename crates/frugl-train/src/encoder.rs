//! Running the part of a model that reads pictures, or another part that
//! has a program of its own and runs once for each input.

use crate::checkpoint::Params;
use crate::pictures::Picture;
use crate::{COptions, Device, Vision, Weights, native};
use frugl_front::Function;
use frugl_image::Rgb;
use frugl_interp::{Env, Float, Tensor, eval_graph};
use std::collections::HashMap;
use std::path::Path;

/// The values of an input of a program.
#[derive(Clone, PartialEq, Debug)]
pub(crate) enum Values {
    F32(Vec<f32>),
    I32(Vec<i32>),
}

impl Vision {
    /// The bytes of memory that [`Vision::see`] takes for a picture of up to
    /// `tokens` tokens on `device`: the params stored as `store`, the memory
    /// that the program works in and its inputs.
    pub fn memory(&self, tokens: usize, device: Device, store: Weights) -> Result<u64, String> {
        let g = self.compiled(self.patches(tokens))?.graph;
        let (_, _, plan) = native::plan_once(&g, device, store)?;
        let inputs: u64 = g.inputs.iter().map(|i| i.ty.bytes()).sum();
        Ok(plan.layout.persistent_bytes + plan.layout.transient_bytes + inputs)
    }

    /// The program for `n` patches.
    fn compiled(&self, n: usize) -> Result<Function, String> {
        let src = self.program(n);
        frugl_front::compile_fn(&src, "see")
            .map_err(|e| frugl_front::render_all(&e, "vision.frugl", &src))
    }

    /// The vectors that the vision model, whose weights are in the model
    /// file or index `weights`, gives for `picture`. It is compiled for
    /// `device`, or taken from the cache, with its params stored as
    /// `store`. Its memory is free again when this returns. Calls
    /// `compiling` just before it compiles.
    pub fn see(
        &self,
        picture: &Rgb,
        weights: &Path,
        opts: &COptions,
        device: Device,
        store: Weights,
        compiling: impl FnOnce(),
    ) -> Result<Picture, String> {
        self.see_with(picture, weights, |f, params, inputs| {
            let mut inputs: HashMap<_, _> = inputs.into_iter().collect();
            let values = (f.graph.inputs.iter())
                .map(|i| inputs.remove(i.name.as_str()))
                .collect::<Option<Vec<_>>>()
                .ok_or("internal error: no such input")?;
            native::with_graph(
                &f.graph,
                params,
                opts,
                device,
                store,
                Box::new(compiling),
                |run| run(&values),
            )
        })
    }

    /// As [`Vision::see`], in the interpreter.
    pub fn see_interpreted<F: Float>(
        &self,
        picture: &Rgb,
        weights: &Path,
    ) -> Result<Picture, String> {
        self.see_with(picture, weights, |f, params, inputs| {
            let floats = |x: Vec<f32>| x.into_iter().map(|x| F::from_f64(x.into())).collect();
            let g = &f.graph;
            // They come in the order of the program.
            let mut params = params.read()?.into_iter();
            let mut env = Env::<F>::try_from_fn(g, |_, ty, _| {
                let p = params.next().ok_or("internal error: a param is missing")?;
                Ok::<_, String>(Tensor::new(ty.shape.clone(), floats(p.data.into_f32())))
            })?;
            for (name, values) in inputs {
                let i = g.inputs.iter().find(|i| i.name == name);
                let shape = i.ok_or("internal error: no such input")?.ty.shape.clone();
                let values = match values {
                    Values::F32(v) => floats(v),
                    Values::I32(v) => v.into_iter().map(|x| F::from_f64(x.into())).collect(),
                };
                env.set(g, name, Tensor::new(shape, values))
                    .map_err(|e| e.0)?;
            }
            let out = eval_graph(g, &mut env).map_err(|e| e.0)?;
            Ok(out[0].data.iter().map(|x| x.to_f64() as f32).collect())
        })
    }

    fn see_with(
        &self,
        picture: &Rgb,
        weights: &Path,
        run: impl FnOnce(&Function, Params, Vec<(&'static str, Values)>) -> Result<Vec<f32>, String>,
    ) -> Result<Picture, String> {
        let [rows, cols] = self.grid(picture.width(), picture.height())?;
        let n = self.patches(rows * cols);
        let f = self.compiled(n)?;
        let params = Params::of_part(weights, &f.graph.params, &f.tensors)
            .map_err(|e| format!("{}: {e}", weights.display()))?;
        let mut vectors = run(&f, params, self.inputs(picture, n))?;
        // Those of the empty patches come last.
        vectors.truncate(rows * cols * self.channels());
        Picture::new(rows, cols, vectors)
    }
}
