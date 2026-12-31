//! Mistral 5 Nano, which llama.cpp calls nemochonk, for the file with a LoRA that its
//! `--lora` takes. Only the matrices that LoRA changes are read, with a norm of each
//! layer to count them. A file of this kind does not train, see [`super::UNCHECKED`].

use super::*;

/// The names in the file of what frugl reads of a layer.
const READ: [&str; 5] = ["attn_q", "attn_k", "attn_v", "attn_output", "ffn_norm"];

/// Whether `name` is a tensor that [`read`] leaves out.
pub(super) fn left_out(name: &str) -> bool {
    let part = name.split('.').nth(2);
    !name.starts_with("blk.") || part.is_none_or(|p| !READ.contains(&p))
}

pub(super) fn read(h: &Head) -> Result<Family, String> {
    let f = Fields::new(h);
    // Nothing else in the metadata moves a row of these matrices.
    for key in h.meta.keys() {
        if let Some(key) = key.strip_prefix("nemochonk.") {
            f.key(key);
        }
    }
    let layers = f.layers()? as usize;
    let kv = f.each("attention.head_count_kv", layers)?;
    let dense = f.each("feed_forward_length", layers)?;
    let experts = f.each("expert_feed_forward_length", layers)?;
    let (heads, key) = (f.n("ssm.group_count")?, f.n("ssm.state_size")?);
    let inner = f.n("ssm.inner_size")?;
    if !inner.is_multiple_of(heads) {
        return Err(format!(
            "`{}` {inner} is not a multiple of its {heads} heads",
            f.key("ssm.inner_size")
        ));
    }
    let hidden = f.size(&[f.n("embedding_length")?])?;
    let (heads, key) = (f.size(&[heads])?, f.size(&[key])?);
    let value = f.size(&[inner])? / heads;
    let mut wants = Vec::new();
    // The block of the pattern of Mistral's own files, where what follows a mixer has a
    // number of its own.
    let mut i = 0;
    for l in 0..layers {
        let mixer = |gguf: &str, name: &str, change: Change| {
            let gguf = format!("blk.{l}.{gguf}.weight");
            changed(
                h,
                gguf,
                format!("layers.{i}.attention.{name}.weight"),
                change,
            )
        };
        // The file has all heads of the first of the 3 steps of a token, then those of
        // the second. Mistral's files have the 3 steps of the first head first.
        let steps = |gguf: &str, width: usize| -> Result<Change, String> {
            if kv[l] > 0 {
                return Ok(Change::default());
            }
            let name = format!("blk.{l}.{gguf}.weight");
            fits(h, &name, &[heads * STEPS * width, hidden])?;
            Ok(Change::rows(Order::heads(0, heads, heads * STEPS, width)))
        };
        wants.extend([
            mixer("attn_q", "wq", Change::default())?,
            mixer("attn_k", "wk", steps("attn_k", key)?)?,
            mixer("attn_v", "wv", steps("attn_v", value)?)?,
            mixer("attn_output", "wo", Change::default())?,
        ]);
        // Experts have the number of their mixer.
        if dense[l] > 0 || experts[l] > 0 {
            let own = i + usize::from(dense[l] > 0);
            let name = format!("layers.{own}.ffn_norm.weight");
            wants.push(same(h, format!("blk.{l}.ffn_norm.weight"), name)?);
            i += 1;
        }
        i += 1;
    }
    Ok(Family {
        config: String::new(),
        wants,
    })
}

/// The reflections of a token, the only number that llama.cpp takes.
const STEPS: usize = 3;

#[cfg(test)]
mod tests {
    use super::super::super::adapter::{Added, write_adapter};
    use super::super::super::import::Whole;
    use super::super::super::tests::{model_dir, parse, tensor};
    use super::*;

    /// Layers with a gated delta product and an MLP, with attention and experts, and one
    /// that guesses ahead.
    #[test]
    fn a_lora_finds_its_rows() {
        let dir = model_dir("nemochonk-lora", "{}");
        let n = Value::U32;
        let meta: Vec<(String, Value)> = [
            ("block_count", n(3)),
            ("nextn_predict_layers", n(1)),
            ("embedding_length", n(32)),
            ("feed_forward_length", Value::I32s(vec![64, 0, 0])),
            ("expert_feed_forward_length", Value::I32s(vec![0, 64, 64])),
            ("attention.head_count_kv", Value::I32s(vec![0, 1, 1])),
            ("ssm.group_count", n(2)),
            ("ssm.state_size", n(4)),
            ("ssm.inner_size", n(4)),
        ]
        .map(|(key, value)| (format!("nemochonk.{key}"), value))
        .into_iter()
        .chain([(
            "general.architecture".to_string(),
            Value::Str("nemochonk".into()),
        )])
        .collect();
        let shapes: [(&str, &[usize]); 14] = [
            ("token_embd", &[4, 32]),
            ("blk.0.attn_q", &[8, 32]),
            ("blk.0.attn_k", &[24, 32]),
            ("blk.0.attn_v", &[12, 32]),
            ("blk.0.attn_output", &[32, 4]),
            ("blk.0.ssm_conv1d", &[44, 4]),
            ("blk.0.ffn_norm", &[32]),
            ("blk.1.attn_q", &[64, 32]),
            ("blk.1.attn_k", &[16, 32]),
            ("blk.1.attn_v", &[16, 32]),
            ("blk.1.attn_output", &[32, 64]),
            ("blk.1.ffn_norm", &[32]),
            ("blk.2.attn_q", &[64, 32]),
            ("blk.2.nextn.enorm", &[32]),
        ];
        let tensors: Vec<Tensor> = (shapes.iter())
            .map(|(name, shape)| {
                let x = vec![0.0; shape.iter().product()];
                tensor(&format!("{name}.weight"), shape, Stored::F32, x)
            })
            .collect();
        let base = dir.join("base.gguf");
        write(&mut std::fs::File::create(&base).unwrap(), &meta, &tensors).unwrap();
        // With an update whose `b` is the number of its row.
        let update = |name: &str, rows: usize| Added {
            name: format!("layers.{name}.weight"),
            a: vec![1.0; 32],
            b: (0..rows).map(|r| r as f32).collect(),
            rank: 1,
            scale: 1.0,
        };
        let updates = [
            update("0.attention.wk", 24),
            update("0.attention.wv", 12),
            update("2.attention.wk", 16),
        ];
        let lora = dir.join("lora.gguf");
        write_adapter(&lora, &base, &updates, 3).unwrap();
        let file = parse(&std::fs::read(&lora).unwrap());
        let b = |name: &str| -> Vec<f32> {
            let t = file.tensors.iter().find(|t| t.0 == name).unwrap();
            Stored::F16.values(&t.3)
        };
        // `weight.reshape(heads, 3, -1).transpose(0, 1)`, as llama.cpp's
        // conversion/nemochonk.py has it: head 0 has the rows 0 to 11.
        let k = [
            0, 1, 2, 3, 12, 13, 14, 15, 4, 5, 6, 7, 16, 17, 18, 19, 8, 9, 10, 11, 20, 21, 22, 23,
        ];
        let v = [0, 1, 6, 7, 2, 3, 8, 9, 4, 5, 10, 11];
        assert_eq!(b("blk.0.attn_k.weight.lora_b"), k.map(|r| r as f32));
        assert_eq!(b("blk.0.attn_v.weight.lora_b"), v.map(|r| r as f32));
        let plain: Vec<f32> = (0..16).map(|r| r as f32).collect();
        assert_eq!(b("blk.1.attn_k.weight.lora_b"), plain);
        assert_eq!(file.tensors.len(), 6);
        // Nothing trains from the file itself.
        let e = checked(&Whole::open(&base).unwrap().head).unwrap_err();
        assert!(e.contains("`nemochonk`, which frugl does not train"), "{e}");
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
