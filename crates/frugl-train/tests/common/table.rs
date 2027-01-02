//! Small safetensors files with tensors of any dtype, such as the table of
//! n-gram embeddings of a small Qwen 4.

use std::path::Path;

/// A tensor of a file: its name, its dtype, its shape and its bytes.
pub type Raw = (String, &'static str, Vec<usize>, Vec<u8>);

pub fn f32s(name: &str, shape: &[usize], values: impl IntoIterator<Item = f32>) -> Raw {
    let bytes = values.into_iter().flat_map(f32::to_le_bytes).collect();
    (name.into(), "F32", shape.to_vec(), bytes)
}

pub fn i64s(name: &str, values: &[i64]) -> Raw {
    let bytes = values.iter().flat_map(|x| x.to_le_bytes()).collect();
    (name.into(), "I64", vec![values.len()], bytes)
}

pub fn write(path: &Path, tensors: &[Raw]) {
    let (mut head, mut data) = (Vec::new(), Vec::<u8>::new());
    for (name, dtype, shape, bytes) in tensors {
        let (start, end) = (data.len(), data.len() + bytes.len());
        head.push(format!(
            "\"{name}\":{{\"dtype\":\"{dtype}\",\"shape\":{shape:?},\"data_offsets\":[{start},{end}]}}"
        ));
        data.extend(bytes);
    }
    let head = format!("{{{}}}", head.join(","));
    let mut file = (head.len() as u64).to_le_bytes().to_vec();
    file.extend(head.as_bytes());
    file.extend(data);
    std::fs::write(path, file).unwrap();
}

pub fn i32s(name: &str, values: &[i32]) -> Raw {
    let bytes = values.iter().flat_map(|x| x.to_le_bytes()).collect();
    (name.into(), "I32", vec![values.len()], bytes)
}
