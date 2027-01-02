//! The tests of training in one program. Each file of its own would link the
//! whole compiler again, which took a fifth of the build. A new file goes into
//! the list below. `cargo test -p frugl-train --test all sample::` runs those of
//! `sample.rs`.
//!
//! `load.rs` and `save.rs` count the heap memory of their process, `blas.rs` and
//! `own_blas.rs` change its environment, so each is a program of its own. So is
//! `reward_windows.rs`, which a pull request runs on Windows.

#[path = "common/chatml.rs"]
mod chatml;
mod common;
#[path = "common/finetuned.rs"]
mod finetuned;
#[path = "common/hub.rs"]
mod hub;
#[path = "support/lora.rs"]
mod lora;
#[allow(dead_code)] // The random programs of a test of the C backend.
#[path = "../../frugl-codegen-c/tests/differential/program.rs"]
mod program;
#[path = "common/small.rs"]
mod small;
#[allow(dead_code)]
#[path = "../../frugl-codegen-c/tests/support/mod.rs"]
mod support;
#[path = "common/table.rs"]
mod table;
#[path = "common/two.rs"]
mod two;
use support as tools;

mod accumulate;
mod adapter;
mod adapters;
mod autoresearch;
mod blocks;
#[cfg(unix)]
mod bound;
mod broke;
mod chat;
mod cifar;
mod clip;
mod columns;
mod cuda;
mod designs;
mod devices;
mod dory2;
mod doubt;
mod dpo;
mod dropout;
mod families;
mod finetune;
mod freeze;
mod from;
mod from_disk;
mod from_torch;
mod full;
mod gemma3;
mod gemma3_multimodal;
mod gemma4;
mod gpt2;
mod grams;
mod groups;
mod grpo;
mod inkling2;
mod int8;
mod jinja;
mod joins;
mod k4;
mod keep;
mod learned;
mod llama;
mod llama2;
mod llama3;
mod llmc;
mod long;
mod lower;
mod metal;
mod mistral5;
mod moe_lora;
mod muon;
mod muse_glimmer;
mod nanogpt;
mod nemotron;
mod new_design;
mod pairs;
mod parts;
mod peek;
mod pieces;
mod profile;
mod qwen2;
mod qwen3;
mod qwen3_5;
mod qwen3_5_images;
mod qwen3_moe;
mod qwen4_moe;
mod random;
mod recompute;
mod resume;
mod reward;
mod sample;
mod selfcheck;
mod short;
mod smollm2;
mod split;
mod ternary;
mod to_torch;
mod tokens;
mod train;
mod vulkan;
mod window;
mod wine;
mod zaya;

/// A file that is in no list would run nowhere.
#[test]
fn every_file_runs() {
    let (here, manifest) = (include_str!("all.rs"), include_str!("../Cargo.toml"));
    for file in std::fs::read_dir(concat!(env!("CARGO_MANIFEST_DIR"), "/tests")).unwrap() {
        let name = file.unwrap().file_name().into_string().unwrap();
        let Some(name) = name.strip_suffix(".rs") else {
            continue;
        };
        assert!(
            here.lines().any(|l| l == format!("mod {name};"))
                || manifest.lines().any(|l| l == format!("name = \"{name}\"")),
            "write `mod {name};` in tests/all.rs, so that the tests in {name}.rs run"
        );
    }
}
