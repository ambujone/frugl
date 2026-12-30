//! The cache of a layer with a sliding window holds only its last keys and
//! values. The models have random weights and windows of 3 to 6 tokens, and
//! texts go many times around the cache. In f64 the order in which the
//! cache adds the values of a window changes a logit by less than 1e-10,
//! and a wrong key would change it by far more.

use crate::common::value;
use crate::tools;
use frugl_ir::DType;
use frugl_sched::Target;
use frugl_train::{
    Batch, COptions, Context, Device, Draw, Feed, Feeds, Kv, NewOptions, Read, Rng, RunOptions,
    Saved, SavedData, Shelf, Trainer, Tune, Weights, hf_program,
};
use std::path::Path;

const GEMMA3: &str = r#"{
  "architectures": ["Gemma3ForCausalLM"], "model_type": "gemma3_text",
  "attention_bias": false, "attn_logit_softcapping": null,
  "final_logit_softcapping": null, "head_dim": 8,
  "hidden_activation": "gelu_pytorch_tanh", "hidden_size": 32,
  "intermediate_size": 48, "max_position_embeddings": 512,
  "layer_types": ["sliding_attention", "sliding_attention", "full_attention", "sliding_attention"],
  "num_attention_heads": 4, "num_hidden_layers": 4, "num_key_value_heads": 1,
  "query_pre_attn_scalar": 8, "rms_norm_eps": 1e-06,
  "rope_local_base_freq": 10000.0, "rope_scaling": null, "rope_theta": 1000000.0,
  "sliding_window": 5, "tie_word_embeddings": true, "vocab_size": 64
}"#;
const GEMMA4: &str = include_str!("gemma4_config.json");
const GLIMMER: &str = include_str!("muse_glimmer_config.json");
/// A recurrent model, which goes back only to a state that it saved.
const QWEN3_5: &str = include_str!("qwen3_5_config.json");

/// The context of the models.
const T: usize = 256;
/// The tokens that their prefill reads at once.
const CHUNK: usize = 16;

/// The model of `src` with a prefill of [`CHUNK`] tokens, and its params.
fn trainer(src: &str) -> (Trainer, Vec<Saved>) {
    let m = frugl_front::compile(src)
        .unwrap_or_else(|e| panic!("{}", frugl_front::render_all(&e, "window.frugl", src)));
    let mut t = Trainer::for_model(&m, Path::new("."), None).unwrap();
    let logits = t.fwd.outputs.iter().find(|o| o.name == "logits").unwrap();
    t.kv = Ok(Kv::new(&t.fwd, logits.node, CHUNK, DType::F32).unwrap());
    let params = (m.graph.params.iter())
        .map(|p| Saved {
            name: p.name.clone(),
            shape: p.ty.shape.clone(),
            data: SavedData::F32((0..p.ty.elems()).map(|i| value(&p.name, i)).collect()),
        })
        .collect();
    (t, params)
}

fn source(config: &str) -> String {
    let o = NewOptions {
        batch: 1,
        context: T,
        file: "window.frugl".into(),
        sharded: false,
        lora: None,
        tune: Tune::Text,
    };
    hf_program(config.as_bytes(), &o).unwrap()
}

fn start(params: &[Saved]) -> RunOptions<'static> {
    RunOptions {
        from: Some(params.to_vec()),
        ..RunOptions::new(0, 0)
    }
}

/// Tokens that do not repeat with a short period.
fn text(n: usize, seed: usize) -> Vec<u32> {
    let next = |x: &mut usize| {
        *x = (*x * 1103515245 + 12345) % (1 << 31);
        Some((*x >> 16) as u32 % 64)
    };
    std::iter::repeat_n((), n)
        .scan(seed, |x, _| next(x))
        .collect()
}

/// The logits after each token of `tokens` from the whole forward graph.
fn whole(t: &Trainer, params: &[Saved], tokens: &[u32]) -> Vec<Vec<f64>> {
    let mut idx: Vec<f64> = tokens.iter().map(|&k| k.into()).collect();
    idx.resize(T, 0.0);
    let batch = Batch {
        idx,
        tgt: vec![0.0; T],
        mask: None,
        adv: None,
    };
    let env = t.start_env::<f64>(start(params)).unwrap();
    let (_, logits) = t.forward(&env, &batch).unwrap();
    let rows = logits.chunks(logits.len() / T);
    rows.take(tokens.len()).map(<[f64]>::to_vec).collect()
}

fn diff(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    (a.iter().zip(b)).fold(0.0, |m, (x, y)| m.max((x - y).abs()))
}

/// The lengths of the caches of the step, those of the windows first.
fn caches(kv: &Kv) -> [Vec<usize>; 2] {
    ["window", "kv"].map(|name| {
        let states = kv.step.states.iter().filter(|s| s.name.starts_with(name));
        states.map(|s| s.ty.shape[s.ty.shape.len() - 2]).collect()
    })
}

/// A prompt and then single tokens give the logits of the whole text, and
/// each value of a window takes the slots of the window, a chunk and a
/// little more, where the others take the context.
#[test]
fn the_last_keys_and_values_give_the_logits_of_the_whole_text() {
    for (config, window) in [(GEMMA3, 5), (GEMMA4, 3), (GLIMMER, 6)] {
        let (t, params) = trainer(&source(config));
        let kv = t.kv.as_ref().unwrap();
        let [last, all] = caches(kv);
        assert!(!last.is_empty() && last.iter().all(|&n| n == window + CHUNK + 66));
        assert!(!all.is_empty() && all.iter().all(|&n| n == T), "{all:?}");
        let tokens = text(T, window);
        let want = whole(&t, &params, &tokens);
        let env = t.start_env::<f64>(start(&params)).unwrap();
        t.with_env(&env, |m, _| {
            for n in [1, 7, 100, 201] {
                let row = m.logits(Feed::Window(&tokens[..n], 0))?;
                assert!(diff(&row, &want[n - 1]) < 1e-10);
            }
            for p in 201..T {
                let row = m.logits(Feed::Next(tokens[p], p))?;
                assert!(diff(&row, &want[p]) < 1e-10, "{p}");
            }
            Ok(())
        })
        .unwrap();
    }
}

/// Replies stay those of a model that reads everything again, whatever
/// part of the chat a prompt changes and after a reset. A chat cut back a
/// little is read from there, one cut back further from the start, and then
/// from the state that was saved where it was cut.
#[test]
fn a_chat_goes_back_to_an_earlier_turn() {
    for config in [GEMMA3, GEMMA4, GLIMMER] {
        let (t, params) = trainer(&source(config));
        let env = t.start_env::<f64>(start(&params)).unwrap();
        let draw = Draw {
            logits: true,
            ..Draw::new(0.0, 12)
        };
        let mut ctx = Context::new(T, CHUNK, 64, Device::Cpu).window();
        t.with_env(&env, |m, cache| {
            let mut turn = |ctx: &mut Context, prompt: &[u32]| {
                let held = ctx.reuse(prompt);
                let mut rows = Vec::new();
                let (_, read) =
                    ctx.generate(m, cache, &draw, &[], &mut Rng(0), &mut |_, row| {
                        rows.push(row.unwrap().to_vec());
                        true
                    })?;
                let want = whole(&t, &params, ctx.tokens());
                for (k, row) in rows.iter().enumerate() {
                    let d = diff(row, &want[prompt.len() + k - 1][..64]);
                    assert!(d < 1e-10, "{d} at token {k} after {} tokens", prompt.len());
                }
                assert_eq!(rows.len(), 12);
                Ok::<_, String>((held, read))
            };
            let long = text(200, 1);
            assert_eq!(turn(&mut ctx, &long)?.0, 0);
            // The same prompt again, and a turn after its reply.
            assert_eq!(turn(&mut ctx, &long)?.0, 199);
            let next = [ctx.tokens(), &text(20, 2)[..]].concat();
            assert_eq!(turn(&mut ctx, &next)?.0, 211);
            // Back by less than the cache has room for.
            let near = [&next[..190], &[9, 9, 9]].concat();
            assert_eq!(turn(&mut ctx, &near)?.0, 190);
            // Back to where the cache lost the keys of the window. The
            // state at the change is saved, so the next prompts that change
            // after it read little.
            let far = |k: u32| [&next[..100], &[k; 90][..]].concat();
            assert_eq!(turn(&mut ctx, &far(7))?, (0, Read::Prefill(190)));
            assert_eq!(turn(&mut ctx, &far(8))?, (100, Read::Prefill(90)));
            assert_eq!(turn(&mut ctx, &far(9))?.0, 100);
            ctx.reset();
            assert_eq!(turn(&mut ctx, &text(150, 3))?.0, 0);
            // Many cuts of any length.
            let mut rng = 5;
            for _ in 0..12 {
                rng = (rng * 1103515245 + 12345) % (1usize << 31);
                let kept = (rng >> 8) % ctx.tokens().len();
                let new = 1 + (rng >> 16) % (T - 13 - kept).min(120);
                let prompt = [&ctx.tokens()[..kept], &text(new, rng)[..]].concat();
                turn(&mut ctx, &prompt)?;
            }
            Ok(())
        })
        .unwrap();
    }
}

/// C with the portable GEMM gives the bits of the interpreter around the
/// cache, in one row and in rows at different positions.
#[test]
fn c_gives_the_bits_of_the_interpreter() {
    let opts = COptions {
        portable_gemm: true,
        ..COptions::default()
    };
    if !tools::have_cc() {
        return;
    }
    let tokens = text(T, 4);
    for config in [GEMMA3, GEMMA4, GLIMMER] {
        let (t, params) = trainer(&source(config));
        let feed = |m: &mut frugl_train::Logits| {
            let mut rows = vec![m.logits(Feed::Window(&tokens[..170], 0))?];
            for (p, &token) in tokens.iter().enumerate().skip(170) {
                rows.push(m.logits(Feed::Next(token, p))?);
            }
            Ok::<_, String>(rows)
        };
        let env = t.start_env::<f32>(start(&params)).unwrap();
        let want = t.with_env(&env, |m, _| feed(m)).unwrap();
        let sampler = t
            .build_sampler(&opts, Device::Cpu, Weights::F32, || {})
            .unwrap();
        let got = t.with_sampler(&sampler, params.clone(), 0, |m, _| feed(m));
        assert!(want == got.unwrap());
        // Two rows: the first reads from 0 and the other is 90 tokens ahead.
        let both = t.with_rows_env(&env, 2, |m| {
            m(Feeds::Windows(&[(&tokens[..1], 0), (&tokens[..91], 0)]))?;
            let mut out = Vec::new();
            for p in 1..T - 90 {
                out = m(Feeds::Next(&[(tokens[p], p), (tokens[p + 90], p + 90)]))?;
            }
            Ok(out)
        });
        let both = both.unwrap();
        assert!(diff(&both[both.len() / 2..], &want[T - 170]) < 1e-5);
    }
}

/// The plan names the two copies of the windows, which have the bytes of
/// their states, and a model without a window has none.
#[test]
fn the_plan_names_the_copies_of_the_windows() {
    for config in [GEMMA3, GEMMA4, GLIMMER] {
        let m = frugl_front::compile(&source(config)).ok().unwrap();
        let plan = |chunk| {
            frugl_train::plan_sampling_by(&m, Target::Cpu, Weights::F32, chunk, DType::F32).unwrap()
        };
        let (t, _) = trainer(&source(config));
        let step = &t.kv.as_ref().unwrap().step;
        let windows = (step.states.iter()).filter(|s| s.name.starts_with("window"));
        let bytes: usize = windows.map(|s| 2 * 4 * s.ty.elems()).sum();
        let p = plan(CHUNK);
        assert!(bytes > 0 && p.copied_bytes() == bytes as u64);
        assert_eq!(p.chat_bytes(), p.total_bytes() + p.copied_bytes());
        let text = p.text(None).unwrap();
        assert!(text.contains(&format!("({bytes} bytes)  for chats that go back")));
        // With this chunk a window would not be shorter than the context.
        let p = plan(T);
        assert_eq!(p.copied_bytes(), 0);
        assert!(!p.text(None).unwrap().contains("on top"));
    }
}

/// At temperature 0 a reply has the tokens that the whole forward graph
/// gives, in f32 and many windows after the prompt.
#[test]
fn a_long_reply_keeps_its_tokens() {
    if !tools::have_cc() {
        return;
    }
    let prompt = text(100, 6);
    for config in [GEMMA3, GEMMA4, GLIMMER] {
        let (mut t, params) = trainer(&source(config));
        let mut reply = |cached: bool| {
            if !cached {
                t.kv = Err("turned off".into());
            }
            let sampler = t
                .build_sampler(&COptions::default(), Device::Cpu, Weights::F32, || {})
                .unwrap();
            let mut ctx = t.context(Device::Cpu);
            ctx.append(&prompt);
            t.with_sampler(&sampler, params.clone(), 0, |m, cache| {
                assert_eq!(cache, cached);
                let draw = Draw::new(0.0, 150);
                ctx.generate(m, cache, &draw, &[], &mut Rng(0), &mut |_, _| true)
            })
            .unwrap();
            ctx.tokens().to_vec()
        };
        let tokens = reply(true);
        assert_eq!(tokens.len(), 250);
        assert!(tokens == reply(false));
    }
}

/// Steps that a GPU runs ahead of the host write past the end of a reply.
/// The chat goes back over them with the tokens of a model that waits, also
/// with a cache in f16 and with replies in rows.
#[test]
fn queued_steps_leave_the_window_whole() {
    if !tools::have_cc() {
        return;
    }
    let opts = COptions {
        portable_gemm: true,
        ..COptions::default()
    };
    let (mut t, params) = trainer(&source(GLIMMER));
    let logits = t.fwd.outputs.iter().find(|o| o.name == "logits").unwrap();
    t.kv = Ok(Kv::new(&t.fwd, logits.node, CHUNK, DType::F16).unwrap());
    let mut sampler = t
        .build_sampler(&opts, Device::CudaEmulated, Weights::F32, || {})
        .unwrap();
    assert!(sampler.overlap);
    let mut chat = |overlap: bool, temperature: f64, block: usize| {
        sampler.overlap = overlap;
        let mut ctx = t.context(Device::Cpu);
        let mut all = Vec::new();
        t.with_sampler(&sampler, params.clone(), 0, |m, cache| {
            let mut kept = 0;
            for (k, back) in [0, 1, 62, 64, 3, 90, 64, 64, 30, 0].into_iter().enumerate() {
                let new = text(30, k + 1);
                let prompt = [&ctx.tokens()[..kept], &new[..]].concat();
                // With a block the state is saved before the last tokens.
                ctx.turn(m, &prompt, block, Vec::new())?;
                // The caller ends the reply while steps are queued.
                let mut left = 20 + k;
                let draw = Draw::new(temperature, 70);
                ctx.generate(m, cache, &draw, &[], &mut Rng(1), &mut |_, _| {
                    left -= 1;
                    left > 0
                })?;
                all.push(ctx.tokens().to_vec());
                kept = ctx.tokens().len().saturating_sub(back);
            }
            Ok(())
        })
        .unwrap();
        assert!(all.iter().any(|t| t.len() > 150));
        all
    };
    for temperature in [0.0, 0.8] {
        for block in [0, 3] {
            let [queued, waits] = [true, false].map(|o| chat(o, temperature, block));
            assert_eq!(queued, waits);
        }
    }
}

/// The logits that `m` gives for a reply of `n` tokens after the tokens of
/// `ctx`, as bits.
fn reply(ctx: &mut Context, m: &mut frugl_train::Logits, n: usize) -> Result<Vec<u64>, String> {
    let draw = Draw {
        logits: true,
        ..Draw::new(0.0, n)
    };
    let mut bits = Vec::new();
    ctx.generate(m, true, &draw, &[], &mut Rng(0), &mut |_, row| {
        bits.extend(row.unwrap().iter().map(|v| v.to_bits()));
        true
    })?;
    Ok(bits)
}

/// Conversations that take turns, go on, start again and are cut back
/// anywhere get the bits of a model that read only their prompt, with room
/// for all their caches, for one and for none.
#[test]
fn conversations_take_turns_around_the_cache() {
    if !tools::have_cc() {
        return;
    }
    let opts = COptions {
        portable_gemm: true,
        ..COptions::default()
    };
    for config in [GEMMA3, GEMMA4, GLIMMER] {
        let (t, params) = trainer(&source(config));
        let sampler = t
            .build_sampler(&opts, Device::Cpu, Weights::F32, || {})
            .unwrap();
        t.with_sampler(&sampler, params.clone(), 0, |m, _| {
            let one = m.parks(180, 180);
            // The windows take the same memory from where they are full.
            assert!(m.parks(200, 200) - one < one / 8);
            for (room, comes_back) in [(1 << 30, true), (one * 3 / 2, true), (0, false)] {
                let mut ctx = t.context(Device::Cpu).with_room(room);
                let mut talks: Vec<Vec<u32>> = (1..4).map(|k| text(110 + 20 * k, k)).collect();
                let mut turns = Vec::new();
                let (mut rng, mut last, mut back) = (7, 0, 0);
                for turn in 0..40 {
                    rng = (rng * 1103515245 + 12345) % (1usize << 31);
                    let k = (rng >> 8) % 3;
                    let talk = &mut talks[k];
                    let kept = match (rng >> 12) % 4 {
                        // Cut back anywhere, or a little.
                        0 => (rng >> 16) % talk.len(),
                        1 => talk.len() - 10,
                        _ => talk.len(),
                    };
                    let kept = if kept > 200 { 130 } else { kept };
                    talk.truncate(kept);
                    talk.extend(text(20, turn + 5));
                    let held = ctx.turn(m, talk, 0, Vec::new())?;
                    // Only a copy holds that much of another conversation.
                    back += usize::from(turn > 0 && k != last && held > 100);
                    last = k;
                    let bits = reply(&mut ctx, m, 5)?;
                    turns.push((talk.clone(), bits));
                    *talk = ctx.tokens().to_vec();
                }
                assert_eq!(back > 0, comes_back, "{back} with room for {room}");
                for (i, (prompt, bits)) in turns.iter().enumerate() {
                    let mut alone = t.context(Device::Cpu);
                    alone.append(prompt);
                    assert!(
                        *bits == reply(&mut alone, m, 5)?,
                        "turn {i}, room for {room}"
                    );
                }
            }
            Ok(())
        })
        .unwrap();
    }
}

/// Two conversations of a recurrent model that take turns get the bits that
/// each gets alone, and go on where they ended. A short one between them,
/// such as the title of a chat, costs them nothing.
#[test]
fn conversations_of_a_recurrent_model_take_turns() {
    if !tools::have_cc() {
        return;
    }
    let opts = COptions {
        portable_gemm: true,
        ..COptions::default()
    };
    let (t, params) = trainer(&source(QWEN3_5));
    let sampler = t
        .build_sampler(&opts, Device::Cpu, Weights::F32, || {})
        .unwrap();
    // What the plan counts for a conversation that fills the context.
    let m = frugl_front::compile(&source(QWEN3_5)).ok().unwrap();
    let plan =
        frugl_train::plan_sampling_by(&m, Target::Cpu, Weights::F32, CHUNK, DType::F32).unwrap();
    let most = plan.parked_bytes() as usize;
    // What each turn of the conversations `order` held and got.
    let run = |order: &[usize], room: usize| {
        let mut got = vec![Vec::new(); 2];
        t.with_sampler(&sampler, params.clone(), 0, |m, _| {
            let takes = m.parks(T, T);
            assert!(takes <= most && most < takes + takes / 2, "{takes} {most}");
            let mut ctx = t.context(Device::Cpu).with_room(room);
            let mut talks = [text(100, 1), text(90, 2)];
            for turn in 0..4 {
                for &k in order {
                    let held = ctx.turn(m, &talks[k], 0, Vec::new())?;
                    got[k].push((held, reply(&mut ctx, m, 5)?));
                    talks[k] = ctx.tokens().to_vec();
                    talks[k].extend(text(20, turn + 5));
                    if order.len() > 1 {
                        ctx.turn(m, &text(20, turn + 50), 0, Vec::new())?;
                        reply(&mut ctx, m, 5)?;
                    }
                }
            }
            Ok(())
        })
        .unwrap();
        got
    };
    let turns = run(&[0, 1], 3 * most);
    for (k, turn) in turns.iter().enumerate() {
        assert_eq!(*turn, run(&[k], 0)[k], "conversation {k}");
        let held: Vec<usize> = turn.iter().map(|t| t.0).collect();
        let first = 100 - 10 * k;
        assert_eq!(held, [0, first + 4, first + 29, first + 54]);
    }
    let again = run(&[0, 1], 0);
    assert!(again.iter().flatten().all(|t| t.0 == 0));
}

/// A chat that goes on and goes back gives the same bits on a server that never
/// stops and on one that starts again before each turn and has only the files
/// of a [`Shelf`]: for a model with a window, one with a running state and one
/// with neither, also with a matrix library, where a token that is read another
/// time has other bits. Other weights and another context do not use the files.
#[test]
fn a_chat_goes_on_after_a_restart() {
    if !tools::have_cc() {
        return;
    }
    let whole = GEMMA3.replace("sliding_attention", "full_attention");
    let dir = std::env::temp_dir().join(format!("frugl-chats-{}", std::process::id()));
    for config in [&whole, GEMMA3, GEMMA4, GLIMMER, QWEN3_5] {
        let (t, params) = trainer(&source(config));
        let mut other = params.clone();
        if let Some(SavedData::F32(v)) = other.last_mut().map(|p| &mut p.data) {
            v[0] += 1.0;
        }
        for portable_gemm in [true, false] {
            let _ = std::fs::remove_dir_all(&dir);
            let opts = COptions {
                portable_gemm,
                ..COptions::default()
            };
            let sampler = t
                .build_sampler(&opts, Device::Cpu, Weights::F32, || {})
                .unwrap();
            // What each of the turns held and got, and the prompt after them.
            let turns = |from: usize, to: usize, mut talk: Vec<u32>, params: &[Saved]| {
                let mut got = Vec::new();
                t.with_sampler(&sampler, params.to_vec(), 0, |m, _| {
                    let mut ctx = t.context(Device::Cpu);
                    if to - from == 1 {
                        let key = m.key().expect("its cache can be copied");
                        ctx.keep_on(Shelf::open(&dir, key, 1 << 30, 50)?);
                    }
                    for turn in from..to {
                        // The next prompt leaves the last two tokens out.
                        let held = ctx.turn(m, &talk, 2, Vec::new())?;
                        ctx.leave_at(talk.len() - 2);
                        ctx.reply_at(talk.len() - 3);
                        got.push((held, reply(&mut ctx, m, 5)?));
                        ctx.keep(m, &mut || false);
                        talk.truncate(talk.len() - 2);
                        match turn {
                            2 => talk.truncate(100),
                            _ => talk.extend(&ctx.tokens()[talk.len() + 2..]),
                        }
                        talk.extend(text(12 + turn, turn + 5));
                    }
                    Ok(())
                })
                .unwrap();
                (got, talk)
            };
            let want = turns(0, 6, text(120, 1), &params).0;
            assert!(want.iter().filter(|w| w.0 > 100).count() >= 3);
            let mut talk = text(120, 1);
            for (turn, want) in want.iter().enumerate() {
                let (got, next) = turns(turn, turn + 1, talk.clone(), &params);
                assert!(got[0] == *want, "turn {turn}: {} {}", got[0].0, want.0);
                if turn == 5 {
                    assert_eq!(turns(turn, turn + 1, talk, &other).0[0].0, 0);
                }
                talk = next;
            }
            // Another request comes before the chat is written, and then the
            // chat goes on: on the same server, and after a restart.
            let _ = std::fs::remove_dir_all(&dir);
            let mut first = Vec::new();
            let mut goes_on = |restarts: bool| {
                let mut got = None;
                for turn in if restarts { 0..2 } else { 2..3 } {
                    t.with_sampler(&sampler, params.to_vec(), 0, |m, _| {
                        let mut ctx = t.context(Device::Cpu).with_room(1 << 24);
                        if restarts {
                            let key = m.key().expect("its cache can be copied");
                            ctx.keep_on(Shelf::open(&dir, key, 1 << 30, 50)?);
                        }
                        let mut ask = |prompt: &[u32]| {
                            let held = ctx.turn(m, prompt, 0, Vec::new())?;
                            ctx.reply_at(prompt.len() - 1);
                            let got = reply(&mut ctx, m, 5)?;
                            if ctx.tokens().len() < 100 {
                                ctx.keep(m, &mut || false);
                            }
                            Ok::<_, String>((held, got, ctx.tokens().to_vec()))
                        };
                        if turn != 1 {
                            first = ask(&text(120, 1))?.2;
                            ask(&text(60, 9))?;
                        }
                        if turn != 0 {
                            got = Some(ask(&[&first[..], &text(9, 3)].concat())?);
                        }
                        Ok(())
                    })
                    .unwrap();
                }
                got.unwrap()
            };
            let want = goes_on(false);
            assert!(want.0 >= 120, "{}", want.0);
            assert!(goes_on(true) == want);
        }
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

/// A chat template may leave the end of a prompt out of the next one, such as
/// the empty think block of Gemma 4 12B. Then a chat goes back to before its
/// last reply at every turn. It reads only what is new also if the reply was
/// long, alone and in turns with another chat, and gets the bits of a model
/// that read only its prompt.
#[test]
fn a_long_reply_is_left_out_without_reading_the_chat_again() {
    if !tools::have_cc() {
        return;
    }
    let opts = COptions {
        portable_gemm: true,
        ..COptions::default()
    };
    let block = [62, 63];
    for config in [GEMMA3, GEMMA4, GLIMMER] {
        let (t, params) = trainer(&source(config));
        let sampler = t
            .build_sampler(&opts, Device::Cpu, Weights::F32, || {})
            .unwrap();
        t.with_sampler(&sampler, params.clone(), 0, |m, _| {
            for chats in [1, 2] {
                let mut ctx = t.context(Device::Cpu).with_room(1 << 30);
                let mut talks: Vec<_> = (0..chats).map(|k| text(90 + 10 * k, k + 1)).collect();
                let mut asked = vec![0; chats];
                let mut turns = Vec::new();
                // The last turn follows a long reply.
                for (turn, n) in [5, 5, 70, 5].into_iter().enumerate() {
                    for (talk, asked) in talks.iter_mut().zip(&mut asked) {
                        let prompt = [&talk[..], &block].concat();
                        let held = ctx.turn(m, &prompt, block.len(), Vec::new())?;
                        // A short turn may not be worth a copy of its own.
                        assert!(held <= *asked && held + 64 > *asked, "{held} of {asked}");
                        let bits = reply(&mut ctx, m, n)?;
                        turns.push((prompt.clone(), n, bits));
                        *asked = talk.len();
                        talk.extend(&ctx.tokens()[prompt.len()..]);
                        talk.extend(text(20, turn + 9));
                    }
                }
                for (i, (prompt, n, bits)) in turns.iter().enumerate() {
                    let mut alone = t.context(Device::Cpu);
                    alone.append(prompt);
                    assert!(
                        *bits == reply(&mut alone, m, *n)?,
                        "turn {i} of {chats} chats"
                    );
                }
            }
            Ok(())
        })
        .unwrap();
    }
}

/// A conversation joins one that runs alone, as in `frugl serve`: the cache
/// of the first moves to a row, the second is read and moves to the other,
/// both go on in rows, and then each goes on alone. All the while each gets
/// the bits that it gets alone.
#[test]
fn a_conversation_joins_another_around_the_cache() {
    if !tools::have_cc() {
        return;
    }
    let opts = COptions {
        portable_gemm: true,
        ..COptions::default()
    };
    let bits = |row: &[f64]| row.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
    for config in [GEMMA3, GEMMA4, GLIMMER] {
        let (t, params) = trainer(&source(config));
        let sampler = t
            .build_serving_sampler(&opts, Device::Cpu, Weights::F32, 2, || {})
            .unwrap();
        // They share their first 10 tokens.
        let start = text(10, 9);
        let [a, b] = [1, 2].map(|k| [&start[..], &text(220, k)].concat());
        t.with_rows(&sampler, params.clone(), 0, |one, _, rows| {
            let rows = rows.expect("the model runs on rows");
            assert!(rows.copies());
            let mut want = Vec::new();
            for text in [&a, &b] {
                let mut all = Vec::new();
                for (pos, &k) in text.iter().enumerate() {
                    all.push(bits(&one.logits(Feed::Next(k, pos))?));
                }
                want.push(all);
            }
            // The first runs alone, long enough to go around.
            let row = one.logits(Feed::Window(&a[..120], 0))?;
            assert!(bits(&row) == want[0][119]);
            for pos in 120..140 {
                let row = one.logits(Feed::Next(a[pos], pos))?;
                assert!(bits(&row) == want[0][pos]);
            }
            rows.copy(0, 0..140, true);
            let row = one.logits(Feed::Window(&b[..100], 0))?;
            assert!(bits(&row) == want[1][99]);
            rows.copy(1, 0..100, true);
            for i in 0..40 {
                let out =
                    rows.logits(Feeds::Next(&[(a[140 + i], 140 + i), (b[100 + i], 100 + i)]))?;
                let (x, y) = out.split_at(out.len() / 2);
                assert!(bits(x) == want[0][140 + i], "the first at {}", 140 + i);
                assert!(bits(y) == want[1][100 + i], "the second at {}", 100 + i);
            }
            // The second ends and the first goes on alone. The start that
            // they share is in the cache.
            rows.copy(0, 10..180, false);
            for pos in 180..230 {
                let row = one.logits(Feed::Next(a[pos], pos))?;
                assert!(bits(&row) == want[0][pos], "the first at {pos}");
            }
            rows.copy(0, 180..230, true);
            // The next turn of the second.
            rows.copy(1, 10..140, false);
            let row = one.logits(Feed::Window(&b[..200], 140))?;
            assert!(bits(&row) == want[1][199]);
            let row = one.logits(Feed::Next(b[200], 200))?;
            assert!(bits(&row) == want[1][200]);
            Ok(())
        })
        .unwrap();
    }
}

/// Attention with a window over keys and values that another attention
/// reads whole keeps all of them, as does a cache that would not be shorter
/// than the context.
#[test]
fn a_cache_stays_whole_without_a_proof_of_the_window() {
    let shared = |mask: &str, t: usize| {
        format!(
            "const V = 64; const B = 1; const T = {t}; const C = 16;
model M {{
  param wte: f32[V, C] = normal(0.02);
  param q: f32[C, C] = normal(0.02);
  param k: f32[C, C] = normal(0.02);
}}
fn forward(m: M, idx: i32[B, T]) -> f32[B, T, V] {{
  let x = m.wte[idx];
  let k = x @ m.k;
  let near = softmax(causal_mask((x @ m.q) @ k.T, window = 4), -1) @ x;
  let all = softmax({mask}, -1) @ x;
  return (near + all) @ m.wte.T;
}}
train t {{
  model M;
  data train = tokens(\"train.bin\", B, T);
  loss mean(cross_entropy(forward(model, batch.idx), batch.tgt));
  optimizer AdamW(lr = 1e-3);
  steps 1;
}}
"
        )
    };
    let kv = |src: &str| trainer(src).0.kv.unwrap();
    let window = "causal_mask((k @ m.q) @ k.T, window = 4)";
    assert_eq!(caches(&kv(&shared(window, T))), [vec![86; 2], vec![]]);
    let whole = "causal_mask((k @ m.q) @ k.T)";
    assert_eq!(caches(&kv(&shared(whole, T))), [vec![], vec![T; 2]]);
    // Weights moved to later positions read keys before the window.
    let near = "softmax(causal_mask((x @ m.q) @ k.T, window = 4), -1)";
    let moved = shared(window, T).replace(near, &format!("shift({near}, 100, axis = 1)"));
    assert!(moved.contains("shift") && caches(&kv(&moved))[0].is_empty());
    assert_eq!(caches(&kv(&shared(window, 86))), [vec![], vec![86; 2]]);
    assert!(!kv(&shared(window, 86)).window && kv(&shared(window, T)).window);
}
