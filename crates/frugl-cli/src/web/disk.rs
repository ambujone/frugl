//! `frugl build --target webgpu` of a model whose frozen weights do not fit in
//! the budget. The page keeps them on the visitor's disk and a step brings each
//! part to the graphics chip just before the kernels that read it.
//!
//! It writes NAME.weights, which has the frozen weights where the step reads
//! them and then what the step keeps, NAME.json with the step and with the
//! model that answers, both as WGSL, and NAME.js, made of `web/disk.js`.

use super::{allow_nothing, gpu_program, list, no_input, not_on_gpu, open_gpu, supported};
use crate::file_error;
use crate::sha256::Sha256;
use frugl_front::{Module, Step};
use frugl_ir::Op;
use frugl_plan::{Allow, Fit, Planner, fmt_bytes};
use frugl_sched::{BufKind, BufferId, Target};
use frugl_train::json::quote;
use frugl_train::{PEFT_FILE, SamplePlan, Trainer, Weights};
use std::borrow::Cow;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::Path;
use std::sync::Arc;

const DISK_JS: &str = include_str!("disk.js");
const DISK_GPU_JS: &str = include_str!("disk_gpu.js");
const DISK_STEP_JS: &str = include_str!("disk_step.js");

/// The page compares the weights in parts of this many bytes, as they come.
const PART: u64 = 64 << 20;

/// Builds `m`, with the text `src` and its files relative to `dir`, if it fits
/// in its budget only with its frozen weights on the disk.
pub fn build(
    src: &str,
    m: &Module,
    dir: &Path,
    out: &Path,
    name: &str,
) -> Option<Result<(), String>> {
    let train = m.train.as_ref()?;
    let budget = train.budget?;
    let from = dir.join(train.checkpoint.as_ref()?);
    let mut t = Trainer::for_plan(m, Weights::of(m)).ok()?;
    let fit = {
        let mut planner = Planner::new(Cow::Borrowed(&t.step), Target::Gpu);
        planner.host_memory(Some(0));
        planner.fit_as_allowed(Some(budget), Allow::default())
    };
    let fit = match fit {
        Ok(fit) if fit.hosted.is_none() => return None,
        fit => fit,
    };
    allow_nothing(train);
    let fit = match fit {
        Ok(fit) => fit,
        Err(e) => return Some(Err(e.to_string())),
    };
    let mut write_all = || {
        supported(m)?;
        if let Some(n) = (t.step.nodes.iter()).find(|n| matches!(n.op, Op::Conv2d { .. })) {
            let instead = "a program without it";
            return Err(not_on_gpu(src, &n.origin, "`conv2d`", instead));
        }
        if train.params_bf16 {
            return Err("a page with weights on the disk learns in f32: \
                        remove `store bf16 for params;`"
                .into());
        }
        let read = ["idx", "tgt", "mask"];
        if let Some(i) = (t.step.inputs.iter()).find(|i| !read.contains(&&i.name[..])) {
            return Err(no_input(&i.name));
        }
        t.set_dir(m, dir);
        t.files = crate::hub::OneAtATime::of(&from)?.map(|f| Arc::new(f) as _);
        let answer = t.plan_for_page(&fit.program, budget)?;
        std::fs::create_dir_all(out).map_err(|e| file_error(out, &e))?;
        write(m, &t, &fit, &answer, &from, out, name)
    };
    Some(write_all())
}

fn write(
    m: &Module,
    t: &Trainer,
    fit: &Fit,
    answer: &SamplePlan,
    from: &Path,
    out: &Path,
    name: &str,
) -> Result<(), String> {
    if let Some(d) = fit.describe() {
        println!("{d}");
    }
    let opt = m.step.as_ref().ok_or("no optimizer")?;
    let classes = (m.graph.nodes.iter()).find_map(|n| match n.op {
        Op::SoftmaxXent { classes } => Some(classes),
        _ => None,
    });
    let vocab = classes.ok_or("the loss has no cross_entropy")?;
    let mut params = t.open_from(from)?;
    // PEFT's name, unless it cannot read what the program trains.
    let learned = t.learned(&out.join(PEFT_FILE), Some(&mut params));
    let learned = learned.or_else(|_| {
        let other = out.join(format!("{name}.safetensors"));
        t.learned(&other, Some(&mut params))
    })?;

    let path = out.join(format!("{name}.weights"));
    let at = |e: std::io::Error| file_error(&path, &e);
    let mut file = (File::options().read(true).write(true).create(true))
        .truncate(true)
        .open(&path)
        .map_err(at)?;
    let kept = t.write_for_page(fit, params, 0, &file)?;
    let frozen = fit.plan.layout.host_bytes;
    file.set_len(frozen).map_err(at)?;
    file.seek(SeekFrom::Start(frozen)).map_err(at)?;
    for x in &kept {
        file.write_all(x).map_err(at)?;
    }
    let bytes = frozen + kept.iter().map(|x| x.len() as u64).sum::<u64>();

    file.rewind().map_err(at)?;
    let (mut parts, mut part) = (Vec::new(), Vec::new());
    while (&mut file).take(PART).read_to_end(&mut part).map_err(at)? > 0 {
        let mut hash = Sha256::new();
        hash.update(&part);
        parts.push(quote(&hash.hex()));
        part.clear();
    }
    let parts = list(parts.into_iter());

    let (head, places) = t.learned_head(&learned)?;
    let names = kept_names(fit);
    let places = places.iter().map(|p| {
        let at = names.iter().position(|n| n == p);
        let missing = || format!("{}: no `{p}`, which the program freezes", from.display());
        at.map(|i| i.to_string()).ok_or_else(missing)
    });
    let places = places.collect::<Result<Vec<_>, String>>()?;
    let step = gpu_step(fit, opt);
    let answer = gpu_answer(fit, answer, opt)?;
    let mut id = Sha256::new();
    for part in [&step, &answer, &parts, learned.base().unwrap_or("")] {
        id.update(part.as_bytes());
    }
    let id = &id.hex()[..16];
    let [batch, context] = t.shape;
    let masked = m.graph.inputs.iter().any(|i| i.name == "mask");
    let about = format!(
        "{{\"id\":\"{id}\",\"batch\":{batch},\"context\":{context},\"vocab\":{vocab},\"masked\":{masked},\
         \"frozen\":{frozen},\"weights\":{bytes},\"parts\":{parts},\"learned\":{{\"kept\":{},\"head\":{},\"config\":{}}},\n\
         \"step\":{step},\n\"answer\":{answer}}}",
        list(places.into_iter()),
        quote(&head),
        learned.config().map_or("null".into(), quote)
    );
    // This page has no step for the processor.
    let open = open_gpu(DISK_STEP_JS, DISK_GPU_JS)
        .replace(
            "call train or use a smaller model",
            "close other tabs and programs",
        )
        .replace("cannot run this step, call train:", "cannot run this step:")
        .replace(": call train, which runs on the processor", "");
    let js = DISK_JS.replace("GPU_OPEN\n", &open);
    for (end, text) in [("js", js.replace("NAME", name)), ("json", about)] {
        let p = out.join(format!("{name}.{end}"));
        std::fs::write(&p, &text).map_err(|e| file_error(&p, &e))?;
        println!("{}: {} bytes", p.display(), text.len());
    }
    println!("{}: {}", path.display(), fmt_bytes(bytes));
    let words = from.with_file_name("tokenizer.json");
    if words.is_file() {
        let to = out.join(format!("{name}.tokenizer.json"));
        std::fs::copy(&words, &to).map_err(|e| file_error(&to, &e))?;
        println!("{}", to.display());
    }
    Ok(())
}

/// The tensors that the step keeps on the chip, in their order.
fn kept(fit: &Fit) -> impl Iterator<Item = &BufferId> {
    let p = &fit.program;
    p.persistent.iter().filter(|b| !p.host.contains(b))
}

fn kept_names(fit: &Fit) -> Vec<&str> {
    let name = |b: &BufferId| fit.program.buffer(*b).name.as_str();
    kept(fit).map(name).collect()
}

/// The step as JSON: beside what [`gpu_program`] says the place and the bytes
/// of what it keeps, and what comes from the disk.
fn gpu_step(fit: &Fit, opt: &Step) -> String {
    let p = &fit.program;
    gpu_program(p, &fit.plan.layout, opt, "loss", |gpu| {
        let at = |b: &BufferId| gpu.addr[b.index()];
        let place = |b| format!("[{},{}]", at(b), p.buffer(*b).bytes());
        let reads = gpu.reads.iter().map(|r| {
            let (rows, bound) = r.rows.map_or((-1, 0), |r| (at(&r.at) as i64, r.bound));
            format!(
                "[{},{},{},{},{rows},{bound}]",
                r.before, r.to, r.from, r.bytes
            )
        });
        format!(
            "\"kept\":{},\"reads\":{},\"keep\":[]",
            list(kept(fit).map(place)),
            list(reads)
        )
    })
}

/// The model that reads one token, `plan`, as JSON: beside what
/// [`gpu_program`] says where it has the params that `fit` keeps, what comes
/// from the disk before the first token, its states and its experts.
fn gpu_answer(fit: &Fit, plan: &SamplePlan, opt: &Step) -> Result<String, String> {
    let (_, p, layout) = &plan.models[0];
    let find = |name: &str| p.persistent.iter().find(|&&b| p.buffer(b).name == name);
    // Where a frozen param starts on the disk.
    let trained = &fit.program;
    let on_disk = |name: &str| {
        let b = trained
            .host
            .iter()
            .find(|&&b| trained.buffer(b).name == name)?;
        Some(fit.plan.layout.of(*b).1)
    };
    let params = (kept(fit).filter(|&&b| trained.buffer(b).kind == BufKind::Param))
        .map(|&b| find(&trained.buffer(b).name).copied());
    let params: Option<Vec<BufferId>> = params.collect();
    let params = params.ok_or("internal error: the answers have other params than the step")?;
    let more = p.inputs.iter().map(|&b| &p.buffer(b).name);
    if let Some(name) = more.into_iter().find(|n| !["idx", "pos"].contains(&&n[..])) {
        return Err(format!(
            "a page answers from tokens and this model also reads `{name}`"
        ));
    }
    let logits = p.outputs.iter().find(|(n, _)| n == "logits");
    let logits = logits.ok_or("the model has no logits")?.1;
    Ok(gpu_program(p, &layout.layout, opt, "logits", |gpu| {
        let at = |b: &BufferId| gpu.addr[b.index()];
        let place = |b: &BufferId| format!("[{},{}]", at(b), p.buffer(*b).bytes());
        let here = (p.persistent.iter()).filter(|b| !p.host.contains(b) && !params.contains(b));
        let (from_disk, states): (Vec<_>, Vec<_>) =
            here.partition(|&&b| p.buffer(b).kind == BufKind::Param);
        let load = from_disk.iter().map(|&b: &&BufferId| {
            let b_ = p.buffer(*b);
            let from = on_disk(&b_.name).expect("a frozen param is on the disk");
            format!("[{},{from},{}]", at(b), b_.bytes())
        });
        let keep = gpu.keeps.iter().map(|(i, k)| {
            format!(
                "[{i},{},{},{},{},{},{}]",
                k.at, k.stride, k.batch, k.first, k.bound, k.to
            )
        });
        let tables = p.host.iter().zip(&gpu.cache.tables).flat_map(|(b, t)| {
            let from = on_disk(&p.buffer(*b).name).expect("experts are on the disk");
            let codes = format!("[{from},{},{}]", t.to, t.codes);
            let scales = from + t.from_scales - t.from;
            let scales = (t.scales > 0).then(|| format!("[{scales},{},{}]", t.to_scales, t.scales));
            [Some(codes), scales].into_iter().flatten()
        });
        format!(
            "\"kept\":{},\"reads\":[],\"load\":{},\"states\":{},\"keep\":{},\"logits\":{},\
             \"experts\":{{\"slots\":{},\"tables\":{}}}",
            list(params.iter().map(place)),
            list(load),
            list(states.iter().map(|b| place(b))),
            list(keep),
            place(&logits),
            gpu.cache.slots,
            list(tables),
        )
    }))
}
