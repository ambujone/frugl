//! `frugl fit` without a model: the biggest model of a short list that this
//! computer can teach, and the commands that start it.
//!
//! The list is `models.txt`, which `scripts/fit-models.py` writes. It has the
//! config of each model, so that nothing downloads, and the smallest plan of
//! its step, so that no time goes into a search that cannot end well. What is
//! said to fit was planned here and now as `frugl train` plans it.

use super::{CONTEXT, Planner};
use crate::{hub, options, plan, serve};
use frugl_plan::fmt_bytes;
use frugl_train::{Device, Trainer, Tune, Weights};
use std::path::PathBuf;
use std::sync::Mutex;

/// The models with their configs, the smallest first.
const MODELS: &str = include_str!("models.txt");

/// The ways to store the weights that do not train, the best first, and the
/// lengths of a text in tokens for which the list has the smallest plans.
const WEIGHTS: [Weights; 3] = [Weights::Bf16, Weights::Q8, Weights::Q4];
const CONTEXTS: [usize; 3] = [CONTEXT, 2 * CONTEXT, 4 * CONTEXT];

/// What a run takes besides its plan: the program, the tokenizer, the texts
/// and the memory that loading the weights needed. Models of 4B to 9B took 288
/// to 320 MiB on Linux.
const OWN: u64 = 300 << 20;

/// The file with 60 reviews to start with.
const REVIEWS: &str = "https://ambujone.github.io/frugl/own-your-ai/reviews.csv";

/// A model of the list.
struct Listed {
    id: &'static str,
    /// The day it was created on Hugging Face.
    #[cfg_attr(not(test), expect(dead_code))]
    released: &'static str,
    /// Its weights, such as `14B`.
    size: &'static str,
    /// The bytes that frugl downloads for it.
    download: u64,
    /// The bytes of the smallest plan on a CPU for each of [`WEIGHTS`] and
    /// each of [`CONTEXTS`].
    least: [[u64; CONTEXTS.len()]; WEIGHTS.len()],
    /// The bytes of the smallest plan on a card with q4 weights that wait in
    /// the memory of the computer, for [`CONTEXT`].
    card: u64,
    config: &'static str,
}

/// The GiB of `word`, such as `q4=0.79,1.28`, in bytes.
fn sizes<const N: usize>(word: &str, name: &str) -> Option<[u64; N]> {
    let sizes = word.strip_prefix(name)?.strip_prefix('=')?.split(',');
    let bytes = |s: &str| Some((s.parse::<f64>().ok()? * (1u64 << 30) as f64) as u64);
    (sizes.map(bytes).collect::<Option<Vec<u64>>>()?)
        .try_into()
        .ok()
}

/// The models of `text`.
fn listed(text: &'static str) -> Option<Vec<Listed>> {
    let lines: Vec<&str> = text.lines().collect();
    let model = |two: &[&'static str]| {
        let [about, config] = two else { return None };
        let words: Vec<&str> = about.split(' ').collect();
        let [id, released, size, download, bf16, q8, q4, card] = words[..] else {
            return None;
        };
        Some(Listed {
            id,
            released,
            size,
            download: download.parse().ok()?,
            least: [sizes(bf16, "bf16")?, sizes(q8, "q8")?, sizes(q4, "q4")?],
            card: sizes::<1>(card, "card")?[0],
            config,
        })
    };
    lines.chunks(2).map(model).collect()
}

/// What there is to train with.
struct Computer {
    /// The most that a plan may take, on the card if there is one.
    room: u64,
    /// With an NVIDIA card, the memory that is free next to it. The weights
    /// load there first and can wait there.
    beside: Option<u64>,
    /// The free disk under the folder for downloads.
    disk: Option<u64>,
    /// The free disk under this folder if it is another one, where `frugl new`
    /// needs a copy of the weights.
    copy: Option<u64>,
}

/// How a model trains here.
struct Teaches {
    weights: Weights,
    /// The plan of a step on a text of [`CONTEXT`] tokens. On a card the
    /// smallest there is.
    bytes: u64,
    /// A plan with all the weights: the most that they take in the computer
    /// while they load, or wait next to a card.
    all: u64,
    /// Whether weights wait next to the card.
    waits: bool,
    /// The longest text of [`CONTEXTS`] that fits too.
    longest: usize,
}

impl Listed {
    /// The bytes of the run of `frugl new --job` on texts of `context` tokens,
    /// planned in `room` as `frugl train` does. `None` if it does not fit.
    fn run(&self, room: u64, w: Weights, context: usize) -> Result<Option<u64>, String> {
        let planner = Planner {
            name: self.id.into(),
            file: PathBuf::from("config.json"),
            config: self.config.into(),
        };
        let mut m = planner.program(1, context, Some(planner.lora()), Tune::Chat)?;
        if let Some(train) = &mut m.train {
            train.accumulate = crate::tune::ROWS as u64;
        }
        let mut t = Trainer::for_plan(&m, w).map_err(|e| format!("{}: {e}", self.id))?;
        t.write_no_text();
        let Ok(fit) = t.plan_for(&t.step, Some(room), Device::Cpu.step_target(false)) else {
            return Ok(None);
        };
        let run = plan::fit_run(self.id, Some(room), &t, &fit, false);
        Ok(run.ok().map(|r| r.plan.total_bytes()))
    }

    /// How it trains on `c`, or `None` if it does not fit.
    fn teaches(&self, c: &Computer) -> Result<Option<Teaches>, String> {
        // A plan of the list for a CPU has all weights, so they fit next to a
        // card that has room for it if this memory has too.
        let holds = |least: u64| c.beside.is_none_or(|b| least <= b);
        for (weights, least) in WEIGHTS.into_iter().zip(self.least) {
            if least[0] > c.room || !holds(least[0]) {
                continue;
            }
            // For a card this takes minutes, so the plan of the list has to do.
            let bytes = match c.beside {
                Some(_) => Some(least[0]),
                None => self.run(c.room, weights, CONTEXT)?,
            };
            let mut plans = CONTEXTS.into_iter().zip(least);
            let fits = plans.rfind(|(_, least)| *least <= c.room);
            if let (Some(bytes), Some((longest, _))) = (bytes, fits) {
                return Ok(Some(Teaches {
                    weights,
                    bytes,
                    all: least[0],
                    waits: false,
                    longest,
                }));
            }
        }
        let all = self.least[WEIGHTS.len() - 1][0];
        let waits = c.beside.is_some() && holds(all);
        Ok((waits && self.card <= c.room).then_some(Teaches {
            weights: Weights::Q4,
            bytes: self.card,
            all,
            waits: true,
            longest: CONTEXT,
        }))
    }

    /// The bytes that still have to download.
    fn to_download(&self) -> u64 {
        match hub::downloaded(self.id) {
            Some(_) => 0,
            None => (self.download).saturating_sub(hub::downloaded_bytes(self.id)),
        }
    }
}

/// The part of `free` bytes that a plan may take. The rest is for what a run
/// takes besides its plan and for what other programs ask for meanwhile.
fn part(free: u64) -> u64 {
    free.saturating_sub((free / 10).clamp(2 * OWN, 2 << 30))
}

/// The free bytes of the disk that `dir` will be on.
fn free_disk(dir: PathBuf) -> Option<u64> {
    let there = dir.ancestors().find(|d| d.exists())?;
    frugl_train::free_bytes(there)
}

/// `frugl fit [--budget SIZE]`.
pub fn command(args: &[String]) -> Result<(), String> {
    if let Some(i) = args.iter().position(|a| a.contains('/')) {
        let (model, mut rest) = (&args[i], args.to_vec());
        rest.remove(i);
        return Err(format!(
            "the model comes first: frugl fit {model} {}",
            rest.join(" ")
        ));
    }
    let mut budget = None;
    let mut rest = args.iter();
    while let Some(a) = rest.next() {
        match a.as_str() {
            "--budget" => budget = options::parse_budget(a, rest.next())?,
            "--task" | "--batch" | "--context" | "--weights" => {
                return Err(format!(
                    "{a} is for one model, so name it: frugl fit Qwen/Qwen3-0.6B {}",
                    args.join(" ")
                ));
            }
            _ => return Err(crate::help::unknown_option("fit", a)),
        }
    }
    let card = frugl_train::cuda_memory(0).ok();
    let cores = std::thread::available_parallelism().map_or(1, |n| n.get());
    let memory = serve::memory_bytes();
    let free = serve::free_memory();
    // Where the system does not say what is free it is a quarter less than all.
    let left = free.map(part).or(memory.map(|m| m / 4 * 3));
    // More than there is would fail, so a budget only takes less. The
    // commands say it in whole MiB.
    let room = |has: u64| budget.map_or(has, |b| b.min(has)) >> 20 << 20;
    let disk = hub::cache_dir("a/b").ok().and_then(free_disk);
    let here = free_disk(PathBuf::from("."));
    let mut c = Computer {
        room: 0,
        beside: None,
        disk,
        // Two folders with about as much free space are on one disk. Other
        // programs may write to it between the two questions.
        copy: here.filter(|h| disk.is_none_or(|d| h.abs_diff(d) > 1 << 30)),
    };
    let of = |free: Option<u64>, all: u64| match free {
        Some(f) => format!("{} of memory with {} free", fmt_bytes(all), fmt_bytes(f)),
        None => format!("{} of memory", fmt_bytes(all)),
    };
    let mut has = vec![format!("{cores} processor cores")];
    has.extend(memory.map(|m| of(free, m)));
    match card {
        Some((free, all)) => has.push(format!("an NVIDIA card with {}", of(Some(free), all))),
        None if cfg!(target_os = "macos") => {}
        // It may have one: Windows needs WSL 2 for it and a container an option.
        None => has.push("no NVIDIA card that frugl can use".into()),
    }
    has.extend(
        c.disk
            .map(|d| format!("{} of free disk", hub::megabytes(d))),
    );
    println!("This computer has {}.", crate::list(&has));
    let models = listed(MODELS).ok_or("the list of models in frugl is broken")?;
    if let Some((free, _)) = card {
        c.room = room(part(free).min(free.saturating_sub(frugl_train::CUDA_RESERVED)));
        c.beside = Some(left.unwrap_or(0));
        let trains = teach(&models, &c, cores)?;
        if trains.iter().any(Option::is_some) {
            print!("{}", table(&models, &trains, &c));
            return Ok(());
        }
        println!("The card has too little free memory, so this is for the processor.");
        c.beside = None;
    }
    c.room = room(left.or(budget).ok_or(
        "frugl cannot tell how much memory this computer has. Pass --budget SIZE, such as \
         --budget 12GiB",
    )?);
    print!("{}", table(&models, &teach(&models, &c, cores)?, &c));
    Ok(())
}

/// What `c` can teach of `models`, planned on all `cores`, the largest first.
fn teach(models: &[Listed], c: &Computer, cores: usize) -> Result<Vec<Option<Teaches>>, String> {
    let found = Mutex::new(models.iter().map(|_| Ok(None)).collect::<Vec<_>>());
    // The largest take the longest, so they go first.
    let next = Mutex::new((0..models.len()).rev());
    let take = || next.lock().unwrap_or_else(|e| e.into_inner()).next();
    let work = || {
        while let Some(i) = take() {
            let r = models[i].teaches(c);
            found.lock().unwrap_or_else(|e| e.into_inner())[i] = r;
        }
    };
    std::thread::scope(|s| {
        for _ in 0..cores.min(models.len()) {
            s.spawn(work);
        }
    });
    let found = found.into_inner().unwrap_or_else(|e| e.into_inner());
    found.into_iter().collect()
}

/// The table of `models`, the largest first, with how each `trains` on `c` and
/// the commands that start the largest one that has room on the disk too.
fn table(models: &[Listed], trains: &[Option<Teaches>], c: &Computer) -> String {
    // A gigabyte is left for the job itself.
    let on_disk = |m: &Listed| {
        let room = |need: u64, disk: Option<u64>| disk.is_none_or(|d| need + (1 << 30) < d);
        room(m.to_download(), c.disk) && room(m.download, c.copy)
    };
    let both = || models.iter().zip(trains).rev();
    let best = both()
        .filter(|(m, _)| on_disk(m))
        .find_map(|(m, t)| Some((m, t.as_ref()?)));
    let mut s = match best {
        Some((m, _)) => format!(
            "The biggest AI that it can teach{} is {} with {} parameters.\n\n",
            if c.beside.is_some() {
                " on the card"
            } else {
                ""
            },
            m.id,
            m.size.replace('B', " billion")
        ),
        None => "None of these fits. Free some memory and disk and run it again, or train a tiny \
                 model from nothing: frugl new FILE --job tiny -o my-ai\n\n"
            .to_string(),
    };
    // Next to a card a job takes memory in two places.
    let places = |card: u64, all: u64| {
        let card = format!("from {}", fmt_bytes(card + frugl_train::CUDA_RESERVED));
        format!("{card:<16}  up to {:<9}", fmt_bytes(all + OWN))
    };
    let mut row = |mark: &str, cells: [&str; 6]| {
        let [id, size, weights, memory, download, text] = cells;
        let line = format!(
            "{mark:1} {id:<35}  {size:>5}  {weights:<9}  {memory:<9}  {download:<9}  {text}"
        );
        s += line.trim_end();
        s.push('\n');
    };
    let heads = [
        "--model",
        "size",
        "--weights",
        if c.beside.is_some() {
            "on the card       in the computer"
        } else {
            "memory"
        },
        "download",
        "longest text",
    ];
    row("", heads);
    for (m, t) in both() {
        let mark = if best.is_some_and(|b| b.0.id == m.id) {
            "*"
        } else {
            ""
        };
        let download = match m.to_download() {
            0 => "is here".into(),
            n => hub::megabytes(n),
        };
        match t {
            Some(t) => {
                let mut text = format!("{} tokens", t.longest);
                if t.waits {
                    text += " or more, part of the model waits in the computer";
                }
                if !on_disk(m) {
                    text = "fits, but the disk has too little room for the model".into();
                    if t.weights.dtype().is_quantized() {
                        let round = format!("{} --weights {}", m.id, t.weights.dtype());
                        text += &format!(". --model \"$(frugl download {round})\" needs less");
                    }
                }
                let weights = t.weights.dtype().name();
                let memory = match c.beside {
                    Some(_) => places(t.bytes, t.all),
                    None => fmt_bytes(t.bytes + OWN),
                };
                row(mark, [m.id, m.size, weights, &memory, &download, &text]);
            }
            None => {
                let least = m.least[WEIGHTS.len() - 1][0];
                let over = |least: u64, room| fmt_bytes(least.saturating_sub(room));
                let (memory, more) = match c.beside {
                    Some(b) if least > b => (
                        places(m.card, least),
                        format!("{} too much in the computer", over(least, b)),
                    ),
                    Some(_) => (
                        places(m.card, least),
                        format!("{} too much on the card", over(m.card, c.room)),
                    ),
                    None => (
                        fmt_bytes(least + OWN),
                        format!("{} too much", over(least, c.room)),
                    ),
                };
                let text = format!("does not fit, {more}");
                row(mark, [m.id, m.size, "", &memory, &download, &text]);
            }
        }
    }
    let Some((m, t)) = best else {
        return s;
    };
    let (cuda, budget) = match c.beside {
        Some(_) => (" --backend cuda", "--budget is for the card.".into()),
        None => {
            let own = OWN >> 20;
            let why = "--budget is for the job alone and `memory` adds";
            ("", format!("{why} {own} MiB for frugl itself."))
        }
    };
    // The curl of the older PowerShell is another program.
    let curl = if cfg!(windows) { "curl.exe" } else { "curl" };
    let downloads = |m: &Listed| match m.to_download() {
        0 => String::new(),
        n => format!(" It downloads {}.", hub::megabytes(n)),
    };
    let first = &models[0];
    s += &format!(
        "\nStart with a small one. It shows in minutes what your examples teach.{} Put your own \
         table in place of reviews.csv, which has 60 reviews to sort:\n  \
         {curl} -fLO {REVIEWS}\n  \
         frugl new reviews.csv --job labels -o my-ai\n  \
         frugl train my-ai{cuda}\n  \
         frugl score my-ai{cuda}\n",
        downloads(first),
    );
    if m.id == first.id {
        return s;
    }
    s + &format!(
        "\nThen teach the same to the biggest one.{} `memory` says that it fits and not how long \
         it takes. `frugl train` says that after its first steps:\n  \
         frugl new reviews.csv --job labels --model {} --weights {} --budget {} -o my-big-ai\n  \
         frugl train my-big-ai{cuda}\n\
         {budget} `frugl new` trains on the length that your texts need, up to {CONTEXT} tokens \
         without --context.\n\
         For another model change --model and --weights to those of its row.\n",
        downloads(m),
        m.id,
        t.weights.dtype(),
        crate::job::size(c.room),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn computer(gib: f64) -> Computer {
        Computer {
            room: part((gib * (1u64 << 30) as f64) as u64),
            beside: None,
            disk: None,
            copy: None,
        }
    }

    /// Every model of the list has a day and a program, the largest is last and
    /// fewer bits or a shorter text never take more. `scripts/fit-models.py
    /// --check` compares the rest with Hugging Face and with the planner.
    #[test]
    fn the_list_is_whole() {
        let models = listed(MODELS).expect("models.txt has a line that frugl cannot read");
        let size = |m: &Listed| m.size.strip_suffix('B').unwrap().parse::<f64>().unwrap();
        assert!(models.windows(2).all(|m| size(&m[0]) < size(&m[1])));
        for m in &models {
            assert!(hub::is_id(m.id), "{}", m.id);
            let day: Vec<_> = m.released.split('-').map(|n| n.parse::<u32>()).collect();
            let [Ok(2024..), Ok(1..=12), Ok(1..=31)] = day[..] else {
                panic!("{}: {} is no day", m.id, m.released);
            };
            for (i, row) in m.least.iter().enumerate() {
                assert!(row.is_sorted(), "{}", m.id);
                assert!(i == 0 || row[0] < m.least[i - 1][0], "{}", m.id);
            }
            let planner = Planner {
                name: m.id.into(),
                file: PathBuf::from("config.json"),
                config: m.config.into(),
            };
            let lora = Some(planner.lora());
            planner.program(1, CONTEXT, lora, Tune::Chat).unwrap();
        }
    }

    /// The planner still makes the smallest plans that the list says, for the
    /// first models, as those of the others take minutes.
    #[test]
    fn the_smallest_plans_of_the_list_hold() {
        let why = "run `python3 scripts/fit-models.py`";
        for m in listed(MODELS).unwrap().iter().take(2) {
            let q4 = m.least[WEIGHTS.len() - 1];
            let fits = |room, context| m.run(room, Weights::Q4, context).unwrap().is_some();
            for (context, least) in CONTEXTS.into_iter().zip(q4) {
                assert!(fits(least, context), "{} {context}: {why}", m.id);
            }
            assert!(!fits(q4[0] / 100 * 98, CONTEXT), "{}: {why}", m.id);
        }
    }

    /// What it recommends fits as it says, the next one on the list does not and
    /// the shorter texts that `frugl new` puts together in a batch fit too.
    #[test]
    fn it_names_the_largest_that_fits() {
        let models = listed(MODELS).unwrap();
        let c = computer(2.0);
        let trains = teach(&models, &c, 2).unwrap();
        let best = trains.iter().rposition(Option::is_some).unwrap();
        let (m, t) = (&models[best], trains[best].as_ref().unwrap());
        assert!(t.bytes <= c.room);
        assert!(models[best + 1].least[WEIGHTS.len() - 1][0] > c.room);
        let said = table(&models, &trains, &c);
        assert!(said.contains(&format!("* {}", m.id)), "{said}");
        let start = format!(
            "--model {} --weights {} --budget {}MiB -o my-big-ai\n  frugl train my-big-ai\n",
            m.id,
            t.weights.dtype(),
            c.room >> 20
        );
        assert!(said.contains(&start), "{said}");
        // The small one goes first.
        let small = said.find("--job labels -o my-ai\n").unwrap();
        assert!(small < said.find(&start).unwrap(), "{said}");
        for context in [128, 256, 512] {
            let planner = Planner {
                name: m.id.into(),
                file: PathBuf::from("config.json"),
                config: m.config.into(),
            };
            let batch = crate::tune::batch(context);
            let program = planner.program(batch, context, Some(planner.lora()), Tune::Chat);
            let t = Trainer::for_plan(&program.unwrap(), t.weights).unwrap();
            let fit = t.plan_for(&t.step, Some(c.room), Device::Cpu.step_target(false));
            assert!(fit.is_ok(), "{context}");
        }
        // Without room on the disk a smaller one starts, or none.
        let full = Computer { copy: Some(0), ..c };
        let said = table(&models, &trains, &full);
        assert!(said.starts_with("None of these fits."), "{said}");
        assert!(said.contains("the disk has too little room"), "{said}");
    }
}
