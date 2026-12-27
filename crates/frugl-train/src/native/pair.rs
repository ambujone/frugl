//! One run on two computers.
//!
//! The batches of an optimizer step make two parts. Each part is summed on its
//! own, the sums of the gradients are rounded to bf16 and the second part is
//! added to the first. So the result depends on where the step is cut and not
//! on who computes a part. Each computer computes one, sends it to the other
//! and makes the same update. If the other one leaves, this one computes both,
//! with the same bits.

use super::*;

/// The way to the other computer. Its messages come whole and in order, and
/// nobody else can read or change them.
pub trait Link: Send + Sync {
    /// Sends a message while the caller goes on. If that fails,
    /// [`Link::recv`] says so.
    fn send(&self, message: Vec<u8>);
    /// The next message, of at most `most` bytes. An error says why the other
    /// computer is gone.
    fn recv(&self, most: usize) -> Result<Vec<u8>, String>;
    /// Ends the link after what was sent, so that the other computer does not
    /// wait for more.
    fn close(&self);
}

/// The other computer of a run.
#[derive(Clone)]
pub struct Pair {
    pub link: Arc<dyn Link>,
    /// Whether this computer computes the first part of each step. The other
    /// one computes the second.
    pub first: bool,
    /// What both computers have to agree on, as a name and its value. The run
    /// adds the data, the weights and the steps.
    pub same: Vec<(String, String)>,
    /// What changes only how results are rounded.
    pub rounding: String,
    /// The batches of each part, once both agree on them.
    pub split: Arc<OnceLock<[usize; 2]>>,
}

impl std::fmt::Debug for Pair {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        f.write_str("Pair")
    }
}

/// The name of the version of frugl in [`Pair::same`].
pub const VERSION: &str = "the version of frugl";

/// The most bytes of the first message.
const HELLO: usize = 64 << 10;

/// The most microseconds that a batch counts for, 12 days.
const SLOWEST: u64 = 1 << 40;

/// Adds `w` to the digest `h`.
fn mix(h: u64, w: u64) -> u64 {
    (h ^ w).wrapping_mul(0x9E37_79B9_7F4A_7C15).rotate_left(29)
}

/// A number that tells two contents apart. It is no protection against
/// somebody who wants two contents with the same one.
fn digest(bytes: &[u8]) -> u64 {
    let (words, rest) = bytes.as_chunks::<8>();
    let h = (words.iter()).fold(bytes.len() as u64, |h, w| mix(h, u64::from_le_bytes(*w)));
    rest.iter().fold(h, |h, b| mix(h, (*b).into()))
}

/// The digest of tensors, on all cores.
fn digest_all(tensors: &[&[u8]]) -> u64 {
    let pieces: Vec<&[u8]> = tensors.iter().flat_map(|t| t.chunks(1 << 24)).collect();
    let mut each = vec![0; pieces.len()];
    in_parallel(each.iter_mut().zip(pieces), |(d, p)| *d = digest(p));
    let bytes: Vec<u8> = each.into_iter().flat_map(u64::to_le_bytes).collect();
    digest(&bytes)
}

/// What a part of a step gives: the loss of each batch and the sums, the
/// gradients in bf16. A sum of one value, such as the count that the loss
/// divides by, stays in f32.
struct Part {
    losses: Vec<f64>,
    sums: Vec<u8>,
}

/// The bytes of a sum of `n` values in a [`Part`].
fn sum_bytes(n: usize) -> usize {
    if n == 1 { 4 } else { 2 * n }
}

impl Part {
    /// The message with this part of step `k`, computed with params of digest
    /// `params`.
    fn message(&self, k: u64, params: u64) -> Vec<u8> {
        let head = [k, params].into_iter();
        let head = head.chain(self.losses.iter().map(|l| l.to_bits()));
        let mut out: Vec<u8> = head.flat_map(u64::to_le_bytes).collect();
        out.extend(&self.sums);
        out
    }

    /// The step, the digest and the part with `batches` losses of a message.
    fn read(message: &[u8], batches: usize) -> Option<(u64, u64, Part)> {
        let (head, sums) = message.split_at_checked(8 * (2 + batches))?;
        let mut head = head
            .as_chunks::<8>()
            .0
            .iter()
            .map(|b| u64::from_le_bytes(*b));
        let (k, params) = (head.next()?, head.next()?);
        let losses = head.map(f64::from_bits).collect();
        let sums = sums.to_vec();
        Some((k, params, Part { losses, sums }))
    }
}

/// How a run cuts its steps in two parts.
pub(super) struct Parts {
    /// The batches of each part.
    pub(super) split: [usize; 2],
    pair: Option<Pair>,
    /// Whether one computer alone rounds as both do together.
    alike: bool,
    /// The last step of the run.
    last: u64,
}

/// The cut of `n` batches that ends first if a batch takes `times` on each
/// computer. Both get at least one.
fn cut_by_speed(n: usize, times: [u64; 2]) -> [usize; 2] {
    let ends = |a: usize| (a as u64 * times[0]).max((n - a) as u64 * times[1]);
    let a = (1..n).min_by_key(|&a| (ends(a), a.abs_diff(n - a)));
    let a = a.expect("a step has two batches");
    [a, n - a]
}

/// The error if the other computer left with `e` before the first step.
fn too_soon(e: String) -> String {
    format!("the other computer left before the first step: {e}")
}

/// The error of the computer that joined if the two hold different models.
const PARTED: &str = "the two computers round the update differently, so they no longer hold the \
                      same model. The other one goes on alone";

/// `[2, 2]` as `2,2`, as `--parts` reads it.
fn written([a, b]: [usize; 2]) -> String {
    format!("{a},{b}")
}

impl Trainer {
    /// Fails unless a step can be cut in two parts.
    pub(super) fn check_parts(&self, split: Option<[usize; 2]>) -> Result<(), String> {
        let n = self.accumulate;
        if self.grpo.is_some() {
            return Err(
                "a step with a `reward` clause draws its own batches and trains on one computer"
                    .into(),
            );
        }
        match split {
            _ if self.devices > 1 || self.split.is_some() || n < 2 => {
                Err("internal error: this step has no two parts".into())
            }
            Some([a, b]) if a == 0 || b == 0 || a.checked_add(b) != Some(n) => Err(format!(
                "--parts {}: a step has {n} batches, so write two numbers from 1 that add up to \
                 {n}, such as --parts {}",
                written([a, b]),
                written([n - n / 2, n / 2])
            )),
            _ => Ok(()),
        }
    }

    /// A digest of each source of data, by its name.
    fn data_digests(&self) -> impl Iterator<Item = (String, String)> {
        self.sources.iter().map(|(name, s)| {
            (
                format!("the data `{name}`"),
                format!("{:016x}", data_digest(s)),
            )
        })
    }
}

/// The digest of what training reads of `s`.
fn data_digest(s: &crate::Source) -> u64 {
    match s {
        crate::Source::Tokens(all) => {
            (0..all.len()).fold(all.len() as u64, |h, i| mix(h, all.get(i).into()))
        }
        crate::Source::Lines(all) | crate::Source::Chats(crate::Chats { rows: all, .. }) => {
            all.rows.iter().fold(all.pad.into(), |h, (ids, learned)| {
                let h = mix(h, ids.len() as u64);
                (ids.iter().zip(learned))
                    .fold(h, |h, (&t, &l)| mix(h, u64::from(t) << 1 | l as u64))
            })
        }
        crate::Source::Columns(all) => (0..all.len()).fold(all.len() as u64, |h, r| {
            let values = all.batch(&[r]);
            (values.iter().flat_map(Values::to_f64)).fold(h, |h, x| mix(h, x.to_bits()))
        }),
        // `check_parts` refuses GRPO.
        crate::Source::Prompts(_) => 0,
    }
}

impl Native<'_> {
    /// Cuts the steps of the run `o` after step `done` in two parts, with the
    /// other computer if there is one. Fails if that one trains something
    /// else.
    pub(super) fn cut_in_parts(&mut self, o: &RunOptions, done: u64) -> Result<(), String> {
        let n = self.t.accumulate;
        self.t.check_parts(o.parts)?;
        let half = [n - n / 2, n / 2];
        let last = done + o.steps;
        let Some(pair) = &o.pair else {
            let split = o.parts.unwrap_or(half);
            self.parts = Some(Parts {
                split,
                pair: None,
                alike: true,
                last,
            });
            return Ok(());
        };
        let (asked, alike) = self.agree(pair, o, done)?;
        let split = match asked {
            Some(split) => split,
            None => {
                let own = self.time_of_batch(o.seed, done)?;
                pair.link.send(own.to_le_bytes().to_vec());
                let other = pair.link.recv(8).map_err(too_soon)?;
                let other = other
                    .try_into()
                    .map_err(|_| "the other computer sent no time")?;
                let other = u64::from_le_bytes(other).clamp(1, SLOWEST);
                cut_by_speed(
                    n,
                    if pair.first {
                        [own, other]
                    } else {
                        [other, own]
                    },
                )
            }
        };
        self.t.check_parts(Some(split))?;
        let _ = pair.split.set(split);
        let mine = split[usize::from(!pair.first)];
        let _ = crate::tell(&format!(
            "this computer takes {mine} of the {n} batches of each step and the other one {}{}",
            n - mine,
            match alike {
                true => format!(
                    ". One computer gives the same model with --parts {}",
                    written(split)
                ),
                false => String::new(),
            }
        ));
        self.parts = Some(Parts {
            split,
            pair: Some(pair.clone()),
            alike,
            last,
        });
        Ok(())
    }

    /// Compares what both computers train and gives the parts that the first
    /// one was asked for, and whether both round alike.
    fn agree(
        &self,
        pair: &Pair,
        o: &RunOptions,
        done: u64,
    ) -> Result<(Option<[usize; 2]>, bool), String> {
        let count = self.c.step.persistent.len();
        let all: Vec<&[u8]> = (0..count).map(|i| self.step.bytes(i)).collect();
        let mut same = pair.same.clone();
        same.extend(self.t.data_digests());
        let weights = format!("{:016x}", digest_all(&all));
        let steps = format!("{} after step {done}", o.steps);
        // The weights last, as another step or seed changes them too.
        same.extend([
            ("--steps or the step of --load".to_string(), steps),
            ("--seed".to_string(), o.seed.to_string()),
            ("the weights that it starts from".to_string(), weights),
        ]);
        let parts = o.parts.map_or(String::new(), written);
        let last = [pair.rounding.clone(), parts];
        // One line for each value and the names only for the error.
        let line = |s: &str| s.replace('\n', " ") + "\n";
        let mine: String = (same.iter().map(|s| line(&s.1)))
            .chain(last.iter().map(|s| line(s)))
            .collect();
        pair.link.send(mine.clone().into_bytes());
        let other = pair.link.recv(HELLO).map_err(too_soon)?;
        let other = String::from_utf8(other).map_err(|_| "the other computer sent no text")?;
        let theirs: Vec<&str> = other.lines().collect();
        let mine: Vec<&str> = mine.lines().collect();
        let differs = |i: usize| theirs.get(i) != mine.get(i);
        if let Some(i) = (0..same.len()).find(|&i| differs(i)) {
            let what = &same[i].0;
            // The other values are digests, which say nothing to a reader.
            let values = match (mine.get(i), theirs.get(i)) {
                (Some(a), Some(b)) if what == VERSION || what.starts_with("--") => {
                    format!(": {b} and not {a}")
                }
                _ => String::new(),
            };
            let fix = match what == VERSION {
                true => "Install the same version on both",
                false => {
                    "Copy the files of this run to both computers and give both the same options"
                }
            };
            return Err(format!(
                "the other computer has another value of {what}{values}. {fix}"
            ));
        }
        if theirs.len() != mine.len() {
            return Err("the other computer runs another program with other files".into());
        }
        let alike = !differs(same.len());
        if !alike {
            let _ = crate::tell(&format!(
                "note: this computer has {} and the other one {}. They round differently, so one \
                 computer alone would end with slightly other numbers",
                mine[same.len()],
                theirs[same.len()]
            ));
        }
        let asked = if pair.first { &mine } else { &theirs }[same.len() + 1];
        match asked {
            "" => Ok((None, alike)),
            s => {
                let s = s.split_once(',');
                let s = s.and_then(|(a, b)| Some([a.parse().ok()?, b.parse().ok()?]));
                Ok((Some(s.ok_or("the other computer sent no --parts")?), alike))
            }
        }
    }

    /// The microseconds that the first batch takes. It runs twice, as the first
    /// run touches the memory for the first time. That changes no param.
    fn time_of_batch(&mut self, seed: u64, done: u64) -> Result<u64, String> {
        let batch = self.t.next_batch(&mut self.t.batches(seed, done));
        let mut took = 0;
        for _ in 0..2 {
            let start = Instant::now();
            self.step(done + 1, 1, 1.0, &batch)?;
            took = start.elapsed().as_micros() as u64;
        }
        Ok(took.clamp(1, SLOWEST))
    }

    /// Runs `batches` as those after the first `before` of step `k`.
    fn run_part(
        &mut self,
        k: u64,
        before: usize,
        batches: &[Inputs],
    ) -> Result<Part, (usize, String)> {
        let mut losses = Vec::new();
        for (i, b) in batches.iter().enumerate() {
            // The first batch starts the sums again.
            let (j, micro) = (before + i + 1, if i == 0 { 1.0 } else { 2.0 });
            losses.push(self.step(k, j, micro, b).map_err(|e| (j, e))?);
        }
        let mut out = Vec::new();
        for sum in self.step.read(&self.c.sums) {
            match sum {
                [x] => out.extend(x.to_le_bytes()),
                _ => out.extend(sum.iter().flat_map(|&x| to_bf16(x).to_le_bytes())),
            }
        }
        Ok(Part { losses, sums: out })
    }

    /// Runs the batches of step `k` in two parts and makes the update.
    pub(super) fn step_parts(
        &mut self,
        k: u64,
        batches: &[Inputs],
    ) -> Result<f64, (usize, String)> {
        let start = Instant::now();
        let parts = self.parts.as_mut().expect("the step has parts");
        let (split, pair, last) = (parts.split, parts.pair.take(), k == parts.last);
        let (first, second) = batches.split_at(split[0]);
        let mut parts = [None, None];
        let mut paired = None;
        if let Some(pair) = pair {
            let me = usize::from(!pair.first);
            let (before, mine) = [(0, first), (split[0], second)][me];
            let mine = self.run_part(k, before, mine)?;
            let ran = start.elapsed();
            let params = self.params_digest();
            let message = mine.message(k, params);
            let most = 8 * (2 + batches.len()) + mine.sums.len();
            pair.link.send(message);
            let got = pair.link.recv(most).and_then(|m| {
                let part = Part::read(&m, split[1 - me]);
                let part = part.filter(|p| p.0 == k && p.2.sums.len() == mine.sums.len());
                let (_, theirs, part) = part.ok_or("it sent another step")?;
                Ok((theirs, part))
            });
            parts[me] = Some(mine);
            match got {
                Ok((theirs, part)) if theirs == params => {
                    parts[1 - me] = Some(part);
                    paired = Some((ran, start.elapsed() - ran, split[me]));
                    self.parts.as_mut().expect("the step has parts").pair = Some(pair);
                }
                // Their updates rounded differently. The first one goes on.
                Ok(_) if !pair.first => return Err((0, PARTED.into())),
                Ok(_) => {
                    pair.link.close();
                    let _ = crate::tell(&format!(
                        "note: the two computers round the update differently, so this one goes \
                         on alone from step {k}"
                    ));
                }
                Err(e) => {
                    pair.link.close();
                    let same = match self.parts.as_ref().is_some_and(|p| p.alike) {
                        true => ", with the same result",
                        false => "",
                    };
                    let _ = crate::tell(&format!(
                        "note: the other computer left: {e}. This one goes on alone from step \
                         {k}{same}"
                    ));
                }
            }
        }
        for (i, (before, batches)) in [(0, first), (split[0], second)].into_iter().enumerate() {
            if parts[i].is_none() {
                parts[i] = Some(self.run_part(k, before, batches)?);
            }
        }
        let [a, b] = parts.map(|p| p.expect("both parts ran"));
        let at = &self.c.sums;
        let mut from = 0;
        for &p in at {
            let sum = floats(self.step.persistent(p));
            let bytes = from..from + sum_bytes(sum.len());
            from = bytes.end;
            let (a, b) = (&a.sums[bytes.clone()], &b.sums[bytes]);
            if let [x] = sum {
                let f = |b: &[u8]| f32::from_le_bytes(b.try_into().expect("four bytes"));
                *x = f(a) + f(b);
                continue;
            }
            let f = |b: &[u8; 2]| bf16_to_f32(u16::from_le_bytes(*b));
            let pairs = a.as_chunks::<2>().0.iter().zip(b.as_chunks::<2>().0);
            (sum.iter_mut().zip(pairs)).for_each(|(s, (a, b))| *s = f(a) + f(b));
        }
        let update = self.update.as_mut();
        let update = update.ok_or((0, "internal error: no update".to_string()))?;
        update.set(&self.t.t, k as f32);
        update.set(MICRO, batches.len() as f32);
        let loss = update.run(&[]).map_err(|e| (0, e))?;
        self.rounds += 1;
        if last {
            self.compare_the_end().map_err(|e| (0, e))?;
        }
        // The first steps make things ready.
        if let (Some((ran, waited, mine)), 3) = (paired, self.rounds) {
            let s = |d: Duration| d.as_secs_f64();
            let _ = crate::tell(&format!(
                "a step took {:.2} s: {:.2} for the batches of this computer and {:.2} until the \
                 gradients of the other one were here. One computer takes about {:.2} s",
                s(start.elapsed()),
                s(ran),
                s(waited),
                s(ran) / mine as f64 * batches.len() as f64
            ));
        }
        Ok(match self.t.sums_losses() {
            true => loss,
            false => {
                let losses: Vec<f64> = a.losses.into_iter().chain(b.losses).collect();
                self.t.mean_loss(&losses)
            }
        })
    }

    /// Ends the link of a run that ended before its last step. Its save can
    /// take long or wait for room on the disk, and the other computer goes on
    /// meanwhile.
    pub(super) fn leave(&mut self) {
        let pair = self.parts.as_mut().and_then(|p| p.pair.take());
        if let Some(pair) = pair {
            pair.link.close();
        }
    }

    /// Compares the params after the last update. One that has left before it
    /// said them has them from its own step.
    fn compare_the_end(&mut self) -> Result<(), String> {
        let parts = self.parts.as_mut().expect("the step has parts");
        let Some(pair) = parts.pair.take() else {
            return Ok(());
        };
        let params = self.params_digest().to_le_bytes();
        pair.link.send(params.to_vec());
        match pair.link.recv(params.len()) {
            Ok(theirs) if theirs != params && !pair.first => Err(PARTED.into()),
            Ok(theirs) if theirs != params => {
                let _ = crate::tell(
                    "note: the two computers round the last update differently, so only this one \
                     has the model",
                );
                Ok(())
            }
            _ => Ok(()),
        }
    }

    /// The digest of the params that train.
    fn params_digest(&self) -> u64 {
        let trains = trained_at(&self.t.step).into_iter();
        let all: Vec<&[u8]> = trains.map(|i| self.step.bytes(i)).collect();
        digest_all(&all)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;
    use std::sync::mpsc::{Receiver, Sender, channel};

    /// A link inside this process that ends after `left` messages.
    struct Channel {
        to: Mutex<Option<Sender<Vec<u8>>>>,
        from: Mutex<Receiver<Vec<u8>>>,
        left: Mutex<usize>,
    }

    impl Link for Channel {
        fn send(&self, message: Vec<u8>) {
            let mut left = self.left.lock().unwrap();
            let mut to = self.to.lock().unwrap();
            match left.checked_sub(1) {
                Some(n) => *left = n,
                None => *to = None,
            }
            if let Some(to) = &*to {
                let _ = to.send(message);
            }
        }

        fn recv(&self, most: usize) -> Result<Vec<u8>, String> {
            let got = self.from.lock().unwrap().recv();
            let got = got.map_err(|_| "the link ended".to_string())?;
            assert!(got.len() <= most, "{} of {most} bytes", got.len());
            Ok(got)
        }

        fn close(&self) {
            *self.to.lock().unwrap() = None;
        }
    }

    /// Two ends of a link. The second one ends after `left` messages.
    fn ends(left: usize) -> [Pair; 2] {
        let ((a, from_a), (b, from_b)) = (channel(), channel());
        let end = |first, to, from, left| Pair {
            link: Arc::new(Channel {
                to: Mutex::new(Some(to)),
                from: Mutex::new(from),
                left: Mutex::new(left),
            }),
            first,
            same: vec![("the program".into(), "a".into())],
            rounding: "test".into(),
            split: Arc::default(),
        };
        [
            end(true, a, from_b, usize::MAX),
            end(false, b, from_a, left),
        ]
    }

    /// The tiny GPT with `n` batches a step, dropout and clipping, on `text`.
    fn tiny(n: usize, text: &str) -> Trainer {
        let src = include_str!("../../../../examples/tiny/tiny.frugl");
        let src = src.replace("  steps ", &format!("  accumulate {n};\n  steps "));
        let from = "var x = m.wte[idx] + m.wpe[0:T];";
        let src = src.replace(from, "var x = dropout(m.wte[idx] + m.wpe[0:T], 0.1);");
        assert!(src.contains("accumulate") && src.contains("dropout("));
        let val = include_str!("../../../../examples/tiny/rhymes_val.txt");
        let mut t =
            Trainer::from_texts(&frugl_front::compile(&src).unwrap(), &[text, val]).unwrap();
        t.two_parts = true;
        t
    }

    const RHYMES: &str = include_str!("../../../../examples/tiny/rhymes.txt");

    fn cc() -> bool {
        let found = Command::new(CC).arg("--version").output().is_ok();
        assert!(found || std::env::var_os("FRUGL_REQUIRE_TOOLS").is_none());
        found
    }

    /// What a computer is asked to run.
    struct Asked {
        steps: u64,
        seed: u64,
        parts: Option<[usize; 2]>,
        pair: Option<Pair>,
    }

    fn options(steps: u64, parts: Option<[usize; 2]>, pair: Option<Pair>) -> Asked {
        Asked {
            steps,
            seed: 1,
            parts,
            pair,
        }
    }

    /// The losses, params and states of a run on `device`.
    type Ran = (Vec<u64>, Vec<Vec<u32>>);

    fn run(t: &Trainer, device: Device, o: Asked) -> Result<Ran, String> {
        let o = RunOptions {
            parts: o.parts,
            pair: o.pair,
            ..RunOptions::new(o.steps, o.seed)
        };
        let opts = COptions {
            portable_gemm: true,
            ..COptions::default()
        };
        let c = t.build_native(&opts, device, || {})?;
        let run = t.run_c(&c, o, |_| {})?;
        Ok((bits(&run.losses), values_of(t, &run.env)))
    }

    fn bits(losses: &[f64]) -> Vec<u64> {
        losses.iter().map(|l| l.to_bits()).collect()
    }

    /// The bits of the params and of the states that are no sums.
    fn values_of(t: &Trainer, env: &Env<f32>) -> Vec<Vec<u32>> {
        let kept = env.states.iter().zip(&t.step.states);
        let kept = kept
            .filter(|(_, s)| !frugl_autodiff::is_sum(s))
            .map(|(v, _)| v);
        (env.params.iter().flatten().chain(kept))
            .map(|v| v.data.iter().map(|x| x.to_bits()).collect())
            .collect()
    }

    /// Both ends of a run on two computers.
    fn both(t: [&Trainer; 2], device: Device, o: [Asked; 2]) -> [Result<Ran, String>; 2] {
        let [a, b] = o;
        std::thread::scope(|s| {
            let b = s.spawn(move || run(t[1], device, b));
            let a = run(t[0], device, a);
            [a, b.join().unwrap()]
        })
    }

    /// The run in the interpreter, written out: each part summed on its own
    /// and rounded, the second added to the first, then the update.
    fn by_hand(t: &Trainer, steps: u64, split: [usize; 2]) -> Ran {
        let sums = frugl_autodiff::sums_of_batch(&t.step).unwrap();
        let update = frugl_autodiff::update_of_sums(&t.step).unwrap();
        let mut env = Env::<f32>::try_new(&t.step, 1).unwrap();
        t.set_values(&mut env, 1).unwrap();
        let mut batches = t.batches(1, 0);
        let is_sum: Vec<usize> = (0..t.step.states.len())
            .filter(|&i| frugl_autodiff::is_sum(&t.step.states[i]))
            .collect();
        let mut losses = Vec::new();
        for k in 1..=steps {
            let (mut j, mut total, mut each) = (0, Vec::<Vec<f32>>::new(), Vec::new());
            for n in split {
                for i in 0..n {
                    j += 1;
                    let micro = if i == 0 { 1.0 } else { 2.0 };
                    crate::set_scalar(&sums, &mut env, &t.t, k as f64).unwrap();
                    crate::set_scalar(&sums, &mut env, MICRO, micro).unwrap();
                    let seed = Trainer::batch_seed(1, j);
                    crate::set_scalar(&sums, &mut env, dropout::SEED, seed.into()).unwrap();
                    let batch = t.next_batch(&mut batches);
                    t.set_inputs(&sums, &mut env, &batch).unwrap();
                    let out = frugl_interp::eval_graph(&sums, &mut env).unwrap();
                    each.push(f64::from(out[t.loss].data[0]));
                }
                let part = is_sum.iter().map(|&i| {
                    let v = env.states[i].data.iter();
                    v.map(|&x| bf16_to_f32(to_bf16(x))).collect::<Vec<f32>>()
                });
                match total.is_empty() {
                    true => total = part.collect(),
                    false => (total.iter_mut().zip(part))
                        .for_each(|(t, p)| t.iter_mut().zip(p).for_each(|(t, p)| *t += p)),
                }
            }
            for (&i, sum) in is_sum.iter().zip(&total) {
                env.states[i].data.copy_from_slice(sum);
            }
            crate::set_scalar(&update, &mut env, MICRO, j as f64).unwrap();
            frugl_interp::eval_graph(&update, &mut env).unwrap();
            losses.push(t.mean_loss(&each));
        }
        (bits(&losses), values_of(t, &env))
    }

    /// 20 steps on two computers give the bits of one computer that computes
    /// the same parts and adds them in the same order, and those of the
    /// interpreter.
    #[test]
    fn two_computers_train_as_one() {
        if !cc() {
            return;
        }
        for (n, split) in [(2, [1, 1]), (4, [2, 2]), (4, [3, 1])] {
            let t = tiny(n, RHYMES);
            let one = run(&t, Device::Cpu, options(20, Some(split), None)).unwrap();
            let [first, second] = ends(usize::MAX);
            let o = [
                options(20, Some(split), Some(first)),
                options(20, None, Some(second)),
            ];
            for (i, two) in both([&t, &t], Device::Cpu, o).into_iter().enumerate() {
                assert!(two.unwrap() == one, "{split:?}, computer {i}");
            }
            assert!(by_hand(&t, 20, split) == one, "{split:?}, the interpreter");
        }
    }

    /// The path of a GPU, whose sums go through the memory of the host.
    #[test]
    fn two_computers_with_gpus_train_as_one() {
        if !cc() {
            return;
        }
        let t = tiny(4, RHYMES);
        let device = Device::CudaEmulated;
        let one = run(&t, device, options(4, None, None)).unwrap();
        let [first, second] = ends(usize::MAX);
        let o = [
            options(4, Some([2, 2]), Some(first)),
            options(4, None, Some(second)),
        ];
        for two in both([&t, &t], device, o) {
            assert!(two.unwrap() == one);
        }
    }

    /// If one computer leaves in any step, the other one ends with the bits
    /// of the whole run.
    #[test]
    fn a_computer_that_leaves_changes_nothing() {
        if !cc() {
            return;
        }
        let t = tiny(4, RHYMES);
        let one = run(&t, Device::Cpu, options(6, Some([3, 1]), None)).unwrap();
        // The first message says what it trains.
        for left in [1, 2, 4, 6] {
            let [first, second] = ends(left);
            let o = [
                options(6, Some([3, 1]), Some(first)),
                options(6, None, Some(second)),
            ];
            let [a, _] = both([&t, &t], Device::Cpu, o);
            assert!(a.unwrap() == one, "it left after {left} messages");
        }
    }

    /// Another file, seed or number of steps ends both runs before step 1.
    #[test]
    fn computers_with_other_files_train_nothing() {
        if !cc() {
            return;
        }
        let t = tiny(2, RHYMES);
        let mut text = RHYMES.to_string();
        text.push_str(&RHYMES[..1]);
        let other = tiny(2, &text);
        let seed = |mut o: Asked| {
            o.seed = 2;
            o
        };
        let cases = [
            (&other, options(3, None, None), "the data `"),
            (&t, seed(options(3, None, None)), "of --seed: "),
            (
                &t,
                options(4, None, None),
                "--steps or the step of --load: ",
            ),
        ];
        for (other, o, want) in cases {
            let [first, second] = ends(usize::MAX);
            let o = Asked {
                pair: Some(second),
                ..o
            };
            for e in both([&t, other], Device::Cpu, [options(3, None, Some(first)), o]) {
                let e = e.unwrap_err();
                assert!(e.contains(want) && e.contains("Copy the files"), "{e}");
            }
        }
    }

    /// Two versions of frugl say which ones they are and what to do.
    #[test]
    fn another_version_says_what_to_install() {
        if !cc() {
            return;
        }
        let t = tiny(2, RHYMES);
        let [first, second] = ends(usize::MAX);
        let of = |mut pair: Pair, version: &str| {
            pair.same = vec![(VERSION.into(), version.into())];
            options(3, None, Some(pair))
        };
        let o = [of(first, "0.5.13"), of(second, "0.5.14")];
        let [a, b] = both([&t, &t], Device::Cpu, o).map(Result::unwrap_err);
        assert!(
            a.contains("the version of frugl: 0.5.14 and not 0.5.13. Install the same"),
            "{a}"
        );
        assert!(
            b.contains("the version of frugl: 0.5.13 and not 0.5.14. Install the same"),
            "{b}"
        );
    }

    /// A computer that is told to stop leaves at once. The other one does not
    /// wait until it has saved, which a full disk can hold up for ever.
    #[test]
    fn a_computer_that_stops_does_not_hold_the_other() {
        if !cc() {
            return;
        }
        let t = tiny(2, RHYMES);
        let one = run(&t, Device::Cpu, options(6, None, None)).unwrap();
        let [first, second] = ends(usize::MAX);
        let opts = COptions {
            portable_gemm: true,
            ..COptions::default()
        };
        let c = t.build_native(&opts, Device::Cpu, || {}).unwrap();
        let (done, ended) = channel();
        std::thread::scope(|s| {
            let t = &t;
            s.spawn(move || {
                let o = options(6, None, Some(second));
                let _ = done.send(run(t, Device::Cpu, o));
            });
            let stop = std::sync::atomic::AtomicBool::new(true);
            let o = RunOptions {
                parts: Some([1, 1]),
                pair: Some(first),
                stop: Some(&stop),
                ..RunOptions::new(6, 1)
            };
            // It stops after a step and holds its run, as while it saves.
            let held = t.train_c(&c, o, |_| {}).unwrap();
            assert_eq!(held.losses.len(), 1);
            let other = ended.recv_timeout(Duration::from_secs(8));
            drop(held);
            let other = other.expect("the other computer waits for the one that stopped");
            assert!(other.unwrap() == one);
        });
    }

    /// The slower computer gets fewer batches and never none.
    #[test]
    fn speed_cuts_a_step() {
        assert_eq!(cut_by_speed(4, [10, 10]), [2, 2]);
        assert_eq!(cut_by_speed(4, [10, 12]), [2, 2]);
        assert_eq!(cut_by_speed(4, [10, 30]), [3, 1]);
        assert_eq!(cut_by_speed(8, [90, 30]), [2, 6]);
        assert_eq!(cut_by_speed(3, [1, 1 << 40]), [2, 1]);
        assert_eq!(cut_by_speed(2, [1, 1 << 40]), [1, 1]);
    }

    #[test]
    fn wrong_parts_say_what_to_write() {
        let t = tiny(4, RHYMES);
        for parts in [[4, 0], [1, 2], [usize::MAX, 5]] {
            let e = t.check_parts(Some(parts)).unwrap_err();
            assert!(e.contains("add up to 4, such as --parts 2,2"), "{e}");
        }
    }
}
