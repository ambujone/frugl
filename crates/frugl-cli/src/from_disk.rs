//! What `frugl train` says and checks before a run whose frozen weights lie on
//! the disk: how long a step takes and whether the disk has the room. It says
//! so before a file of the model downloads.

use crate::{interrupt, serve};
use frugl_plan::Fit;
use frugl_train::{OnTheDisk, Params, Sampler, Trainer, Weights};
use std::hint::black_box;
use std::io::Write;
use std::path::Path;
use std::time::{Duration, Instant};

/// The sizes that `--host-memory` may have on a computer with `memory` bytes if
/// nobody gives one, the best first. The system and a browser take the rest.
pub fn rooms(memory: u64) -> [u64; 2] {
    [memory / 8 * 5, memory / 4 * 3].map(|b| b >> 20 << 20)
}

/// How long a step of `fit` takes on this computer, whose cache folder is `dir`.
/// `None` if it reads nothing from the disk or if the folder cannot be written.
pub fn step_time(fit: &Fit, dir: &Path) -> Option<Duration> {
    let read = fit.hosted.as_ref().filter(|h| h.disk > 0)?.read;
    let reads = read as f64 / disk_speed(dir).ok()?;
    Some(Duration::from_secs_f64(
        reads + fit.flops as f64 / (OF_LOOP * loop_speed()),
    ))
}

/// The memory that the models of `t` may take that write text with the params
/// of the file `load` stored as `weights`, if they need more than 7/8 of this
/// computer's and that file has the experts to leave them on the disk. A model
/// that fits runs faster with all of them in memory.
pub fn memory(t: &Trainer, weights: Weights, load: &Path) -> Result<Option<u64>, String> {
    let Some(all) = serve::memory_bytes() else {
        return Ok(None);
    };
    let most = all / 8 * 7;
    let params = t.step.params.iter().map(|p| 4 * p.ty.elems() as u64);
    if params.sum::<u64>() <= most {
        return Ok(None);
    }
    let plan = t.sampling_plan(weights)?;
    let Some(few) = plan.with_experts(0)?.filter(|_| plan.chat_bytes() > most) else {
        return Ok(None);
    };
    let held = t.open_from(load)?.hold_experts(&few);
    Ok(held.then_some(rooms(all)[1]))
}

/// Says that the experts of `sampler`, a model of `t` that writes `rows` texts
/// at once with `params`, stay on the disk and how fast it writes.
pub fn say(t: &Trainer, sampler: &Sampler, params: &Params, rows: usize) {
    let Some(e) = sampler.on_the_disk() else {
        return;
    };
    let speed = t.kv.as_ref().ok().zip(params.disk_speed());
    let speed = speed.map_or(String::new(), |(kv, disk)| {
        let reads = missed(&e, rows) * e.bytes as f64 / disk;
        let flops = rows as f64 * frugl_plan::flops(&kv.step) as f64;
        // A token reads its weights from memory for one product, where the loop
        // has its own at hand. Qwen3.5-35B-A3B ran a sixth of the operations of
        // the loop in a chat and a quarter in 16 rows, on a Xeon of 4 cores.
        let of_loop = if rows == 1 { 0.15 } else { 0.25 };
        let time = reads + flops / (of_loop * loop_speed());
        format!(
            ". It writes about {} tokens a second",
            about(rows as f64 / time)
        )
    });
    interrupt::tell(&format!(
        "the model does not fit in the memory that frugl takes, so its experts stay on the disk and \
         {} of {} at a time in memory{speed}",
        e.held, e.of
    ));
}

/// About how many of the experts that a step of `rows` rows picks are not in
/// memory. The share of the picks of Qwen3.5-35B-A3B that was not there in a
/// chat fell from 61% to 45%, 25%, 16% and 8% as the memory held 5%, 10%, 21%,
/// 40% and 59% of the experts. Rows picked more of the same ones: 16 of them
/// 1,900 a step and not 5,120.
fn missed(e: &OnTheDisk, rows: usize) -> f64 {
    let rows = rows as f64;
    let held = e.held as f64 / e.of as f64 * rows.powf(-0.3);
    e.picks as f64 * rows.powf(-0.4) * (1.0 - held) / (1.0 + 9.0 * held)
}

/// `n` tokens a second, for a person.
fn about(n: f64) -> String {
    match n {
        n if n < 1.0 => format!("{n:.1}"),
        n => format!("{n:.0}"),
    }
}

/// The floating-point operations of a step that run in the time of one of
/// [`loop_speed`]. Steps of Qwen3.5-35B-A3B on 4,096 tokens ran 0.25 TFLOP a
/// second without AMX on a Xeon of 4 cores, where the loop runs 0.15. This is a
/// little less, as other processors have narrower vectors.
const OF_LOOP: f64 = 1.5;

/// Fails if `dir` has no room for `needs` bytes. The weights that a stopped run
/// left there are no second time on the disk.
pub fn check_room(dir: &Path, needs: u64) -> Result<(), String> {
    // The folder may not be there yet.
    let there = dir.ancestors().find(|d| d.is_dir());
    let free = there.and_then(frugl_train::free_bytes);
    match free.map(|free| free + frugl_train::kept_bytes(dir)) {
        Some(free) if free < needs => Err(format!(
            "the run needs {} of the disk and {} has {} free. Make room, set XDG_CACHE_HOME to a \
             folder on another disk or with --backend c write --disk SIZE, such as --disk {}GiB, \
             which keeps the rest of the weights in memory",
            crate::hub::megabytes(needs),
            dir.display(),
            crate::hub::megabytes(free),
            // The saves and a piece of a file of the model take room too.
            (free.saturating_sub(2 << 30) >> 30).max(1)
        )),
        _ => Ok(()),
    }
}

/// Bytes a second that the disk of `dir` takes, which is less than it gives.
fn disk_speed(dir: &Path) -> std::io::Result<f64> {
    let path = dir.join(format!("speed-{}", std::process::id()));
    std::fs::create_dir_all(dir)?;
    let mut file = frugl_train::create(&path)?;
    std::fs::remove_file(&path)?;
    let part: Vec<u8> = (0..1u32 << 20)
        .map(|i| (i.wrapping_mul(2_654_435_761) >> 24) as u8)
        .collect();
    let start = Instant::now();
    let mut bytes = 0;
    while bytes < 256 << 20 && start.elapsed() < Duration::from_secs(2) {
        file.write_all(&part)?;
        bytes += part.len();
    }
    file.sync_all()?;
    Ok(bytes as f64 / start.elapsed().as_secs_f64())
}

/// Floating-point operations a second of a product of small matrices on all
/// cores.
fn loop_speed() -> f64 {
    let cores = std::thread::available_parallelism().map_or(1, |n| n.get());
    let one = || {
        let [a, b, mut c] = [0.5, 0.5, 0.0].map(|x| vec![[x; N]; N]);
        let (start, mut runs) = (Instant::now(), 0);
        while start.elapsed() < Duration::from_millis(200) {
            product(black_box(&a), black_box(&b), black_box(&mut c));
            runs += 1;
        }
        (runs * 2 * N * N * N) as f64 / start.elapsed().as_secs_f64()
    };
    std::thread::scope(|s| {
        let all: Vec<_> = (0..cores).map(|_| s.spawn(one)).collect();
        all.into_iter().map(|t| t.join().unwrap_or(0.0)).sum()
    })
}

const N: usize = 64;

type Rows = [[f32; N]];

/// Adds `a @ b` to `c`, all `N` by `N`.
fn product(a: &Rows, b: &Rows, c: &mut Rows) {
    #[cfg(target_arch = "x86_64")]
    {
        #[target_feature(enable = "avx2,fma")]
        fn wide(a: &Rows, b: &Rows, c: &mut Rows) {
            rows(a, b, c, |x, y, z| x.mul_add(y, z));
        }
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            // SAFETY: this processor has both.
            return unsafe { wide(a, b, c) };
        }
    }
    rows(a, b, c, |x, y, z| x * y + z);
}

#[inline(always)]
fn rows(a: &Rows, b: &Rows, c: &mut Rows, add: impl Fn(f32, f32, f32) -> f32) {
    for (a, c) in a.iter().zip(c) {
        for (&a, b) in a.iter().zip(b) {
            for (c, &b) in c.iter_mut().zip(b) {
                *c = add(a, b, *c);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_disk_that_is_too_small_is_named_before_the_run() {
        let dir = std::env::temp_dir().join("a folder that is not there");
        assert_eq!(check_room(&dir, 1), Ok(()));
        let e = check_room(&dir, u64::MAX).unwrap_err();
        assert!(e.contains(&format!("and {} has ", dir.display())), "{e}");
        assert!(e.contains("set XDG_CACHE_HOME to a folder"), "{e}");
    }

    /// A run that stopped has its weights on the disk already.
    #[cfg(unix)]
    #[test]
    fn weights_that_a_run_left_there_have_their_room() {
        let dir = std::env::temp_dir().join(format!("frugl-room-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let more = 1 << 40;
        let needs = frugl_train::free_bytes(&dir).unwrap() + more / 2;
        assert!(check_room(&dir, needs).is_err());
        // It has no blocks on the disk, so the free room stays the same.
        let left = std::fs::File::create(dir.join("disk-0.weights")).unwrap();
        left.set_len(more).unwrap();
        assert_eq!(check_room(&dir, needs), Ok(()));
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// 8 GB, of which the firmware keeps some.
    #[test]
    fn a_small_computer_keeps_room_for_the_system() {
        assert_eq!(rooms(7_600 << 20), [4_750 << 20, 5_700 << 20]);
    }
}
