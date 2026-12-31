//! The experts of a model that does not fit in the memory. They stay in its
//! files, and the arena holds some of them.
//!
//! A layer asks for the experts that its tokens pick ([`Keep`]). Those that
//! the arena holds are multiplied at once, and threads read the others
//! meanwhile. One that comes takes the place of the one with the least weight:
//! each token that reads an expert adds 1 to its weight, which halves every
//! [`HALF`] steps of the model. So the experts that most texts need stay when a
//! long prompt reads nearly all of them once.

use super::{ALIGN, PAGE, Start, sys};
use frugl_ir::{DType, QBLOCK};
use frugl_kernels::Keep;
use frugl_sched::{BufferId, KernelProgram};
use std::collections::VecDeque;
use std::ffi::{c_int, c_void};
use std::fs::File;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

/// After this many steps a use of an expert counts half. On the picks of
/// Qwen3.5-35B-A3B this read less from the disk than keeping those used last
/// or those used most.
const HALF: f32 = 32.0;

/// The threads that read. They wait for the disk nearly all of the time.
const READERS: usize = 6;

/// A param that is a table of matrices, one for each expert of each layer.
pub(super) struct Table {
    pub name: String,
    pub dtype: DType,
    /// The values of a matrix.
    pub elems: usize,
    /// Where the arena holds the codes and the scales of matrix after matrix.
    pub codes: usize,
    pub scales: usize,
    /// The files, and for each matrix the one that holds its blocks and the
    /// byte where they start.
    pub files: Vec<File>,
    pub at: Vec<(usize, u64)>,
}

impl Table {
    /// The table `b` of `p`, param `name`, whose matrices the arena holds from
    /// the address `at` on. They come from the files of `start`.
    pub(super) fn of(
        p: &KernelProgram,
        b: BufferId,
        at: usize,
        name: &str,
        start: &mut Start,
    ) -> Result<Table, String> {
        let dtype = p.buffer(b).dtype;
        let (room, elems) = p.held(b);
        let blocks = start.params.blocks_of(name, dtype, elems)?;
        let (files, of) = blocks.ok_or_else(|| {
            if dtype == DType::Fp4 {
                return format!(
                    "the weights do not fit in the memory, and frugl reads `{name}` in fp4 from \
                     the disk only in training. Use a computer with more memory or --backend cuda"
                );
            }
            let of = if dtype.is_quantized() {
                dtype
            } else {
                DType::Q4
            };
            format!(
                "the weights do not fit in the memory, and no file has `{name}` in {of}. Get the \
                 model with `frugl download MODEL --weights {of}` and run it with --weights {of}"
            )
        })?;
        start.params_used += 1;
        Ok(Table {
            name: name.into(),
            dtype,
            elems,
            codes: at,
            scales: at + dtype.code_bytes(room * elems) as usize,
            files,
            at: of,
        })
    }

    /// The bytes of the codes and of the blocks of a matrix.
    fn sizes(&self) -> (usize, usize) {
        let codes = self.dtype.code_bytes(self.elems) as usize;
        (codes, codes + self.elems / QBLOCK * 2)
    }
}

#[derive(Copy, Clone, PartialEq)]
enum Is {
    Here,
    Coming,
    /// The disk did not give it.
    Lost,
}

struct State {
    /// The place of each expert, if it has one, and the expert of each place.
    place: Vec<Option<usize>>,
    holds: Vec<Option<usize>>,
    /// What the matrix of each table is, for each place.
    is: Vec<Vec<Is>>,
    /// For each expert the log of its weight, as it would be at step 0.
    weight: Vec<f32>,
    step: u32,
    /// The layer that runs: its first matrix and what it picked.
    first: usize,
    picked: Vec<c_int>,
    /// What to read: tables and places.
    queue: VecDeque<(usize, usize)>,
    failed: Option<String>,
    ends: bool,
}

struct Shared {
    tables: Vec<Table>,
    state: Mutex<State>,
    /// The queue has something.
    asked: Condvar,
    /// A matrix came or was lost.
    came: Condvar,
}

/// What brings the experts, with its threads.
pub(super) struct Experts {
    shared: Arc<Shared>,
    threads: Vec<JoinHandle<()>>,
}

impl Experts {
    /// Lets the arena hold `room` matrices of each of `tables`.
    pub(super) fn new(mut tables: Vec<Table>, room: usize) -> Experts {
        for t in &mut tables {
            let files = t.files.drain(..).map(sys::past_the_cache);
            t.files = files.collect();
        }
        let shared = Arc::new(Shared::new(tables, room));
        let reader = |_| {
            let shared = Arc::clone(&shared);
            std::thread::spawn(move || shared.read())
        };
        let threads = (0..READERS).map(reader).collect();
        Experts { shared, threads }
    }

    /// What a step finds in the arena. It lives as long as this.
    pub(super) fn keep(&self) -> Keep {
        Keep {
            on: Arc::as_ptr(&self.shared).cast_mut().cast(),
            need,
            wait,
        }
    }

    /// Why a step failed, if the disk did not give an expert.
    pub(super) fn failed(&self) -> Option<String> {
        self.shared.lock().failed.take()
    }
}

impl Drop for Experts {
    fn drop(&mut self) {
        self.shared.lock().ends = true;
        self.shared.asked.notify_all();
        for t in self.threads.drain(..) {
            let _ = t.join();
        }
    }
}

/// The bytes a second that all readers together get of `file` with `bytes`
/// bytes, in pieces from all over it as large as a matrix of an expert.
pub(crate) fn disk_speed(file: File, bytes: u64) -> Option<f64> {
    const PIECE: usize = 1 << 20;
    const TIME: Duration = Duration::from_millis(300);
    let pieces = bytes / PIECE as u64;
    let file = sys::past_the_cache(file);
    let next = AtomicU64::new(0);
    let start = Instant::now();
    let reader = || {
        let mut room = Room::new(PIECE);
        let mut read = 0;
        while start.elapsed() < TIME {
            // Steps of a large odd number go all over the file.
            let k = next
                .fetch_add(1, Ordering::Relaxed)
                .wrapping_mul(0x9E37_79B1)
                % pieces.max(1);
            sys::read_most_at(&file, room.of(PIECE), k * PIECE as u64, PIECE).ok()?;
            read += PIECE;
        }
        Some(read)
    };
    let read = std::thread::scope(|s| {
        let all: Vec<_> = (0..READERS).map(|_| s.spawn(reader)).collect();
        all.into_iter()
            .map(|t| t.join().ok()?)
            .sum::<Option<usize>>()
    });
    Some(read? as f64 / start.elapsed().as_secs_f64())
}

/// Memory for reads of up to a number of bytes past the system's cache, which
/// go to whole pages.
struct Room(Vec<u8>);

impl Room {
    fn new(most: usize) -> Room {
        Room(vec![0; most + 3 * PAGE])
    }

    fn of(&mut self, bytes: usize) -> &mut [u8] {
        let start = self.0.as_ptr().align_offset(PAGE);
        &mut self.0[start..][..bytes]
    }
}

unsafe extern "C" fn need(
    on: *mut c_void,
    table: c_int,
    first: c_int,
    n: c_int,
    ids: *const c_int,
    slot: *mut c_int,
    turn: *mut c_int,
) {
    // SAFETY: `on` is what `keep` gave. The step gives `n` ids and as much
    // room in `turn`.
    let (shared, ids, turn) = unsafe {
        (
            &*on.cast::<Shared>(),
            std::slice::from_raw_parts(ids, n as usize),
            std::slice::from_raw_parts_mut(turn, n as usize),
        )
    };
    let s = shared.bring(first as usize, ids);
    let place = |i: c_int| s.place[(first + i) as usize].expect("it was brought");
    for &i in ids {
        // SAFETY: `slot` has room for every matrix that the step may pick.
        unsafe { *slot.add(i as usize) = place(i) as c_int };
    }
    let here = |&k: &c_int| s.is[table as usize][place(ids[k as usize])] == Is::Here;
    let (now, later): (Vec<c_int>, _) = (0..n).partition(here);
    turn.copy_from_slice(&[now, later].concat());
}

unsafe extern "C" fn wait(on: *mut c_void, table: c_int, slot: c_int) -> c_int {
    // SAFETY: `on` is what `keep` gave.
    let shared = unsafe { &*on.cast::<Shared>() };
    let mut s = shared.lock();
    loop {
        match s.is[table as usize][slot as usize] {
            Is::Here => return 0,
            Is::Lost => return 1,
            Is::Coming => s = shared.came.wait(s).unwrap_or_else(|e| e.into_inner()),
        }
    }
}

impl Shared {
    fn new(tables: Vec<Table>, room: usize) -> Shared {
        let count = tables[0].at.len();
        Shared {
            state: Mutex::new(State {
                place: vec![None; count],
                holds: vec![None; room],
                is: vec![vec![Is::Here; room]; tables.len()],
                weight: vec![f32::NEG_INFINITY; count],
                step: 0,
                first: 0,
                picked: Vec::new(),
                queue: VecDeque::new(),
                failed: None,
                ends: false,
            }),
            tables,
            asked: Condvar::new(),
            came: Condvar::new(),
        }
    }

    fn lock(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Gives each expert `ids` of the layer with the first matrix `first` a
    /// place and lets the threads read those that are not there.
    fn bring(&self, first: usize, ids: &[c_int]) -> MutexGuard<'_, State> {
        let mut s = self.lock();
        // Every table of a layer asks for the same ones.
        if s.first == first && s.picked == ids {
            return s;
        }
        s.step += (first <= s.first) as u32;
        (s.first, s.picked) = (first, ids.to_vec());
        let now = s.step as f32 / HALF;
        let mut stay = vec![false; s.holds.len()];
        let mut missing = Vec::new();
        for x in ids.iter().map(|&i| first + i as usize) {
            s.weight[x] = now + (1.0 + (s.weight[x] - now).exp2()).log2();
            match s.place[x] {
                Some(p) if s.is.iter().all(|t| t[p] != Is::Lost) => stay[p] = true,
                _ => missing.push(x),
            }
        }
        let mut new = Vec::new();
        for x in missing {
            let place = loop {
                let open = |&p: &usize| !stay[p] && s.is.iter().all(|t| t[p] != Is::Coming);
                let weight = |p: usize| s.holds[p].map_or(f32::NEG_INFINITY, |x| s.weight[x]);
                let least = (0..stay.len())
                    .filter(open)
                    .min_by(|&p, &q| weight(p).total_cmp(&weight(q)));
                match s.place[x].or(least) {
                    Some(p) => break p,
                    // Only what an earlier step left is still coming.
                    None => s = self.came.wait(s).unwrap_or_else(|e| e.into_inner()),
                }
            };
            stay[place] = true;
            if let Some(old) = s.holds[place].replace(x).filter(|&old| old != x) {
                s.place[old] = None;
            }
            if s.place[x].replace(place).is_none() {
                s.is.iter_mut().for_each(|t| t[place] = Is::Lost);
            }
            new.push(place);
        }
        // What still comes for a step that failed is not asked for twice: the
        // second one could end after another expert has the place.
        let State { is, queue, .. } = &mut *s;
        for (t, is) in is.iter_mut().enumerate() {
            for &p in &new {
                if is[p] == Is::Lost {
                    is[p] = Is::Coming;
                    queue.push_back((t, p));
                }
            }
        }
        if !new.is_empty() {
            self.asked.notify_all();
        }
        s
    }

    /// Reads what the queue asks for until the end.
    fn read(&self) {
        let most = self.tables.iter().map(|t| t.sizes().1).max().unwrap_or(0);
        let mut room = Room::new(most);
        let mut s = self.lock();
        loop {
            let Some((t, place)) = s.queue.pop_front() else {
                if s.ends {
                    return;
                }
                s = self.asked.wait(s).unwrap_or_else(|e| e.into_inner());
                continue;
            };
            if s.ends {
                return;
            }
            let x = s.holds[place].expect("the place was given to an expert");
            drop(s);
            let got = self.tables[t].read(x, place, &mut room);
            s = self.lock();
            s.is[t][place] = match got {
                Ok(()) => Is::Here,
                Err(e) => {
                    let name = &self.tables[t].name;
                    s.failed = Some(format!("cannot read expert {x} of `{name}`: {e}"));
                    // The next step asks for it again.
                    s.picked.clear();
                    Is::Lost
                }
            };
            self.came.notify_all();
        }
    }
}

impl Table {
    /// Reads matrix `x` to `place` of the arena through `room`.
    fn read(&self, x: usize, place: usize, room: &mut Room) -> Result<(), String> {
        let (file, at) = self.at[x];
        let (codes, bytes) = self.sizes();
        let skip = at as usize % PAGE;
        let room = room.of((skip + bytes).next_multiple_of(PAGE));
        sys::read_most_at(&self.files[file], room, at - skip as u64, skip + bytes)
            .map_err(|e| crate::io_message(&e))?;
        let code = codes / (self.elems / QBLOCK);
        // SAFETY: the arena has room for the matrices of all places here. Only
        // this thread uses this one until the state says that it is there.
        let (to, scales) = unsafe {
            (
                std::slice::from_raw_parts_mut((self.codes + place * codes) as *mut u8, codes),
                std::slice::from_raw_parts_mut(
                    (self.scales + place * (bytes - codes)) as *mut u8,
                    bytes - codes,
                ),
            )
        };
        let blocks = room[skip..skip + bytes].chunks_exact(code + 2);
        let to = to.chunks_exact_mut(code).zip(scales.as_chunks_mut::<2>().0);
        for (block, (code_to, scale)) in blocks.zip(to) {
            let (c, s) = block.split_at(code);
            code_to.copy_from_slice(c);
            scale.copy_from_slice(s);
        }
        Ok(())
    }
}

const _: () = assert!(size_of::<Keep>() <= ALIGN as usize);

#[cfg(test)]
mod tests {
    use super::*;

    /// A second read of it could end after another expert has its place.
    #[test]
    fn what_still_comes_after_a_failed_read_is_read_once() {
        let table = || Table {
            name: "w".into(),
            dtype: DType::Q4,
            elems: QBLOCK,
            codes: 0,
            scales: 0,
            files: Vec::new(),
            at: vec![(0, 0); 2],
        };
        let shared = Shared::new(vec![table(), table()], 1);
        let asked = |ids: &[c_int]| {
            let mut s = shared.bring(0, ids);
            s.queue.drain(..).collect::<Vec<_>>()
        };
        assert_eq!(asked(&[0]), [(0, 0), (1, 0)]);
        // The disk does not give the first and still reads the second.
        let mut s = shared.lock();
        s.is[0][0] = Is::Lost;
        s.picked.clear();
        drop(s);
        assert_eq!(asked(&[0]), [(0, 0)]);
        // The other expert gets the place when both are there.
        shared.lock().is = vec![vec![Is::Here]; 2];
        assert_eq!(asked(&[1]), [(0, 0), (1, 0)]);
        assert_eq!(shared.lock().place, [None, Some(0)]);
    }
}
