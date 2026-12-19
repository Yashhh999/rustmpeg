//! `libavcodec/rl.c` + `rl.h` - literal port of the run-length table helpers
//! of FFmpeg release/9.1.
//!
//! # Coverage
//!
//! * [`RLTable`], [`MAX_RUN`], [`MAX_LEVEL`] and [`get_rl_index`] (`rl.h`).
//! * `ff_rl_init_level_run()`, `ff_rl_init()` and `ff_rl_init_vlc()`
//!   (`rl.c`).
//!
//! # Mapping onto the local model
//!
//! The C `RLTable` stores raw pointers: `max_level[2]`, `max_run[2]` and
//! `index_run[2]` point into the caller's `static_store[2][2*MAX_RUN +
//! MAX_LEVEL + 3]`, and `rl_vlc[32]` points at static `RL_VLC_ELEM` arrays.
//! A safe Rust struct cannot point into its own storage, so [`RLTable`] owns
//! the same bytes as fixed arrays with the exact C layout
//! (`max_level[last]` = store offset 0, `max_run[last]` = offset
//! `MAX_RUN + 1`, `index_run[last]` = offset `MAX_RUN + 1 + MAX_LEVEL + 1`)
//! and the 32 `rl_vlc` tables as `Option<Vec<RLVlcElem>>`. The store starts
//! zeroed like C's static arrays; like C it is *not* cleared by
//! [`ff_rl_init`], so re-initializing the same table accumulates.
//!
//! `table_vlc` is a flat `u16` slice of `(code, len)` pairs: C's
//! `const uint16_t (*table_vlc)[2]` is the same memory, and the flat form
//! lets `ff_rl_init_vlc` pass `&table_vlc[0][1]` / `&table_vlc[0][0]` as
//! safe sub-slices.
//!
//! # Documented limits
//!
//! * C's `ff_rl_init_vlc()` ignores the return value of
//!   `ff_vlc_init_table_sparse()` (a failed static-table init is then used
//!   anyway). The port returns the error as `Result` so callers must decide.
//! * C indexes `max_level[run]`, `max_run[level]` and `index_run[run]`
//!   unchecked. Entries outside `0..=MAX_RUN` / `0..=MAX_LEVEL` are
//!   undefined behaviour in C; the port skips those stores.
//! * The C VLC init runs in-place on `rl_vlc[0]` (a `VLCElem` union) and the
//!   q-loop then overwrites it with the run-length view. The port keeps the
//!   VLC in a scratch `Vec<VlcElem>` and writes the run-length view into every
//!   allocated `rl_vlc[q]`, which produces identical bytes without the union
//!   punning.
//! * `av_cold` is an attribute only; it has no Rust equivalent.
//!
//! # Traps
//!
//! * `index_run` is `uint8_t` but is compared against the `int` `rl->n` and
//!   filled with `memset(index_run, rl->n, ...)`: for `n > 255` the memset
//!   truncates and the comparison can never succeed. The port keeps both
//!   conversions (`n as u8`, `i32::from(index_run[run]) == n`).
//! * `max_level` is written as `uint8_t` by `ff_rl_init_level_run()` but as
//!   `int8_t` by `ff_rl_init()` - the same storage viewed with different
//!   signedness, exactly as in C.
//! * `ff_rl_init_vlc()` writes `len`, `level` and `run` into `int8_t` /
//!   `int16_t` / `uint8_t` fields: every assignment truncates like C.

// Casts mirror the C implicit conversions of the original code
// (int <-> uint8_t/int8_t/int16_t); values are truncated exactly like C.
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss
)]

use rustmpeg_bitstream::vlc::{VlcData, VlcElem, ff_vlc_init_table_sparse};

/// `MAX_RUN` (`rl.h`).
pub const MAX_RUN: usize = 64;
/// `MAX_LEVEL` (`rl.h`).
pub const MAX_LEVEL: usize = 64;
/// `sizeof(static_store[0])` = `2*MAX_RUN + MAX_LEVEL + 3` (`rl.h`).
pub const RL_STATIC_STORE_SIZE: usize = 2 * MAX_RUN + MAX_LEVEL + 3;

/// `RL_VLC_ELEM` / `VLCElem` run-length view (`vlc.h`): C's union member
/// `{ int16_t level; int8_t len8; uint8_t run; }`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[repr(C)]
pub struct RLVlcElem {
    pub level: i16,
    pub len8: i8,
    pub run: u8,
}

/// `RLTable` (`rl.h`) with the pointer members owned (see the module docs).
#[derive(Debug)]
pub struct RLTable<'a> {
    /// Number of entries of `table_vlc` minus 1 (the escape code).
    pub n: i32,
    /// Number of values for `last = 0`.
    pub last: i32,
    /// `table_vlc` as flat `(code, len)` pairs.
    pub table_vlc: &'a [u16],
    /// Run of each code.
    pub table_run: &'a [i8],
    /// Level of each code.
    pub table_level: &'a [i8],
    /// `index_run[2]` (encoding only).
    pub index_run: [[u8; MAX_RUN + 1]; 2],
    /// `max_level[2]` (encoding and decoding).
    pub max_level: [[i8; MAX_RUN + 1]; 2],
    /// `max_run[2]` (encoding and decoding).
    pub max_run: [[i8; MAX_LEVEL + 1]; 2],
    /// `rl_vlc[32]` (decoding only): `None` = C's NULL pointer.
    pub rl_vlc: [Option<Vec<RLVlcElem>>; 32],
}

impl<'a> RLTable<'a> {
    /// A zero-initialized table (the C static storage before any init call).
    #[must_use]
    pub fn new(
        n: i32,
        last: i32,
        table_vlc: &'a [u16],
        table_run: &'a [i8],
        table_level: &'a [i8],
    ) -> Self {
        Self {
            n,
            last,
            table_vlc,
            table_run,
            table_level,
            index_run: [[0; MAX_RUN + 1]; 2],
            max_level: [[0; MAX_RUN + 1]; 2],
            max_run: [[0; MAX_LEVEL + 1]; 2],
            rl_vlc: std::array::from_fn(|_| None),
        }
    }

    /// Storage part of the `VLC_INIT_RL()` macro: allocate `static_size`
    /// elements for each of the 32 `rl_vlc` tables (C assigns the static
    /// arrays to the pointers).
    pub fn init_rl_vlc_buffers(&mut self, static_size: usize) {
        for table in &mut self.rl_vlc {
            *table = Some(vec![RLVlcElem::default(); static_size]);
        }
    }

    /// `get_rl_index()` (`rl.h`): the VLC index for `(run, level)`, or `n`
    /// when the level is above the table maximum.
    ///
    /// Out-of-range `last` / `run` are undefined behaviour in C; the port
    /// returns `n`.
    #[must_use]
    pub fn get_rl_index(&self, last: i32, run: i32, level: i32) -> i32 {
        let (Ok(last), Ok(run)) = (usize::try_from(last), usize::try_from(run)) else {
            return self.n;
        };
        if last >= 2 || run > MAX_RUN {
            return self.n;
        }
        if level > i32::from(self.max_level[last][run]) {
            return self.n;
        }
        i32::from(self.index_run[last][run]) + level - 1
    }
}

/// `ff_rl_init_level_run()` (`rl.c`): initialize `max_level` and `index_run`
/// from the run/level tables (uint8_t view, used for encoding tables).
///
/// `n` longer than the tables is undefined behaviour in C; the port stops at
/// the end of the shorter table.
pub fn ff_rl_init_level_run(
    max_level: &mut [u8; MAX_LEVEL + 1],
    index_run: &mut [u8; MAX_RUN + 1],
    table_run: &[u8],
    table_level: &[u8],
    n: i32,
) {
    index_run.fill(n as u8);
    for i in 0..n.max(0) as usize {
        let (Some(&run), Some(&level)) = (table_run.get(i), table_level.get(i)) else {
            break;
        };
        let run = usize::from(run);
        if run > MAX_RUN {
            // C would index out of bounds (undefined behaviour).
            continue;
        }
        if index_run[run] as i32 == n {
            index_run[run] = i as u8;
        }
        if level > max_level[run] {
            max_level[run] = level;
        }
    }
}

/// `ff_rl_init()` (`rl.c`): initialize `index_run`, `max_level` and
/// `max_run` from `n`, `last`, `table_run` and `table_level`.
///
/// The C `static_store` lives in the [`RLTable`] fields (see the module
/// docs); it is not cleared, exactly like the C static array.
pub fn ff_rl_init(rl: &mut RLTable<'_>) {
    let table_run = rl.table_run;
    let table_level = rl.table_level;
    let n = rl.n;
    let last = rl.last;

    for l in 0..2usize {
        let (start, end) = if l == 0 { (0i32, last) } else { (last, n) };

        let index_run = &mut rl.index_run[l];
        let max_level = &mut rl.max_level[l];
        let max_run = &mut rl.max_run[l];

        index_run.fill(n as u8);
        for i in start.max(0)..end.max(0) {
            let i = i as usize;
            let (Some(&run), Some(&level)) = (table_run.get(i), table_level.get(i)) else {
                break;
            };
            let (Ok(run), Ok(level)) = (usize::try_from(run), usize::try_from(level)) else {
                // Negative run/level: C indexes out of bounds (UB).
                continue;
            };
            if run > MAX_RUN || level > MAX_LEVEL {
                // C indexes out of bounds (UB).
                continue;
            }
            if i32::from(index_run[run]) == n {
                index_run[run] = i as u8;
            }
            if level as i8 > max_level[run] {
                max_level[run] = level as i8;
            }
            if run as i8 > max_run[level] {
                max_run[level] = run as i8;
            }
        }
    }
}

/// `ff_rl_init_vlc()` (`rl.c`): initialize the run-length VLC tables.
///
/// `rl_vlc[0]` must be allocated: C uses it as the VLC table and then
/// overwrites it. Every allocated `rl_vlc[q]` must hold `static_size`
/// elements; a shorter buffer is rejected with `AVERROR(EINVAL)` instead of
/// overflowing it (C has no check).
///
/// # Errors
///
/// The `ff_vlc_init_table_sparse()` error (`AVERROR_INVALIDDATA` for a
/// malformed code table, `AVERROR(ENOMEM)` for a table that does not fit),
/// or `AVERROR(EINVAL)` when an `rl_vlc` buffer is shorter than
/// `static_size`.
pub fn ff_rl_init_vlc(rl: &mut RLTable<'_>, static_size: usize) -> Result<(), i32> {
    if rl.rl_vlc.iter().flatten().any(|t| t.len() < static_size) {
        return Err(rustmpeg_util::averror(22)); // EINVAL
    }

    let mut vlc = vec![VlcElem { sym: 0, len: 0 }; static_size];
    ff_vlc_init_table_sparse(
        &mut vlc,
        9,
        usize::try_from(rl.n + 1).map_err(|_| rustmpeg_util::averror(22))?,
        VlcData::U16(rl.table_vlc.get(1..).ok_or(rustmpeg_util::averror(22))?),
        2,
        VlcData::U16(rl.table_vlc),
        2,
        None,
        0,
        0,
    )?;

    let n = rl.n;
    let last = rl.last;
    let table_run = rl.table_run;
    let table_level = rl.table_level;
    // C reads the VLC entries in place while overwriting the same union.
    let snapshot: Vec<(i32, i32)> = vlc.iter().map(|e| (e.sym, e.len)).collect();

    // C: for (int q = 32; --q >= 0;)
    for q in (0..32i32).rev() {
        let Some(table) = rl.rl_vlc[q as usize].as_mut() else {
            continue;
        };
        let mut qmul = q * 2;
        let mut qadd = (q - 1) | 1;
        if q == 0 {
            qmul = 1;
            qadd = 0;
        }
        for (i, &(idx, len)) in snapshot.iter().enumerate() {
            let (run, level) = if len == 0 {
                // illegal code
                (66, MAX_LEVEL as i32)
            } else if len < 0 {
                // more bits needed
                (0, idx)
            } else if idx == n {
                // esc
                (66, 0)
            } else {
                let entry = usize::try_from(idx).ok().and_then(|e| {
                    let run = *table_run.get(e)?;
                    let level = *table_level.get(e)?;
                    Some((run, level))
                });
                match entry {
                    Some((run, level)) => {
                        let mut run = i32::from(run) + 1;
                        let level = i32::from(level) * qmul + qadd;
                        if idx >= last {
                            run += 192;
                        }
                        (run, level)
                    }
                    // C reads out of bounds for a malformed symbol index.
                    None => (66, MAX_LEVEL as i32),
                }
            };
            table[i].len8 = len as i8;
            table[i].level = level as i16;
            table[i].run = run as u8;
        }
    }
    Ok(())
}
