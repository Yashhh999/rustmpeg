//! ELS (Entropy Logarithmic-Scale) binary arithmetic decoder - literal port
//! of `libavcodec/elsdec.c` (release/9.1).
//!
//! ELS is the entropy coder of JPEG XS (ISO/IEC 21122). The decoder keeps a
//! logarithmic-scale interval `[t, t + diff]`, a `j` index into the rung
//! exponent table and a per-context rung byte that walks the 174-entry
//! `Ladder` automaton. All tables are copied verbatim from the C source.
//!
//! Interface notes vs the C header:
//! * `ElsDecCtx` owns the input as a borrowed slice plus a read position
//!   instead of the raw `in_buf` pointer; `data_size` shrinks exactly like C.
//! * `ff_els_decode_bit` takes the rung state as `&mut u8` (C `uint8_t *`).
//! * `ElsUnsignedRung::rem_rung_list` is a `Vec<ElsRungNode>` (C manual
//!   `av_realloc`); `rung_list_size` stays in bytes so the growth condition is
//!   the literal one.
//! * C indexing that can run out of bounds on corrupted input (the rung is
//!   caller-owned state, `j` can leave the exponent table, `next_index` can
//!   exceed the list) is clamped/returned as an error here instead of reading
//!   out of bounds. Valid streams never take those paths.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::many_single_char_names
)]

use rustmpeg_util::error::{AVERROR_EOF, AVERROR_INVALIDDATA};

/// `ELS_EXPGOLOMB_LEN`.
pub const ELS_EXPGOLOMB_LEN: usize = 10;

const ELS_JOTS_PER_BYTE: i32 = 36;
const ELS_MAX: i32 = 1 << 24;

/// `struct Ladder` entry.
#[derive(Clone, Copy)]
struct Ladder {
    a_mps: i8,
    a_lps: i8,
    next0: u8,
    next1: u8,
}

const fn l(a_mps: i8, a_lps: i8, next0: u8, next1: u8) -> Ladder {
    Ladder {
        a_mps,
        a_lps,
        next0,
        next1,
    }
}

/// `Ladder[174]` copied verbatim.
static LADDER: [Ladder; 174] = [
    l(-6, -5, 2, 1),
    l(-2, -12, 3, 6),
    l(-2, -12, 4, 6),
    l(-1, -16, 7, 5),
    l(-1, -16, 8, 10),
    l(-5, -6, 11, 9),
    l(-6, -5, 10, 5),
    l(-1, -18, 13, 11),
    l(-1, -18, 12, 14),
    l(-6, -5, 15, 18),
    l(-5, -6, 14, 9),
    l(-3, -8, 17, 15),
    l(-1, -20, 20, 16),
    l(-1, -20, 23, 17),
    l(-3, -8, 16, 18),
    l(-5, -6, 19, 26),
    l(-3, -9, 22, 24),
    l(-3, -9, 21, 19),
    l(-5, -6, 24, 26),
    l(-4, -7, 27, 25),
    l(-1, -22, 34, 28),
    l(-2, -11, 29, 27),
    l(-2, -11, 28, 30),
    l(-1, -22, 39, 29),
    l(-4, -7, 30, 32),
    l(-6, -5, 33, 31),
    l(-6, -5, 32, 25),
    l(-3, -8, 35, 33),
    l(-2, -12, 36, 38),
    l(-2, -12, 37, 35),
    l(-3, -8, 38, 40),
    l(-6, -5, 41, 48),
    l(-6, -5, 40, 31),
    l(-5, -6, 43, 41),
    l(-1, -24, 94, 42),
    l(-3, -8, 45, 43),
    l(-2, -12, 42, 44),
    l(-2, -12, 47, 45),
    l(-3, -8, 44, 46),
    l(-1, -24, 125, 47),
    l(-5, -6, 46, 48),
    l(-6, -5, 49, 49),
    l(-2, -13, 152, 164),
    l(-4, -7, 51, 49),
    l(-3, -9, 164, 168),
    l(-3, -9, 55, 51),
    l(-4, -7, 168, 170),
    l(-2, -13, 67, 55),
    l(-6, -5, 170, 49),
    l(-6, -5, 51, 170),
    l(-1, -72, 50, 74),
    l(-4, -7, 53, 49),
    l(-1, -61, 50, 74),
    l(-3, -8, 55, 49),
    l(-1, -51, 52, 76),
    l(-3, -9, 57, 51),
    l(-1, -46, 54, 76),
    l(-2, -10, 59, 53),
    l(-1, -43, 56, 78),
    l(-2, -11, 61, 53),
    l(-1, -41, 58, 80),
    l(-2, -12, 63, 55),
    l(-1, -39, 60, 82),
    l(-2, -12, 65, 55),
    l(-1, -37, 62, 84),
    l(-2, -13, 67, 57),
    l(-1, -36, 64, 86),
    l(-1, -14, 69, 59),
    l(-1, -35, 66, 88),
    l(-1, -14, 71, 59),
    l(-1, -34, 68, 90),
    l(-1, -15, 73, 61),
    l(-1, -33, 70, 92),
    l(-1, -15, 75, 61),
    l(-1, -32, 72, 94),
    l(-1, -15, 77, 63),
    l(-1, -31, 74, 96),
    l(-1, -16, 79, 65),
    l(-1, -31, 76, 98),
    l(-1, -16, 81, 67),
    l(-1, -30, 78, 100),
    l(-1, -17, 83, 67),
    l(-1, -29, 80, 102),
    l(-1, -17, 85, 69),
    l(-1, -29, 82, 104),
    l(-1, -18, 87, 71),
    l(-1, -28, 84, 104),
    l(-1, -18, 89, 73),
    l(-1, -28, 86, 108),
    l(-1, -18, 91, 73),
    l(-1, -27, 88, 108),
    l(-1, -19, 93, 75),
    l(-1, -27, 90, 112),
    l(-1, -19, 95, 77),
    l(-1, -26, 92, 112),
    l(-1, -20, 97, 79),
    l(-1, -26, 94, 114),
    l(-1, -20, 99, 81),
    l(-1, -25, 96, 116),
    l(-1, -20, 101, 83),
    l(-1, -25, 98, 118),
    l(-1, -21, 103, 83),
    l(-1, -24, 100, 120),
    l(-1, -21, 105, 85),
    l(-1, -24, 102, 122),
    l(-1, -22, 107, 87),
    l(-1, -23, 104, 124),
    l(-1, -22, 109, 89),
    l(-1, -23, 106, 126),
    l(-1, -22, 111, 91),
    l(-1, -22, 108, 128),
    l(-1, -23, 113, 93),
    l(-1, -22, 110, 130),
    l(-1, -23, 115, 95),
    l(-1, -22, 112, 132),
    l(-1, -24, 117, 97),
    l(-1, -21, 114, 134),
    l(-1, -24, 119, 99),
    l(-1, -21, 116, 136),
    l(-1, -25, 121, 101),
    l(-1, -20, 118, 136),
    l(-1, -25, 123, 103),
    l(-1, -20, 120, 138),
    l(-1, -26, 125, 105),
    l(-1, -20, 122, 140),
    l(-1, -26, 127, 107),
    l(-1, -19, 124, 142),
    l(-1, -27, 129, 107),
    l(-1, -19, 126, 144),
    l(-1, -27, 131, 111),
    l(-1, -18, 128, 146),
    l(-1, -28, 133, 111),
    l(-1, -18, 130, 146),
    l(-1, -28, 135, 115),
    l(-1, -18, 132, 148),
    l(-1, -29, 137, 115),
    l(-1, -17, 134, 150),
    l(-1, -29, 139, 117),
    l(-1, -17, 136, 152),
    l(-1, -30, 141, 119),
    l(-1, -16, 138, 152),
    l(-1, -31, 143, 121),
    l(-1, -16, 140, 154),
    l(-1, -31, 145, 123),
    l(-1, -15, 142, 156),
    l(-1, -32, 147, 125),
    l(-1, -15, 144, 158),
    l(-1, -33, 149, 127),
    l(-1, -15, 146, 158),
    l(-1, -34, 151, 129),
    l(-1, -14, 148, 160),
    l(-1, -35, 153, 131),
    l(-1, -14, 150, 160),
    l(-1, -36, 155, 133),
    l(-2, -13, 152, 162),
    l(-1, -37, 157, 135),
    l(-2, -12, 154, 164),
    l(-1, -39, 159, 137),
    l(-2, -12, 156, 164),
    l(-1, -41, 161, 139),
    l(-2, -11, 158, 166),
    l(-1, -43, 163, 141),
    l(-2, -10, 160, 166),
    l(-1, -46, 165, 143),
    l(-3, -9, 162, 168),
    l(-1, -51, 167, 143),
    l(-3, -8, 164, 170),
    l(-1, -61, 169, 145),
    l(-4, -7, 166, 170),
    l(-1, -72, 169, 145),
    l(-6, -5, 168, 49),
    l(0, -108, 171, 171),
    l(0, -108, 172, 172),
    l(-6, -5, 173, 173),
];

/// `els_exp_tab[ELS_JOTS_PER_BYTE * 4 + 1]` copied verbatim.
static ELS_EXP_TAB: [u32; 145] = [
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    1, 1, 1, 1, 1, 2, 2, 2, 3, 4, 4, 5,
    6, 7, 8, 10, 11, 13, 16, 18, 21, 25, 29, 34,
    40, 47, 54, 64, 74, 87, 101, 118, 138, 161, 188, 219,
    256, 298, 348, 406, 474, 552, 645, 752, 877, 1024, 1194, 1393,
    1625, 1896, 2211, 2580, 3010, 3511, 4096, 4778, 5573, 6501, 7584, 8847,
    10321, 12040, 14045, 16384, 19112, 22295, 26007, 30339, 35391, 41285, 48160, 56180,
    65536, 76288, 89088, 103936, 121344, 141312, 165120, 192512, 224512, 262144, 305664, 356608,
    416000, 485376, 566016, 660480, 770560, 898816, 1048576, 1223168, 1426688, 1664256, 1941504, 2264832,
    2642176, 3082240, 3595520, 4194304, 4892672, 5707520, 6657792, 7766784, 9060096, 10568960, 12328960, 14382080,
    16777216,
];

/// `ElsDecCtx`: ELS decoder state. `pos` is the C `in_buf` pointer and
/// `data_size` the remaining byte count.
#[derive(Clone, Debug)]
pub struct ElsDecCtx<'a> {
    /// Byte stream being decoded.
    pub in_buf: &'a [u8],
    /// Read position into [`Self::in_buf`] (C advances `in_buf` itself).
    pub pos: usize,
    /// Current interval value.
    pub x: u32,
    /// Bytes left after [`Self::pos`].
    pub data_size: usize,
    /// Exponent-table index.
    pub j: i32,
    /// Interval lower bound.
    pub t: i32,
    /// Distance to the next renormalization.
    pub diff: i32,
    /// Sticky error (`0`, `AVERROR_EOF`, `AVERROR_INVALIDDATA`, ...).
    pub err: i32,
}

impl<'a> ElsDecCtx<'a> {
    /// `ff_els_decoder_init`: consumes up to three bytes into `x`.
    ///
    /// The C code dereferences the input even for `data_size == 0` (undefined
    /// behaviour); the port yields `x = 0` and an immediate `AVERROR_EOF` from
    /// the first import instead of reading out of bounds.
    #[must_use]
    pub fn init(data: &'a [u8]) -> Self {
        let mut ctx = Self {
            in_buf: data,
            pos: 0,
            x: 0,
            data_size: data.len(),
            j: ELS_JOTS_PER_BYTE,
            t: ELS_MAX,
            diff: 0,
            err: 0,
        };

        // consume up to 3 bytes from the input data
        let nbytes = if data.len() >= 3 {
            ctx.x = u32::from_be_bytes([0, data[0], data[1], data[2]]);
            3
        } else if data.len() == 2 {
            ctx.x = u32::from_be_bytes([0, 0, data[0], data[1]]);
            2
        } else if data.len() == 1 {
            ctx.x = u32::from(data[0]);
            1
        } else {
            0
        };

        ctx.pos = nbytes;
        ctx.data_size = data.len() - nbytes;
        // FFMIN(ELS_MAX - x, ELS_MAX - els_exp_tab[ELS_JOTS_PER_BYTE * 4 - 1])
        let last = ELS_EXP_TAB[(ELS_JOTS_PER_BYTE * 4 - 1) as usize] as i32;
        ctx.diff = (ELS_MAX - ctx.x as i32).min(ELS_MAX - last);
        ctx
    }
}

/// `ElsRungNode`: a node of the probability rung tree.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ElsRungNode {
    /// Rung state byte fed to [`ff_els_decode_bit`].
    pub rung: u8,
    /// Index of the first child node, 0 when unallocated.
    pub next_index: u16,
}

/// `ElsUnsignedRung`: state of the Exp-Golomb `ff_els_decode_unsigned` tree.
#[derive(Clone, Debug)]
pub struct ElsUnsignedRung {
    /// Prefix rungs for the unary part.
    pub prefix_rung: [u8; ELS_EXPGOLOMB_LEN + 1],
    /// Remainder tree (C `av_realloc`'d array).
    pub rem_rung_list: Vec<ElsRungNode>,
    /// Size of the tree in bytes (literal C accounting).
    pub rung_list_size: usize,
    /// Next free node index.
    pub avail_index: u16,
}

impl Default for ElsUnsignedRung {
    fn default() -> Self {
        Self {
            prefix_rung: [0; ELS_EXPGOLOMB_LEN + 1],
            rem_rung_list: Vec::new(),
            rung_list_size: 0,
            avail_index: 0,
        }
    }
}

impl ElsUnsignedRung {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
}

/// `ff_els_decoder_uninit`: drop the remainder tree (the `Vec` frees it).
pub fn ff_els_decoder_uninit(rung: &mut ElsUnsignedRung) {
    rung.rem_rung_list = Vec::new();
    rung.rung_list_size = 0;
    rung.avail_index = 0;
}

/// `sizeof(ElsRungNode)` on the oracle (4: u8 + u16 + padding).
const RUNG_NODE_SIZE: usize = 4;
const RUNG_SPACE: usize = 64 * RUNG_NODE_SIZE;
const RUNG_NODES: usize = 64;

fn ladder(idx: u8) -> Ladder {
    LADDER.get(idx as usize).copied().unwrap_or(LADDER[173])
}

/// `pAllowable[i]` = `els_exp_tab[ELS_JOTS_PER_BYTE * 3 + i]`, with a zero
/// fallback for indices the C code would read out of bounds.
fn allowable(i: i32) -> u32 {
    let idx = ELS_JOTS_PER_BYTE * 3 + i;
    if idx < 0 {
        return 0;
    }
    ELS_EXP_TAB.get(idx as usize).copied().unwrap_or(0)
}

fn els_import_byte(ctx: &mut ElsDecCtx) -> i32 {
    if ctx.data_size == 0 || ctx.pos >= ctx.in_buf.len() {
        ctx.err = AVERROR_EOF;
        return AVERROR_EOF;
    }
    let byte = ctx.in_buf[ctx.pos];
    ctx.pos += 1;
    ctx.data_size -= 1;
    ctx.x = (ctx.x << 8) | u32::from(byte);
    ctx.j = ctx.j.wrapping_add(ELS_JOTS_PER_BYTE);
    ctx.t = ctx.t.wrapping_shl(8);

    0
}

/// `ff_els_decode_bit`: decode one binary symbol for the given rung context.
///
/// Returns the bit (`0`/`1`) or a negative `AVERROR`.
pub fn ff_els_decode_bit(ctx: &mut ElsDecCtx, rung: &mut u8) -> i32 {
    if ctx.err != 0 {
        return 0;
    }

    let l = ladder(*rung);
    let mut z = allowable(ctx.j + i32::from(l.a_lps));
    ctx.t = ctx.t.wrapping_sub(z as i32);
    ctx.diff = ctx.diff.wrapping_sub(z as i32);
    if ctx.diff > 0 {
        return i32::from(*rung & 1); // shortcut for x < t > pAllowable[j - 1]
    }

    let bit;
    // C compares the signed `t` against the unsigned table entry, i.e. `t`
    // is converted to unsigned.
    if (ctx.t as u32) > ctx.x {
        // decode most probable symbol (MPS)
        ctx.j = ctx.j.wrapping_add(i32::from(l.a_mps));
        // C would read pAllowable past either end on corrupted input; the
        // table index is bounded here so the loop always terminates.
        while ctx.j < 36 && (ctx.t as u32) > allowable(ctx.j) {
            ctx.j += 1;
        }

        if ctx.j <= 0 {
            // MPS: import one byte from bytestream.
            let ret = els_import_byte(ctx);
            if ret < 0 {
                return ret;
            }
        }

        z = ctx.t as u32;
        bit = i32::from(*rung & 1);
        *rung = l.next0;
    } else {
        // decode less probable symbol (LPS)
        ctx.x = ctx.x.wrapping_sub(ctx.t as u32);
        ctx.t = z as i32;

        ctx.j = ctx.j.wrapping_add(i32::from(l.a_lps));
        if ctx.j <= 0 {
            // LPS: import one byte from bytestream.
            z = z.wrapping_shl(8);
            let ret = els_import_byte(ctx);
            if ret < 0 {
                return ret;
            }
            if ctx.j <= 0 {
                // LPS: import second byte from bytestream.
                z = z.wrapping_shl(8);
                let ret = els_import_byte(ctx);
                if ret < 0 {
                    return ret;
                }
                // C indexes pAllowable[j - 1] unchecked; stop at the first
                // valid table index so a zero `z` cannot loop forever.
                while ctx.j > -107 && allowable(ctx.j - 1) >= z {
                    ctx.j -= 1;
                }
            }
        }

        bit = if *rung & 1 == 0 { 1 } else { 0 };
        *rung = l.next1;
    }

    // ctx->diff = FFMIN(z - ctx->x, z - pAllowable[ctx->j - 1]); unsigned min.
    let a = z.wrapping_sub(ctx.x);
    let b = z.wrapping_sub(allowable(ctx.j - 1));
    ctx.diff = a.min(b) as i32;

    bit
}

/// `ff_els_decode_unsigned`: decode one Exp-Golomb-coded unsigned value.
pub fn ff_els_decode_unsigned(ctx: &mut ElsDecCtx, ur: &mut ElsUnsignedRung) -> u32 {
    if ctx.err != 0 {
        return 0;
    }

    // decode unary prefix
    let mut n = 0usize;
    while n < ELS_EXPGOLOMB_LEN + 1 {
        if ff_els_decode_bit(ctx, &mut ur.prefix_rung[n]) != 0 {
            break;
        }
        n += 1;
    }

    // handle the error/overflow case
    if ctx.err != 0 || n >= ELS_EXPGOLOMB_LEN {
        ctx.err = AVERROR_INVALIDDATA;
        return 0;
    }

    // handle the zero case
    if n == 0 {
        return 0;
    }

    // initialize probability tree
    if ur.rem_rung_list.is_empty() {
        ur.rem_rung_list = vec![ElsRungNode::default(); RUNG_NODES];
        ur.rung_list_size = RUNG_SPACE;
        ur.avail_index = ELS_EXPGOLOMB_LEN as u16;
    }

    // decode the remainder
    let mut r: u32 = 0;
    let mut bit: u8 = 0;
    let mut node_idx = 0usize;
    for i in 0..n {
        if i == 0 {
            node_idx = n;
        } else {
            let next_index = ur.rem_rung_list[node_idx].next_index;
            if next_index == 0 {
                if ur.rung_list_size <= (ur.avail_index as usize + 2) * RUNG_NODE_SIZE {
                    ur.rem_rung_list
                        .extend(std::iter::repeat_n(ElsRungNode::default(), RUNG_NODES));
                    ur.rung_list_size += RUNG_SPACE;
                }
                ur.rem_rung_list[node_idx].next_index = ur.avail_index;
                ur.avail_index = ur.avail_index.wrapping_add(2);
            }
            node_idx = ur.rem_rung_list[node_idx].next_index as usize + bit as usize;
        }

        let Some(node) = ur.rem_rung_list.get_mut(node_idx) else {
            // C would index past the allocation here; corrupted input only.
            ctx.err = AVERROR_INVALIDDATA;
            return 0;
        };
        let b = ff_els_decode_bit(ctx, &mut node.rung);
        if ctx.err != 0 {
            return b as u32;
        }
        bit = b as u8;

        r = (r << 1) + u32::from(bit);
    }

    ((1u32 << n) - 1) + r // make value from exp golomb code
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tables_have_c_size() {
        assert_eq!(LADDER.len(), 174);
        assert_eq!(ELS_EXP_TAB.len(), 145);
        assert_eq!(ELS_EXP_TAB[144], 1 << 24);
    }

    #[test]
    fn empty_input_never_panics() {
        let mut ctx = ElsDecCtx::init(&[]);
        let mut rung = ElsUnsignedRung::new();
        let mut r = 0u8;
        for _ in 0..20 {
            let _ = ff_els_decode_bit(&mut ctx, &mut r);
            let _ = ff_els_decode_unsigned(&mut ctx, &mut rung);
        }
    }

    #[test]
    fn random_bytes_never_panic() {
        let mut s = 0x1234_5678_9abc_def0u64;
        let mut data = vec![0u8; 257];
        for b in &mut data {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            *b = (s >> 33) as u8;
        }
        for cut in 0..data.len() {
            let mut ctx = ElsDecCtx::init(&data[..cut]);
            let mut rung = ElsUnsignedRung::new();
            let mut r = 0u8;
            for _ in 0..60 {
                let _ = ff_els_decode_bit(&mut ctx, &mut r);
                let _ = ff_els_decode_unsigned(&mut ctx, &mut rung);
            }
        }
    }
}
