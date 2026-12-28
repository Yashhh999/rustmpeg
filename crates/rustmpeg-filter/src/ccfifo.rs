//! Port of `libavfilter/ccfifo.c` + `ccfifo.h` (FFmpeg release/9.1): the
//! CEA-708 closed-caption FIFO used by `ccrepack` and friends.
//!
//! Two `AVFifo` queues of 3-byte CC tuples (`cc_608_fifo` / `cc_708_fifo`)
//! buffer captions extracted from `AV_FRAME_DATA_A53_CC` side data; at the
//! output frame rate the queues are drained into a freshly allocated A53 side
//! data block, with `0xfa 0x00 0x00` 708 padding for the unused slots.  The
//! frame-rate lookup table (`cc_lookup_vals`) decides how many tuples each
//! output frame carries and how many of them are CEA-608; an unsupported
//! rate switches the FIFO to passthrough (extract/inject become no-ops and
//! the side data is kept untouched).
//!
//! Literal-port notes:
//! * `av_fifo_write`'s return value is ignored exactly like upstream: once a
//!   queue holds `MAX_CC_ELEMENTS` (128) tuples further writes are silently
//!   dropped (`AVERROR(ENOSPC)`).
//! * `ff_ccfifo_inject()` tests `passthrough == 1` while the byte-level
//!   functions use truthiness / `== 1` inconsistently upstream; the
//!   asymmetry is preserved.
//! * The C `void *log_ctx` is stored as an owned [`OptObject`] clone; C's
//!   `memset(ccf, 0, sizeof(*ccf))` is modelled as `*ccf = CCFifo::default()`
//!   (which also drops the clone, where C merely forgets the pointer).
//! * The `AVFifo *` fields are `None` until [`ff_ccfifo_init`] succeeds;
//!   calling the byte-level functions on a never-initialized `CCFifo` panics
//!   where C would dereference `NULL`.

use rustmpeg_util::error::averror;
use rustmpeg_util::fifo::{
    av_fifo_alloc2, av_fifo_can_read, av_fifo_freep2, av_fifo_read, av_fifo_write, AVFifo,
};
use rustmpeg_util::frame::{
    av_frame_get_side_data, av_frame_new_side_data, av_frame_remove_side_data, frame_side_data,
    AVFrame,
};
use rustmpeg_util::log::{av_log_once, AV_LOG_DEBUG, AV_LOG_WARNING};
use rustmpeg_util::mem::{EINVAL, ENOMEM};
use rustmpeg_util::opt::OptObject;
use rustmpeg_util::rational::AVRational;

/// `CC_BYTES_PER_ENTRY` (ccfifo.h): every CC tuple is 3 bytes.
pub const CC_BYTES_PER_ENTRY: usize = 3;

/// `MAX_CC_ELEMENTS` (ccfifo.c): queue capacity in tuples.
const MAX_CC_ELEMENTS: usize = 128;

/// `struct cc_lookup` + `cc_lookup_vals[]`: framerate -> (cc_count, 608).
const CC_LOOKUP_VALS: &[(i32, i32, i32, i32)] = &[
    (15, 1, 40, 4),
    (24, 1, 25, 3),
    (24000, 1001, 25, 3),
    (30, 1, 20, 2),
    (30000, 1001, 20, 2),
    (60, 1, 10, 1),
    (60000, 1001, 10, 1),
];

/// `struct CCFifo` (ccfifo.h), field-for-field with the C struct.
pub struct CCFifo {
    /// `struct AVFifo *cc_608_fifo` — `None` until init succeeds.
    pub cc_608_fifo: Option<AVFifo>,
    /// `struct AVFifo *cc_708_fifo` — `None` until init succeeds.
    pub cc_708_fifo: Option<AVFifo>,
    pub framerate: AVRational,
    pub expected_cc_count: i32,
    pub expected_608: i32,
    pub cc_detected: i32,
    pub passthrough: i32,
    pub passthrough_warning: i32,
    /// C `void *log_ctx` — owned clone of the caller's object.
    pub log_ctx: Option<OptObject>,
}

impl Default for CCFifo {
    /// `memset(ccf, 0, sizeof(*ccf))`.
    fn default() -> Self {
        Self {
            cc_608_fifo: None,
            cc_708_fifo: None,
            framerate: AVRational::default(),
            expected_cc_count: 0,
            expected_608: 0,
            cc_detected: 0,
            passthrough: 0,
            passthrough_warning: 0,
            log_ctx: None,
        }
    }
}

/// `void ff_ccfifo_uninit(CCFifo *ccf)`.
pub fn ff_ccfifo_uninit(ccf: &mut CCFifo) {
    av_fifo_freep2(&mut ccf.cc_608_fifo);
    av_fifo_freep2(&mut ccf.cc_708_fifo);
    *ccf = CCFifo::default();
}

/// `int ff_ccfifo_init(CCFifo *ccf, AVRational framerate, void *log_ctx)`.
///
/// Returns 0 on success, `AVERROR(ENOMEM)` when a queue cannot be allocated
/// (the context is then reset by [`ff_ccfifo_uninit`]).
pub fn ff_ccfifo_init(ccf: &mut CCFifo, framerate: AVRational, log_ctx: Option<&OptObject>) -> i32 {
    *ccf = CCFifo::default();
    ccf.log_ctx = log_ctx.cloned();
    ccf.framerate = framerate;

    ccf.cc_708_fifo = av_fifo_alloc2(MAX_CC_ELEMENTS, CC_BYTES_PER_ENTRY, 0);
    if ccf.cc_708_fifo.is_none() {
        ff_ccfifo_uninit(ccf);
        return averror(ENOMEM);
    }

    ccf.cc_608_fifo = av_fifo_alloc2(MAX_CC_ELEMENTS, CC_BYTES_PER_ENTRY, 0);
    if ccf.cc_608_fifo.is_none() {
        ff_ccfifo_uninit(ccf);
        return averror(ENOMEM);
    }

    /* Based on the target FPS, figure out the expected cc_count and number of
       608 tuples per packet.  See ANSI/CTA-708-E Sec 4.3.6.1. */
    for &(num, den, cc_count, num_608) in CC_LOOKUP_VALS {
        if framerate.num == num && framerate.den == den {
            ccf.expected_cc_count = cc_count;
            ccf.expected_608 = num_608;
            break;
        }
    }

    if ccf.expected_608 == 0 {
        /* We didn't find an output frame we support.  We'll let the call succeed
           and the FIFO to be allocated, but the extract/inject functions will simply
           leave everything the way it is */
        ccf.passthrough = 1;
    }

    0
}

/// `static inline int ff_ccfifo_getoutputsize(const CCFifo *ccf)`.
#[must_use]
pub fn ff_ccfifo_getoutputsize(ccf: &CCFifo) -> i32 {
    ccf.expected_cc_count * CC_BYTES_PER_ENTRY as i32
}

/// `static inline int ff_ccfifo_ccdetected(const CCFifo *ccf)`.
#[must_use]
pub fn ff_ccfifo_ccdetected(ccf: &CCFifo) -> i32 {
    ccf.cc_detected
}

/// `int ff_ccfifo_injectbytes(CCFifo *ccf, uint8_t *cc_data, size_t len)`.
///
/// Drains the queues into `cc_data` and pads the remaining slots with
/// `0xfa 0x00 0x00`.  Returns `AVERROR(EINVAL)` when `len` is smaller than
/// [`ff_ccfifo_getoutputsize`]; the buffer is then left untouched.
// The C `= 0` initializers below are dead (both branches assign) but kept
// for a literal port of the source.
#[allow(unused_assignments)]
pub fn ff_ccfifo_injectbytes(ccf: &mut CCFifo, cc_data: &mut [u8], len: usize) -> i32 {
    let mut cc_608_tuples: i32 = 0;
    let mut cc_708_tuples: i32 = 0;
    let mut cc_filled: i32 = 0;

    if ccf.passthrough != 0 {
        return 0;
    }

    if len < ff_ccfifo_getoutputsize(ccf) as usize {
        return averror(EINVAL);
    }

    /* Insert any available data from the 608 FIFO */
    let can_read = av_fifo_can_read(ccf.cc_608_fifo.as_ref().expect("cc_608_fifo initialized"));
    if ccf.expected_608 as usize <= can_read {
        cc_608_tuples = ccf.expected_608;
    } else {
        cc_608_tuples = can_read as i32;
    }
    let n608 = cc_608_tuples as usize;
    let _ = av_fifo_read(
        ccf.cc_608_fifo.as_mut().expect("cc_608_fifo initialized"),
        &mut cc_data[..n608 * CC_BYTES_PER_ENTRY],
        n608,
    );
    cc_filled += cc_608_tuples;

    /* Insert any available data from the 708 FIFO */
    let can_read = av_fifo_can_read(ccf.cc_708_fifo.as_ref().expect("cc_708_fifo initialized"));
    let want = (ccf.expected_cc_count - cc_filled) as usize;
    if want <= can_read {
        cc_708_tuples = ccf.expected_cc_count - cc_filled;
    } else {
        cc_708_tuples = can_read as i32;
    }
    let n708 = cc_708_tuples as usize;
    let off = cc_filled as usize * CC_BYTES_PER_ENTRY;
    let _ = av_fifo_read(
        ccf.cc_708_fifo.as_mut().expect("cc_708_fifo initialized"),
        &mut cc_data[off..off + n708 * CC_BYTES_PER_ENTRY],
        n708,
    );
    cc_filled += cc_708_tuples;

    /* Insert 708 padding into any remaining fields */
    while cc_filled < ccf.expected_cc_count {
        let i = cc_filled as usize * CC_BYTES_PER_ENTRY;
        cc_data[i] = 0xfa;
        cc_data[i + 1] = 0x00;
        cc_data[i + 2] = 0x00;
        cc_filled += 1;
    }

    0
}

/// `int ff_ccfifo_inject(CCFifo *ccf, AVFrame *frame)`.
///
/// Appends an `AV_FRAME_DATA_A53_CC` side data holding one output frame's
/// worth of CC tuples.  No-op while passthrough or before any captions have
/// been detected.
pub fn ff_ccfifo_inject(ccf: &mut CCFifo, frame: &mut AVFrame) -> i32 {
    if ccf.passthrough == 1 || ccf.cc_detected == 0 {
        return 0;
    }

    let size = ff_ccfifo_getoutputsize(ccf);
    if let Some(sd) = av_frame_new_side_data(frame, frame_side_data::A53_CC, size as usize) {
        let sd_size = sd.size();
        let ret = ff_ccfifo_injectbytes(ccf, sd.buf.as_mut_slice(), sd_size);
        if ret < 0 {
            av_frame_remove_side_data(frame, frame_side_data::A53_CC);
            return ret;
        }
    }

    0
}

/// `int ff_ccfifo_extractbytes(CCFifo *ccf, uint8_t *cc_bytes, size_t len)`.
///
/// Sorts the 3-byte CC tuples of `cc_bytes` into the 608/708 queues
/// (ANSI/CTA-708-E Sec. 4.3, Table 3).  Always returns 0; in passthrough it
/// only emits the one-time `av_log_once` warning.
pub fn ff_ccfifo_extractbytes(ccf: &mut CCFifo, cc_bytes: &[u8], len: usize) -> i32 {
    let cc_count = (len / CC_BYTES_PER_ENTRY) as i32;

    if ccf.passthrough == 1 {
        let log_ctx = ccf.log_ctx.as_ref();
        let framerate = ccf.framerate;
        av_log_once(
            log_ctx,
            AV_LOG_WARNING,
            AV_LOG_DEBUG,
            &mut ccf.passthrough_warning,
            &format!(
                "cc_fifo cannot transcode captions fps={}/{}\n",
                framerate.num, framerate.den
            ),
        );
        return 0;
    }

    ccf.cc_detected = 1;

    for i in 0..cc_count {
        /* See ANSI/CTA-708-E Sec. 4.3, Table 3 */
        let start = CC_BYTES_PER_ENTRY * i as usize;
        let b = &cc_bytes[start..start + CC_BYTES_PER_ENTRY];
        let cc_valid = (b[0] & 0x04) >> 2;
        let cc_type = b[0] & 0x03;
        if cc_type == 0x00 || cc_type == 0x01 {
            let _ = av_fifo_write(ccf.cc_608_fifo.as_mut().expect("cc_608_fifo initialized"), b, 1);
        } else if cc_valid != 0 && (cc_type == 0x02 || cc_type == 0x03) {
            let _ = av_fifo_write(ccf.cc_708_fifo.as_mut().expect("cc_708_fifo initialized"), b, 1);
        }
    }
    0
}

/// `int ff_ccfifo_extract(CCFifo *ccf, AVFrame *frame)`.
///
/// Reads the A53 side data (if any) into the queues and removes the side
/// data (it is re-created by [`ff_ccfifo_inject`] at the output rate).
/// Always returns 0.
pub fn ff_ccfifo_extract(ccf: &mut CCFifo, frame: &mut AVFrame) -> i32 {
    let a53 = frame_side_data::A53_CC;
    let extracted = av_frame_get_side_data(frame, a53).map(|sd| (sd.data().to_vec(), sd.size()));
    if let Some((data, len)) = extracted {
        ff_ccfifo_extractbytes(ccf, &data, len);

        /* Remove the side data, as we will re-create it on the
           output as needed */
        if ccf.passthrough == 0 {
            av_frame_remove_side_data(frame, a53);
        }
    }
    0
}
