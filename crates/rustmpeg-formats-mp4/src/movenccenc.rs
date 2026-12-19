//! `libavformat/movenccenc.c` (`FFmpeg` release/9.1) literal port: the MOV/MP4
//! CENC (Common Encryption, AES-CTR) writer - auxiliary-info accumulation,
//! per-packet encryption, AVC NAL unit handling, AV1 OBU handling and the
//! `senc`/`saio`/`saiz`/`schi`/`sinf` atoms.
//!
//! Workspace mappings (the C types do not exist verbatim here):
//! * `AVAESCTR` -> `rustmpeg_util::aes_ctr::AVAESCTR` (a value in
//!   [`Option`] instead of the C pointer; `av_aes_ctr_free()` is the drop).
//! * `AVIOContext` -> `rustmpeg_format_core::aviobuf::AVIOContext`.
//! * `CodedBitstreamContext`/`CodedBitstreamFragment` for AV1 -> the local
//!   [`crate::av1_cbs`] port (`Av1Cbs` keeps the sequence header, frame header
//!   and tile bookkeeping; the fragment is a `Vec<Av1Unit>`).
//! * `MOVTrack` is only touched for `track->tag` in
//!   [`ff_mov_cenc_write_sinf_tag`], so the function takes the tag directly.
//! * `AVFormatContext *s` in [`ff_mov_cenc_avc_write_nal_units`] and
//!   [`ff_mov_cenc_av1_write_obus`] only feeds `av_log()` diagnostics, which
//!   are documented skips here (the same policy as the other format ports).
//! * `av_reallocp()` growth is modelled by `Vec` resizing; allocation failure
//!   is not representable (Rust allocation aborts), so the `AVERROR(ENOMEM)`
//!   branches reduce to the successful path.
//!
//! Documented limits: `av_assert0()` checks are `debug_assert!`s, and
//! `av_aes_ctr_set_random_iv()` (the non-bitexact IV) is the upstream
//! non-reproducible stand-in already documented in `rustmpeg-util`.

#![allow(non_upper_case_globals)]
// The port keeps the C `int`/`uint32_t`/`size_t` arithmetic of the upstream
// file, so these casts are intentional (overflow behavior is matched with
// `wrapping_*` where C wraps).
#![allow(
    clippy::cast_lossless,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::similar_names,
    clippy::too_many_lines
)]

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_AV1;
use rustmpeg_format_core::aviobuf::{AVIOContext, SEEK_SET};
use rustmpeg_util::AVERROR_INVALIDDATA;
use rustmpeg_util::aes_ctr::{
    AES_CTR_IV_SIZE, AVAESCTR, av_aes_ctr_alloc, av_aes_ctr_crypt, av_aes_ctr_get_iv,
    av_aes_ctr_increment_iv, av_aes_ctr_init, av_aes_ctr_set_random_iv,
};

use crate::av1_cbs::{
    AV1_OBU_FRAME, AV1_OBU_FRAME_HEADER, AV1_OBU_METADATA, AV1_OBU_SEQUENCE_HEADER,
    AV1_OBU_TEMPORAL_DELIMITER, AV1_OBU_TILE_GROUP, Av1Cbs, Av1Unit, split_fragment,
};

/// `AVERROR(ENOMEM)`.
const ENOMEM: i32 = -12;

/// `CENC_KID_SIZE` (`movenccenc.h`).
pub const CENC_KID_SIZE: usize = 16;

/// `struct MOVMuxCencAV1TGInfo` (`movenccenc.h`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct MovMuxCencAV1TGInfo {
    pub encrypted_bytes: u32,
    pub write_clear_bytes: u32,
    pub aux_clear_bytes: u32,
}

/// Per-OBU parsed content the C keeps in `AV1RawOBU` (the union of sequence
/// header, frame header and tile group). The local [`Av1Cbs`] holds only the
/// latest values, so [`av1_read_packet`] snapshots them per unit.
#[derive(Clone, Default)]
pub struct Av1UnitInfo {
    pub frame: Option<crate::av1_cbs::FrameHeader>,
    pub show_existing_frame: bool,
    pub tile_group_start: usize,
    pub tile_group_size: usize,
    pub tile_data_start: usize,
    pub tile_data_size: usize,
    pub tg_start: u32,
    pub tg_end: u32,
}

/// `MOVMuxCencContext` (`movenccenc.h`).
///
/// `auxiliary_info` is the C byte array; its `Vec` length is
/// `auxiliary_info_alloc_size` and only the first `auxiliary_info_size`
/// bytes are meaningful. `auxiliary_info_sizes` is the C `uint8_t` array
/// (its length is `auxiliary_info_sizes_alloc_size`).
#[derive(Default)]
pub struct MovMuxCencContext {
    pub aes_ctr: Option<AVAESCTR>,
    pub auxiliary_info: Vec<u8>,
    pub auxiliary_info_size: usize,
    pub auxiliary_info_alloc_size: usize,
    pub auxiliary_info_entries: u32,

    // subsample support
    pub use_subsamples: i32,
    pub subsample_count: u16,
    pub auxiliary_info_subsample_start: usize,
    pub auxiliary_info_sizes: Vec<u8>,
    pub auxiliary_info_sizes_alloc_size: usize,

    // AV1
    pub tile_group_sizes: Vec<MovMuxCencAV1TGInfo>,
    pub clear_bytes: u32,
    pub tile_num: i32,
    // CBS
    pub cbc: Option<Av1Cbs>,
    pub temporal_unit: Vec<Av1Unit>,
    /// Parsed content of each unit of `temporal_unit` (the C `AV1RawOBU`
    /// content lives inside the units; the local CBS keeps the latest state).
    pub temporal_unit_info: Vec<Av1UnitInfo>,
}

// ---------------------------------------------------------------------------
// Auxiliary info buffer
// ---------------------------------------------------------------------------

/// `auxiliary_info_alloc_size()`: grow the auxiliary info buffer.
fn auxiliary_info_alloc_size(ctx: &mut MovMuxCencContext, size: usize) -> i32 {
    if ctx.auxiliary_info_size + size > ctx.auxiliary_info_alloc_size {
        let new_alloc_size = usize::max(
            ctx.auxiliary_info_size + size,
            ctx.auxiliary_info_alloc_size * 2,
        );
        // av_reallocp(): allocation failure is not representable in Rust.
        ctx.auxiliary_info.resize(new_alloc_size, 0);
        ctx.auxiliary_info_alloc_size = new_alloc_size;
    }
    0
}

/// `auxiliary_info_write()`.
fn auxiliary_info_write(ctx: &mut MovMuxCencContext, buf_in: &[u8]) -> i32 {
    let ret = auxiliary_info_alloc_size(ctx, buf_in.len());
    if ret != 0 {
        return ret;
    }
    let start = ctx.auxiliary_info_size;
    ctx.auxiliary_info[start..start + buf_in.len()].copy_from_slice(buf_in);
    ctx.auxiliary_info_size += buf_in.len();
    0
}

/// `auxiliary_info_add_subsample()`: write a (clear, encrypted) pair.
fn auxiliary_info_add_subsample(
    ctx: &mut MovMuxCencContext,
    clear_bytes: u16,
    encrypted_bytes: u32,
) -> i32 {
    if ctx.use_subsamples == 0 {
        return 0;
    }

    let ret = auxiliary_info_alloc_size(ctx, 6);
    if ret != 0 {
        return ret;
    }

    let p = ctx.auxiliary_info_size;
    // AV_WB16(p, clear_bytes); AV_WB32(p + 2, encrypted_bytes);
    ctx.auxiliary_info[p..p + 2].copy_from_slice(&clear_bytes.to_be_bytes());
    ctx.auxiliary_info[p + 2..p + 6].copy_from_slice(&encrypted_bytes.to_be_bytes());

    ctx.auxiliary_info_size += 6;
    ctx.subsample_count = ctx.subsample_count.wrapping_add(1);

    0
}

/// `mov_cenc_write_encrypted()`: encrypt `buf_in` and write it.
fn mov_cenc_write_encrypted<O>(
    ctx: &mut MovMuxCencContext,
    pb: &mut AVIOContext<O>,
    buf_in: &[u8],
) {
    let mut chunk = [0u8; 4096];
    let mut cur_pos = 0usize;

    while cur_pos < buf_in.len() {
        let cur_size = usize::min(buf_in.len() - cur_pos, chunk.len());
        let aes_ctr = ctx.aes_ctr.as_mut().expect("aes_ctr initialized");
        av_aes_ctr_crypt(
            aes_ctr,
            &mut chunk[..cur_size],
            &buf_in[cur_pos..cur_pos + cur_size],
            cur_size,
        );
        pb.avio_write(&chunk[..cur_size]);
        cur_pos += cur_size;
    }
}

/// `mov_cenc_start_packet()`: write the IV (and the subsample count placeholder).
fn mov_cenc_start_packet(ctx: &mut MovMuxCencContext) -> i32 {
    // write the iv
    let iv = *av_aes_ctr_get_iv(ctx.aes_ctr.as_ref().expect("aes_ctr initialized"));
    let ret = auxiliary_info_write(ctx, &iv[..AES_CTR_IV_SIZE]);
    if ret != 0 {
        return ret;
    }

    if ctx.use_subsamples == 0 {
        return 0;
    }

    // write a zero subsample count
    ctx.auxiliary_info_subsample_start = ctx.auxiliary_info_size;
    ctx.subsample_count = 0;
    let count = ctx.subsample_count.to_be_bytes();
    auxiliary_info_write(ctx, &count)
}

/// `mov_cenc_end_packet()`: record the auxiliary info size of the packet.
fn mov_cenc_end_packet(ctx: &mut MovMuxCencContext) -> i32 {
    if let Some(aes_ctr) = ctx.aes_ctr.as_mut() {
        av_aes_ctr_increment_iv(aes_ctr);
    }

    if ctx.use_subsamples == 0 {
        ctx.auxiliary_info_entries = ctx.auxiliary_info_entries.wrapping_add(1);
        return 0;
    }

    // add the auxiliary info entry size
    if ctx.auxiliary_info_entries as usize >= ctx.auxiliary_info_sizes_alloc_size {
        // uint32_t arithmetic in C wraps; then it is stored in a size_t.
        let new_alloc_size = ctx.auxiliary_info_entries.wrapping_mul(2).wrapping_add(1) as usize;
        // av_reallocp(): allocation failure is not representable in Rust.
        ctx.auxiliary_info_sizes.resize(new_alloc_size, 0);
        ctx.auxiliary_info_sizes_alloc_size = new_alloc_size;
    }
    let entry = AES_CTR_IV_SIZE
        .wrapping_add(ctx.auxiliary_info_size)
        .wrapping_sub(ctx.auxiliary_info_subsample_start);
    // uint8_t assignment: truncation is intentional (upstream).
    ctx.auxiliary_info_sizes[ctx.auxiliary_info_entries as usize] = entry as u8;
    ctx.auxiliary_info_entries = ctx.auxiliary_info_entries.wrapping_add(1);

    // update the subsample count
    let p = ctx.auxiliary_info_subsample_start;
    ctx.auxiliary_info[p..p + 2].copy_from_slice(&ctx.subsample_count.to_be_bytes());

    0
}

// ---------------------------------------------------------------------------
// Packet encryption
// ---------------------------------------------------------------------------

/// `ff_mov_cenc_write_packet()`: encrypt a whole packet.
pub fn ff_mov_cenc_write_packet<O>(
    ctx: &mut MovMuxCencContext,
    pb: &mut AVIOContext<O>,
    buf_in: &[u8],
) -> i32 {
    let ret = mov_cenc_start_packet(ctx);
    if ret != 0 {
        return ret;
    }

    let ret = auxiliary_info_add_subsample(ctx, 0, buf_in.len() as u32);
    if ret != 0 {
        return ret;
    }

    mov_cenc_write_encrypted(ctx, pb, buf_in);

    mov_cenc_end_packet(ctx)
}

// ---------------------------------------------------------------------------
// NAL helpers (libavformat/nal.c)
// ---------------------------------------------------------------------------

/// `nal_find_startcode_internal()` (`libavformat/nal.c`) over
/// `data[p..end]`.
///
/// The C pointer alignment trick uses the buffer address; the AVIO buffers
/// are allocation-aligned, so the index modulo 4 has the same value and
/// `p & 3` is used here. The upstream function deliberately ignores a start
/// code in the last three bytes (it returns `end`), which is reproduced.
/// Degenerate inputs shorter than the pointer arithmetic the C code performs
/// are clamped instead of running before the buffer (C would be UB there).
fn nal_find_startcode_internal(data: &[u8], p: usize, end: usize) -> usize {
    let mut p = p;
    let a = p + 4 - (p & 3);
    // The C code moves the end pointer before the buffer for short inputs
    // (UB, never dereferenced); a signed offset keeps the arithmetic exact.
    let mut end = end as isize;

    // for (end -= 3; p < a && p < end; p++)
    end -= 3;
    while p < a && (p as isize) < end {
        if data[p] == 0 && data[p + 1] == 0 && data[p + 2] == 1 {
            return p;
        }
        p += 1;
    }

    // for (end -= 3; p < end; p += 4)
    end -= 3;
    while (p as isize) < end {
        // uint32_t x = *(const uint32_t*)p; (little-endian host)
        let x = u32::from_le_bytes([data[p], data[p + 1], data[p + 2], data[p + 3]]);
        if (x.wrapping_sub(0x0101_0101) & !x & 0x8080_8080) != 0 {
            if data[p + 1] == 0 {
                if data[p] == 0 && data[p + 2] == 1 {
                    return p;
                }
                if data[p + 2] == 0 && data[p + 3] == 1 {
                    return p + 1;
                }
            }
            if data[p + 3] == 0 {
                if data[p + 2] == 0 && data[p + 4] == 1 {
                    return p + 2;
                }
                if data[p + 4] == 0 && data[p + 5] == 1 {
                    return p + 3;
                }
            }
        }
        p += 4;
    }

    // for (end += 3; p < end; p++)
    end += 3;
    while (p as isize) < end {
        if data[p] == 0 && data[p + 1] == 0 && data[p + 2] == 1 {
            return p;
        }
        p += 1;
    }

    (end + 3) as usize
}

/// `ff_nal_find_startcode()` (`libavformat/nal.c`) over `data[p..end]`:
/// returns the index of the start code (including a leading zero byte when
/// one precedes it), or `end` when there is none.
#[must_use]
pub fn ff_nal_find_startcode(data: &[u8], p: usize, end: usize) -> usize {
    let end = end.min(data.len());
    let mut out = nal_find_startcode_internal(data, p, end);
    if p < out && out < end && data[out - 1] == 0 {
        out -= 1;
    }
    out
}

// ---------------------------------------------------------------------------
// AVC
// ---------------------------------------------------------------------------

/// `ff_mov_cenc_avc_parse_nal_units()`: convert Annex B NAL units to MP4
/// length-prefixed form, keeping the NAL header byte clear and encrypting the
/// body.
pub fn ff_mov_cenc_avc_parse_nal_units<O>(
    ctx: &mut MovMuxCencContext,
    pb: &mut AVIOContext<O>,
    buf_in: &[u8],
) -> i32 {
    let end = buf_in.len();
    let mut ret = mov_cenc_start_packet(ctx);
    if ret != 0 {
        return ret;
    }

    let mut size: i32 = 0;
    let mut nal_start = ff_nal_find_startcode(buf_in, 0, end);
    loop {
        // while (nal_start < end && !*(nal_start++));
        while nal_start < end {
            let b = buf_in[nal_start];
            nal_start += 1;
            if b != 0 {
                break;
            }
        }
        if nal_start == end {
            break;
        }

        let nal_end = ff_nal_find_startcode(buf_in, nal_start, end);

        // The C code uses pointer differences; an empty NAL (nal_end ==
        // nal_start) gives a size of 0, a negative encrypt size (a no-op)
        // and a subsample length of -1 cast to uint32_t.
        let nal_len = nal_end - nal_start;
        pb.avio_wb32(nal_len as u32);
        pb.avio_w8(i32::from(buf_in[nal_start]));
        if nal_len > 1 {
            mov_cenc_write_encrypted(ctx, pb, &buf_in[nal_start + 1..nal_end]);
        }

        let _ = auxiliary_info_add_subsample(ctx, 5, nal_len.wrapping_sub(1) as u32);

        size = size.wrapping_add(4 + nal_len as i32);
        nal_start = nal_end;
    }

    ret = mov_cenc_end_packet(ctx);
    if ret != 0 {
        return ret;
    }

    size
}

/// `ff_mov_cenc_avc_write_nal_units()`: encrypt length-prefixed NAL units,
/// keeping the length field and the NAL header byte clear.
pub fn ff_mov_cenc_avc_write_nal_units<O>(
    ctx: &mut MovMuxCencContext,
    nal_length_size: i32,
    pb: &mut AVIOContext<O>,
    buf_in: &[u8],
) -> i32 {
    let mut buf_in = buf_in;
    let mut size = buf_in.len() as i32;

    let ret = mov_cenc_start_packet(ctx);
    if ret != 0 {
        return ret;
    }

    while size > 0 {
        // parse the nal size
        if size < nal_length_size + 1 {
            // "CENC-AVC: remaining size %d smaller than nal length+type %d"
            return -1;
        }

        let nls = nal_length_size as usize;
        pb.avio_write(&buf_in[..nls + 1]);

        let mut nalsize: i32 = 0;
        for j in 0..nls {
            nalsize = (nalsize << 8) | i32::from(buf_in[j]);
        }
        buf_in = &buf_in[nls..];
        size -= nal_length_size;

        // encrypt the nal body
        if nalsize <= 0 || nalsize > size {
            // "CENC-AVC: nal size %d remaining %d"
            return -1;
        }

        mov_cenc_write_encrypted(ctx, pb, &buf_in[1..nalsize as usize]);
        buf_in = &buf_in[nalsize as usize..];
        size -= nalsize;

        let _ =
            auxiliary_info_add_subsample(ctx, (nal_length_size + 1) as u16, (nalsize - 1) as u32);
    }

    mov_cenc_end_packet(ctx)
}

// ---------------------------------------------------------------------------
// AV1
// ---------------------------------------------------------------------------

/// `AV1RawTileGroup` view for the CENC writer: the tile group header bytes
/// (`data`) and the tile data that follows it, both relative to the unit.
struct Av1TileGroup<'a> {
    data: &'a [u8],
    data_size: usize,
    tile_data: &'a [u8],
    tile_data_size: usize,
    tg_start: u32,
    tg_end: u32,
}

/// `write_tiles()`: encrypt the tile data of one frame, keeping the frame and
/// tile-group headers clear.
#[allow(clippy::too_many_arguments)]
fn write_tiles<O>(
    ctx: &mut MovMuxCencContext,
    pb: &mut AVIOContext<O>,
    type_: u8,
    frame_header: &crate::av1_cbs::FrameHeader,
    fh_data: &[u8],
    mut fh_data_size: usize,
    tile_group: &Av1TileGroup<'_>,
) -> i32 {
    let mut tgh_data_size = tile_group.data_size;
    let cur_tile_num = i32::from(frame_header.tile_cols) * i32::from(frame_header.tile_rows);
    let mut total: i32;

    // Get the Frame Header size
    if type_ == AV1_OBU_FRAME {
        fh_data_size = fh_data_size.wrapping_sub(tgh_data_size);
    }
    // Get the Tile Group Header size
    tgh_data_size = tgh_data_size.wrapping_sub(tile_group.tile_data_size);

    if ctx.tile_num < cur_tile_num {
        // av_reallocp_array(): keep the existing entries, grow to tile_num.
        ctx.tile_group_sizes
            .resize(cur_tile_num as usize, MovMuxCencAV1TGInfo::default());
    }
    ctx.tile_num = cur_tile_num;

    total = fh_data_size.wrapping_add(tgh_data_size) as i32;
    ctx.clear_bytes = ctx.clear_bytes.wrapping_add(total as u32);

    let gb = tile_group.tile_data;
    let mut gb_pos = 0usize;

    // Build a table with block sizes for encrypted bytes and clear bytes
    let mut tile_num = tile_group.tg_start;
    while tile_num <= tile_group.tg_end {
        if tile_num == tile_group.tg_end {
            let tile_size = (gb.len() - gb_pos) as u32;
            let encrypted_bytes = tile_size & !0xF;
            ctx.clear_bytes = ctx.clear_bytes.wrapping_add(tile_size & 0xF);

            ctx.tile_group_sizes[tile_num as usize].encrypted_bytes = encrypted_bytes;
            ctx.tile_group_sizes[tile_num as usize].aux_clear_bytes = if encrypted_bytes != 0 {
                ctx.clear_bytes
            } else {
                0
            };
            ctx.tile_group_sizes[tile_num as usize].write_clear_bytes = tile_size & 0xF;

            if encrypted_bytes != 0 {
                ctx.clear_bytes = 0;
            }
            total = total.wrapping_add(tile_size as i32);

            break;
        }

        let tile_size_bytes = u32::from(frame_header.tile_size_bytes_minus1) + 1;
        if ((gb.len() - gb_pos) as u32) < tile_size_bytes {
            return AVERROR_INVALIDDATA;
        }

        let mut size: u32 = 0;
        for i in 0..tile_size_bytes {
            size |= u32::from(gb[gb_pos]) << (8 * i);
            gb_pos += 1;
        }
        if ((gb.len() - gb_pos) as u32) <= size {
            return AVERROR_INVALIDDATA;
        }
        let tile_size = size + 1;

        // The spec requires encrypted bytes to be in blocks multiple of 16
        let encrypted_bytes = tile_size & !0xF;
        ctx.clear_bytes = ctx
            .clear_bytes
            .wrapping_add((tile_size & 0xF).wrapping_add(tile_size_bytes));

        ctx.tile_group_sizes[tile_num as usize].encrypted_bytes = encrypted_bytes;
        ctx.tile_group_sizes[tile_num as usize].aux_clear_bytes = if encrypted_bytes != 0 {
            ctx.clear_bytes
        } else {
            0
        };
        ctx.tile_group_sizes[tile_num as usize].write_clear_bytes =
            (tile_size & 0xF).wrapping_add(tile_size_bytes);

        if encrypted_bytes != 0 {
            ctx.clear_bytes = 0;
        }

        total = total.wrapping_add((tile_size.wrapping_add(tile_size_bytes)) as i32);
        gb_pos += tile_size as usize;

        tile_num += 1;
    }

    let mut gb_pos = 0usize;

    pb.avio_write(&fh_data[..fh_data_size]);
    pb.avio_write(&tile_group.data[..tgh_data_size]);

    let mut tile_num = tile_group.tg_start;
    while tile_num <= tile_group.tg_end {
        let sizes = ctx.tile_group_sizes[tile_num as usize];

        let n = sizes.write_clear_bytes as usize;
        pb.avio_write(&gb[gb_pos..gb_pos + n]);
        gb_pos += n;
        let n = sizes.encrypted_bytes as usize;
        mov_cenc_write_encrypted(ctx, pb, &gb[gb_pos..gb_pos + n]);
        gb_pos += n;
        if sizes.encrypted_bytes != 0 {
            let mut clear_bytes = sizes.aux_clear_bytes;
            if clear_bytes > u32::from(u16::MAX) {
                let _ = auxiliary_info_add_subsample(ctx, u16::MAX, 0);
                clear_bytes -= u32::from(u16::MAX);
            }
            let _ = auxiliary_info_add_subsample(ctx, clear_bytes as u16, sizes.encrypted_bytes);
        }

        tile_num += 1;
    }

    total
}

/// `decompose_unit_types[]` (`movenccenc.c`): the OBU types whose content is
/// parsed by the CBS.
const DECOMPOSE_UNIT_TYPES: [u8; 5] = [
    AV1_OBU_TEMPORAL_DELIMITER,
    AV1_OBU_SEQUENCE_HEADER,
    AV1_OBU_FRAME_HEADER,
    AV1_OBU_TILE_GROUP,
    AV1_OBU_FRAME,
];

/// `ff_lavf_cbs_read_packet()`: split a packet into OBUs and read the content
/// of the decomposed unit types (the others stay opaque, as in C).
fn av1_read_packet(ctx: &mut MovMuxCencContext, data: &[u8]) -> Result<(), i32> {
    let units = split_fragment(data, false)?;
    let mut infos = Vec::with_capacity(units.len());
    {
        let cbc = ctx.cbc.as_mut().ok_or(AVERROR_INVALIDDATA)?;
        for unit in &units {
            let parsed = DECOMPOSE_UNIT_TYPES.contains(&unit.type_);
            if parsed {
                cbc.read_unit(unit)?;
            }
            infos.push(if parsed {
                let frame = matches!(unit.type_, AV1_OBU_FRAME_HEADER | AV1_OBU_FRAME)
                    .then(|| cbc.frame.clone());
                Av1UnitInfo {
                    frame,
                    show_existing_frame: cbc.frame.show_existing_frame != 0,
                    tile_group_start: cbc.tile_group_start,
                    tile_group_size: cbc.tile_group_size,
                    tile_data_start: cbc.tile_data_start,
                    tile_data_size: cbc.tile_data_size,
                    tg_start: cbc.last_tile_group.tg_start,
                    tg_end: cbc.last_tile_group.tg_end,
                }
            } else {
                Av1UnitInfo::default()
            });
        }
    }
    ctx.temporal_unit = units;
    ctx.temporal_unit_info = infos;
    Ok(())
}

/// `ff_mov_cenc_av1_write_obus()`: encrypt the tile data of a temporal unit.
pub fn ff_mov_cenc_av1_write_obus<O>(
    ctx: &mut MovMuxCencContext,
    pb: &mut AVIOContext<O>,
    pkt: &rustmpeg_util::frame::AVPacket,
) -> i32 {
    let mut out_size: i32 = 0;
    let mut ret;

    ret = mov_cenc_start_packet(ctx);
    if ret != 0 {
        return ret;
    }

    if let Err(e) = av1_read_packet(ctx, pkt.data()) {
        // "CENC-AV1: Failed to parse temporal unit."
        return e;
    }

    if !ctx.cbc.as_ref().is_some_and(|c| c.have_seq) {
        // "CENC-AV1: No sequence header available"
        return AVERROR_INVALIDDATA;
    }

    // The C keeps a pointer to the last parsed frame header content across
    // units; a clone reproduces that lifetime (the content is immutable).
    let mut frame_header: Option<crate::av1_cbs::FrameHeader> = None;
    // The C variables are function-scoped, so a standalone TILE_GROUP reuses
    // the values left by the previous FRAME_HEADER/FRAME unit.
    let mut fh_data: &[u8] = &[];
    let mut fh_data_size: usize = 0;

    // ff_lavf_cbs_fragment_reset() at the end: the units are consumed here.
    let units = core::mem::take(&mut ctx.temporal_unit);
    let unit_infos = core::mem::take(&mut ctx.temporal_unit_info);

    'units: for (unit, info) in units.iter().zip(&unit_infos) {
        match unit.type_ {
            AV1_OBU_FRAME_HEADER => {
                if !info.show_existing_frame {
                    frame_header = info.frame.clone();
                    fh_data = &unit.raw;
                    fh_data_size = unit.raw.len();
                    continue 'units;
                }
                // av_fallthrough to the SEQUENCE_HEADER/METADATA case
                pb.avio_write(&unit.raw);
                ctx.clear_bytes = ctx.clear_bytes.wrapping_add(unit.raw.len() as u32);
                out_size = out_size.wrapping_add(unit.raw.len() as i32);
            }
            AV1_OBU_SEQUENCE_HEADER | AV1_OBU_METADATA => {
                pb.avio_write(&unit.raw);
                ctx.clear_bytes = ctx.clear_bytes.wrapping_add(unit.raw.len() as u32);
                out_size = out_size.wrapping_add(unit.raw.len() as i32);
            }
            AV1_OBU_FRAME | AV1_OBU_TILE_GROUP => {
                if unit.type_ == AV1_OBU_FRAME {
                    frame_header = info.frame.clone();
                    fh_data = &unit.raw;
                    fh_data_size = unit.raw.len();
                }

                let Some(header) = frame_header.as_ref() else {
                    return AVERROR_INVALIDDATA;
                };
                let tile_group = Av1TileGroup {
                    data: &unit.raw[info.tile_group_start..],
                    data_size: info.tile_group_size,
                    tile_data: &unit.raw[info.tile_data_start..],
                    tile_data_size: info.tile_data_size,
                    tg_start: info.tg_start,
                    tg_end: info.tg_end,
                };

                ret = write_tiles(
                    ctx,
                    pb,
                    unit.type_,
                    header,
                    fh_data,
                    fh_data_size,
                    &tile_group,
                );
                if ret < 0 {
                    // "CENC-AV1: Failed to write tiles"
                    return ret;
                }
                debug_assert_eq!(ret, unit.raw.len() as i32);
                out_size = out_size.wrapping_add(unit.raw.len() as i32);
                frame_header = None;
            }
            _ => {}
        }
    }

    if ctx.clear_bytes != 0 {
        let clear = ctx.clear_bytes;
        let _ = auxiliary_info_add_subsample(ctx, clear as u16, 0);
    }
    ctx.clear_bytes = 0;

    ret = mov_cenc_end_packet(ctx);
    if ret != 0 {
        return AVERROR_INVALIDDATA;
    }

    out_size
}

// ---------------------------------------------------------------------------
// Atoms
// ---------------------------------------------------------------------------

/// `update_size()`: patch a box size field.
fn update_size<O>(pb: &mut AVIOContext<O>, pos: i64) -> i64 {
    let curpos = pb.avio_tell();
    pb.avio_seek(pos, SEEK_SET);
    pb.avio_wb32((curpos - pos) as u32); // rewrite size
    pb.avio_seek(curpos, SEEK_SET);

    curpos - pos
}

/// `ffio_wfourcc()`: write a fourcc as four big-endian bytes.
fn ffio_wfourcc<O>(pb: &mut AVIOContext<O>, tag: &[u8; 4]) {
    pb.avio_write(tag);
}

/// `mov_cenc_write_senc_tag()`: the sample encryption box.
fn mov_cenc_write_senc_tag<O>(
    ctx: &mut MovMuxCencContext,
    pb: &mut AVIOContext<O>,
    auxiliary_info_offset: &mut i64,
) -> i32 {
    let pos = pb.avio_tell();

    pb.avio_wb32(0); // size
    ffio_wfourcc(pb, b"senc");
    pb.avio_wb32(if ctx.use_subsamples != 0 { 0x02 } else { 0 }); // version & flags
    pb.avio_wb32(ctx.auxiliary_info_entries); // entry count
    *auxiliary_info_offset = pb.avio_tell();
    pb.avio_write(&ctx.auxiliary_info[..ctx.auxiliary_info_size]);
    update_size(pb, pos) as i32
}

/// `mov_cenc_write_saio_tag()`.
fn mov_cenc_write_saio_tag<O>(pb: &mut AVIOContext<O>, auxiliary_info_offset: i64) -> i32 {
    let pos = pb.avio_tell();

    pb.avio_wb32(0); // size
    ffio_wfourcc(pb, b"saio");
    let version = u8::from(auxiliary_info_offset > 0xffff_ffff);
    pb.avio_w8(i32::from(version));
    pb.avio_wb24(0); // flags
    pb.avio_wb32(1); // entry count
    if version != 0 {
        pb.avio_wb64(auxiliary_info_offset as u64);
    } else {
        pb.avio_wb32(auxiliary_info_offset as u32);
    }
    update_size(pb, pos) as i32
}

/// `mov_cenc_write_saiz_tag()`.
fn mov_cenc_write_saiz_tag<O>(ctx: &mut MovMuxCencContext, pb: &mut AVIOContext<O>) -> i32 {
    let pos = pb.avio_tell();
    pb.avio_wb32(0); // size
    ffio_wfourcc(pb, b"saiz");
    pb.avio_wb32(0); // version & flags
    pb.avio_w8(if ctx.use_subsamples != 0 {
        0
    } else {
        AES_CTR_IV_SIZE as i32
    }); // default size
    pb.avio_wb32(ctx.auxiliary_info_entries); // entry count
    if ctx.use_subsamples != 0 {
        let n = ctx
            .auxiliary_info_entries
            .min(ctx.auxiliary_info_sizes.len() as u32) as usize;
        pb.avio_write(&ctx.auxiliary_info_sizes[..n]);
    }
    update_size(pb, pos) as i32
}

/// `ff_mov_cenc_write_stbl_atoms()`: write `senc`, `saio` and `saiz`.
pub fn ff_mov_cenc_write_stbl_atoms<O>(
    ctx: &mut MovMuxCencContext,
    pb: &mut AVIOContext<O>,
    moof_offset: i64,
) {
    let mut auxiliary_info_offset: i64 = 0;

    mov_cenc_write_senc_tag(ctx, pb, &mut auxiliary_info_offset);
    mov_cenc_write_saio_tag(pb, auxiliary_info_offset - moof_offset);
    mov_cenc_write_saiz_tag(ctx, pb);
}

/// `mov_cenc_write_schi_tag()`.
fn mov_cenc_write_schi_tag<O>(pb: &mut AVIOContext<O>, kid: &[u8; CENC_KID_SIZE]) -> i32 {
    let pos = pb.avio_tell();
    pb.avio_wb32(0); // size
    ffio_wfourcc(pb, b"schi");

    pb.avio_wb32(32); // size
    ffio_wfourcc(pb, b"tenc");
    pb.avio_wb32(0); // version & flags
    pb.avio_wb24(1); // is encrypted
    pb.avio_w8(AES_CTR_IV_SIZE as i32); // iv size
    pb.avio_write(kid);

    update_size(pb, pos) as i32
}

/// `ff_mov_cenc_write_sinf_tag()`: the protection scheme info box.
///
/// `track` only supplies `track->tag`, so the tag is passed directly.
pub fn ff_mov_cenc_write_sinf_tag<O>(
    track_tag: u32,
    pb: &mut AVIOContext<O>,
    kid: &[u8; CENC_KID_SIZE],
) -> i32 {
    let pos = pb.avio_tell();
    pb.avio_wb32(0); // size
    ffio_wfourcc(pb, b"sinf");

    // frma
    pb.avio_wb32(12); // size
    ffio_wfourcc(pb, b"frma");
    pb.avio_wl32(track_tag);

    // schm
    pb.avio_wb32(20); // size
    ffio_wfourcc(pb, b"schm");
    pb.avio_wb32(0); // version & flags
    ffio_wfourcc(pb, b"cenc"); // scheme type
    pb.avio_wb32(0x10000); // scheme version

    // schi
    mov_cenc_write_schi_tag(pb, kid);

    update_size(pb, pos) as i32
}

// ---------------------------------------------------------------------------
// Context lifetime
// ---------------------------------------------------------------------------

/// `ff_mov_cenc_init()`: initialize a CENC context.
///
/// `encryption_key` must have `AES_CTR_KEY_SIZE` bytes. Without `bitexact`
/// the IV is the upstream random stand-in (non-reproducible).
///
/// # Panics
///
/// Panics if the context has no AES-CTR state after a successful
/// allocation (cannot happen: the state is stored before returning).
pub fn ff_mov_cenc_init(
    ctx: &mut MovMuxCencContext,
    encryption_key: &[u8],
    use_subsamples: i32,
    codec_id: i32,
    bitexact: i32,
) -> i32 {
    let Some(mut aes_ctr) = av_aes_ctr_alloc() else {
        return ENOMEM;
    };
    let ret = av_aes_ctr_init(&mut aes_ctr, encryption_key);
    ctx.aes_ctr = Some(aes_ctr);
    if ret != 0 {
        return ret;
    }

    if bitexact == 0 {
        av_aes_ctr_set_random_iv(ctx.aes_ctr.as_mut().expect("aes_ctr initialized"));
    }

    ctx.use_subsamples = use_subsamples;

    if codec_id == AV_CODEC_ID_AV1 {
        // ff_lavf_cbs_init(&ctx->cbc, codec_id, NULL): the local AV1 CBS.
        ctx.cbc = Some(Av1Cbs::default());
    }

    0
}

/// `ff_mov_cenc_flush()`: clear the per-fragment auxiliary info.
pub fn ff_mov_cenc_flush(ctx: &mut MovMuxCencContext) {
    ctx.auxiliary_info_entries = 0;
    ctx.auxiliary_info_size = 0;
}

/// `ff_mov_cenc_free()`: release everything held by the context.
pub fn ff_mov_cenc_free(ctx: &mut MovMuxCencContext) {
    ctx.aes_ctr = None;
    ctx.auxiliary_info = Vec::new();
    ctx.auxiliary_info_size = 0;
    ctx.auxiliary_info_alloc_size = 0;
    ctx.auxiliary_info_sizes = Vec::new();
    ctx.auxiliary_info_sizes_alloc_size = 0;
    ctx.tile_group_sizes = Vec::new();
    ctx.temporal_unit = Vec::new();
    ctx.temporal_unit_info = Vec::new();
    ctx.cbc = None;
}
