#!/usr/bin/env python3
"""Generate av1_oracle.c: a deterministic C-harness oracle for
libavformat/av1.c (FFmpeg release/9.1, commit 08fe207).

The harness embeds every input as a C array, calls the *real* functions
from the release/9.1 static libs (libavformat.a / libavcodec.a /
libavutil.a, built --disable-asm) and dumps a line-oriented transcript:

    CASE <name>
    INPUT <hex>
    FILTER <ret> <hex|->
    FILTER_BUF <ret> <size> <offset> <hex|->
    SEQ <ret> <13 fields>
    AV1C0 <ret> <hex|->
    AV1C1 <ret> <hex|->
    END

The Rust oracle test replays INPUT through the port and compares every
line.  Real AV1 streams come from the workspace fixtures
(crates/rustmpeg-codecs-video/tests/av1/av1_*_pkts.hex, produced by
libaom-av1 under FFmpeg 9.1) and from oracle_raw_av1dec.rs (ONE_OBU /
TWO_OBU).  Hand-built OBUs / sequence headers cover the branches the real
streams do not (profiles 1/2, monochrome, sRGB, reduced headers,
decoder model, operating points, error paths).
"""
import os
import re
import struct

ROOT = "/workspaces/rustmpeg"
OUT = "/tmp/opencode/av1_oracle/av1_oracle.c"

# ---------------------------------------------------------------------------
# bit writer for AV1 sequence headers (mirrors parse_sequence_header reads)
# ---------------------------------------------------------------------------

class BW:
    def __init__(self):
        self.bits = []
    def put(self, n, v):
        assert v >= 0 and (n == 0 or v < (1 << n)), (n, v)
        for i in range(n - 1, -1, -1):
            self.bits.append((v >> i) & 1)
    def uvlc(self, v):
        # universal variable-length code: leading zeros then value+1
        x = v + 1
        n = x.bit_length()
        self.put(n - 1, 0)
        self.put(n, x)
    def payload(self):
        # trailing_one_bit + zero padding to the byte boundary
        self.bits.append(1)
        while len(self.bits) % 8:
            self.bits.append(0)
        out = bytearray()
        for i in range(0, len(self.bits), 8):
            b = 0
            for bit in self.bits[i:i+8]:
                b = (b << 1) | bit
            out.append(b)
        return bytes(out)

def seq_header(profile=0, reduced=False, level=8, tier=0,
               timing=False, equal_pi=False, num_ticks=0,
               decoder_model=False, bdl=0,
               initial_display_delay=False, ops=None,
               fwb=6, fhb=6, max_w=64, max_h=64,
               frame_id=False, use_128=False, filter_intra=False,
               intra_edge=False,
               interintra=False, masked=False, warped=False, dual_filter=False,
               order_hint=False, jnt_comp=False, ref_frame_mvs=False,
               seq_choose_sct=False, seq_force_sct=0,
               seq_choose_imv=False, seq_force_imv=0,
               ohb=0,
               superres=False, cdef=False, restoration=False,
               high_bitdepth=False, twelve_bit=False, monochrome=False,
               color_desc=False, primaries=2, trc=2, matrix=2,
               color_range=0, chroma_pos=0, separate_uv_delta_q=0,
               film_grain=False, extra_bit=False, prof_csx=1, prof_csy=1):
    bw = BW()
    bw.put(3, profile)
    bw.put(1, 0)  # still_picture
    bw.put(1, 1 if reduced else 0)
    if reduced:
        bw.put(5, level)
    else:
        bw.put(1, 1 if timing else 0)
        if timing:
            bw.put(32, 1)   # num_units_in_display_tick
            bw.put(32, 25)  # time_scale
            bw.put(1, 1 if equal_pi else 0)
            if equal_pi:
                bw.uvlc(num_ticks)
            bw.put(1, 1 if decoder_model else 0)
            if decoder_model:
                bw.put(5, bdl)
                bw.put(32, 1)  # num_units_in_decoding_tick
                bw.put(10, 0)  # buffer_removal(5) + frame_presentation(5)
        bw.put(1, 1 if initial_display_delay else 0)
        ops = ops if ops is not None else [{}]
        bw.put(5, len(ops) - 1)
        for op in ops:
            bw.put(12, op.get("idc", 0))
            lvl = op.get("level", level)
            bw.put(5, lvl)
            if lvl > 7:
                bw.put(1, op.get("tier", tier))
            if decoder_model:
                if op.get("dm", False):
                    bw.put(1, 1)  # decoder_model_present_for_this_op
                    bw.put(bdl + 1, op.get("dbd", 0))
                    bw.put(bdl + 1, op.get("ebd", 0))
                    bw.put(1, op.get("low_delay", 0))
                else:
                    bw.put(1, 0)
            if initial_display_delay:
                if op.get("idd", False):
                    bw.put(1, 1)
                    bw.put(4, op.get("idd_minus_1", 0))
                else:
                    bw.put(1, 0)
    bw.put(4, fwb - 1)
    bw.put(4, fhb - 1)
    bw.put(fwb, max_w - 1)
    bw.put(fhb, max_h - 1)
    if not reduced:
        bw.put(1, 1 if frame_id else 0)
        if frame_id:
            bw.put(7, 0)
    bw.put(1, 1 if use_128 else 0)
    bw.put(1, 1 if filter_intra else 0)
    bw.put(1, 1 if intra_edge else 0)
    if not reduced:
        bw.put(1, 1 if interintra else 0)
        bw.put(1, 1 if masked else 0)
        bw.put(1, 1 if warped else 0)
        bw.put(1, 1 if dual_filter else 0)
        bw.put(1, 1 if order_hint else 0)
        if order_hint:
            bw.put(1, 1 if jnt_comp else 0)
            bw.put(1, 1 if ref_frame_mvs else 0)
        bw.put(1, 1 if seq_choose_sct else 0)
        if not seq_choose_sct:
            bw.put(1, seq_force_sct)
        force_sct = 2 if seq_choose_sct else seq_force_sct
        if force_sct:
            bw.put(1, 1 if seq_choose_imv else 0)
            if not seq_choose_imv:
                bw.put(1, seq_force_imv)
        if order_hint:
            bw.put(3, ohb)
    bw.put(1, 1 if superres else 0)
    bw.put(1, 1 if cdef else 0)
    bw.put(1, 1 if restoration else 0)
    # ---- color_config (mirrors parse_color_config branch for branch) ----
    bw.put(1, 1 if high_bitdepth else 0)
    if profile == 2 and high_bitdepth:
        bw.put(1, 1 if twelve_bit else 0)
    if profile != 1:
        bw.put(1, 1 if monochrome else 0)
    bw.put(1, 1 if color_desc else 0)
    if color_desc:
        bw.put(8, primaries); bw.put(8, trc); bw.put(8, matrix)
    if monochrome:
        # parse_color_config returns early: NO separate_uv_delta_q bit.
        bw.put(1, color_range)
    else:
        if primaries == 1 and trc == 13 and matrix == 0:
            pass  # sRGB: no color_range read, csx=csy=0, no chroma_sample_position
        else:
            bw.put(1, color_range)
            if profile == 0:
                csx = csy = 1
            elif profile == 1:
                csx = csy = 0
            else:
                if twelve_bit:
                    csx = prof_csx
                    bw.put(1, csx)
                    if csx:
                        csy = prof_csy
                        bw.put(1, csy)
                    else:
                        csy = 0
                else:
                    csx, csy = 1, 0
            if csx and csy:
                bw.put(2, chroma_pos)
        bw.put(1, separate_uv_delta_q)
    bw.put(1, 1 if film_grain else 0)
    if extra_bit:
        bw.put(1, 0)  # extra bit -> get_bits_left() != 0 -> INVALIDDATA
    return bw.payload()

def seq_obu(payload, **kw):
    return obu(1, payload, **kw)

def obu(type_, payload, has_size=True, ext=None):
    b = (type_ << 3) | (0x04 if ext is not None else 0) | (0x02 if has_size else 0)
    out = bytearray([b])
    if ext is not None:
        t, s = ext
        out.append((t << 5) | (s << 3))
    if has_size:
        n = len(payload)
        while True:
            byte = n & 0x7F
            n >>= 7
            if n:
                byte |= 0x80
            out.append(byte)
            if not n:
                break
    out.extend(payload)
    return bytes(out)

def cat(*parts):
    out = bytearray()
    for p in parts:
        out.extend(p)
    return bytes(out)

# ---------------------------------------------------------------------------
# real fixtures
# ---------------------------------------------------------------------------

def read_hex_lines(path):
    return [bytes.fromhex(l.strip()) for l in open(path) if l.strip()]

def const_hex(path, name):
    src = open(path).read()
    m = re.search(name + r': &str = "([0-9a-f]+)"', src)
    return bytes.fromhex(m.group(1))

def build_cases():
    cases = []  # (name, bytes)

    # ---- hand-built OBU streams ----
    td      = obu(2, b"")
    seq1    = obu(1, b"\xAA")
    frame1  = obu(6, b"\xBB")
    pad1    = obu(15, b"\xCC")
    frame2  = obu(6, b"\xDD")
    meta1   = obu(5, b"\xEE")
    red1    = obu(7, b"\x11")
    tl1     = obu(8, b"\x22")
    fh1     = obu(3, b"\x33")
    tg1     = obu(4, b"\x44")

    cases.append(("empty", b""))
    cases.append(("td_only", td))
    cases.append(("seq_only", seq1))
    cases.append(("td_seq_frame", cat(td, seq1, frame1)))
    cases.append(("td_seq_frame_pad", cat(td, seq1, frame1, pad1)))
    cases.append(("td_seq_frame_pad_frame", cat(td, seq1, frame1, pad1, frame2)))
    cases.append(("td_pad", cat(td, pad1)))
    cases.append(("pad_only", pad1))
    cases.append(("meta_seq_meta", cat(meta1, seq1, meta1)))
    cases.append(("seq_meta_seq", cat(seq1, meta1, seq1)))
    cases.append(("seq_zero_size", obu(1, b"", has_size=True)))
    cases.append(("meta_zero_size", obu(5, b"", has_size=True)))
    cases.append(("no_seq", cat(td, frame1)))
    cases.append(("ext_header", obu(1, b"\xAA", ext=(7, 3))))
    cases.append(("ext_header_frame", cat(obu(6, b"\xBB", ext=(1, 2)), seq1)))
    cases.append(("no_size_flag", obu(1, b"\xAA\xBB", has_size=False)))
    cases.append(("no_size_flag_td", cat(obu(2, b"", has_size=False), seq1)))
    cases.append(("forbidden", b"\x80\x00"))
    cases.append(("forbidden_only", b"\x80"))
    cases.append(("trunc_leb", b"\x0A" + b"\xFF" * 9))
    cases.append(("leb8_ext_zero", b"\x0E\x00" + b"\x80" * 8))
    cases.append(("size_past", b"\x0A\x05\x00"))
    cases.append(("redundant", cat(red1, seq1, frame1)))
    cases.append(("tile_list", cat(tl1, seq1, frame1)))
    cases.append(("fh_tg_seq", cat(fh1, tg1, seq1)))
    cases.append(("mixed", cat(td, meta1, seq1, fh1, tg1, pad1, red1, frame1)))
    cases.append(("seq_2byte_payload", obu(1, b"\x00\x00")))
    cases.append(("seq_zero_payload", obu(1, b"\x00")))
    cases.append(("seq_ff_payload", obu(1, b"\xFF")))
    cases.append(("td_ext", obu(2, b"", ext=(0, 0))))
    cases.append(("large_payload", obu(1, bytes(range(256)) * 2)))

    # ---- real AV1 streams (libaom-av1, FFmpeg 9.1 fixtures) ----
    kf = read_hex_lines(f"{ROOT}/crates/rustmpeg-codecs-video/tests/av1/av1_kf_pkts.hex")
    ten = read_hex_lines(f"{ROOT}/crates/rustmpeg-codecs-video/tests/av1/av1_10bit_pkts.hex")
    g5 = read_hex_lines(f"{ROOT}/crates/rustmpeg-codecs-video/tests/av1/av1_g5_pkts.hex")
    odd = read_hex_lines(f"{ROOT}/crates/rustmpeg-codecs-video/tests/av1/av1_odd_pkts.hex")
    one = const_hex(f"{ROOT}/crates/rustmpeg-formats-raw/tests/oracle_raw_av1dec.rs", "ONE_OBU")
    two = const_hex(f"{ROOT}/crates/rustmpeg-formats-raw/tests/oracle_raw_av1dec.rs", "TWO_OBU")

    cases.append(("kf_pkt0", kf[0]))
    cases.append(("kf_all", cat(*kf)))
    cases.append(("kf_pkt0_pkt1", cat(kf[0], kf[1])))
    cases.append(("tenbit_pkt0", ten[0]))
    cases.append(("tenbit_all", cat(*ten)))
    cases.append(("g5_pkt0", g5[0]))
    cases.append(("g5_pkt0_pkt1", cat(g5[0], g5[1])))
    cases.append(("g5_all", cat(*g5)))
    cases.append(("odd_pkt0", odd[0]))
    cases.append(("odd_all", cat(*odd)))
    cases.append(("one_obu", one))
    cases.append(("two_obu", two))

    # ---- hand-built sequence headers (all parse_color_config branches) ----
    seqs = {
        "seq_main_8bit":      dict(profile=0),
        "seq_main_10bit":     dict(profile=0, high_bitdepth=True),
        "seq_main_mono":      dict(profile=0, monochrome=True),
        "seq_main_mono10":    dict(profile=0, high_bitdepth=True, monochrome=True),
        "seq_high_8bit":      dict(profile=1),
        "seq_high_10bit":     dict(profile=1, high_bitdepth=True),
        "seq_high_10bit_b":   dict(profile=1, high_bitdepth=True, fwb=9, fhb=8, max_w=320, max_h=240),
        "seq_prof_8bit":      dict(profile=2),
        "seq_prof_10bit":     dict(profile=2, high_bitdepth=True),
        "seq_prof_12bit_420": dict(profile=2, high_bitdepth=True, twelve_bit=True),
        "seq_prof_12bit_422": dict(profile=2, high_bitdepth=True, twelve_bit=True, prof_csx=1, prof_csy=0),
        "seq_prof_12bit_444": dict(profile=2, high_bitdepth=True, twelve_bit=True, prof_csx=0, prof_csy=0),
        "seq_prof_12bit_mono":dict(profile=2, high_bitdepth=True, twelve_bit=True, monochrome=True),
        "seq_srgb":           dict(profile=0, color_desc=True, primaries=1, trc=13, matrix=0),
        "seq_srgb_high":      dict(profile=1, color_desc=True, primaries=1, trc=13, matrix=0),
        "seq_color_desc":     dict(profile=0, color_desc=True, primaries=2, trc=2, matrix=2),
        "seq_color_desc_bt709": dict(profile=0, color_desc=True, primaries=1, trc=1, matrix=1),
        "seq_reduced":        dict(reduced=True, level=12),
        "seq_reduced_high":   dict(profile=1, reduced=True, level=20),
        "seq_timing":         dict(timing=True, equal_pi=True, num_ticks=2),
        "seq_timing_dm":      dict(timing=True, equal_pi=True, num_ticks=0,
                                   decoder_model=True, bdl=3),
        "seq_ops":            dict(initial_display_delay=True,
                                   ops=[{"idc": 1, "level": 8, "idd": True, "idd_minus_1": 3},
                                        {"idc": 2, "level": 12, "tier": 1},
                                        {"idc": 0, "level": 4}]),
        "seq_ops_dm":         dict(timing=True, decoder_model=True, bdl=2,
                                   initial_display_delay=True,
                                   ops=[{"idc": 0, "level": 9, "dm": True, "dbd": 1, "ebd": 2, "low_delay": 1, "idd": True, "idd_minus_1": 5},
                                        {"idc": 0, "level": 3, "dm": False, "idd": False}]),
        "seq_frame_id":       dict(frame_id=True),
        "seq_order_hint":     dict(order_hint=True, jnt_comp=True, ref_frame_mvs=True, ohb=5),
        "seq_sct_forced":     dict(seq_choose_sct=False, seq_force_sct=1,
                                   seq_choose_imv=False, seq_force_imv=1),
        "seq_sct_choose":     dict(seq_choose_sct=True, seq_choose_imv=True),
        "seq_flags":          dict(use_128=True, filter_intra=True, intra_edge=True,
                                   interintra=True, masked=True, warped=True, dual_filter=True,
                                   superres=True, cdef=True, restoration=True,
                                   separate_uv_delta_q=1, film_grain=True),
        "seq_dims":           dict(fwb=10, fhb=8, max_w=320, max_h=240),
        "seq_extra_bit":      dict(extra_bit=True),
        "seq_mono_film":      dict(monochrome=True, film_grain=True),
        "seq_mono_color_desc": dict(monochrome=True, color_desc=True, primaries=1, trc=1, matrix=1),
        "seq_prof_12bit_csp3": dict(profile=2, high_bitdepth=True, twelve_bit=True, chroma_pos=3),
        "seq_timing_epi0":    dict(timing=True, equal_pi=False),
        "seq_sct_choose_imv_forced": dict(seq_choose_sct=True, seq_choose_imv=False, seq_force_imv=1),
    }
    for name, kw in seqs.items():
        cases.append((name, seq_obu(seq_header(**kw))))

    # sequence header with a non-default operating point level > 7 but tier read
    cases.append(("seq_op_tier", seq_obu(seq_header(ops=[{"level": 15, "tier": 1}]))))
    # sequence header OBU variants: extension header / no size flag
    cases.append(("seq_ext", obu(1, seq_header(), ext=(2, 1))))
    cases.append(("seq_no_size", obu(1, seq_header(), has_size=False)))
    cases.append(("seq_ext_no_size", obu(1, seq_header(), ext=(0, 0), has_size=False)))

    # ---- av1C configuration records ----
    def av1c(profile=0, level=8, tier=0, bitdepth10=False, bitdepth12=False,
             mono=0, csx=1, csy=1, csp=0):
        b0 = 0x81
        b1 = (profile << 5) | level
        b2 = (tier << 7) | (bitdepth10 << 6) | (bitdepth12 << 5) | (mono << 4) | (csx << 3) | (csy << 2) | (csp << 0)
        return bytes([b0, b1, b2, 0x00])
    cases.append(("av1c_basic", av1c()))
    cases.append(("av1c_high10", av1c(profile=1, level=20, tier=1, bitdepth10=True, csx=0, csy=0)))
    cases.append(("av1c_prof12", av1c(profile=2, level=25, bitdepth10=True, bitdepth12=True, mono=1, csx=1, csy=1, csp=2)))
    cases.append(("av1c_mono", av1c(mono=1)))
    cases.append(("av1c_version2", bytes([0x82, 0x08, 0xCE, 0x00])))
    cases.append(("av1c_short", bytes([0x81, 0x00])))
    cases.append(("av1c_1byte", bytes([0x81])))
    cases.append(("av1c_plus_seq", cat(av1c(), seq1)))
    cases.append(("av1c_plus_td", cat(av1c(), td)))
    cases.append(("av1c_plus_bad", cat(av1c(), b"\x80\x00")))
    cases.append(("av1c_zero", bytes([0x81, 0x00, 0x00, 0x00])))

    # ---- sequences extracted from the real streams (first SEQ OBU) ----
    def first_seq(pkt):
        i = 0
        while i < len(pkt):
            t = (pkt[i] >> 3) & 0xF
            ext = (pkt[i] >> 2) & 1
            hs = (pkt[i] >> 1) & 1
            j = i + 1 + (1 if ext else 0)
            if hs:
                n = 0; shift = 0
                while True:
                    b = pkt[j]; j += 1
                    n |= (b & 0x7F) << shift; shift += 7
                    if not (b & 0x80):
                        break
            else:
                n = len(pkt) - j
            if t == 1:
                return pkt[i:j + n]
            i = j + n
        return b""
    for name, pkt in [("kf", kf[0]), ("tenbit", ten[0]), ("g5", g5[0]), ("odd", odd[0]),
                      ("one", one), ("two", two)]:
        s = first_seq(pkt)
        if s:
            cases.append((f"realseq_{name}", s))

    return cases

# ---------------------------------------------------------------------------
# C emission
# ---------------------------------------------------------------------------

def c_ident(name):
    return "case_" + re.sub(r"[^A-Za-z0-9]", "_", name)

def emit(cases):
    out = []
    out.append("""/*
 * av1_oracle.c - deterministic C-harness oracle for libavformat/av1.c
 * (FFmpeg release/9.1, commit 08fe207).  Generated by gen_cases.py.
 *
 * Build (against the release/9.1 static build, --disable-asm):
 *   gcc -O2 -fwrapv av1_oracle.c -I/home/vscode/ffmpeg9 \\
 *       -L/home/vscode/ffmpeg9-inst/lib \\
 *       -lavformat -lavcodec -lavutil -lm -latomic -lbz2 -lz -lcurl -lpthread \\
 *       -o av1_oracle
 *
 * Output: one CASE block per input (see gen_cases.py docstring).  Fully
 * deterministic: no time, no randomness, no network.
 */
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "libavformat/av1.h"
#include "libavformat/avio.h"
#include "libavcodec/av1.h"

typedef struct {
    const char *name;
    const uint8_t *data;
    int size;
} Case;

static void dump_hex(const uint8_t *p, int n)
{
    if (!p) {
        printf("-");
        return;
    }
    for (int i = 0; i < n; i++)
        printf("%02x", p[i]);
}

static void run_case(const Case *cs)
{
    printf("CASE %s\\n", cs->name);
    printf("INPUT ");
    dump_hex(cs->data, cs->size);
    printf("\\n");

    /* ff_av1_filter_obus */
    AVIOContext *pb = NULL;
    int ret = avio_open_dyn_buf(&pb);
    if (ret < 0) {
        printf("FILTER %d -\\n", ret);
    } else {
        ret = ff_av1_filter_obus(pb, cs->data, cs->size);
        uint8_t *out = NULL;
        int out_size = avio_close_dyn_buf(pb, &out);
        printf("FILTER %d ", ret);
        if (ret >= 0) {
            if (out_size != ret) {
                printf("SIZE_MISMATCH_%d ", out_size);
            }
            dump_hex(out, out_size);
        } else {
            printf("-");
        }
        printf("\\n");
        free(out);
    }

    /* ff_av1_filter_obus_buf */
    {
        uint8_t *fout = NULL;
        int fsize = cs->size;
        int foff = -12345;
        ret = ff_av1_filter_obus_buf(cs->data, &fout, &fsize, &foff);
        printf("FILTER_BUF %d %d %d ", ret, fsize, foff);
        if (ret >= 0) {
            dump_hex(fout + (foff >= 0 ? foff : 0), fsize);
        } else {
            printf("-");
        }
        printf("\\n");
        if (ret >= 0 && fout != cs->data)
            free(fout);
    }

    /* ff_av1_parse_seq_header (struct pre-filled with 0xAA to observe
     * exactly which fields the C writes on every path) */
    {
        AV1SequenceParameters seq;
        memset(&seq, 0xAA, sizeof(seq));
        ret = ff_av1_parse_seq_header(&seq, cs->data, cs->size);
        printf("SEQ %d %d %d %d %d %d %d %d %d %d %d %d %d %d\\n", ret,
               seq.profile, seq.level, seq.tier, seq.bitdepth, seq.monochrome,
               seq.chroma_subsampling_x, seq.chroma_subsampling_y,
               seq.chroma_sample_position, seq.color_description_present_flag,
               seq.color_primaries, seq.transfer_characteristics,
               seq.matrix_coefficients, seq.color_range);
    }

    /* ff_isom_write_av1c, write_seq_header = 0 then 1 */
    for (int wsh = 0; wsh < 2; wsh++) {
        AVIOContext *pb2 = NULL;
        avio_open_dyn_buf(&pb2);
        ret = ff_isom_write_av1c(pb2, cs->data, cs->size, wsh);
        uint8_t *out = NULL;
        int out_size = avio_close_dyn_buf(pb2, &out);
        printf("AV1C%d %d ", wsh, ret);
        if (ret >= 0)
            dump_hex(out, out_size);
        else
            printf("-");
        printf("\\n");
        free(out);
    }

    printf("END\\n");
}

int main(void)
{
    for (unsigned i = 0; i < sizeof(cases) / sizeof(cases[0]); i++)
        run_case(&cases[i]);
    return 0;
}
""")
    # data arrays + case table, inserted before main's cases reference.
    # Every input is followed by AV_INPUT_BUFFER_PADDING_SIZE (64) zero
    # bytes: the C bit readers overread past the logical size and the API
    # contract requires zero padding (real FFmpeg callers always provide
    # it).  Without this the C oracle would read adjacent .rodata.
    arrays = []
    table = []
    for name, data in cases:
        ident = c_ident(name)
        padded = data + b"\x00" * 64
        hexbytes = ", ".join(f"0x{b:02x}" for b in padded)
        arrays.append(f"static const uint8_t {ident}[] = {{ {hexbytes} }};")
        table.append(f'    {{ "{name}", {ident}, {len(data)} }},')
    # splice arrays + table into the source (before "int main")
    src = "\n".join(out)
    marker = "int main(void)"
    body = "\n".join(arrays) + "\n\nstatic const Case cases[] = {\n" + "\n".join(table) + "\n};\n\n"
    src = src.replace(marker, body + marker)
    return src

def main():
    cases = build_cases()
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    src = emit(cases)
    with open(OUT, "w") as f:
        f.write(src)
    print(f"wrote {OUT}: {len(cases)} cases, {len(src)} bytes")
    for name, data in cases:
        print(f"  {name:28s} {len(data):6d}")

if __name__ == "__main__":
    main()
