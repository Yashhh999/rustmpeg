#!/usr/bin/env python3
"""Generate the deterministic H.263 demuxer fixtures.

The fixtures are raw H.263 Annex-G-style byte streams (picture start codes,
temporal references, PTYPE headers and GOB headers) plus PRNG garbage.  They
are consumed by the C oracle harness (`harness.c`, which #includes the
verbatim `h263dec.c`) and by the Rust replay test
(`tests/oracle_raw_h263dec.rs`).

Run from this directory:  python3 gen_fixtures.py
"""
import os
import random

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "fixtures")


class BitWriter:
    """MSB-first bit writer (H.263 bit order)."""

    def __init__(self):
        self.bits = []

    def put(self, value, n):
        assert 0 <= value < (1 << n), (value, n)
        for i in range(n - 1, -1, -1):
            self.bits.append((value >> i) & 1)

    def nbits(self):
        return len(self.bits)

    def align(self):
        """Zero-pad to the next byte boundary (H.263 extra bits)."""
        while len(self.bits) % 8:
            self.bits.append(0)

    def to_bytes(self):
        bits = self.bits[:]
        while len(bits) % 8:
            bits.append(0)
        out = bytearray()
        for i in range(0, len(bits), 8):
            b = 0
            for j in range(8):
                b = (b << 1) | bits[i + j]
            out.append(b)
        return bytes(out)


def psc(bw, tr, fmt, pict=0, pb=0, qs=1, marker=1, hid=0, split=0,
        cam=0, freeze=0, longv=0, sac=0, obmc=0, cp=0):
    """H.263v1 picture header: PSC(22) TR(8) PTYPE."""
    bw.put(0x20, 22)      # picture start code (22-bit value 0x20)
    bw.put(tr, 8)         # temporal reference
    bw.put(marker, 1)     # PTYPE marker
    bw.put(hid, 1)        # H.263 id
    bw.put(split, 1)      # split screen
    bw.put(cam, 1)        # camera
    bw.put(freeze, 1)     # freeze picture release
    bw.put(fmt, 3)        # source format (src_fmt)
    bw.put(pict, 1)       # pict_type (0 = I, 1 = P)
    bw.put(longv, 1)      # long motion vectors
    bw.put(sac, 1)        # syntax-based arithmetic coding
    bw.put(obmc, 1)       # advanced prediction mode
    bw.put(pb, 1)         # PB frame
    bw.put(qs, 5)         # quantizer
    bw.put(cp, 1)         # continuous presence multipoint


def gob(bw, gn, gq=1, gfid=0):
    """H.263 GOB header: GSC(16 zeros + 1) GN(5) GFID(2) GQUANT(5)."""
    bw.put(0, 16)
    bw.put(1, 1)
    bw.put(gn, 5)
    bw.put(gfid, 2)
    bw.put(gq, 5)


def picture(tr, fmt, **kw):
    bw = BitWriter()
    psc(bw, tr, fmt, **kw)
    return bw.to_bytes()


def picture_gobs(tr, fmt, gns, **kw):
    bw = BitWriter()
    psc(bw, tr, fmt, **kw)
    bw.align()
    for gn in gns:
        bw.align()
        gob(bw, gn)
    return bw.to_bytes()


def pictures(seq):
    """seq: list of (tr, fmt, gns) tuples concatenated."""
    return b"".join(picture_gobs(tr, fmt, gns) for (tr, fmt, gns) in seq)


def write(cases, name, data):
    with open(os.path.join(OUT, name + ".bin"), "wb") as f:
        f.write(data)
    cases.append(name)


def main():
    os.makedirs(OUT, exist_ok=True)
    cases = []

    # ---- degenerate / edge sizes -------------------------------------
    write(cases, "empty", b"")
    write(cases, "one_byte_00", b"\x00")
    write(cases, "one_byte_ff", b"\xff")
    write(cases, "five_bytes_00", b"\x00" * 5)
    write(cases, "six_bytes_00", b"\x00" * 6)
    write(cases, "six_bytes_ff", b"\xff" * 6)
    write(cases, "all_00_64", b"\x00" * 64)
    write(cases, "all_ff_64", b"\xff" * 64)
    write(cases, "alt_00ff_64", b"\x00\xff" * 32)
    write(cases, "alt_ff00_64", b"\xff\x00" * 32)
    write(cases, "all_00_512", b"\x00" * 512)

    # ---- single picture headers (one PSC each) -----------------------
    write(cases, "psc_qcif_only", picture(0, 2))
    write(cases, "psc_cif_only", picture(0, 3))
    write(cases, "psc_subqcif_only", picture(0, 1))
    write(cases, "psc_4cif_only", picture(0, 4))
    write(cases, "psc_16cif_only", picture(0, 5))
    write(cases, "psc_fmt0", picture(0, 0))
    write(cases, "psc_fmt6", picture(0, 6))
    write(cases, "psc_fmt7", picture(0, 7))
    write(cases, "psc_bad_marker", picture(0, 2, marker=0))
    write(cases, "psc_bad_id", picture(0, 2, hid=1))
    write(cases, "psc_iframe_pb", picture(0, 2, pict=0, pb=1))
    write(cases, "psc_pframe", picture(0, 2, pict=1))
    write(cases, "psc_pframe_pb", picture(0, 2, pict=1, pb=1))
    write(cases, "psc_tr255", picture(255, 2))
    write(cases, "psc_qs31", picture(0, 2, qs=31))
    write(cases, "psc_longv_sac", picture(0, 2, longv=1, sac=1, obmc=1))
    write(cases, "psc_split_cam", picture(0, 2, split=1, cam=1, freeze=1, cp=1))

    # ---- scoring boundaries (PSC only, no GOBs) ----------------------
    # valid > 2*invalid + 2*res_change + 3  -> 50
    # valid > 2*invalid                     -> 25
    # otherwise                             -> 0
    write(cases, "score_1v0", pictures([(0, 2, [])]))
    write(cases, "score_2v0", pictures([(0, 2, []), (1, 2, [])]))
    write(cases, "score_3v0", pictures([(0, 2, []), (1, 2, []), (2, 2, [])]))
    write(cases, "score_4v0", pictures([(0, 2, []), (1, 2, []), (2, 2, []), (3, 2, [])]))
    write(cases, "score_5v0", pictures([(i, 2, []) for i in range(5)]))
    # 2 valid + 1 invalid (same TR) -> 2 > 2*1? no -> 0
    write(cases, "score_2v1", pictures([(0, 2, []), (1, 2, []), (1, 2, [])]))
    # 3 valid + 1 invalid -> 3 > 2 -> 25
    write(cases, "score_3v1", pictures([(0, 2, []), (1, 2, []), (2, 2, []), (2, 2, [])]))
    # 4 valid + 1 invalid -> 4 > 2+3? no -> 25
    write(cases, "score_4v1", pictures([(0, 2, []), (1, 2, []), (2, 2, []), (3, 2, []), (3, 2, [])]))
    # 5 valid + 1 invalid -> 5 > 2+3? no -> 25
    write(cases, "score_5v1", pictures([(0, 2, []), (1, 2, []), (2, 2, []), (3, 2, []), (4, 2, []), (4, 2, [])]))
    # 6 valid + 1 invalid -> 6 > 2+3 -> 50
    write(cases, "score_6v1", pictures([(i, 2, []) for i in range(6)] + [(5, 2, [])]))
    # res_change: 4 valid, 1 res_change -> 4 > 0+2+3? no -> 25
    write(cases, "score_rc4", pictures([(0, 2, []), (1, 3, []), (2, 2, []), (3, 3, [])]))
    # res_change: 6 valid, 3 res_change -> 6 > 0+6+3? no -> 25
    write(cases, "score_rc6", pictures([(0, 2, []), (1, 3, []), (2, 2, []), (3, 3, []), (4, 2, []), (5, 3, [])]))
    # res_change: 8 valid, 3 res_change -> 8 > 6+3? no -> 25
    write(cases, "score_rc8", pictures([(0, 2, []), (1, 3, []), (2, 2, []), (3, 3, []), (4, 2, []), (5, 3, []), (6, 2, []), (7, 3, [])]))
    # res_change: 9 valid, 3 res_change -> 9 > 6+3 -> 50
    write(cases, "score_rc9", pictures([(0, 2, []), (1, 3, []), (2, 2, []), (3, 3, []), (4, 2, []), (5, 3, []), (6, 2, []), (7, 3, []), (8, 2, [])]))

    # ---- res_change / last_src_fmt edge cases -------------------------
    # 2 -> 6 -> 2: neither transition counts (src_fmt 6 is not < 6 and
    # last_src_fmt 6 is not < 6).
    write(cases, "res_2_6_2", pictures([(0, 2, []), (1, 6, []), (2, 2, [])]))
    # 2 -> 7 -> 2: same, 7 is not < 6.
    write(cases, "res_2_7_2", pictures([(0, 2, []), (1, 7, []), (2, 2, [])]))
    # 0 -> 2: last_src_fmt 0 is not > 0, no res_change.
    write(cases, "res_0_2", pictures([(0, 0, []), (1, 2, [])]))
    # tr repeat that also changes format: res_change fires but the
    # early continue keeps last_src_fmt / last_tr unchanged.
    write(cases, "res_tr_repeat", pictures([(0, 2, []), (0, 3, []), (1, 3, []),
                                            (2, 2, []), (3, 3, [])]))
    # last_src_fmt is latched even when the PSC is invalid (fmt 0).
    write(cases, "res_fmt0_latch", pictures([(0, 0, []), (1, 0, []), (2, 2, [])]))

    # ---- GOB sequences ------------------------------------------------
    def gobs_only(gns):
        bw = BitWriter()
        for gn in gns:
            bw.align()
            gob(bw, gn)
        return bw.to_bytes()

    write(cases, "gob_only_descending", gobs_only([5, 3, 1]))
    write(cases, "gob_only_ascending", gobs_only([1, 2, 3]))
    write(cases, "gob_qcif_135", picture_gobs(0, 2, [1, 3, 5]))
    write(cases, "gob_cif_1_12", picture_gobs(0, 3, list(range(1, 13))))
    write(cases, "gob_ascending", picture_gobs(0, 2, [1, 2, 3, 4, 5]))
    write(cases, "gob_descending", picture_gobs(0, 2, [5, 3, 1]))
    write(cases, "gob_gn0", picture_gobs(0, 2, [0, 1, 2]))
    write(cases, "gob_repeat", picture_gobs(0, 2, [1, 1, 1]))
    write(cases, "gob_mixed", pictures([(0, 2, [1, 3, 5]), (1, 2, [1, 3, 5]),
                                        (2, 2, [1, 3, 5]), (3, 2, [1, 3, 5])]))
    write(cases, "gob_then_psc", pictures([(0, 2, [1, 3, 5]), (1, 2, []),
                                           (2, 2, [1, 3, 5]), (3, 2, [])]))

    # ---- PSC at non-zero offsets / shift-register edges ---------------
    write(cases, "lead_ff_psc", b"\xff" * 3 + picture(0, 2))
    write(cases, "lead_00_psc", b"\x00" * 3 + picture(0, 2))
    write(cases, "lead_5ff_psc", b"\xff" * 5 + picture(0, 2))
    write(cases, "lead_6ff_psc", b"\xff" * 6 + picture(0, 2))
    write(cases, "trail_ff", picture(0, 2) + b"\xff" * 32)
    write(cases, "trail_00", picture(0, 2) + b"\x00" * 32)

    # ---- PRNG garbage (fixed seed) ------------------------------------
    rng = random.Random(0xC0FFEE)
    for n in (64, 256, 1024, 4096):
        write(cases, "garbage_%d" % n, bytes(rng.randrange(256) for _ in range(n)))
    rng2 = random.Random(0x1234)
    write(cases, "garbage_small_13", bytes(rng2.randrange(256) for _ in range(13)))
    write(cases, "garbage_small_31", bytes(rng2.randrange(256) for _ in range(31)))
    # low-entropy garbage: lots of zeros (GOB-ish) and 0xff
    write(cases, "garbage_zeros_1k", b"".join(
        b"\x00" * rng.randrange(1, 40) + b"\xff" * rng.randrange(1, 8)
        for _ in range(64))[:1024])

    # ---- real-ish stream: many pictures with GOBs ---------------------
    seq = []
    for p in range(12):
        seq.append((p, 2, [1, 3, 5]))
    write(cases, "stream_qcif_12pics", pictures(seq))
    seq = []
    for p in range(8):
        seq.append((p, 3, list(range(1, 13))))
    write(cases, "stream_cif_8pics", pictures(seq))

    with open(os.path.join(HERE, "cases.txt"), "w") as f:
        for c in cases:
            f.write(c + "\n")
    print("wrote %d fixtures to %s" % (len(cases), OUT))


if __name__ == "__main__":
    main()
