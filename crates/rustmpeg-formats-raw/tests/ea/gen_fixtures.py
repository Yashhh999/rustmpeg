#!/usr/bin/env python3
"""Craft the Electronic Arts fixtures used by tests/oracle_raw_ea.rs.

EA has no muxer in FFmpeg 9.1, so files are built from the header logic of
libavformat/electronicarts.c:

  chunk: u32le tag, u32le size (including the 8-byte preamble), payload

  SCHl/SHEN  'PT00' + 0xFD audio subheader (0x82 channels, 0x83 compression,
             0x84 sample rate, 0x85 num samples, 0x80 revision, 0xA0 revision2,
             0x8A exit, 0xFF end) + 0xFF end
  SEAD       u32le rate, u32le bytes, u32le channels
  1SNh       'EACS' + u32le rate + u8 bytes + u8 channels + u8 compression
             + 13 skip + 8 pad + audio data (header chunk also contains data)
  MVIh       10 skip + u16le fps          (CMV)
  kVGT       empty                        (TGV)
  mTCD       4 skip + u16le width + u16le height   (MDEC)
  MADk       6 skip + u16le fps           (MAD)
  MPCh       empty                        (MPEG-2)
  pQGT/TGQs  empty                        (TGQ)
  pIQT       empty                        (TQI)
  MVhd/AVhd  8 skip + u32le frames + 4 skip + u32le tb.den + u32le tb.num

Data chunks: SNDC/SCDl/SDEN/1SNd audio, kVGT/fVGT/MV0K/MV0F/MVIf/mTCD/MADk/
MADm/MADe/MPCh/pQGT/TGQs/pIQT video. Ending tags: SEND/SEEN/SCEl/1SNe.

Run this from tests/ea/ with ffprobe 9.1 on PATH.
"""
import pathlib
import struct
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent


def chunk(tag, payload=b""):
    return tag + struct.pack("<I", 8 + len(payload)) + payload


def arbitrary(value, size=None):
    if size is None:
        size = max(1, (value.bit_length() + 7) // 8)
    return bytes([size]) + value.to_bytes(size, "big")


def schl(elements, platform=b"PT00"):
    return chunk(b"SCHl", platform + elements)


def audio_elements(channels=2, compression=None, rate=22050, samples=1024,
                   revision=None, revision2=None):
    out = b"\xfd"
    if channels is not None:
        out += b"\x82" + arbitrary(channels)
    if revision is not None:
        out += b"\x80" + arbitrary(revision)
    if compression is not None:
        out += b"\x83" + arbitrary(compression)
    if rate is not None:
        out += b"\x84" + arbitrary(rate)
    if samples is not None:
        out += b"\x85" + arbitrary(samples)
    if revision2 is not None:
        out += b"\xa0" + arbitrary(revision2)
    out += b"\x8a" + arbitrary(0)
    out += b"\xff"
    return out


def sead(rate=22050, bytes_=2, channels=1):
    return chunk(b"SEAD", struct.pack("<III", rate, bytes_, channels))


def isnh(rate=22050, bytes_=2, channels=2, compression=0, data=b""):
    payload = (b"EACS" + struct.pack("<I", rate) + bytes([bytes_, channels, compression])
               + b"\x00" * 13 + b"\x00" * 8 + data)
    return chunk(b"1SNh", payload)


def mvi_hdr(fps=30):
    return chunk(b"MVIh", b"\x00" * 10 + struct.pack("<H", fps))


def mdec_hdr(w=32, h=24):
    return chunk(b"mTCD", b"\x00" * 4 + struct.pack("<HH", w, h))


def mad_hdr(fps=15):
    return chunk(b"MADk", b"\x00" * 6 + struct.pack("<H", fps))


def vp6_hdr(frames=3, den=15, num=1):
    return chunk(b"MVhd", b"\x00" * 8 + struct.pack("<I", frames) + b"\x00" * 4
                 + struct.pack("<II", den, num))


def avhd_hdr(frames=3, den=15, num=1):
    return chunk(b"AVhd", b"\x00" * 8 + struct.pack("<I", frames) + b"\x00" * 4
                 + struct.pack("<II", den, num))


def payload(n, seed=0):
    return bytes(((seed + i) * 37 + 11) & 0xFF for i in range(n))


def be_chunk(tag, payload=b""):
    """Big-endian variant: the size field is stored most-significant first."""
    return tag + struct.pack(">I", 8 + len(payload)) + payload


def pad(data, be=False, n=4):
    """process_ea_header parses up to 5 header chunks (the loop only stops
    early once BOTH an audio and a video codec are known), so single-codec
    files need filler chunks with a valid size to reach i == 5."""
    mk = be_chunk if be else chunk
    return data + mk(b"JUNK") * n


FIXTURES = {
    # SCHl PCM S16LE stereo 22050: one SNDC packet (duration 16/(2*2)=4), SEND end.
    "ea_schl_pcm": pad(schl(audio_elements(compression=0))
                       + chunk(b"SNDC", payload(16, 1))
                       + chunk(b"SEND")),
    # SCHl ADPCM EA R2 (revision 2, no compression element).
    "ea_schl_adpcm_r2": pad(schl(audio_elements(compression=None, revision=2))
                            + chunk(b"SNDC", payload(16, 2))
                            + chunk(b"SEND")),
    # SCHl ADPCM EA R3 (revision 3, default 48000 Hz), duration BE.
    "ea_schl_adpcm_r3": pad(schl(audio_elements(compression=None, rate=None, revision=3))
                            + chunk(b"SNDC", payload(16, 3))
                            + chunk(b"SEND")),
    # SCHl ADPCM EA R1.
    "ea_schl_adpcm_r1": pad(schl(audio_elements(compression=None, revision=1))
                            + chunk(b"SNDC", payload(16, 4))
                            + chunk(b"SEND")),
    # SEAD ADPCM IMA EA SEAD mono: duration 16*2/1 = 32.
    "ea_sead": pad(sead() + chunk(b"SNDC", payload(16, 5)) + chunk(b"SEND")),
    # 1SNh EACS PCM S16LE: header chunk carries the data (skip 32).
    "ea_eacs_pcm": pad(isnh(data=payload(16, 6)) + chunk(b"1SNe")),
    # 1SNh EACS ADPCM IMA EA EACS (compression 2).
    "ea_eacs_adpcm": pad(isnh(bytes_=2, channels=1, compression=2, data=payload(16, 7))
                         + chunk(b"1SNe")),
    # MVIh CMV: MVIh preamble packet + MVIf appended (partial_packet).
    "ea_cmv": pad(mvi_hdr() + chunk(b"MVIf", payload(24, 8))),
    # kVGT TGV: the header chunk is itself the first I-frame packet.
    "ea_tgv": pad(chunk(b"kVGT") + chunk(b"kVGT", payload(20, 9)) + chunk(b"fVGT", payload(18, 10))),
    # mTCD MDEC: audio + video so process_ea_header stops after both codecs
    # are known (a video-only file would re-parse the mTCD data chunks as
    # headers and overwrite width/height). The mTCD header chunk is skipped
    # by read_packet (its 8-byte payload is all DCT header).
    "ea_mdec": pad(schl(audio_elements(compression=0))
                   + mdec_hdr()
                   + chunk(b"mTCD", b"\x00" * 8 + payload(20, 11))
                   + chunk(b"SNDC", payload(16, 30))
                   + chunk(b"SEND")),
    # MADk MAD: header + I/P frames.
    "ea_mad": pad(mad_hdr() + chunk(b"MADk", payload(20, 12)) + chunk(b"MADm", payload(18, 13))),
    # MPCh MPEG-2.
    "ea_mpeg2": pad(chunk(b"MPCh") + chunk(b"MPCh", payload(24, 14))),
    # pQGT TGQ.
    "ea_tgq": pad(chunk(b"pQGT") + chunk(b"pQGT", payload(20, 15))),
    # pIQT TQI.
    "ea_tqi": pad(chunk(b"pIQT") + chunk(b"pIQT", payload(20, 16))),
    # MVhd VP6: I-frame then P-frame.
    "ea_vp6": pad(vp6_hdr() + chunk(b"MV0K", payload(20, 17)) + chunk(b"MV0F", payload(18, 18))),
    # MVhd + AVhd, merge_alpha=1 -> VP6A (alpha chunks merge into stream 0).
    "ea_vp6a_merge": vp6_hdr() + avhd_hdr()
                     + chunk(b"MV0K", payload(20, 19))
                     + chunk(b"AV0K", payload(12, 20))
                     + chunk(b"MV0F", payload(18, 21))
                     + chunk(b"AV0F", payload(10, 22)),
    # Audio + video together: SCHl PCM + kVGT TGV.
    "ea_av": schl(audio_elements(compression=0))
             + chunk(b"kVGT")
             + chunk(b"SNDC", payload(16, 23))
             + chunk(b"kVGT", payload(20, 24))
             + chunk(b"SEND"),
    # Big-endian SCHl PCM (size field stored BE).
    "ea_big_endian": pad(be_chunk(b"SCHl", b"PT00" + audio_elements(compression=0))
                         + be_chunk(b"SNDC", payload(16, 25))
                         + be_chunk(b"SEND"), be=True),
    # Chunk size < 8 -> AVERROR_INVALIDDATA.
    "ea_bad_size": b"SCHl" + struct.pack("<I", 4) + b"\x00" * 8,
    # Valid header (5 chunks), then a video chunk whose declared size overruns
    # the file: av_get_packet short read -> AV_PKT_FLAG_CORRUPT, then EOF.
    "ea_trunc": chunk(b"kVGT") + chunk(b"JUNK") * 3
                + b"kVGT" + struct.pack("<I", 28) + payload(10, 26),
    # Unknown first tag -> probe 0.
    "ea_badmagic": b"XXXX" + struct.pack("<I", 16) + b"\x00" * 8,
    # Empty file -> probe 0.
    "ea_empty": b"",
    # Five unknown chunks: no audio and no video codec -> AVERROR_INVALIDDATA.
    "ea_nocodec": chunk(b"JUNK") * 5,
    # Two Sxxx segments: the SEND ending tag scans forward to the next SCHl
    # and ea_read_packet returns AVERROR(EAGAIN) (unit-tested, not oracled).
    "ea_two_segments": schl(audio_elements(compression=0))
                       + chunk(b"SNDC", payload(16, 27))
                       + chunk(b"SEND")
                       + schl(audio_elements(compression=0))
                       + chunk(b"SNDC", payload(16, 28))
                       + chunk(b"SEND"),
    # 1SNh EACS mu-law (compression 1 forces bytes = 1).
    "ea_eacs_mulaw": pad(isnh(bytes_=2, channels=1, compression=1, data=payload(16, 29))
                         + chunk(b"1SNe")),
}


def capture(path, extra=()):
    args = ["ffprobe", "-hide_banner", *extra, "-show_format", "-show_streams",
            "-show_packets", path.name]
    r = subprocess.run(args, cwd=HERE, capture_output=True)
    text = r.stdout.decode("utf-8", "replace").replace("\r\n", "\n")
    err = r.stderr.decode("utf-8", "replace").replace("\r\n", "\n")
    return text + (("[stderr]\n" + err) if err else "") + f"[rc={r.returncode}]\n"


def write_hex(name, data):
    lines = []
    for i in range(0, len(data), 32):
        lines.append(' '.join(f'{b:02x}' for b in data[i:i + 32]))
    (HERE / (name + '.ea.hex')).write_text('\n'.join(lines) + ('\n' if lines else ''),
                                           newline='\n')


def main():
    for name, data in FIXTURES.items():
        path = HERE / f"{name}.ea"
        path.write_bytes(data)
        write_hex(name, data)
        ref = capture(path, extra=("-f", "ea"))
        (HERE / f"{name}.ea.ffprobe.txt").write_text(ref, newline='\n')
        rc = ref.rsplit("rc=", 1)[1].split("]", 1)[0]
        print(f"{name}.ea: {len(data)} bytes, ffprobe rc={rc}")
        path.unlink()
    return 0


if __name__ == "__main__":
    sys.exit(main())
