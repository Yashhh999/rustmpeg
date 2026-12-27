#!/usr/bin/env python3
"""Assemble the AA (Audible AA) fixtures used by tests/oracle_raw_aadec.rs.

AA has no muxer in FFmpeg 9.1, so every file is crafted from the header
logic of libavformat/aadec.c, including the TEA key derivation and the
payload encryption. Run this from tests/aadec/ with ffprobe/ffmpeg 9.1 on
PATH:

    python gen_fixtures.py

Header (big-endian):
  [0..4)   file size (ignored by the demuxer)
  [4..8)   magic 0x57907536
  [8..12)  TOC size (>= 2, <= 16)
  [12..16) unidentified
  [16..16+12*toc_size) TOC entries: index, offset, size
  [.. +24) header termination block
  [.. +4)  dictionary pair count
  pairs:   u8 unidentified, u32 nkey, u32 nval, key bytes, val bytes
Content: chapters of u32 size, u32 offset, size bytes of TEA-ECB ciphertext.

The TEA implementation below is independent of the Rust port (it is the
reference from libavutil/tea.c) so the ffmpeg md5 oracle cross-checks both.

Each fixture gets two references:
  *.aa.ffprobe.txt  compact ffprobe -show_format -show_streams
                    -show_chapters output plus the ffmpeg -c copy -f md5
                    of the decrypted audio (the parser-independent payload
                    oracle) and [rc=...].
"""
import pathlib
import struct
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent

TEA_DELTA = 0x9E3779B9
MASK = 0xFFFFFFFF
FIXED_KEY = bytes.fromhex("77214d4b196a87cd520045fd2a51d673")
AA_MAGIC = 1469084982


def _key_words(key):
    return [int.from_bytes(key[i * 4:i * 4 + 4], "big") for i in range(4)]


def tea_encrypt_block(v0, v1, k, rounds=16):
    k0, k1, k2, k3 = k
    s = 0
    for _ in range(rounds // 2):
        s = (s + TEA_DELTA) & MASK
        v0 = (v0 + (((v1 << 4) + k0) ^ (v1 + s) ^ ((v1 >> 5) + k1))) & MASK
        v1 = (v1 + (((v0 << 4) + k2) ^ (v0 + s) ^ ((v0 >> 5) + k3))) & MASK
    return v0, v1


def tea_decrypt_block(v0, v1, k, rounds=16):
    k0, k1, k2, k3 = k
    s = (TEA_DELTA * (rounds // 2)) & MASK
    for _ in range(rounds // 2):
        v1 = (v1 - (((v0 << 4) + k2) ^ (v0 + s) ^ ((v0 >> 5) + k3))) & MASK
        v0 = (v0 - (((v1 << 4) + k0) ^ (v1 + s) ^ ((v1 >> 5) + k1))) & MASK
        s = (s - TEA_DELTA) & MASK
    return v0, v1


def tea_crypt(data, key, rounds=16, encrypt=True):
    k = _key_words(key)
    out = bytearray(data)
    fn = tea_encrypt_block if encrypt else tea_decrypt_block
    for i in range(0, len(data) // 8 * 8, 8):
        v0, v1 = struct.unpack(">II", data[i:i + 8])
        v0, v1 = fn(v0, v1, k, rounds)
        out[i:i + 8] = struct.pack(">II", v0, v1)
    return bytes(out)


def derive_file_key(seed, header_key_parts):
    """aadec.c key derivation: TEA-encrypt the 6 BE32(seed+i) words with the
    fixed key, then XOR buf[2:18] with the 16 BE32 header-key bytes.
    header_key_parts are the already-sscanf-converted u32 values."""
    buf = b"".join(struct.pack(">I", (seed + i) & MASK) for i in range(6))
    buf = tea_crypt(buf, FIXED_KEY, 16, encrypt=True)
    hk = b"".join(struct.pack(">I", p & MASK) for p in header_key_parts)
    return bytes(a ^ b for a, b in zip(buf[2:18], hk))


def encrypt_payload(plain, file_key):
    return tea_crypt(plain, file_key, 16, encrypt=True)


def be32(v):
    return struct.pack(">I", v & MASK)


def pair(key, val):
    kb = key.encode() + b"\x00"
    vb = val.encode() + b"\x00"
    return b"\x00" + be32(len(kb)) + be32(len(vb)) + kb + vb


def mp3_frames(n):
    """MPEG2 Layer3, 32 kbps, 22050 Hz, mono: 104-byte frames. The 22050 Hz
    sample rate matches the demuxer's codecpar so the MP3 decoder/parser
    does not override it (ffprobe would otherwise report the frame header's
    rate)."""
    frame = bytearray(104)
    frame[0:4] = bytes([0xFF, 0xF3, 0x40, 0xC0])
    for i in range(4, 104):
        frame[i] = (i * 37 + 11) & 0xFF
    out = b""
    while len(out) < n:
        out += bytes(frame)
    return out[:n]


def pattern(n, seed=0xA5):
    return bytes((seed + 7 * i) & 0xFF for i in range(n))


# aadec.c get_second_size(): the demuxer reads this many bytes per packet.
SECOND_SIZE = {"mp332": 3982, "acelp16": 2000, "acelp85": 1045}


def build_aa(codec, seed, hk_parts, chapters, extra=(), toc0=None, npairs=None,
             trailing=b"", header_key=True, codec_override=None, magic=AA_MAGIC,
             hk_str=None):
    """chapters: list of plaintext bytes; each becomes one chapter.
    hk_parts: the u32 values sscanf would produce from the HeaderKey string
    (hk_str overrides the rendered string, for overflow tests).

    The payload is TEA-encrypted *per packet* (the demuxer decrypts each
    av_get_packet read independently, so each packet's trailing
    len % 8 bytes stay plaintext)."""
    if header_key:
        file_key = derive_file_key(seed, hk_parts)
    else:
        file_key = derive_file_key(seed, [0, 0, 0, 0])
    second = SECOND_SIZE[codec]
    content = b""
    for ch in chapters:
        enc = b""
        for i in range(0, len(ch), second):
            enc += encrypt_payload(ch[i:i + second], file_key)
        content += be32(len(ch)) + be32(0) + enc

    if hk_str is None:
        hk_str = " ".join(str(p) for p in hk_parts)
    pairs = [("codec", codec_override if codec_override is not None else codec),
             ("HeaderSeed", str(seed))]
    if header_key:
        pairs.append(("HeaderKey", hk_str))
    pairs += list(extra)
    if npairs is None:
        npairs = len(pairs)
    dict_blob = b"".join(pair(k, v) for k, v in pairs)

    header_len = 16 + 12 * 2 + 24 + 4 + len(dict_blob)
    toc = [(0, 0), (header_len, len(content))]
    if toc0 is not None:
        toc[0] = toc0
    toc_blob = b"".join(be32(i) + be32(off) + be32(sz)
                        for i, (off, sz) in enumerate(toc))

    out = bytearray()
    out += be32(0)              # file size (patched below)
    out += be32(magic)          # magic
    out += be32(2)              # toc size
    out += be32(0)              # unidentified
    out += toc_blob
    out += b"\x00" * 24         # header termination block
    out += be32(npairs)
    out += dict_blob
    out += content
    out += trailing
    out[0:4] = be32(len(out))
    return bytes(out)


def build_raw(toc_size, npairs, magic=AA_MAGIC, body=b""):
    """Minimal header for the error fixtures."""
    out = bytearray()
    out += be32(0)
    out += be32(magic)
    out += be32(toc_size)
    out += be32(0)
    out += b"\x00" * (12 * max(toc_size, 0))
    out += b"\x00" * 24
    out += be32(npairs)
    out += body
    out[0:4] = be32(len(out))
    return bytes(out)


SEED = 0x12345678
# All values < 2^32 (C sscanf %u would saturate otherwise).
HK = [1111111111, 2222222222, 3333333333, 444444444]

FIXTURES = {
    # mp332: 2 packets of 3982 bytes (MP3 frames), extra metadata.
    "aa_mp332_basic": build_aa(
        "mp332", SEED, HK, [mp3_frames(2 * 3982)],
        extra=[("title", "Test Title"), ("artist", "Test Artist")]),
    # acelp16: 2 packets of 2000 bytes.
    "aa_acelp16_basic": build_aa(
        "acelp16", 0x0BADF00D, [123456789, 987654321, 555555555, 777777777],
        [pattern(2 * 2000, 0x11)]),
    # acelp85: 1 packet of 1045 bytes (130 TEA blocks + 5 unencrypted tail).
    "aa_acelp85_basic": build_aa("acelp85", 42, [1, 2, 3, 4], [pattern(1045, 0x22)]),
    # acelp16: 3 chapters of 2 packets each (chapter parsing + seek).
    "aa_acelp16_multich": build_aa(
        "acelp16", SEED, HK, [pattern(2 * 2000, 0x30 + k) for k in range(3)]),
    # acelp16: chapter size not a multiple of 2000 (remainder path).
    "aa_acelp16_odd": build_aa("acelp16", SEED, HK, [pattern(2000 + 500, 0x44)]),
    # mp332: TOC entry 0 larger than entry 1 (must be skipped).
    "aa_mp332_toc0": build_aa(
        "mp332", SEED, HK, [mp3_frames(3982)], toc0=(0, 999999)),
    # acelp16: no HeaderKey pair (all-zero header key).
    "aa_no_headerkey": build_aa(
        "acelp16", SEED, HK, [pattern(2000, 0x55)], header_key=False),
    # acelp16: 5 packets for seek tests.
    "aa_acelp16_seek": build_aa("acelp16", SEED, HK, [pattern(5 * 2000, 0x66)]),
    # HeaderKey first part overflows u32: C sscanf %u saturates at UINT_MAX.
    "aa_headerkey_overflow": build_aa(
        "acelp16", SEED, [0xFFFFFFFF, 1, 2, 3], [pattern(2000, 0x88)],
        hk_str="4294967296 1 2 3"),
    # error fixtures
    "aa_bad_toc": build_raw(1, 0),
    "aa_bad_toc_big": build_raw(17, 0),
    "aa_bad_npairs": build_aa("acelp16", SEED, HK, [pattern(2000)], npairs=129),
    "aa_bad_codec": build_aa("acelp16", SEED, HK, [pattern(2000)],
                             codec_override="flac"),
    "aa_bad_headerkey": build_aa("acelp16", SEED, HK, [pattern(2000)],
                                 header_key=False,
                                 extra=[("HeaderKey", "1 2 3")]),
    "aa_probe_magic": build_aa("acelp16", SEED, HK, [pattern(2000)],
                               magic=0xDEADBEEF),
    # truncated last packet: chapter claims 4000 bytes, only 1000 present.
    "aa_trunc": build_aa("acelp16", SEED, HK, [pattern(4000, 0x77)])[:-3000],
    # zero-size first chapter.
    "aa_empty_chapter": build_aa("acelp16", SEED, HK, [b""]),
}


# Keys kept from each ffprobe section (the deterministic, demuxer-owned
# fields; DISPOSITION noise, filename= and blank lines are dropped).
KEEP = {
    "STREAM": {"codec_name", "codec_type", "sample_rate", "channels",
               "channel_layout", "time_base", "start_pts", "start_time",
               "duration_ts", "bit_rate", "nb_read_packets"},
    "CHAPTER": {"id", "time_base", "start", "end"},
    "FORMAT": {"format_name", "format_long_name", "start_time", "duration",
               "size", "probe_score"},
}


def curate(text):
    out = []
    section = None
    for line in text.splitlines():
        if line in ("[STREAM]", "[/STREAM]", "[CHAPTER]", "[/CHAPTER]",
                    "[FORMAT]", "[/FORMAT]"):
            out.append(line)
            section = line[1:-1] if not line.startswith("[/") else None
            continue
        if line.startswith("[") or not line:
            continue
        if "=" in line:
            k = line.split("=", 1)[0]
            if section in KEEP and k in KEEP[section]:
                out.append(line)
    return "\n".join(out) + ("\n" if out else "")


def capture(path):
    args = ["ffprobe", "-hide_banner", "-show_format", "-show_streams",
            "-show_chapters", "-f", "aa", path.name]
    r = subprocess.run(args, cwd=HERE, capture_output=True)
    text = r.stdout.decode("utf-8", "replace").replace("\r\n", "\n")
    return curate(text), r.returncode


def capture_md5(path):
    args = ["ffmpeg", "-v", "error", "-f", "aa", "-i", path.name,
            "-map", "0:a", "-c", "copy", "-f", "md5", "-"]
    r = subprocess.run(args, cwd=HERE, capture_output=True)
    out = r.stdout.decode("utf-8", "replace").strip()
    return out if out.startswith("MD5=") else "NONE"


def main():
    print(f"file_key(SEED={SEED:#x}, HK={HK}) = "
          f"{derive_file_key(SEED, HK).hex()}")
    for name, data in FIXTURES.items():
        path = HERE / f"{name}.aa"
        path.write_bytes(data)
        hextext = "\n".join(
            " ".join(f"{b:02x}" for b in data[i:i + 32])
            for i in range(0, len(data), 32)
        )
        (HERE / f"{name}.aa.hex").write_text(hextext + "\n", encoding="utf-8")
        ref, rc = capture(path)
        md5 = capture_md5(path)
        ref += f"[md5={md5}]\n[rc={rc}]\n"
        (HERE / f"{name}.aa.ffprobe.txt").write_text(ref, newline="\n",
                                                     encoding="utf-8")
        print(f"{name}.aa: {len(data)} bytes, ffprobe rc={rc}, md5={md5}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
