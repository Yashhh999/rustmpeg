# MP3 container audit against FFmpeg release/9.1

Line-by-line audit of the four container files

| upstream file | Rust location |
|---|---|
| `libavformat/mp3dec.c` | `src/lib.rs` (`Mp3Demuxer`, `probe_bytes`, `read_xing_toc`, `parse_info_tag`, ...) |
| `libavformat/mp3enc.c` | `src/mp3enc.rs` (`Mp3Muxer`) |
| `libavformat/id3v2.c` (plus `id3v1.c`) | `src/id3v2.rs` |
| `libavformat/id3v2enc.c` | `src/id3v2enc.rs` |

Reference: FFmpeg `release/9.1` (the oracle build is
`ffmpeg version 9.1-full_build-www.gyan.dev`, libavformat 63.16.100).

Statuses:

* **ported** - the function exists with the same behaviour.
* **ported (adapted)** - same behaviour, but a C mechanism is modelled
  differently because the Rust framework has no equivalent (documented in
  the note and in the module docs).
* **n/a** - not expressible / not needed in Rust (memory management, a field
  the local structures do not have, a hook the local trait does not have).
* **limit** - behaviour intentionally not implemented; the note says why.

## mp3dec.c

| # | C function | Rust | Status | Notes |
|---|---|---|---|---|
| 1 | `check` | `Mp3Demuxer::check` | ported | Seeks, reads 4 header bytes, `ff_mpa_check_header`, `decode_header2`; free format maps to `CHECK_WRONG_HEADER` exactly like the C caller's `if (avpriv_mpegaudio_decode_header2(...))`. Short read = `CHECK_SEEK_FAILED`. |
| 2 | `mp3_read_probe` | `probe_bytes` | ported | Same chain scan (`buf = buf2 + 1`), same `whole_used` test (`buf2 == end + 4`), same header-emulation count, same score tiers including `PROBE_BUF_MAX`. The leading-ID3v2 strip of `probe_input_format_internal` (format.c) is not part of `mp3_read_probe` and is not done here. |
| 3 | `read_xing_toc` | `read_xing_toc` | ported (adapted) | 100 TOC bytes, `fill_index = (usetoc || fast_seek) && duration > 0`, `av_rescale(b, filesize, 256)` / `av_rescale(i, duration, 100)`. `AVStream` has no `index_entries`, so the entries live on `Mp3Demuxer` (`index_entries()`); the C `mp3->xing_toc = 1` flag is `xing_toc = !entries.is_empty()`. |
| 4 | `mp3_parse_info_tag` | `parse_info_tag`, `xing_encoder_tag` | ported (adapted) | Xing/Info magic, flags, frames, size, concatenated-file detection, TOC, LAME delays and CRC-gated `encoder` metadata. Peak/radio/audiophile ReplayGain are parsed (bit fields and `av_rescale(v, 100000, 1 << 23)` exactly as upstream) and, when the Info Tag CRC matches, passed to `ff_replaygain_export_raw`; the resulting `AVReplayGain` is exposed on the demuxer (`Mp3Demuxer::replaygain()` / `replaygain_entries()`) because the local `AVCodecParameters` has no `coded_side_data`. `ffio_get_checksum` is recomputed as an A001 CRC over the bytes the C code had read (`xing_encoder_tag` and the ReplayGain gate). |
| 5 | `mp3_parse_vbri_tag` | `parse_vbri_tag` | ported | VBRI header at `base + 36`, version 1, stream bytes and frame count; reads past EOF see zeros like `avio_r*`. |
| 6 | `find_itunes_smpb` | `find_itunes_smpb` | ported | `AV_DICT_IGNORE_SUFFIX` prefix walk with the `und`/`xxx` suffix rules and the case-insensitive bare-key fallback. |
| 7 | `mp3_parse_itunes_smpb` | inline in `read_header` | ported (adapted) | Priming/remainder/samples checks (`priming > 16384`, `!samples`, sum against `frames * spf`), skip-sample fields and `st->duration`. The `sti->start_skip_samples` guard is the LAME-wins check. `ff_itunes_parse_smpb`'s four `%16llx` conversions follow libc `sscanf` semantics (whitespace, optional sign with two's-complement wrap, optional `0x`/`0X` prefix, 16-character width including sign/prefix, and the trailing-isxdigit check). |
| 8 | `mp3_parse_vbr_tags` | inline in `read_header` | ported (adapted) | Header decode, layer-3 gate, `spf`, `frame_duration`, Info/VBRI/iTunSMPB order, VBR tag frame skip, duration and bitrate update. |
| 9 | `mp3_read_header` | `Mp3Demuxer::read_header` | ported (adapted) | Metadata from the leading ID3v2 tag(s) (all consecutive tags, like `ff_id3v2_read`), ID3v1 fallback when empty, Xing/VBRI/iTunSMPB, `ff_replaygain_export(st, s->metadata)` after `mp3_parse_vbr_tags` (the result is appended after any Xing/LAME ReplayGain, in upstream attach order), resync over 64 KiB of junk, TOC index shift by the audio start, `avpriv_set_pts_info(64, 1, 14112000)` (`time_base` and `pts_wrap_bits`). `AVSTREAM_PARSE_FULL_RAW` is outside the local `InputFormat` trait (packets are split into whole frames instead). |
| 10 | `mp3_read_packet` | `Mp3Demuxer::read_packet` | ported (adapted) | Upstream hands the bitstream parser 1024-byte chunks; the local demuxer emits whole MPEG frames (the parser's output), clears the corrupt flag and sets `stream_index = 0`. The `ID3v1_TAG_SIZE` filesize clamp has no observable effect in this model. |
| 11 | `mp3_sync` | `Mp3Demuxer::mp3_sync` | ported | `SEEK_WINDOW`/`MIN_VALID` search, backward direction, score, `CHECK_SEEK_FAILED` → `AVERROR(EINVAL)`. |
| 12 | `mp3_seek` | `Mp3Demuxer::mp3_seek` | ported (adapted) | TOC path (`av_index_search_timestamp` over the demuxer index), fast-seek scaling path with `av_clip64`, CBR timestamp correction, `avpriv_update_cur_dts`. When it returns `-1`, `demux.c`'s `seek_frame_generic` fallback is outside the local trait; `read_seek` returns the error. |
| 13 | `MP3DecContext` | `Mp3Demuxer` fields | ported (adapted) | `filesize`/`xing_toc`/`start_pad`/`end_pad`/`frames`/`header_filesize`/`frame_duration`/`is_cbr`; `start_skip_samples`, `first_discard_sample`, `last_discard_sample` and `skip_samples` are kept for the packet-skip model; `replaygain_entries` holds the `AV_PKT_DATA_REPLAYGAIN` coded side data stand-in (`replaygain()` returns the first entry like `av_packet_side_data_get()`). |
| 14 | `usetoc` AVOption / `demuxer_class` | `mp3_demuxer_options`, `mp3_demuxer_class`, `Mp3Demuxer::{option_object,set_option,get_option,usetoc}` | ported (adapted) | Full `AVOption` table (`usetoc`, help `"use table of contents"`, `AV_OPT_TYPE_BOOL`, default 0, range 0..1, `AV_OPT_FLAG_DECODING_PARAM`, offset 28 = `offsetof(MP3DecContext, usetoc)`), `AVClass` named `mp3` with `LIBAVUTIL_VERSION_INT` and `AV_CLASS_CATEGORY_DEMUXER`; `set_option`/`get_option` bridge through `OptObject`/`av_opt_set`/`av_opt_get` into the public `usetoc` field read by `read_header`. The local `InputFormat` trait has no open-time AVOption hook, so options are set before `read_header` (direct field assignment still works). Rendered help matches `ffmpeg -h demuxer=mp3` line by line. |
| 15 | `ff_mp3_demuxer` | `impl InputFormat for Mp3Demuxer` | ported (adapted) | name/long name/probe/read_header/read_packet/read_seek. `AVFMT_GENERIC_INDEX`, extensions and mime type are registry data outside the trait. |

Header parsing helpers from `libavcodec/mpegaudiodecheader.c` used by mp3dec.c:

| C function | Rust | Status |
|---|---|---|
| `ff_mpa_check_header` | `check_header` | ported |
| `ff_mpegaudio_decode_header` | `parse_header` + `Hdr` | ported (free format returns `frame_size == 0`, the C return 1) |
| `avpriv_mpegaudio_decode_header2` | `parse_header` | ported (allocation is `Option<Hdr>`) |
| `ff_mpa_encode_header` | `Hdr::encode_header` | ported (used by mp3enc.c) |

## mp3enc.c

| # | C function | Rust | Status | Notes |
|---|---|---|---|---|
| 1 | `id3v1_set_string` | `id3v2::id3v1_set_string` | ported | `av_strlcpy` semantics into the 128-byte tag. |
| 2 | `id3v1_create_tag` | `id3v2::id3v1_create_tag` | ported | TIT2/TPE1/TALB, TYER/TDRC/TDAT year, comment, TRCK (with C `atoi`), TCON genre table, default genre 0xFF. |
| 3 | `mp3_write_xing` | `Mp3Muxer::prepare_xing` | ported (adapted) | Sample-rate/version mapping, mono/stereo, dummy header, closest bitrate index, frame-size fit loop, 156-byte Xing/LAME frame with TOC and encoder string. The `AVIO_SEEKABLE_NORMAL` check is modelled by `write_xing` (the buffered port can always patch the frame before writing it). |
| 4 | `mp3_xing_add_frame` | `Mp3Muxer::xing_add_frame` | ported | 400-bag table, halving when full, doubled `want`. |
| 5 | `mp3_write_audio_packet` | `Mp3Muxer::write_audio_packet` | ported (adapted) | Header checks, first-frame/stream match, VBR detection, bag/CRC/audio size, `AV_PKT_DATA_SKIP_SAMPLES` delay+padding. The raw write is deferred (`audio_out`). The `FILTER_VBR_HEADERS` block is compiled out upstream. |
| 6 | `mp3_finish_id3v2` | `Mp3Muxer::finish_id3v2` | ported (adapted) | The dynamic-buffer path for non-seekable output is collapsed into one write; bytes are identical to the seekable path that patches the size. |
| 7 | `mp3_queue_flush` | `Mp3Muxer::queue_flush` | ported | Finishes ID3v2, prepares Xing, drains the queued audio; on error the queue is still drained without writing. |
| 8 | `mp3_update_xing` | `Mp3Muxer::update_xing` | ported | Info/Xing switch, first-frame header rebuild, frames/size, TOC from bags, ReplayGain (from `Mp3Muxer::replaygain`), delay/padding clamp, music length/CRC, tag CRC over 190 bytes (clamped to the frame length where C would over-read). |
| 9 | `mp3_write_trailer` | `impl OutputFormat::write_trailer` | ported (adapted) | Flushes pending pictures, patches the Xing frame in memory, writes Xing frame + audio + ID3v1 in the C file order. |
| 10 | `query_codec` | `mp3enc::query_codec` | ported (adapted) | Free function; the local `OutputFormat` trait has no query hook. |
| 11 | `mp3_write_packet` | `impl OutputFormat::write_packet` | ported | Audio queue while pictures are pending, APIC frames for picture streams, one-picture-per-stream guard, flush after the last picture. `AVStream.nb_frames` is modelled by `pic_packets`. |
| 12 | `mp3_init` | inline in `write_header` | ported | Option range, exactly one MP3 audio stream, only video otherwise, pictures require ID3v2. |
| 13 | `mp3_write_header` | `impl OutputFormat::write_header` | ported (adapted) | ID3v2 start + metadata + finish, Xing. Metadata/chapter dictionaries are converted back into the context like the C in-place `ff_metadata_conv`. |
| 14 | `mp3_deinit` | `Drop` | n/a | Rust frees the queued packets, Xing frame and headers automatically. |
| 15 | `MP3Context` | `Mp3Muxer` fields | ported (adapted) | `id3`, `id3v2_version`, `write_id3v1`, `write_xing`, `xing_frame`, `audio_crc`, `audio_size`, `xing_offset`, `frames`, `size`, `want`, `seen`, `pos`, `bag`, `initial_bitrate`, `has_variable_bitrate`, `hdr`, `xing_header`, `first_frame`, `delay`, `padding`, `audio_stream_idx`, `pics_to_write`, queue. `xing_frame_offset` is not needed (no seek-back). |
| 16 | AVOptions (`id3v2_version`, `write_id3v1`, `write_xing`) | public `Mp3Muxer` fields | ported (adapted) | Defaults 4 / off / on. `metadata_header_padding` is `Mp3Muxer::id3v2_padding` (the context has no such field). |
| 17 | `ff_mp3_muxer` | `impl OutputFormat for Mp3Muxer` | ported (adapted) | name/long name/write_header/write_packet/write_trailer. `AVFMT_NOTIMESTAMPS` and the muxer private class are outside the trait. |

## id3v2.c (+ id3v1.c)

| # | C function | Rust | Status | Notes |
|---|---|---|---|---|
| 1 | `ff_id3v2_match` | `id3v2_match` | ported | |
| 2 | `ff_id3v2_tag_len` | `id3v2_tag_len` | ported | 0 for a short buffer instead of reading past it. |
| 3 | `get_size` | `get_size` | ported | |
| 4 | `is_syncsafe` | `is_syncsafe` | ported | |
| 5 | `size_to_syncsafe` | `size_to_syncsafe` | ported | |
| 6 | `is_tag` | `is_tag` | ported | |
| 7 | `check_tag` | `check_tag` | ported | |
| 8 | `free_geobtag` | - | n/a | Ownership. |
| 9 | `decode_str` | `decode_str`, `decode_utf16`, `put_utf8` | ported | ISO-8859-1, UTF-16 BOM/BE (with `GET_UTF16` error path), UTF-8, unknown encoding; `*maxread` updates identical. |
| 10 | `read_ttag` | `read_ttag` | ported | TCON genre conversion (`sscanf`), TXXX key/value, empty value drop, `AV_DICT_DONT_OVERWRITE`. |
| 11 | `read_lang_descr_tag` | `read_lang_descr_tag` | ported | `comment-eng`, `comment-<descr>-<lang>`, descriptor-that-looks-like-a-language → `-und`. The legacy `AVFMT_FLAG_LEGACY_ID3V2_COMM_KEYS` path is deprecated and not set by the oracle tools. |
| 12 | `read_geobtag` | `read_geobtag` | ported | |
| 13 | `is_number` | `is_number` | ported | |
| 14 | `get_date_tag` | `get_date_tag` | ported | |
| 15 | `merge_date` | `merge_date` | ported | TYER/TDAT/TIME and v2.2 TYE/TDA/TIM → `date`. |
| 16 | `free_apic` | - | n/a | Ownership. |
| 17 | `rstrip_spaces` | `rstrip_spaces` | ported | |
| 18 | `read_apic` | `read_apic` | ported | Mime table, picture type clamp, description, binary payload. |
| 19 | `free_chapter` | - | n/a | Ownership. |
| 20 | `read_chapter` | `read_chapter` | ported | Nested v2.3/v2.4 subframes, metadata conversion. |
| 21 | `free_priv` | - | n/a | Ownership. |
| 22 | `read_priv` | `read_priv` | ported | |
| 23 | `get_extra_meta_func` | `get_extra_meta_func` | ported | |
| 24 | `id3v2_parse` | `id3v2_parse` | ported (adapted) | Version/compression/extended header, v2.4 size ambiguity via `check_tag`, unsync, flags, text/lang/extra frames, footer. zlib-compressed frames (tag flags `DATALEN`/`COMPRESSION`, with or without unsync) follow the `CONFIG_ZLIB` path literally: `tlen <= 0` and `dlen / 32768 > tlen` guards, `uncompress()` with a destination size of `dlen`, then the inflated buffer is parsed with the actual output length. The local [`inflate`] module supplies DEFLATE + RFC 1950 header/Adler-32 validation (ported from the workspace's matroska inflate port). `AV_FDEBUG_ID3V2` logging is not modelled. |
| 25 | `id3v2_read_internal` | `id3v2_read_internal` | ported | Consecutive tags, `max_search_size`, conversions and `merge_date`. |
| 26 | `ff_id3v2_read_dict` | `id3v2_read_dict` | ported | |
| 27 | `ff_id3v2_read` | `id3v2_read` | ported | |
| 28 | `ff_id3v2_free_extra_meta` | - | n/a | Ownership. |
| 29 | `ff_id3v2_parse_apic` | `id3v2_parse_apic` | ported (adapted) | Returns attached-picture structs instead of creating streams; PNG signature override and title/comment mapping are represented by the returned fields. |
| 30 | `ff_id3v2_parse_chapters` | `id3v2_parse_chapters` | ported (adapted) | Returns chapter structs instead of `avpriv_new_chapter`; the `start > end` skip mirrors that function returning NULL, and the chapter id still increments. |
| 31 | `ff_id3v2_parse_priv_dict` | `id3v2_parse_priv_dict` | ported | `id3v2_priv.<owner>` with `\xXX` escaping. |
| 32 | `ff_id3v2_parse_priv` | - | n/a | Wrapper over `ff_id3v2_parse_priv_dict` for `s->metadata`; the context has no format metadata dictionary in that API, callers use the dict function. |
| 33 | metadata conversion tables (`ff_id3v2_34_metadata_conv`, `ff_id3v2_4_metadata_conv`, `id3v2_2_metadata_conv`) | `ID3V2_34_METADATA_CONV` etc. | ported | Entries and order identical. |
| 34 | `ff_id3v2_tags`, `ff_id3v2_4_tags`, `ff_id3v2_3_tags` | `ID3V2_TAGS` etc. | ported | |
| 35 | `ff_id3v2_picture_types` | `ID3V2_PICTURE_TYPES` | ported | |
| 36 | `ff_id3v2_mime_tags` | `ID3V2_MIME_TAGS` | ported | |
| 37 | `ff_id3v1_genre_str` (id3v1.c) | `ID3V1_GENRE_STR` | ported | All 192 entries. |
| 38 | `parse_tag` (id3v1.c) | `id3v1_parse_tag` | ported | |
| 39 | `get_string` (id3v1.c) | `get_string` | ported | Trailing-space trimming. |
| 40 | `ff_id3v1_read` (id3v1.c) | `id3v1_read` | ported | Tail 128 bytes when the IO is larger than the tag, position restored. |

Supporting ports used by id3v2.c: `AVDictionary`/`av_dict_get`/`av_dict_set`
(`dict_get`, `dict_set`), `ff_metadata_conv` (`metadata_conv`), the full
`avlanguage.c` table and `ff_convert_lang_to` (`convert_lang_to`),
`GET_UTF16`/`PUT_UTF8`, the AVIO read helpers, and zlib's `uncompress()`
semantics in `src/inflate.rs` (`uncompress` / `inflate_zlib` /
`inflate_raw`).

## id3v2enc.c

| # | C function | Rust | Status | Notes |
|---|---|---|---|---|
| 1 | `id3v2_put_size` | `id3v2_put_size` | ported | |
| 2 | `string_is_ascii` | `string_is_ascii` | ported | |
| 3 | `id3v2_encode_string` | `id3v2_encode_string` | ported | UTF-16 BOM + `avio_put_str16le`, else `avio_put_str`. |
| 4 | `id3v2_put_frame_header` | `id3v2_put_frame_header` | ported | v2.3 plain size, v2.4 syncsafe. |
| 5 | `id3v2_put_frame` | `id3v2_put_frame` | ported | |
| 6 | `id3v2_put_lang_descr_tag` | `id3v2_put_lang_descr_tag` | ported | |
| 7 | `id3v2_put_text_tag` | `id3v2_put_text_tag` | ported | |
| 8 | `id3v2_put_priv` | `id3v2_put_priv` | ported | Owner + `\xXX` unescaping, `AVERROR(EINVAL)` on a bad escape. |
| 9 | `is_valid_lang` | `is_valid_lang` | ported | |
| 10 | `id3v2_check_write_lang_descr_tag` | `id3v2_check_write_lang_descr_tag` | ported | Raw 4CC, `comment-<lang>`, `comment-<descr>-<lang>`, trailing dash. |
| 11 | `id3v2_check_write_tag` | `id3v2_check_write_tag` | ported | |
| 12 | `id3v2_3_metadata_split_date` | `id3v2_3_metadata_split_date` | ported | `YYYY-MM-DD` → TYER + TDAT. |
| 13 | `ff_id3v2_start` | `id3v2_start`, `Id3v2Writer::start` | ported | |
| 14 | `write_metadata` | `write_metadata` | ported | Conversion, v2.3 date split, v2.4 conversion, lang/text/PRIV/TXXX dispatch. |
| 15 | `write_ctoc` | `write_ctoc` | ported | |
| 16 | `write_chapter` | `write_chapter` | ported | Nested frames update `id3->len`; the CHAP header is written directly. |
| 17 | `ff_id3v2_write_metadata` | `Id3v2Writer::write_metadata` | ported | Includes `ff_standardize_creation_time`. |
| 18 | `ff_id3v2_write_apic` | `Id3v2Writer::write_apic` | ported (adapted) | `AVStream` is `(codec_id, metadata, data)`. |
| 19 | `ff_id3v2_finish` | `id3v2_finish` | ported | `av_clip(padding, 10, 2^28-1 - len)`, syncsafe size patch. |
| 20 | `ff_id3v2_write_simple` | `id3v2_write_simple` | ported | |
| 21 | `ID3v2EncContext` | `Id3v2EncContext` | ported | |
| 22 | `struct LangDescrTagMap` / `id3v2_lang_descr_tags` | inline array in `id3v2_check_write_lang_descr_tag` | ported | |
| 23 | `AVIOContext` dyn-buffer arguments | `Vec<u8>` | ported (adapted) | The byte stream is identical. |

`ff_standardize_creation_time` and its `av_parse_time` subset are ported with
a documented limit: relative ("now", "today", local time) forms are not
implemented; absolute timestamps without a zone are treated as UTC.

## Deviations and limits (summary)

1. `id3v2.c` zlib-compressed frames are inflated by the crate-local
   `src/inflate.rs` (DEFLATE, RFC 1950 header + Adler-32 check, destination
   size limit) instead of linking zlib, which is not a workspace dependency.
   Behaviour matches the `CONFIG_ZLIB` reference build.
2. `mp3dec.c` ReplayGain/peak from the Xing LAME extension and from
   `REPLAYGAIN_*` metadata are exported by the demuxer, but
   `AVCodecParameters` has no `coded_side_data` field: they are exposed as
   `Mp3Demuxer::replaygain()` (first entry, like `av_packet_side_data_get`)
   and `Mp3Demuxer::replaygain_entries()` (all entries in attach order). The
   muxer still accepts them through `Mp3Muxer::replaygain`.
3. `mp3dec.c` `usetoc` is exposed through `mp3_demuxer_options()` /
   `mp3_demuxer_class()` and `Mp3Demuxer::{option_object,set_option,get_option}`
   (bridging into the public `usetoc` field) because the local `InputFormat`
   trait has no open-time option hook; the TOC index lives on `Mp3Demuxer`
   because the local `AVStream` has no `index_entries`.
4. `mp3_read_packet` is modelled with whole-frame packets (the parser output)
   instead of 1024-byte chunks.
5. `mp3_seek`'s `-1` return is propagated; the `seek_frame_generic` fallback
   lives in `demux.c` outside the local `InputFormat` trait.
6. `mp3enc.c` buffering: without a seek operation on `AvioWrite`, the Xing
   frame and audio are held until the trailer and written in final order.
   Output bytes equal the C seekable-file path.
7. `AVFormatContext` has no `metadata_header_padding`; `Mp3Muxer::id3v2_padding`
   stands in.
8. Memory-management helpers of the C files (`*_free` functions, `av_freep`,
   `mp3_deinit`) are replaced by Rust ownership.

## Verification

`cargo test -p rustmpeg-formats-mp3 --lib --tests` (exit code 0):

```text
Running unittests src\lib.rs
running 37 tests
test result: ok. 37 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out

Running tests\oracle_id3v2.rs
running 19 tests
test result: ok. 19 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out

Running tests\oracle_mp3_demux.rs
running 4 tests
test result: ok. 4 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out

Running tests\oracle_mp3_extra.rs
running 22 tests
test result: ok. 22 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out

Running tests\oracle_mp3_mux.rs
running 8 tests
test result: ok. 8 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out

Running tests\oracle_mp3enc_mux.rs
running 6 tests
test result: ok. 6 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out
```

(96 tests. Doctests are not run: the workspace's generated rlib paths make
`rustdoc --test` fail to find `rustmpeg_codec_core`, unrelated to this crate's
code.)

## Oracle coverage

* `tests/oracle_mp3_extra.rs` - demuxer extensions (VBRI, iTunSMPB including
  the `sscanf` sign/`0x` forms fixture, Xing Info, concatenated file, Xing
  TOC, `mp3_sync`/`mp3_seek`, `mp3dec` AVOption table/class against
  `ffmpeg -h demuxer=mp3`, ID3v1 tail, ID3v2 writer/chapter test programs,
  `REPLAYGAIN_*` metadata export against ffprobe 9.1's Replay Gain side data)
  against stored ffprobe output and reference seek timestamps.
* `tests/oracle_id3v2.rs` - 40 ID3v2 fixtures (reader), including the
  zlib-compressed frame (`c_v24_compressed.mp3`) compared against stored
  ffprobe 9.1 tags, and byte-identical writer comparisons against reference
  tags for v2.3/v2.4, APIC, padding and chapters.
* `tests/oracle_mp3_demux.rs` - consecutive leading ID3v2 tags through the
  demuxer, case-insensitive iTunSMPB key lookup, ReplayGain export order
  (Xing/LAME then metadata tags), probe scores of real files.
* `tests/oracle_mp3enc_mux.rs` - byte-identical whole-file mux comparisons
  against reference `ffmpeg 9.1` output: CBR/v4 + ID3v1, VBR/v4, mono/v3,
  `write_xing=0`, `id3v2_version=0` + ID3v1 from native keys, 100-byte padding,
  attached picture (APIC) and ReplayGain (values taken from
  `Mp3Demuxer::replaygain()`), plus a demux round-trip.
