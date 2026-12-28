# FIFO pseudo-muxer oracle — rebuild instructions

The expected transcripts (`fifo_muxer_stdout.txt`, `fifo_crc_stdout.txt`)
were produced by gcc-compiled C harnesses linked against the *unmodified*
FFmpeg release/9.1 static libraries (commit `08fe207`, built `--disable-asm`,
installed at `/home/vscode/ffmpeg9-inst`). The Rust port
(`crates/rustmpeg-formats-raw/src/fifo.rs`) is replayed against them by
`tests/oracle_raw_fifo.rs`; the tests never invoke C or ffmpeg.

## 1. `fifo_muxer.c` — the verbatim upstream test tool

`fifo_muxer.c` is the **verbatim** `libavformat/tests/fifo_muxer.c` from
FFmpeg release/9.1 (LGPL-2.1-or-later, Jan Sebechlebsky). It `#define`s
`FIFO_TEST` and `#include`s `libavformat/fifo.c` directly, so it exercises
the real fifo muxer plus the private `fifo_test` inner muxer (the
`FailingMuxerPacketData` failure/recovery driver). It is kept here only as
the oracle source; nothing in the Rust crate includes it.

```sh
gcc -O2 -fwrapv \
    -include /home/vscode/ffmpeg9/libavutil/internal.h \
    -I/home/vscode/ffmpeg9 \
    -o fifo_muxer fifo_muxer.c \
    -L/home/vscode/ffmpeg9-inst/lib \
    -lavformat -lavcodec -lswresample -lswscale -lavutil \
    -lm -latomic -lbz2 -lz -lcurl -llzma -pthread
./fifo_muxer > fifo_muxer_stdout.txt 2> fifo_muxer_stderr.txt
```

* `-include libavutil/internal.h` supplies `NULL_IF_CONFIG_SMALL`, which the
  FFmpeg build reaches transitively (the macro body is identical:
  `CONFIG_SMALL == 0` → identity).
* stdout is deterministic (md5 `e0257154eb3a8d0159aa8eaab4dbf270`); stderr
  carries only `av_log` lines whose `[fifo @ 0x...]` prefix varies.
* The four cases: `nonfail test`, `recovery test`
  (`attempt_recovery=1:recovery_wait_time=0`, every write fails 3×),
  `overflow without packet dropping` (`queue_size=3`, 10 ms consumer) and
  `overflow with packet dropping` (`queue_size=3:drop_pkts_on_overflow=1`,
  50 ms consumer, producer must not block).

## 2. `fifo_crc_oracle.c` — public-API harness, byte-exact crc output

A small harness (written for this port) that drives the fifo muxer through
the public API with `fifo_format=crc` over real file URLs, exercising the
`av_guess_format` path, `fifo_mux_init`'s `ff_stream_clone`,
`ff_format_output_open` (`avio_open2` over the `file` protocol) and the
inner `avformat_write_header` / `av_write_frame` / `av_write_trailer`.
Six deterministic scenarios: `basic`, `queue2` (`queue_size=2`),
`timeshift` (`timeshift=5000us`), `flush` (mid-stream
`av_write_frame(oc, NULL)`), `twostream` (video 1/25 + audio 1/48000) and
`bigpts` (`pts_step=1000`).

```sh
gcc -O2 -fwrapv -I/home/vscode/ffmpeg9 \
    -o fifo_crc_oracle fifo_crc_oracle.c \
    -L/home/vscode/ffmpeg9-inst/lib \
    -lavformat -lavcodec -lswresample -lswscale -lavutil \
    -lm -latomic -lbz2 -lz -lcurl -llzma -pthread
./fifo_crc_oracle > fifo_crc_stdout.txt 2> fifo_crc_stderr.txt
```

* stdout is deterministic (md5 `594654a64b5378dd7a7aef9aebc571dd`): the
  return code of every call plus `file_len` / `file_hex` of the resulting
  `CRC=0x........\n` file.
* A `drop_pkts_on_overflow` scenario is deliberately absent: which packets
  survive the queue flush is timing-dependent (the crc muxer is too fast to
  force drops deterministically). The drop path is covered by oracle 1's
  `overflow with packet dropping` case.
* Trap: `AV_OPT_TYPE_DURATION` parses a *bare* number as **seconds** —
  `timeshift=5000` means 5000 s (the harness hung for 83 min until this was
  caught); use `5000us`.

## Layout

| file | role |
|---|---|
| `fifo_muxer.c` | verbatim upstream test tool (oracle 1 source) |
| `fifo_crc_oracle.c` | public-API crc harness (oracle 2 source) |
| `fifo_muxer_stdout.txt` | oracle 1 expected stdout |
| `fifo_crc_stdout.txt` | oracle 2 expected stdout |
| `BUILD.md` | this file |
