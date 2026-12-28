# Oracle for `libavfilter/textutils.c` (FFmpeg release/9.1)

`harness.c` `#include`s the **verbatim** upstream
`textutils.c` (downloaded from
<https://raw.githubusercontent.com/FFmpeg/FFmpeg/release/9.1/libavfilter/textutils.c>)
so the file-scope static functions `ff_expand_text_function_internal()` and
`ff_expand_text_function()` are visible, and links the static FFmpeg 9.1
`libavutil` installed in `/home/vscode/ffmpeg9-inst` (git `08fe207`,
`--disable-asm --enable-static`).

## Regenerate the fixture

```sh
mkdir -p /tmp/opencode/textutils
gcc -O2 -fwrapv -Wall -Wextra \
    -I/home/vscode/ffmpeg9 -I/home/vscode/ffmpeg9-inst/include -I. \
    -o /tmp/opencode/textutils/harness harness.c \
    -L/home/vscode/ffmpeg9-inst/lib -lavutil -lm -lz -latomic -pthread \
    -Wl,--wrap=av_gettime
TZ=UTC /tmp/opencode/textutils/harness > /tmp/opencode/textutils/oracle.txt
python3 -c 'import sys; sys.stdout.write(open("/tmp/opencode/textutils/oracle.txt","rb").read().hex()+"\n")' \
    > ../fixtures/oracle_filter_textutils.hex
```

* `-I/home/vscode/ffmpeg9` is required because the installed headers omit
  the internal `libavutil/time_internal.h` (included by `textutils.c`).
* `-Wl,--wrap=av_gettime` redirects the `av_gettime()` reference from
  `textutils.o` to the harness' `__wrap_av_gettime()`, which returns a
  per-case constant, making `ff_print_time()` deterministic.
* `TZ=UTC` makes `localtime_r()` == `gmtime_r()` so the Rust port (which
  has no timezone database) matches both.

## Determinism / excluded UB

* `ff_print_pts(..., "gmtime"/"localtime", ...)` with NaN/Inf `pts`:
  `(time_t)NaN` is `i64::MIN`, for which glibc `gmtime_r()` returns NULL
  leaving `struct tm` partially uninitialized — the C code then reads
  garbage.  These cases are excluded (no deterministic transcript).
* `gcd`/`bitand`/`bitor` expressions are excluded: they convert
  `double`→`int64`, where the `rustmpeg-util` `eval.c` port deliberately
  saturates while C `cvttsd2si` returns `i64::MIN` (documented UB
  deviation of that port).
* `time()` expressions are excluded (wall clock).
* `while(1, ...)` is excluded (infinite loop).

## Wire format

One record per case (all integers/f64 native little-endian x86-64):

```text
CASE <kind> <name>
IN <hex of the exact bytes the Rust side reconstructs as input>
OUT <hex of the exact bytes the Rust side must produce>
```

Kinds:

| kind | input | output |
| --- | --- | --- |
| `expand` | `u32 size_max, u32 text_len, text` | `i32 ret, u32 bp_len, u32 bp_size, u32 nbytes, bytes` |
| `expand_null` | `u32 size_max` | same as `expand` |
| `expand_func` | `u32 start_pos, u32 text_len, text, u32 size_max` | `i32 ret, u32 new_pos, u32 bp_len, u32 bp_size, u32 nbytes, bytes` |
| `print_pts` | `f64 pts, u8 has_delta, optstr delta, str fmt, optstr strftime_fmt` | `i32 ret, u32 bp_len, u32 bp_size, u32 nbytes, bytes` |
| `print_time` | `i64 fake_unow, u8 localtime, optstr strftime_fmt` | same as `print_pts` |
| `print_eval_expr` | `u32 expr_len, expr, f64 x, f64 y, f64 z` | same as `print_pts` |
| `print_fmt_expr` | `u32 expr_len, expr, f64 x, f64 y, f64 z, u8 format, i32 positions` | same as `print_pts` |
| `load_textfile` | `u32 mode, u32 content_len, content` | `i32 ret, u32 has_size, u32 text_size, u32 text_len, text` |
| `is_newline` | `u32 c` | `i32 result` |

`optstr` is `u8 present`, then a length-prefixed string.  `size_max`
`0` = `AV_BPRINT_SIZE_COUNT_ONLY`, `1` = `AV_BPRINT_SIZE_AUTOMATIC`,
`0xffffffff` = `AV_BPRINT_SIZE_UNLIMITED`, else the exact
`AVBPrint::av_bprint_init(0, size_max)`.

The expansion function table (`echo`, `concat`, `upper`, `const`, `fail`,
`many`, `empty`) and the eval tables (`x`/`y`/`z`,
`add2`/`mul2`/`ctxadd`/`bad`) are fixed and mirrored verbatim in
`../oracle_filter_textutils.rs`.

## Coverage

3500 cases: every expansion escape/quote/overflow path (including the
16-token `argv` drop quirk, embedded NULs, UTF-8, AVBPrint
COUNT_ONLY/AUTOMATIC/truncated buffers), `flt`/`hms`/`hms24hh` over
NaN/Inf/i64-boundary doubles, `gmtime`/`localtime` over 8 strftime
formats and 13 timestamps, 23 delta strings, `%[1-6]N` fractional
seconds over 12 fake times × 35 formats × localtime/UTC, 73
expressions × 9 variable triples, 28 values × 8 format chars × 6
zero-pad widths, 19 file contents × 11 load modes, and the newline
predicate.
