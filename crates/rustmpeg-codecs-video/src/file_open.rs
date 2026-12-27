//! `libavcodec/file_open.c` (FFmpeg release/9.1) port: UTF-8 aware `open()`
//! wrappers and temporary-file creation.
//!
//! Upstream `libavcodec/file_open.c` is a one-line translation unit:
//!
//! ```c
//! #include "libavutil/file_open.c"
//! ```
//!
//! so this module is a literal port of `libavutil/file_open.c` (release/9.1)
//! into the libavcodec-side crate. `rustmpeg-util`'s `file_open` module is the
//! parallel port of the same C text for the libavutil side; the two are kept
//! behaviorally equivalent (the oracle test cross-checks them). The `O_*` flag
//! bits, POSIX errno values and the `io::Error` -> errno mapping are shared
//! with `rustmpeg-util` so both translation units observe identical values,
//! exactly as the two C TUs include the same headers.
//!
//! API mapping vs the C header (`libavutil/file_open.h`):
//! * `avpriv_open()` returns [`File`] instead of a raw `int` fd; the variadic
//!   `mode_t` becomes an explicit `u32` argument (C only reads it when
//!   `O_CREAT` is set; the port zeroes it otherwise, exactly like the C local
//!   `mode = 0`).
//! * `avpriv_fopen_utf8()` returns [`File`] instead of `FILE *` after the same
//!   literal mode-string switch (`r`/`w`/`a`, then `+`/`b`, anything else is
//!   `EINVAL`).
//! * `avpriv_tempfile()` returns `(File, PathBuf)`; `mkstemp`'s `XXXXXX`
//!   suffix is a random 6-character alphanumeric token.
//!
//! On Windows C converts the UTF-8 name to wide characters (`_wsopen`); Rust
//! `Path`/`str` file APIs are already Unicode, so that layer disappears.
//! `O_CLOEXEC`/`O_NOINHERIT` are no-ops (Rust opens non-inheritable,
//! close-on-exec handles), so the `fcntl(F_SETFD, FD_CLOEXEC)` step is a
//! no-op too. Errors are the negative `AVERROR(errno)` values: `io::Error` is
//! mapped to the POSIX errno table used across this port, so codes stay
//! platform independent.
//!
//! # Platform-dependent C behavior
//!
//! `open(O_RDONLY|O_TRUNC)` differs between C runtimes: MSVCRT rejects the
//! flag combination with `EINVAL`, while Linux truncates (or returns `ENOENT`
//! for a missing file). This port follows `OpenOptions`' native `EINVAL`,
//! matching MSVCRT and `rustmpeg-util`'s parallel port (verified against a
//! gcc-compiled C oracle, see the oracle test).
//!
//! # C source (release/9.1, `libavutil/file_open.c`)
//!
//! ```c
//! int avpriv_open(const char *filename, int flags, ...)
//! {
//!     int fd;
//!     unsigned int mode = 0;
//!     va_list ap;
//!
//!     va_start(ap, flags);
//!     if (flags & O_CREAT)
//!         mode = va_arg(ap, unsigned int);
//!     va_end(ap);
//!
//! #ifdef O_CLOEXEC
//!     flags |= O_CLOEXEC;
//! #endif
//! #ifdef O_NOINHERIT
//!     flags |= O_NOINHERIT;
//! #endif
//!
//!     fd = open(filename, flags, mode);
//! #if HAVE_FCNTL
//!     if (fd != -1) {
//!         if (fcntl(fd, F_SETFD, FD_CLOEXEC) == -1)
//!             av_log(NULL, AV_LOG_DEBUG, "Failed to set close on exec\n");
//!     }
//! #endif
//!
//!     return fd;
//! }
//! ```
//!
//! The `win32_open()` helper (`#ifdef _WIN32`) and the `FILE *` return of
//! `avpriv_fopen_utf8()` are mapped as described in the module docs.

use std::fs::{File, OpenOptions};
use std::io;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use rustmpeg_util::error::averror;
use rustmpeg_util::log::{av_log, AV_LOG_ERROR};
use rustmpeg_util::opt::{AVClass, OptObject};
use rustmpeg_util::version::LIBAVUTIL_VERSION_INT;

// The C file includes the platform's <fcntl.h>/<errno.h>; this port shares the
// workspace-wide POSIX values from `rustmpeg-util` so both TUs agree.
pub use rustmpeg_util::file_open::{
    EACCES, EBADF, EEXIST, EIO, EINVAL, ENOMEM, ENOSPC, ENOENT, EPIPE, ERANGE, ENOSYS, O_APPEND,
    O_BINARY, O_CLOEXEC, O_CREAT, O_EXCL, O_NOINHERIT, O_RDONLY, O_RDWR, O_TRUNC, O_WRONLY,
    from_io_error,
};

/// `file_log_ctx_class.class_name` (`"TEMPFILE"`).
pub const FILE_LOG_CTX_CLASS_NAME: &str = "TEMPFILE";

/// The `FileLogContext` class of file_open.c: `log_offset` lives at offset 4
/// and `av_log` adds it to the level (for levels >= `AV_LOG_FATAL`).
///
/// The C `void *log_ctx` parent-log-context pointer is dropped: the Rust API
/// has no opaque log context, so `parent_log_context_offset` stays 0 (no
/// parent propagation). The offset is an index into the [`OptObject`] byte
/// buffer (not a C struct offset); 4 keeps this port identical to
/// `rustmpeg-util`'s.
///
/// # Errors
/// Never returns an error.
#[must_use]
pub fn file_log_ctx(class_name: &'static str, log_offset: i32) -> OptObject {
    let class = AVClass {
        class_name,
        version: LIBAVUTIL_VERSION_INT,
        log_level_offset_offset: 4,
        ..AVClass::new(class_name)
    };
    let mut obj = OptObject::with_size(Arc::new(class), 8);
    obj.set_log_level_offset(log_offset);
    obj
}

/// Rust-side helper: the mode-string switch of [`avpriv_fopen_utf8`], factored
/// out so the parser is directly testable. Not a C symbol.
///
/// Returns the `O_*` access bitmask, or `AVERROR(EINVAL)` for a mode string
/// the C `switch`/`while` would reject. A `'\0'` terminates the mode, matching
/// C string semantics.
///
/// # Errors
/// Returns `AVERROR(EINVAL)` (`errno = EINVAL` in C) when the mode string is
/// not `r`/`w`/`a` followed by only `+`/`b` characters.
#[must_use = "the access bitmask is the result"]
pub fn fopen_access(mode: &str) -> Result<i32, i32> {
    let mut chars = mode.chars();
    let mut access = match chars.next() {
        Some('r') => O_RDONLY,
        Some('w') => O_CREAT | O_WRONLY | O_TRUNC,
        Some('a') => O_CREAT | O_WRONLY | O_APPEND,
        _ => return Err(averror(EINVAL)), // C: errno = EINVAL; return NULL;
    };
    for m in chars {
        if m == '\0' {
            break; // C string terminator
        }
        match m {
            '+' => {
                access &= !(O_RDONLY | O_WRONLY);
                access |= O_RDWR;
            }
            'b' => {
                // O_BINARY is 0 in this port: no text/binary distinction.
                access |= O_BINARY;
            }
            _ => return Err(averror(EINVAL)),
        }
    }
    Ok(access)
}

/// `int avpriv_open(const char *filename, int flags, ...)`.
///
/// `mode` is the variadic `mode_t` argument (only read when `O_CREAT` is set;
/// C initializes the local to 0 otherwise, which the port reproduces).
///
/// # Errors
/// Returns `AVERROR(errno)` when the OS open fails, or `AVERROR(EINVAL)` when
/// the access mode (`flags & O_ACCMODE`) is 3.
#[must_use = "C marks avpriv_open av_warn_unused_result"]
pub fn avpriv_open(filename: &str, flags: i32, mode: u32) -> Result<File, i32> {
    // va_arg(ap, unsigned int): only evaluated when O_CREAT is set.
    let mode = if flags & O_CREAT != 0 { mode } else { 0 };

    // #ifdef O_CLOEXEC / #ifdef O_NOINHERIT: both are 0 in this port (Rust
    // opens non-inheritable, close-on-exec handles), so these ORs are no-ops.
    let flags = flags | O_CLOEXEC | O_NOINHERIT;

    // #ifdef _WIN32: #define open win32_open. The UTF-8 -> wchar_t conversion
    // and the _wsopen/_sopen fallback collapse into OpenOptions::open, which
    // is already Unicode. #if HAVE_FCNTL: fcntl(F_SETFD, FD_CLOEXEC) is a
    // no-op for the same reason (Rust sets FD_CLOEXEC at open time).
    let mut opts = OpenOptions::new();

    let access = flags & (O_RDONLY | O_WRONLY | O_RDWR);
    match access {
        O_RDONLY => {
            opts.read(true);
        }
        O_WRONLY => {
            opts.write(true);
        }
        O_RDWR => {
            opts.read(true);
            opts.write(true);
        }
        _ => return Err(averror(EINVAL)), // O_ACCMODE == 3 is invalid
    }

    let create = flags & O_CREAT != 0;
    let exclusive = flags & O_EXCL != 0;
    let truncate = flags & O_TRUNC != 0;
    let append = flags & O_APPEND != 0;

    #[cfg(unix)]
    let set_mode = |opts: &mut OpenOptions| {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(mode);
    };
    #[cfg(not(unix))]
    let set_mode = |_opts: &mut OpenOptions| {
        let _ = mode;
    };

    if create && access == O_RDONLY {
        // C permits open(O_RDONLY|O_CREAT); OpenOptions cannot express
        // read-only + create, so perform the two opens the kernel path
        // performs: create (and truncate) with a write handle, then reopen
        // read-only. Documented limit: not atomic (a TOCTOU window exists
        // between the two opens); C's single open() is atomic.
        let mut create_opts = OpenOptions::new();
        create_opts.write(true);
        if exclusive {
            create_opts.create_new(true);
        } else {
            create_opts.create(true);
        }
        if truncate {
            create_opts.truncate(true);
        }
        set_mode(&mut create_opts);
        create_opts
            .open(filename)
            .map_err(|e| averror(from_io_error(&e)))?;
    } else {
        if create {
            if exclusive {
                opts.create_new(true);
            } else {
                opts.create(true);
            }
        }
        if truncate {
            opts.truncate(true);
        }
        if append && access != O_RDONLY {
            opts.append(true);
        }
        set_mode(&mut opts);
    }

    opts.open(filename)
        .map_err(|e| averror(from_io_error(&e)))
}

/// `FILE *avpriv_fopen_utf8(const char *path, const char *mode)`.
///
/// The C mode parser is kept literally (see [`fopen_access`]); `NULL` with
/// `errno = EINVAL` becomes `Err(AVERROR(EINVAL))`.
///
/// # Errors
/// Returns `AVERROR(EINVAL)` for a bad mode string, or the `AVERROR(errno)`
/// from [`avpriv_open`].
#[must_use = "the File must be kept open or explicitly dropped"]
pub fn avpriv_fopen_utf8(path: &str, mode: &str) -> Result<File, i32> {
    let access = fopen_access(mode)?;
    avpriv_open(path, access, 0o666)
}

/// `mkstemp()`'s random `XXXXXX`: 6 characters from `[a-zA-Z0-9]`.
fn random_suffix() -> String {
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    const CHARS: &[u8] = b"abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789";

    let mut s = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| u64::try_from(d.as_nanos()).unwrap_or(u64::MAX))
        .unwrap_or(0)
        ^ u64::from(std::process::id());
    s = s
        .wrapping_mul(6364136223846793005)
        .wrapping_add(COUNTER.fetch_add(1, Ordering::Relaxed));
    (0..6)
        .map(|_| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            CHARS[((s >> 33) as usize) % CHARS.len()] as char
        })
        .collect()
}

/// `int avpriv_tempfile(const char *prefix, char **filename, int log_offset,
///                     void *log_ctx)`.
///
/// Returns the open file and its name. Like C it first tries the system
/// temporary directory and then the current directory (the `_WIN32` retry).
///
/// Documented limits vs C:
/// * C uses the literal `"/tmp/"` prefix (and retries `"./"` on Windows,
///   Android and DJGPP); the port uses [`std::env::temp_dir`] (which honours
///   `TMPDIR`/`TMP`/`TEMP`) and then `"./"` on every platform.
/// * The port always uses the `HAVE_MKSTEMP` path; the `HAVE_TEMPNAM` and
///   `AVERROR(ENOSYS)` fallbacks are unreachable (Rust can always create a
///   unique file).
/// * `mkstemp`'s random name is a 6-character `[a-zA-Z0-9]` token; the exact
///   characters are not reproducible (C's are random too).
/// * The C `void *log_ctx` parent-log-context pointer is dropped (see
///   [`file_log_ctx`]).
///
/// # Errors
/// Returns `AVERROR(ENOMEM)` when the name cannot be allocated (not reachable:
/// Rust `String` allocation aborts), or `AVERROR(errno)` from the last failed
/// `open`, after logging `ff_tempfile: Cannot open temporary file %s`.
#[must_use = "the File and name must be kept or explicitly dropped"]
pub fn avpriv_tempfile(prefix: &str, log_offset: i32) -> Result<(File, PathBuf), i32> {
    let ctx = file_log_ctx(FILE_LOG_CTX_CLASS_NAME, log_offset);
    let mut last_name = PathBuf::new();
    let mut last_err = EIO;

    for dir in [std::env::temp_dir(), PathBuf::from(".")] {
        for _ in 0..100 {
            let candidate = dir.join(format!("{prefix}{}", random_suffix()));
            let mut opts = OpenOptions::new();
            opts.read(true).write(true).create_new(true);
            #[cfg(unix)]
            {
                use std::os::unix::fs::OpenOptionsExt;
                // mkstemp creates the file 0600.
                opts.mode(0o600);
            }
            match opts.open(&candidate) {
                Ok(file) => return Ok((file, candidate)),
                Err(e) if e.kind() == io::ErrorKind::AlreadyExists => {
                    last_name = candidate;
                    continue;
                }
                Err(e) => {
                    last_err = from_io_error(&e);
                    last_name = candidate;
                    break;
                }
            }
        }
    }

    av_log(
        Some(&ctx),
        AV_LOG_ERROR,
        &format!(
            "ff_tempfile: Cannot open temporary file {}\n",
            last_name.display()
        ),
    );
    Err(averror(last_err))
}

#[cfg(test)]
mod tests {
    use super::*;
    use rustmpeg_util::log::{
        av_log_default_callback, av_log_set_callback, AV_LOG_ERROR, AV_LOG_FATAL,
    };
    use std::io::{Read, Write};
    use std::sync::Mutex;

    fn scratch_dir(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "rustmpeg_video_file_open_{tag}_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("scratch dir");
        dir
    }

    /// Decode a hex fixture, ignoring ASCII whitespace (the constants are
    /// wrapped at 96 columns for readability).
    fn hex_bytes(s: &str) -> Vec<u8> {
        let nibbles: Vec<u8> = s
            .bytes()
            .filter(|b| !b.is_ascii_whitespace())
            .map(|b| {
                (b as char)
                    .to_digit(16)
                    .unwrap_or_else(|| panic!("bad hex digit {b}")) as u8
            })
            .collect();
        assert_eq!(nibbles.len() % 2, 0, "odd hex length");
        nibbles
            .chunks(2)
            .map(|p| (p[0] << 4) | p[1])
            .collect()
    }

    /// Hex fixture: repeated `[u8 len][mode bytes][i32 access LE][u8 ok]`.
    /// `access` is the `O_*` bitmask the C switch computes; `ok = 1` means the
    /// C function proceeds to `open()`, `ok = 0` means `NULL` + `EINVAL`.
    const MODE_TABLE_HEX: &str = "
    01720000000001027262000000000102722b020000000103722b6202000000010372622b020000000103722b2b020000
    000104722b622b020000000103726262000000000101774102000001027762410200000102772b42020000010377622b
    420200000103772b62420200000101614104000001026162410400000102612b42040000010361622b42040000010361
    2b62420400000100ffffffff000178ffffffff0002727affffffff00027277ffffffff00027272ffffffff00027777ff
    ffffff00012bffffffff000152ffffffff00027220ffffffff000372c3a9ffffffff00037200780000000001
    ";

    #[test]
    fn file_open_mode_parser_matches_c_switch() {
        let bytes = hex_bytes(MODE_TABLE_HEX);
        let mut i = 0;
        let mut cases = 0;
        while i < bytes.len() {
            let len = usize::from(bytes[i]);
            i += 1;
            let mode = String::from_utf8_lossy(&bytes[i..i + len]).into_owned();
            i += len;
            let access = i32::from_le_bytes(bytes[i..i + 4].try_into().unwrap());
            i += 4;
            let ok = bytes[i] != 0;
            i += 1;
            cases += 1;
            match fopen_access(&mode) {
                Ok(got) => {
                    assert!(ok, "mode {mode:?} should be rejected");
                    assert_eq!(got, access, "mode {mode:?} access bits");
                }
                Err(got) => {
                    assert!(!ok, "mode {mode:?} should be accepted");
                    assert_eq!(got, averror(EINVAL), "mode {mode:?} error");
                }
            }
        }
        assert_eq!(cases, 29, "fixture case count");
    }

    /// Hex fixture: repeated `[i32 flags LE][i32 expected_err LE]`.
    /// `expected_err == 0` means `avpriv_open` succeeds; otherwise it is the
    /// `AVERROR(errno)`. The file is removed before every case, so `O_CREAT`
    /// is required to succeed.
    const FLAG_TABLE_HEX: &str = "
    00000000feffffff01000000feffffff02000000feffffff03000000eaffffff40000000000000004202000000000000
    c10000000000000002040000feffffff01040000feffffff00040000feffffffc2020000000000004000000000000000
    00020000eaffffff80000000feffffffffffff7feaffffffffffffffeaffffff01000000feffffff02000000feffffff
    c200000000000000c0000000000000004100000000000000420000000000000041020000000000004002000000000000
    00020000eaffffff400200000000000080020000eaffffffc002000000000000
    ";

    #[test]
    fn file_open_flag_table_matches_c_open() {
        let dir = scratch_dir("flags");
        let path = dir.join("flag.tmp");
        let path_s = path.to_str().unwrap().to_string();
        let bytes = hex_bytes(FLAG_TABLE_HEX);
        let mut i = 0;
        let mut cases = 0;
        while i < bytes.len() {
            let flags = i32::from_le_bytes(bytes[i..i + 4].try_into().unwrap());
            i += 4;
            let expected = i32::from_le_bytes(bytes[i..i + 4].try_into().unwrap());
            i += 4;
            cases += 1;
            let _ = std::fs::remove_file(&path);
            let got = avpriv_open(&path_s, flags, 0o666)
                .map(|_| 0)
                .unwrap_or_else(|e| e);
            assert_eq!(got, expected, "flags {flags:#x}");
        }
        assert_eq!(cases, 28, "fixture case count");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn file_open_avpriv_open_semantics() {
        let dir = scratch_dir("open");
        let path = dir.join("open_test.tmp");
        let path_s = path.to_str().unwrap().to_string();

        // create + truncate, write through the handle.
        let mut f = avpriv_open(&path_s, O_RDWR | O_CREAT | O_TRUNC, 0o666).expect("create");
        f.write_all(b"hello file_open\n").unwrap();
        drop(f);
        assert!(path.exists());

        // reopen read-only.
        let mut f = avpriv_open(&path_s, O_RDONLY, 0).expect("reopen");
        let mut buf = [0u8; 64];
        let n = f.read(&mut buf).unwrap();
        assert_eq!(&buf[..n], b"hello file_open\n");
        drop(f);

        // append, then truncate (the C harness prints truncated size 0).
        let mut f = avpriv_open(&path_s, O_WRONLY | O_APPEND, 0).expect("append");
        f.write_all(b"appended\n").unwrap();
        drop(f);
        assert_eq!(std::fs::metadata(&path).unwrap().len(), 25);
        let f = avpriv_open(&path_s, O_WRONLY | O_TRUNC, 0).expect("trunc");
        drop(f);
        assert_eq!(std::fs::metadata(&path).unwrap().len(), 0);

        // missing file without O_CREAT.
        assert_eq!(
            avpriv_open("no_such_file_xyz", O_RDONLY, 0).unwrap_err(),
            averror(ENOENT)
        );

        // O_EXCL on an existing file.
        assert_eq!(
            avpriv_open(&path_s, O_WRONLY | O_CREAT | O_EXCL, 0o666).unwrap_err(),
            averror(EEXIST)
        );

        // O_RDONLY|O_CREAT is valid in C: create first, then reopen read-only.
        let created = dir.join("created_readonly.tmp");
        let created_s = created.to_str().unwrap().to_string();
        let f = avpriv_open(&created_s, O_RDONLY | O_CREAT, 0o666).expect("create read-only");
        assert!(created.exists());
        drop(f);

        // O_RDONLY|O_CREAT|O_EXCL on a fresh file also works.
        let created2 = dir.join("created_excl.tmp");
        let created2_s = created2.to_str().unwrap().to_string();
        drop(avpriv_open(&created2_s, O_RDONLY | O_CREAT | O_EXCL, 0o666).expect("excl"));
        assert_eq!(
            avpriv_open(&created2_s, O_RDONLY | O_CREAT | O_EXCL, 0o666).unwrap_err(),
            averror(EEXIST)
        );

        // O_ACCMODE == 3 is rejected like open() does.
        assert_eq!(avpriv_open(&path_s, 3, 0).unwrap_err(), averror(EINVAL));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn file_open_fopen_utf8_modes() {
        let dir = scratch_dir("fopen");
        let path = dir.join("fopen.tmp");
        let path_s = path.to_str().unwrap().to_string();

        let mut f = avpriv_fopen_utf8(&path_s, "w+").expect("w+");
        f.write_all(b"fopen\n").unwrap();
        drop(f);
        assert!(avpriv_fopen_utf8(&path_s, "rb").is_ok());
        assert!(avpriv_fopen_utf8(&path_s, "r+b").is_ok());
        assert!(avpriv_fopen_utf8(&path_s, "a+").is_ok());
        assert!(avpriv_fopen_utf8(&path_s, "wb").is_ok());

        // The C switch accepts only r/w/a then '+'/'b'.
        for bad in ["x", "", "rz", "rw", "+"] {
            assert_eq!(
                avpriv_fopen_utf8(&path_s, bad).unwrap_err(),
                averror(EINVAL),
                "mode {bad:?}"
            );
        }
        // "r++" is accepted by the C loop (both '+' chars set O_RDWR).
        assert!(avpriv_fopen_utf8(&path_s, "r++").is_ok());

        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Hex fixture: 512 deterministic bytes (LCG, no randomness) used for the
    /// byte-exact write/read round-trip.
    const FILE_CONTENT_HEX: &str = "
    71471d94ec8993c744bcd8cfcb3cc5a66819a8e6caa4e23b69bd418941da1edc4ed83613c682494c19e2740ea94a4f39
    4920c6ae776db8be592551547a3428e1414d180a3571de14f241770bea0537b5dd78a93a16592a906bb244a8f2e6cb5a
    837eba11f2b0cb3609b3d85e48c5f4325cf848225fc0afc9d53e111e624a80604d4314c0b59687cb950f8f9e79e2ffc8
    fd789cfd0afbc080d0a0b14e83b7be0bd5741fae367b8aebce2d956336b5cf8efad19c64cf60d4ce95b01bd00b85fe73
    54e9d2732db74dadebe5e1473794dc9d8ad941ef664964cb5a47473bb30db7af027b26a952a2472b26106ce035d99f0c
    e46a8235870de78f583b2e2833a562d8170112e65d95f17ab6842dc7e6dc8ff5425b57cfea04d531c766c72f43a77606
    cb538fc306e7c2b5d21b1c9403f3256eda84b9554787a7cadf9f0be79b6a6b50564994d804f033f2b3ac32de4477d88f
    e6be9f5e56ecd471d7bef1e9f346bacff0bc1abc1108bb4a9210673e61c121729cdf0283ce8dd540e99c72cd0393db9a
    d1821808e487d2d5a51db14b1128772d35c1d95c69c1214c4c0f852b83aa44cb3075865334c6f1aa25ad0b9f0e0452d8
    e93b1d81dde031b038f1229a2be27078476c5d37bb1b8fe24a966ad00fad2b8df125c589e4437c82e41942b3b292d4ba
    4d3f944a2fe025954db2c976cb7c7a628357c90d34407adb8a5fdd0dd214eaa8
    ";

    #[test]
    fn file_open_content_roundtrip() {
        let content = hex_bytes(FILE_CONTENT_HEX);
        assert_eq!(content.len(), 512);
        let dir = scratch_dir("content");
        let path = dir.join("content.bin");
        let path_s = path.to_str().unwrap().to_string();

        let mut f = avpriv_open(&path_s, O_RDWR | O_CREAT | O_TRUNC, 0o666).expect("create");
        f.write_all(&content).unwrap();
        drop(f);

        let mut f = avpriv_fopen_utf8(&path_s, "rb").expect("reopen");
        let mut buf = Vec::new();
        f.read_to_end(&mut buf).unwrap();
        assert_eq!(buf, content, "byte-exact round-trip");

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn file_open_tempfile_properties() {
        let (file, name) = avpriv_tempfile("w190", 0).expect("tempfile");
        assert!(name.exists());
        assert!(
            name.file_name()
                .unwrap()
                .to_str()
                .unwrap()
                .starts_with("w190")
        );
        let (file2, name2) = avpriv_tempfile("w190", 0).expect("tempfile 2");
        assert_ne!(name, name2);
        assert!(file2.metadata().unwrap().is_file());
        drop(file);
        drop(file2);
        std::fs::remove_file(&name).unwrap();
        std::fs::remove_file(&name2).unwrap();
    }

    #[test]
    fn file_open_log_ctx_offset() {
        static LOG_LOCK: Mutex<()> = Mutex::new(());
        static CAPTURE: Mutex<Vec<(i32, String)>> = Mutex::new(Vec::new());

        // Unique prefix so no other test's logging can pollute the capture.
        const PROBE: &str = "rustmpeg_file_open_log_probe_";

        fn capture(_avcl: Option<&OptObject>, level: i32, msg: &str) {
            if let Some(rest) = msg.strip_prefix("rustmpeg_file_open_log_probe_") {
                CAPTURE
                    .lock()
                    .unwrap()
                    .push((level, rest.to_string()));
            }
        }

        let _g = LOG_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let ctx = file_log_ctx(FILE_LOG_CTX_CLASS_NAME, 7);
        assert_eq!(ctx.class().class_name, "TEMPFILE");
        assert_eq!(ctx.class().version, LIBAVUTIL_VERSION_INT);
        assert_eq!(ctx.class().log_level_offset_offset, 4);
        assert_eq!(ctx.class().parent_log_context_offset, 0);
        assert_eq!(ctx.log_level_offset(), 7);

        CAPTURE.lock().unwrap().clear();
        av_log_set_callback(Some(capture));
        av_log(Some(&ctx), AV_LOG_ERROR, &format!("{PROBE}boom\n"));
        av_log(Some(&ctx), AV_LOG_FATAL, &format!("{PROBE}fatal\n"));
        av_log(None, AV_LOG_ERROR, &format!("{PROBE}plain\n"));
        av_log_set_callback(Some(av_log_default_callback));
        let log = CAPTURE.lock().unwrap().clone();
        drop(_g);

        // av_log adds log_offset for levels >= AV_LOG_FATAL (8 <= 16, 8).
        assert_eq!(log[0].0, AV_LOG_ERROR + 7);
        assert_eq!(log[0].1, "boom\n");
        assert_eq!(log[1].0, AV_LOG_FATAL + 7);
        assert_eq!(log[1].1, "fatal\n");
        assert_eq!(log[2].0, AV_LOG_ERROR, "no class -> no offset");
    }
}