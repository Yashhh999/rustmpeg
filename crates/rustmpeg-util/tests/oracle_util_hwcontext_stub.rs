//! Oracle test for [`rustmpeg_util::hwcontext_stub`] — the port of
//! `libavutil/hwcontext_stub.c` (FFmpeg release/9.1).
//!
//! # What is being tested
//!
//! The C file is the `!CONFIG_VULKAN` fallback: it defines the two public
//! Vulkan hwcontext entry points (`av_vkfmt_from_pixfmt`, `av_vk_frame_alloc`)
//! as unconditional NULL returns. Neither symbol has a CLI surface (they are
//! only reachable from the Vulkan hwcontext glue), so the oracle has two
//! layers:
//!
//! 1. **Known-answer tests** (always run): the full pixel-format sweep and
//!    repeated allocation calls must all yield exactly the null pointer.
//! 2. **Build-configuration oracle** (skips when no system FFmpeg is on
//!    PATH): `ffmpeg -hwaccels` lists `vulkan` *iff* the oracle build has
//!    `CONFIG_VULKAN=1`, i.e. iff upstream compiled `hwcontext_vulkan.c`
//!    instead of `hwcontext_stub.c` (libavutil/Makefile:
//!    `OBJS-$(!CONFIG_VULKAN) += hwcontext_stub.o`). A build *without*
//!    Vulkan compiles exactly the ported file, so its two entry points
//!    return NULL for every input — the contract the known-answer tests pin.
//!    The captured fixtures are the byte-exact stdout/stderr of the Gyan
//!    9.1-full build (`ffmpeg -version`, `ffmpeg -hwaccels`,
//!    `ffprobe -version`); when the same binary is on PATH the live output
//!    must match them byte-for-byte.
//!
//! # Fixture capture
//!
//! Captured with byte-transparent cmd redirection (PowerShell text capture
//! would mangle the CRLF line endings that the Windows CRT emits):
//!
//! ```text
//! ffmpeg -version  > ffmpeg_version_stdout.bin  2> ffmpeg_version_stderr.bin
//! ffmpeg -hwaccels > ffmpeg_hwaccels_stdout.bin 2> ffmpeg_hwaccels_stderr.bin
//! ffprobe -version > ffprobe_version_stdout.bin 2> ffprobe_version_stderr.bin
//! ```
//!
//! Oracle binary: Gyan FFmpeg 9.1-full_build-www.gyan.dev (WinGet), libavutil
//! 61.19.100, `--enable-vulkan`.

use std::path::{Path, PathBuf};
use std::process::Command;

// ---------------------------------------------------------------------------
// Captured oracle fixtures (hex-encoded, byte-exact)
// ---------------------------------------------------------------------------

/// Byte-exact stdout of `ffmpeg -version`: unindented banner (show_version
/// installs log_callback_help, which vfprintf's to stdout), CRLF line
/// endings, trailing "Exiting with exit code 0".
const ORACLE_FFMPEG_VERSION_STDOUT_HEX: &str = "66666d7065672076657273696f6e20392e312d66756c6c5f6275696c642d7777772e6779616e2e64657620436f707972696768742028632920323030302d32303236207468652046466d70656720646576656c6f706572730d0a6275696c742077697468206763632031362e322e302028526576362c204275696c74206279204d535953322070726f6a656374290d0a636f6e66696775726174696f6e3a202d2d656e61626c652d67706c202d2d656e61626c652d76657273696f6e33202d2d656e61626c652d737461746963202d2d64697361626c652d77333274687265616473202d2d64697361626c652d6175746f646574656374202d2d656e61626c652d636169726f202d2d656e61626c652d666f6e74636f6e666967202d2d656e61626c652d69636f6e76202d2d656e61626c652d676e75746c73202d2d656e61626c652d6c636d7332202d2d656e61626c652d6c6962786d6c32202d2d656e61626c652d676d70202d2d656e61626c652d627a6c6962202d2d656e61626c652d6c7a6d61202d2d656e61626c652d6c6962736e61707079202d2d656e61626c652d7a6c6962202d2d656e61626c652d6c69626375726c202d2d656e61626c652d6c69627261626269746d71202d2d656e61626c652d6c696272697374202d2d656e61626c652d6c6962737274202d2d656e61626c652d6c6962737368202d2d656e61626c652d6c69627a6d71202d2d656e61626c652d61766973796e7468202d2d656e61626c652d6c6962626c75726179202d2d656e61626c652d6c696263616361202d2d656e61626c652d6c69626476646e6176202d2d656e61626c652d6c696264766472656164202d2d656e61626c652d73646c32202d2d656e61626c652d7661706f757273796e7468202d2d656e61626c652d6c696261726962623234202d2d656e61626c652d6c69626172696263617074696f6e202d2d656e61626c652d6c69626461763164202d2d656e61626c652d6c69626461767332202d2d656e61626c652d6c69626c636576632d646563202d2d656e61626c652d6c69626f70656e6a706567202d2d656e61626c652d6c69627175697263202d2d656e61626c652d6c6962756176733364202d2d656e61626c652d6c696278657664202d2d656e61626c652d6c69627a766269202d2d656e61626c652d6c696261737463656e63202d2d656e61626c652d6c69626f617076202d2d656e61626c652d6c69627172656e636f6465202d2d656e61626c652d6c69627261763165202d2d656e61626c652d6c6962737674617631202d2d656e61626c652d6c69627676656e63202d2d656e61626c652d6c696277656270202d2d656e61626c652d6c696278323634202d2d656e61626c652d6c696278323635202d2d656e61626c652d6c69627861767332202d2d656e61626c652d6c696278657665202d2d656e61626c652d6c696278766964202d2d656e61626c652d6c6962616f6d202d2d656e61626c652d6c69626a786c202d2d656e61626c652d6c69627376746a7065677873202d2d656e61626c652d6c6962767078202d2d656e61626c652d6d65646961666f756e646174696f6e202d2d656e61626c652d6c6962617373202d2d656e61626c652d667265693072202d2d656e61626c652d6c69626672656574797065202d2d656e61626c652d6c696266726962696469202d2d656e61626c652d6c69626861726662757a7a202d2d656e61626c652d6c69626c656e7366756e202d2d656e61626c652d6c69626f70656e636f6c6f72696f202d2d656e61626c652d6c696276696473746162202d2d656e61626c652d6c6962766d6166202d2d656e61626c652d6c69627a696d67202d2d656e61626c652d616d66202d2d656e61626c652d637564612d6c6c766d202d2d656e61626c652d6375766964202d2d656e61626c652d6478766132202d2d656e61626c652d64336431317661202d2d656e61626c652d64336431327661202d2d656e61626c652d66666e76636f646563202d2d656e61626c652d6c696276706c202d2d656e61626c652d6e76646563202d2d656e61626c652d6e76656e63202d2d656e61626c652d7661617069202d2d656e61626c652d76756c6b616e202d2d656e61626c652d6c6962706c616365626f202d2d656e61626c652d6f70656e636c202d2d656e61626c652d6c69626364696f202d2d656e61626c652d6f70656e616c202d2d656e61626c652d6c6962676d65202d2d656e61626c652d6c69626d6f64706c7567202d2d656e61626c652d6c69626f70656e6d7074202d2d656e61626c652d6c69626f70656e636f72652d616d727762202d2d656e61626c652d6c69626d70336c616d65202d2d656e61626c652d6c69627368696e65202d2d656e61626c652d6c69627468656f7261202d2d656e61626c652d6c696274776f6c616d65202d2d656e61626c652d6c6962766f2d616d727762656e63202d2d656e61626c652d6c6962636f64656332202d2d656e61626c652d6c6962696c6263202d2d656e61626c652d6c696267736d202d2d656e61626c652d6c69626c6333202d2d656e61626c652d6c69626f70656e636f72652d616d726e62202d2d656e61626c652d6c69626f707573202d2d656e61626c652d6c69627370656578202d2d656e61626c652d6c6962766f72626973202d2d656e61626c652d6c6164737061202d2d656e61626c652d6c696262733262202d2d656e61626c652d6c6962666c697465202d2d656e61626c652d6c69626d79736f6661202d2d656e61626c652d6c696272756262657262616e64202d2d656e61626c652d6c6962736f7872202d2d656e61626c652d6368726f6d617072696e74202d2d656e61626c652d776869737065720d0a6c696261767574696c20202020202036312e2031392e313030202f2036312e2031392e3130300d0a6c69626176636f646563202020202036332e2032342e313030202f2036332e2032342e3130300d0a6c69626176666f726d61742020202036332e2031362e313030202f2036332e2031362e3130300d0a6c696261766465766963652020202036332e2020352e313030202f2036332e2020352e3130300d0a6c6962617666696c7465722020202031322e2020382e313030202f2031322e2020382e3130300d0a6c696273777363616c65202020202031302e2020352e313030202f2031302e2020352e3130300d0a6c69627377726573616d706c65202020372e2020362e313030202f2020372e2020362e3130300d0a0d0a45786974696e672077697468206578697420636f646520300d0a";
/// Byte-exact stderr of `ffmpeg -hwaccels`: the default banner with the
/// 2-space INDENT prefix (show_banner skips it when -version is present).
const ORACLE_FFMPEG_HWACCELS_STDERR_HEX: &str = "66666d7065672076657273696f6e20392e312d66756c6c5f6275696c642d7777772e6779616e2e64657620436f707972696768742028632920323030302d32303236207468652046466d70656720646576656c6f706572730d0a20206275696c742077697468206763632031362e322e302028526576362c204275696c74206279204d535953322070726f6a656374290d0a2020636f6e66696775726174696f6e3a202d2d656e61626c652d67706c202d2d656e61626c652d76657273696f6e33202d2d656e61626c652d737461746963202d2d64697361626c652d77333274687265616473202d2d64697361626c652d6175746f646574656374202d2d656e61626c652d636169726f202d2d656e61626c652d666f6e74636f6e666967202d2d656e61626c652d69636f6e76202d2d656e61626c652d676e75746c73202d2d656e61626c652d6c636d7332202d2d656e61626c652d6c6962786d6c32202d2d656e61626c652d676d70202d2d656e61626c652d627a6c6962202d2d656e61626c652d6c7a6d61202d2d656e61626c652d6c6962736e61707079202d2d656e61626c652d7a6c6962202d2d656e61626c652d6c69626375726c202d2d656e61626c652d6c69627261626269746d71202d2d656e61626c652d6c696272697374202d2d656e61626c652d6c6962737274202d2d656e61626c652d6c6962737368202d2d656e61626c652d6c69627a6d71202d2d656e61626c652d61766973796e7468202d2d656e61626c652d6c6962626c75726179202d2d656e61626c652d6c696263616361202d2d656e61626c652d6c69626476646e6176202d2d656e61626c652d6c696264766472656164202d2d656e61626c652d73646c32202d2d656e61626c652d7661706f757273796e7468202d2d656e61626c652d6c696261726962623234202d2d656e61626c652d6c69626172696263617074696f6e202d2d656e61626c652d6c69626461763164202d2d656e61626c652d6c69626461767332202d2d656e61626c652d6c69626c636576632d646563202d2d656e61626c652d6c69626f70656e6a706567202d2d656e61626c652d6c69627175697263202d2d656e61626c652d6c6962756176733364202d2d656e61626c652d6c696278657664202d2d656e61626c652d6c69627a766269202d2d656e61626c652d6c696261737463656e63202d2d656e61626c652d6c69626f617076202d2d656e61626c652d6c69627172656e636f6465202d2d656e61626c652d6c69627261763165202d2d656e61626c652d6c6962737674617631202d2d656e61626c652d6c69627676656e63202d2d656e61626c652d6c696277656270202d2d656e61626c652d6c696278323634202d2d656e61626c652d6c696278323635202d2d656e61626c652d6c69627861767332202d2d656e61626c652d6c696278657665202d2d656e61626c652d6c696278766964202d2d656e61626c652d6c6962616f6d202d2d656e61626c652d6c69626a786c202d2d656e61626c652d6c69627376746a7065677873202d2d656e61626c652d6c6962767078202d2d656e61626c652d6d65646961666f756e646174696f6e202d2d656e61626c652d6c6962617373202d2d656e61626c652d667265693072202d2d656e61626c652d6c69626672656574797065202d2d656e61626c652d6c696266726962696469202d2d656e61626c652d6c69626861726662757a7a202d2d656e61626c652d6c69626c656e7366756e202d2d656e61626c652d6c69626f70656e636f6c6f72696f202d2d656e61626c652d6c696276696473746162202d2d656e61626c652d6c6962766d6166202d2d656e61626c652d6c69627a696d67202d2d656e61626c652d616d66202d2d656e61626c652d637564612d6c6c766d202d2d656e61626c652d6375766964202d2d656e61626c652d6478766132202d2d656e61626c652d64336431317661202d2d656e61626c652d64336431327661202d2d656e61626c652d66666e76636f646563202d2d656e61626c652d6c696276706c202d2d656e61626c652d6e76646563202d2d656e61626c652d6e76656e63202d2d656e61626c652d7661617069202d2d656e61626c652d76756c6b616e202d2d656e61626c652d6c6962706c616365626f202d2d656e61626c652d6f70656e636c202d2d656e61626c652d6c69626364696f202d2d656e61626c652d6f70656e616c202d2d656e61626c652d6c6962676d65202d2d656e61626c652d6c69626d6f64706c7567202d2d656e61626c652d6c69626f70656e6d7074202d2d656e61626c652d6c69626f70656e636f72652d616d727762202d2d656e61626c652d6c69626d70336c616d65202d2d656e61626c652d6c69627368696e65202d2d656e61626c652d6c69627468656f7261202d2d656e61626c652d6c696274776f6c616d65202d2d656e61626c652d6c6962766f2d616d727762656e63202d2d656e61626c652d6c6962636f64656332202d2d656e61626c652d6c6962696c6263202d2d656e61626c652d6c696267736d202d2d656e61626c652d6c69626c6333202d2d656e61626c652d6c69626f70656e636f72652d616d726e62202d2d656e61626c652d6c69626f707573202d2d656e61626c652d6c69627370656578202d2d656e61626c652d6c6962766f72626973202d2d656e61626c652d6c6164737061202d2d656e61626c652d6c696262733262202d2d656e61626c652d6c6962666c697465202d2d656e61626c652d6c69626d79736f6661202d2d656e61626c652d6c696272756262657262616e64202d2d656e61626c652d6c6962736f7872202d2d656e61626c652d6368726f6d617072696e74202d2d656e61626c652d776869737065720d0a20206c696261767574696c20202020202036312e2031392e313030202f2036312e2031392e3130300d0a20206c69626176636f646563202020202036332e2032342e313030202f2036332e2032342e3130300d0a20206c69626176666f726d61742020202036332e2031362e313030202f2036332e2031362e3130300d0a20206c696261766465766963652020202036332e2020352e313030202f2036332e2020352e3130300d0a20206c6962617666696c7465722020202031322e2020382e313030202f2031322e2020382e3130300d0a20206c696273777363616c65202020202031302e2020352e313030202f2031302e2020352e3130300d0a20206c69627377726573616d706c65202020372e2020362e313030202f2020372e2020362e3130300d0a";
/// Byte-exact stdout of `ffmpeg -hwaccels`: the accelerator list.
const ORACLE_FFMPEG_HWACCELS_STDOUT_HEX: &str = "486172647761726520616363656c65726174696f6e206d6574686f64733a0d0a637564610d0a76616170690d0a64787661320d0a7173760d0a643364313176610d0a6f70656e636c0d0a76756c6b616e0d0a643364313276610d0a616d660d0a0d0a";
/// Byte-exact stdout of `ffprobe -version`: same configure invocation,
/// 2007-2026 copyright (ffprobe's program_birth_year), no exit line.
const ORACLE_FFPROBE_VERSION_STDOUT_HEX: &str = "666670726f62652076657273696f6e20392e312d66756c6c5f6275696c642d7777772e6779616e2e64657620436f707972696768742028632920323030372d32303236207468652046466d70656720646576656c6f706572730d0a6275696c742077697468206763632031362e322e302028526576362c204275696c74206279204d535953322070726f6a656374290d0a636f6e66696775726174696f6e3a202d2d656e61626c652d67706c202d2d656e61626c652d76657273696f6e33202d2d656e61626c652d737461746963202d2d64697361626c652d77333274687265616473202d2d64697361626c652d6175746f646574656374202d2d656e61626c652d636169726f202d2d656e61626c652d666f6e74636f6e666967202d2d656e61626c652d69636f6e76202d2d656e61626c652d676e75746c73202d2d656e61626c652d6c636d7332202d2d656e61626c652d6c6962786d6c32202d2d656e61626c652d676d70202d2d656e61626c652d627a6c6962202d2d656e61626c652d6c7a6d61202d2d656e61626c652d6c6962736e61707079202d2d656e61626c652d7a6c6962202d2d656e61626c652d6c69626375726c202d2d656e61626c652d6c69627261626269746d71202d2d656e61626c652d6c696272697374202d2d656e61626c652d6c6962737274202d2d656e61626c652d6c6962737368202d2d656e61626c652d6c69627a6d71202d2d656e61626c652d61766973796e7468202d2d656e61626c652d6c6962626c75726179202d2d656e61626c652d6c696263616361202d2d656e61626c652d6c69626476646e6176202d2d656e61626c652d6c696264766472656164202d2d656e61626c652d73646c32202d2d656e61626c652d7661706f757273796e7468202d2d656e61626c652d6c696261726962623234202d2d656e61626c652d6c69626172696263617074696f6e202d2d656e61626c652d6c69626461763164202d2d656e61626c652d6c69626461767332202d2d656e61626c652d6c69626c636576632d646563202d2d656e61626c652d6c69626f70656e6a706567202d2d656e61626c652d6c69627175697263202d2d656e61626c652d6c6962756176733364202d2d656e61626c652d6c696278657664202d2d656e61626c652d6c69627a766269202d2d656e61626c652d6c696261737463656e63202d2d656e61626c652d6c69626f617076202d2d656e61626c652d6c69627172656e636f6465202d2d656e61626c652d6c69627261763165202d2d656e61626c652d6c6962737674617631202d2d656e61626c652d6c69627676656e63202d2d656e61626c652d6c696277656270202d2d656e61626c652d6c696278323634202d2d656e61626c652d6c696278323635202d2d656e61626c652d6c69627861767332202d2d656e61626c652d6c696278657665202d2d656e61626c652d6c696278766964202d2d656e61626c652d6c6962616f6d202d2d656e61626c652d6c69626a786c202d2d656e61626c652d6c69627376746a7065677873202d2d656e61626c652d6c6962767078202d2d656e61626c652d6d65646961666f756e646174696f6e202d2d656e61626c652d6c6962617373202d2d656e61626c652d667265693072202d2d656e61626c652d6c69626672656574797065202d2d656e61626c652d6c696266726962696469202d2d656e61626c652d6c69626861726662757a7a202d2d656e61626c652d6c69626c656e7366756e202d2d656e61626c652d6c69626f70656e636f6c6f72696f202d2d656e61626c652d6c696276696473746162202d2d656e61626c652d6c6962766d6166202d2d656e61626c652d6c69627a696d67202d2d656e61626c652d616d66202d2d656e61626c652d637564612d6c6c766d202d2d656e61626c652d6375766964202d2d656e61626c652d6478766132202d2d656e61626c652d64336431317661202d2d656e61626c652d64336431327661202d2d656e61626c652d66666e76636f646563202d2d656e61626c652d6c696276706c202d2d656e61626c652d6e76646563202d2d656e61626c652d6e76656e63202d2d656e61626c652d7661617069202d2d656e61626c652d76756c6b616e202d2d656e61626c652d6c6962706c616365626f202d2d656e61626c652d6f70656e636c202d2d656e61626c652d6c69626364696f202d2d656e61626c652d6f70656e616c202d2d656e61626c652d6c6962676d65202d2d656e61626c652d6c69626d6f64706c7567202d2d656e61626c652d6c69626f70656e6d7074202d2d656e61626c652d6c69626f70656e636f72652d616d727762202d2d656e61626c652d6c69626d70336c616d65202d2d656e61626c652d6c69627368696e65202d2d656e61626c652d6c69627468656f7261202d2d656e61626c652d6c696274776f6c616d65202d2d656e61626c652d6c6962766f2d616d727762656e63202d2d656e61626c652d6c6962636f64656332202d2d656e61626c652d6c6962696c6263202d2d656e61626c652d6c696267736d202d2d656e61626c652d6c69626c6333202d2d656e61626c652d6c69626f70656e636f72652d616d726e62202d2d656e61626c652d6c69626f707573202d2d656e61626c652d6c69627370656578202d2d656e61626c652d6c6962766f72626973202d2d656e61626c652d6c6164737061202d2d656e61626c652d6c696262733262202d2d656e61626c652d6c6962666c697465202d2d656e61626c652d6c69626d79736f6661202d2d656e61626c652d6c696272756262657262616e64202d2d656e61626c652d6c6962736f7872202d2d656e61626c652d6368726f6d617072696e74202d2d656e61626c652d776869737065720d0a6c696261767574696c20202020202036312e2031392e313030202f2036312e2031392e3130300d0a6c69626176636f646563202020202036332e2032342e313030202f2036332e2032342e3130300d0a6c69626176666f726d61742020202036332e2031362e313030202f2036332e2031362e3130300d0a6c696261766465766963652020202036332e2020352e313030202f2036332e2020352e3130300d0a6c6962617666696c7465722020202031322e2020382e313030202f2031322e2020382e3130300d0a6c696273777363616c65202020202031302e2020352e313030202f2031302e2020352e3130300d0a6c69627377726573616d706c65202020372e2020362e313030202f2020372e2020362e3130300d0a";

fn hex_decode(hex: &str) -> Vec<u8> {
    assert_eq!(hex.len() % 2, 0, "odd-length hex fixture");
    (0..hex.len())
        .step_by(2)
        .map(|i| {
            u8::from_str_radix(&hex[i..i + 2], 16)
                .unwrap_or_else(|_| panic!("invalid hex fixture byte at offset {i}"))
        })
        .collect()
}

/// The `configuration: ...` line of a `-version` banner, with the optional
/// 2-space INDENT prefix and the `configuration: ` tag stripped.
fn configuration_line(text: &str) -> Option<&str> {
    text.lines()
        .find_map(|l| l.trim_start().strip_prefix("configuration: "))
}

/// The `libavutil ...` version line of a `-version` banner (leading
/// whitespace and the 2-space INDENT prefix trimmed, `libavutil` tag kept).
fn libavutil_line(text: &str) -> Option<&str> {
    text.lines()
        .map(str::trim_start)
        .find(|l| l.starts_with("libavutil"))
}

/// The accelerator names listed by `ffmpeg -hwaccels` (stdout), i.e. the
/// `av_hwdevice_iterate_types()` walk.
fn hwaccel_names(hwaccels_stdout: &str) -> Vec<&str> {
    hwaccels_stdout
        .lines()
        .skip(1) // "Hardware acceleration methods:"
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .collect()
}

/// Every `av_hwdevice_get_type_name()` string of release/9.1
/// (hwcontext.c `hw_type_names[]`).
const AVHWDEVICE_TYPE_NAMES: &[&str] = &[
    "cuda", "drm", "dxva2", "d3d11va", "d3d12va", "opencl", "qsv", "vaapi", "vdpau",
    "videotoolbox", "mediacodec", "vulkan", "amf", "ohcodec",
];

/// FFmpeg 9.1's libavutil major version (libavutil/version.h).
const LIBAVUTIL_MAJOR_91: u32 = 61;

// ---------------------------------------------------------------------------
// Known-answer tests (no oracle binary needed)
// ---------------------------------------------------------------------------

/// `const VkFormat *av_vkfmt_from_pixfmt(enum AVPixelFormat p) { return NULL; }`
///
/// The C body never reads `p`, so every i32 — the defined enum range,
/// `AV_PIX_FMT_NONE` (-1) and the out-of-range edges — must yield exactly the
/// null pointer.
#[test]
fn av_vkfmt_from_pixfmt_returns_null_for_every_pixel_format() {
    // Exact null, not just is_null(): the C constant NULL is a null pointer
    // constant and the stub returns it verbatim.
    assert_eq!(
        rustmpeg_util::hwcontext_stub::av_vkfmt_from_pixfmt(rustmpeg_util::pixfmt::AV_PIX_FMT_NONE),
        std::ptr::null()
    );
    assert_eq!(
        rustmpeg_util::hwcontext_stub::av_vkfmt_from_pixfmt(0),
        std::ptr::null()
    );

    // The whole defined descriptor range (and one past the end).
    for p in -1..=rustmpeg_util::pixfmt::AV_PIX_FMT_NB {
        assert_eq!(
            rustmpeg_util::hwcontext_stub::av_vkfmt_from_pixfmt(p),
            std::ptr::null(),
            "pixfmt {p}"
        );
    }

    // Out-of-range edges: the argument is never validated or read.
    for p in [i32::MIN, i32::MIN + 1, -270, -2, i32::MAX - 1, i32::MAX] {
        assert_eq!(
            rustmpeg_util::hwcontext_stub::av_vkfmt_from_pixfmt(p),
            std::ptr::null(),
            "pixfmt {p}"
        );
    }

    // Spot-check the formats the real vulkan.c maps (the stub maps none).
    for p in [
        rustmpeg_util::pixfmt::AV_PIX_FMT_YUV420P,
        rustmpeg_util::pixfmt::AV_PIX_FMT_NV12,
        rustmpeg_util::pixfmt::AV_PIX_FMT_BGRA,
        rustmpeg_util::pixfmt::AV_PIX_FMT_YUV420P10LE,
        rustmpeg_util::pixfmt::AV_PIX_FMT_GBRP,
        rustmpeg_util::pixfmt::AV_PIX_FMT_P010LE,
    ] {
        assert_eq!(
            rustmpeg_util::hwcontext_stub::av_vkfmt_from_pixfmt(p),
            std::ptr::null(),
            "pixfmt {p}"
        );
    }
}

/// `AVVkFrame *av_vk_frame_alloc(void) { return NULL; }`
///
/// Repeated calls must all yield exactly the null pointer: the C body has no
/// state and performs no allocation.
#[test]
fn av_vk_frame_alloc_returns_null() {
    for _ in 0..1000 {
        assert!(rustmpeg_util::hwcontext_stub::av_vk_frame_alloc().is_null());
    }
    let a = rustmpeg_util::hwcontext_stub::av_vk_frame_alloc();
    let b = rustmpeg_util::hwcontext_stub::av_vk_frame_alloc();
    assert_eq!(a, std::ptr::null_mut());
    assert_eq!(a, b);
}

/// The C file forward-declares both pointee types with file-local typedefs
/// (`typedef enum VkFormat VkFormat; typedef struct AVVkFrame AVVkFrame;`),
/// so the Rust port models them as opaque ZSTs: nameable from outside, never
/// constructible (private field), zero-sized.
#[test]
fn opaque_pointee_types_are_zero_sized() {
    assert_eq!(
        std::mem::size_of::<rustmpeg_util::hwcontext_stub::VkFormat>(),
        0
    );
    assert_eq!(
        std::mem::size_of::<rustmpeg_util::hwcontext_stub::AVVkFrame>(),
        0
    );
    assert_eq!(
        std::mem::size_of::<*const rustmpeg_util::hwcontext_stub::VkFormat>(),
        std::mem::size_of::<usize>()
    );
    assert_eq!(
        std::mem::size_of::<*mut rustmpeg_util::hwcontext_stub::AVVkFrame>(),
        std::mem::size_of::<usize>()
    );
}

/// Compile-time signature check against the C header (hwcontext_vulkan.h):
///
/// ```text
/// const VkFormat *av_vkfmt_from_pixfmt(enum AVPixelFormat p);
/// AVVkFrame *av_vk_frame_alloc(void);
/// ```
///
/// with `enum AVPixelFormat` modelled as the crate's `i32` pixel-format id.
#[test]
fn signatures_match_the_c_header() {
    let vkfmt: fn(i32) -> *const rustmpeg_util::hwcontext_stub::VkFormat =
        rustmpeg_util::hwcontext_stub::av_vkfmt_from_pixfmt;
    let frame_alloc: fn() -> *mut rustmpeg_util::hwcontext_stub::AVVkFrame =
        rustmpeg_util::hwcontext_stub::av_vk_frame_alloc;
    assert!(vkfmt(rustmpeg_util::pixfmt::AV_PIX_FMT_YUV420P).is_null());
    assert!(frame_alloc().is_null());
}

// ---------------------------------------------------------------------------
// Captured fixture self-checks (no oracle binary needed)
// ---------------------------------------------------------------------------

/// The captured fixtures are the byte-exact oracle for the system tests
/// below, so they must be internally consistent even when no system FFmpeg is
/// installed.
#[test]
fn captured_fixtures_are_well_formed() {
    let ffmpeg_version = hex_decode(ORACLE_FFMPEG_VERSION_STDOUT_HEX);
    let hwaccels_out = hex_decode(ORACLE_FFMPEG_HWACCELS_STDOUT_HEX);
    let hwaccels_err = hex_decode(ORACLE_FFMPEG_HWACCELS_STDERR_HEX);
    let ffprobe_version = hex_decode(ORACLE_FFPROBE_VERSION_STDOUT_HEX);

    let text = |b: &[u8]| String::from_utf8_lossy(b).into_owned();

    // ffmpeg -version: unindented banner on stdout, CRLF line endings, and
    // the trailing "Exiting with exit code 0" (ffmpeg.c exit path).
    let v = text(&ffmpeg_version);
    assert!(
        v.starts_with(
            "ffmpeg version 9.1-full_build-www.gyan.dev Copyright (c) 2000-2026 the FFmpeg developers\r\n"
        ),
        "unexpected ffmpeg -version banner"
    );
    assert!(v.contains("built with gcc 16.2.0 (Rev6, Built by MSYS2 project)\r\n"));
    assert!(v.contains("configuration: --enable-gpl"));
    assert!(
        v.contains("--enable-vulkan"),
        "oracle build must document CONFIG_VULKAN=1"
    );
    let lavu = libavutil_line(&v).expect("libavutil line in ffmpeg -version");
    assert_eq!(
        lavu.split_whitespace().collect::<Vec<_>>().join(" "),
        "libavutil 61. 19.100 / 61. 19.100"
    );
    assert!(v.ends_with("\r\nExiting with exit code 0\r\n"));

    // ffmpeg -hwaccels: the accelerator list is plain stdout ...
    assert_eq!(
        text(&hwaccels_out),
        "Hardware acceleration methods:\r\ncuda\r\nvaapi\r\ndxva2\r\nqsv\r\nd3d11va\r\nopencl\r\nvulkan\r\nd3d12va\r\namf\r\n\r\n"
    );
    // ... and the default banner (2-space-indented continuation lines,
    // show_banner's INDENT flag) is stderr.
    let e = text(&hwaccels_err);
    assert!(
        e.starts_with(
            "ffmpeg version 9.1-full_build-www.gyan.dev Copyright (c) 2000-2026 the FFmpeg developers\r\n  built with gcc 16.2.0 (Rev6, Built by MSYS2 project)\r\n  configuration: --enable-gpl"
        ),
        "unexpected ffmpeg -hwaccels stderr banner"
    );
    assert!(e.contains("--enable-vulkan"));
    assert!(!e.contains("Exiting with exit code"));
    let lavu_banner = libavutil_line(&e).expect("libavutil line in -hwaccels banner");
    assert_eq!(
        lavu_banner.split_whitespace().collect::<Vec<_>>().join(" "),
        "libavutil 61. 19.100 / 61. 19.100"
    );

    // ffprobe -version: same configure invocation, but ffprobe's banner
    // credits 2007-2026 (vs ffmpeg's 2000-2026) and has no exit line.
    let p = text(&ffprobe_version);
    assert!(
        p.starts_with(
            "ffprobe version 9.1-full_build-www.gyan.dev Copyright (c) 2007-2026 the FFmpeg developers\r\n"
        ),
        "unexpected ffprobe -version banner"
    );
    assert!(p.contains("--enable-vulkan"));
    assert!(!p.contains("Exiting with exit code"));

    // The configuration line is the same configure invocation for both
    // binaries of one install.
    assert_eq!(configuration_line(&v), configuration_line(&p));
    assert!(configuration_line(&v)
        .expect("configuration line")
        .contains("--enable-vulkan"));
}

// ---------------------------------------------------------------------------
// System FFmpeg/ffprobe discovery (skips when absent)
// ---------------------------------------------------------------------------

fn version_text(bin: &Path) -> Option<String> {
    let out = Command::new(bin).arg("-version").output().ok()?;
    if !out.status.success() {
        return None;
    }
    let text = String::from_utf8_lossy(&out.stdout).into_owned();
    text.contains("version").then_some(text)
}

/// Locate a system FFmpeg tool. Cargo prepends the workspace `target/debug`
/// to `PATH`, so candidates whose `-version` mentions "rustmpeg" are skipped
/// (the rustmpeg ffmpeg/ffprobe print "9.1-rustmpeg").
fn system_bin(name: &str) -> Option<PathBuf> {
    let path = std::env::var_os("PATH")?;
    for dir in std::env::split_paths(&path) {
        for filename in [format!("{name}.exe"), name.to_string()] {
            let candidate = dir.join(&filename);
            if !candidate.is_file() {
                continue;
            }
            if let Some(text) = version_text(&candidate)
                && !text.contains("rustmpeg")
            {
                return Some(candidate);
            }
        }
    }
    None
}

/// Semantic oracle: the `CONFIG_VULKAN` compile-time switch that selects
/// `hwcontext_stub.c` (this port) vs `hwcontext_vulkan.c` (real
/// implementation) is observable through `ffmpeg -hwaccels`.
fn check_vulkan_configuration(bin: &Path, version_stdout: &str, hwaccels_stdout: &str) {
    let cfg = configuration_line(version_stdout)
        .unwrap_or_else(|| panic!("no configuration line in {bin:?} -version output"));
    let names = hwaccel_names(hwaccels_stdout);
    assert!(
        !names.is_empty(),
        "{bin:?} -hwaccels listed no accelerators"
    );
    for n in &names {
        assert!(
            AVHWDEVICE_TYPE_NAMES.contains(n),
            "{bin:?} -hwaccels: {n:?} is not a release/9.1 AVHWDeviceType name"
        );
    }
    let vulkan_enabled = names.contains(&"vulkan");
    let explicit_enable = cfg.contains("--enable-vulkan");
    let explicit_disable = cfg.contains("--disable-vulkan");

    if explicit_enable {
        assert!(
            vulkan_enabled,
            "{bin:?}: configuration has --enable-vulkan but vulkan is missing from -hwaccels"
        );
    }
    if explicit_disable {
        assert!(
            !vulkan_enabled,
            "{bin:?}: configuration has --disable-vulkan but vulkan is listed in -hwaccels"
        );
    }

    // FFmpeg 9.1 ships libavutil 61.x (libavutil/version.h major).
    let lavu = libavutil_line(version_stdout)
        .unwrap_or_else(|| panic!("no libavutil line in {bin:?} -version output"));
    let major = lavu
        .split_whitespace()
        .nth(1)
        .and_then(|v| v.split('.').next())
        .and_then(|v| v.parse::<u32>().ok())
        .unwrap_or_else(|| panic!("cannot parse libavutil major from {lavu:?}"));
    assert_eq!(
        major, LIBAVUTIL_MAJOR_91,
        "{bin:?}: FFmpeg 9.1 must ship libavutil 61.x"
    );

    if vulkan_enabled {
        eprintln!(
            "oracle: {bin:?} has CONFIG_VULKAN=1 (vulkan in -hwaccels): upstream compiles \
             hwcontext_vulkan.c + vulkan.c (the real implementations). The ported \
             hwcontext_stub.c is the !CONFIG_VULKAN alternative."
        );
    } else {
        eprintln!(
            "oracle: {bin:?} has CONFIG_VULKAN=0 (no vulkan in -hwaccels): upstream compiles \
             exactly the ported hwcontext_stub.c, whose two entry points return NULL for \
             every input."
        );
    }
}

/// `ffmpeg -version` + `ffmpeg -hwaccels` against the captured Gyan 9.1-full
/// fixtures (byte-exact when the same build is on PATH) and the semantic
/// CONFIG_VULKAN check.
#[test]
fn system_ffmpeg_oracle() {
    let Some(ffmpeg) = system_bin("ffmpeg") else {
        eprintln!("skipping: no system ffmpeg on PATH");
        return;
    };

    let version = Command::new(&ffmpeg)
        .arg("-version")
        .output()
        .expect("failed to run ffmpeg -version");
    assert!(version.status.success(), "ffmpeg -version failed: {ffmpeg:?}");

    let hwaccels = Command::new(&ffmpeg)
        .arg("-hwaccels")
        .output()
        .expect("failed to run ffmpeg -hwaccels");
    assert!(hwaccels.status.success(), "ffmpeg -hwaccels failed: {ffmpeg:?}");

    let live_version = String::from_utf8_lossy(&version.stdout).into_owned();
    let first = live_version.lines().next().unwrap_or("");
    if !first.starts_with("ffmpeg version 9.1") {
        eprintln!("skipping: system ffmpeg is not release/9.1 ({first:?})");
        return;
    }

    // Byte-exact differential against the captured fixtures when the live
    // binary is the same build (identical first line).
    let fixture_version = hex_decode(ORACLE_FFMPEG_VERSION_STDOUT_HEX);
    let fixture_hwaccels_out = hex_decode(ORACLE_FFMPEG_HWACCELS_STDOUT_HEX);
    let fixture_hwaccels_err = hex_decode(ORACLE_FFMPEG_HWACCELS_STDERR_HEX);
    let fixture_first = String::from_utf8_lossy(&fixture_version)
        .lines()
        .next()
        .unwrap_or("")
        .to_string();
    if first == fixture_first {
        assert_eq!(
            version.stdout, fixture_version,
            "ffmpeg -version stdout differs from the captured fixture for the same build"
        );
        assert_eq!(
            hwaccels.stdout, fixture_hwaccels_out,
            "ffmpeg -hwaccels stdout differs from the captured fixture for the same build"
        );
        assert_eq!(
            hwaccels.stderr, fixture_hwaccels_err,
            "ffmpeg -hwaccels stderr differs from the captured fixture for the same build"
        );
        eprintln!("oracle: ffmpeg -version/-hwaccels output is byte-identical to the captured Gyan 9.1-full fixtures");
    } else {
        eprintln!(
            "oracle: live ffmpeg is a different build than the captured fixture; \
             running semantic CONFIG_VULKAN checks only"
        );
    }

    let hwaccels_stdout = String::from_utf8_lossy(&hwaccels.stdout).into_owned();
    check_vulkan_configuration(&ffmpeg, &live_version, &hwaccels_stdout);
}

/// `ffprobe -version` against the captured fixture, plus the cross-check that
/// ffmpeg and ffprobe of one install share the same configuration line.
#[test]
fn system_ffprobe_oracle() {
    let Some(ffprobe) = system_bin("ffprobe") else {
        eprintln!("skipping: no system ffprobe on PATH");
        return;
    };

    let out = Command::new(&ffprobe)
        .arg("-version")
        .output()
        .expect("failed to run ffprobe -version");
    assert!(out.status.success(), "ffprobe -version failed: {ffprobe:?}");
    let text = String::from_utf8_lossy(&out.stdout).into_owned();

    let first = text.lines().next().unwrap_or("");
    if !first.starts_with("ffprobe version 9.1") {
        eprintln!("skipping: system ffprobe is not release/9.1 ({first:?})");
        return;
    }

    let fixture = hex_decode(ORACLE_FFPROBE_VERSION_STDOUT_HEX);
    let fixture_first = String::from_utf8_lossy(&fixture)
        .lines()
        .next()
        .unwrap_or("")
        .to_string();
    if first == fixture_first {
        assert_eq!(
            out.stdout, fixture,
            "ffprobe -version stdout differs from the captured fixture for the same build"
        );
        eprintln!("oracle: ffprobe -version stdout is byte-identical to the captured Gyan 9.1-full fixture");
    } else {
        eprintln!(
            "oracle: live ffprobe is a different build than the captured fixture; \
             running semantic checks only"
        );
    }

    // ffmpeg and ffprobe of one install share the configure invocation.
    if let Some(ffmpeg) = system_bin("ffmpeg") {
        let ffmpeg_version = Command::new(&ffmpeg)
            .arg("-version")
            .output()
            .expect("failed to run ffmpeg -version");
        let ffmpeg_text = String::from_utf8_lossy(&ffmpeg_version.stdout).into_owned();
        if ffmpeg_text
            .lines()
            .next()
            .unwrap_or("")
            .starts_with("ffmpeg version 9.1")
        {
            assert_eq!(
                configuration_line(&text),
                configuration_line(&ffmpeg_text),
                "ffmpeg/ffprobe from one install must share the configuration line"
            );
        }
    }

    let cfg = configuration_line(&text).expect("configuration line in ffprobe -version");
    let lavu = libavutil_line(&text).expect("libavutil line in ffprobe -version");
    let major = lavu
        .split_whitespace()
        .nth(1)
        .and_then(|v| v.split('.').next())
        .and_then(|v| v.parse::<u32>().ok())
        .unwrap_or_else(|| panic!("cannot parse libavutil major from {lavu:?}"));
    assert_eq!(major, LIBAVUTIL_MAJOR_91, "FFmpeg 9.1 must ship libavutil 61.x");
    eprintln!("oracle: ffprobe configuration: {cfg}");
}
