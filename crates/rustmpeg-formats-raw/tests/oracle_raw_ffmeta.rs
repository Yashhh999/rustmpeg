//! Oracle differential tests for the `FFmetadata` demuxer
//! (`libavformat/ffmetadec.c`, `FFmpeg` release/9.1).
//!
//! Fixtures are crafted from the C parsing logic; the reference text is
//! real system `ffprobe` 9.1 output captured at generation time:
//!
//! ```text
//! ffprobe -hide_banner -show_format -show_streams -show_packets \
//!         -show_chapters -show_data_hash md5 -of json <file>
//! ```
//!
//! followed by `[stderr]` (only when ffprobe exits non-zero) and
//! `[rc=N]`. JSON is used because the default text writer is ambiguous
//! for keys containing `=` and values containing newlines/CR.
//!
//! # What the demuxer owns vs. what demux.c adds
//!
//! * `read_header` sets: format/stream/chapter metadata, the DATA /
//!   FFMETADATA codec parameters, `start_time = 0`, `duration` (last
//!   chapter end rescaled to `AV_TIME_BASE`) and the chapters themselves.
//! * `read_packet` is always `AVERROR_EOF`: ffprobe reports no packets.
//! * Stream `time_base = 1/90000`, `start_time`/`duration_ts`, the format
//!   `bit_rate` and `size` are deduced by `avformat_find_stream_info` /
//!   `avformat_open_input`; the tests assert the demuxer leaves the
//!   stream fields at their defaults.
//! * A chapter `end = AV_NOPTS_VALUE` (missing `END=`) is normalised by
//!   `demux.c`'s `compute_chapters_end` (not ported): ffprobe shows the
//!   normalised value, the demuxer keeps `AV_NOPTS_VALUE`. The tests
//!   assert the demuxer-owned value and skip the ffprobe `end` for
//!   those chapters.
//! * `avformat_new_stream` sets `id = -1` upstream (`id=N/A` in the text
//!   writer); the crate models `id = index`. The demuxer never touches
//!   `id`.
//! * Probe-0 fixtures (`empty`, `no_header`, `bom`, `only_newlines`):
//!   ffprobe rejects them before `read_header`; the demuxer has no such
//!   gate, so the tests only assert `probe == 0` and that `read_header`
//!   succeeds (parsing whatever the bytes contain).
//! * `start > end` chapters make `read_header` fail with
//!   `AVERROR(ENOMEM)` (ffprobe: "Cannot allocate memory", rc=1).

use rustmpeg_codec_core::codec_id::{AVMEDIA_TYPE_DATA, AV_CODEC_ID_FFMETADATA};
use rustmpeg_format_core::avio::MemoryIo;
use rustmpeg_format_core::context::{AVFormatContext, InputFormat};
use rustmpeg_formats_raw::ffmetadec::{FfmetaDemuxer, probe_bytes};
use rustmpeg_util::{AVERROR_EOF, AV_NOPTS_VALUE, AVRational, av_rescale_q};

/// `AV_TIME_BASE` (microsecond timebase).
const AV_TIME_BASE: i64 = 1_000_000;

/// `AV_TIME_BASE_Q`.
const AV_TIME_BASE_Q: AVRational = AVRational::new(1, 1_000_000);

// ---------------------------------------------------------------------------
// Fixtures (bytes + real ffprobe 9.1 JSON reference)
// ---------------------------------------------------------------------------

struct Fixture {
    name: &'static str,
    /// Whitespace-separated lowercase hex of the input file.
    hex: &'static str,
    /// Real ffprobe 9.1 JSON stdout (+ `[stderr]` on failure) + `[rc=N]`.
    reference: &'static str,
    probe: i32,
    header_error: Option<i32>,
}

const FIXTURES: &[Fixture] = &[
    Fixture {
        name: "basic",
        hex: r"3b 46 46 4d 45 54 41 44 41 54 41 31 0a 74 69 74 6c 65 3d 48 65 6c 6c 6f 0a 61 72 74 69 73 74 3d
57 6f 72 6c 64 0a 0a 5b 53 54 52 45 41 4d 5d 0a 69 64 3d 30 0a 6c 61 6e 67 75 61 67 65 3d 65 6e
67 0a 0a 5b 43 48 41 50 54 45 52 5d 0a 54 49 4d 45 42 41 53 45 3d 31 2f 31 30 30 30 0a 53 54 41
52 54 3d 30 0a 45 4e 44 3d 35 30 30 0a 74 69 74 6c 65 3d 43 68 61 70 74 65 72 20 31 0a 0a 5b 43
48 41 50 54 45 52 5d 0a 54 49 4d 45 42 41 53 45 3d 31 2f 31 30 30 30 0a 53 54 41 52 54 3d 35 30
30 0a 45 4e 44 3d 31 30 30 30 0a 74 69 74 6c 65 3d 43 68 61 70 74 65 72 20 32 0a
",
        reference: r#"{
    "packets": [

    ],
    "streams": [
        {
            "index": 0,
            "codec_type": "data",
            "codec_tag_string": "[0][0][0][0]",
            "codec_tag": "0x0000",
            "r_frame_rate": "0/0",
            "avg_frame_rate": "0/0",
            "time_base": "1/90000",
            "start_pts": 0,
            "start_time": "0.000000",
            "duration_ts": 90000,
            "duration": "1.000000",
            "disposition": {
                "default": 0,
                "dub": 0,
                "original": 0,
                "comment": 0,
                "lyrics": 0,
                "karaoke": 0,
                "forced": 0,
                "hearing_impaired": 0,
                "visual_impaired": 0,
                "clean_effects": 0,
                "attached_pic": 0,
                "timed_thumbnails": 0,
                "non_diegetic": 0,
                "captions": 0,
                "descriptions": 0,
                "metadata": 0,
                "dependent": 0,
                "still_image": 0,
                "multilayer": 0
            },
            "tags": {
                "id": "0",
                "language": "eng"
            }
        }
    ],
    "chapters": [
        {
            "id": 0,
            "time_base": "1/1000",
            "start": 0,
            "start_time": "0.000000",
            "end": 500,
            "end_time": "0.500000",
            "tags": {
                "title": "Chapter 1"
            }
        },
        {
            "id": 1,
            "time_base": "1/1000",
            "start": 500,
            "start_time": "0.500000",
            "end": 1000,
            "end_time": "1.000000",
            "tags": {
                "title": "Chapter 2"
            }
        }
    ],
    "format": {
        "filename": "basic.ffmeta",
        "nb_streams": 1,
        "nb_programs": 0,
        "nb_stream_groups": 0,
        "format_name": "ffmetadata",
        "format_long_name": "FFmpeg metadata in text",
        "start_time": "0.000000",
        "duration": "1.000000",
        "size": "187",
        "bit_rate": "1496",
        "probe_score": 100,
        "tags": {
            "title": "Hello",
            "artist": "World"
        }
    }
}
[rc=0]
"#,
        probe: 100,
        header_error: None,
    },
    Fixture {
        name: "hdr_only",
        hex: r"3b 46 46 4d 45 54 41 44 41 54 41 31
",
        reference: r#"{
    "packets": [

    ],
    "streams": [

    ],
    "chapters": [

    ],
    "format": {
        "filename": "hdr_only.ffmeta",
        "nb_streams": 0,
        "nb_programs": 0,
        "nb_stream_groups": 0,
        "format_name": "ffmetadata",
        "format_long_name": "FFmpeg metadata in text",
        "start_time": "0.000000",
        "size": "12",
        "probe_score": 100
    }
}
[rc=0]
"#,
        probe: 100,
        header_error: None,
    },
    Fixture {
        name: "hdr_nl",
        hex: r"3b 46 46 4d 45 54 41 44 41 54 41 31 0a
",
        reference: r#"{
    "packets": [

    ],
    "streams": [

    ],
    "chapters": [

    ],
    "format": {
        "filename": "hdr_nl.ffmeta",
        "nb_streams": 0,
        "nb_programs": 0,
        "nb_stream_groups": 0,
        "format_name": "ffmetadata",
        "format_long_name": "FFmpeg metadata in text",
        "start_time": "0.000000",
        "size": "13",
        "probe_score": 100
    }
}
[rc=0]
"#,
        probe: 100,
        header_error: None,
    },
    Fixture {
        name: "comments",
        hex: r"3b 46 46 4d 45 54 41 44 41 54 41 31 0a 3b 63 6f 6d 6d 65 6e 74 0a 23 68 61 73 68 0a 0a 6b 65 79
3d 76 61 6c 75 65 0a
",
        reference: r#"{
    "packets": [

    ],
    "streams": [

    ],
    "chapters": [

    ],
    "format": {
        "filename": "comments.ffmeta",
        "nb_streams": 0,
        "nb_programs": 0,
        "nb_stream_groups": 0,
        "format_name": "ffmetadata",
        "format_long_name": "FFmpeg metadata in text",
        "start_time": "0.000000",
        "size": "39",
        "probe_score": 100,
        "tags": {
            "key": "value"
        }
    }
}
[rc=0]
"#,
        probe: 100,
        header_error: None,
    },
    Fixture {
        name: "crlf",
        hex: r"3b 46 46 4d 45 54 41 44 41 54 41 31 0d 0a 74 69 74 6c 65 3d 54 0d 0a 5b 43 48 41 50 54 45 52 5d
0d 0a 54 49 4d 45 42 41 53 45 3d 31 2f 31 30 30 30 0d 0a 53 54 41 52 54 3d 30 0d 0a 45 4e 44 3d
31 30 30 0d 0a
",
        reference: r#"{
    "packets": [

    ],
    "streams": [

    ],
    "chapters": [
        {
            "id": 0,
            "time_base": "1/1000",
            "start": 0,
            "start_time": "0.000000",
            "end": 100,
            "end_time": "0.100000"
        }
    ],
    "format": {
        "filename": "crlf.ffmeta",
        "nb_streams": 0,
        "nb_programs": 0,
        "nb_stream_groups": 0,
        "format_name": "ffmetadata",
        "format_long_name": "FFmpeg metadata in text",
        "start_time": "0.000000",
        "duration": "0.100000",
        "size": "69",
        "bit_rate": "5520",
        "probe_score": 100,
        "tags": {
            "title": "T"
        }
    }
}
[rc=0]
"#,
        probe: 100,
        header_error: None,
    },
    Fixture {
        name: "cr_only",
        hex: r"3b 46 46 4d 45 54 41 44 41 54 41 31 0d 74 69 74 6c 65 3d 54 0d 5b 43 48 41 50 54 45 52 5d 0d 54
49 4d 45 42 41 53 45 3d 31 2f 31 30 30 30 0d 53 54 41 52 54 3d 30 0d 45 4e 44 3d 31 30 30 0d
",
        reference: r#"{
    "packets": [

    ],
    "streams": [

    ],
    "chapters": [
        {
            "id": 0,
            "time_base": "1/1000",
            "start": 0,
            "start_time": "0.000000",
            "end": 0,
            "end_time": "0.000000"
        }
    ],
    "format": {
        "filename": "cr_only.ffmeta",
        "nb_streams": 0,
        "nb_programs": 0,
        "nb_stream_groups": 0,
        "format_name": "ffmetadata",
        "format_long_name": "FFmpeg metadata in text",
        "start_time": "0.000000",
        "size": "63",
        "probe_score": 100,
        "tags": {
            "title": "T"
        }
    }
}
[rc=0]
"#,
        probe: 100,
        header_error: None,
    },
    Fixture {
        name: "nul",
        hex: r"3b 46 46 4d 45 54 41 44 41 54 41 31 0a 61 3d 62 00 63 3d 64 0a
",
        reference: r#"{
    "packets": [

    ],
    "streams": [

    ],
    "chapters": [

    ],
    "format": {
        "filename": "nul.ffmeta",
        "nb_streams": 0,
        "nb_programs": 0,
        "nb_stream_groups": 0,
        "format_name": "ffmetadata",
        "format_long_name": "FFmpeg metadata in text",
        "start_time": "0.000000",
        "size": "21",
        "probe_score": 100,
        "tags": {
            "a": "b",
            "c": "d"
        }
    }
}
[rc=0]
"#,
        probe: 100,
        header_error: None,
    },
    Fixture {
        name: "nul_in_value",
        hex: r"3b 46 46 4d 45 54 41 44 41 54 41 31 0a 61 3d 62 00 63 0a
",
        reference: r#"{
    "packets": [

    ],
    "streams": [

    ],
    "chapters": [

    ],
    "format": {
        "filename": "nul_in_value.ffmeta",
        "nb_streams": 0,
        "nb_programs": 0,
        "nb_stream_groups": 0,
        "format_name": "ffmetadata",
        "format_long_name": "FFmpeg metadata in text",
        "start_time": "0.000000",
        "size": "19",
        "probe_score": 100,
        "tags": {
            "a": "b"
        }
    }
}
[rc=0]
"#,
        probe: 100,
        header_error: None,
    },
    Fixture {
        name: "escapes",
        hex: r"3b 46 46 4d 45 54 41 44 41 54 41 31 0a 61 5c 5c 62 3d 63 5c 5c 64 0a 65 5c 3d 66 3d 67 0a 6b 3d
76 5c 0a 77 0a
",
        reference: r#"{
    "packets": [

    ],
    "streams": [

    ],
    "chapters": [

    ],
    "format": {
        "filename": "escapes.ffmeta",
        "nb_streams": 0,
        "nb_programs": 0,
        "nb_stream_groups": 0,
        "format_name": "ffmetadata",
        "format_long_name": "FFmpeg metadata in text",
        "start_time": "0.000000",
        "size": "37",
        "probe_score": 100,
        "tags": {
            "a\\b": "c\\d",
            "e=f": "g",
            "k": "v\nw"
        }
    }
}
[rc=0]
"#,
        probe: 100,
        header_error: None,
    },
    Fixture {
        name: "trailing_bs",
        hex: r"3b 46 46 4d 45 54 41 44 41 54 41 31 0a 61 3d 62 5c 0a 63 0a
",
        reference: r#"{
    "packets": [

    ],
    "streams": [

    ],
    "chapters": [

    ],
    "format": {
        "filename": "trailing_bs.ffmeta",
        "nb_streams": 0,
        "nb_programs": 0,
        "nb_stream_groups": 0,
        "format_name": "ffmetadata",
        "format_long_name": "FFmpeg metadata in text",
        "start_time": "0.000000",
        "size": "20",
        "probe_score": 100,
        "tags": {
            "a": "b\nc"
        }
    }
}
[rc=0]
"#,
        probe: 100,
        header_error: None,
    },
    Fixture {
        name: "trailing_bs_eof",
        hex: r"3b 46 46 4d 45 54 41 44 41 54 41 31 0a 61 3d 62 5c
",
        reference: r#"{
    "packets": [

    ],
    "streams": [

    ],
    "chapters": [

    ],
    "format": {
        "filename": "trailing_bs_eof.ffmeta",
        "nb_streams": 0,
        "nb_programs": 0,
        "nb_stream_groups": 0,
        "format_name": "ffmetadata",
        "format_long_name": "FFmpeg metadata in text",
        "start_time": "0.000000",
        "size": "17",
        "probe_score": 100,
        "tags": {
            "a": "b"
        }
    }
}
[rc=0]
"#,
        probe: 100,
        header_error: None,
    },
    Fixture {
        name: "overwrite",
        hex: r"3b 46 46 4d 45 54 41 44 41 54 41 31 0a 61 3d 31 0a 62 3d 32 0a 41 3d 33 0a 63 3d 34 0a 62 3d 35
0a
",
        reference: r#"{
    "packets": [

    ],
    "streams": [

    ],
    "chapters": [

    ],
    "format": {
        "filename": "overwrite.ffmeta",
        "nb_streams": 0,
        "nb_programs": 0,
        "nb_stream_groups": 0,
        "format_name": "ffmetadata",
        "format_long_name": "FFmpeg metadata in text",
        "start_time": "0.000000",
        "size": "33",
        "probe_score": 100,
        "tags": {
            "c": "4",
            "A": "3",
            "b": "5"
        }
    }
}
[rc=0]
"#,
        probe: 100,
        header_error: None,
    },
    Fixture {
        name: "value_equals",
        hex: r"3b 46 46 4d 45 54 41 44 41 54 41 31 0a 61 3d 62 3d 63 0a
",
        reference: r#"{
    "packets": [

    ],
    "streams": [

    ],
    "chapters": [

    ],
    "format": {
        "filename": "value_equals.ffmeta",
        "nb_streams": 0,
        "nb_programs": 0,
        "nb_stream_groups": 0,
        "format_name": "ffmetadata",
        "format_long_name": "FFmpeg metadata in text",
        "start_time": "0.000000",
        "size": "19",
        "probe_score": 100,
        "tags": {
            "a": "b=c"
        }
    }
}
[rc=0]
"#,
        probe: 100,
        header_error: None,
    },
    Fixture {
        name: "empty_key",
        hex: r"3b 46 46 4d 45 54 41 44 41 54 41 31 0a 3d 76 0a
",
        reference: r#"{
    "packets": [

    ],
    "streams": [

    ],
    "chapters": [

    ],
    "format": {
        "filename": "empty_key.ffmeta",
        "nb_streams": 0,
        "nb_programs": 0,
        "nb_stream_groups": 0,
        "format_name": "ffmetadata",
        "format_long_name": "FFmpeg metadata in text",
        "start_time": "0.000000",
        "size": "16",
        "probe_score": 100,
        "tags": {
            "": "v"
        }
    }
}
[rc=0]
"#,
        probe: 100,
        header_error: None,
    },
    Fixture {
        name: "empty_value",
        hex: r"3b 46 46 4d 45 54 41 44 41 54 41 31 0a 6b 3d 0a
",
        reference: r#"{
    "packets": [

    ],
    "streams": [

    ],
    "chapters": [

    ],
    "format": {
        "filename": "empty_value.ffmeta",
        "nb_streams": 0,
        "nb_programs": 0,
        "nb_stream_groups": 0,
        "format_name": "ffmetadata",
        "format_long_name": "FFmpeg metadata in text",
        "start_time": "0.000000",
        "size": "16",
        "probe_score": 100,
        "tags": {
            "k": ""
        }
    }
}
[rc=0]
"#,
        probe: 100,
        header_error: None,
    },
    Fixture {
        name: "long_line",
        hex: r"3b 46 46 4d 45 54 41 44 41 54 41 31 0a 61 3d 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78
78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78
78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78
78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78
78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78
78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78
78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78
78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78
78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78
78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78
78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78
78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78
78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78
78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78
78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78
78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78
78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78
78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78
78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78
78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78
78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78
78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78
78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78
78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78
78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78
78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78
78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78
78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78
78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78
78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78
78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78
78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78
78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78
78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78
78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78
78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78
78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78
78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78
78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78
78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78
78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78
78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78
78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78
78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78
78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78
78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78
78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78
78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78
78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78
78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78
78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78
78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78
78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78
78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78
78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78
78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78
78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78
78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78
78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78
78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78
78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78
78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78
78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78
78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78
78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78
78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78
78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78
78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78
78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78
78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78
78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78
78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78
78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78
78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78
78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78
78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78
78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78
78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78
78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78
78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78
78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78
78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78
78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78
78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78
78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78
78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78
78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78
78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78
78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78
78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78
78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78
78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78
78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78
78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78 78
78 78 78 78 78 78 78 0a 62 3d 32 0a
",
        reference: r#"{
    "packets": [

    ],
    "streams": [

    ],
    "chapters": [

    ],
    "format": {
        "filename": "long_line.ffmeta",
        "nb_streams": 0,
        "nb_programs": 0,
        "nb_stream_groups": 0,
        "format_name": "ffmetadata",
        "format_long_name": "FFmpeg metadata in text",
        "start_time": "0.000000",
        "size": "3020",
        "probe_score": 100,
        "tags": {
            "a": "xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx",
            "b": "2"
        }
    }
}
[rc=0]
"#,
        probe: 100,
        header_error: None,
    },
    Fixture {
        name: "multi_stream",
        hex: r"3b 46 46 4d 45 54 41 44 41 54 41 31 0a 5b 53 54 52 45 41 4d 5d 0a 69 64 3d 30 0a 6c 61 6e 67 75
61 67 65 3d 65 6e 67 0a 5b 53 54 52 45 41 4d 5d 0a 69 64 3d 31 0a
",
        reference: r#"{
    "packets": [

    ],
    "streams": [
        {
            "index": 0,
            "codec_type": "data",
            "codec_tag_string": "[0][0][0][0]",
            "codec_tag": "0x0000",
            "r_frame_rate": "0/0",
            "avg_frame_rate": "0/0",
            "time_base": "1/90000",
            "disposition": {
                "default": 0,
                "dub": 0,
                "original": 0,
                "comment": 0,
                "lyrics": 0,
                "karaoke": 0,
                "forced": 0,
                "hearing_impaired": 0,
                "visual_impaired": 0,
                "clean_effects": 0,
                "attached_pic": 0,
                "timed_thumbnails": 0,
                "non_diegetic": 0,
                "captions": 0,
                "descriptions": 0,
                "metadata": 0,
                "dependent": 0,
                "still_image": 0,
                "multilayer": 0
            },
            "tags": {
                "id": "0",
                "language": "eng"
            }
        },
        {
            "index": 1,
            "codec_type": "data",
            "codec_tag_string": "[0][0][0][0]",
            "codec_tag": "0x0000",
            "r_frame_rate": "0/0",
            "avg_frame_rate": "0/0",
            "time_base": "1/90000",
            "disposition": {
                "default": 0,
                "dub": 0,
                "original": 0,
                "comment": 0,
                "lyrics": 0,
                "karaoke": 0,
                "forced": 0,
                "hearing_impaired": 0,
                "visual_impaired": 0,
                "clean_effects": 0,
                "attached_pic": 0,
                "timed_thumbnails": 0,
                "non_diegetic": 0,
                "captions": 0,
                "descriptions": 0,
                "metadata": 0,
                "dependent": 0,
                "still_image": 0,
                "multilayer": 0
            },
            "tags": {
                "id": "1"
            }
        }
    ],
    "chapters": [

    ],
    "format": {
        "filename": "multi_stream.ffmeta",
        "nb_streams": 2,
        "nb_programs": 0,
        "nb_stream_groups": 0,
        "format_name": "ffmetadata",
        "format_long_name": "FFmpeg metadata in text",
        "start_time": "0.000000",
        "size": "54",
        "probe_score": 100
    }
}
[rc=0]
"#,
        probe: 100,
        header_error: None,
    },
    Fixture {
        name: "stream_chapter_interleave",
        hex: r"3b 46 46 4d 45 54 41 44 41 54 41 31 0a 5b 53 54 52 45 41 4d 5d 0a 61 3d 31 0a 5b 43 48 41 50 54
45 52 5d 0a 54 49 4d 45 42 41 53 45 3d 31 2f 31 30 30 30 0a 53 54 41 52 54 3d 30 0a 45 4e 44 3d
31 0a 62 3d 32 0a 5b 53 54 52 45 41 4d 5d 0a 63 3d 33 0a
",
        reference: r#"{
    "packets": [

    ],
    "streams": [
        {
            "index": 0,
            "codec_type": "data",
            "codec_tag_string": "[0][0][0][0]",
            "codec_tag": "0x0000",
            "r_frame_rate": "0/0",
            "avg_frame_rate": "0/0",
            "time_base": "1/90000",
            "start_pts": 0,
            "start_time": "0.000000",
            "duration_ts": 90,
            "duration": "0.001000",
            "disposition": {
                "default": 0,
                "dub": 0,
                "original": 0,
                "comment": 0,
                "lyrics": 0,
                "karaoke": 0,
                "forced": 0,
                "hearing_impaired": 0,
                "visual_impaired": 0,
                "clean_effects": 0,
                "attached_pic": 0,
                "timed_thumbnails": 0,
                "non_diegetic": 0,
                "captions": 0,
                "descriptions": 0,
                "metadata": 0,
                "dependent": 0,
                "still_image": 0,
                "multilayer": 0
            },
            "tags": {
                "a": "1"
            }
        },
        {
            "index": 1,
            "codec_type": "data",
            "codec_tag_string": "[0][0][0][0]",
            "codec_tag": "0x0000",
            "r_frame_rate": "0/0",
            "avg_frame_rate": "0/0",
            "time_base": "1/90000",
            "start_pts": 0,
            "start_time": "0.000000",
            "duration_ts": 90,
            "duration": "0.001000",
            "disposition": {
                "default": 0,
                "dub": 0,
                "original": 0,
                "comment": 0,
                "lyrics": 0,
                "karaoke": 0,
                "forced": 0,
                "hearing_impaired": 0,
                "visual_impaired": 0,
                "clean_effects": 0,
                "attached_pic": 0,
                "timed_thumbnails": 0,
                "non_diegetic": 0,
                "captions": 0,
                "descriptions": 0,
                "metadata": 0,
                "dependent": 0,
                "still_image": 0,
                "multilayer": 0
            },
            "tags": {
                "c": "3"
            }
        }
    ],
    "chapters": [
        {
            "id": 0,
            "time_base": "1/1000",
            "start": 0,
            "start_time": "0.000000",
            "end": 1,
            "end_time": "0.001000",
            "tags": {
                "b": "2"
            }
        }
    ],
    "format": {
        "filename": "stream_chapter_interleave.ffmeta",
        "nb_streams": 2,
        "nb_programs": 0,
        "nb_stream_groups": 0,
        "format_name": "ffmetadata",
        "format_long_name": "FFmpeg metadata in text",
        "start_time": "0.000000",
        "duration": "0.001000",
        "size": "83",
        "bit_rate": "664000",
        "probe_score": 100
    }
}
[rc=0]
"#,
        probe: 100,
        header_error: None,
    },
    Fixture {
        name: "empty_stream_section",
        hex: r"3b 46 46 4d 45 54 41 44 41 54 41 31 0a 5b 53 54 52 45 41 4d 5d 0a 5b 53 54 52 45 41 4d 5d 0a 61
3d 31 0a
",
        reference: r#"{
    "packets": [

    ],
    "streams": [
        {
            "index": 0,
            "codec_type": "data",
            "codec_tag_string": "[0][0][0][0]",
            "codec_tag": "0x0000",
            "r_frame_rate": "0/0",
            "avg_frame_rate": "0/0",
            "time_base": "1/90000",
            "disposition": {
                "default": 0,
                "dub": 0,
                "original": 0,
                "comment": 0,
                "lyrics": 0,
                "karaoke": 0,
                "forced": 0,
                "hearing_impaired": 0,
                "visual_impaired": 0,
                "clean_effects": 0,
                "attached_pic": 0,
                "timed_thumbnails": 0,
                "non_diegetic": 0,
                "captions": 0,
                "descriptions": 0,
                "metadata": 0,
                "dependent": 0,
                "still_image": 0,
                "multilayer": 0
            }
        },
        {
            "index": 1,
            "codec_type": "data",
            "codec_tag_string": "[0][0][0][0]",
            "codec_tag": "0x0000",
            "r_frame_rate": "0/0",
            "avg_frame_rate": "0/0",
            "time_base": "1/90000",
            "disposition": {
                "default": 0,
                "dub": 0,
                "original": 0,
                "comment": 0,
                "lyrics": 0,
                "karaoke": 0,
                "forced": 0,
                "hearing_impaired": 0,
                "visual_impaired": 0,
                "clean_effects": 0,
                "attached_pic": 0,
                "timed_thumbnails": 0,
                "non_diegetic": 0,
                "captions": 0,
                "descriptions": 0,
                "metadata": 0,
                "dependent": 0,
                "still_image": 0,
                "multilayer": 0
            },
            "tags": {
                "a": "1"
            }
        }
    ],
    "chapters": [

    ],
    "format": {
        "filename": "empty_stream_section.ffmeta",
        "nb_streams": 2,
        "nb_programs": 0,
        "nb_stream_groups": 0,
        "format_name": "ffmetadata",
        "format_long_name": "FFmpeg metadata in text",
        "start_time": "0.000000",
        "size": "35",
        "probe_score": 100
    }
}
[rc=0]
"#,
        probe: 100,
        header_error: None,
    },
    Fixture {
        name: "chap_no_timebase",
        hex: r"3b 46 46 4d 45 54 41 44 41 54 41 31 0a 5b 43 48 41 50 54 45 52 5d 0a 53 54 41 52 54 3d 30 0a 45
4e 44 3d 31 30 30 30 0a 74 69 74 6c 65 3d 78 0a
",
        reference: r#"{
    "packets": [

    ],
    "streams": [

    ],
    "chapters": [
        {
            "id": 0,
            "time_base": "1/1000000000",
            "start": 0,
            "start_time": "0.000000",
            "end": 1000,
            "end_time": "0.000001",
            "tags": {
                "title": "x"
            }
        }
    ],
    "format": {
        "filename": "chap_no_timebase.ffmeta",
        "nb_streams": 0,
        "nb_programs": 0,
        "nb_stream_groups": 0,
        "format_name": "ffmetadata",
        "format_long_name": "FFmpeg metadata in text",
        "start_time": "0.000000",
        "duration": "0.000001",
        "size": "48",
        "bit_rate": "384000000",
        "probe_score": 100
    }
}
[rc=0]
"#,
        probe: 100,
        header_error: None,
    },
    Fixture {
        name: "chap_no_start",
        hex: r"3b 46 46 4d 45 54 41 44 41 54 41 31 0a 5b 43 48 41 50 54 45 52 5d 0a 54 49 4d 45 42 41 53 45 3d
31 2f 31 30 30 30 0a 45 4e 44 3d 31 30 30 0a 74 69 74 6c 65 3d 78 0a
",
        reference: r#"{
    "packets": [

    ],
    "streams": [

    ],
    "chapters": [
        {
            "id": 0,
            "time_base": "1/1000",
            "start": 0,
            "start_time": "0.000000",
            "end": 100,
            "end_time": "0.100000",
            "tags": {
                "title": "x"
            }
        }
    ],
    "format": {
        "filename": "chap_no_start.ffmeta",
        "nb_streams": 0,
        "nb_programs": 0,
        "nb_stream_groups": 0,
        "format_name": "ffmetadata",
        "format_long_name": "FFmpeg metadata in text",
        "start_time": "0.000000",
        "duration": "0.100000",
        "size": "55",
        "bit_rate": "4400",
        "probe_score": 100
    }
}
[rc=0]
"#,
        probe: 100,
        header_error: None,
    },
    Fixture {
        name: "chap_no_end",
        hex: r"3b 46 46 4d 45 54 41 44 41 54 41 31 0a 5b 43 48 41 50 54 45 52 5d 0a 54 49 4d 45 42 41 53 45 3d
31 2f 31 30 30 30 0a 53 54 41 52 54 3d 30 0a 74 69 74 6c 65 3d 78 0a
",
        reference: r#"{
    "packets": [

    ],
    "streams": [

    ],
    "chapters": [
        {
            "id": 0,
            "time_base": "1/1000",
            "start": 0,
            "start_time": "0.000000",
            "end": 0,
            "end_time": "0.000000"
        }
    ],
    "format": {
        "filename": "chap_no_end.ffmeta",
        "nb_streams": 0,
        "nb_programs": 0,
        "nb_stream_groups": 0,
        "format_name": "ffmetadata",
        "format_long_name": "FFmpeg metadata in text",
        "start_time": "0.000000",
        "size": "55",
        "probe_score": 100
    }
}
[rc=0]
"#,
        probe: 100,
        header_error: None,
    },
    Fixture {
        name: "chap2_no_start",
        hex: r"3b 46 46 4d 45 54 41 44 41 54 41 31 0a 5b 43 48 41 50 54 45 52 5d 0a 54 49 4d 45 42 41 53 45 3d
31 2f 31 30 30 30 0a 53 54 41 52 54 3d 30 0a 45 4e 44 3d 31 30 30 0a 5b 43 48 41 50 54 45 52 5d
0a 54 49 4d 45 42 41 53 45 3d 31 2f 31 30 30 30 0a 45 4e 44 3d 32 30 30 0a
",
        reference: r#"{
    "packets": [

    ],
    "streams": [

    ],
    "chapters": [
        {
            "id": 0,
            "time_base": "1/1000",
            "start": 0,
            "start_time": "0.000000",
            "end": 100,
            "end_time": "0.100000"
        },
        {
            "id": 1,
            "time_base": "1/1000",
            "start": 100,
            "start_time": "0.100000",
            "end": 200,
            "end_time": "0.200000"
        }
    ],
    "format": {
        "filename": "chap2_no_start.ffmeta",
        "nb_streams": 0,
        "nb_programs": 0,
        "nb_stream_groups": 0,
        "format_name": "ffmetadata",
        "format_long_name": "FFmpeg metadata in text",
        "start_time": "0.000000",
        "duration": "0.200000",
        "size": "89",
        "bit_rate": "3560",
        "probe_score": 100
    }
}
[rc=0]
"#,
        probe: 100,
        header_error: None,
    },
    Fixture {
        name: "chap_only",
        hex: r"3b 46 46 4d 45 54 41 44 41 54 41 31 0a 5b 43 48 41 50 54 45 52 5d 0a 54 49 4d 45 42 41 53 45 3d
31 2f 31 30 30 30 0a 53 54 41 52 54 3d 30 0a 45 4e 44 3d 31 30 30 0a 5b 43 48 41 50 54 45 52 5d
0a 54 49 4d 45 42 41 53 45 3d 31 2f 31 30 30 30 0a 53 54 41 52 54 3d 31 30 30 0a 45 4e 44 3d 32
30 30 0a
",
        reference: r#"{
    "packets": [

    ],
    "streams": [

    ],
    "chapters": [
        {
            "id": 0,
            "time_base": "1/1000",
            "start": 0,
            "start_time": "0.000000",
            "end": 100,
            "end_time": "0.100000"
        },
        {
            "id": 1,
            "time_base": "1/1000",
            "start": 100,
            "start_time": "0.100000",
            "end": 200,
            "end_time": "0.200000"
        }
    ],
    "format": {
        "filename": "chap_only.ffmeta",
        "nb_streams": 0,
        "nb_programs": 0,
        "nb_stream_groups": 0,
        "format_name": "ffmetadata",
        "format_long_name": "FFmpeg metadata in text",
        "start_time": "0.000000",
        "duration": "0.200000",
        "size": "99",
        "bit_rate": "3960",
        "probe_score": 100
    }
}
[rc=0]
"#,
        probe: 100,
        header_error: None,
    },
    Fixture {
        name: "chap_tags",
        hex: r"3b 46 46 4d 45 54 41 44 41 54 41 31 0a 5b 43 48 41 50 54 45 52 5d 0a 54 49 4d 45 42 41 53 45 3d
31 2f 31 30 30 30 0a 53 54 41 52 54 3d 30 0a 45 4e 44 3d 31 30 30 0a 74 69 74 6c 65 3d 43 31 0a
61 72 74 69 73 74 3d 41 0a
",
        reference: r#"{
    "packets": [

    ],
    "streams": [

    ],
    "chapters": [
        {
            "id": 0,
            "time_base": "1/1000",
            "start": 0,
            "start_time": "0.000000",
            "end": 100,
            "end_time": "0.100000",
            "tags": {
                "title": "C1",
                "artist": "A"
            }
        }
    ],
    "format": {
        "filename": "chap_tags.ffmeta",
        "nb_streams": 0,
        "nb_programs": 0,
        "nb_stream_groups": 0,
        "format_name": "ffmetadata",
        "format_long_name": "FFmpeg metadata in text",
        "start_time": "0.000000",
        "duration": "0.100000",
        "size": "73",
        "bit_rate": "5840",
        "probe_score": 100
    }
}
[rc=0]
"#,
        probe: 100,
        header_error: None,
    },
    Fixture {
        name: "chap_long_start",
        hex: r"3b 46 46 4d 45 54 41 44 41 54 41 31 0a 5b 43 48 41 50 54 45 52 5d 0a 54 49 4d 45 42 41 53 45 3d
31 2f 31 30 30 30 0a 53 54 41 52 54 3d 20 20 20 20 20 20 20 20 20 20 20 20 20 20 20 20 20 20 20
20 20 20 20 20 20 20 20 20 20 20 20 20 20 20 20 20 20 20 20 20 20 20 20 20 20 20 20 20 20 20 20
20 20 20 20 20 20 20 20 20 20 20 20 20 20 20 20 20 20 20 20 20 20 20 20 20 20 20 20 20 20 20 20
20 20 20 20 20 20 20 20 20 20 20 20 20 20 20 20 20 20 20 20 20 20 20 20 20 20 20 20 20 20 20 20
20 20 20 20 20 20 20 20 20 20 20 20 20 20 20 20 20 20 20 20 20 20 20 20 20 20 20 20 20 20 20 20
20 20 20 20 20 20 20 20 20 20 20 20 20 20 20 20 20 20 20 20 20 20 20 20 20 20 20 20 20 20 20 20
20 20 20 20 20 20 20 20 20 20 20 20 20 20 20 20 20 20 20 20 20 20 20 20 20 20 20 20 20 20 20 20
20 20 20 20 20 20 20 20 20 20 20 20 20 20 20 20 20 20 20 20 20 20 20 20 20 20 20 20 20 20 20 20
20 20 20 20 20 20 20 20 20 20 20 20 20 20 20 20 20 20 20 20 20 20 20 20 20 20 20 20 20 20 20 20
20 20 20 20 20 20 20 20 20 20 20 20 20 20 20 20 20 20 20 20 20 20 20 20 20 37 0a 45 4e 44 3d 31
30 30 0a
",
        reference: r#"{
    "packets": [

    ],
    "streams": [

    ],
    "chapters": [
        {
            "id": 0,
            "time_base": "1/1000",
            "start": 0,
            "start_time": "0.000000",
            "end": 0,
            "end_time": "0.000000",
            "tags": {
                "END": "100"
            }
        }
    ],
    "format": {
        "filename": "chap_long_start.ffmeta",
        "nb_streams": 0,
        "nb_programs": 0,
        "nb_stream_groups": 0,
        "format_name": "ffmetadata",
        "format_long_name": "FFmpeg metadata in text",
        "start_time": "0.000000",
        "size": "355",
        "probe_score": 100
    }
}
[rc=0]
"#,
        probe: 100,
        header_error: None,
    },
    Fixture {
        name: "neg_start",
        hex: r"3b 46 46 4d 45 54 41 44 41 54 41 31 0a 5b 43 48 41 50 54 45 52 5d 0a 54 49 4d 45 42 41 53 45 3d
31 2f 31 30 30 30 0a 53 54 41 52 54 3d 2d 31 30 30 0a 45 4e 44 3d 31 30 30 0a
",
        reference: r#"{
    "packets": [

    ],
    "streams": [

    ],
    "chapters": [
        {
            "id": 0,
            "time_base": "1/1000",
            "start": -100,
            "start_time": "-0.100000",
            "end": 100,
            "end_time": "0.100000"
        }
    ],
    "format": {
        "filename": "neg_start.ffmeta",
        "nb_streams": 0,
        "nb_programs": 0,
        "nb_stream_groups": 0,
        "format_name": "ffmetadata",
        "format_long_name": "FFmpeg metadata in text",
        "start_time": "0.000000",
        "duration": "0.100000",
        "size": "58",
        "bit_rate": "4640",
        "probe_score": 100
    }
}
[rc=0]
"#,
        probe: 100,
        header_error: None,
    },
    Fixture {
        name: "start_ws",
        hex: r"3b 46 46 4d 45 54 41 44 41 54 41 31 0a 5b 43 48 41 50 54 45 52 5d 0a 54 49 4d 45 42 41 53 45 3d
31 2f 31 30 30 30 0a 53 54 41 52 54 3d 20 20 35 30 20 20 0a 45 4e 44 3d 20 20 31 30 30 20 20 0a
",
        reference: r#"{
    "packets": [

    ],
    "streams": [

    ],
    "chapters": [
        {
            "id": 0,
            "time_base": "1/1000",
            "start": 50,
            "start_time": "0.050000",
            "end": 100,
            "end_time": "0.100000"
        }
    ],
    "format": {
        "filename": "start_ws.ffmeta",
        "nb_streams": 0,
        "nb_programs": 0,
        "nb_stream_groups": 0,
        "format_name": "ffmetadata",
        "format_long_name": "FFmpeg metadata in text",
        "start_time": "0.000000",
        "duration": "0.100000",
        "size": "64",
        "bit_rate": "5120",
        "probe_score": 100
    }
}
[rc=0]
"#,
        probe: 100,
        header_error: None,
    },
    Fixture {
        name: "start_hex",
        hex: r"3b 46 46 4d 45 54 41 44 41 54 41 31 0a 5b 43 48 41 50 54 45 52 5d 0a 54 49 4d 45 42 41 53 45 3d
31 2f 31 30 30 30 0a 53 54 41 52 54 3d 30 78 31 30 0a 45 4e 44 3d 31 30 30 0a
",
        reference: r#"{
    "packets": [

    ],
    "streams": [

    ],
    "chapters": [
        {
            "id": 0,
            "time_base": "1/1000",
            "start": 0,
            "start_time": "0.000000",
            "end": 100,
            "end_time": "0.100000"
        }
    ],
    "format": {
        "filename": "start_hex.ffmeta",
        "nb_streams": 0,
        "nb_programs": 0,
        "nb_stream_groups": 0,
        "format_name": "ffmetadata",
        "format_long_name": "FFmpeg metadata in text",
        "start_time": "0.000000",
        "duration": "0.100000",
        "size": "58",
        "bit_rate": "4640",
        "probe_score": 100
    }
}
[rc=0]
"#,
        probe: 100,
        header_error: None,
    },
    Fixture {
        name: "start_plus",
        hex: r"3b 46 46 4d 45 54 41 44 41 54 41 31 0a 5b 43 48 41 50 54 45 52 5d 0a 54 49 4d 45 42 41 53 45 3d
31 2f 31 30 30 30 0a 53 54 41 52 54 3d 2b 35 30 0a 45 4e 44 3d 31 30 30 0a
",
        reference: r#"{
    "packets": [

    ],
    "streams": [

    ],
    "chapters": [
        {
            "id": 0,
            "time_base": "1/1000",
            "start": 50,
            "start_time": "0.050000",
            "end": 100,
            "end_time": "0.100000"
        }
    ],
    "format": {
        "filename": "start_plus.ffmeta",
        "nb_streams": 0,
        "nb_programs": 0,
        "nb_stream_groups": 0,
        "format_name": "ffmetadata",
        "format_long_name": "FFmpeg metadata in text",
        "start_time": "0.000000",
        "duration": "0.100000",
        "size": "57",
        "bit_rate": "4560",
        "probe_score": 100
    }
}
[rc=0]
"#,
        probe: 100,
        header_error: None,
    },
    Fixture {
        name: "tb_spaces",
        hex: r"3b 46 46 4d 45 54 41 44 41 54 41 31 0a 5b 43 48 41 50 54 45 52 5d 0a 54 49 4d 45 42 41 53 45 3d
20 31 20 2f 20 31 30 30 30 20 0a 53 54 41 52 54 3d 20 30 20 0a 45 4e 44 3d 20 31 30 30 20 0a
",
        reference: r#"{
    "packets": [

    ],
    "streams": [

    ],
    "chapters": [
        {
            "id": 0,
            "time_base": "1/1000000000",
            "start": 0,
            "start_time": "0.000000",
            "end": 100,
            "end_time": "0.000000"
        }
    ],
    "format": {
        "filename": "tb_spaces.ffmeta",
        "nb_streams": 0,
        "nb_programs": 0,
        "nb_stream_groups": 0,
        "format_name": "ffmetadata",
        "format_long_name": "FFmpeg metadata in text",
        "start_time": "0.000000",
        "duration": "0.000000",
        "size": "63",
        "probe_score": 100
    }
}
[rc=0]
"#,
        probe: 100,
        header_error: None,
    },
    Fixture {
        name: "tb_slash_only",
        hex: r"3b 46 46 4d 45 54 41 44 41 54 41 31 0a 5b 43 48 41 50 54 45 52 5d 0a 54 49 4d 45 42 41 53 45 3d
2f 35 0a 53 54 41 52 54 3d 30 0a 45 4e 44 3d 31 30 30 0a
",
        reference: r#"{
    "packets": [

    ],
    "streams": [

    ],
    "chapters": [
        {
            "id": 0,
            "time_base": "1/1000000000",
            "start": 0,
            "start_time": "0.000000",
            "end": 0,
            "end_time": "0.000000",
            "tags": {
                "START": "0",
                "END": "100"
            }
        }
    ],
    "format": {
        "filename": "tb_slash_only.ffmeta",
        "nb_streams": 0,
        "nb_programs": 0,
        "nb_stream_groups": 0,
        "format_name": "ffmetadata",
        "format_long_name": "FFmpeg metadata in text",
        "start_time": "0.000000",
        "duration": "-9223372036.854776",
        "size": "51",
        "probe_score": 100
    }
}
[rc=0]
"#,
        probe: 100,
        header_error: None,
    },
    Fixture {
        name: "tb_trailing_slash",
        hex: r"3b 46 46 4d 45 54 41 44 41 54 41 31 0a 5b 43 48 41 50 54 45 52 5d 0a 54 49 4d 45 42 41 53 45 3d
35 2f 0a 53 54 41 52 54 3d 30 0a 45 4e 44 3d 31 30 30 0a
",
        reference: r#"{
    "packets": [

    ],
    "streams": [

    ],
    "chapters": [
        {
            "id": 0,
            "time_base": "5/1000000000",
            "start": 0,
            "start_time": "0.000000",
            "end": 100,
            "end_time": "0.000000"
        }
    ],
    "format": {
        "filename": "tb_trailing_slash.ffmeta",
        "nb_streams": 0,
        "nb_programs": 0,
        "nb_stream_groups": 0,
        "format_name": "ffmetadata",
        "format_long_name": "FFmpeg metadata in text",
        "start_time": "0.000000",
        "duration": "0.000001",
        "size": "51",
        "bit_rate": "408000000",
        "probe_score": 100
    }
}
[rc=0]
"#,
        probe: 100,
        header_error: None,
    },
    Fixture {
        name: "timebase_partial",
        hex: r"3b 46 46 4d 45 54 41 44 41 54 41 31 0a 5b 43 48 41 50 54 45 52 5d 0a 54 49 4d 45 42 41 53 45 3d
35 0a 53 54 41 52 54 3d 30 0a 45 4e 44 3d 31 30 30 30 0a
",
        reference: r#"{
    "packets": [

    ],
    "streams": [

    ],
    "chapters": [
        {
            "id": 0,
            "time_base": "5/1000000000",
            "start": 0,
            "start_time": "0.000000",
            "end": 1000,
            "end_time": "0.000005"
        }
    ],
    "format": {
        "filename": "timebase_partial.ffmeta",
        "nb_streams": 0,
        "nb_programs": 0,
        "nb_stream_groups": 0,
        "format_name": "ffmetadata",
        "format_long_name": "FFmpeg metadata in text",
        "start_time": "0.000000",
        "duration": "0.000005",
        "size": "51",
        "bit_rate": "81600000",
        "probe_score": 100
    }
}
[rc=0]
"#,
        probe: 100,
        header_error: None,
    },
    Fixture {
        name: "timebase_big",
        hex: r"3b 46 46 4d 45 54 41 44 41 54 41 31 0a 5b 43 48 41 50 54 45 52 5d 0a 54 49 4d 45 42 41 53 45 3d
31 2f 32 31 34 37 34 38 33 36 34 37 0a 53 54 41 52 54 3d 30 0a 45 4e 44 3d 31 30 30 0a
",
        reference: r#"{
    "packets": [

    ],
    "streams": [

    ],
    "chapters": [
        {
            "id": 0,
            "time_base": "1/2147483647",
            "start": 0,
            "start_time": "0.000000",
            "end": 100,
            "end_time": "0.000000"
        }
    ],
    "format": {
        "filename": "timebase_big.ffmeta",
        "nb_streams": 0,
        "nb_programs": 0,
        "nb_stream_groups": 0,
        "format_name": "ffmetadata",
        "format_long_name": "FFmpeg metadata in text",
        "start_time": "0.000000",
        "duration": "0.000000",
        "size": "61",
        "probe_score": 100
    }
}
[rc=0]
"#,
        probe: 100,
        header_error: None,
    },
    Fixture {
        name: "timebase_zero_den",
        hex: r"3b 46 46 4d 45 54 41 44 41 54 41 31 0a 5b 43 48 41 50 54 45 52 5d 0a 54 49 4d 45 42 41 53 45 3d
31 2f 30 0a 53 54 41 52 54 3d 30 0a 45 4e 44 3d 31 30 30 0a
",
        reference: r#"{
    "packets": [

    ],
    "streams": [

    ],
    "chapters": [
        {
            "id": 0,
            "time_base": "1/0",
            "start": 0,
            "start_time": "nan",
            "end": 100,
            "end_time": "inf"
        }
    ],
    "format": {
        "filename": "timebase_zero_den.ffmeta",
        "nb_streams": 0,
        "nb_programs": 0,
        "nb_stream_groups": 0,
        "format_name": "ffmetadata",
        "format_long_name": "FFmpeg metadata in text",
        "start_time": "0.000000",
        "size": "52",
        "probe_score": 100
    }
}
[rc=0]
"#,
        probe: 100,
        header_error: None,
    },
    Fixture {
        name: "timebase_zero_num",
        hex: r"3b 46 46 4d 45 54 41 44 41 54 41 31 0a 5b 43 48 41 50 54 45 52 5d 0a 54 49 4d 45 42 41 53 45 3d
30 2f 31 30 30 30 0a 53 54 41 52 54 3d 30 0a 45 4e 44 3d 31 30 30 0a
",
        reference: r#"{
    "packets": [

    ],
    "streams": [

    ],
    "chapters": [
        {
            "id": 0,
            "time_base": "0/1000",
            "start": 0,
            "start_time": "0.000000",
            "end": 100,
            "end_time": "0.000000"
        }
    ],
    "format": {
        "filename": "timebase_zero_num.ffmeta",
        "nb_streams": 0,
        "nb_programs": 0,
        "nb_stream_groups": 0,
        "format_name": "ffmetadata",
        "format_long_name": "FFmpeg metadata in text",
        "start_time": "0.000000",
        "duration": "0.000000",
        "size": "55",
        "probe_score": 100
    }
}
[rc=0]
"#,
        probe: 100,
        header_error: None,
    },
    Fixture {
        name: "tb_neg",
        hex: r"3b 46 46 4d 45 54 41 44 41 54 41 31 0a 5b 43 48 41 50 54 45 52 5d 0a 54 49 4d 45 42 41 53 45 3d
2d 31 2f 31 30 30 30 0a 53 54 41 52 54 3d 30 0a 45 4e 44 3d 31 30 30 0a
",
        reference: r#"{
    "packets": [

    ],
    "streams": [

    ],
    "chapters": [
        {
            "id": 0,
            "time_base": "-1/1000",
            "start": 0,
            "start_time": "-0.000000",
            "end": 100,
            "end_time": "-0.100000"
        }
    ],
    "format": {
        "filename": "tb_neg.ffmeta",
        "nb_streams": 0,
        "nb_programs": 0,
        "nb_stream_groups": 0,
        "format_name": "ffmetadata",
        "format_long_name": "FFmpeg metadata in text",
        "start_time": "0.000000",
        "size": "56",
        "probe_score": 100
    }
}
[rc=0]
"#,
        probe: 100,
        header_error: None,
    },
    Fixture {
        name: "many_chapters",
        hex: r"3b 46 46 4d 45 54 41 44 41 54 41 31 0a 5b 43 48 41 50 54 45 52 5d 0a 54 49 4d 45 42 41 53 45 3d
31 2f 31 30 30 30 0a 53 54 41 52 54 3d 30 0a 45 4e 44 3d 35 30 0a 5b 43 48 41 50 54 45 52 5d 0a
54 49 4d 45 42 41 53 45 3d 31 2f 31 30 30 30 0a 53 54 41 52 54 3d 31 30 30 0a 45 4e 44 3d 31 35
30 0a 5b 43 48 41 50 54 45 52 5d 0a 54 49 4d 45 42 41 53 45 3d 31 2f 31 30 30 30 0a 53 54 41 52
54 3d 32 30 30 0a 45 4e 44 3d 32 35 30 0a 5b 43 48 41 50 54 45 52 5d 0a 54 49 4d 45 42 41 53 45
3d 31 2f 31 30 30 30 0a 53 54 41 52 54 3d 33 30 30 0a 45 4e 44 3d 33 35 30 0a 5b 43 48 41 50 54
45 52 5d 0a 54 49 4d 45 42 41 53 45 3d 31 2f 31 30 30 30 0a 53 54 41 52 54 3d 34 30 30 0a 45 4e
44 3d 34 35 30 0a
",
        reference: r#"{
    "packets": [

    ],
    "streams": [

    ],
    "chapters": [
        {
            "id": 0,
            "time_base": "1/1000",
            "start": 0,
            "start_time": "0.000000",
            "end": 50,
            "end_time": "0.050000"
        },
        {
            "id": 1,
            "time_base": "1/1000",
            "start": 100,
            "start_time": "0.100000",
            "end": 150,
            "end_time": "0.150000"
        },
        {
            "id": 2,
            "time_base": "1/1000",
            "start": 200,
            "start_time": "0.200000",
            "end": 250,
            "end_time": "0.250000"
        },
        {
            "id": 3,
            "time_base": "1/1000",
            "start": 300,
            "start_time": "0.300000",
            "end": 350,
            "end_time": "0.350000"
        },
        {
            "id": 4,
            "time_base": "1/1000",
            "start": 400,
            "start_time": "0.400000",
            "end": 450,
            "end_time": "0.450000"
        }
    ],
    "format": {
        "filename": "many_chapters.ffmeta",
        "nb_streams": 0,
        "nb_programs": 0,
        "nb_stream_groups": 0,
        "format_name": "ffmetadata",
        "format_long_name": "FFmpeg metadata in text",
        "start_time": "0.000000",
        "duration": "0.450000",
        "size": "230",
        "bit_rate": "4088",
        "probe_score": 100
    }
}
[rc=0]
"#,
        probe: 100,
        header_error: None,
    },
    Fixture {
        name: "latin1",
        hex: r"3b 46 46 4d 45 54 41 44 41 54 41 31 0a 61 3d e9 0a
",
        reference: r#"{
    "packets": [

    ],
    "streams": [

    ],
    "chapters": [

    ],
    "format": {
        "filename": "latin1.ffmeta",
        "nb_streams": 0,
        "nb_programs": 0,
        "nb_stream_groups": 0,
        "format_name": "ffmetadata",
        "format_long_name": "FFmpeg metadata in text",
        "start_time": "0.000000",
        "size": "17",
        "probe_score": 100,
        "tags": {
            "a": "�"
        }
    }
}
[rc=0]
"#,
        probe: 100,
        header_error: None,
    },
    Fixture {
        name: "hdr_prefix_tag",
        hex: r"3b 46 46 4d 45 54 41 44 41 54 41 31 74 69 74 6c 65 3d 78 0a
",
        reference: r#"{
    "packets": [

    ],
    "streams": [

    ],
    "chapters": [

    ],
    "format": {
        "filename": "hdr_prefix_tag.ffmeta",
        "nb_streams": 0,
        "nb_programs": 0,
        "nb_stream_groups": 0,
        "format_name": "ffmetadata",
        "format_long_name": "FFmpeg metadata in text",
        "start_time": "0.000000",
        "size": "20",
        "probe_score": 100
    }
}
[rc=0]
"#,
        probe: 100,
        header_error: None,
    },
    Fixture {
        name: "stream_spaces",
        hex: r"3b 46 46 4d 45 54 41 44 41 54 41 31 0a 5b 53 54 52 45 41 4d 5d 20 0a 61 3d 31 0a
",
        reference: r#"{
    "packets": [

    ],
    "streams": [

    ],
    "chapters": [

    ],
    "format": {
        "filename": "stream_spaces.ffmeta",
        "nb_streams": 0,
        "nb_programs": 0,
        "nb_stream_groups": 0,
        "format_name": "ffmetadata",
        "format_long_name": "FFmpeg metadata in text",
        "start_time": "0.000000",
        "size": "27",
        "probe_score": 100,
        "tags": {
            "a": "1"
        }
    }
}
[rc=0]
"#,
        probe: 100,
        header_error: None,
    },
    Fixture {
        name: "header_no_nl_tags",
        hex: r"3b 46 46 4d 45 54 41 44 41 54 41 31 0a 78 3d 31
",
        reference: r#"{
    "packets": [

    ],
    "streams": [

    ],
    "chapters": [

    ],
    "format": {
        "filename": "header_no_nl_tags.ffmeta",
        "nb_streams": 0,
        "nb_programs": 0,
        "nb_stream_groups": 0,
        "format_name": "ffmetadata",
        "format_long_name": "FFmpeg metadata in text",
        "start_time": "0.000000",
        "size": "16",
        "probe_score": 100,
        "tags": {
            "x": "1"
        }
    }
}
[rc=0]
"#,
        probe: 100,
        header_error: None,
    },
    Fixture {
        name: "chap_no_lines",
        hex: r"3b 46 46 4d 45 54 41 44 41 54 41 31 0a 5b 43 48 41 50 54 45 52 5d 0a
",
        reference: r#"{
    "packets": [

    ],
    "streams": [

    ],
    "chapters": [
        {
            "id": 0,
            "time_base": "1/1000000000",
            "start": 0,
            "start_time": "0.000000",
            "end": 0,
            "end_time": "0.000000"
        }
    ],
    "format": {
        "filename": "chap_no_lines.ffmeta",
        "nb_streams": 0,
        "nb_programs": 0,
        "nb_stream_groups": 0,
        "format_name": "ffmetadata",
        "format_long_name": "FFmpeg metadata in text",
        "start_time": "0.000000",
        "duration": "-9223372036.854776",
        "size": "23",
        "probe_score": 100
    }
}
[rc=0]
"#,
        probe: 100,
        header_error: None,
    },
    Fixture {
        name: "chap_only_timebase",
        hex: r"3b 46 46 4d 45 54 41 44 41 54 41 31 0a 5b 43 48 41 50 54 45 52 5d 0a 54 49 4d 45 42 41 53 45 3d
31 2f 31 30 30 30 0a
",
        reference: r#"{
    "packets": [

    ],
    "streams": [

    ],
    "chapters": [
        {
            "id": 0,
            "time_base": "1/1000",
            "start": 0,
            "start_time": "0.000000",
            "end": 0,
            "end_time": "0.000000"
        }
    ],
    "format": {
        "filename": "chap_only_timebase.ffmeta",
        "nb_streams": 0,
        "nb_programs": 0,
        "nb_stream_groups": 0,
        "format_name": "ffmetadata",
        "format_long_name": "FFmpeg metadata in text",
        "start_time": "0.000000",
        "size": "39",
        "probe_score": 100
    }
}
[rc=0]
"#,
        probe: 100,
        header_error: None,
    },
    Fixture {
        name: "chap_start_garbage",
        hex: r"3b 46 46 4d 45 54 41 44 41 54 41 31 0a 5b 43 48 41 50 54 45 52 5d 0a 54 49 4d 45 42 41 53 45 3d
31 2f 31 30 30 30 0a 53 54 41 52 54 3d 30 61 62 63 0a 45 4e 44 3d 31 30 30 0a
",
        reference: r#"{
    "packets": [

    ],
    "streams": [

    ],
    "chapters": [
        {
            "id": 0,
            "time_base": "1/1000",
            "start": 0,
            "start_time": "0.000000",
            "end": 100,
            "end_time": "0.100000"
        }
    ],
    "format": {
        "filename": "chap_start_garbage.ffmeta",
        "nb_streams": 0,
        "nb_programs": 0,
        "nb_stream_groups": 0,
        "format_name": "ffmetadata",
        "format_long_name": "FFmpeg metadata in text",
        "start_time": "0.000000",
        "duration": "0.100000",
        "size": "58",
        "bit_rate": "4640",
        "probe_score": 100
    }
}
[rc=0]
"#,
        probe: 100,
        header_error: None,
    },
    Fixture {
        name: "chapter_after_tags",
        hex: r"3b 46 46 4d 45 54 41 44 41 54 41 31 0a 78 3d 31 0a 5b 43 48 41 50 54 45 52 5d 0a 54 49 4d 45 42
41 53 45 3d 31 2f 31 30 30 30 0a 53 54 41 52 54 3d 30 0a 45 4e 44 3d 31 0a
",
        reference: r#"{
    "packets": [

    ],
    "streams": [

    ],
    "chapters": [
        {
            "id": 0,
            "time_base": "1/1000",
            "start": 0,
            "start_time": "0.000000",
            "end": 1,
            "end_time": "0.001000"
        }
    ],
    "format": {
        "filename": "chapter_after_tags.ffmeta",
        "nb_streams": 0,
        "nb_programs": 0,
        "nb_stream_groups": 0,
        "format_name": "ffmetadata",
        "format_long_name": "FFmpeg metadata in text",
        "start_time": "0.000000",
        "duration": "0.001000",
        "size": "57",
        "bit_rate": "456000",
        "probe_score": 100,
        "tags": {
            "x": "1"
        }
    }
}
[rc=0]
"#,
        probe: 100,
        header_error: None,
    },
    Fixture {
        name: "crlf_escaped",
        hex: r"3b 46 46 4d 45 54 41 44 41 54 41 31 0d 0a 61 3d 62 5c 0d 0a 63 0d 0a
",
        reference: r#"{
    "packets": [

    ],
    "streams": [

    ],
    "chapters": [

    ],
    "format": {
        "filename": "crlf_escaped.ffmeta",
        "nb_streams": 0,
        "nb_programs": 0,
        "nb_stream_groups": 0,
        "format_name": "ffmetadata",
        "format_long_name": "FFmpeg metadata in text",
        "start_time": "0.000000",
        "size": "23",
        "probe_score": 100,
        "tags": {
            "a": "b\r"
        }
    }
}
[rc=0]
"#,
        probe: 100,
        header_error: None,
    },
    Fixture {
        name: "bad_start_end",
        hex: r"3b 46 46 4d 45 54 41 44 41 54 41 31 0a 5b 43 48 41 50 54 45 52 5d 0a 54 49 4d 45 42 41 53 45 3d
31 2f 31 30 30 30 0a 53 54 41 52 54 3d 35 30 30 0a 45 4e 44 3d 31 30 30 0a 74 69 74 6c 65 3d 78
0a
",
        reference: r"{

}
[stderr]
[ffmetadata @ 000001bd93264a40] Chapter end time 100 before start 500
bad_start_end.ffmeta: Cannot allocate memory
[rc=1]
",
        probe: 100,
        header_error: Some(-12),
    },
    Fixture {
        name: "end_negative",
        hex: r"3b 46 46 4d 45 54 41 44 41 54 41 31 0a 5b 43 48 41 50 54 45 52 5d 0a 54 49 4d 45 42 41 53 45 3d
31 2f 31 30 30 30 0a 53 54 41 52 54 3d 30 0a 45 4e 44 3d 2d 31 30 30 0a
",
        reference: r"{

}
[stderr]
[ffmetadata @ 0000020e2d203340] Chapter end time -100 before start 0
end_negative.ffmeta: Cannot allocate memory
[rc=1]
",
        probe: 100,
        header_error: Some(-12),
    },
    Fixture {
        name: "empty",
        hex: r"
",
        reference: r"{

}
[stderr]
empty.ffmeta: Invalid data found when processing input
[rc=1]
",
        probe: 0,
        header_error: None,
    },
    Fixture {
        name: "no_header",
        hex: r"68 65 6c 6c 6f 20 77 6f 72 6c 64 0a
",
        reference: r"{

}
[stderr]
no_header.ffmeta: Invalid data found when processing input
[rc=1]
",
        probe: 0,
        header_error: None,
    },
    Fixture {
        name: "bom",
        hex: r"ef bb bf 3b 46 46 4d 45 54 41 44 41 54 41 31 0a 74 69 74 6c 65 3d 54 0a
",
        reference: r"{

}
[stderr]
bom.ffmeta: Invalid data found when processing input
[rc=1]
",
        probe: 0,
        header_error: None,
    },
    Fixture {
        name: "only_newlines",
        hex: r"0a 0a 0a
",
        reference: r"{

}
[stderr]
only_newlines.ffmeta: Invalid data found when processing input
[rc=1]
",
        probe: 0,
        header_error: None,
    },
];

// ---------------------------------------------------------------------------
// Minimal JSON parser (ffprobe `-of json` output)
// ---------------------------------------------------------------------------

/// A JSON value; objects keep insertion order (ffprobe prints tags in
/// dictionary order).
#[derive(Debug, Clone, PartialEq)]
enum Json {
    Null,
    Bool(bool),
    Num(f64),
    Str(String),
    Arr(Vec<Json>),
    Obj(Vec<(String, Json)>),
}

impl Json {
    fn get(&self, key: &str) -> Option<&Json> {
        match self {
            Self::Obj(entries) => entries.iter().find(|(k, _)| k == key).map(|(_, v)| v),
            _ => None,
        }
    }

    fn as_str(&self) -> Option<&str> {
        match self {
            Self::Str(s) => Some(s),
            _ => None,
        }
    }

    #[allow(clippy::cast_possible_truncation)] // JSON numbers are small
    fn as_i64(&self) -> Option<i64> {
        match self {
            // ffprobe prints integer fields as JSON numbers.
            Self::Num(n) => Some(*n as i64),
            _ => None,
        }
    }

    fn as_arr(&self) -> Option<&[Json]> {
        match self {
            Self::Arr(a) => Some(a),
            _ => None,
        }
    }

    fn as_obj(&self) -> Option<&[(String, Json)]> {
        match self {
            Self::Obj(o) => Some(o),
            _ => None,
        }
    }
}

struct JsonParser<'a> {
    b: &'a [u8],
    pos: usize,
}

impl<'a> JsonParser<'a> {
    fn new(s: &'a str) -> Self {
        Self { b: s.as_bytes(), pos: 0 }
    }

    fn skip_ws(&mut self) {
        while self.pos < self.b.len() && self.b[self.pos].is_ascii_whitespace() {
            self.pos += 1;
        }
    }

    fn parse(&mut self) -> Option<Json> {
        self.skip_ws();
        match self.b.get(self.pos).copied()? {
            b'{' => self.parse_obj(),
            b'[' => self.parse_arr(),
            b'"' => self.parse_string().map(Json::Str),
            b't' => {
                self.pos += 4;
                Some(Json::Bool(true))
            }
            b'f' => {
                self.pos += 5;
                Some(Json::Bool(false))
            }
            b'n' => {
                self.pos += 4;
                Some(Json::Null)
            }
            _ => self.parse_num(),
        }
    }

    fn parse_obj(&mut self) -> Option<Json> {
        self.pos += 1; // {
        let mut entries = Vec::new();
        loop {
            self.skip_ws();
            match self.b.get(self.pos).copied()? {
                b'}' => {
                    self.pos += 1;
                    return Some(Json::Obj(entries));
                }
                b'"' => {}
                _ => return None,
            }
            let key = self.parse_string()?;
            self.skip_ws();
            if self.b.get(self.pos).copied()? != b':' {
                return None;
            }
            self.pos += 1;
            let value = self.parse()?;
            entries.push((key, value));
            self.skip_ws();
            match self.b.get(self.pos).copied()? {
                b',' => self.pos += 1,
                b'}' => {
                    self.pos += 1;
                    return Some(Json::Obj(entries));
                }
                _ => return None,
            }
        }
    }

    fn parse_arr(&mut self) -> Option<Json> {
        self.pos += 1; // [
        let mut items = Vec::new();
        loop {
            self.skip_ws();
            if self.b.get(self.pos).copied()? == b']' {
                self.pos += 1;
                return Some(Json::Arr(items));
            }
            let value = self.parse()?;
            items.push(value);
            self.skip_ws();
            match self.b.get(self.pos).copied()? {
                b',' => self.pos += 1,
                b']' => {
                    self.pos += 1;
                    return Some(Json::Arr(items));
                }
                _ => return None,
            }
        }
    }

    fn parse_string(&mut self) -> Option<String> {
        if self.b.get(self.pos).copied()? != b'"' {
            return None;
        }
        self.pos += 1;
        let mut out = Vec::new();
        loop {
            let c = self.b.get(self.pos).copied()?;
            self.pos += 1;
            match c {
                b'"' => return String::from_utf8(out).ok(),
                b'\\' => {
                    let e = self.b.get(self.pos).copied()?;
                    self.pos += 1;
                    match e {
                        b'"' => out.push(b'"'),
                        b'\\' => out.push(b'\\'),
                        b'/' => out.push(b'/'),
                        b'b' => out.push(8),
                        b'f' => out.push(12),
                        b'n' => out.push(b'\n'),
                        b'r' => out.push(b'\r'),
                        b't' => out.push(b'\t'),
                        b'u' => {
                            // \uXXXX (BMP); ffprobe emits raw UTF-8 otherwise.
                            let hex = self.b.get(self.pos..self.pos + 4)?;
                            self.pos += 4;
                            let mut v = 0u32;
                            for &h in hex {
                                v = v * 16 + (h as char).to_digit(16)?;
                            }
                            let ch = char::from_u32(v)?;
                            let mut buf = [0u8; 4];
                            out.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
                        }
                        _ => return None,
                    }
                }
                _ => out.push(c),
            }
        }
    }

    fn parse_num(&mut self) -> Option<Json> {
        let start = self.pos;
        while self.pos < self.b.len()
            && matches!(self.b[self.pos], b'-' | b'+' | b'.' | b'e' | b'E' | b'0'..=b'9')
        {
            self.pos += 1;
        }
        if start == self.pos {
            return None;
        }
        let s = std::str::from_utf8(&self.b[start..self.pos]).ok()?;
        s.parse::<f64>().ok().map(Json::Num)
    }
}

fn parse_json(text: &str) -> Json {
    let mut p = JsonParser::new(text);
    p.parse().unwrap_or_else(|| panic!("json parse: {text}"))
}

// ---------------------------------------------------------------------------
// ffprobe reference extraction
// ---------------------------------------------------------------------------

/// Load a whitespace-separated hex dump.
fn load_hex(hex: &str) -> Vec<u8> {
    let mut out = Vec::new();
    for tok in hex.split_whitespace() {
        out.push(u8::from_str_radix(tok, 16).unwrap_or_else(|e| panic!("{tok}: {e}")));
    }
    out
}

/// Split the embedded reference into the JSON document and the exit code.
fn split_reference(text: &str) -> (&str, i32) {
    let idx = text.rfind("\n[rc=").unwrap_or_else(|| panic!("no rc marker: {text}"));
    let rc = text[idx + 5..]
        .split('\n')
        .next()
        .unwrap_or_default()
        .trim_end_matches(']')
        .parse()
        .unwrap_or_else(|e| panic!("rc: {e}"));
    let body = &text[..idx];
    let json = match body.rfind("\n[stderr]\n") {
        Some(i) => &body[..i],
        None => body,
    };
    (json, rc)
}

fn parse_time_base(v: &str) -> Option<(i32, i32)> {
    let (n, d) = v.split_once('/')?;
    Some((n.parse().ok()?, d.parse().ok()?))
}

/// The `tags` object of a JSON section, in dictionary order.
fn json_tags(obj: Option<&Json>) -> Vec<(String, String)> {
    obj.and_then(|o| o.get("tags"))
        .and_then(Json::as_obj)
        .map_or_default(|entries| {
            entries
                .iter()
                .map(|(k, v)| (k.clone(), v.as_str().unwrap_or_default().to_string()))
                .collect()
        })
}

/// One `[CHAPTER]` section (only the demuxer-owned fields are kept).
#[derive(Debug, Default)]
struct RefChapter {
    id: Option<i64>,
    time_base: Option<(i32, i32)>,
    start: Option<i64>,
    end: Option<i64>,
    tags: Vec<(String, String)>,
}

/// One stream (only the demuxer-owned fields are kept).
#[derive(Debug, Default)]
struct RefStream {
    codec_type: Option<String>,
    tags: Vec<(String, String)>,
}

#[derive(Debug, Default)]
struct Reference {
    probe_score: Option<i64>,
    nb_streams: Option<i64>,
    format_tags: Vec<(String, String)>,
    start_time: Option<String>,
    /// `None` when ffprobe omits the field (duration N/A).
    duration: Option<String>,
    streams: Vec<RefStream>,
    chapters: Vec<RefChapter>,
}

impl Reference {
    fn from_json(json: &Json) -> Self {
        let format = json.get("format");
        Self {
            probe_score: format.and_then(|f| f.get("probe_score")).and_then(Json::as_i64),
            nb_streams: format.and_then(|f| f.get("nb_streams")).and_then(Json::as_i64),
            format_tags: json_tags(format),
            start_time: format
                .and_then(|f| f.get("start_time"))
                .and_then(Json::as_str)
                .map(str::to_string),
            duration: format
                .and_then(|f| f.get("duration"))
                .and_then(Json::as_str)
                .map(str::to_string),
            streams: json
                .get("streams")
                .and_then(Json::as_arr)
                .map_or_default(|arr| {
                    arr.iter()
                        .map(|s| RefStream {
                            codec_type: s.get("codec_type").and_then(Json::as_str).map(str::to_string),
                            tags: json_tags(Some(s)),
                        })
                        .collect()
                }),
            chapters: json
                .get("chapters")
                .and_then(Json::as_arr)
                .map_or_default(|arr| {
                    arr.iter()
                        .map(|c| RefChapter {
                            id: c.get("id").and_then(Json::as_i64),
                            time_base: c.get("time_base").and_then(Json::as_str).and_then(parse_time_base),
                            start: c.get("start").and_then(Json::as_i64),
                            end: c.get("end").and_then(Json::as_i64),
                            tags: json_tags(Some(c)),
                        })
                        .collect()
                }),
        }
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

fn format_metadata(ctx: &AVFormatContext) -> Vec<(String, String)> {
    ctx.metadata
        .as_ref()
        .map_or_default(|d| {
            d.entries()
                .iter()
                .map(|e| (e.key.clone(), e.value.clone().unwrap_or_default()))
                .collect()
        })
}

/// `seconds` (ffprobe's 6-decimal print) back to `AV_TIME_BASE` units.
#[allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]
fn seconds_to_us(v: &str) -> Option<i64> {
    let f: f64 = v.parse().ok()?;
    Some((f * AV_TIME_BASE as f64).round() as i64)
}

#[test]
fn oracle_ffmetadata_demux() {
    for f in FIXTURES {
        let data = load_hex(f.hex);
        let (json_text, rc) = split_reference(f.reference);
        let r = Reference::from_json(&parse_json(json_text));
        let mut demux = FfmetaDemuxer::new();

        // probe: the demuxer score must equal the ffprobe probe_score.
        assert_eq!(demux.probe(&data), f.probe, "{}: probe", f.name);
        assert_eq!(probe_bytes(&data), f.probe, "{}: probe_bytes", f.name);
        if let Some(score) = r.probe_score {
            assert_eq!(score, i64::from(f.probe), "{}: probe score vs ffprobe", f.name);
        }

        let mut ctx = AVFormatContext::new(f.name);
        let mut io = MemoryIo::from_slice(&data);
        let res = demux.read_header(&mut ctx, &mut io);

        match f.header_error {
            Some(e) => {
                assert_eq!(res, Err(e), "{}: header error", f.name);
                assert_eq!(rc, 1, "{}: ffprobe rc", f.name);
                continue;
            }
            None => {
                res.unwrap_or_else(|e| panic!("{}: header error {e}", f.name));
            }
        }

        // Format identity (avformat_open_input sets iformat before
        // read_header; the crate models it in the context).
        assert_eq!(ctx.format_name, "ffmetadata", "{}: format name", f.name);
        assert_eq!(ctx.format_long_name, "FFmpeg metadata in text", "{}: long name", f.name);
        assert_eq!(ctx.start_time, 0, "{}: start time", f.name);

        if f.probe == 0 {
            // ffprobe rejects the file before read_header; the demuxer
            // has no probe gate. Only the trivial invariants are checked
            // (the per-fixture metadata is asserted by
            // probe_zero_fixtures_demux below).
            assert_eq!(rc, 1, "{}: ffprobe rc", f.name);
            assert_eq!(ctx.streams.len(), 0, "{}: streams", f.name);
            assert_eq!(ctx.chapters.len(), 0, "{}: chapters", f.name);
            assert_eq!(ctx.duration, AV_NOPTS_VALUE, "{}: duration", f.name);
            assert_eq!(demux.read_packet(&mut ctx, &mut io).unwrap_err(), AVERROR_EOF, "{}: read_packet", f.name);
            continue;
        }
        assert_eq!(rc, 0, "{}: ffprobe rc", f.name);

        // Format duration: the demuxer rescales the last chapter end.
        match ctx.chapters.last() {
            Some(last) => {
                let (end, tb) = (last.end, last.time_base);
                assert_eq!(ctx.duration, av_rescale_q(end, tb, AV_TIME_BASE_Q), "{}: duration formula", f.name);
            }
            None => assert_eq!(ctx.duration, AV_NOPTS_VALUE, "{}: duration without chapters", f.name),
        }
        match r.duration.as_deref() {
            // ffprobe omits the field when the duration is N/A.
            None => assert_eq!(ctx.duration, AV_NOPTS_VALUE, "{}: duration N/A", f.name),
            Some(v) => {
                let want = seconds_to_us(v).unwrap_or_else(|| panic!("{}: duration {v}", f.name));
                assert!((ctx.duration - want).abs() <= 1, "{}: duration {} vs ffprobe {v}", f.name, ctx.duration);
            }
        }
        if let Some(v) = r.start_time.as_deref() {
            assert_eq!(seconds_to_us(v), Some(0), "{}: start_time", f.name);
        }

        // Format metadata (dictionary order).
        assert_eq!(format_metadata(&ctx), r.format_tags, "{}: format tags", f.name);

        // Streams: DATA / FFMETADATA, metadata in dictionary order. The
        // remaining stream fields are deduced by avformat_find_stream_info
        // (the JSON writer omits codec_name: no descriptor for FFMETADATA).
        assert_eq!(Some(i64::try_from(ctx.streams.len()).unwrap()), r.nb_streams, "{}: nb_streams", f.name);
        assert_eq!(ctx.streams.len(), r.streams.len(), "{}: stream sections", f.name);
        for (i, st) in ctx.streams.iter().enumerate() {
            let rs = &r.streams[i];
            assert_eq!(st.codecpar.codec_type, AVMEDIA_TYPE_DATA, "{}: stream {i} type", f.name);
            assert_eq!(rs.codec_type.as_deref(), Some("data"), "{}: stream {i} ffprobe type", f.name);
            assert_eq!(st.codecpar.codec_id, AV_CODEC_ID_FFMETADATA, "{}: stream {i} codec", f.name);
            // Demuxer leaves the deduced fields at their defaults.
            assert_eq!(st.time_base, AVRational::new(0, 1), "{}: stream {i} time_base", f.name);
            assert_eq!(st.start_time, AV_NOPTS_VALUE, "{}: stream {i} start_time", f.name);
            assert_eq!(st.duration, AV_NOPTS_VALUE, "{}: stream {i} duration", f.name);
            assert_eq!(st.metadata, rs.tags, "{}: stream {i} tags", f.name);
        }

        // Chapters: id / time_base / start / end / metadata. A missing
        // END= stays AV_NOPTS_VALUE here; demux.c's compute_chapters_end
        // normalises it for ffprobe, so the reference end is not compared
        // for those chapters.
        assert_eq!(ctx.chapters.len(), r.chapters.len(), "{}: chapter count", f.name);
        for (i, ch) in ctx.chapters.iter().enumerate() {
            let rc = &r.chapters[i];
            assert_eq!(Some(ch.id), rc.id, "{}: chapter {i} id", f.name);
            assert_eq!(Some((ch.time_base.num, ch.time_base.den)), rc.time_base, "{}: chapter {i} time_base", f.name);
            assert_eq!(Some(ch.start), rc.start, "{}: chapter {i} start", f.name);
            if ch.end != AV_NOPTS_VALUE {
                assert_eq!(Some(ch.end), rc.end, "{}: chapter {i} end", f.name);
            }
            assert_eq!(ch.metadata, rc.tags, "{}: chapter {i} tags", f.name);
        }

        // The demuxer owns no packets.
        assert_eq!(demux.read_packet(&mut ctx, &mut io).unwrap_err(), AVERROR_EOF, "{}: read_packet", f.name);
    }
}

#[test]
fn probe_bytes_edges() {
    assert_eq!(probe_bytes(b";FFMETADATA1"), 100);
    assert_eq!(probe_bytes(b";FFMETADATA"), 100);
    assert_eq!(probe_bytes(b";FFMETA"), 0);
    assert_eq!(probe_bytes(b""), 0);
    assert_eq!(probe_bytes(b";FFMETADATA1title=x"), 100);
}

/// Probe-0 fixtures: ffprobe rejects them, but the demuxer (which has no
/// probe gate) still parses whatever the bytes contain. These are the
/// demuxer-owned results, hand-derived from the C parser.
#[test]
fn probe_zero_fixtures_demux() {
    for f in FIXTURES.iter().filter(|f| f.probe == 0) {
        let data = load_hex(f.hex);
        let mut ctx = AVFormatContext::new(f.name);
        let mut io = MemoryIo::from_slice(&data);
        let mut demux = FfmetaDemuxer::new();
        demux.read_header(&mut ctx, &mut io).unwrap_or_else(|e| panic!("{}: {e}", f.name));
        let tags = format_metadata(&ctx);
        match f.name {
            // BOM breaks the probe; the second line is still a tag.
            "bom" => assert_eq!(tags, vec![("title".to_string(), "T".to_string())], "bom tags"),
            _ => assert!(tags.is_empty(), "{}: tags {tags:?}", f.name),
        }
    }
}

#[test]
#[allow(clippy::redundant_closure_for_method_calls)]
fn json_parser_roundtrip() {
    // The embedded references must all parse (ffprobe prints `{}` for
    // files it rejects before opening).
    for f in FIXTURES {
        let (json_text, _) = split_reference(f.reference);
        assert!(matches!(parse_json(json_text), Json::Obj(_)), "{}: json", f.name);
    }
    // Escapes / unicode / numbers / empty containers.
    let v = parse_json(r#"{"a":"x\ny\u00e9\\z","n":42,"b":true,"z":null,"arr":[1,2],"o":{}}"#);
    assert_eq!(v.get("a").and_then(Json::as_str), Some("x\ny\u{00e9}\\z"));
    assert_eq!(v.get("n").and_then(Json::as_i64), Some(42));
    assert_eq!(v.get("b"), Some(&Json::Bool(true)));
    assert_eq!(v.get("z"), Some(&Json::Null));
    assert_eq!(v.get("arr").and_then(Json::as_arr).map(|a| a.len()), Some(2));
    assert_eq!(v.get("o").and_then(Json::as_obj).map(|o| o.len()), Some(0));
}
