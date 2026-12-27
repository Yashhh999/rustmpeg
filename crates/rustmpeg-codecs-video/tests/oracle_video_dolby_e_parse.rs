//! Oracle tests for `dolby_e_parse` (`libavcodec/dolby_e_parse.c`,
//! FFmpeg release/9.1).
//!
//! Fixtures are synthetic Dolby E frames built bit-exactly from the
//! release/9.1 syntax (sync word, key, metadata bitstream) plus direct
//! `ff_dolby_e_convert_input` inputs.  The expected outputs were produced
//! by a C harness compiled from the exact `FFmpeg-n9.1/libavcodec/
//! dolby_e_parse.c` (gcc -O2), the ground truth for every field, the
//! `GetBitContext` state and the converted `buffer`.  A live-oracle test
//! additionally exercises the system ffmpeg 9.1 `s337m` demuxer +
//! `dolby_e` parser (skipping any binary whose `-version` mentions
//! "rustmpeg").

use std::path::PathBuf;
use std::process::Command;

use rustmpeg_codecs_video::dolby_e_parse::{
    DBEContext, DolbyEHeaderInfo, FRAME_SAMPLES, MAX_CHANNELS,
    MAX_PROGRAMS, MAX_PROG_CONF, ff_dolby_e_convert_input,
    ff_dolby_e_parse_header,
};
use rustmpeg_util::AVERROR_INVALIDDATA;

fn hex_bytes(s: &str) -> Vec<u8> {
    (0..s.len())
        .step_by(2)
        .filter_map(|i| u8::from_str_radix(s.get(i..i + 2)?, 16).ok())
        .collect()
}

/// Format a parse result exactly like the C oracle harness.
fn fmt_parse(s: &DBEContext, ret: i32, buf_size: i32) -> String {
    let h = &s.metadata;
    let mut o = String::new();
    o.push_str(&format!("ret={ret}\n"));
    o.push_str(&format!("buf_size={buf_size}\n"));
    o.push_str(&format!(
        "word_bits={} word_bytes={} key_present={} input_size={}\n",
        s.word_bits, s.word_bytes, s.key_present, s.input_size));
    o.push_str(&format!(
        "gb_index={} gb_size={} gb_left={}\n",
        s.gb.index, s.gb.size_in_bits, s.gb.get_bits_left()));
    o.push_str(&format!(
        "prog_conf={} nb_channels={} nb_programs={} fr_code={} fr_code_orig={} sample_rate={}\n",
        h.prog_conf, h.nb_channels, h.nb_programs, h.fr_code,
        h.fr_code_orig, h.sample_rate));
    let arr = |a: &[i32; MAX_CHANNELS as usize]| {
        let mut t = String::new();
        for v in a {
            t.push_str(&format!("{v},"));
        }
        t
    };
    o.push_str(&format!("ch_size={}\n", arr(&h.ch_size)));
    o.push_str(&format!(
        "mtd_ext_size={} meter_size={}\n", h.mtd_ext_size, h.meter_size));
    o.push_str(&format!("rev_id={}\n", arr(&h.rev_id)));
    o.push_str(&format!("begin_gain={}\n", arr(&h.begin_gain)));
    o.push_str(&format!("end_gain={}\n", arr(&h.end_gain)));
    o.push_str(&format!(
        "multi_prog_warned={} output_channel_order={}\n",
        h.multi_prog_warned, h.output_channel_order));
    let mut b = String::new();
    for byte in &s.buffer[..96] {
        b.push_str(&format!("{byte:02x}"));
    }
    o.push_str(&format!("buffer={b}\n"));
    o
}

/// Format a convert_input result exactly like the C oracle harness.
fn fmt_convert(s: &DBEContext, ret: i32, nb_words: i32, word_bits: i32) -> String {
    let mut o = String::new();
    o.push_str(&format!("ret={ret}\n"));
    o.push_str(&format!(
        "gb_index={} gb_size={} gb_left={}\n",
        s.gb.index, s.gb.size_in_bits, s.gb.get_bits_left()));
    let bytes = ((nb_words * word_bits + 7) / 8).clamp(0, 4096) as usize;
    let mut b = String::new();
    for byte in &s.buffer[..bytes] {
        b.push_str(&format!("{byte:02x}"));
    }
    o.push_str(&format!("buffer={b}\n"));
    o
}

struct ParseCase {
    name: &'static str,
    hex: &'static str,
}
struct ConvertCase {
    name: &'static str,
    hex: &'static str,
    word_bits: i32,
    key: i32,
    nb_words: i32,
}

const PARSE_CASES: &[ParseCase] = &[
    ParseCase { name: "valid_0_W24_pc0_kp0", hex: "07888e0048011000000000000000000000000c0a0441807c260b434a55a00000100a03a010051c0d84340982ed0621d803c120c238aac14862000000" },
    ParseCase { name: "valid_1_W24_pc0_kp1", hex: "07888f123456127c570234561234561234561234561e3e5253b42a343f155861f61234461837f602314a1fb0621bb6bb14158e11f576d00cfcd37c34000000" },
    ParseCase { name: "valid_2_W24_pc0_kp0", hex: "07888e0048023000000000000000000000000c0a0441807c260b434a55a00000100a03a010051c0d84340982ed0621d803c120c238aac14862000000" },
    ParseCase { name: "valid_3_W24_pc0_kp1", hex: "07888fabcdefab85eaebcdefabcdefabcdefabcdefa7c7ebea4d938dc6ace1984fabcdffa1ce4fbbc8f3a649dba24f02adec37a80ccf69f5456a858d000000" },
    ParseCase { name: "valid_4_W20_pc0_kp0", hex: "0788e00058001100000000000000000000000000000c0a004418007c2600b434a055a0000001000a03a00100501c0d8043409082ed00621d8003c1200c2380aac140862000000000" },
    ParseCase { name: "valid_5_W20_pc0_kp1", hex: "0788f0abcde0ab95e099cde0abcde0abcde0abcde0abcde0a7c7e0efd5e0d7ebe01ff940fe6de0abcce0a1ce40aacdb0b7c060e88d702920e0c9d060a80cc0a7ee60010ca02dede0000000" },
    ParseCase { name: "valid_6_W20_pc11_kp0", hex: "0788e00048b04400000000000000000000000000000c0a004418007c26a055a0000402800e80400147003610d00260b0b418807600f0048000000000" },
    ParseCase { name: "valid_7_W20_pc11_kp1", hex: "0788f099999099d1208c9990999990999990999990999990959390dd8190e5bf30cc39909d9b109719d098de90af89409bf9202d8110ef99609d1990000000" },
    ParseCase { name: "valid_8_W16_pc0_kp0", hex: "078e006c011000000000000000000000000c0a0441807c260b434a55a00000100a03a010051c0d84340982ed0621d803c120c238aac148620000" },
    ParseCase { name: "valid_9_W16_pc18_kp0", hex: "078e0049222000000000000000000000000c0a04418a55a00040280e804014703610d0260b800000" },
    ParseCase { name: "valid_10_W16_pc22_kp1", hex: "078fabcdaba0c8ddabcdabcdabcdabcdabcdabc1a1c9ea4dd7eba08ee1980bcdebe5a54debd9dbfbbb1d8dc61fd52cada4c928c54966aeec23cd0000" },
    ParseCase { name: "valid_11_W16_pc23_kp0", hex: "078e006d755000000000000000000000000c0a0441807c260b434a55a00040280e804014703610d0260bb41887600f048308e2ab052188000000" },
    ParseCase { name: "valid_12_W24_pc23_kp1", hex: "07888fffffffffb68eeffffffffffffffffffffffff3f5fbbe7f83d9f4bcb5aa5fffbfd7f17fbfeb8fc9ef2fd9f44be7789ff0fb7cf71d54fade77ff000000" },
    ParseCase { name: "valid_13_W24_pc1_kp0", hex: "07888e004c111000000000000000000000000c0a0441807c260b434a55a0000000040280e804014703610d0260bb41887600f048308e2ab052188000000000" },
    ParseCase { name: "valid_14_W24_pc10_kp0", hex: "07888e0054a11000000000000000000000000c0a0441807c260b434a55a00000000000000000000100a03a010051c0d84340982ed0621d803c120c238aac14862000000000" },
    ParseCase { name: "valid_15_W20_pc17_kp0", hex: "0788e00055101100000000000000000000000000000c0a004418007c26a055a0000000000000000001000a03a00100501c0d8043409082ed00621d8003c120000000000000" },
    ParseCase { name: "valid_16_W16_pc12_kp0", hex: "078e005cc11000000000000000000000000c0a0441807c26a55a00000100a03a010051c0d84340982ed0621d803c12000000" },
    ParseCase { name: "short_0", hex: "" },
    ParseCase { name: "short_1", hex: "00" },
    ParseCase { name: "short_2", hex: "0000" },
    ParseCase { name: "bad_sync", hex: "00000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000" },
    ParseCase { name: "bad_sync2", hex: "07888e000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000" },
    ParseCase { name: "mtd_size_zero", hex: "07888e000001100000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000" },
    ParseCase { name: "prog_conf_24", hex: "07888e004981100000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000" },
    ParseCase { name: "fr_code_zero", hex: "07888e004800100000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000" },
    ParseCase { name: "fr_code_orig_zero", hex: "07888e004801000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000" },
    ParseCase { name: "trunc_mtd1_W16", hex: "078e0004011000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000" },
    ParseCase { name: "trunc_mtd1_W20", hex: "0788e0000400110000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000" },
    ParseCase { name: "trunc_mtd1_W24", hex: "07888e000401100000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000" },
    ParseCase { name: "pkt_short_sync_only", hex: "07888e" },
    ParseCase { name: "pkt_short_key", hex: "07888e004801" },
    ParseCase { name: "pkt_short_meta", hex: "07888e004801100000" },
    ParseCase { name: "key_no_room", hex: "07888f" },
    ParseCase { name: "key_no_room_20", hex: "0788f0" },
    ParseCase { name: "key16", hex: "078fabcdaba1aaddabcdabcdabcdabcdabcdabcdabcdabcdabcdabcdabcdabcdabcdabcdabcdabcdabcdabcdabcdabcdabcdabcdabcdabcdabcd0000" },
];

const PARSE_EXPECTED: &[&str] = &[
    // valid_0_W24_pc0_kp0
    r#"ret=0
buf_size=60
word_bits=24 word_bytes=3 key_present=0 input_size=0
gb_index=432 gb_size=432 gb_left=0
prog_conf=0 nb_channels=8 nb_programs=2 fr_code=1 fr_code_orig=1 sample_rate=42965
ch_size=3,10,17,24,31,38,45,52,
mtd_ext_size=165 meter_size=90
rev_id=1,4,7,10,13,0,3,6,
begin_gain=5,16,27,38,49,60,71,82,
end_gain=7,20,33,46,59,72,85,98,
multi_prog_warned=0 output_channel_order=0
buffer=0048011000000000000000000000000c0a0441807c260b434a55a00000100a03a010051c0d84340982ed0621d803c120c238aac14862000000000000000000000000000000000000000000000000000000000000000000000000000000000000
"#,
    // valid_1_W24_pc0_kp1
    r#"ret=0
buf_size=63
word_bits=24 word_bytes=3 key_present=1 input_size=0
gb_index=432 gb_size=432 gb_left=0
prog_conf=0 nb_channels=8 nb_programs=2 fr_code=1 fr_code_orig=1 sample_rate=42965
ch_size=3,10,17,24,31,38,45,52,
mtd_ext_size=165 meter_size=90
rev_id=1,4,7,10,13,0,3,6,
begin_gain=5,16,27,38,49,60,71,82,
end_gain=7,20,33,46,59,72,85,98,
multi_prog_warned=0 output_channel_order=0
buffer=0048011000000000000000000000000c0a0441807c260b434a55a00000100a03a010051c0d84340982ed0621d803c120c238aac14862000000000000000000000000000000000000000000000000000000000000000000000000000000000000
"#,
    // valid_2_W24_pc0_kp0
    r#"ret=0
buf_size=60
word_bits=24 word_bytes=3 key_present=0 input_size=0
gb_index=432 gb_size=432 gb_left=0
prog_conf=0 nb_channels=8 nb_programs=2 fr_code=2 fr_code_orig=3 sample_rate=43008
ch_size=3,10,17,24,31,38,45,52,
mtd_ext_size=165 meter_size=90
rev_id=1,4,7,10,13,0,3,6,
begin_gain=5,16,27,38,49,60,71,82,
end_gain=7,20,33,46,59,72,85,98,
multi_prog_warned=0 output_channel_order=0
buffer=0048023000000000000000000000000c0a0441807c260b434a55a00000100a03a010051c0d84340982ed0621d803c120c238aac14862000000000000000000000000000000000000000000000000000000000000000000000000000000000000
"#,
    // valid_3_W24_pc0_kp1
    r#"ret=0
buf_size=63
word_bits=24 word_bytes=3 key_present=1 input_size=0
gb_index=432 gb_size=432 gb_left=0
prog_conf=0 nb_channels=8 nb_programs=2 fr_code=5 fr_code_orig=4 sample_rate=53760
ch_size=3,10,17,24,31,38,45,52,
mtd_ext_size=165 meter_size=90
rev_id=1,4,7,10,13,0,3,6,
begin_gain=5,16,27,38,49,60,71,82,
end_gain=7,20,33,46,59,72,85,98,
multi_prog_warned=0 output_channel_order=0
buffer=0048054000000000000000000000000c0a0441807c260b434a55a00000100a03a010051c0d84340982ed0621d803c120c238aac14862000000000000000000000000000000000000000000000000000000000000000000000000000000000000
"#,
    // valid_4_W20_pc0_kp0
    r#"ret=0
buf_size=72
word_bits=20 word_bytes=3 key_present=0 input_size=0
gb_index=432 gb_size=440 gb_left=8
prog_conf=0 nb_channels=8 nb_programs=2 fr_code=1 fr_code_orig=1 sample_rate=42965
ch_size=3,10,17,24,31,38,45,52,
mtd_ext_size=165 meter_size=90
rev_id=1,4,7,10,13,0,3,6,
begin_gain=5,16,27,38,49,60,71,82,
end_gain=7,20,33,46,59,72,85,98,
multi_prog_warned=0 output_channel_order=0
buffer=0058011000000000000000000000000c0a0441807c260b434a55a00000100a03a010051c0d84340982ed0621d803c120c238aac14862000000000000000000000000000000000000000000000000000000000000000000000000000000000000
"#,
    // valid_5_W20_pc0_kp1
    r#"ret=0
buf_size=75
word_bits=20 word_bytes=3 key_present=1 input_size=0
gb_index=432 gb_size=440 gb_left=8
prog_conf=0 nb_channels=8 nb_programs=2 fr_code=3 fr_code_orig=2 sample_rate=44800
ch_size=3,10,17,24,31,38,45,52,
mtd_ext_size=165 meter_size=90
rev_id=1,4,7,10,13,0,3,6,
begin_gain=5,16,27,38,49,60,71,82,
end_gain=7,20,33,46,59,72,85,98,
multi_prog_warned=0 output_channel_order=0
buffer=0058032000000000000000000000000c0a0441807c260b434a55a00000100a03a010051c0d84340982ed0621d803c120c238aac14862000000000000000000000000000000000000000000000000000000000000000000000000000000000000
"#,
    // valid_6_W20_pc11_kp0
    r#"ret=0
buf_size=60
word_bits=20 word_bytes=3 key_present=0 input_size=0
gb_index=352 gb_size=360 gb_left=8
prog_conf=11 nb_channels=6 nb_programs=1 fr_code=4 fr_code_orig=4 sample_rate=53706
ch_size=3,10,17,24,31,38,0,0,
mtd_ext_size=165 meter_size=90
rev_id=1,4,7,10,13,0,0,0,
begin_gain=5,16,27,38,49,60,0,0,
end_gain=7,20,33,46,59,72,0,0,
multi_prog_warned=0 output_channel_order=0
buffer=0048b44000000000000000000000000c0a0441807c26a55a00040280e804014703610d0260bb41887600f04800000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000
"#,
    // valid_7_W20_pc11_kp1
    r#"ret=0
buf_size=63
word_bits=20 word_bytes=3 key_present=1 input_size=0
gb_index=352 gb_size=360 gb_left=8
prog_conf=11 nb_channels=6 nb_programs=1 fr_code=1 fr_code_orig=5 sample_rate=42965
ch_size=3,10,17,24,31,38,0,0,
mtd_ext_size=165 meter_size=90
rev_id=1,4,7,10,13,0,0,0,
begin_gain=5,16,27,38,49,60,0,0,
end_gain=7,20,33,46,59,72,0,0,
multi_prog_warned=0 output_channel_order=0
buffer=0048b15000000000000000000000000c0a0441807c26a55a00040280e804014703610d0260bb41887600f04800000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000
"#,
    // valid_8_W16_pc0_kp0
    r#"ret=0
buf_size=58
word_bits=16 word_bytes=2 key_present=0 input_size=0
gb_index=432 gb_size=432 gb_left=0
prog_conf=0 nb_channels=8 nb_programs=2 fr_code=1 fr_code_orig=1 sample_rate=42965
ch_size=3,10,17,24,31,38,45,52,
mtd_ext_size=165 meter_size=90
rev_id=1,4,7,10,13,0,3,6,
begin_gain=5,16,27,38,49,60,71,82,
end_gain=7,20,33,46,59,72,85,98,
multi_prog_warned=0 output_channel_order=0
buffer=006c011000000000000000000000000c0a0441807c260b434a55a00000100a03a010051c0d84340982ed0621d803c120c238aac14862000000000000000000000000000000000000000000000000000000000000000000000000000000000000
"#,
    // valid_9_W16_pc18_kp0
    r#"ret=0
buf_size=40
word_bits=16 word_bytes=2 key_present=0 input_size=0
gb_index=282 gb_size=288 gb_left=6
prog_conf=18 nb_channels=4 nb_programs=1 fr_code=2 fr_code_orig=2 sample_rate=43008
ch_size=3,10,17,24,0,0,0,0,
mtd_ext_size=165 meter_size=90
rev_id=1,4,7,10,0,0,0,0,
begin_gain=5,16,27,38,0,0,0,0,
end_gain=7,20,33,46,0,0,0,0,
multi_prog_warned=0 output_channel_order=0
buffer=0049222000000000000000000000000c0a04418a55a00040280e804014703610d0260b80000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000
"#,
    // valid_10_W16_pc22_kp1
    r#"ret=0
buf_size=60
word_bits=16 word_bytes=2 key_present=1 input_size=0
gb_index=422 gb_size=432 gb_left=10
prog_conf=22 nb_channels=8 nb_programs=1 fr_code=3 fr_code_orig=1 sample_rate=44800
ch_size=3,10,17,24,31,38,45,52,
mtd_ext_size=165 meter_size=90
rev_id=1,4,7,10,13,0,3,6,
begin_gain=5,16,27,38,49,60,71,82,
end_gain=7,20,33,46,59,72,85,98,
multi_prog_warned=0 output_channel_order=0
buffer=006d631000000000000000000000000c0a0441807c260b434a55a00040280e804014703610d0260bb41887600f048308e2ab05218800000000000000000000000000000000000000000000000000000000000000000000000000000000000000
"#,
    // valid_11_W16_pc23_kp0
    r#"ret=0
buf_size=58
word_bits=16 word_bytes=2 key_present=0 input_size=0
gb_index=422 gb_size=432 gb_left=10
prog_conf=23 nb_channels=8 nb_programs=1 fr_code=5 fr_code_orig=5 sample_rate=53760
ch_size=3,10,17,24,31,38,45,52,
mtd_ext_size=165 meter_size=90
rev_id=1,4,7,10,13,0,3,6,
begin_gain=5,16,27,38,49,60,71,82,
end_gain=7,20,33,46,59,72,85,98,
multi_prog_warned=0 output_channel_order=0
buffer=006d755000000000000000000000000c0a0441807c260b434a55a00040280e804014703610d0260bb41887600f048308e2ab05218800000000000000000000000000000000000000000000000000000000000000000000000000000000000000
"#,
    // valid_12_W24_pc23_kp1
    r#"ret=0
buf_size=63
word_bits=24 word_bytes=3 key_present=1 input_size=0
gb_index=422 gb_size=432 gb_left=10
prog_conf=23 nb_channels=8 nb_programs=1 fr_code=1 fr_code_orig=1 sample_rate=42965
ch_size=3,10,17,24,31,38,45,52,
mtd_ext_size=165 meter_size=90
rev_id=1,4,7,10,13,0,3,6,
begin_gain=5,16,27,38,49,60,71,82,
end_gain=7,20,33,46,59,72,85,98,
multi_prog_warned=0 output_channel_order=0
buffer=0049711000000000000000000000000c0a0441807c260b434a55a00040280e804014703610d0260bb41887600f048308e2ab05218800000000000000000000000000000000000000000000000000000000000000000000000000000000000000
"#,
    // valid_13_W24_pc1_kp0
    r#"ret=0
buf_size=63
word_bits=24 word_bytes=3 key_present=0 input_size=0
gb_index=442 gb_size=456 gb_left=14
prog_conf=1 nb_channels=8 nb_programs=3 fr_code=1 fr_code_orig=1 sample_rate=42965
ch_size=3,10,17,24,31,38,45,52,
mtd_ext_size=165 meter_size=90
rev_id=1,4,7,10,13,0,3,6,
begin_gain=5,16,27,38,49,60,71,82,
end_gain=7,20,33,46,59,72,85,98,
multi_prog_warned=0 output_channel_order=0
buffer=004c111000000000000000000000000c0a0441807c260b434a55a0000000040280e804014703610d0260bb41887600f048308e2ab052188000000000000000000000000000000000000000000000000000000000000000000000000000000000
"#,
    // valid_14_W24_pc10_kp0
    r#"ret=0
buf_size=69
word_bits=24 word_bytes=3 key_present=0 input_size=0
gb_index=492 gb_size=504 gb_left=12
prog_conf=10 nb_channels=8 nb_programs=8 fr_code=1 fr_code_orig=1 sample_rate=42965
ch_size=3,10,17,24,31,38,45,52,
mtd_ext_size=165 meter_size=90
rev_id=1,4,7,10,13,0,3,6,
begin_gain=5,16,27,38,49,60,71,82,
end_gain=7,20,33,46,59,72,85,98,
multi_prog_warned=0 output_channel_order=0
buffer=0054a11000000000000000000000000c0a0441807c260b434a55a00000000000000000000100a03a010051c0d84340982ed0621d803c120c238aac14862000000000000000000000000000000000000000000000000000000000000000000000
"#,
    // valid_15_W20_pc17_kp0
    r#"ret=0
buf_size=69
word_bits=20 word_bytes=3 key_present=0 input_size=0
gb_index=402 gb_size=420 gb_left=18
prog_conf=17 nb_channels=6 nb_programs=6 fr_code=1 fr_code_orig=1 sample_rate=42965
ch_size=3,10,17,24,31,38,0,0,
mtd_ext_size=165 meter_size=90
rev_id=1,4,7,10,13,0,0,0,
begin_gain=5,16,27,38,49,60,0,0,
end_gain=7,20,33,46,59,72,0,0,
multi_prog_warned=0 output_channel_order=0
buffer=0055111000000000000000000000000c0a0441807c26a55a000000000000000100a03a010051c0d84340982ed0621d803c1200000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000
"#,
    // valid_16_W16_pc12_kp0
    r#"ret=0
buf_size=50
word_bits=16 word_bytes=2 key_present=0 input_size=0
gb_index=362 gb_size=368 gb_left=6
prog_conf=12 nb_channels=6 nb_programs=2 fr_code=1 fr_code_orig=1 sample_rate=42965
ch_size=3,10,17,24,31,38,0,0,
mtd_ext_size=165 meter_size=90
rev_id=1,4,7,10,13,0,0,0,
begin_gain=5,16,27,38,49,60,0,0,
end_gain=7,20,33,46,59,72,0,0,
multi_prog_warned=0 output_channel_order=0
buffer=005cc11000000000000000000000000c0a0441807c26a55a00000100a03a010051c0d84340982ed0621d803c12000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000
"#,
    // short_0
    r#"ret=-1094995529
buf_size=0
word_bits=0 word_bytes=0 key_present=0 input_size=0
gb_index=0 gb_size=0 gb_left=0
prog_conf=0 nb_channels=0 nb_programs=0 fr_code=0 fr_code_orig=0 sample_rate=0
ch_size=0,0,0,0,0,0,0,0,
mtd_ext_size=0 meter_size=0
rev_id=0,0,0,0,0,0,0,0,
begin_gain=0,0,0,0,0,0,0,0,
end_gain=0,0,0,0,0,0,0,0,
multi_prog_warned=0 output_channel_order=0
buffer=000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000
"#,
    // short_1
    r#"ret=-1094995529
buf_size=1
word_bits=0 word_bytes=0 key_present=0 input_size=0
gb_index=0 gb_size=0 gb_left=0
prog_conf=0 nb_channels=0 nb_programs=0 fr_code=0 fr_code_orig=0 sample_rate=0
ch_size=0,0,0,0,0,0,0,0,
mtd_ext_size=0 meter_size=0
rev_id=0,0,0,0,0,0,0,0,
begin_gain=0,0,0,0,0,0,0,0,
end_gain=0,0,0,0,0,0,0,0,
multi_prog_warned=0 output_channel_order=0
buffer=000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000
"#,
    // short_2
    r#"ret=-1094995529
buf_size=2
word_bits=0 word_bytes=0 key_present=0 input_size=0
gb_index=0 gb_size=0 gb_left=0
prog_conf=0 nb_channels=0 nb_programs=0 fr_code=0 fr_code_orig=0 sample_rate=0
ch_size=0,0,0,0,0,0,0,0,
mtd_ext_size=0 meter_size=0
rev_id=0,0,0,0,0,0,0,0,
begin_gain=0,0,0,0,0,0,0,0,
end_gain=0,0,0,0,0,0,0,0,
multi_prog_warned=0 output_channel_order=0
buffer=000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000
"#,
    // bad_sync
    r#"ret=-1094995529
buf_size=64
word_bits=0 word_bytes=0 key_present=0 input_size=0
gb_index=0 gb_size=0 gb_left=0
prog_conf=0 nb_channels=0 nb_programs=0 fr_code=0 fr_code_orig=0 sample_rate=0
ch_size=0,0,0,0,0,0,0,0,
mtd_ext_size=0 meter_size=0
rev_id=0,0,0,0,0,0,0,0,
begin_gain=0,0,0,0,0,0,0,0,
end_gain=0,0,0,0,0,0,0,0,
multi_prog_warned=0 output_channel_order=0
buffer=000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000
"#,
    // bad_sync2
    r#"ret=-1094995529
buf_size=63
word_bits=24 word_bytes=3 key_present=0 input_size=20
gb_index=14 gb_size=24 gb_left=10
prog_conf=0 nb_channels=0 nb_programs=0 fr_code=0 fr_code_orig=0 sample_rate=0
ch_size=0,0,0,0,0,0,0,0,
mtd_ext_size=0 meter_size=0
rev_id=0,0,0,0,0,0,0,0,
begin_gain=0,0,0,0,0,0,0,0,
end_gain=0,0,0,0,0,0,0,0,
multi_prog_warned=0 output_channel_order=0
buffer=000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000
"#,
    // mtd_size_zero
    r#"ret=-1094995529
buf_size=60
word_bits=24 word_bytes=3 key_present=0 input_size=19
gb_index=14 gb_size=24 gb_left=10
prog_conf=0 nb_channels=0 nb_programs=0 fr_code=0 fr_code_orig=0 sample_rate=0
ch_size=0,0,0,0,0,0,0,0,
mtd_ext_size=0 meter_size=0
rev_id=0,0,0,0,0,0,0,0,
begin_gain=0,0,0,0,0,0,0,0,
end_gain=0,0,0,0,0,0,0,0,
multi_prog_warned=0 output_channel_order=0
buffer=000001000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000
"#,
    // prog_conf_24
    r#"ret=-1094995529
buf_size=60
word_bits=24 word_bytes=3 key_present=0 input_size=19
gb_index=20 gb_size=432 gb_left=412
prog_conf=24 nb_channels=0 nb_programs=0 fr_code=0 fr_code_orig=0 sample_rate=0
ch_size=0,0,0,0,0,0,0,0,
mtd_ext_size=0 meter_size=0
rev_id=0,0,0,0,0,0,0,0,
begin_gain=0,0,0,0,0,0,0,0,
end_gain=0,0,0,0,0,0,0,0,
multi_prog_warned=0 output_channel_order=0
buffer=004981100000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000
"#,
    // fr_code_zero
    r#"ret=-1094995529
buf_size=60
word_bits=24 word_bytes=3 key_present=0 input_size=19
gb_index=28 gb_size=432 gb_left=404
prog_conf=0 nb_channels=8 nb_programs=2 fr_code=0 fr_code_orig=1 sample_rate=0
ch_size=0,0,0,0,0,0,0,0,
mtd_ext_size=0 meter_size=0
rev_id=0,0,0,0,0,0,0,0,
begin_gain=0,0,0,0,0,0,0,0,
end_gain=0,0,0,0,0,0,0,0,
multi_prog_warned=0 output_channel_order=0
buffer=004800100000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000
"#,
    // fr_code_orig_zero
    r#"ret=-1094995529
buf_size=60
word_bits=24 word_bytes=3 key_present=0 input_size=19
gb_index=28 gb_size=432 gb_left=404
prog_conf=0 nb_channels=8 nb_programs=2 fr_code=1 fr_code_orig=0 sample_rate=42965
ch_size=0,0,0,0,0,0,0,0,
mtd_ext_size=0 meter_size=0
rev_id=0,0,0,0,0,0,0,0,
begin_gain=0,0,0,0,0,0,0,0,
end_gain=0,0,0,0,0,0,0,0,
multi_prog_warned=0 output_channel_order=0
buffer=004801000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000
"#,
    // trunc_mtd1_W16
    r#"ret=-1094995529
buf_size=58
word_bits=16 word_bytes=2 key_present=0 input_size=28
gb_index=24 gb_size=16 gb_left=-8
prog_conf=0 nb_channels=8 nb_programs=2 fr_code=0 fr_code_orig=0 sample_rate=0
ch_size=0,0,0,0,0,0,0,0,
mtd_ext_size=0 meter_size=0
rev_id=0,0,0,0,0,0,0,0,
begin_gain=0,0,0,0,0,0,0,0,
end_gain=0,0,0,0,0,0,0,0,
multi_prog_warned=0 output_channel_order=0
buffer=000400000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000
"#,
    // trunc_mtd1_W20
    r#"ret=-1094995529
buf_size=72
word_bits=20 word_bytes=3 key_present=0 input_size=23
gb_index=28 gb_size=20 gb_left=-8
prog_conf=0 nb_channels=8 nb_programs=2 fr_code=0 fr_code_orig=0 sample_rate=0
ch_size=0,0,0,0,0,0,0,0,
mtd_ext_size=0 meter_size=0
rev_id=0,0,0,0,0,0,0,0,
begin_gain=0,0,0,0,0,0,0,0,
end_gain=0,0,0,0,0,0,0,0,
multi_prog_warned=0 output_channel_order=0
buffer=000400000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000
"#,
    // trunc_mtd1_W24
    r#"ret=-1094995529
buf_size=60
word_bits=24 word_bytes=3 key_present=0 input_size=19
gb_index=28 gb_size=24 gb_left=-4
prog_conf=0 nb_channels=8 nb_programs=2 fr_code=1 fr_code_orig=0 sample_rate=42965
ch_size=0,0,0,0,0,0,0,0,
mtd_ext_size=0 meter_size=0
rev_id=0,0,0,0,0,0,0,0,
begin_gain=0,0,0,0,0,0,0,0,
end_gain=0,0,0,0,0,0,0,0,
multi_prog_warned=0 output_channel_order=0
buffer=000401000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000
"#,
    // pkt_short_sync_only
    r#"ret=-1094995529
buf_size=3
word_bits=24 word_bytes=3 key_present=0 input_size=0
gb_index=0 gb_size=0 gb_left=0
prog_conf=0 nb_channels=0 nb_programs=0 fr_code=0 fr_code_orig=0 sample_rate=0
ch_size=0,0,0,0,0,0,0,0,
mtd_ext_size=0 meter_size=0
rev_id=0,0,0,0,0,0,0,0,
begin_gain=0,0,0,0,0,0,0,0,
end_gain=0,0,0,0,0,0,0,0,
multi_prog_warned=0 output_channel_order=0
buffer=000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000
"#,
    // pkt_short_key
    r#"ret=-1094995529
buf_size=6
word_bits=24 word_bytes=3 key_present=0 input_size=1
gb_index=14 gb_size=24 gb_left=10
prog_conf=0 nb_channels=0 nb_programs=0 fr_code=0 fr_code_orig=0 sample_rate=0
ch_size=0,0,0,0,0,0,0,0,
mtd_ext_size=0 meter_size=0
rev_id=0,0,0,0,0,0,0,0,
begin_gain=0,0,0,0,0,0,0,0,
end_gain=0,0,0,0,0,0,0,0,
multi_prog_warned=0 output_channel_order=0
buffer=004801000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000
"#,
    // pkt_short_meta
    r#"ret=-1094995529
buf_size=9
word_bits=24 word_bytes=3 key_present=0 input_size=2
gb_index=14 gb_size=24 gb_left=10
prog_conf=0 nb_channels=0 nb_programs=0 fr_code=0 fr_code_orig=0 sample_rate=0
ch_size=0,0,0,0,0,0,0,0,
mtd_ext_size=0 meter_size=0
rev_id=0,0,0,0,0,0,0,0,
begin_gain=0,0,0,0,0,0,0,0,
end_gain=0,0,0,0,0,0,0,0,
multi_prog_warned=0 output_channel_order=0
buffer=004801000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000
"#,
    // key_no_room
    r#"ret=-1094995529
buf_size=3
word_bits=24 word_bytes=3 key_present=1 input_size=0
gb_index=0 gb_size=0 gb_left=0
prog_conf=0 nb_channels=0 nb_programs=0 fr_code=0 fr_code_orig=0 sample_rate=0
ch_size=0,0,0,0,0,0,0,0,
mtd_ext_size=0 meter_size=0
rev_id=0,0,0,0,0,0,0,0,
begin_gain=0,0,0,0,0,0,0,0,
end_gain=0,0,0,0,0,0,0,0,
multi_prog_warned=0 output_channel_order=0
buffer=000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000
"#,
    // key_no_room_20
    r#"ret=-1094995529
buf_size=3
word_bits=20 word_bytes=3 key_present=1 input_size=0
gb_index=0 gb_size=0 gb_left=0
prog_conf=0 nb_channels=0 nb_programs=0 fr_code=0 fr_code_orig=0 sample_rate=0
ch_size=0,0,0,0,0,0,0,0,
mtd_ext_size=0 meter_size=0
rev_id=0,0,0,0,0,0,0,0,
begin_gain=0,0,0,0,0,0,0,0,
end_gain=0,0,0,0,0,0,0,0,
multi_prog_warned=0 output_channel_order=0
buffer=000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000
"#,
    // key16
    r#"ret=0
buf_size=60
word_bits=16 word_bytes=2 key_present=1 input_size=0
gb_index=432 gb_size=432 gb_left=0
prog_conf=0 nb_channels=8 nb_programs=2 fr_code=1 fr_code_orig=1 sample_rate=42965
ch_size=0,0,0,0,0,0,0,0,
mtd_ext_size=0 meter_size=0
rev_id=0,0,0,0,0,0,0,0,
begin_gain=0,0,0,0,0,0,0,0,
end_gain=0,0,0,0,0,0,0,0,
multi_prog_warned=0 output_channel_order=0
buffer=006c01100000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000
"#,
];

const CONVERT_CASES: &[ConvertCase] = &[
    ConvertCase { name: "conv_W16_n1_k0", hex: "3b032e", word_bits: 16, key: 0, nb_words: 1 },
    ConvertCase { name: "conv_W16_n1_kffff", hex: "3b032e", word_bits: 16, key: 65535, nb_words: 1 },
    ConvertCase { name: "conv_W16_n1_k11e1", hex: "3b032e", word_bits: 16, key: 4577, nb_words: 1 },
    ConvertCase { name: "conv_W16_n2_k0", hex: "32b57908", word_bits: 16, key: 0, nb_words: 2 },
    ConvertCase { name: "conv_W16_n2_kffff", hex: "32b57908", word_bits: 16, key: 65535, nb_words: 2 },
    ConvertCase { name: "conv_W16_n2_kfc6", hex: "32b57908", word_bits: 16, key: 4038, nb_words: 2 },
    ConvertCase { name: "conv_W16_n3_k0", hex: "b1f7ed4c2e5d", word_bits: 16, key: 0, nb_words: 3 },
    ConvertCase { name: "conv_W16_n3_kffff", hex: "b1f7ed4c2e5d", word_bits: 16, key: 65535, nb_words: 3 },
    ConvertCase { name: "conv_W16_n3_k3a94", hex: "b1f7ed4c2e5d", word_bits: 16, key: 14996, nb_words: 3 },
    ConvertCase { name: "conv_W16_n4_k0", hex: "f97f21ee232d178a", word_bits: 16, key: 0, nb_words: 4 },
    ConvertCase { name: "conv_W16_n4_kffff", hex: "f97f21ee232d178a", word_bits: 16, key: 65535, nb_words: 4 },
    ConvertCase { name: "conv_W16_n4_k204b", hex: "f97f21ee232d178a", word_bits: 16, key: 8267, nb_words: 4 },
    ConvertCase { name: "conv_W16_n5_k0", hex: "f6b5887f66e8092402aa49", word_bits: 16, key: 0, nb_words: 5 },
    ConvertCase { name: "conv_W16_n5_kffff", hex: "f6b5887f66e8092402aa49", word_bits: 16, key: 65535, nb_words: 5 },
    ConvertCase { name: "conv_W16_n5_kf216", hex: "f6b5887f66e8092402aa49", word_bits: 16, key: 61974, nb_words: 5 },
    ConvertCase { name: "conv_W16_n7_k0", hex: "551b27fe53266e490db138489ce814", word_bits: 16, key: 0, nb_words: 7 },
    ConvertCase { name: "conv_W16_n7_kffff", hex: "551b27fe53266e490db138489ce814", word_bits: 16, key: 65535, nb_words: 7 },
    ConvertCase { name: "conv_W16_n7_kd51e", hex: "551b27fe53266e490db138489ce814", word_bits: 16, key: 54558, nb_words: 7 },
    ConvertCase { name: "conv_W16_n8_k0", hex: "145a8b4f994fed15c5b2fdaeeff317f157", word_bits: 16, key: 0, nb_words: 8 },
    ConvertCase { name: "conv_W16_n8_kffff", hex: "145a8b4f994fed15c5b2fdaeeff317f157", word_bits: 16, key: 65535, nb_words: 8 },
    ConvertCase { name: "conv_W16_n8_ke112", hex: "145a8b4f994fed15c5b2fdaeeff317f157", word_bits: 16, key: 57618, nb_words: 8 },
    ConvertCase { name: "conv_W16_n16_k0", hex: "978c3f5fd5df3d34f8c08262b03750894fa5e42428ca6d189213702ca29ceb2183", word_bits: 16, key: 0, nb_words: 16 },
    ConvertCase { name: "conv_W16_n16_kffff", hex: "978c3f5fd5df3d34f8c08262b03750894fa5e42428ca6d189213702ca29ceb2183", word_bits: 16, key: 65535, nb_words: 16 },
    ConvertCase { name: "conv_W16_n16_k2560", hex: "978c3f5fd5df3d34f8c08262b03750894fa5e42428ca6d189213702ca29ceb2183", word_bits: 16, key: 9568, nb_words: 16 },
    ConvertCase { name: "conv_W16_n33_k0", hex: "6733cb63eb78b869d759689a1eb44efff1aa474318544a23a657001f2c4b6f14ddc8a66ac38f9bd8a34d2f858ed2cc8d3ac08c6d98cb1ab2e177fb54c29d0125f5ca98", word_bits: 16, key: 0, nb_words: 33 },
    ConvertCase { name: "conv_W16_n33_kffff", hex: "6733cb63eb78b869d759689a1eb44efff1aa474318544a23a657001f2c4b6f14ddc8a66ac38f9bd8a34d2f858ed2cc8d3ac08c6d98cb1ab2e177fb54c29d0125f5ca98", word_bits: 16, key: 65535, nb_words: 33 },
    ConvertCase { name: "conv_W16_n33_kdb9a", hex: "6733cb63eb78b869d759689a1eb44efff1aa474318544a23a657001f2c4b6f14ddc8a66ac38f9bd8a34d2f858ed2cc8d3ac08c6d98cb1ab2e177fb54c29d0125f5ca98", word_bits: 16, key: 56218, nb_words: 33 },
    ConvertCase { name: "conv_W16_n0", hex: "f55fcdf45090bdb1", word_bits: 16, key: 0, nb_words: 0 },
    ConvertCase { name: "conv_W16_too_many", hex: "6956eaf2", word_bits: 16, key: 0, nb_words: 5 },
    ConvertCase { name: "conv_W16_exact", hex: "0eef350dbbf3", word_bits: 16, key: 85, nb_words: 3 },
    ConvertCase { name: "conv_W20_n1_k0", hex: "47a9b2", word_bits: 20, key: 0, nb_words: 1 },
    ConvertCase { name: "conv_W20_n1_kfffff", hex: "47a9b2", word_bits: 20, key: 1048575, nb_words: 1 },
    ConvertCase { name: "conv_W20_n1_k944d5", hex: "47a9b2", word_bits: 20, key: 607445, nb_words: 1 },
    ConvertCase { name: "conv_W20_n2_k0", hex: "a996638e2568ad", word_bits: 20, key: 0, nb_words: 2 },
    ConvertCase { name: "conv_W20_n2_kfffff", hex: "a996638e2568ad", word_bits: 20, key: 1048575, nb_words: 2 },
    ConvertCase { name: "conv_W20_n2_kab20d", hex: "a996638e2568ad", word_bits: 20, key: 700941, nb_words: 2 },
    ConvertCase { name: "conv_W20_n3_k0", hex: "ea882b3d7d83be460eca", word_bits: 20, key: 0, nb_words: 3 },
    ConvertCase { name: "conv_W20_n3_kfffff", hex: "ea882b3d7d83be460eca", word_bits: 20, key: 1048575, nb_words: 3 },
    ConvertCase { name: "conv_W20_n3_k13200", hex: "ea882b3d7d83be460eca", word_bits: 20, key: 78336, nb_words: 3 },
    ConvertCase { name: "conv_W20_n4_k0", hex: "166a4fa0b5de239c85f870b22a09", word_bits: 20, key: 0, nb_words: 4 },
    ConvertCase { name: "conv_W20_n4_kfffff", hex: "166a4fa0b5de239c85f870b22a09", word_bits: 20, key: 1048575, nb_words: 4 },
    ConvertCase { name: "conv_W20_n4_ka984c", hex: "166a4fa0b5de239c85f870b22a09", word_bits: 20, key: 694348, nb_words: 4 },
    ConvertCase { name: "conv_W20_n5_k0", hex: "7553f4ff47224a7c54c9a742e414be23bc", word_bits: 20, key: 0, nb_words: 5 },
    ConvertCase { name: "conv_W20_n5_kfffff", hex: "7553f4ff47224a7c54c9a742e414be23bc", word_bits: 20, key: 1048575, nb_words: 5 },
    ConvertCase { name: "conv_W20_n5_kd1190", hex: "7553f4ff47224a7c54c9a742e414be23bc", word_bits: 20, key: 856464, nb_words: 5 },
    ConvertCase { name: "conv_W20_n7_k0", hex: "24a07465b1c2fc1a0fe52996daae4bf87b0fb6bed4", word_bits: 20, key: 0, nb_words: 7 },
    ConvertCase { name: "conv_W20_n7_kfffff", hex: "24a07465b1c2fc1a0fe52996daae4bf87b0fb6bed4", word_bits: 20, key: 1048575, nb_words: 7 },
    ConvertCase { name: "conv_W20_n7_k591d0", hex: "24a07465b1c2fc1a0fe52996daae4bf87b0fb6bed4", word_bits: 20, key: 365008, nb_words: 7 },
    ConvertCase { name: "conv_W20_n8_k0", hex: "096c6448438219efb9be93cbd0bc779204a0883d126fbd5e", word_bits: 20, key: 0, nb_words: 8 },
    ConvertCase { name: "conv_W20_n8_kfffff", hex: "096c6448438219efb9be93cbd0bc779204a0883d126fbd5e", word_bits: 20, key: 1048575, nb_words: 8 },
    ConvertCase { name: "conv_W20_n8_ka4fc3", hex: "096c6448438219efb9be93cbd0bc779204a0883d126fbd5e", word_bits: 20, key: 675779, nb_words: 8 },
    ConvertCase { name: "conv_W20_n16_k0", hex: "b98b5ae95601d17a62e38b59b5d1f8f6f5e3be34cd4136f0f93143837a24abc896b5cf60f2eea3e237ed2b26655aab58c1", word_bits: 20, key: 0, nb_words: 16 },
    ConvertCase { name: "conv_W20_n16_kfffff", hex: "b98b5ae95601d17a62e38b59b5d1f8f6f5e3be34cd4136f0f93143837a24abc896b5cf60f2eea3e237ed2b26655aab58c1", word_bits: 20, key: 1048575, nb_words: 16 },
    ConvertCase { name: "conv_W20_n16_k8b012", hex: "b98b5ae95601d17a62e38b59b5d1f8f6f5e3be34cd4136f0f93143837a24abc896b5cf60f2eea3e237ed2b26655aab58c1", word_bits: 20, key: 569362, nb_words: 16 },
    ConvertCase { name: "conv_W20_n33_k0", hex: "66870f50a133171c85d9a5ae9dde55c0ca049491a27f4f63e7e3d5ac89dec884fca17e925053d2501177b569dce30ccf2320247dc3f8c2799aa7e7209b0d5c494bc0db5a469a30faab4488dcf18ea15521e075e27f22884f8c4ac96f664a6cafd300b16172", word_bits: 20, key: 0, nb_words: 33 },
    ConvertCase { name: "conv_W20_n33_kfffff", hex: "66870f50a133171c85d9a5ae9dde55c0ca049491a27f4f63e7e3d5ac89dec884fca17e925053d2501177b569dce30ccf2320247dc3f8c2799aa7e7209b0d5c494bc0db5a469a30faab4488dcf18ea15521e075e27f22884f8c4ac96f664a6cafd300b16172", word_bits: 20, key: 1048575, nb_words: 33 },
    ConvertCase { name: "conv_W20_n33_k87e1", hex: "66870f50a133171c85d9a5ae9dde55c0ca049491a27f4f63e7e3d5ac89dec884fca17e925053d2501177b569dce30ccf2320247dc3f8c2799aa7e7209b0d5c494bc0db5a469a30faab4488dcf18ea15521e075e27f22884f8c4ac96f664a6cafd300b16172", word_bits: 20, key: 34785, nb_words: 33 },
    ConvertCase { name: "conv_W20_n0", hex: "09b9e17905d4d8fed7a97ff8", word_bits: 20, key: 0, nb_words: 0 },
    ConvertCase { name: "conv_W20_too_many", hex: "9cf0080a953f", word_bits: 20, key: 0, nb_words: 5 },
    ConvertCase { name: "conv_W20_exact", hex: "e77dcad66b15dcc839", word_bits: 20, key: 85, nb_words: 3 },
    ConvertCase { name: "conv_W24_n1_k0", hex: "5b5925bc", word_bits: 24, key: 0, nb_words: 1 },
    ConvertCase { name: "conv_W24_n1_kffffff", hex: "5b5925bc", word_bits: 24, key: 16777215, nb_words: 1 },
    ConvertCase { name: "conv_W24_n1_k57518d", hex: "5b5925bc", word_bits: 24, key: 5722509, nb_words: 1 },
    ConvertCase { name: "conv_W24_n2_k0", hex: "7520c21041890eb0", word_bits: 24, key: 0, nb_words: 2 },
    ConvertCase { name: "conv_W24_n2_kffffff", hex: "7520c21041890eb0", word_bits: 24, key: 16777215, nb_words: 2 },
    ConvertCase { name: "conv_W24_n2_k1eb0c2", hex: "7520c21041890eb0", word_bits: 24, key: 2011330, nb_words: 2 },
    ConvertCase { name: "conv_W24_n3_k0", hex: "0917d2f60f935d76fa1f", word_bits: 24, key: 0, nb_words: 3 },
    ConvertCase { name: "conv_W24_n3_kffffff", hex: "0917d2f60f935d76fa1f", word_bits: 24, key: 16777215, nb_words: 3 },
    ConvertCase { name: "conv_W24_n3_k96d639", hex: "0917d2f60f935d76fa1f", word_bits: 24, key: 9885241, nb_words: 3 },
    ConvertCase { name: "conv_W24_n4_k0", hex: "e4ea598652d59f0495a6695e", word_bits: 24, key: 0, nb_words: 4 },
    ConvertCase { name: "conv_W24_n4_kffffff", hex: "e4ea598652d59f0495a6695e", word_bits: 24, key: 16777215, nb_words: 4 },
    ConvertCase { name: "conv_W24_n4_k10a499", hex: "e4ea598652d59f0495a6695e", word_bits: 24, key: 1090713, nb_words: 4 },
    ConvertCase { name: "conv_W24_n5_k0", hex: "9dff09d953dead923028d6ab13d1e25dcf", word_bits: 24, key: 0, nb_words: 5 },
    ConvertCase { name: "conv_W24_n5_kffffff", hex: "9dff09d953dead923028d6ab13d1e25dcf", word_bits: 24, key: 16777215, nb_words: 5 },
    ConvertCase { name: "conv_W24_n5_k369a7d", hex: "9dff09d953dead923028d6ab13d1e25dcf", word_bits: 24, key: 3578493, nb_words: 5 },
    ConvertCase { name: "conv_W24_n7_k0", hex: "a96133ca2da24025a9f6862720e605b4126e37e45b1588", word_bits: 24, key: 0, nb_words: 7 },
    ConvertCase { name: "conv_W24_n7_kffffff", hex: "a96133ca2da24025a9f6862720e605b4126e37e45b1588", word_bits: 24, key: 16777215, nb_words: 7 },
    ConvertCase { name: "conv_W24_n7_kccd470", hex: "a96133ca2da24025a9f6862720e605b4126e37e45b1588", word_bits: 24, key: 13423728, nb_words: 7 },
    ConvertCase { name: "conv_W24_n8_k0", hex: "10acaf6c2c7c329908222b0e98b0dc09c8e92c6f28b2abb4c6", word_bits: 24, key: 0, nb_words: 8 },
    ConvertCase { name: "conv_W24_n8_kffffff", hex: "10acaf6c2c7c329908222b0e98b0dc09c8e92c6f28b2abb4c6", word_bits: 24, key: 16777215, nb_words: 8 },
    ConvertCase { name: "conv_W24_n8_kb5ca70", hex: "10acaf6c2c7c329908222b0e98b0dc09c8e92c6f28b2abb4c6", word_bits: 24, key: 11913840, nb_words: 8 },
    ConvertCase { name: "conv_W24_n16_k0", hex: "300f4244e6b740311f885110adfc2adeb809d7a1625475d857ddff47c2f3c59c8d8449b743859f7f97554fe91d85d6bc19b2", word_bits: 24, key: 0, nb_words: 16 },
    ConvertCase { name: "conv_W24_n16_kffffff", hex: "300f4244e6b740311f885110adfc2adeb809d7a1625475d857ddff47c2f3c59c8d8449b743859f7f97554fe91d85d6bc19b2", word_bits: 24, key: 16777215, nb_words: 16 },
    ConvertCase { name: "conv_W24_n16_k47dd6", hex: "300f4244e6b740311f885110adfc2adeb809d7a1625475d857ddff47c2f3c59c8d8449b743859f7f97554fe91d85d6bc19b2", word_bits: 24, key: 294358, nb_words: 16 },
    ConvertCase { name: "conv_W24_n33_k0", hex: "13659c61f3c690a1c4d48be41cab8363a130cebabada97c7d1908356e8b7665d1fc1e84379c09bbed28272a7e2a03f54805acfe6858de62e54e9fb181d9a6cc243d224604e94be955cdff01a7bf4c831511b3a314b423ff1bd350a296945a0c183d896b8e5", word_bits: 24, key: 0, nb_words: 33 },
    ConvertCase { name: "conv_W24_n33_kffffff", hex: "13659c61f3c690a1c4d48be41cab8363a130cebabada97c7d1908356e8b7665d1fc1e84379c09bbed28272a7e2a03f54805acfe6858de62e54e9fb181d9a6cc243d224604e94be955cdff01a7bf4c831511b3a314b423ff1bd350a296945a0c183d896b8e5", word_bits: 24, key: 16777215, nb_words: 33 },
    ConvertCase { name: "conv_W24_n33_k75f6eb", hex: "13659c61f3c690a1c4d48be41cab8363a130cebabada97c7d1908356e8b7665d1fc1e84379c09bbed28272a7e2a03f54805acfe6858de62e54e9fb181d9a6cc243d224604e94be955cdff01a7bf4c831511b3a314b423ff1bd350a296945a0c183d896b8e5", word_bits: 24, key: 7730923, nb_words: 33 },
    ConvertCase { name: "conv_W24_n0", hex: "20a0186899cdbffc9c83555e", word_bits: 24, key: 0, nb_words: 0 },
    ConvertCase { name: "conv_W24_too_many", hex: "a20a14afa8b8", word_bits: 24, key: 0, nb_words: 5 },
    ConvertCase { name: "conv_W24_exact", hex: "e83edf2996d536a545", word_bits: 24, key: 85, nb_words: 3 },
];

const CONVERT_EXPECTED: &[&str] = &[
    // conv_W16_n1_k0
    r#"ret=0
gb_index=0 gb_size=16 gb_left=16
buffer=3b03
"#,
    // conv_W16_n1_kffff
    r#"ret=0
gb_index=0 gb_size=16 gb_left=16
buffer=c4fc
"#,
    // conv_W16_n1_k11e1
    r#"ret=0
gb_index=0 gb_size=16 gb_left=16
buffer=2ae2
"#,
    // conv_W16_n2_k0
    r#"ret=0
gb_index=0 gb_size=32 gb_left=32
buffer=32b57908
"#,
    // conv_W16_n2_kffff
    r#"ret=0
gb_index=0 gb_size=32 gb_left=32
buffer=cd4a86f7
"#,
    // conv_W16_n2_kfc6
    r#"ret=0
gb_index=0 gb_size=32 gb_left=32
buffer=3d7376ce
"#,
    // conv_W16_n3_k0
    r#"ret=0
gb_index=0 gb_size=48 gb_left=48
buffer=b1f7ed4c2e5d
"#,
    // conv_W16_n3_kffff
    r#"ret=0
gb_index=0 gb_size=48 gb_left=48
buffer=4e0812b3d1a2
"#,
    // conv_W16_n3_k3a94
    r#"ret=0
gb_index=0 gb_size=48 gb_left=48
buffer=8b63d7d814c9
"#,
    // conv_W16_n4_k0
    r#"ret=0
gb_index=0 gb_size=64 gb_left=64
buffer=f97f21ee232d178a
"#,
    // conv_W16_n4_kffff
    r#"ret=0
gb_index=0 gb_size=64 gb_left=64
buffer=0680de11dcd2e875
"#,
    // conv_W16_n4_k204b
    r#"ret=0
gb_index=0 gb_size=64 gb_left=64
buffer=d93401a5036637c1
"#,
    // conv_W16_n5_k0
    r#"ret=0
gb_index=0 gb_size=80 gb_left=80
buffer=f6b5887f66e8092402aa
"#,
    // conv_W16_n5_kffff
    r#"ret=0
gb_index=0 gb_size=80 gb_left=80
buffer=094a77809917f6dbfd55
"#,
    // conv_W16_n5_kf216
    r#"ret=0
gb_index=0 gb_size=80 gb_left=80
buffer=04a37a6994fefb32f0bc
"#,
    // conv_W16_n7_k0
    r#"ret=0
gb_index=0 gb_size=112 gb_left=112
buffer=551b27fe53266e490db138489ce8
"#,
    // conv_W16_n7_kffff
    r#"ret=0
gb_index=0 gb_size=112 gb_left=112
buffer=aae4d801acd991b6f24ec7b76317
"#,
    // conv_W16_n7_kd51e
    r#"ret=0
gb_index=0 gb_size=112 gb_left=112
buffer=8005f2e08638bb57d8afed5649f6
"#,
    // conv_W16_n8_k0
    r#"ret=0
gb_index=0 gb_size=128 gb_left=128
buffer=145a8b4f994fed15c5b2fdaeeff317f1
"#,
    // conv_W16_n8_kffff
    r#"ret=0
gb_index=0 gb_size=128 gb_left=128
buffer=eba574b066b012ea3a4d0251100ce80e
"#,
    // conv_W16_n8_ke112
    r#"ret=0
gb_index=0 gb_size=128 gb_left=128
buffer=f5486a5d785d0c0724a01cbc0ee1f6e3
"#,
    // conv_W16_n16_k0
    r#"ret=0
gb_index=0 gb_size=256 gb_left=256
buffer=978c3f5fd5df3d34f8c08262b03750894fa5e42428ca6d189213702ca29ceb21
"#,
    // conv_W16_n16_kffff
    r#"ret=0
gb_index=0 gb_size=256 gb_left=256
buffer=6873c0a02a20c2cb073f7d9d4fc8af76b05a1bdbd73592e76dec8fd35d6314de
"#,
    // conv_W16_n16_k2560
    r#"ret=0
gb_index=0 gb_size=256 gb_left=256
buffer=b2ec1a3ff0bf1854dda0a702955775e96ac5c1440daa4878b773554c87fcce41
"#,
    // conv_W16_n33_k0
    r#"ret=0
gb_index=0 gb_size=528 gb_left=528
buffer=6733cb63eb78b869d759689a1eb44efff1aa474318544a23a657001f2c4b6f14ddc8a66ac38f9bd8a34d2f858ed2cc8d3ac08c6d98cb1ab2e177fb54c29d0125f5ca
"#,
    // conv_W16_n33_kffff
    r#"ret=0
gb_index=0 gb_size=528 gb_left=528
buffer=98cc349c1487479628a69765e14bb1000e55b8bce7abb5dc59a8ffe0d3b490eb223759953c7064275cb2d07a712d3372c53f73926734e54d1e8804ab3d62feda0a35
"#,
    // conv_W16_n33_kdb9a
    r#"ret=0
gb_index=0 gb_size=528 gb_left=528
buffer=bca910f930e263f30cc3b300c52e95652a309cd9c3ce91b97dcddb85f7d1b48e06527df01815404278d7f41f55481717e15a57f74351c1283aed20ce1907dabf2e50
"#,
    // conv_W16_n0
    r#"ret=0
gb_index=0 gb_size=0 gb_left=0
buffer=
"#,
    // conv_W16_too_many
    r#"ret=-1094995529
gb_index=0 gb_size=0 gb_left=0
buffer=00000000000000000000
"#,
    // conv_W16_exact
    r#"ret=0
gb_index=0 gb_size=48 gb_left=48
buffer=0eba3558bba6
"#,
    // conv_W20_n1_k0
    r#"ret=0
gb_index=0 gb_size=20 gb_left=20
buffer=47a9b0
"#,
    // conv_W20_n1_kfffff
    r#"ret=0
gb_index=0 gb_size=20 gb_left=20
buffer=b85640
"#,
    // conv_W20_n1_k944d5
    r#"ret=0
gb_index=0 gb_size=20 gb_left=20
buffer=d3e4e0
"#,
    // conv_W20_n2_k0
    r#"ret=0
gb_index=0 gb_size=40 gb_left=40
buffer=a99668e256
"#,
    // conv_W20_n2_kfffff
    r#"ret=0
gb_index=0 gb_size=40 gb_left=40
buffer=5669971da9
"#,
    // conv_W20_n2_kab20d
    r#"ret=0
gb_index=0 gb_size=40 gb_left=40
buffer=02b6b2505b
"#,
    // conv_W20_n3_k0
    r#"ret=0
gb_index=0 gb_size=60 gb_left=60
buffer=ea8823d7d8be4600
"#,
    // conv_W20_n3_kfffff
    r#"ret=0
gb_index=0 gb_size=60 gb_left=60
buffer=1577dc282741b9f0
"#,
    // conv_W20_n3_k13200
    r#"ret=0
gb_index=0 gb_size=60 gb_left=60
buffer=f9a822e5d8ad6600
"#,
    // conv_W20_n4_k0
    r#"ret=0
gb_index=0 gb_size=80 gb_left=80
buffer=166a4a0b5d239c8f870b
"#,
    // conv_W20_n4_kfffff
    r#"ret=0
gb_index=0 gb_size=80 gb_left=80
buffer=e995b5f4a2dc637078f4
"#,
    // conv_W20_n4_ka984c
    r#"ret=0
gb_index=0 gb_size=80 gb_left=80
buffer=bfee8093118a18451f47
"#,
    // conv_W20_n5_k0
    r#"ret=0
gb_index=0 gb_size=100 gb_left=100
buffer=7553fff4724a7c5c9a74e414b0
"#,
    // conv_W20_n5_kfffff
    r#"ret=0
gb_index=0 gb_size=100 gb_left=100
buffer=8aac000b8db583a3658b1beb40
"#,
    // conv_W20_n5_kd1190
    r#"ret=0
gb_index=0 gb_size=100 gb_left=100
buffer=a44af2e5e29b65518be4350db0
"#,
    // conv_W20_n7_k0
    r#"ret=0
gb_index=0 gb_size=140 gb_left=140
buffer=24a0765b1cfc1a0e5299daae4f87b0b6bed0
"#,
    // conv_W20_n7_kfffff
    r#"ret=0
gb_index=0 gb_size=140 gb_left=140
buffer=db5f89a4e303e5f1ad662551b0784f494120
"#,
    // conv_W20_n7_k591d0
    r#"ret=0
gb_index=0 gb_size=140 gb_left=140
buffer=7dbd73cacca5070bc34983b34a1660efa3d0
"#,
    // conv_W20_n8_k0
    r#"ret=0
gb_index=0 gb_size=160 gb_left=160
buffer=096c64843819efbbe93cd0bc79204a883d16fbd5
"#,
    // conv_W20_n8_kfffff
    r#"ret=0
gb_index=0 gb_size=160 gb_left=160
buffer=f6939b7bc7e6104416c32f4386dfb577c2e9042a
"#,
    // conv_W20_n8_ka4fc3
    r#"ret=0
gb_index=0 gb_size=160 gb_left=160
buffer=ad905ecbfbbd1381a6ff7440436f892cc12cb416
"#,
    // conv_W20_n16_k0
    r#"ret=0
gb_index=0 gb_size=320 gb_left=320
buffer=b98b5e9560d17a6e38b5b5d1ff6f5ebe34c4136ff9314837a2abc89b5cf6f2eeae237e2b2665aab5
"#,
    // conv_W20_n16_kfffff
    r#"ret=0
gb_index=0 gb_size=320 gb_left=320
buffer=4674a16a9f2e8591c74a4a2e0090a141cb3bec9006ceb7c85d543764a3090d1151dc81d4d99a554a
"#,
    // conv_W20_n16_k8b012
    r#"ret=0
gb_index=0 gb_size=320 gb_left=320
buffer=328a7625725a7b4688a73ed0d7df4c3535eca37d72306087b020c9b3ece479ef86936ca0274d1aa7
"#,
    // conv_W20_n33_k0
    r#"ret=0
gb_index=0 gb_size=660 gb_left=660
buffer=6687050a13171c8d9a5a9dde5c0ca09491a7f4f6e7e3dac89dc884fa17e95053d50117b569de30cc232027dc3fc2799a7e729b0d5494bcdb5a49a30fab448dcf18a1552e075e7f2284f8c4c96f64a6cad300b0
"#,
    // conv_W20_n33_kfffff
    r#"ret=0
gb_index=0 gb_size=660 gb_left=660
buffer=9978faf5ece8e37265a56221a3f35f6b6e580b09181c253762377b05e816afac2afee84a9621cf33dcdfd823c03d8665818d64f2ab6b4324a5b65cf054bb7230e75eaad1f8a180dd7b073b36909b59352cff40
"#,
    // conv_W20_n33_k87e1
    r#"ret=0
gb_index=0 gb_size=660 gb_left=660
buffer=6ef9158df21f629d1dbb95a04c8b419cefb77317ef9dca4f7cc0faea9008582dc586f6bd17ceb72d2b5e375bdeca078af993937344135dd3245924eea33a9d48f9a92b3e80bf775c947f25c11174212bdb7ea0
"#,
    // conv_W20_n0
    r#"ret=0
gb_index=0 gb_size=0 gb_left=0
buffer=
"#,
    // conv_W20_too_many
    r#"ret=-1094995529
gb_index=0 gb_size=0 gb_left=0
buffer=00000000000000000000000000
"#,
    // conv_W20_exact
    r#"ret=0
gb_index=0 gb_size=60 gb_left=60
buffer=e7789d66e4dccd60
"#,
    // conv_W24_n1_k0
    r#"ret=0
gb_index=0 gb_size=24 gb_left=24
buffer=5b5925
"#,
    // conv_W24_n1_kffffff
    r#"ret=0
gb_index=0 gb_size=24 gb_left=24
buffer=a4a6da
"#,
    // conv_W24_n1_k57518d
    r#"ret=0
gb_index=0 gb_size=24 gb_left=24
buffer=0c08a8
"#,
    // conv_W24_n2_k0
    r#"ret=0
gb_index=0 gb_size=48 gb_left=48
buffer=7520c2104189
"#,
    // conv_W24_n2_kffffff
    r#"ret=0
gb_index=0 gb_size=48 gb_left=48
buffer=8adf3defbe76
"#,
    // conv_W24_n2_k1eb0c2
    r#"ret=0
gb_index=0 gb_size=48 gb_left=48
buffer=6b90000ef14b
"#,
    // conv_W24_n3_k0
    r#"ret=0
gb_index=0 gb_size=72 gb_left=72
buffer=0917d2f60f935d76fa
"#,
    // conv_W24_n3_kffffff
    r#"ret=0
gb_index=0 gb_size=72 gb_left=72
buffer=f6e82d09f06ca28905
"#,
    // conv_W24_n3_k96d639
    r#"ret=0
gb_index=0 gb_size=72 gb_left=72
buffer=9fc1eb60d9aacba0c3
"#,
    // conv_W24_n4_k0
    r#"ret=0
gb_index=0 gb_size=96 gb_left=96
buffer=e4ea598652d59f0495a6695e
"#,
    // conv_W24_n4_kffffff
    r#"ret=0
gb_index=0 gb_size=96 gb_left=96
buffer=1b15a679ad2a60fb6a5996a1
"#,
    // conv_W24_n4_k10a499
    r#"ret=0
gb_index=0 gb_size=96 gb_left=96
buffer=f44ec096f64c8fa00cb6cdc7
"#,
    // conv_W24_n5_k0
    r#"ret=0
gb_index=0 gb_size=120 gb_left=120
buffer=9dff09d953dead923028d6ab13d1e2
"#,
    // conv_W24_n5_kffffff
    r#"ret=0
gb_index=0 gb_size=120 gb_left=120
buffer=6200f626ac21526dcfd72954ec2e1d
"#,
    // conv_W24_n5_k369a7d
    r#"ret=0
gb_index=0 gb_size=120 gb_left=120
buffer=ab6574efc9a39b084d1e4cd6254b9f
"#,
    // conv_W24_n7_k0
    r#"ret=0
gb_index=0 gb_size=168 gb_left=168
buffer=a96133ca2da24025a9f6862720e605b4126e37e45b
"#,
    // conv_W24_n7_kffffff
    r#"ret=0
gb_index=0 gb_size=168 gb_left=168
buffer=569ecc35d25dbfda560979d8df19fa4bed91c81ba4
"#,
    // conv_W24_n7_kccd470
    r#"ret=0
gb_index=0 gb_size=168 gb_left=168
buffer=65b54306f9d28cf1d93a5257ec327578c61efb302b
"#,
    // conv_W24_n8_k0
    r#"ret=0
gb_index=0 gb_size=192 gb_left=192
buffer=10acaf6c2c7c329908222b0e98b0dc09c8e92c6f28b2abb4
"#,
    // conv_W24_n8_kffffff
    r#"ret=0
gb_index=0 gb_size=192 gb_left=192
buffer=ef535093d383cd66f7ddd4f1674f23f63716d390d74d544b
"#,
    // conv_W24_n8_kb5ca70
    r#"ret=0
gb_index=0 gb_size=192 gb_left=192
buffer=a566dfd9e60c87537897e17e2d7aacbc029999a5580761c4
"#,
    // conv_W24_n16_k0
    r#"ret=0
gb_index=0 gb_size=384 gb_left=384
buffer=300f4244e6b740311f885110adfc2adeb809d7a1625475d857ddff47c2f3c59c8d8449b743859f7f97554fe91d85d6bc
"#,
    // conv_W24_n16_kffffff
    r#"ret=0
gb_index=0 gb_size=384 gb_left=384
buffer=cff0bdbb1948bfcee077aeef5203d52147f6285e9dab8a27a82200b83d0c3a63727bb648bc7a608068aab016e27a2943
"#,
    // conv_W24_n16_k47dd6
    r#"ret=0
gb_index=0 gb_size=384 gb_left=384
buffer=347294409b61444cc98c2cc6a981fcdac5dfd3dcb450080e53a02943bf25c1e15b80346147f8497bea834b94cb81ab6a
"#,
    // conv_W24_n33_k0
    r#"ret=0
gb_index=0 gb_size=792 gb_left=792
buffer=13659c61f3c690a1c4d48be41cab8363a130cebabada97c7d1908356e8b7665d1fc1e84379c09bbed28272a7e2a03f54805acfe6858de62e54e9fb181d9a6cc243d224604e94be955cdff01a7bf4c831511b3a314b423ff1bd350a296945a0c183d896
"#,
    // conv_W24_n33_kffffff
    r#"ret=0
gb_index=0 gb_size=792 gb_left=792
buffer=ec9a639e0c396f5e3b2b741be3547c9c5ecf3145452568382e6f7ca9174899a2e03e17bc863f64412d7d8d581d5fc0ab7fa530197a7219d1ab1604e7e265933dbc2ddb9fb16b416aa3200fe5840b37ceaee4c5ceb4bdc00e42caf5d696ba5f3e7c2769
"#,
    // conv_W24_n33_k75f6eb
    r#"ret=0
gb_index=0 gb_size=792 gb_left=792
buffer=66937714052de5572fa17d0f695d681657dbbb4c51af612ca46668231e5c13abf4b41ea80c3670cb2469075109d5c9bff5ac2493736693d8bf9c0df3686c87b7b5395196a5e1487e29291b6f8d1fbdc7ba6eccda3eb4d4844bde7fdf8230562af62e7d
"#,
    // conv_W24_n0
    r#"ret=0
gb_index=0 gb_size=0 gb_left=0
buffer=
"#,
    // conv_W24_too_many
    r#"ret=-1094995529
gb_index=0 gb_size=0 gb_left=0
buffer=000000000000000000000000000000
"#,
    // conv_W24_exact
    r#"ret=0
gb_index=0 gb_size=72 gb_left=72
buffer=e83e8a29968036a510
"#,
];

#[test]
fn parse_header_matches_c_oracle() {
    assert_eq!(PARSE_CASES.len(), PARSE_EXPECTED.len());
    for (case, expected) in PARSE_CASES.iter().zip(PARSE_EXPECTED) {
        let bytes = hex_bytes(case.hex);
        let mut s = DBEContext::new();
        let ret = ff_dolby_e_parse_header(&mut s, &bytes, bytes.len() as i32);
        let got = fmt_parse(&s, ret, bytes.len() as i32);
        assert_eq!(got, *expected, "parse case {}", case.name);
    }
}

#[test]
fn convert_input_matches_c_oracle() {
    assert_eq!(CONVERT_CASES.len(), CONVERT_EXPECTED.len());
    for (case, expected) in CONVERT_CASES.iter().zip(CONVERT_EXPECTED) {
        let bytes = hex_bytes(case.hex);
        let mut s = DBEContext::new();
        s.word_bits = case.word_bits;
        s.word_bytes = ((case.word_bits + 7) >> 3) as i32;
        s.input = &bytes;
        s.input_size = (bytes.len() as i32) / s.word_bytes;
        let ret = ff_dolby_e_convert_input(&mut s, case.nb_words, case.key);
        let got = fmt_convert(&s, ret, case.nb_words, case.word_bits);
        assert_eq!(got, *expected, "convert case {}", case.name);
    }
}


#[test]
fn constants_and_tables() {
    assert_eq!(FRAME_SAMPLES, 1792);
    assert_eq!(MAX_PROG_CONF, 23);
    assert_eq!(MAX_PROGRAMS, 8);
    assert_eq!(MAX_CHANNELS, 8);
    // AVERROR_INVALIDDATA = -MKTAG('I','N','D','A')
    assert_eq!(AVERROR_INVALIDDATA, -0x4144_4E49_i32);
    let h = DolbyEHeaderInfo::default();
    assert_eq!(h.prog_conf, 0);
    assert_eq!(h.ch_size.len(), 8);
}

#[test]
fn parse_rejects_invalid_word_bits_in_convert() {
    // C: av_unreachable() for word_bits != 16/20/24 (UB); safe port errors.
    let data = [0u8; 64];
    for wb in [0i32, 8, 12, 32, -1] {
        let mut s = DBEContext::new();
        s.word_bits = wb;
        s.word_bytes = ((wb + 7) >> 3) as i32;
        s.input = &data;
        s.input_size = 8;
        let ret = ff_dolby_e_convert_input(&mut s, 1, 0);
        assert_eq!(ret, AVERROR_INVALIDDATA, "word_bits={wb}");
    }
}

#[test]
fn parse_header_short_buffer() {
    let mut s = DBEContext::new();
    let buf = [0u8; 3];
    for n in 0..3 {
        let ret = ff_dolby_e_parse_header(&mut s, &buf[..n], n as i32);
        assert_eq!(ret, AVERROR_INVALIDDATA);
    }
}

#[test]
fn gb_checked_semantics() {
    use rustmpeg_codecs_video::dolby_e_parse::DbGb;
    // 20 bits of 1s followed by zeros (so overreads past bit 20 are 0).
    let buf = [0xFFu8, 0xFF, 0xF0, 0x00, 0x00, 0x00, 0x00, 0x00];
    // init_get_bits with an exact (non-byte-multiple) bit count.
    let (mut gb, ret) = DbGb::init_get_bits(&buf, 20);
    assert_eq!(ret, 0);
    assert_eq!(gb.size_in_bits, 20);
    assert_eq!(gb.size_in_bits_plus8, 28);
    assert_eq!(gb.get_bits_left(), 20);
    assert_eq!(gb.get_bits(&buf, 20), 0xFFFFF);
    assert_eq!(gb.get_bits_left(), 0);
    // Overread: index clamps at size_in_bits_plus8, value zero-fills.
    assert_eq!(gb.get_bits(&buf, 4), 0);
    assert_eq!(gb.get_bits_left(), -4);
    assert_eq!(gb.index, 24);
    // skip_bits clamps at size_in_bits_plus8.
    let (mut gb, _) = DbGb::init_get_bits(&buf, 20);
    gb.skip_bits(100);
    assert_eq!(gb.index, 28);
    // get_bits1 only advances while index < size_in_bits_plus8.
    let (mut gb, _) = DbGb::init_get_bits(&buf, 0);
    assert_eq!(gb.get_bits1(&buf), 1);
    assert_eq!(gb.index, 1); // 0 < 8 -> advances
    let (mut gb, _) = DbGb::init_get_bits(&buf, 0);
    gb.skip_bits(8);
    assert_eq!(gb.index, 8);
    assert_eq!(gb.get_bits1(&buf), 1);
    assert_eq!(gb.index, 8); // 8 < 8 false -> no advance
    // init_get_bits rejects negative / huge sizes.
    let (gb, ret) = DbGb::init_get_bits(&buf, -1);
    assert_eq!(ret, AVERROR_INVALIDDATA);
    assert_eq!(gb.size_in_bits, 0);
    let (gb, ret) = DbGb::init_get_bits(&buf, i32::MAX);
    assert_eq!(ret, AVERROR_INVALIDDATA);
    assert_eq!(gb.size_in_bits, 0);
}

#[test]
fn gb_20bit_convert_roundtrip() {
    // 20-bit words: put_bits(20) must reproduce the C 64-bit accumulator.
    let data: Vec<u8> = (0..60u8).map(|i| i.wrapping_mul(37) ^ 0x5A).collect();
    let mut s = DBEContext::new();
    s.word_bits = 20;
    s.word_bytes = 3;
    s.input = &data;
    s.input_size = data.len() as i32 / 3;
    let ret = ff_dolby_e_convert_input(&mut s, 10, 0xABCDE);
    assert_eq!(ret, 0);
    assert_eq!(s.gb.size_in_bits, 200);
    // The first 20-bit word is data[0..3] >> 4 ^ key.
    let w0 = (((data[0] as u32) << 16 | (data[1] as u32) << 8 | data[2] as u32) >> 4)
        ^ 0xABCDE;
    assert_eq!(s.get_bits(20), w0 & 0xFFFFF);
}

/// Locate a real tool on PATH (skip any binary whose -version mentions
/// "rustmpeg").  Returns None when no oracle is installed.
fn find_tool(name: &str) -> Option<PathBuf> {
    let path = std::env::var_os("PATH")?;
    for dir in std::env::split_paths(&path) {
        for exe in [format!("{name}.exe"), name.to_string()] {
            let p = dir.join(exe);
            if !p.is_file() {
                continue;
            }
            if let Ok(out) = Command::new(&p).arg("-version").output() {
                let s = String::from_utf8_lossy(&out.stdout);
                let s2 = String::from_utf8_lossy(&out.stderr);
                if !s.contains("rustmpeg") && !s2.contains("rustmpeg") {
                    return Some(p);
                }
            }
        }
    }
    None
}

/// Wrap a big-endian Dolby E frame into one SMPTE 337M packet (24-bit
/// marker).  The demuxer byte-swaps the payload, so the stored bytes are
/// the little-endian word order; it swaps them back before parsing.
fn build_s337m_packet(frame: &[u8]) -> Vec<u8> {
    let mut pkt = Vec::new();
    // 24-bit marker 0x72F8961F4EA5.  s337m.c accumulates it with
    // `state = (state << 8) | byte`, so the file stores the big-endian
    // byte order of the constant.
    pkt.extend_from_slice(&[0x72, 0xF8, 0x96, 0x1F, 0x4E, 0xA5]);
    // data_type (3 bytes LE): (data_type >> 8) & 0x1F == 0x1C (Dolby E).
    let data_type: u32 = 0x1C00;
    // data_size (3 bytes LE): data_size / 24 == 3648 -> offset 1920.
    let data_size: u32 = 3648 * 24;
    pkt.extend_from_slice(&data_type.to_le_bytes()[..3]);
    pkt.extend_from_slice(&data_size.to_le_bytes()[..3]);
    // bswap_buf24: swap each 3-byte group.
    let mut payload = Vec::new();
    for chunk in frame.chunks_exact(3) {
        payload.push(chunk[2]);
        payload.push(chunk[1]);
        payload.push(chunk[0]);
    }
    // The demuxer reads (1920 - 4) * 3 * 2 = 11496 bytes.
    payload.resize(11496, 0);
    pkt.extend_from_slice(&payload);
    pkt
}

/// Live oracle: feed a synthetic SMPTE 337M file (Dolby E payload) to the
/// system ffmpeg 9.1 `s337m` demuxer.  The demuxer sets
/// AVSTREAM_PARSE_HEADERS, so the real `dolby_e` parser (and therefore
/// ff_dolby_e_parse_header) runs; ffprobe then reports the parsed
/// sample_rate / channel count.  Skipped when no ffmpeg is on PATH.
#[test]
fn ffmpeg_live_oracle_s337m() {
    let (Some(ff), Some(probe)) = (find_tool("ffmpeg"), find_tool("ffprobe")) else {
        eprintln!("ffmpeg/ffprobe not on PATH; skipping live oracle");
        return;
    };
    let ver = Command::new(&ff).arg("-version").output().unwrap();
    eprintln!(
        "oracle: {}",
        String::from_utf8_lossy(&ver.stdout).lines().next().unwrap_or("")
    );

    let frame = hex_bytes(S337M_FRAME_HEX);
    let pkt = build_s337m_packet(&frame);
    let tmp = std::env::temp_dir().join(format!("rustmpeg_dolby_e_oracle_{}", std::process::id()));
    std::fs::create_dir_all(&tmp).unwrap();
    let inp = tmp.join("dolby_e.s337m");
    std::fs::write(&inp, &pkt).unwrap();

    let st = Command::new(&probe)
        .args(["-v", "error", "-show_streams", "-of", "json", "-f", "s337m", "-i"])
        .arg(&inp)
        .output()
        .expect("run ffprobe");
    let stdout = String::from_utf8_lossy(&st.stdout);
    let stderr = String::from_utf8_lossy(&st.stderr);
    eprintln!("ffprobe stderr: {stderr}");
    let _ = std::fs::remove_dir_all(&tmp);
    assert!(
        stdout.contains("\"sample_rate\": \"42965\"") || stdout.contains("\"sample_rate\":42965"),
        "parsed sample_rate not 42965: {stdout}"
    );
    assert!(
        stdout.contains("\"channels\": 8"),
        "parsed channels not 8: {stdout}"
    );
}


const S337M_FRAME_HEX: &str = "07888e004801100000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000";
