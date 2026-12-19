//! Batch 25 oracle tests.
//!
//! Fixtures live under `tests/<codec>/`; no ffmpeg binary is needed at test
//! time.
//!
//! * `elsdec.c` - the JPEG XS entropy decoder. `tests/elsdec/cases.bin` was
//!   produced by compiling the upstream C file with gcc (only the two
//!   out-of-bounds loop guards the safe port also has were added) and driving
//!   it over 80 pseudo-random bitstreams (random / all-zero / all-0xFF /
//!   incrementing bytes, 1..512 bytes) with random sequences of
//!   `ff_els_decode_bit` / `ff_els_decode_unsigned` calls. Every return value,
//!   decoder state field, rung byte, prefix-rung array, allocation counters
//!   and a hash of the remainder rung tree must match the C decoder exactly.
//! * `aom_film_grain.c` - the AV1 film grain synthesizer. Each
//!   `tests/aom_film_grain/<case>.ivf` was encoded by ffmpeg 9.1 / libaom with
//!   `film-grain-test=N`; `<case>_clean.raw` is the frame decoded with
//!   `-export_side_data film_grain` (no synthesis), `<case>_grained.raw` the
//!   normal ffmpeg 9.1 output (libdav1d, the AV1 decoder of this build - the
//!   `av1` native decoder fails pixel-format negotiation here) and
//!   `<case>.params` the exact `AVFilmGrainParams` ffprobe reports. Applying
//!   the port to the clean frame must reproduce the ffmpeg output
//!   PIXEL-EXACTLY (7 cases: 4:2:0/4:2:2/4:4:4/gray 8-bit and 4:2:0 10-bit,
//!   overlap on/off, different AR lags). The upstream `aom_film_grain.c`
//!   compiled with gcc reproduces the same frames for the 6 non-gray cases
//!   (checked while generating the fixtures); the monochrome case has no C
//!   reference because the C code copies NULL chroma planes. `c1_luts.bin`
//!   additionally pins the generated luma grain LUT and scaling table to the
//!   C reference.
//! * `h274.c` - H.274 film grain synthesis. `tests/h274/grain.hevc` is a
//!   64x48 yuv420p x265 stream with a hand-written film grain
//!   characteristics SEI (model 0, one interval per component, values
//!   y=64/5/5, u=48/3/3, v=40/4/2); `clean.yuv` is ffmpeg 9.1 decoded with
//!   `-export_side_data film_grain` and `grained.yuv` without it (2 frames,
//!   seeds 0 and 1). Applying the port to each clean frame must reproduce the
//!   ffmpeg output PIXEL-EXACTLY.
//!
//! All three modules are also fed truncated/garbage input to prove they never
//! panic.

use rustmpeg_codecs_image::aom_film_grain::ff_aom_apply_film_grain;
use rustmpeg_codecs_image::elsdec::{
    ff_els_decode_bit, ff_els_decode_unsigned, ElsDecCtx, ElsUnsignedRung, ELS_EXPGOLOMB_LEN,
};
use rustmpeg_codecs_image::h274::{
    ff_h274_apply_film_grain, ff_h274_hash_init, ff_h274_hash_verify, H274HashContext,
    H274SEIPictureHash, HASH_CHECKSUM, HASH_CRC, HASH_MD5SUM,
};
use rustmpeg_util::film_grain_params::{
    film_grain_type, AVFilmGrainAOMParams, AVFilmGrainCodecParams, AVFilmGrainH274Params,
    AVFilmGrainParams,
};
use rustmpeg_util::pixfmt::AV_PIX_FMT_YUV420P;
use rustmpeg_util::{av_pix_fmt_desc_get, AVBuffer, AVFrame};

const DIR: &str = env!("CARGO_MANIFEST_DIR");

/// Deterministic pseudo-random bytes.
fn lcg_bytes(seed: u64, len: usize) -> Vec<u8> {
    let mut s = seed;
    (0..len)
        .map(|_| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (s >> 33) as u8
        })
        .collect()
}

// ---------------------------------------------------------------------------
// ELS decoder (libavcodec/elsdec.c)
// ---------------------------------------------------------------------------

struct Rd<'a> {
    b: &'a [u8],
    p: usize,
}

impl<'a> Rd<'a> {
    fn new(b: &'a [u8]) -> Self {
        Self { b, p: 0 }
    }
    fn u8(&mut self) -> u8 {
        let v = self.b.get(self.p).copied().unwrap_or(0);
        self.p += 1;
        v
    }
    fn i32(&mut self) -> i32 {
        self.u32() as i32
    }
    fn u16(&mut self) -> u16 {
        let mut v = 0u16;
        for i in 0..2 {
            v |= (self.u8() as u16) << (8 * i);
        }
        v
    }
    fn u32(&mut self) -> u32 {
        let mut v = 0u32;
        for i in 0..4 {
            v |= (self.u8() as u32) << (8 * i);
        }
        v
    }
    fn bytes(&mut self, n: usize) -> Vec<u8> {
        let s = self.b.get(self.p..self.p + n).unwrap_or(&[]).to_vec();
        self.p += n;
        s
    }
}

fn fnv_tree(nodes: &[rustmpeg_codecs_image::elsdec::ElsRungNode], count: usize) -> u32 {
    let mut hash = 2166136261u32;
    for n in nodes.iter().take(count) {
        hash = (hash ^ n.rung as u32).wrapping_mul(16777619);
        hash = (hash ^ n.next_index as u32).wrapping_mul(16777619);
    }
    hash
}

#[test]
fn elsdec_matches_c_reference() {
    let raw = std::fs::read(format!("{DIR}/tests/elsdec/cases.bin")).expect("cases.bin");
    assert_eq!(&raw[..4], b"ELS1");
    let mut rd = Rd::new(&raw[4..]);
    let ncases = rd.u32();
    assert_eq!(ncases, 80);

    for case in 0..ncases {
        let len = rd.u32() as usize;
        let data = rd.bytes(len);
        let nops = rd.u32() as usize;

        let mut ctx = ElsDecCtx::init(&data);
        let mut ur = ElsUnsignedRung::new();
        let mut rung0 = 0u8;

        for op in 0..nops {
            let kind = rd.u8();
            let exp_ret = rd.i32();
            let exp_x = rd.u32();
            let exp_j = rd.i32();
            let exp_t = rd.i32();
            let exp_diff = rd.i32();
            let exp_err = rd.i32();
            let exp_pos = rd.u32() as usize;
            let exp_rung = rd.u8();
            let exp_prefix = rd.bytes(ELS_EXPGOLOMB_LEN + 1);
            let exp_avail = rd.u16();
            let exp_size = rd.u32();
            let exp_hash = rd.u32();

            let ret = if kind == 0 {
                ff_els_decode_bit(&mut ctx, &mut rung0)
            } else {
                ff_els_decode_unsigned(&mut ctx, &mut ur) as i32
            };

            let tag = format!("case {case} op {op}");
            assert_eq!(ret, exp_ret, "{tag}: return value");
            assert_eq!(ctx.x, exp_x, "{tag}: x");
            assert_eq!(ctx.j, exp_j, "{tag}: j");
            assert_eq!(ctx.t, exp_t, "{tag}: t");
            assert_eq!(ctx.diff, exp_diff, "{tag}: diff");
            assert_eq!(ctx.err, exp_err, "{tag}: err");
            assert_eq!(ctx.pos, exp_pos, "{tag}: input position");
            assert_eq!(rung0, exp_rung, "{tag}: rung byte");
            assert_eq!(&ur.prefix_rung[..], &exp_prefix[..], "{tag}: prefix rungs");
            assert_eq!(ur.avail_index, exp_avail, "{tag}: avail_index");
            assert_eq!(ur.rung_list_size as u32, exp_size, "{tag}: rung list size");
            assert_eq!(
                fnv_tree(&ur.rem_rung_list, exp_size as usize / 4),
                exp_hash,
                "{tag}: remainder tree"
            );
        }
    }
}

/// Arbitrary prefixes and random bytes never panic.
#[test]
fn elsdec_never_panics() {
    for seed in 0..40u64 {
        let data = lcg_bytes(seed, (seed as usize * 17) % 300);
        for cut in [0, 1, 2, 3, data.len() / 2, data.len()] {
            let cut = cut.min(data.len());
            let mut ctx = ElsDecCtx::init(&data[..cut]);
            let mut ur = ElsUnsignedRung::new();
            let mut rung = 0u8;
            for _ in 0..100 {
                let _ = ff_els_decode_bit(&mut ctx, &mut rung);
                let _ = ff_els_decode_unsigned(&mut ctx, &mut ur);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// AV1 film grain (libavcodec/aom_film_grain.c)
// ---------------------------------------------------------------------------

/// Build an `AVFrame` from tight-packed rawvideo bytes.
fn frame_from_raw(pix: i32, w: usize, h: usize, raw: &[u8]) -> AVFrame {
    let desc = av_pix_fmt_desc_get(pix).expect("pix desc");
    let mut f = AVFrame::new();
    f.format = pix;
    f.width = w as i32;
    f.height = h as i32;
    let mut off = 0usize;
    let bytes = if desc.comp[0].depth > 8 { 2 } else { 1 };
    for p in 0..8usize {
        if !desc
            .comp
            .iter()
            .take(desc.nb_components as usize)
            .any(|c| c.plane as usize == p)
        {
            continue;
        }
        let shift_w = if p == 1 || p == 2 {
            desc.log2_chroma_w as usize
        } else {
            0
        };
        let shift_h = if p == 1 || p == 2 {
            desc.log2_chroma_h as usize
        } else {
            0
        };
        let stride = (w >> shift_w) * bytes;
        let n = stride * ((h + shift_h) >> shift_h);
        f.linesize[p] = stride as i32;
        let src = raw.get(off..off + n).unwrap_or(&[]);
        let mut buf = vec![0u8; n];
        buf[..src.len()].copy_from_slice(src);
        f.buf[p] = Some(AVBuffer::from_bytes(&buf));
        off += n;
    }
    f
}

/// Allocate an empty frame with tight-packed planes.
fn blank_frame(pix: i32, w: usize, h: usize) -> AVFrame {
    let desc = av_pix_fmt_desc_get(pix).expect("pix desc");
    let mut f = AVFrame::new();
    f.format = pix;
    f.width = w as i32;
    f.height = h as i32;
    let bytes = if desc.comp[0].depth > 8 { 2 } else { 1 };
    for p in 0..8usize {
        if !desc
            .comp
            .iter()
            .take(desc.nb_components as usize)
            .any(|c| c.plane as usize == p)
        {
            continue;
        }
        let shift_w = if p == 1 || p == 2 {
            desc.log2_chroma_w as usize
        } else {
            0
        };
        let shift_h = if p == 1 || p == 2 {
            desc.log2_chroma_h as usize
        } else {
            0
        };
        let stride = (w >> shift_w) * bytes;
        let n = stride * ((h + shift_h) >> shift_h);
        f.linesize[p] = stride as i32;
        f.buf[p] = Some(AVBuffer::from_bytes(&vec![0u8; n]));
    }
    f
}

/// Flatten a frame to the tight-packed rawvideo layout ffmpeg writes.
fn frame_to_raw(frame: &AVFrame) -> Vec<u8> {
    let desc = av_pix_fmt_desc_get(frame.format).expect("pix desc");
    let mut out = Vec::new();
    let bytes = if desc.comp[0].depth > 8 { 2 } else { 1 };
    for p in 0..8usize {
        if !desc
            .comp
            .iter()
            .take(desc.nb_components as usize)
            .any(|c| c.plane as usize == p)
        {
            continue;
        }
        let shift_w = if p == 1 || p == 2 {
            desc.log2_chroma_w as usize
        } else {
            0
        };
        let shift_h = if p == 1 || p == 2 {
            desc.log2_chroma_h as usize
        } else {
            0
        };
        let row = (frame.width as usize >> shift_w) * bytes;
        let rows = (frame.height as usize + shift_h) >> shift_h;
        let stride = frame.linesize[p] as usize;
        let plane = frame.plane(p);
        for y in 0..rows {
            let off = y * stride;
            let end = (off + row).min(plane.len());
            let start = off.min(plane.len());
            out.extend_from_slice(&plane[start..end]);
            out.resize(out.len() + (off + row).saturating_sub(plane.len()), 0);
        }
    }
    out
}

fn parse_i32_list(s: &str) -> Vec<i32> {
    s.split_whitespace()
        .filter_map(|t| t.parse::<i32>().ok())
        .collect()
}

/// Parse `<case>.params` into `AVFilmGrainParams`.
fn load_aom_params(path: &str) -> (AVFilmGrainParams, String) {
    let txt = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("read {path}: {e}"));
    let mut aom = AVFilmGrainAOMParams::default();
    let mut p = AVFilmGrainParams::default();
    p.type_ = film_grain_type::AV1;
    let mut pix = String::new();

    for line in txt.lines() {
        let mut it = line.split_whitespace();
        let Some(key) = it.next() else { continue };
        let rest: Vec<&str> = it.collect();
        let v = |i: usize| -> i32 { rest.get(i).and_then(|s| s.parse().ok()).unwrap_or(0) };
        match key {
            "pix" => pix = rest.first().unwrap_or(&"").to_string(),
            "width" => p.width = v(0),
            "height" => p.height = v(0),
            "seed" => p.seed = rest[0].parse().unwrap(),
            "subsampling_x" => p.subsampling_x = v(0),
            "subsampling_y" => p.subsampling_y = v(0),
            "chroma_scaling_from_luma" => aom.chroma_scaling_from_luma = v(0),
            "scaling_shift" => aom.scaling_shift = v(0),
            "ar_coeff_lag" => aom.ar_coeff_lag = v(0),
            "ar_coeff_shift" => aom.ar_coeff_shift = v(0),
            "grain_scale_shift" => aom.grain_scale_shift = v(0),
            "overlap_flag" => aom.overlap_flag = v(0),
            "limit_output_range" => aom.limit_output_range = v(0),
            "color_range" => p.color_range = v(0),
            "color_primaries" => p.color_primaries = v(0),
            "color_trc" => p.color_trc = v(0),
            "color_space" => p.color_space = v(0),
            "num_y_points" => aom.num_y_points = v(0),
            "y_point" => {
                let i = v(0) as usize;
                aom.y_points[i][0] = v(1) as u8;
                aom.y_points[i][1] = v(2) as u8;
            }
            "ar_y" => {
                let vals = parse_i32_list(&rest.join(" "));
                for (i, x) in vals.iter().enumerate().take(24) {
                    aom.ar_coeffs_y[i] = *x as i8;
                }
            }
            "num_uv_points0" => aom.num_uv_points[0] = v(0),
            "num_uv_points1" => aom.num_uv_points[1] = v(0),
            "uv_point0" | "uv_point1" => {
                let uv = if key.ends_with('0') { 0 } else { 1 };
                let i = v(0) as usize;
                aom.uv_points[uv][i][0] = v(1) as u8;
                aom.uv_points[uv][i][1] = v(2) as u8;
            }
            "ar_uv0" | "ar_uv1" => {
                let uv = if key.ends_with('0') { 0 } else { 1 };
                let vals = parse_i32_list(&rest.join(" "));
                for (i, x) in vals.iter().enumerate().take(25) {
                    aom.ar_coeffs_uv[uv][i] = *x as i8;
                }
            }
            "uv_mult0" | "uv_mult1" => {
                let uv = if key.ends_with('0') { 0 } else { 1 };
                aom.uv_mult[uv] = v(0);
            }
            "uv_mult_luma0" | "uv_mult_luma1" => {
                let uv = if key.ends_with('0') { 0 } else { 1 };
                aom.uv_mult_luma[uv] = v(0);
            }
            "uv_offset0" | "uv_offset1" => {
                let uv = if key.ends_with('0') { 0 } else { 1 };
                aom.uv_offset[uv] = v(0);
            }
            _ => {}
        }
    }
    p.codec = AVFilmGrainCodecParams::Aom(aom);
    (p, pix)
}

fn aom_case(name: &str) {
    let base = format!("{DIR}/tests/aom_film_grain/{name}");
    let (params, pix_name) = load_aom_params(&format!("{base}.params"));
    let pix = rustmpeg_util::av_pix_fmt_from_name(&pix_name).expect("pix fmt");
    let clean = std::fs::read(format!("{base}_clean.raw")).unwrap();
    let grained = std::fs::read(format!("{base}_grained.raw")).unwrap();

    let in_ = frame_from_raw(pix, params.width as usize, params.height as usize, &clean);
    let mut out = blank_frame(pix, params.width as usize, params.height as usize);
    // The decoder's output frame carries the same colour space as the input.
    out.colorspace = in_.colorspace;

    let ret = ff_aom_apply_film_grain(&mut out, &in_, &params);
    assert_eq!(ret, 0, "{name}: apply");
    let got = frame_to_raw(&out);
    assert_eq!(got.len(), grained.len(), "{name}: raw size");
    if got != grained {
        let mut msg = String::new();
        let mut shown = 0;
        for (i, (a, b)) in got.iter().zip(grained.iter()).enumerate() {
            if a != b && shown < 24 {
                msg.push_str(&format!("@{i} got {a} exp {b}; "));
                shown += 1;
            }
        }
        panic!("{name}: pixel mismatch: {msg}");
    }
}

#[test]
fn aom_grain_420p_g1() {
    aom_case("c1_420p_g1");
}

#[test]
fn aom_grain_420p_g7_overlap() {
    aom_case("c2_420p_g7");
}

#[test]
fn aom_grain_420p_g12_96x64() {
    aom_case("c3_420p_g12");
}

#[test]
fn aom_grain_422p_g3() {
    aom_case("c4_422p_g3");
}

#[test]
fn aom_grain_444p_g5() {
    aom_case("c5_444p_g5");
}

#[test]
fn aom_grain_gray_g2() {
    aom_case("c6_gray_g2");
}

#[test]
fn aom_grain_420p10_g4() {
    aom_case("c7_420p10_g4");
}

/// The generated luma grain LUT and scaling table must match the C reference
/// (dumped from the upstream `generate_grain_y_c` / `generate_scaling`).
#[test]
fn aom_lut_generation_matches_c() {
    let (params, _) = load_aom_params(&format!("{DIR}/tests/aom_film_grain/c1_420p_g1.params"));
    let (grain, scaling) = rustmpeg_codecs_image::aom_film_grain::debug_luma_luts(&params, 8);
    let c = std::fs::read(format!("{DIR}/tests/aom_film_grain/c1_luts.bin")).unwrap();
    let grain_c = &c[..74 * 82];
    let scaling_c = &c[74 * 82..];

    for (i, (a, b)) in grain.iter().zip(grain_c.iter()).enumerate() {
        assert_eq!(
            *a as u8, *b,
            "grain LUT differs at row {} col {}",
            i / 82, i % 82
        );
    }
    assert_eq!(grain.len(), grain_c.len());

    for (i, (a, b)) in scaling.iter().zip(scaling_c.iter()).enumerate() {
        assert_eq!(*a, *b, "scaling table differs at {i}");
    }
    assert_eq!(scaling.len(), scaling_c.len());
}

/// Garbage frames and arbitrary parameter fields never panic.
#[test]
fn aom_grain_never_panics() {
    for seed in 0..24u64 {
        let w = 32;
        let h = 32;
        let raw = lcg_bytes(seed, w * h * 3 / 2);
        let in_ = frame_from_raw(0, w, h, &raw);
        let mut out = blank_frame(0, w, h);
        let mut p = AVFilmGrainParams::default();
        p.type_ = film_grain_type::AV1;
        let mut aom = AVFilmGrainAOMParams::default();
        aom.num_y_points = (seed % 15) as i32;
        aom.ar_coeff_lag = (seed % 4) as i32;
        aom.scaling_shift = 8 + (seed % 4) as i32;
        aom.ar_coeff_shift = 6 + (seed % 4) as i32;
        aom.overlap_flag = (seed % 2) as i32;
        p.codec = AVFilmGrainCodecParams::Aom(aom);
        let _ = ff_aom_apply_film_grain(&mut out, &in_, &p);
    }

    // Short/truncated planes, odd dimensions and extreme parameters.
    for seed in 0..8u64 {
        let w = 33 + (seed as usize % 3);
        let h = 17 + (seed as usize % 5);
        let mut in_ = AVFrame::new();
        in_.format = 0;
        in_.width = w as i32;
        in_.height = h as i32;
        in_.linesize[0] = w as i32;
        in_.linesize[1] = ((w + 1) / 2) as i32;
        in_.linesize[2] = ((w + 1) / 2) as i32;
        in_.buf[0] = Some(AVBuffer::from_bytes(&lcg_bytes(seed, w * h)));
        in_.buf[1] = Some(AVBuffer::from_bytes(&lcg_bytes(seed + 1, 1)));
        in_.buf[2] = Some(AVBuffer::from_bytes(&lcg_bytes(seed + 2, 3)));
        let mut out = blank_frame(0, w, h);

        let mut p = AVFilmGrainParams::default();
        p.type_ = film_grain_type::AV1;
        let mut aom = AVFilmGrainAOMParams::default();
        aom.num_y_points = 14;
        aom.num_uv_points = [10, 10];
        aom.chroma_scaling_from_luma = (seed % 2) as i32;
        aom.ar_coeff_lag = 3;
        aom.overlap_flag = 1;
        aom.limit_output_range = (seed % 2) as i32;
        for i in 0..14 {
            aom.y_points[i] = [(i * 18) as u8, (seed as usize * 7 + i) as u8];
        }
        p.codec = AVFilmGrainCodecParams::Aom(aom);
        let _ = ff_aom_apply_film_grain(&mut out, &in_, &p);
    }

    // Zero-sized frame is rejected, not panicking.
    let empty = AVFrame::new();
    let mut out = AVFrame::new();
    let p = AVFilmGrainParams::default();
    assert_ne!(ff_aom_apply_film_grain(&mut out, &empty, &p), 0);
}

// ---------------------------------------------------------------------------
// H.274 film grain (libavcodec/h274.c)
// ---------------------------------------------------------------------------

fn h274_params(seed: u64) -> AVFilmGrainParams {
    let mut h = AVFilmGrainH274Params::default();
    h.model_id = 0;
    h.blending_mode_id = 0;
    h.log2_scale_factor = 0;
    h.component_model_present = [1, 1, 1];
    h.num_intensity_intervals = [1, 1, 1];
    h.num_model_values = [3, 3, 3];
    let vals = [[64i16, 5, 5], [48, 3, 3], [40, 4, 2]];
    for c in 0..3 {
        h.intensity_interval_lower_bound[c][0] = 0;
        h.intensity_interval_upper_bound[c][0] = 255;
        for j in 0..3 {
            h.comp_model_value[c][0][j] = vals[c][j];
        }
    }
    AVFilmGrainParams {
        type_: film_grain_type::H274,
        seed,
        width: 64,
        height: 48,
        subsampling_x: 0,
        subsampling_y: 0,
        color_range: 1,
        color_primaries: 2,
        color_trc: 2,
        color_space: 2,
        bit_depth_luma: 8,
        bit_depth_chroma: 8,
        codec: AVFilmGrainCodecParams::H274(h),
    }
}

#[test]
fn h274_matches_ffmpeg_film_grain() {
    let clean = std::fs::read(format!("{DIR}/tests/h274/clean.yuv")).expect("clean.yuv");
    let grained = std::fs::read(format!("{DIR}/tests/h274/grained.yuv")).expect("grained.yuv");
    let fsize = 64 * 48 * 3 / 2;
    assert_eq!(clean.len(), 2 * fsize);
    assert_eq!(grained.len(), 2 * fsize);

    for i in 0..2usize {
        let in_ = frame_from_raw(
            AV_PIX_FMT_YUV420P,
            64,
            48,
            &clean[i * fsize..(i + 1) * fsize],
        );
        let mut out = blank_frame(AV_PIX_FMT_YUV420P, 64, 48);
        let params = h274_params(i as u64);
        let ret = ff_h274_apply_film_grain(&mut out, &in_, &params);
        assert_eq!(ret, 0, "frame {i}: apply");
        let got = frame_to_raw(&out);
        let exp = &grained[i * fsize..(i + 1) * fsize];
        assert_eq!(got.len(), exp.len(), "frame {i}: raw size");
        if got != exp {
            let k = got.iter().zip(exp.iter()).position(|(a, b)| a != b).unwrap();
            panic!(
                "frame {i}: pixel mismatch at byte {k}: got {} expected {}",
                got[k], exp[k]
            );
        }
    }
}

/// `ff_h274_hash_verify` for the three hash types on a 17x9 gray plane.
///
/// Expected values were computed independently with .NET MD5 and a bitwise
/// CRC-16-CCITT (init 0x0F1D, byte-swapped like the C code) over the same
/// 153 bytes.
#[test]
fn h274_hash_md5_crc_checksum() {
    let w = 17usize;
    let h = 9usize;
    let raw: Vec<u8> = (0..w * h).map(|i| ((i * 37 + 11) & 0xFF) as u8).collect();
    let frame = frame_from_raw(8, w, h, &raw); // AV_PIX_FMT_GRAY8

    const MD5: [u8; 16] = [
        0x37, 0x72, 0x4f, 0xa3, 0x18, 0xcd, 0xbf, 0x7b, 0x37, 0x2b, 0xce, 0xf9,
        0xf3, 0x03, 0x5b, 0x95,
    ];
    const CRC: u16 = 0x23e5;
    const CHECKSUM: u32 = 19627;

    let mut hash = H274SEIPictureHash::default();

    // The expected MD5 must agree with the crate's MD5 first (independent
    // .NET computation above), so a later failure localizes to the row loop.
    assert_eq!(rustmpeg_util::AvMd5::digest(&raw), MD5, "MD5 reference");

    // MD5
    let mut ctx: Option<H274HashContext> = None;
    assert_eq!(ff_h274_hash_init(&mut ctx, HASH_MD5SUM), 0);
    hash.hash_type = HASH_MD5SUM as u8;
    hash.md5[0] = MD5;
    assert_eq!(
        ff_h274_hash_verify(ctx.as_mut().unwrap(), &hash, &frame, w as i32, h as i32),
        0
    );
    hash.md5[0][0] ^= 1;
    assert_eq!(
        ff_h274_hash_verify(ctx.as_mut().unwrap(), &hash, &frame, w as i32, h as i32),
        rustmpeg_util::AVERROR_INVALIDDATA
    );

    // CRC
    let mut ctx: Option<H274HashContext> = None;
    assert_eq!(ff_h274_hash_init(&mut ctx, HASH_CRC), 0);
    hash.hash_type = HASH_CRC as u8;
    hash.crc[0] = CRC;
    assert_eq!(
        rustmpeg_util::crc::av_crc_with(rustmpeg_util::crc::AvCrcId::Crc16Ccitt, 0x0F1D, &raw),
        0x0000_e523,
        "CRC reference"
    );
    assert_eq!(
        ff_h274_hash_verify(ctx.as_mut().unwrap(), &hash, &frame, w as i32, h as i32),
        0
    );
    hash.crc[0] ^= 1;
    assert_eq!(
        ff_h274_hash_verify(ctx.as_mut().unwrap(), &hash, &frame, w as i32, h as i32),
        rustmpeg_util::AVERROR_INVALIDDATA
    );

    // Checksum
    let mut ctx: Option<H274HashContext> = None;
    assert_eq!(ff_h274_hash_init(&mut ctx, HASH_CHECKSUM), 0);
    hash.hash_type = HASH_CHECKSUM as u8;
    hash.checksum[0] = CHECKSUM;
    assert_eq!(
        ff_h274_hash_verify(ctx.as_mut().unwrap(), &hash, &frame, w as i32, h as i32),
        0
    );
    hash.checksum[0] ^= 1;
    assert_eq!(
        ff_h274_hash_verify(ctx.as_mut().unwrap(), &hash, &frame, w as i32, h as i32),
        rustmpeg_util::AVERROR_INVALIDDATA
    );
}

/// Unsupported parameters and garbage frames never panic.
#[test]
fn h274_never_panics() {
    for seed in 0..16u64 {
        let raw = lcg_bytes(seed, 64 * 48 * 3 / 2);
        let in_ = frame_from_raw(AV_PIX_FMT_YUV420P, 64, 48, &raw);
        let mut out = blank_frame(AV_PIX_FMT_YUV420P, 64, 48);
        let mut p = h274_params(seed);
        if let AVFilmGrainCodecParams::H274(h) = &mut p.codec {
            h.num_intensity_intervals = [(seed % 300) as u16; 3];
            h.comp_model_value[0][0][0] = seed as i16;
            h.comp_model_value[1][0][1] = (seed * 3) as i16;
        }
        let _ = ff_h274_apply_film_grain(&mut out, &in_, &p);
    }

    // Odd geometry and truncated planes.
    for seed in 0..6u64 {
        let w = 17 + (seed as usize % 4);
        let h = 9 + (seed as usize % 3);
        let mut in_ = AVFrame::new();
        in_.format = AV_PIX_FMT_YUV420P;
        in_.width = w as i32;
        in_.height = h as i32;
        in_.linesize[0] = w as i32;
        in_.linesize[1] = ((w + 1) / 2) as i32;
        in_.linesize[2] = ((w + 1) / 2) as i32;
        in_.buf[0] = Some(AVBuffer::from_bytes(&lcg_bytes(seed, w * h)));
        in_.buf[1] = Some(AVBuffer::from_bytes(&lcg_bytes(seed + 1, 2)));
        in_.buf[2] = Some(AVBuffer::from_bytes(&lcg_bytes(seed + 2, 5)));
        let mut out = blank_frame(AV_PIX_FMT_YUV420P, w, h);
        let mut p = h274_params(seed);
        if let AVFilmGrainCodecParams::H274(hp) = &mut p.codec {
            hp.num_intensity_intervals = [65535; 3];
            hp.comp_model_value[2][0][2] = i16::MAX;
            hp.log2_scale_factor = i32::MAX;
        }
        let _ = ff_h274_apply_film_grain(&mut out, &in_, &p);
    }

    // Wrong parameter type / pixel format return an error instead of panicking.
    let in_ = frame_from_raw(AV_PIX_FMT_YUV420P, 64, 48, &vec![0u8; 64 * 48 * 3 / 2]);
    let mut out = blank_frame(AV_PIX_FMT_YUV420P, 64, 48);
    let mut p = h274_params(0);
    p.type_ = film_grain_type::AV1;
    assert_ne!(ff_h274_apply_film_grain(&mut out, &in_, &p), 0);
}
