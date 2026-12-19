//! `libavutil/raw_color_params.c` + `raw_color_params.h` (release/9.1) port:
//! per-frame color parameters of RAW camera codecs.
//!
//! API mapping vs the C header:
//! * [`AVRawColorParams`], [`AVProResRawColorParams`] and
//!   [`AVRW2RawColorParams`] are `#[repr(C)]` structs with the exact C field
//!   order and types; [`AVRawColorParams::SIZE`] is the C
//!   `sizeof(AVRawColorParams)` (120 on the x86-64 oracle), and the struct has
//!   `from_bytes`/`write_to` codecs for the native-endian C layout.
//! * The C `union { AVProResRawColorParams prores_raw; AVRW2RawColorParams
//!   rw2; }` is modelled as [`AVRawColorParamsCodec`], whose storage is the
//!   larger `prores_raw` member (so size/offset are identical) with
//!   `rw2()`/`set_rw2()` accessors mapping the first two `AVRational`s, which
//!   is exactly the memory both members share. Reading the other member than
//!   the one last written is as unspecified here as it is in C.
//! * `av_raw_color_params_alloc(size_t *size)` keeps the out-parameter as
//!   `Option<&mut usize>`; like C, `*size` is only written on success.
//! * `av_raw_color_params_create_side_data(AVFrame *frame)` follows the
//!   crate's side-data model and returns the appended
//!   [`AVFrameSideData`] (`AV_FRAME_DATA_RAW_COLOR_PARAMS`, zeroed payload)
//!   instead of a `void *` into `side_data->data`.

use crate::frame::{av_frame_new_side_data, frame_side_data, AVFrame, AVFrameSideData};
use crate::mem::av_max_alloc_get;
use crate::rational::AVRational;

/// `enum AVRawColorParamsType`.
pub mod raw_color_params_type {
    /// `AV_RAW_COLOR_PARAMS_NONE`.
    pub const NONE: i32 = 0;
    /// `AV_RAW_COLOR_PARAMS_PRORES_RAW`.
    pub const PRORES_RAW: i32 = 1;
    /// `AV_RAW_COLOR_PARAMS_RW2`.
    pub const RW2: i32 = 2;
}

/// `AVProResRawColorParams`: ProRes RAW per-frame color transform.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(C)]
pub struct AVProResRawColorParams {
    /// White balance multiplier for red, pre-debayer.
    pub wb_red: AVRational,
    /// White balance multiplier for blue, pre-debayer (green is 1.0).
    pub wb_blue: AVRational,
    /// 3x3 row-major camera RGB -> linear-light CIE XYZ D65 matrix.
    pub color_matrix: [[AVRational; 3]; 3],
    /// Post-matrix scene-linear scaling factor.
    pub gain: AVRational,
}

/// `AVRW2RawColorParams`: Panasonic RW2 as-shot white balance.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(C)]
pub struct AVRW2RawColorParams {
    /// White balance multiplier for red, pre-debayer.
    pub wb_red: AVRational,
    /// White balance multiplier for blue, pre-debayer (green is 1.0).
    pub wb_blue: AVRational,
}

/// The C anonymous union of [`AVRawColorParams`]: sized like the largest
/// member (`prores_raw`) with RW2 views over the shared prefix.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(C)]
pub struct AVRawColorParamsCodec {
    /// The `prores_raw` member (96 bytes; also the union's storage).
    pub prores_raw: AVProResRawColorParams,
}

impl AVRawColorParamsCodec {
    /// The `rw2` view of the union (its first 16 bytes).
    #[must_use]
    pub fn rw2(&self) -> AVRW2RawColorParams {
        AVRW2RawColorParams {
            wb_red: self.prores_raw.wb_red,
            wb_blue: self.prores_raw.wb_blue,
        }
    }

    /// Write through the `rw2` member.
    pub fn set_rw2(&mut self, value: AVRW2RawColorParams) {
        self.prores_raw.wb_red = value.wb_red;
        self.prores_raw.wb_blue = value.wb_blue;
    }
}

/// `AVRawColorParams`: per-frame color information for a RAW camera codec.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(C)]
pub struct AVRawColorParams {
    /// `enum AVRawColorParamsType`: which `codec` member is valid.
    pub type_: i32,
    /// Lowest valid raw sample code (sensor black point).
    pub black_level: AVRational,
    /// Highest valid raw sample code (sensor white point).
    pub white_level: AVRational,
    /// White-balance correlated color temperature in Kelvin (0 = unset).
    pub wb_cct: u32,
    /// Codec-specific fields.
    pub codec: AVRawColorParamsCodec,
}

impl AVRawColorParams {
    /// `sizeof(AVRawColorParams)`.
    pub const SIZE: usize = core::mem::size_of::<Self>();

    /// Decode a side-data payload (native endian, exact C layout). Returns
    /// `None` when the buffer is shorter than [`Self::SIZE`].
    #[must_use]
    pub fn from_bytes(src: &[u8]) -> Option<Self> {
        if src.len() < Self::SIZE {
            return None;
        }
        let mut pos = 0usize;
        fn get_i32(src: &[u8], pos: &mut usize) -> i32 {
            let v = i32::from_ne_bytes(src[*pos..*pos + 4].try_into().expect("4 bytes"));
            *pos += 4;
            v
        }
        fn get_u32(src: &[u8], pos: &mut usize) -> u32 {
            let v = u32::from_ne_bytes(src[*pos..*pos + 4].try_into().expect("4 bytes"));
            *pos += 4;
            v
        }
        fn get_q(src: &[u8], pos: &mut usize) -> AVRational {
            AVRational::new(get_i32(src, pos), get_i32(src, pos))
        }
        let type_ = get_i32(src, &mut pos);
        let black_level = get_q(src, &mut pos);
        let white_level = get_q(src, &mut pos);
        let wb_cct = get_u32(src, &mut pos);
        let mut prores_raw = AVProResRawColorParams {
            wb_red: get_q(src, &mut pos),
            wb_blue: get_q(src, &mut pos),
            color_matrix: [[AVRational::default(); 3]; 3],
            gain: AVRational::default(),
        };
        for row in &mut prores_raw.color_matrix {
            for cell in row {
                *cell = get_q(src, &mut pos);
            }
        }
        prores_raw.gain = get_q(src, &mut pos);
        debug_assert_eq!(pos, Self::SIZE, "no padding in AVRawColorParams");
        Some(Self {
            type_,
            black_level,
            white_level,
            wb_cct,
            codec: AVRawColorParamsCodec { prores_raw },
        })
    }

    /// Encode into a side-data payload (native endian, exact C layout).
    /// Returns `false` when `dst` is shorter than [`Self::SIZE`].
    pub fn write_to(&self, dst: &mut [u8]) -> bool {
        if dst.len() < Self::SIZE {
            return false;
        }
        let mut pos = 0usize;
        fn put_i32(dst: &mut [u8], pos: &mut usize, v: i32) {
            dst[*pos..*pos + 4].copy_from_slice(&v.to_ne_bytes());
            *pos += 4;
        }
        fn put_u32(dst: &mut [u8], pos: &mut usize, v: u32) {
            dst[*pos..*pos + 4].copy_from_slice(&v.to_ne_bytes());
            *pos += 4;
        }
        fn put_q(dst: &mut [u8], pos: &mut usize, v: AVRational) {
            put_i32(dst, pos, v.num);
            put_i32(dst, pos, v.den);
        }
        put_i32(dst, &mut pos, self.type_);
        put_q(dst, &mut pos, self.black_level);
        put_q(dst, &mut pos, self.white_level);
        put_u32(dst, &mut pos, self.wb_cct);
        put_q(dst, &mut pos, self.codec.prores_raw.wb_red);
        put_q(dst, &mut pos, self.codec.prores_raw.wb_blue);
        for row in &self.codec.prores_raw.color_matrix {
            for cell in row {
                put_q(dst, &mut pos, *cell);
            }
        }
        put_q(dst, &mut pos, self.codec.prores_raw.gain);
        debug_assert_eq!(pos, Self::SIZE, "no padding in AVRawColorParams");
        true
    }

    /// Convenience: [`Self::write_to`] into a fresh [`Self::SIZE`]-byte buffer.
    #[must_use]
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = vec![0u8; Self::SIZE];
        assert!(self.write_to(&mut out));
        out
    }
}

/// `av_raw_color_params_alloc()`: allocate a zero-initialized struct.
///
/// `size`, when given, receives `sizeof(AVRawColorParams)` on success and is
/// left untouched on failure (the C order: `*size` after the NULL check).
pub fn av_raw_color_params_alloc(size: Option<&mut usize>) -> Option<AVRawColorParams> {
    if av_max_alloc_get() < AVRawColorParams::SIZE {
        return None;
    }
    if let Some(size) = size {
        *size = AVRawColorParams::SIZE;
    }
    Some(AVRawColorParams::default())
}

/// `av_raw_color_params_create_side_data()`: append a zeroed
/// `AV_FRAME_DATA_RAW_COLOR_PARAMS` side data entry.
pub fn av_raw_color_params_create_side_data(
    frame: &mut AVFrame,
) -> Option<&mut AVFrameSideData> {
    if av_max_alloc_get() < AVRawColorParams::SIZE {
        return None;
    }
    let side_data = av_frame_new_side_data(
        frame,
        frame_side_data::RAW_COLOR_PARAMS,
        AVRawColorParams::SIZE,
    )?;
    // C: memset(side_data->data, 0, side_data->size).
    side_data.buf.make_mut().fill(0);
    Some(side_data)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn layout_matches_the_c_abi() {
        // Captured from the release/9.1 oracle build (x86-64 mingw).
        assert_eq!(AVRawColorParams::SIZE, 120);
        assert_eq!(core::mem::size_of::<AVProResRawColorParams>(), 96);
        assert_eq!(core::mem::size_of::<AVRW2RawColorParams>(), 16);
        assert_eq!(core::mem::offset_of!(AVRawColorParams, type_), 0);
        assert_eq!(core::mem::offset_of!(AVRawColorParams, black_level), 4);
        assert_eq!(core::mem::offset_of!(AVRawColorParams, white_level), 12);
        assert_eq!(core::mem::offset_of!(AVRawColorParams, wb_cct), 20);
        assert_eq!(core::mem::offset_of!(AVRawColorParams, codec), 24);
    }

    #[test]
    fn alloc_and_roundtrip() {
        let mut size = 999usize;
        let mut p = av_raw_color_params_alloc(Some(&mut size)).expect("alloc");
        assert_eq!(size, 120);
        assert_eq!(p, AVRawColorParams::default());

        p.type_ = raw_color_params_type::PRORES_RAW;
        p.black_level = AVRational::new(64, 1);
        p.white_level = AVRational::new(1023, 1);
        p.wb_cct = 5500;
        p.codec.prores_raw.wb_red = AVRational::new(2, 1);
        p.codec.prores_raw.color_matrix[1][2] = AVRational::new(7, 3);
        p.codec.prores_raw.gain = AVRational::new(3, 2);

        let bytes = p.to_bytes();
        assert_eq!(AVRawColorParams::from_bytes(&bytes), Some(p));
        assert!(AVRawColorParams::from_bytes(&bytes[..119]).is_none());

        p.codec.set_rw2(AVRW2RawColorParams {
            wb_red: AVRational::new(9, 4),
            wb_blue: AVRational::new(5, 2),
        });
        assert_eq!(p.codec.rw2().wb_blue, AVRational::new(5, 2));
    }

    #[test]
    fn create_side_data_appends_a_zeroed_payload() {
        let mut frame = AVFrame::default();
        let before = frame.side_data.len();
        let sd = av_raw_color_params_create_side_data(&mut frame).expect("side data");
        assert_eq!(sd.type_, frame_side_data::RAW_COLOR_PARAMS);
        assert_eq!(sd.size(), AVRawColorParams::SIZE);
        assert!(sd.data().iter().all(|&b| b == 0));
        assert_eq!(frame.side_data.len(), before + 1);
    }
}
