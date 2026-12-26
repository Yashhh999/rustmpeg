use std::sync::OnceLock;

/// `XYZ_GAMMA` / `RGB_GAMMA` (swscale_internal.h).
const XYZ_GAMMA: f64 = 2.6;
const RGB_GAMMA: f64 = 2.2;

/// Gamma/transfer tables for the XYZ12 <-> RGB48 bridge
/// (`ff_sws_fill_xyztables` / `init_xyz_tables` in libswscale/utils.c).
pub struct XyzTables {
    pub xyzgamma_in: [u16; 4096],
    pub rgbgammainv_in: [u16; 4096],
    pub rgbgamma_out: [u16; 65536],
    pub xyzgammainv_out: [u16; 65536],
    pub xyz2rgb: [[i16; 3]; 3],
    pub rgb2xyz: [[i16; 3]; 3],
}

fn lrint_nearest_even(x: f64) -> u16 {
    // C lrint() with default FE_TONEAREST (ties-to-even), x >= 0.
    let i = x.floor();
    let frac = x - i;
    let mut r = i as i64;
    if frac > 0.5 || (frac == 0.5 && (r & 1) != 0) {
        r += 1;
    }
    if r < 0 { 0 } else if r > 65535 { 65535 } else { r as u16 }
}

fn build_tables() -> XyzTables {
    let xyzgamma = XYZ_GAMMA;
    let rgbgamma = 1.0 / RGB_GAMMA;
    let xyzgammainv = 1.0 / XYZ_GAMMA;
    let rgbgammainv = RGB_GAMMA;

    let mut xyzgamma_in = [0u16; 4096];
    let mut rgbgammainv_in = [0u16; 4096];
    for i in 0..4096 {
        xyzgamma_in[i] = lrint_nearest_even((i as f64 / 4095.0).powf(xyzgamma) * 65535.0);
        rgbgammainv_in[i] = lrint_nearest_even((i as f64 / 4095.0).powf(rgbgammainv) * 65535.0);
    }

    let mut rgbgamma_out = [0u16; 65536];
    let mut xyzgammainv_out = [0u16; 65536];
    for i in 0..65536 {
        rgbgamma_out[i] = lrint_nearest_even((i as f64 / 65535.0).powf(rgbgamma) * 4095.0);
        xyzgammainv_out[i] = lrint_nearest_even((i as f64 / 65535.0).powf(xyzgammainv) * 4095.0);
    }

    let xyz2rgb: [[i16; 3]; 3] = [
        [13270, -6295, -2041],
        [-3969, 7682, 170],
        [228, -835, 4329],
    ];
    let rgb2xyz: [[i16; 3]; 3] = [
        [1689, 1464, 739],
        [871, 2929, 296],
        [79, 488, 3891],
    ];

    XyzTables {
        xyzgamma_in,
        rgbgammainv_in,
        rgbgamma_out,
        xyzgammainv_out,
        xyz2rgb,
        rgb2xyz,
    }
}

pub fn tables() -> &'static XyzTables {
    static T: OnceLock<XyzTables> = OnceLock::new();
    T.get_or_init(build_tables)
}

#[inline]
fn rd16(buf: &[u8], off: usize, be: bool) -> u16 {
    if be {
        u16::from_be_bytes([buf[off], buf[off + 1]])
    } else {
        u16::from_le_bytes([buf[off], buf[off + 1]])
    }
}

#[inline]
fn wr16(buf: &mut [u8], off: usize, be: bool, v: u16) {
    let b = if be { v.to_be_bytes() } else { v.to_le_bytes() };
    buf[off] = b[0];
    buf[off + 1] = b[1];
}

#[inline]
fn clip_u16(v: i32) -> u16 {
    if v < 0 { 0 } else if v > 65535 { 65535 } else { v as u16 }
}

/// `xyz12Torgb48_c` (swscale.c): convert XYZ12 packed frame to RGB48 packed
/// frame with the same endianness.
pub fn xyz12_to_rgb48(
    src: &[u8],
    src_stride: usize,
    dst: &mut [u8],
    dst_stride: usize,
    w: usize,
    h: usize,
    be: bool,
) {
    let t = tables();
    for y in 0..h {
        let srow = &src[y * src_stride..y * src_stride + w * 6];
        let drow = &mut dst[y * dst_stride..y * dst_stride + w * 6];
        for x in 0..w {
            let off = x * 6;
            let x_in = rd16(srow, off, be) as usize;
            let y_in = rd16(srow, off + 2, be) as usize;
            let z_in = rd16(srow, off + 4, be) as usize;

            let x_lin = t.xyzgamma_in[x_in >> 4] as i32;
            let y_lin = t.xyzgamma_in[y_in >> 4] as i32;
            let z_lin = t.xyzgamma_in[z_in >> 4] as i32;

            let r = clip_u16((t.xyz2rgb[0][0] as i32 * x_lin
                + t.xyz2rgb[0][1] as i32 * y_lin
                + t.xyz2rgb[0][2] as i32 * z_lin)
                >> 12) as usize;
            let g = clip_u16((t.xyz2rgb[1][0] as i32 * x_lin
                + t.xyz2rgb[1][1] as i32 * y_lin
                + t.xyz2rgb[1][2] as i32 * z_lin)
                >> 12) as usize;
            let b = clip_u16((t.xyz2rgb[2][0] as i32 * x_lin
                + t.xyz2rgb[2][1] as i32 * y_lin
                + t.xyz2rgb[2][2] as i32 * z_lin)
                >> 12) as usize;

            wr16(drow, off, be, (t.rgbgamma_out[r] as u16) << 4);
            wr16(drow, off + 2, be, (t.rgbgamma_out[g] as u16) << 4);
            wr16(drow, off + 4, be, (t.rgbgamma_out[b] as u16) << 4);
        }
    }
}

/// `rgb48Toxyz12_c` (swscale.c): convert RGB48 packed frame to XYZ12 packed.
pub fn rgb48_to_xyz12(
    src: &[u8],
    src_stride: usize,
    dst: &mut [u8],
    dst_stride: usize,
    w: usize,
    h: usize,
    be: bool,
) {
    let t = tables();
    for y in 0..h {
        let srow = &src[y * src_stride..y * src_stride + w * 6];
        let drow = &mut dst[y * dst_stride..y * dst_stride + w * 6];
        for x in 0..w {
            let off = x * 6;
            let r_in = rd16(srow, off, be) as usize;
            let g_in = rd16(srow, off + 2, be) as usize;
            let b_in = rd16(srow, off + 4, be) as usize;

            let r_lin = t.rgbgammainv_in[r_in >> 4] as i32;
            let g_lin = t.rgbgammainv_in[g_in >> 4] as i32;
            let b_lin = t.rgbgammainv_in[b_in >> 4] as i32;

            let x_out = clip_u16((t.rgb2xyz[0][0] as i32 * r_lin
                + t.rgb2xyz[0][1] as i32 * g_lin
                + t.rgb2xyz[0][2] as i32 * b_lin)
                >> 12) as usize;
            let y_out = clip_u16((t.rgb2xyz[1][0] as i32 * r_lin
                + t.rgb2xyz[1][1] as i32 * g_lin
                + t.rgb2xyz[1][2] as i32 * b_lin)
                >> 12) as usize;
            let z_out = clip_u16((t.rgb2xyz[2][0] as i32 * r_lin
                + t.rgb2xyz[2][1] as i32 * g_lin
                + t.rgb2xyz[2][2] as i32 * b_lin)
                >> 12) as usize;

            wr16(drow, off, be, (t.xyzgammainv_out[x_out] as u16) << 4);
            wr16(drow, off + 2, be, (t.xyzgammainv_out[y_out] as u16) << 4);
            wr16(drow, off + 4, be, (t.xyzgammainv_out[z_out] as u16) << 4);
        }
    }
}
