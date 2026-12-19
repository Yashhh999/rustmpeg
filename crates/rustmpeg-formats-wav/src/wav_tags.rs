//! WAV codec-tag table (`ff_codec_wav_tags`) - verbatim from
//! `libavformat/riff.c` (release/9.1).
//! Order matters: first match wins (`ff_codec_get_id`). Generated mechanically.

pub const WAV_TAGS: &[(i32, u32)] = &[
    (278, 0x0001), // AV_CODEC_ID_PCM_S16LE
    (283, 0x0001), // AV_CODEC_ID_PCM_U8
    (290, 0x0001), // AV_CODEC_ID_PCM_S24LE
    (286, 0x0001), // AV_CODEC_ID_PCM_S32LE
    (309, 0x0001), // AV_CODEC_ID_PCM_S64LE
    (323, 0x0002), // AV_CODEC_ID_ADPCM_MS
    (299, 0x0003), // AV_CODEC_ID_PCM_F32LE
    (301, 0x0003), // AV_CODEC_ID_PCM_F64LE
    (285, 0x0006), // AV_CODEC_ID_PCM_ALAW
    (284, 0x0007), // AV_CODEC_ID_PCM_MULAW
    (430, 0x000A), // AV_CODEC_ID_WMAVOICE
    (349, 0x0010), // AV_CODEC_ID_ADPCM_IMA_OKI
    (318, 0x0011), // AV_CODEC_ID_ADPCM_IMA_WAV
    (361, 0x0011), // AV_CODEC_ID_ADPCM_ZORK
    (349, 0x0017), // AV_CODEC_ID_ADPCM_IMA_OKI
    (331, 0x0020), // AV_CODEC_ID_ADPCM_YAMAHA
    (415, 0x0022), // AV_CODEC_ID_TRUESPEECH
    (424, 0x0031), // AV_CODEC_ID_GSM_MS
    (424, 0x0032), // AV_CODEC_ID_GSM_MS
    (381, 0x0038), // AV_CODEC_ID_AMR_NB
    (446, 0x0042), // AV_CODEC_ID_G723_1
    (328, 0x0045), // AV_CODEC_ID_ADPCM_G726
    (328, 0x0014), // AV_CODEC_ID_ADPCM_G726
    (328, 0x0040), // AV_CODEC_ID_ADPCM_G726
    (501, 0x0041), // AV_CODEC_ID_G728
    (394, 0x0050), // AV_CODEC_ID_MP2
    (395, 0x0055), // AV_CODEC_ID_MP3
    (381, 0x0057), // AV_CODEC_ID_AMR_NB
    (382, 0x0058), // AV_CODEC_ID_AMR_WB
    (320, 0x0061), // AV_CODEC_ID_ADPCM_IMA_DK4
    (319, 0x0062), // AV_CODEC_ID_ADPCM_IMA_DK3
    (328, 0x0064), // AV_CODEC_ID_ADPCM_G726
    (369, 0x0069), // AV_CODEC_ID_ADPCM_IMA_XBOX
    (457, 0x0075), // AV_CODEC_ID_METASOUND
    (447, 0x0083), // AV_CODEC_ID_G729
    (396, 0x00ff), // AV_CODEC_ID_AAC
    (379, 0x0100), // AV_CODEC_ID_ADPCM_RHETOREX
    (446, 0x0111), // AV_CODEC_ID_G723_1
    (370, 0x0125), // AV_CODEC_ID_ADPCM_SANYO
    (435, 0x0130), // AV_CODEC_ID_SIPR
    (484, 0x0135), // AV_CODEC_ID_ACELP_KELVIN
    (401, 0x0160), // AV_CODEC_ID_WMAV1
    (402, 0x0161), // AV_CODEC_ID_WMAV2
    (431, 0x0162), // AV_CODEC_ID_WMAPRO
    (432, 0x0163), // AV_CODEC_ID_WMALOSSLESS
    (473, 0x0165), // AV_CODEC_ID_XMA1
    (474, 0x0166), // AV_CODEC_ID_XMA2
    (494, 0x0180), // AV_CODEC_ID_FTR
    (329, 0x0200), // AV_CODEC_ID_ADPCM_CT
    (400, 0x0215), // AV_CODEC_ID_DVAUDIO
    (400, 0x0216), // AV_CODEC_ID_DVAUDIO
    (425, 0x0270), // AV_CODEC_ID_ATRAC3
    (489, 0x028E), // AV_CODEC_ID_MSNSIREN
    (345, 0x028F), // AV_CODEC_ID_ADPCM_G722
    (492, 0x0350), // AV_CODEC_ID_MISC4
    (380, 0x0400), // AV_CODEC_ID_ADPCM_IMA_CITRIX
    (421, 0x0401), // AV_CODEC_ID_IMC
    (452, 0x0402), // AV_CODEC_ID_IAC
    (459, 0x0500), // AV_CODEC_ID_ON2AVC
    (459, 0x0501), // AV_CODEC_ID_ON2AVC
    (424, 0x1500), // AV_CODEC_ID_GSM_MS
    (415, 0x1501), // AV_CODEC_ID_TRUESPEECH
    (396, 0x1600), // AV_CODEC_ID_AAC
    (443, 0x1602), // AV_CODEC_ID_AAC_LATM
    (396, 0x1610), // AV_CODEC_ID_AAC
    (397, 0x2000), // AV_CODEC_ID_AC3
    (434, 0x2000), // AV_CODEC_ID_EAC3
    (398, 0x2001), // AV_CODEC_ID_DTS
    (463, 0x2048), // AV_CODEC_ID_SONIC
    (464, 0x2048), // AV_CODEC_ID_SONIC_LS
    (447, 0x2222), // AV_CODEC_ID_G729
    (284, 0x6c75), // AV_CODEC_ID_PCM_MULAW
    (396, 0x706d), // AV_CODEC_ID_AAC
    (396, 0x4143), // AV_CODEC_ID_AAC
    (494, 0x4180), // AV_CODEC_ID_FTR
    (387, 0x594a), // AV_CODEC_ID_XAN_DPCM
    (447, 0x729A), // AV_CODEC_ID_G729
    (494, 0x8180), // AV_CODEC_ID_FTR
    (446, 0xA100), // AV_CODEC_ID_G723_1
    (396, 0xA106), // AV_CODEC_ID_AAC
    (429, 0xA109), // AV_CODEC_ID_SPEEX
    (501, 0xCD02), // AV_CODEC_ID_G728
    (406, 0xF1AC), // AV_CODEC_ID_FLAC
    (454, 0x704F), // AV_CODEC_ID_OPUS
    (490, 0xFFFE), // AV_CODEC_ID_DFPWM
    (330, 0x5346), // AV_CODEC_ID_ADPCM_SWF ('S' << 8) + 'F'
    (399, 0x6F56), // AV_CODEC_ID_VORBIS ('V' << 8) + 'o'
    (0, 0), // AV_CODEC_ID_NONE
];

/// `FF_MEDIASUBTYPE_BASE_GUID` (`riff.h`): the 12 bytes after the format tag
/// in the standard `WAVE_FORMAT_*` subformat GUID.
pub const MEDIASUBTYPE_BASE_GUID: [u8; 12] = [
    0x00, 0x00, 0x10, 0x00, 0x80, 0x00, 0x00, 0xAA, 0x00, 0x38, 0x9B, 0x71,
];
/// `FF_AMBISONIC_BASE_GUID` (`riff.h`).
pub const AMBISONIC_BASE_GUID: [u8; 12] = [
    0x21, 0x07, 0xD3, 0x11, 0x86, 0x44, 0xC8, 0xC1, 0xCA, 0x00, 0x00, 0x00,
];
/// `FF_BROKEN_BASE_GUID` (`riff.h`).
pub const BROKEN_BASE_GUID: [u8; 12] = [
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x10, 0x00, 0x80, 0x00, 0x00, 0xAA,
];

/// `ff_codec_wav_guids[]` (`riff.c`) - verbatim, first match wins.
pub const WAV_GUIDS: &[(i32, [u8; 16])] = &[
    (
        397, // AV_CODEC_ID_AC3
        [0x2C, 0x80, 0x6D, 0xE0, 0x46, 0xDB, 0xCF, 0x11, 0xB4, 0xD1, 0x00, 0x80, 0x5F, 0x6C, 0xBB, 0xEA],
    ),
    (
        433, // AV_CODEC_ID_ATRAC3P
        [0xBF, 0xAA, 0x23, 0xE9, 0x58, 0xCB, 0x71, 0x44, 0xA1, 0x19, 0xFF, 0xFA, 0x01, 0xE4, 0xCE, 0x62],
    ),
    (
        482, // AV_CODEC_ID_ATRAC9
        [0xD2, 0x42, 0xE1, 0x47, 0xBA, 0x36, 0x8D, 0x4D, 0x88, 0xFC, 0x61, 0x65, 0x4F, 0x8C, 0x83, 0x6C],
    ),
    (
        434, // AV_CODEC_ID_EAC3
        [0xAF, 0x87, 0xFB, 0xA7, 0x02, 0x2D, 0xFB, 0x42, 0xA4, 0xD4, 0x05, 0xCD, 0x93, 0x84, 0x3B, 0xDD],
    ),
    (
        394, // AV_CODEC_ID_MP2
        [0x2B, 0x80, 0x6D, 0xE0, 0x46, 0xDB, 0xCF, 0x11, 0xB4, 0xD1, 0x00, 0x80, 0x5F, 0x6C, 0xBB, 0xEA],
    ),
    (
        358, // AV_CODEC_ID_ADPCM_AGM
        [0x82, 0xEC, 0x1F, 0x6A, 0xCA, 0xDB, 0x19, 0x45, 0xBD, 0xE7, 0x56, 0xD3, 0xB3, 0xEF, 0x98, 0x1D],
    ),
    (
        490, // AV_CODEC_ID_DFPWM
        [0x3A, 0xC1, 0xFA, 0x38, 0x81, 0x1D, 0x43, 0x61, 0xA4, 0x0D, 0xCE, 0x53, 0xCA, 0x60, 0x7C, 0xD1],
    ),
];

/// `ff_codec_guid_get_id(ff_codec_wav_guids, guid)`: first matching GUID
/// (`AV_CODEC_ID_NONE` = 0 when absent).
pub fn wav_guid_get_codec_id(guid: &[u8; 16]) -> i32 {
    WAV_GUIDS
        .iter()
        .find(|(_, g)| g == guid)
        .map(|(id, _)| *id)
        .unwrap_or(0)
}

/// `ff_get_codec_guid(id, ff_codec_wav_guids)`: `None` when the codec has no
/// GUID entry.
pub fn wav_codec_get_guid(codec_id: i32) -> Option<[u8; 16]> {
    WAV_GUIDS
        .iter()
        .find(|(id, _)| *id == codec_id)
        .map(|(_, g)| *g)
}

/// `ff_codec_get_id(tags, tag)` - first match (0/NONE when absent).
pub fn wav_codec_get_id(tag: u32) -> i32 {
    WAV_TAGS.iter().find(|e| e.1 == tag).map(|e| e.0).unwrap_or(0)
}

/// Reverse: `ff_codec_get_tag` - first codec match (0 when absent).
pub fn wav_codec_get_tag(codec_id: i32) -> u32 {
    WAV_TAGS.iter().find(|e| e.0 == codec_id).map(|e| e.1).unwrap_or(0)
}
