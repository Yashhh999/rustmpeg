/* Minimal stub of libavcodec/packet.h: AVPacket, AVPacketSideData, the
 * AVPacketSideDataType enum (positional values of release/9.1) and the
 * AV_PKT_FLAG_* bits. */
#ifndef PACKET_H_STUB
#define PACKET_H_STUB

#include <stddef.h>
#include <stdint.h>

#define AV_PKT_FLAG_KEY        0x0001
#define AV_PKT_FLAG_CORRUPT    0x0002
#define AV_PKT_FLAG_DISCARD    0x0004
#define AV_PKT_FLAG_TRUSTED    0x0008
#define AV_PKT_FLAG_DISPOSABLE 0x0010

enum AVPacketSideDataType {
    AV_PKT_DATA_PALETTE,
    AV_PKT_DATA_NEW_EXTRADATA,
    AV_PKT_DATA_PARAM_CHANGE,
    AV_PKT_DATA_H263_MB_INFO,
    AV_PKT_DATA_REPLAYGAIN,
    AV_PKT_DATA_DISPLAYMATRIX,
    AV_PKT_DATA_STEREO3D,
    AV_PKT_DATA_AUDIO_SERVICE_TYPE,
    AV_PKT_DATA_QUALITY_STATS,
    AV_PKT_DATA_FALLBACK_TRACK,
    AV_PKT_DATA_CPB_PROPERTIES,
    AV_PKT_DATA_SKIP_SAMPLES,
    AV_PKT_DATA_JP_DUALMONO,
    AV_PKT_DATA_STRINGS_METADATA,
    AV_PKT_DATA_SUBTITLE_POSITION,
    AV_PKT_DATA_MATROSKA_BLOCKADDITIONAL,
    AV_PKT_DATA_WEBVTT_IDENTIFIER,
    AV_PKT_DATA_WEBVTT_SETTINGS,
    AV_PKT_DATA_METADATA_UPDATE,
    AV_PKT_DATA_MPEGTS_STREAM_ID,
    AV_PKT_DATA_MASTERING_DISPLAY_METADATA,
    AV_PKT_DATA_SPHERICAL,
    AV_PKT_DATA_CONTENT_LIGHT_LEVEL,
    AV_PKT_DATA_A53_CC,
    AV_PKT_DATA_ENCRYPTION_INIT_INFO,
    AV_PKT_DATA_ENCRYPTION_INFO,
    AV_PKT_DATA_AFD,
    AV_PKT_DATA_PRFT,
    AV_PKT_DATA_ICC_PROFILE,
    AV_PKT_DATA_DOVI_CONF,
    AV_PKT_DATA_S12M_TIMECODE,
    AV_PKT_DATA_DYNAMIC_HDR10_PLUS,
    AV_PKT_DATA_IAMF_MIX_GAIN_PARAM,
    AV_PKT_DATA_IAMF_DEMIXING_INFO_PARAM,
    AV_PKT_DATA_IAMF_RECON_GAIN_INFO_PARAM,
    AV_PKT_DATA_AMBIENT_VIEWING_ENVIRONMENT,
    AV_PKT_DATA_FRAME_CROPPING,
    AV_PKT_DATA_LCEVC,
    AV_PKT_DATA_3D_REFERENCE_DISPLAYS,
    AV_PKT_DATA_RTCP_SR,
    AV_PKT_DATA_EXIF,
    AV_PKT_DATA_DYNAMIC_HDR_SMPTE_2094_APP5,
    AV_PKT_DATA_HEVC_CONF,
    AV_PKT_DATA_GAIN_MAP_PARAMS,
    AV_PKT_DATA_NB,
};

typedef struct AVPacketSideData {
    uint8_t *data;
    size_t   size;
    enum AVPacketSideDataType type;
} AVPacketSideData;

typedef struct AVPacket {
    uint8_t *data;
    int      size;
    int64_t  pts;
    int64_t  dts;
    int64_t  duration;
    int      stream_index;
    int      flags;
    AVPacketSideData *side_data;
    int      side_data_elems;
} AVPacket;

const char *av_packet_side_data_name(enum AVPacketSideDataType type);

#endif
