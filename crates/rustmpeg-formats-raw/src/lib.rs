//! `rustmpeg-formats-raw` — rawvideo container (demux/mux) and the
//! PPM image2 pipe codec used by the oracle differential tests
//! (upstream: `libavformat/rawdec.c` ff_rawvideo_demuxer,
//! `rawenc.c` ff_rawvideo_muxer, `libavcodec/ppmenc.c` image2 P6 writer).
//!
//! Also hosts a batch of small audio containers ported 1:1 from
//! FFmpeg release/9.1: MSF, PVF, RSO (demux + mux), SoX (demux + mux),
//! SIFF, VQF (TwinVQ), WSD (DSD), SMJPEG (demux + mux), FWSE (Capcom MT
//! Framework), SDX (Sample Dump eXchange) and TMV (8088flex).
//!
//! Small demuxers added in the same style: Konami XMD, Chronomaster DFA,
//! Westwood Studios AUD (demux + mux) and THP.
//!
//! Further small demuxers: 4X Technologies (4xm), MTV, BRSTM/BFSTM
//! (Nintendo/Binary Cafe streams) and the NC camera feed.
//!
//! Small audio/video containers with a muxer too: AST (Audio Stream), MD
//! STUDIO audio (AEA) and Adobe Filmstrip (demux + mux each).
//!
//! More small demuxers: Metal Gear Solid: The Twin Snakes (MGSTS), Eurocom
//! MUSX, Renderware TeXture Dictionary (TXD) and Konami PS2 MTAF.
//!
//! WADY (Marble), Sega DC STR and MIDI Sample Dump Standard (SDS) demuxers.
//!
//! D-Cinema audio (DAUD, demux + mux), iLBC storage (demux + mux) and Xilam
//! DERF demuxer.
//!
//! Berkeley/IRCAM/CARL (demux + mux), AFC and Sony PS2 ADS.
//!
//! More small demuxers: GameCube RSD, RedSpark and Black Ops Audio (Boa),
//! plus the Sony OpenMG (OMA) muxer.
//!
//! Motion Pixels MVI, Bitmap Brothers JV and LucasArts Smush demuxers.
//!
//! Interplay ACM, Electronic Arts cdata, Megalux Frame and QOA demuxers.
//!
//! Macintosh HCOM, raw OSQ and LVF demuxers.
//!
//! Plus the CRC testing muxer.
//!
//! Pro Pinball Series Soundbank (pp_bnk), MCA Audio Format and LRC lyrics
//! (demux + mux) in the same style.
//!
//! Deluxe Paint Animation (ANM), SER astronomy video and RCWT closed
//! captions (demux + mux).
//!
//! Ubisoft Rayman 2 APM (demux + mux), Sony PS2 VPK audio and Gremlin
//! Digital Video demuxers.
//!
//! CRI ADX (demux + raw mux), TechnoTrend PVA and MxPEG clip demuxers.
//!
//! LAF (Limitless Audio Format), Microsoft Windows ICO (demux + mux) and
//! Delphine Software International CIN demuxers.
//!
//! Funcom ISS audio, Digital Pictures SGA and HDMV PGS SUP (demux + mux)
//! complete the small-container batch; SUP's muxer splits multi-segment
//! packets the way mkvmerge stores them.
//!
//! Later additions: Cryo HNM4 (Cryo HNM v4), Simbiosis game IMX and GENH
//! ("GENeric Header") demuxers, plus the MIME multipart JPEG muxer.
//!
//! CRI audio containers HCA and AIX (demuxers) and KTX 1.0 ASTC textures
//! (demux + byte-identical mux) complete the batch.
//!
//! Square Enix SCD, Amazing Studio PAF and Wing Commander III movie demuxers
//! continue the series.
//!
//! Later batch: Bethesda Softworks VID, Sony PlayStation STR (CD-XA sectors)
//! and Sega FILM/CPK demuxers.
//!
//! Also LMLM4 (Linux Media Labs MPEG-4), Luodat CCTV DAT and MVR CCTV
//! demuxers.
//!
//! Argonaut Games CVG (demux + mux), Westwood Studios VQA and Sierra VMD
//! complete the batch.
//!
//! FMOD Sample Bank (FSB), HXVF/HXVS IP camera and id Quake II CIN demuxers
//! close the batch.

#![forbid(unsafe_code)]

pub mod aa3;
pub mod ace;
pub mod ac4;
pub mod acm;
pub mod act;
pub mod adp;
pub mod apac;
pub mod ads;
pub mod adx;
pub mod aix;
pub mod amr;
pub mod anm;
pub mod apm;
pub mod apv;
pub mod alp;
pub mod apc;
pub mod aptx;
pub mod argo_cvg;
pub mod argo_asf;
pub mod afc;
pub mod aea;
pub mod ast;
pub mod astc;
pub mod avr;
pub mod avs2;
pub mod avs3;
mod avio_ext;
pub mod bfi;
pub mod bethsoftvid;
pub mod binka;
pub mod bit;
pub mod bmv;
pub mod boadec;pub mod brstm;
pub mod cdg;
pub mod cdxl;
pub mod c93;
pub mod cavsvideodec;
pub mod crc;
pub mod daud;
pub mod dcstr;
pub mod derf;
pub mod dirac;
pub mod dfpwm;
pub mod dfa;
pub mod dnxhd;
pub mod dxa;
pub mod dsicin;
pub mod eacdata;
pub mod epaf;
pub mod filmstrip;
pub mod fits;
pub mod flic;
pub mod fourxm;
pub mod frm;
pub mod fsb;
pub mod fwse;
pub mod gdv;
pub mod gif;
pub mod g722;
pub mod g723_1;
pub mod gsm;
pub mod h264;
pub mod hca;
pub mod hcom;
pub mod hevc;
pub mod hnm;
pub mod hxvs;
pub mod ico;
pub mod imx;
pub mod idroq;
pub mod idcin;
mod idx;
pub mod shorten;
pub mod g726;
pub mod g728;
pub mod g729;
pub mod genh;
pub mod ilbc;
pub mod ircam;
pub mod ipu;
pub mod iss;
pub mod iv8;pub mod jv;
pub mod kvag;
pub mod ktx;
pub mod laf;
pub mod lc3;
pub mod lrc;
pub mod lmlm4;
pub mod luodat;
pub mod lvf;
pub mod mca;
pub mod mgsts;
pub mod mm;
pub mod mlp;
pub mod mods;
mod muxio;
pub mod mpjpeg;
pub mod msf;
pub mod msp;
pub mod mtaf;
pub mod mtv;
pub mod musx;
pub mod m4v;
pub mod mvi;
pub mod mvr;
pub mod mxg;
pub mod nc;
pub mod nistsphere;
pub mod nsp;
pub mod oma;
pub mod omaenc;
pub mod osq;
pub mod paf;
mod pcm;
pub mod pdv;
pub mod pmp;
pub mod pp_bnk;
pub mod ppm;
pub mod psxstr;
pub mod pva;
pub mod pvf;
pub mod qcp;
pub mod qoa;
pub mod rawvideo;
pub mod rcwt;
pub mod redspark;
pub mod r3d;
pub mod rka;
pub mod rl2;
pub mod rsd;
pub mod rso;
pub mod scd;
pub mod sds;
pub mod sdns;
pub mod sbc;
pub mod sdr2;
pub mod sdx;
pub mod segafilm;
pub mod ser;
pub mod sga;
pub mod sierravmd;
pub mod sol;
pub mod sox;
pub mod siff;
pub mod smjpeg;
pub mod smush;
pub mod sup;
pub mod svag;
pub mod svs;
pub mod tak;
pub mod tedcaptions;
pub mod thp;
pub mod threedostr;
pub mod tmv;
pub mod txd;
pub mod vag;
pub mod vc1;
pub mod vc1test;
pub mod vivo;
pub mod vpk;
pub mod vqf;
pub mod vvc;
pub mod wady;
pub mod xa;
pub mod xvag;
pub mod wavarc;
pub mod wc3movie;
pub mod westwood_aud;
pub mod westwood_vqa;
pub mod wsd;
pub mod wve;
pub mod xmd;
pub mod yop;
pub mod yuv4mpeg;
pub mod rm;
pub mod rmdec;
pub mod rmenc;
pub mod swf;
pub mod swfdec;
pub mod swfenc;
pub mod ty;
pub mod xmv;
pub mod dhav;
pub mod electronicarts;
pub mod ffmetadec;
pub mod ifv;
pub mod ipmovie;
pub mod luodatdec;
pub mod lxfdec;
pub mod mlvdec;
pub mod mvdec;
pub mod mvrdec;
pub mod rdt;
pub mod rtc;
pub mod sapdec;
pub mod cinedec;
pub mod concatdec;
pub mod vividas;

pub use aa3::Aa3Demuxer;
pub use ace::AceDemuxer;
pub use acm::AcmDemuxer;
pub use ac4::Ac4Demuxer;
pub use apac::ApacDemuxer;
pub use act::ActDemuxer;
pub use adp::AdpDemuxer;
pub use ads::AdsDemuxer;
pub use adx::{AdxDemuxer, AdxMuxer};
pub use aix::AixDemuxer;
pub use amr::{AmrDemuxer, AmrMuxer};
pub use anm::AnmDemuxer;
pub use apm::{ApmDemuxer, ApmMuxer};
pub use apv::ApvDemuxer;
pub use alp::{AlpDemuxer, AlpMuxer, AlpType};
pub use apc::ApcDemuxer;
pub use aptx::{AptxDemuxer, AptxKind, AptxMuxer};
pub use argo_cvg::{ArgoCvgDemuxer, ArgoCvgMuxer};
pub use argo_asf::{ArgoAsfDemuxer, ArgoAsfMuxer};
pub use afc::AfcDemuxer;
pub use aea::{AeaDemuxer, AeaMuxer};
pub use ast::{AstDemuxer, AstMuxer};
pub use astc::AstcDemuxer;
pub use avr::AvrDemuxer;
pub use avs2::Avs2Demuxer;
pub use avs3::Avs3Demuxer;
pub use bfi::BfiDemuxer;
pub use bethsoftvid::BethsoftVidDemuxer;
pub use binka::BinkaDemuxer;
pub use bit::{BitDemuxer, BitMuxer};
pub use bmv::BmvDemuxer;
pub use boadec::BoaDemuxer;
pub use brstm::BrstmDemuxer;
pub use cdxl::CdxlDemuxer;
pub use cdg::CdgDemuxer;
pub use crc::CrcMuxer;
pub use daud::{DaudDemuxer, DaudMuxer};
pub use dcstr::DcstrDemuxer;
pub use c93::C93Demuxer;
pub use cavsvideodec::CavsVideoDemuxer;
pub use derf::DerfDemuxer;
pub use dirac::DiracDemuxer;
pub use dfpwm::DfpwmDemuxer;
pub use dfa::DfaDemuxer;
pub use dnxhd::DnxhdDemuxer;
pub use dxa::DxaDemuxer;
pub use dsicin::DsicinDemuxer;
pub use eacdata::EacdataDemuxer;
pub use epaf::EpafDemuxer;
pub use filmstrip::{FilmstripDemuxer, FilmstripMuxer};
pub use fits::{FitsDemuxer, FitsMuxer};
pub use flic::FlicDemuxer;
pub use fourxm::FourxmDemuxer;
pub use frm::FrmDemuxer;
pub use g722::{G722Demuxer, G722Muxer};
pub use g723_1::G7231Demuxer;
pub use gsm::GsmDemuxer;
pub use h264::H264Demuxer;
pub use hcom::HcomDemuxer;
pub use hca::HcaDemuxer;
pub use hevc::HevcDemuxer;
pub use hnm::HnmDemuxer;
pub use hxvs::HxvsDemuxer;
pub use ico::{IcoDemuxer, IcoMuxer};
pub use imx::ImxDemuxer;
pub use idroq::{RoqDemuxer, RoqMuxer};
pub use idcin::IdcinDemuxer;
pub use fwse::FwseDemuxer;
pub use fsb::FsbDemuxer;
pub use gdv::GdvDemuxer;
pub use gif::GifDemuxer;
pub use shorten::{ShortenDemuxer, ShortenMuxer};
pub use g726::{G726Demuxer, G726Muxer};
pub use g728::G728Demuxer;
pub use g729::G729Demuxer;
pub use genh::GenhDemuxer;
pub use ilbc::{IlbcDemuxer, IlbcMuxer};
pub use ircam::{IrcamDemuxer, IrcamMuxer};
pub use ipu::IpuDemuxer;
pub use iss::IssDemuxer;
pub use iv8::Iv8Demuxer;
pub use jv::JvDemuxer;
pub use kvag::KvagDemuxer;
pub use ktx::{KtxDemuxer, KtxMuxer, KtxOrientation};
pub use laf::LafDemuxer;
pub use lc3::{Lc3Demuxer, Lc3Muxer};
pub use lrc::{LrcDemuxer, LrcMuxer};
pub use lmlm4::Lmlm4Demuxer;
pub use luodat::LuodatDemuxer;
pub use lvf::LvfDemuxer;
pub use mca::McaDemuxer;
pub use mgsts::MgstsDemuxer;
pub use mm::MmDemuxer;
pub use mlp::{MlpDemuxer, TruehdDemuxer};
pub use mods::ModsDemuxer;
pub use msf::MsfDemuxer;
pub use msp::MspDemuxer;
pub use mtaf::MtafDemuxer;
pub use muxio::AvioWriteSeek;
pub use mpjpeg::MpjpegMuxer;
pub use mtv::MtvDemuxer;
pub use musx::MusxDemuxer;
pub use m4v::M4vDemuxer;
pub use mvi::MviDemuxer;
pub use mvr::MvrDemuxer;
pub use mxg::MxgDemuxer;
pub use nc::NcDemuxer;
pub use nistsphere::NistsphereDemuxer;
pub use nsp::NspDemuxer;
pub use oma::OmaDemuxer;
pub use omaenc::OmaMuxer;
pub use osq::OsqDemuxer;
pub use paf::PafDemuxer;
pub use pdv::{PdvDemuxer, PdvIndexEntry, PdvMuxer};
pub use pmp::PmpDemuxer;
pub use pp_bnk::PpBnkDemuxer;
pub use pvf::PvfDemuxer;
pub use qcp::QcpDemuxer;
pub use qoa::QoaDemuxer;
pub use redspark::RedSparkDemuxer;
pub use r3d::R3dDemuxer;
pub use rka::RkaDemuxer;
pub use rl2::Rl2Demuxer;
pub use rsd::RsdDemuxer;
pub use rso::{RsoDemuxer, RsoMuxer};
pub use sbc::SbcDemuxer;
pub use scd::ScdDemuxer;
pub use sds::SdsDemuxer;
pub use sdns::SdnsDemuxer;
pub use sdr2::Sdr2Demuxer;
pub use sdx::SdxDemuxer;
pub use segafilm::SegafilmDemuxer;
pub use ser::SerDemuxer;
pub use sga::SgaDemuxer;
pub use sierravmd::VmdDemuxer;
pub use sol::SolDemuxer;
pub use sox::{SoxDemuxer, SoxMuxer};
pub use siff::SiffDemuxer;
pub use smjpeg::{SmjpegDemuxer, SmjpegMuxer};
pub use smush::SmushDemuxer;
pub use sup::{SupDemuxer, SupMuxer};
pub use svag::SvagDemuxer;
pub use svs::SvsDemuxer;
pub use tak::TakDemuxer;
pub use tedcaptions::TedCaptionsDemuxer;
pub use thp::ThpDemuxer;
pub use threedostr::ThreeDoStrDemuxer;
pub use tmv::TmvDemuxer;
pub use txd::TxdDemuxer;
pub use vag::VagDemuxer;
pub use vc1::Vc1Demuxer;
pub use vvc::VvcDemuxer;
pub use vc1test::{Vc1tDemuxer, Vc1tMuxer};
pub use vivo::VivoDemuxer;
pub use vpk::VpkDemuxer;
pub use vqf::VqfDemuxer;
pub use xa::XaDemuxer;
pub use xvag::XvagDemuxer;
pub use wady::WadyDemuxer;
pub use wavarc::WavArcDemuxer;
pub use wc3movie::Wc3Demuxer;
pub use westwood_aud::{WsaudDemuxer, WsaudMuxer};
pub use westwood_vqa::WsvqaDemuxer;
pub use wsd::WsdDemuxer;
pub use wve::WveDemuxer;
pub use xmd::XmdDemuxer;
pub use yop::YopDemuxer;
pub use ppm::{ppm_mux_packet, ppm_parse_header, PpmHeader};
pub use psxstr::StrDemuxer;
pub use pva::PvaDemuxer;
pub use rawvideo::{RawvideoDemuxer, RawvideoMuxer};
pub use rcwt::{RcwtDemuxer, RcwtMuxer};
pub use yuv4mpeg::{Yuv4mpegDemuxer, Yuv4mpegHeader, Yuv4mpegMuxer};

pub mod a64;

pub mod aaxdec;

pub mod apngdec;

pub mod apngenc;

pub mod bink;

pub mod bintext;

pub mod bluray;

pub mod bonk;

pub mod avisynth;

pub mod avs;

pub mod argo_brp;

pub mod astcdec;

pub mod astcenc;

pub mod av1dec;

pub mod avc;

pub mod chromaprint;

pub mod codec2;

pub mod concat;

pub mod crypto;

pub mod dash;

pub mod dashdec;

pub mod dashenc;

pub mod demux_utils;

pub mod dtsdec;

pub mod allformats;

pub mod amvenc;

pub mod ac4dec;

pub mod ac4enc;

pub mod aadec;

pub mod apvenc;

pub mod r#async;

pub mod cache;

pub mod cbs;

pub mod cbs_apv;

pub mod cbs_av1;

pub mod av1;
pub mod dtshddec;
pub mod dv;
pub mod dvdvideodec;
pub mod dvenc;
pub mod evcdec;
pub mod ffmetaenc;
pub mod fifo;
pub mod framecrcenc;
pub mod golomb_tab;
pub mod h261dec;
pub mod h263dec;
pub mod imfdec;
pub mod img2;
pub mod img2dec;
pub mod img2enc;
