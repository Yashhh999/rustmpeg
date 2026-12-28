//! Differential oracle test for the DVD-Video demuxer port
//! (`crates/rustmpeg-formats-raw/src/dvdvideodec.rs`,
//! `libavformat/dvdvideodec.c`, FFmpeg release/9.1 `08fe207`).
//!
//! The C harness (`tests/oracle_raw_dvdvideodec/harness.c`) compiles the
//! VERBATIM `dvdvideodec.c` with `gcc -O2 -fwrapv` against the configured
//! FFmpeg 9.1 tree (`/home/vscode/ffmpeg9`) and scripted libdvdread /
//! libdvdnav mocks, then dumps a deterministic transcript to
//! `tests/oracle_raw_dvdvideodec/fixture.txt`.  This test replays the
//! same scenarios through the Rust port and compares the transcript
//! byte-for-byte.
//!
//! The libdvdread/libdvdnav mocks are driven by the same hard-coded
//! scenarios as the C harness (see `build_title_ifo` / `build_menu_ifo` /
//! the `nav_push*` helpers below); the transcript is the single source of
//! truth.
//!
//! Run:
//! ```sh
//! CARGO_BUILD_JOBS=2 cargo test -p rustmpeg-formats-raw \
//!     --test oracle_raw_dvdvideodec
//! ```
//!
//! Regenerate the fixture (from `tests/oracle_raw_dvdvideodec/`):
//! ```sh
//! gcc -O2 -fwrapv -ffp-contract=off -I/home/vscode/ffmpeg9 \
//!     -I/home/vscode/ffmpeg9/libavformat -I/home/vscode/ffmpeg9/libavcodec \
//!     -I/home/vscode/ffmpeg9/libavutil -I./include -o harness harness.c nav_read.c \
//!     /home/vscode/ffmpeg9/libavformat/libavformat.a \
//!     /home/vscode/ffmpeg9/libavcodec/libavcodec.a \
//!     /home/vscode/ffmpeg9/libswresample/libswresample.a \
//!     /home/vscode/ffmpeg9/libswscale/libswscale.a \
//!     /home/vscode/ffmpeg9/libavutil/libavutil.a \
//!     -lm -latomic -lbz2 -lz -lcurl -llzma -pthread \
//!     -Wl,--allow-multiple-definition
//! ./harness > fixture.txt
//! ```

use std::cell::RefCell;
use std::collections::VecDeque;
use std::rc::Rc;

use rustmpeg_codec_core::codec_id::{
    AV_CODEC_ID_AC3, AV_CODEC_ID_DTS, AV_CODEC_ID_DVD_SUBTITLE, AV_CODEC_ID_MPEG2VIDEO,
    AVMEDIA_TYPE_AUDIO, AVMEDIA_TYPE_SUBTITLE, AVMEDIA_TYPE_VIDEO,
};
use rustmpeg_format_core::context::AVFormatContext;
use rustmpeg_util::{AVERROR_EOF, AVRational, AVPacket};

use rustmpeg_formats_raw::dvdvideodec::{
    dvdvideo_audio_stream_analyze, dvdvideo_chapters_setup_preindex, dvdvideo_close,
    dvdvideo_is_cell_promising, dvdvideo_is_pgc_promising, dvdvideo_menu_close,
    dvdvideo_menu_next_ps_block, dvdvideo_menu_open, dvdvideo_play_close,
    dvdvideo_play_next_ps_block, dvdvideo_play_open, dvdvideo_read_header, dvdvideo_read_packet,
    dvdvideo_read_seek, dvdvideo_subp_stream_analyze, dvdvideo_video_stream_analyze,
    nav_read_dsi, nav_read_pci, DvdVideoBackend, DvdVideoDemuxContext,
    DvdVideoPgcAudioStreamEntry, DvdVideoPgcSubtitleStreamEntry, DvdVideoPlaybackState,
    DvdVideoVtsVideoStreamEntry, DvdnavCellChangeEvent, DvdnavVtsChangeEvent, CellPlayback, Dsi,
    DvdTime, IfoHandle, Pci, Pgc, PgciLu, PgciSrp, PgciUt, Pgcit, SubDemuxer, SubDemuxPacket,
    SubpAttr, TtSrpt, Ttu, TitleInfo, VmgiMat, VtsiMat, VtsPttSrpt, PttInfo, VideoAttr, AudioAttr,
    DVDVIDEO_BLOCK_SIZE, DVDVIDEO_CLASS_NAME, DVDVIDEO_OPTIONS, DSI_START_BYTE,
    FF_DVDVIDEO_DEMUXER, FF_DVDCLUT_CLUT_LEN, PCI_START_BYTE, SRI_END_OF_CELL, AV_PKT_FLAG_KEY,
    AVSEEK_FLAG_BYTE, DVDNAV_BLOCK_OK, DVDNAV_CELL_CHANGE, DVDNAV_NAV_PACKET, DVDNAV_STATUS_ERR,
    DVDNAV_STATUS_OK, DVDNAV_STOP, DVDNAV_VTS_CHANGE, DVD_DOMAIN_VTS_TITLE, FFERROR_REDO,
};

// ---------------------------------------------------------------------------
// transcript
// ---------------------------------------------------------------------------

thread_local! {
    static OUT: RefCell<Vec<String>> = RefCell::new(Vec::new());
}

fn emit(line: String) {
    OUT.with(|o| o.borrow_mut().push(line));
}

fn emit_fmt(args: std::fmt::Arguments<'_>) {
    emit(format!("{args}"));
}

macro_rules! out {
    ($($arg:tt)*) => { emit_fmt(format_args!($($arg)*)) };
}

fn hex(bytes: &[u8]) -> String {
    let mut s = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        s.push_str(&format!("{b:02x}"));
    }
    s
}

/// Map a rustmpeg-codec-core `AVCodecID` constant back to the upstream
/// FFmpeg enum integer. The workspace's `codec_id.rs` uses a compact
/// sequential numbering that differs from the upstream ABI values (a known
/// workspace deviation); the C oracle prints the upstream integers, so the
/// transcript normalizes the Rust side back. Only the constants this
/// demuxer emits are mapped.
fn ff_codec_id(id: i32) -> i32 {
    match id {
        0 => 0,        // AV_CODEC_ID_NONE
        1 => 1,        // AV_CODEC_ID_MPEG1VIDEO
        2 => 2,        // AV_CODEC_ID_MPEG2VIDEO
        297 => 65555,  // AV_CODEC_ID_PCM_DVD
        394 => 86016,  // AV_CODEC_ID_MP2
        397 => 86019,  // AV_CODEC_ID_AC3
        398 => 86020,  // AV_CODEC_ID_DTS
        436 => 86058,  // AV_CODEC_ID_MP1
        505 => 94208,  // AV_CODEC_ID_DVD_SUBTITLE
        other => other,
    }
}

/// `AVChannelLayout.order` for the standard layouts (the local
/// `ChannelLayout` has no `order` field): NATIVE (1) when a mask is set,
/// UNSPEC (0) otherwise.
fn ch_layout_order(mask: u64) -> i32 {
    if mask != 0 { 1 } else { 0 }
}

/// Normalize a rational the way the C `av_mallocz`'d AVStream prints it:
/// an unset `0/1` (the local default) is `0/0` upstream.
fn norm_num_den(r: AVRational) -> (i32, i32) {
    if r.num == 0 && r.den == 1 {
        (0, 0)
    } else {
        (r.num, r.den)
    }
}

// ---------------------------------------------------------------------------
// mock backend
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Default)]
struct NavEvent {
    event: i32,
    data: Vec<u8>,
}

#[derive(Debug, Default)]
struct MockBackend {
    vmg_ifo: Option<IfoHandle>,
    vts_ifo: Option<IfoHandle>,
    events: Vec<NavEvent>,
    event_idx: usize,
    vob: Vec<u8>,
    // dvdnav state
    cur_title: i32,
    cur_ptt: i32,
    cur_pgcn: i32,
    cur_pgn: i32,
    cur_angle: i32,
    cur_nb_angles: i32,
    is_domain_vts: bool,
    region_mask: i32,
    chapter_times: Vec<u64>,
    chapter_duration: u64,
    nb_chapters: u32,
    current_time: i64,
    has_nav: bool,
    pci: Pci,
    dsi: Dsi,
    time_search_ok: bool,
    angle_change_ok: bool,
    open_ok: bool,
    // sub-demux packet queue (shared with the MockSubDemuxer)
    sub_packets: Rc<RefCell<VecDeque<SubDemuxPacket>>>,
    sub_streams: Vec<(i32, i32, i32)>, // (id, codec_type, codec_id)
}

impl MockBackend {
    fn nav_push(&mut self, event: i32, data: &[u8]) {
        self.events.push(NavEvent { event, data: data.to_vec() });
    }

    fn nav_push_nav(&mut self, s_ptm: u32, e_ptm: u32, lbn: u32, vobu_ea: u32, next_vobu: u32) {
        let mut buf = vec![0u8; 4096];
        let p = PCI_START_BYTE as usize;
        buf[p..p + 4].copy_from_slice(&lbn.to_be_bytes());
        buf[p + 12..p + 16].copy_from_slice(&s_ptm.to_be_bytes());
        buf[p + 16..p + 20].copy_from_slice(&e_ptm.to_be_bytes());
        let d = DSI_START_BYTE as usize;
        buf[d + 4..d + 8].copy_from_slice(&lbn.to_be_bytes());
        buf[d + 8..d + 12].copy_from_slice(&vobu_ea.to_be_bytes());
        let sri = d + 234;
        buf[sri + 4 + 76..sri + 4 + 80].copy_from_slice(&next_vobu.to_be_bytes());
        self.nav_push(DVDNAV_NAV_PACKET, &buf[..DVDVIDEO_BLOCK_SIZE as usize]);
    }

    fn sub_push(&mut self, stream_index: i32, pts: i64, dts: i64, flags: i32, data: &[u8]) {
        self.sub_packets.borrow_mut().push_back(SubDemuxPacket {
            stream_index,
            pts,
            dts,
            flags,
            data: data.to_vec(),
        });
    }
}

impl DvdVideoBackend for MockBackend {
    fn open2(&mut self, _url: &str) -> bool {
        self.open_ok
    }
    fn close(&mut self) {}
    fn ifo_open(&mut self, title: i32) -> Option<IfoHandle> {
        if title == 0 {
            self.vmg_ifo.clone()
        } else {
            self.vts_ifo.clone()
        }
    }
    fn file_open(&mut self, _titlenum: i32, _domain: i32) -> bool {
        true
    }
    fn file_close(&mut self) {}
    fn read_blocks(&mut self, offset: i32, block_count: usize, data: &mut [u8]) -> i64 {
        let need = offset as usize * 2048 + block_count * 2048;
        if need > self.vob.len() {
            return -1;
        }
        let start = offset as usize * 2048;
        data[..block_count * 2048].copy_from_slice(&self.vob[start..start + block_count * 2048]);
        block_count as i64
    }

    fn nav_open2(&mut self, _url: &str) -> i32 {
        if self.open_ok { DVDNAV_STATUS_OK } else { DVDNAV_STATUS_ERR }
    }
    fn nav_close(&mut self) -> i32 { DVDNAV_STATUS_OK }
    fn nav_err_to_string(&mut self) -> String { "mock".to_string() }
    fn nav_set_readahead_flag(&mut self, _flag: i32) -> i32 { DVDNAV_STATUS_OK }
    fn nav_set_pgc_positioning_flag(&mut self, _flag: i32) -> i32 { DVDNAV_STATUS_OK }
    fn nav_get_region_mask(&mut self, mask: &mut i32) -> i32 {
        *mask = self.region_mask;
        DVDNAV_STATUS_OK
    }
    fn nav_set_region_mask(&mut self, _mask: i32) -> i32 { DVDNAV_STATUS_OK }
    fn nav_program_play(&mut self, _title: i32, _pgcn: i32, _pgn: i32) -> i32 { DVDNAV_STATUS_OK }
    fn nav_part_play(&mut self, _title: i32, _part: i32) -> i32 { DVDNAV_STATUS_OK }
    fn nav_current_title_program(&mut self, title: &mut i32, pgcn: &mut i32, pgn: &mut i32) -> i32 {
        *title = self.cur_title;
        *pgcn = self.cur_pgcn;
        *pgn = self.cur_pgn;
        DVDNAV_STATUS_OK
    }
    fn nav_angle_change(&mut self, _angle: i32) -> i32 {
        if self.angle_change_ok { DVDNAV_STATUS_OK } else { DVDNAV_STATUS_ERR }
    }
    fn nav_describe_title_chapters(&mut self, _title: i32, times: &mut Vec<u64>, duration: &mut u64) -> u32 {
        times.clear();
        times.extend(self.chapter_times.iter().copied());
        *duration = self.chapter_duration;
        self.nb_chapters
    }
    fn nav_get_current_time(&mut self) -> i64 { self.current_time }
    fn nav_get_next_block(&mut self, buf: &mut [u8], event: &mut i32, len: &mut i32) -> i32 {
        if self.event_idx >= self.events.len() {
            *event = DVDNAV_STOP;
            *len = 0;
            return DVDNAV_STATUS_OK;
        }
        let e = &self.events[self.event_idx];
        self.event_idx += 1;
        buf[..e.data.len()].copy_from_slice(&e.data);
        *event = e.event;
        *len = e.data.len() as i32;
        if e.event == DVDNAV_NAV_PACKET {
            nav_read_pci(&mut self.pci, &e.data[PCI_START_BYTE as usize..]);
            nav_read_dsi(&mut self.dsi, &e.data[DSI_START_BYTE as usize..]);
            self.has_nav = true;
            self.current_time = i64::from(self.pci.pci_gi.vobu_e_ptm);
        }
        DVDNAV_STATUS_OK
    }
    fn nav_current_title_info(&mut self, title: &mut i32, part: &mut i32) -> i32 {
        *title = self.cur_title;
        *part = self.cur_ptt;
        DVDNAV_STATUS_OK
    }
    fn nav_is_domain_vts(&mut self) -> bool { self.is_domain_vts }
    fn nav_get_angle_info(&mut self, angle: &mut i32, nb: &mut i32) -> i32 {
        *angle = self.cur_angle;
        *nb = self.cur_nb_angles;
        DVDNAV_STATUS_OK
    }
    fn nav_get_current_nav_pci(&mut self) -> Option<Pci> {
        if self.has_nav { Some(self.pci.clone()) } else { None }
    }
    fn nav_get_current_nav_dsi(&mut self) -> Option<Dsi> {
        if self.has_nav { Some(self.dsi.clone()) } else { None }
    }
    fn nav_wait_skip(&mut self) -> i32 { DVDNAV_STATUS_OK }
    fn nav_still_skip(&mut self) -> i32 { DVDNAV_STATUS_OK }
    fn nav_time_search(&mut self, _time: u64) -> i32 {
        if self.time_search_ok { DVDNAV_STATUS_OK } else { DVDNAV_STATUS_ERR }
    }
    fn make_subdemuxer(&mut self) -> Box<dyn SubDemuxer> {
        Box::new(MockSubDemuxer {
            packets: Rc::clone(&self.sub_packets),
            streams: self.sub_streams.clone(),
        })
    }
}

#[derive(Debug)]
struct MockSubDemuxer {
    packets: Rc<RefCell<VecDeque<SubDemuxPacket>>>,
    streams: Vec<(i32, i32, i32)>,
}

impl SubDemuxer for MockSubDemuxer {
    fn open(&mut self) -> i32 { 0 }
    fn read_frame(&mut self, pkt: &mut AVPacket) -> i32 {
        let next = self.packets.borrow_mut().pop_front();
        match next {
            Some(sp) => {
                *pkt = AVPacket::new(&sp.data);
                pkt.stream_index = sp.stream_index;
                pkt.pts = sp.pts;
                pkt.dts = sp.dts;
                pkt.flags = sp.flags;
                0
            }
            None => AVERROR_EOF,
        }
    }
    fn close(&mut self) {}
    fn stream_id(&mut self, idx: i32) -> i32 {
        self.streams.get(idx as usize).map_or(0, |s| s.0)
    }
    fn stream_codec_type(&mut self, idx: i32) -> i32 {
        self.streams.get(idx as usize).map_or(0, |s| s.1)
    }
    fn stream_codec_id(&mut self, idx: i32) -> i32 {
        self.streams.get(idx as usize).map_or(0, |s| s.2)
    }
}

// ---------------------------------------------------------------------------
// scenario construction (mirrors the C harness)
// ---------------------------------------------------------------------------

fn set_video_attr(v: &mut VideoAttr, mpeg_version: u8, video_format: u8, dar: u8, permitted_df: u8, picture_size: u8) {
    *v = VideoAttr::default();
    // The C video_attr_t fields are bitfields; assignment truncates to the
    // field width. Mirror that so the port sees the same logical values.
    v.mpeg_version = mpeg_version & 0x3;
    v.video_format = video_format & 0x3;
    v.display_aspect_ratio = dar & 0x3;
    v.permitted_df = permitted_df & 0x3;
    v.picture_size = picture_size & 0x3;
}

fn set_audio_attr(a: &mut AudioAttr, audio_format: u8, quantization: u8, sample_frequency: u8, channels: u8, lang_code: u16, lang_extension: u8, code_extension: u8, application_mode: u8) {
    *a = AudioAttr::default();
    a.audio_format = audio_format;
    a.quantization = quantization;
    a.sample_frequency = sample_frequency;
    a.channels = channels;
    a.lang_code = lang_code;
    a.lang_extension = lang_extension;
    a.code_extension = code_extension;
    a.application_mode = application_mode;
}

fn set_subp_attr(s: &mut SubpAttr, code_mode: u8, type_: u8, lang_code: u16, lang_extension: u8, code_extension: u8) {
    *s = SubpAttr::default();
    s.code_mode = code_mode;
    s.type_ = type_;
    s.lang_code = lang_code;
    s.lang_extension = lang_extension;
    s.code_extension = code_extension;
}

fn set_cell(c: &mut CellPlayback, hour: u8, minute: u8, second: u8, frame_u: u8, first_sector: u32, last_sector: u32) {
    *c = CellPlayback::default();
    c.playback_time = DvdTime { hour, minute, second, frame_u };
    c.first_sector = first_sector;
    c.last_sector = last_sector;
}

fn build_title_ifo() -> (IfoHandle, IfoHandle) {
    let mut vmgi = VmgiMat::default();
    vmgi.nr_of_vmgm_audio_streams = 0;
    vmgi.nr_of_vmgm_subp_streams = 0;

    let mut title_info = TitleInfo::default();
    title_info.nr_of_angles = 1;
    title_info.nr_of_ptts = 2;
    title_info.title_set_nr = 1;
    title_info.vts_ttn = 1;
    let tt_srpt = TtSrpt { nr_of_srpts: 1, zero_1: 0, last_byte: 0, title: vec![title_info] };

    let mut vtsi = VtsiMat::default();
    vtsi.nr_of_vts_audio_streams = 1;
    vtsi.nr_of_vts_subp_streams = 1;
    set_video_attr(&mut vtsi.vts_video_attr, 0, 0, 0, 0, 0);
    set_audio_attr(&mut vtsi.vts_audio_attr[0], 0, 0, 0, 1, 0x656e, 0, 0, 0);
    set_subp_attr(&mut vtsi.vts_subp_attr[0], 0, 1, 0x656e, 0, 0);

    let mut ptt0 = PttInfo::default();
    ptt0.pgcn = 1; ptt0.pgn = 1;
    let mut ptt1 = PttInfo::default();
    ptt1.pgcn = 1; ptt1.pgn = 2;
    let ttu0 = Ttu { nr_of_ptts: 1, ptt: vec![ptt0] };
    let ttu1 = Ttu { nr_of_ptts: 1, ptt: vec![ptt1] };
    let vts_ptt_srpt = VtsPttSrpt { nr_of_srpts: 2, zero_1: 0, last_byte: 0, title: vec![ttu0, ttu1] };

    let mut cell0 = CellPlayback::default();
    set_cell(&mut cell0, 0, 0, 1, 0, 0, 100);
    let mut cell1 = CellPlayback::default();
    set_cell(&mut cell1, 0, 0, 1, 0, 101, 200);
    let mut pgc = Pgc::default();
    pgc.nr_of_programs = 2;
    pgc.nr_of_cells = 2;
    pgc.pg_playback_mode = 0;
    pgc.playback_time = DvdTime { hour: 0, minute: 1, second: 0, frame_u: 0 };
    pgc.program_map = vec![1, 2];
    pgc.cell_playback = vec![cell0, cell1];
    pgc.audio_control[0] = 0x8000;
    pgc.subp_control[0] = 0x8000_0020;
    for i in 0..FF_DVDCLUT_CLUT_LEN {
        pgc.palette[i] = i as u32;
    }
    let pgcit = Pgcit {
        nr_of_pgci_srp: 1,
        zero_1: 0,
        last_byte: 0,
        pgci_srp: vec![PgciSrp { pgc: Some(pgc), ..Default::default() }],
        ref_count: 0,
    };

    let vmg = IfoHandle {
        vmgi_mat: Some(vmgi),
        tt_srpt: Some(tt_srpt),
        ..Default::default()
    };
    let vts = IfoHandle {
        vtsi_mat: Some(vtsi),
        vts_pgcit: Some(pgcit),
        vts_ptt_srpt: Some(vts_ptt_srpt),
        ..Default::default()
    };
    (vmg, vts)
}

fn build_menu_ifo() -> (IfoHandle, IfoHandle) {
    let (mut vmg, mut vts) = build_title_ifo();

    let mut cell0 = CellPlayback::default();
    set_cell(&mut cell0, 0, 0, 1, 0, 0, 50);
    let mut pgc = Pgc::default();
    pgc.nr_of_programs = 1;
    pgc.nr_of_cells = 1;
    pgc.pg_playback_mode = 0;
    pgc.program_map = vec![1];
    pgc.cell_playback = vec![cell0];
    pgc.audio_control[0] = 0x8000;
    pgc.subp_control[0] = 0x8000_0000;
    let menu_pgcit = Pgcit {
        nr_of_pgci_srp: 1,
        zero_1: 0,
        last_byte: 0,
        pgci_srp: vec![PgciSrp { pgc: Some(pgc), ..Default::default() }],
        ref_count: 0,
    };
    let pgci_lu = PgciLu {
        lang_code: 0x656e,
        lang_extension: 0,
        exists: 1,
        lang_start_byte: 0,
        pgcit: Some(menu_pgcit),
    };
    let pgci_ut = PgciUt { nr_of_lus: 1, zero_1: 0, last_byte: 0, lu: vec![pgci_lu] };

    {
        let m = vmg.vmgi_mat.as_mut().unwrap();
        m.nr_of_vmgm_audio_streams = 1;
        m.nr_of_vmgm_subp_streams = 1;
        set_audio_attr(&mut m.vmgm_audio_attr, 0, 0, 0, 1, 0x656e, 0, 0, 0);
        set_subp_attr(&mut m.vmgm_subp_attr, 0, 1, 0x656e, 0, 0);
    }
    vmg.pgci_ut = Some(pgci_ut.clone());
    vts.pgci_ut = Some(pgci_ut);
    (vmg, vts)
}

fn ctx_init() -> (AVFormatContext, DvdVideoDemuxContext<MockBackend>) {
    let mut s = AVFormatContext::new("mock://dvd");
    // the C harness memset()s the context, so duration starts at 0 (the
    // local AVFormatContext::new defaults it to AV_NOPTS_VALUE).
    s.duration = 0;
    let mut c = DvdVideoDemuxContext::<MockBackend>::new();
    c.backend.cur_title = 1;
    c.backend.cur_ptt = 1;
    c.backend.cur_pgcn = 1;
    c.backend.cur_pgn = 1;
    c.backend.cur_angle = 1;
    c.backend.cur_nb_angles = 1;
    c.backend.is_domain_vts = true;
    c.backend.region_mask = 0xff;
    c.backend.time_search_ok = true;
    c.backend.angle_change_ok = true;
    c.backend.open_ok = true;
    (s, c)
}

/// Set the IFO handles both on the backend (read_header's ifo_open copies
/// them into the context) and on the context (the direct play_open /
/// menu_open tests bypass ifo_open).
fn set_backend_ifo(c: &mut DvdVideoDemuxContext<MockBackend>, vmg: IfoHandle, vts: IfoHandle) {
    c.backend.vmg_ifo = Some(vmg.clone());
    c.backend.vts_ifo = Some(vts.clone());
    c.vmg_ifo = Some(vmg);
    c.vts_ifo = Some(vts);
}

// ---------------------------------------------------------------------------
// tests
// ---------------------------------------------------------------------------

fn test_options() {
    out!("== OPTIONS ==");
    for o in DVDVIDEO_OPTIONS.iter() {
        out!("OPT {} type {} default {} min {} max {} flags 0x{:x} offset {}",
             o.name, o.type_, o.default, o.min, o.max, o.flags, o.offset);
    }
    out!("CLASS {}", DVDVIDEO_CLASS_NAME);
    out!("IFMT name {} long_name {} flags 0x{:x} priv_data_size {} flags_internal 0x{:x}",
         FF_DVDVIDEO_DEMUXER.name, FF_DVDVIDEO_DEMUXER.long_name,
         FF_DVDVIDEO_DEMUXER.flags, FF_DVDVIDEO_DEMUXER.priv_data_size,
         FF_DVDVIDEO_DEMUXER.flags_internal);
}

#[allow(unused_assignments)] // the C memset()s the entry before each call
fn test_analyze() {
    out!("== ANALYZE ==");
    let mut s = AVFormatContext::new("mock://dvd");
    let c = DvdVideoDemuxContext::<MockBackend>::new();
    let mut ve = DvdVideoVtsVideoStreamEntry::default();
    let mut ae = DvdVideoPgcAudioStreamEntry::default();
    let mut se = DvdVideoPgcSubtitleStreamEntry::default();

    for vf in 0..2 {
        for ps in 0..4 {
            let mut va = VideoAttr::default();
            set_video_attr(&mut va, 0, vf, 0, 0, ps);
            let ret = dvdvideo_video_stream_analyze(&mut s, va, &mut ve);
            if ret >= 0 {
                out!("ANALYZE_VIDEO vf {} ps {} ret {} startcode 0x{:x} codec {} {}x{} dar {}/{} fps {}/{}",
                     vf, ps, ret, ve.startcode, ve.codec_id, ve.width, ve.height,
                     ve.dar.num, ve.dar.den, ve.framerate.num, ve.framerate.den);
            } else {
                out!("ANALYZE_VIDEO vf {} ps {} ret {}", vf, ps, ret);
            }
        }
    }
    {
        let mut va = VideoAttr::default();
        set_video_attr(&mut va, 0, 0, 0, 0, 4);
        out!("ANALYZE_VIDEO bad ret {}", dvdvideo_video_stream_analyze(&mut s, va, &mut ve));
    }

    for af in 0..8 {
        for q in 0..3 {
            let mut aa = AudioAttr::default();
            set_audio_attr(&mut aa, af, q, 0, 1, 0x656e, 0, 0, 0);
            ae = DvdVideoPgcAudioStreamEntry::default();
            let ret = dvdvideo_audio_stream_analyze(&mut s, aa, 0x8000, &mut ae);
            if ret >= 0 {
                out!("ANALYZE_AUDIO af {} q {} ret {} startcode 0x{:x} codec {} fmt {} rate {} depth {} ch {} layout {} disp 0x{:x} lang {}",
                     af, q, ret, ae.startcode, ff_codec_id(ae.codec_id), ae.sample_fmt, ae.sample_rate,
                     ae.bit_depth, ae.nb_channels, ch_layout_order(ae.ch_layout.mask), ae.disposition,
                     ae.lang_iso.unwrap_or("(null)"));
            } else {
                out!("ANALYZE_AUDIO af {} q {} ret {}", af, q, ret);
            }
        }
    }
    {
        let mut aa = AudioAttr::default();
        set_audio_attr(&mut aa, 0, 0, 0, 5, 0x6672, 0, 2, 1);
        ae = DvdVideoPgcAudioStreamEntry::default();
        let ret = dvdvideo_audio_stream_analyze(&mut s, aa, 0x8000, &mut ae);
        out!("ANALYZE_AUDIO disp ret {} disp 0x{:x}", ret, ae.disposition);
    }
    {
        let mut aa = AudioAttr::default();
        set_audio_attr(&mut aa, 0, 0, 0, 1, 0x656e, 0, 3, 0);
        ae = DvdVideoPgcAudioStreamEntry::default();
        let ret = dvdvideo_audio_stream_analyze(&mut s, aa, 0x8000, &mut ae);
        out!("ANALYZE_AUDIO disp2 ret {} disp 0x{:x}", ret, ae.disposition);
    }
    {
        let mut aa = AudioAttr::default();
        set_audio_attr(&mut aa, 1, 0, 0, 1, 0x656e, 0, 0, 0);
        ae = DvdVideoPgcAudioStreamEntry::default();
        out!("ANALYZE_AUDIO bad ret {}", dvdvideo_audio_stream_analyze(&mut s, aa, 0x8000, &mut ae));
    }

    {
        let mut sa = SubpAttr::default();
        set_subp_attr(&mut sa, 0, 1, 0x656e, 9, 0);
        let mut pgc = Pgc::default();
        for i in 0..FF_DVDCLUT_CLUT_LEN {
            pgc.palette[i] = (i * 0x111111) as u32;
        }
        let c2 = DvdVideoDemuxContext::<MockBackend> {
            play_state: DvdVideoPlaybackState { pgc: Some(pgc), ..Default::default() },
            ..DvdVideoDemuxContext::new()
        };
        let ret = dvdvideo_subp_stream_analyze(&mut s, 0x20, sa, &mut se, &c2);
        let clut: Vec<String> = se.clut.iter().map(|v| format!("{v:08x}")).collect();
        out!("ANALYZE_SUBP ret {} startcode 0x{:x} disp 0x{:x} lang {} clut {}",
             ret, se.startcode, se.disposition, se.lang_iso.unwrap_or("(null)"), clut.join(" "));
    }
    let _ = c;
}

fn test_promising() {
    out!("== PROMISING ==");
    let mut cells = [CellPlayback::default(); 3];
    let mut pgc = Pgc::default();
    pgc.nr_of_cells = 3;
    pgc.cell_playback = cells.to_vec();
    for h in 0..2 {
        for m in 0..2 {
            for sec in 0..2 {
                let mut cell = CellPlayback::default();
                set_cell(&mut cell, h, m, sec, 0, 0, 0);
                pgc.cell_playback[0] = cell;
                out!("PROMISE_CELL {} {} {} -> {}", h, m, sec, dvdvideo_is_cell_promising(&pgc, 1));
            }
        }
    }
    set_cell(&mut cells[0], 0, 0, 0, 0, 0, 0);
    set_cell(&mut cells[1], 0, 0, 0, 0, 0, 0);
    set_cell(&mut cells[2], 0, 0, 1, 0, 0, 0);
    pgc.cell_playback = cells.to_vec();
    out!("PROMISE_PGC all-zero -> {}", dvdvideo_is_pgc_promising(&pgc));
    set_cell(&mut cells[0], 0, 1, 0, 0, 0, 0);
    pgc.cell_playback = cells.to_vec();
    out!("PROMISE_PGC minute -> {}", dvdvideo_is_pgc_promising(&pgc));
    set_cell(&mut cells[0], 0, 0, 0, 0, 0, 0);
    set_cell(&mut cells[1], 1, 0, 0, 0, 0, 0);
    pgc.cell_playback = cells.to_vec();
    out!("PROMISE_PGC hour -> {}", dvdvideo_is_pgc_promising(&pgc));
}

fn test_play_next_ps_block() {
    out!("== PLAY_NEXT_PS_BLOCK ==");
    let (mut s, mut c) = ctx_init();
    let (vmg, vts) = build_title_ifo();
    set_backend_ifo(&mut c, vmg, vts);
    c.opt_title = 1;
    c.opt_angle = 1;
    c.opt_chapter_start = 1;
    c.opt_chapter_end = 0;
    c.opt_trim = 1;
    c.nb_angles = 1;
    c.backend.chapter_times = vec![0, 90000, 180000];
    c.backend.chapter_duration = 270000;
    c.backend.nb_chapters = 3;

    let mut vts_ev = DvdnavVtsChangeEvent::default();
    vts_ev.new_vtsn = 1;
    vts_ev.new_domain = DVD_DOMAIN_VTS_TITLE;
    c.backend.nav_push(DVDNAV_VTS_CHANGE, &vts_ev_to_bytes(vts_ev));
    let mut cell_ev = DvdnavCellChangeEvent::default();
    cell_ev.celln = 1;
    cell_ev.pgn = 1;
    c.backend.nav_push(DVDNAV_CELL_CHANGE, &cell_ev_to_bytes(cell_ev));
    c.backend.nav_push_nav(0, 90000, 0, 100, 1);
    c.backend.nav_push(DVDNAV_BLOCK_OK, &vec![0x11u8; 2048]);
    c.backend.nav_push(DVDNAV_BLOCK_OK, &vec![0x22u8; 2048]);
    c.backend.nav_push_nav(90000, 180000, 1, 200, 2);
    c.backend.nav_push(DVDNAV_BLOCK_OK, &vec![0x33u8; 2048]);
    let mut cell_ev2 = DvdnavCellChangeEvent::default();
    cell_ev2.celln = 2;
    cell_ev2.pgn = 2;
    c.backend.nav_push(DVDNAV_CELL_CHANGE, &cell_ev_to_bytes(cell_ev2));
    c.backend.nav_push_nav(180000, 270000, 2, 300, SRI_END_OF_CELL);
    c.backend.nav_push(DVDNAV_BLOCK_OK, &vec![0x44u8; 2048]);
    c.backend.nav_push(DVDNAV_STOP, &[]);

    let mut state = std::mem::take(&mut c.play_state);
    let ret = dvdvideo_play_open(&mut s, &mut c, &mut state);
    c.play_state = state;
    if ret < 0 {
        out!("PBP play_open failed");
        return;
    }
    let mut buf = vec![0u8; DVDVIDEO_BLOCK_SIZE as usize];
    for i in 0..64 {
        let mut is_nav = false;
        let mut state = std::mem::take(&mut c.play_state);
        let ret = dvdvideo_play_next_ps_block(&mut s, &mut c, &mut state, &mut buf,
                                              DVDVIDEO_BLOCK_SIZE, &mut is_nav);
        c.play_state = state;
        if is_nav {
            out!("PBP {} ret {} nav 1 s_ptm {} e_ptm {} dur {} discont {} offset {} nav_pts {} celln {} pgn {} ptt {} in_pgc {} in_ps {} in_vts {}",
                 i, ret, c.backend.pci.pci_gi.vobu_s_ptm, c.backend.pci.pci_gi.vobu_e_ptm,
                 c.play_state.vobu_duration, c.play_state.ptm_discont, c.play_state.ptm_offset,
                 c.play_state.nav_pts, c.play_state.celln, c.play_state.pgn, c.play_state.ptt,
                 c.play_state.in_pgc, c.play_state.in_ps, c.play_state.in_vts);
        } else if ret > 0 {
            out!("PBP {} ret {} nav 0 block{}", i, ret, hex(&buf[..8]));
        } else {
            out!("PBP {} ret {} nav 0", i, ret);
        }
        if ret < 0 {
            break;
        }
    }
    let mut state = std::mem::take(&mut c.play_state);
    dvdvideo_play_close(&mut s, &mut c, &mut state);
    c.play_state = state;
}

fn vts_ev_to_bytes(e: DvdnavVtsChangeEvent) -> Vec<u8> {
    let mut v = Vec::new();
    v.extend_from_slice(&e.old_vtsn.to_ne_bytes());
    v.extend_from_slice(&e.old_domain.to_ne_bytes());
    v.extend_from_slice(&e.new_vtsn.to_ne_bytes());
    v.extend_from_slice(&e.new_domain.to_ne_bytes());
    v
}

fn cell_ev_to_bytes(e: DvdnavCellChangeEvent) -> Vec<u8> {
    let mut v = Vec::new();
    v.extend_from_slice(&e.celln.to_ne_bytes());
    v.extend_from_slice(&e.pgn.to_ne_bytes());
    v.extend_from_slice(&e.cell_length.to_ne_bytes());
    v.extend_from_slice(&e.pg_length.to_ne_bytes());
    v.extend_from_slice(&e.pgc_length.to_ne_bytes());
    v.extend_from_slice(&e.cell_start.to_ne_bytes());
    v.extend_from_slice(&e.pg_start.to_ne_bytes());
    v
}

fn test_menu_next_ps_block() {
    out!("== MENU_NEXT_PS_BLOCK ==");
    let (mut s, mut c) = ctx_init();
    let (vmg, vts) = build_menu_ifo();
    set_backend_ifo(&mut c, vmg, vts);
    c.opt_menu = 1;
    c.opt_menu_vts = 0;
    c.opt_menu_lu = 1;
    c.opt_pgc = 1;
    c.opt_pg = 1;

    // VOB image: block 0 NAV, blocks 1..3 data
    let mut vob = vec![0u8; 4 * 2048];
    vob[(PCI_START_BYTE - 1) as usize] = 0x00;
    vob[(DSI_START_BYTE - 1) as usize] = 0x01;
    let p = PCI_START_BYTE as usize;
    vob[p + 12..p + 16].copy_from_slice(&1u32.to_be_bytes());
    vob[p + 16..p + 20].copy_from_slice(&90000u32.to_be_bytes());
    let d = DSI_START_BYTE as usize;
    vob[d + 8..d + 12].copy_from_slice(&3u32.to_be_bytes());
    let sri = d + 234;
    vob[sri + 4 + 76..sri + 4 + 80].copy_from_slice(&SRI_END_OF_CELL.to_be_bytes());
    for i in 1..4 {
        vob[i * 2048..i * 2048 + 4].copy_from_slice(b"DATA");
    }
    c.backend.vob = vob;

    let mut state = std::mem::take(&mut c.play_state);
    let ret = dvdvideo_menu_open(&mut s, &mut c, &mut state);
    c.play_state = state;
    if ret < 0 {
        out!("MBP menu_open failed");
        return;
    }
    let mut buf = vec![0u8; DVDVIDEO_BLOCK_SIZE as usize];
    for i in 0..16 {
        let mut is_nav = false;
        let mut state = std::mem::take(&mut c.play_state);
        let ret = dvdvideo_menu_next_ps_block(&mut s, &mut c, &mut state, &mut buf,
                                              DVDVIDEO_BLOCK_SIZE, &mut is_nav);
        c.play_state = state;
        if is_nav {
            out!("MBP {} ret {} nav 1 e_ptm {} dur {} discont {} offset {} celln {} in_pgc {} in_ps {}",
                 i, ret, c.play_state.vobu_e_ptm, c.play_state.vobu_duration,
                 c.play_state.ptm_discont, c.play_state.ptm_offset, c.play_state.celln,
                 c.play_state.in_pgc, c.play_state.in_ps);
        } else if ret > 0 {
            out!("MBP {} ret {} nav 0 block{}", i, ret, hex(&buf[..8]));
        } else {
            out!("MBP {} ret {} nav 0", i, ret);
        }
        if ret < 0 {
            break;
        }
    }
    let mut state = std::mem::take(&mut c.play_state);
    dvdvideo_menu_close(&mut c, &mut state);
    c.play_state = state;
}

fn dump_streams(s: &AVFormatContext) {
    out!("NSTREAMS {}", s.streams.len());
    for (i, st) in s.streams.iter().enumerate() {
        // Normalizations for known workspace deviations from upstream:
        // * codec_id: compact workspace numbering -> upstream enum integer.
        // * avg/r_frame_rate: local default 0/1 -> upstream av_mallocz 0/0.
        // * format: the local AVCodecParameters::default() is 0 while
        //   avcodec_parameters_alloc() is -1; only the subtitle stream
        //   leaves format unset in this demuxer.
        let codec_id = ff_codec_id(st.codecpar.codec_id);
        let format = if st.codecpar.codec_type == AVMEDIA_TYPE_SUBTITLE
            && st.codecpar.format == 0
        {
            -1
        } else {
            st.codecpar.format
        };
        let (avg_n, avg_d) = norm_num_den(st.avg_frame_rate);
        let (r_n, r_d) = norm_num_den(st.r_frame_rate);
        let mut line = format!(
            "STREAM {} id 0x{:x} codec_type {} codec_id {} width {} height {} format {} sample_rate {} bpcs {} bprs {} ch_nb {} ch_order {} disp 0x{:x} time_base {}/{} pts_wrap {} avg {}/{} r {}/{} dar {}/{} ch_mask 0x{:x} nmeta {}",
            i, st.id, st.codecpar.codec_type, codec_id,
            st.codecpar.width, st.codecpar.height, format, st.codecpar.sample_rate,
            st.codecpar.bits_per_coded_sample, st.codecpar.bits_per_raw_sample,
            st.codecpar.ch_layout.nb_channels, ch_layout_order(st.codecpar.ch_layout.mask), st.disposition,
            st.time_base.num, st.time_base.den, st.pts_wrap_bits,
            avg_n, avg_d, r_n, r_d,
            st.sample_aspect_ratio.num, st.sample_aspect_ratio.den,
            st.codecpar.ch_layout.mask, st.metadata.len());
        for (k, v) in &st.metadata {
            line.push_str(&format!(" meta[{k}={v}]"));
        }
        out!("{line}");
    }
}

fn dump_chapters(s: &AVFormatContext) {
    out!("NCHAPTERS {}", s.chapters.len());
    for (i, ch) in s.chapters.iter().enumerate() {
        out!("CHAPTER {} id {} time_base {}/{} start {} end {}",
             i, ch.id, ch.time_base.num, ch.time_base.den, ch.start, ch.end);
    }
}

fn test_read_header_title() {
    out!("== READ_HEADER_TITLE ==");
    let (mut s, mut c) = ctx_init();
    let (vmg, vts) = build_title_ifo();
    set_backend_ifo(&mut c, vmg, vts);
    c.backend.chapter_times = vec![0, 90000, 180000];
    c.backend.chapter_duration = 270000;
    c.backend.nb_chapters = 3;

    let ret = dvdvideo_read_header(&mut s, &mut c);
    out!("HEADER ret {}", ret);
    if ret >= 0 {
        dump_streams(&s);
        dump_chapters(&s);
        out!("DURATION {}", s.duration);
    }
    let _ = dvdvideo_close(&mut s, &mut c);
}

fn test_read_header_menu() {
    out!("== READ_HEADER_MENU ==");
    let (mut s, mut c) = ctx_init();
    let (vmg, vts) = build_menu_ifo();
    set_backend_ifo(&mut c, vmg, vts);
    c.opt_menu = 1;
    c.opt_menu_vts = 0;
    c.opt_menu_lu = 1;
    c.opt_pgc = 1;
    c.opt_pg = 1;

    let ret = dvdvideo_read_header(&mut s, &mut c);
    out!("HEADER ret {}", ret);
    if ret >= 0 {
        dump_streams(&s);
        out!("DURATION {}", s.duration);
    }
    let _ = dvdvideo_close(&mut s, &mut c);
}

fn test_read_packet() {
    out!("== READ_PACKET ==");
    let (mut s, mut c) = ctx_init();
    let (vmg, vts) = build_title_ifo();
    set_backend_ifo(&mut c, vmg, vts);
    c.backend.chapter_times = vec![0, 90000, 180000];
    c.backend.chapter_duration = 270000;
    c.backend.nb_chapters = 3;

    let ret = dvdvideo_read_header(&mut s, &mut c);
    out!("HEADER ret {}", ret);
    if ret < 0 {
        return;
    }

    // sub-demux stream table (as the MPEG-PS demuxer would create). The
    // codec ids are the rustmpeg-codec-core constants (the port compares
    // against them, not the upstream enum integers).
    c.backend.sub_streams = vec![
        (0x1e0, AVMEDIA_TYPE_VIDEO, AV_CODEC_ID_MPEG2VIDEO),
        (0x80, AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_AC3),
        (0x20, AVMEDIA_TYPE_SUBTITLE, AV_CODEC_ID_DVD_SUBTITLE),
        (0x88, AVMEDIA_TYPE_AUDIO, AV_CODEC_ID_DTS),
    ];
    // re-create the subdemuxer with the stream table
    c.mpeg_ctx = Some(Box::new(MockSubDemuxer {
        packets: Rc::clone(&c.backend.sub_packets),
        streams: c.backend.sub_streams.clone(),
    }));

    let vid0 = [0x00u8, 0x00, 0x01, 0x00, 0x00, 0x00, 0x01, 0x00,
                0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x01, 0x00];
    let mut ac3 = [0u8; 128];
    ac3[0..6].copy_from_slice(&[0x0b, 0x77, 0x00, 0x00, 0x00, 0x40]);
    let spu = [0x00u8, 0x00, 0x01, 0xbd, 0x00, 0x00, 0x00, 0x00];
    c.backend.sub_push(0, 0, 0, AV_PKT_FLAG_KEY, &vid0);
    c.backend.sub_push(1, 0, 0, 0, &ac3);
    c.backend.sub_push(2, 0, 0, 0, &spu);
    c.backend.sub_push(0, 90000, 90000, AV_PKT_FLAG_KEY, &vid0);
    c.backend.sub_push(1, 90000, 90000, 0, &ac3);
    c.backend.sub_push(0, 180000, 180000, AV_PKT_FLAG_KEY, &vid0);
    c.backend.sub_push(0, 270000, 270000, 0, &vid0);
    c.backend.sub_push(1, 270000, 270000, 0, &ac3[..100]);
    c.backend.sub_push(3, 270000, 270000, 0, &vid0);

    for i in 0..64 {
        let mut pkt = AVPacket::new(&[]);
        let ret = dvdvideo_read_packet(&mut s, &mut c, &mut pkt);
        if ret >= 0 {
            let n = pkt.size().min(16);
            out!("PKT {} ret {} stream_index {} pts {} dts {} size {} flags 0x{:x} data {}",
                 i, ret, pkt.stream_index, pkt.pts, pkt.dts, pkt.size(), pkt.flags, hex(&pkt.data()[..n]));
        } else {
            out!("PKT {} ret {}", i, ret);
        }
        if ret == FFERROR_REDO {
            continue;
        }
        if ret < 0 {
            break;
        }
    }
    let _ = dvdvideo_close(&mut s, &mut c);
}

fn test_read_seek() {
    out!("== READ_SEEK ==");
    let (mut s, mut c) = ctx_init();
    let (vmg, vts) = build_title_ifo();
    set_backend_ifo(&mut c, vmg, vts);
    c.backend.chapter_times = vec![0, 90000, 180000];
    c.backend.chapter_duration = 270000;
    c.backend.nb_chapters = 3;

    let ret = dvdvideo_read_header(&mut s, &mut c);
    out!("HEADER ret {}", ret);
    if ret < 0 {
        return;
    }

    c.backend.has_nav = true;
    c.backend.pci = Pci::default();
    c.backend.dsi = Dsi::default();
    c.backend.pci.pci_gi.vobu_s_ptm = 90000;
    c.backend.pci.pci_gi.vobu_e_ptm = 180000;

    let ret = dvdvideo_read_seek(&mut s, &mut c, -1, 90000, 0);
    out!("SEEK 0 ret {} nav_pts {} ptm_offset {} in_pgc {} in_ps {} is_seeking {} nb_vobu_skip {} play_started {} pts_offset {} first_pts {} subdemux_reset {}",
         ret, c.play_state.nav_pts, c.play_state.ptm_offset, c.play_state.in_pgc,
         c.play_state.in_ps, c.play_state.is_seeking, c.play_state.nb_vobu_skip,
         c.play_started as i32, c.pts_offset, c.first_pts, c.subdemux_reset as i32);
    let ret = dvdvideo_read_seek(&mut s, &mut c, -1, 90000, AVSEEK_FLAG_BYTE);
    out!("SEEK 1 ret {}", ret);
    let ret = dvdvideo_read_seek(&mut s, &mut c, -1, -1, 0);
    out!("SEEK 2 ret {}", ret);
    c.opt_menu = 1;
    let ret = dvdvideo_read_seek(&mut s, &mut c, -1, 90000, 0);
    out!("SEEK 3 ret {}", ret);
    c.opt_menu = 0;
    c.opt_chapter_start = 2;
    let ret = dvdvideo_read_seek(&mut s, &mut c, -1, 90000, 0);
    out!("SEEK 4 ret {}", ret);
    c.opt_chapter_start = 1;
    c.backend.time_search_ok = false;
    let ret = dvdvideo_read_seek(&mut s, &mut c, -1, 90000, 0);
    out!("SEEK 5 ret {}", ret);
    c.backend.time_search_ok = true;
    c.nb_angles = 2;
    let ret = dvdvideo_read_seek(&mut s, &mut c, -1, 90000, 0);
    out!("SEEK 6 ret {} nb_vobu_skip {}", ret, c.play_state.nb_vobu_skip);
    c.nb_angles = 1;
    let _ = dvdvideo_close(&mut s, &mut c);
}

fn test_chapters_preindex() {
    out!("== CHAPTERS_PREINDEX ==");
    let (mut s, mut c) = ctx_init();
    let (vmg, vts) = build_title_ifo();
    set_backend_ifo(&mut c, vmg, vts);
    c.opt_preindex = 1;
    c.opt_title = 1;
    c.opt_angle = 1;
    c.opt_chapter_start = 1;
    c.opt_chapter_end = 0;
    c.nb_angles = 1;
    c.backend.chapter_times = vec![0, 90000, 180000];
    c.backend.chapter_duration = 270000;
    c.backend.nb_chapters = 3;

    let mut vts_ev = DvdnavVtsChangeEvent::default();
    vts_ev.new_vtsn = 1;
    vts_ev.new_domain = DVD_DOMAIN_VTS_TITLE;
    c.backend.nav_push(DVDNAV_VTS_CHANGE, &vts_ev_to_bytes(vts_ev));
    let mut cell_ev = DvdnavCellChangeEvent::default();
    cell_ev.celln = 1;
    cell_ev.pgn = 1;
    c.backend.nav_push(DVDNAV_CELL_CHANGE, &cell_ev_to_bytes(cell_ev));
    c.backend.nav_push_nav(0, 90000, 0, 100, 1);
    c.backend.nav_push(DVDNAV_BLOCK_OK, &vec![0x5au8; 2048]);
    c.backend.nav_push_nav(90000, 180000, 1, 200, 2);
    c.backend.nav_push(DVDNAV_BLOCK_OK, &vec![0x5au8; 2048]);
    let mut cell_ev2 = DvdnavCellChangeEvent::default();
    cell_ev2.celln = 2;
    cell_ev2.pgn = 2;
    c.backend.nav_push(DVDNAV_CELL_CHANGE, &cell_ev_to_bytes(cell_ev2));
    c.backend.nav_push_nav(180000, 270000, 2, 300, SRI_END_OF_CELL);
    c.backend.nav_push(DVDNAV_BLOCK_OK, &vec![0x5au8; 2048]);
    c.backend.nav_push(DVDNAV_STOP, &[]);

    let ret = dvdvideo_chapters_setup_preindex(&mut s, &mut c);
    out!("PREINDEX ret {}", ret);
    dump_chapters(&s);
    out!("DURATION {}", s.duration);
    let _ = dvdvideo_close(&mut s, &mut c);
}

fn test_error_cases() {
    out!("== ERROR_CASES ==");

    // title not found
    let (mut s, mut c) = ctx_init();
    let (vmg, vts) = build_title_ifo();
    set_backend_ifo(&mut c, vmg, vts);
    c.opt_title = 5;
    out!("ERR title ret {}", dvdvideo_read_header(&mut s, &mut c));
    let _ = dvdvideo_close(&mut s, &mut c);

    // angle not found
    let (mut s, mut c) = ctx_init();
    let (vmg, vts) = build_title_ifo();
    set_backend_ifo(&mut c, vmg, vts);
    c.opt_angle = 5;
    out!("ERR angle ret {}", dvdvideo_read_header(&mut s, &mut c));
    let _ = dvdvideo_close(&mut s, &mut c);

    // chapter range invalid
    let (mut s, mut c) = ctx_init();
    let (vmg, vts) = build_title_ifo();
    set_backend_ifo(&mut c, vmg, vts);
    c.opt_chapter_start = 5;
    out!("ERR chapter ret {}", dvdvideo_read_header(&mut s, &mut c));
    let _ = dvdvideo_close(&mut s, &mut c);

    // menu without pgc
    let (mut s, mut c) = ctx_init();
    let (vmg, vts) = build_menu_ifo();
    set_backend_ifo(&mut c, vmg, vts);
    c.opt_menu = 1;
    c.opt_pgc = 0;
    out!("ERR menu_nopgc ret {}", dvdvideo_read_header(&mut s, &mut c));
    let _ = dvdvideo_close(&mut s, &mut c);

    // menu with region
    let (mut s, mut c) = ctx_init();
    let (vmg, vts) = build_menu_ifo();
    set_backend_ifo(&mut c, vmg, vts);
    c.opt_menu = 1;
    c.opt_pgc = 1;
    c.opt_region = 1;
    out!("ERR menu_region ret {}", dvdvideo_read_header(&mut s, &mut c));
    let _ = dvdvideo_close(&mut s, &mut c);

    // pgc + chapter incompatible
    let (mut s, mut c) = ctx_init();
    let (vmg, vts) = build_title_ifo();
    set_backend_ifo(&mut c, vmg, vts);
    c.opt_pgc = 1;
    c.opt_chapter_start = 2;
    out!("ERR pgc_chapter ret {}", dvdvideo_read_header(&mut s, &mut c));
    let _ = dvdvideo_close(&mut s, &mut c);

    // chapter_end != 0 && chapter_start > chapter_end
    let (mut s, mut c) = ctx_init();
    let (vmg, vts) = build_title_ifo();
    set_backend_ifo(&mut c, vmg, vts);
    c.opt_chapter_start = 3;
    c.opt_chapter_end = 2;
    out!("ERR chapter_range ret {}", dvdvideo_read_header(&mut s, &mut c));
    let _ = dvdvideo_close(&mut s, &mut c);

    // default title
    let (mut s, mut c) = ctx_init();
    let (vmg, vts) = build_title_ifo();
    set_backend_ifo(&mut c, vmg, vts);
    c.backend.chapter_times = vec![0, 90000, 180000];
    c.backend.chapter_duration = 270000;
    c.backend.nb_chapters = 3;
    c.opt_title = 0;
    let ret = dvdvideo_read_header(&mut s, &mut c);
    out!("ERR default_title ret {} opt_title {}", ret, c.opt_title);
    let _ = dvdvideo_close(&mut s, &mut c);
}

// ---------------------------------------------------------------------------
// harness
// ---------------------------------------------------------------------------

#[test]
fn oracle_raw_dvdvideodec() {
    test_options();
    test_analyze();
    test_promising();
    test_play_next_ps_block();
    test_menu_next_ps_block();
    test_read_header_title();
    test_read_header_menu();
    test_read_packet();
    test_read_seek();
    test_chapters_preindex();
    test_error_cases();
    out!("DONE");

    let got = OUT.with(|o| o.borrow().join("\n"));
    let fixture_path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/oracle_raw_dvdvideodec/fixture.txt"
    );
    let want = std::fs::read_to_string(fixture_path)
        .unwrap_or_else(|e| panic!("{fixture_path}: {e}"));
    let want = want.trim_end_matches('\n');

    if got != want {
        let got_lines: Vec<&str> = got.lines().collect();
        let want_lines: Vec<&str> = want.lines().collect();
        let mut diff = String::new();
        for i in 0..got_lines.len().max(want_lines.len()) {
            let g = got_lines.get(i).copied().unwrap_or("<missing>");
            let w = want_lines.get(i).copied().unwrap_or("<missing>");
            if g != w {
                diff.push_str(&format!("line {}:\n  want: {w}\n  got:  {g}\n", i + 1));
            }
        }
        panic!("oracle mismatch:\n{diff}");
    }
}
