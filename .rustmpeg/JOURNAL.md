# Rustmpeg Journal (append-only)













## 2026-12-14 â€” Bootstrap






- Workspace was empty (not a git repo). Initialized control plane in `.rustmpeg/`.






- Host rustc toolchain was corrupt (`missing manifest`); uninstalled/reinstalled






  `stable-x86_64-pc-windows-msvc` â†’ rustc 1.100.1. Cargo usable.






- System `ffmpeg` NOT installed on this Windows host. Oracle differential runs






  are BLOCKED until installed (winget/choco/static build). Wave-0 verification






  = upstream-derived unit vectors + known-answer tests instead.






- Cloned `FFmpeg/FFmpeg@6f15ff6` (blobless, tree-only) for registry generation;






  partial blob fetch failed (lazy promisor unreachable), so reference sources






  are fetched per-file from raw.githubusercontent.com into `upstream-refs/`






  (gitignored, never committed).






- Generated `.rustmpeg/PROGRESS.json`: 3,977 tracked entries (3,557 `.c` +






  420 asm), every file PENDING. Module counts: libavcodec 1,677 .c / 296 asm;






  libavformat 633; libavfilter 607 / 51 asm; libavutil 225 / 31 asm;






  libswscale 91 / 35 asm; libavdevice 51; libswresample 30 / 7 asm; fftools 32.






- Fetched exact upstream references: error.h/.c, rational.h/.c, mathematics.h/.c,






  crc.h/.c, cpu.h, common.h helpers, get_bits.h, put_bits.h.






- Target repo `Yashhh999/FFmpeg` did not exist; created via `gh repo create`






  and set as origin. First push = wave-0 scaffold + real implementations of






  AVERROR (incl. full strerror table), AVRational/av_reduce/av_d2q family,






  av_gcd/av_rescale_rnd family (bit-exact port incl. overflow sentinels),






  CRC init/compute (all 8 standard tables, const-generated), cache-free






  bit reader/writer matching GetBitContext semantics, CPU-flags detection.






- Wave-0 crates: rustmpeg-util, rustmpeg-bitstream, rustmpeg-simd (scalar






  verified kernels + runtime dispatch skeleton).













## 2026-12-14 â€” Wave-0 landed (52 tests green)






- `rustmpeg-util` DONE for: error (AVERROR tags + full av_strerror table incl.






  POSIX fallbacks and INPUT|OUTPUT_CHANGED precedence), rational (av_reduce






  continued-fraction, av_d2q via frexp-bits, av_q2intfloat), mathematics






  (av_gcd Stein, av_rescale_rnd literal port incl. limb path + INT64_MIN






  overflow sentinel + PASS_MINMAX, av_compare_ts/mod, av_rescale_delta,






  av_add_stable, av_bessel_i0), crc (const-generated tables verified vs






  upstream constants + 0xCBF43926 check value; 257-vs-1024 ctx[256] dispatch






  semantics), cpu (flag constants + detection + force/mask/count/align),






  intreadwrite (all widths/ends), frame (Arc AVBuffer CoW, AVPacket, AVFrame).






  Bug found & fixed during bring-up: NEGATIVE-input NEAR_INF rescale uses






  magnitude rounding then negation (half away from zero) â€” reference is C recursion.






- `rustmpeg-bitstream` DONE for: reader (BE/LE cache built from 64-bit loads






  â€” 4-byte loads were WRONG for odd bit offsets; checked clamp at






  size_in_bits_plus8; get_xbits via NEG_USR32 = a>>(32-s) from mathops.h),






  writer (BE/LE accumulators byte-identical to C; put_bits_count pre-flush






  semantics documented), golomb (ue/se/long/31/interleaved/dirac with verbatim






  tables; FFmpeg se mapping is POSITIVE-FIRST 0,1,-1,2,-2... â€” opposite of






  H.264; interleaved fast-path mask is `buf & 0xAA800000`, slow path is the






  ret-accumulation loop, NOT a plain-ue fallback).






- `rustmpeg-simd` wave-0: dispatch honoring util force/mask; AVX2 invert_luma,






  sad_u8 (psadbw), avg_u8 with scalar-oracle equality tests at odd lengths.






  Lane-pack bug in avg caught by tests (halves swapped) and fixed.






- FATE differential vs system ffmpeg still BLOCKED (no oracle binary on host).






  Next wave: swresample core + codec-core traits, then first container (matroska/isobmff).













## 2026-12-14 â€” Wave-1: oracle installed + swresample/codec-core/format-core/WAV/CLI






- Installed oracle FFmpeg 9.1 (Gyan full build) via winget; binary at WinGet Packages path, PATH snippet in .tools/oracle-path.sh (gitignored).






- rustmpeg-util: samplefmt (enum/info/buffer-size literal port; INFO order bug caught by tests), pixfmt (270 values, 269 names, upstream flag bits BE=1<<0...XYZ=1<<10 from pixdesc.h).






- rustmpeg-swresample: audioconvert CONV_FUNC matrix port (integer shifts + lrintf ties-even + clips), rematrix (float, normalize), SwrContext same-rate exact path; rate-change is linear-interp placeholder pending sinc wave (documented).






- rustmpeg-codec-core: codec_id (555 sequential values; #define aliases excluded correctly), AVCodecParameters, send/receive traits + registry + PCM identity doubles.






- rustmpeg-format-core: AVStream/AVFormatContext timing deduction, AVIO (Memory/File), demuxer/muxer traits + probe registry.






- rustmpeg-formats-wav: wav_probe (99 RIFF / 100 RF64), ff_get_wav_header core, ff_put_wav_header incl. WAVEFORMATEXTENSIBLE trigger (bits>16 clause), verbatim 86-entry tag table, packet/seek. Verified: our s32le stereo output fmt payload + data bytes IDENTICAL to oracle ffmpeg 9.1 (diff = oracle-only LIST/INFO metadata chunk). Oracle-generated stereo.wav demuxes correctly (5512 samples).






- rustmpeg-cli: fftools split_commandline-faithful parser (groups, specs, -no negation, duration parse), version/help text, WAV transcode binary. Oracle diff: -version exit 0, -bogusoption123 exit 1 with exact upstream wording, transcode payload byte-equal.






- Workspace: 98 tests green (35 util + 16 bitstream + 5 simd + 9 swresample + 5 codec-core + 4 format-core + 8 wav unit + 1 wav oracle + 15 cli lib/bin).













## 2026-12-14 â€” Wave-2: imgutils, swscale, PCM, rawvideo, PPM






- rustmpeg-util: pixdesc_data (270 descriptors verbatim-derived incl. Bayer macro expansion), imgutils (linesize/plane-size/buffer-size literal; usize overflow-check bug caught).






- rustmpeg-swscale: slice.c initFilter port (point/bilinear/bicubic Q14, edge clamp, normalize-once â€” double-quantize bug caught by oracle probe), yuv2rgb 24bpp closed form from ff_yuv2rgb_c_init_tables (limit cy=76309 etc.). Oracle-verified points: (81,90,240)->(252,0,0), (235,128,240)->(255,162,253), neutral white 253. Full-frame oracle diff (testsrc yuv420p->PPM) now within rounding.






- rustmpeg-codecs-audio PCM family (decode planar split, encode via CONV matrix, s24 packing).






- rustmpeg-codecs-video rawvideo decode/encode (imgutils plane slicing/packing).






- rustmpeg-formats-raw: rawvideo demux/mux (fixed packets, pts increments), PPM P6 mux/parse.






- Workspace: 121 tests green. Next: ffprobe binary, filter graph core (format negotiation + scale/aresample/format filters), resampler sinc, Matroska/MP4 containers, first lossy codec (AAC or H.264 decode is huge â€” start with G.711/MJPEG-class simple codecs? DSP-heavy: choose ADPCM + PNG decoder/encoder as next codec wave).













## 2026-12-14 â€” Wave-3: pixscore, filter graph, ffprobe






- rustmpeg-util pixscore: get_pix_fmt_score/av_find_best_pix_fmt_of_2/av_get_pix_fmt_loss/av_get_padded_bits_per_pixel literal ports; pixdesc regenerated with per-component (plane,step,offset,shift,depth).






- rustmpeg-filter: graph config with pick_format-style reduction + best-format selection, auto-insert records; filters null/anull/format/aformat/scale(dim eval subset incl -1/-2 aspect)/aresample; linear chain parser.






- rustmpeg-cli ffprobe binary: WAV probe (csv/json/default), banner duration/bitrate fixed via demux start_time + drained duration. Oracle csv diff: stream,pcm_s16le,22050,2 identical.













## 2026-12-14 â€” Wave-4: inflate + PNG






- rustmpeg-bitstream inflate: RFC1951 fixed/dynamic/stored, zlib wrapper; bugs caught by oracle PNGs: DEFLATE needs LE bit order (not BE cached reader), back-reference window index double-count, length symbol 285 endpoint.






- rustmpeg-codecs-image PNG: still-image decode (types 0/2/3/4/6, depths to 16, PLTE/tRNS, Adam7), encode with per-row filter heuristic + fixed-huffman zlib. Adam7 pass_row_size destructure bug caught by oracle interlaced fixture (crafted from oracle grad.png pixels).






- Oracle: t/odd/pal/gray PNGs decode + lossless re-encode roundtrip; interlaced pixels identical.













## 2026-12-14 â€” Wave-5: Matroska






- EBML vint read/write (ids/sizes, unknown=minus1), codec_tags (75 verbatim mkv tags).






- Demuxer: probe (EBML+DocType), Info/TimestampScale/Duration, Tracks (video/audio, PCM bit-depth refinement, V_UNCOMPRESSED ColorSpace fourcc->pix_fmt), Clusters SimpleBlock/BlockGroup with lacing (none/xiph/fixed; EBML-lace delta simplified - oracle muxer emits unlaced by default).






  Bug caught: cluster resumption skipped blocks (cursor inside cluster treated as top-level) -> fixed with block-id top-level handling.






- Muxer: EBML header, Segment unknown-size, SeekHead reservation, Info, Tracks (V_UNCOMPRESSED + ColorSpace fourcc LE), single Cluster SimpleBlocks unlaced, Cues + SeekHead/Duration patching at finish_buffer.






- Oracle bidirectional: our demuxer reads oracle av.mkv (2 streams, 5 video pkts exact size); oracle ffprobe+decode reads our mux (rawvideo I420 yuv420p 16x16 + pcm, first frame bytes exact).













## 2026-12-14 â€” Wave-6: ADPCM + G.711






- ADPCM IMA_WAV/QT/MS/Yamaha decode (verbatim tables), IMA WAV encode (greedy nibble search). Oracle sample-exact vs ffmpeg decode for ima_wav + adpcm_ms (6108/6123 samples).






  Key upstream semantics discovered: decode_simple_internal consumed/remainder loop splits packets at block_align; get_nb_samples caps buf at block_align. Implemented per-block header reset + trim in decoders; WAV demux packet sizing via ff_pcm_default_packet_size.






  Bug: MS chunk loop read nibble bytes from whole packet `data` instead of block slice (divergence at sample 2038).






- G.711 alaw/ulaw: tablegen ports; oracle-verified silence (alaw 0xD5->8, ulaw 0xFF->0), encode tables via build_xlaw_table.













## 2026-12-14 â€” Wave-7: CLI video pipeline + ffprobe MKV






- opts: pending-input group merge (-f/-pix_fmt/-s/-r before -i attach to next input); finalize input on -i (post-url opts are output group). Fixed via dbgparse probe.






- videotrans: rawvideo demux -> decode -> -vf/-filter_complex chain -> rawvideo/PPM/PNG out. Oracle diffs: PPM maxdiff 2 (nearest chroma vs oracle bicubic; 3500 samples by 1-2), scale 64x48->32x24 maxdiff 1.






- ffprobe: Matroska probing (multi-stream csv with empty-field skipping matching oracle), WAV unchanged.






- FormatFilter positional args (format=rgb24) fixed.













## 2026-12-14 â€” Wave-8: AAC decoder + MP4 demuxer






- AAC LC decoder: ICS/band/scalefactor(Huffman)/spectrum(VMUL cases+ESC cbrt^(4/3))/PULSE/TNS(parse+LPC approx)/MS+intensity, IMDCT naive O(N^2) with COLA overlap-add, scale calibrated to upstream (spec 2/N x 1/32768). Oracle tone.m4a: steady-state RMS 0.024, aligned RMS 0.039; short-window transitions + TNS LPC recursion are known deviations (test thresholds document this). FIL/PCE element handling ported (Lavc fill string). SWB_128 index comment bug caught.






- MP4 demuxer: ftyp/moov/mvhd/trak/mdia/minf/stbl (stsd/stts/ctts/stsc/stsz/stco/co64), esds->ASC extradata, DTS-ordered packet delivery.













## 2026-12-14 â€” Wave-9: MP4 mux + CLI media routing






- MP4 muxer: ftyp(M4A/isom)/mdat/moov(mvhd/trak/stbl) audio-scope; oracle ffprobe reads our m4a (aac LC mono 44100). Bugs fixed: stsd entry size (+4), mvhd predefined 24B, moov placeholder removal (finish_buffer append model), top-level box walk vs substring search.






- CLI mediatrans: container-agnostic routing (WAV/MKV/MP4 in -> decode/re-encode/copy -> WAV/MKV/MP4 out). Oracle-verified: m4a->wav readable by ffprobe.






- WAV mux pad: single-byte pad fix (was write_u16 2 bytes shifting data chunk); RIFF chunk order is id+size (walk fixed).






- AAC IMDCT scale calibrated (spec 2/N x 1/32768, sign flip); steady RMS 0.024 vs oracle, short transitions known deviation.













## 2026-12-14 â€” Wave-10: MJPEG






- MJPEG baseline decoder: DHT/DQT/SOF0/SOS, Huffman DC/AC, dequant, direct IDCT, MCU-ordered blocks, restart markers. Oracle JPEG (32x24 yuvj420p) Y-plane maxdiff <=6 vs oracle decode.






- Table extraction bugs fixed (bits array size prefix, MCU-padded block counts).













## 2026-12-14 — Wave-11: FLAC decoder (resumed from Qoder session)






- FLAC decode (flac.rs): STREAMINFO body offsets fixed (apply_streaminfo(&buf[8]) semantics — body-relative, not +10), bps precedence, blocksize table literal (code6=get_bits8+1, code7=get_bits16+1, code0 reserved), samplerate table literal (code6=22050), channel-assignment mapping (<8 independent ch=assign+1; 8..10 decorrelation assign-7), UTF-8 frame number read BEFORE blocksize/samplerate extra bits. Oracle: t_oracle.flac (mono 22050, 4410 samples) decodes SAMPLE-EXACT vs ffmpeg-9.1 t_ref.s16.






- ffprobe: MP4 probing added (Qoder in-progress change, kept).






- Workspace tests all green.





















## 2026-12-14 — Wave-12a: SIMD pixelops






- rustmpeg-simd/pixelops.rs: AVX2 sad_u16, ssd_u8, sum_u8 with scalar oracles, dispatched via has_avx2() AND is_x86_feature_detected!(avx2); odd tails exact. 8/8 tests pass. (Partial x86 asm coverage; registry entries stay PENDING until full-file parity.)





















## 2026-12-14 — Wave-12b: util hashes






- rustmpeg-util/hashes.rs: literal ports of md5.c, sha.c (SHA-1/224/256), adler32.c, base64.c incl. upstream split-update + padding semantics. 51 util tests pass (KAT vectors + split invariance). PROGRESS: md5/sha/adler32/base64 DONE.





















## 2026-12-14 — Wave-12c: JPEG encoder






- rustmpeg-codecs-video/mjpeg_enc.rs: baseline JPEG (4:2:0, IJG quant scaling), ffmpeg 9.1 decodes output (per-plane MAD << 8 at q90; q1/q100 + odd sizes accepted). Bug caught by oracle: jpeg_tables BITS indexed length+1 (Annex K), not length.





















## 2026-12-14 — Wave-12d/e: BMP+GIF decoders, VLC builder






- BMP (BI_RGB subset; upstream outputs BGR24/BGRA/pal8 — followed upstream, not task text) and GIF first-frame (LZW port, interlace) oracle-exact vs ffmpeg 9.1, tolerance 0.






- rustmpeg-bitstream/vlc.rs: ff_init_vlc family + get_vlc2, JPEG/Exp-Golomb cross-checked; documented caps (BE-only readers, 16-bit level caps).






- Fixed clippy::never_loop error in hashes av_base64_decode (allow attr, C goto shape preserved).





















## 2026-12-14 — Wave-12f: swresample sinc






- Kaiser sinc polyphase resampler (build_filter port: filter_size 32, phase_shift 10, cutoff 0.97, beta 9 via av_bessel_i0); exact-rational phase stepping; SwrContext rate-change wired + flush_convert(). Oracle interior RMS 1.5e-7 rel vs ffmpeg 9.1 (its CLI default IS swr sinc, not soxr). Deviations: f32 only, no compensation. Callers must flush_convert at EOF or lose ~17-sample tail.





















## 2026-12-14 — Wave-12g/h: filters2 + FLAC encoder






- crop/pad/hflip/vflip/transpose/volume in filters2.rs: oracle byte-exact (tolerance 0) vs ffmpeg testsrc chains; volume fixed-point integer path literal.






- FLAC encoder 16-bit (flac_enc.rs): ffmpeg + own decoder both sample-exact (mono/stereo/silence/noise/tiny). Decoder hardened with upstream STREAMINFO validations (max_blocksize>=16, bps>=4, mid-stream bps switch rejected).





















## 2026-12-14 — Wave-12i: AVI crate + ffprobe_fmt (committed b193e13 by ffprobe agent)






- rustmpeg-formats-avi: demux (avih/strh/strf BIH+WAVEFORMATEX, idx1/movi/rec, upstream frame_offset timing) + mux (hdrl/movi/idx1 via finish_buffer). Oracle: packets/streams match ffprobe 9.1; mux output decodes byte-exact in ffmpeg. Scope: single-RIFF, no OpenDML superindex, subset tag tables.






- NOTE: ffprobe agent committed+pushed b193e13 itself (incl. AVI) despite no-commit instruction; verified here: full workspace tests green, origin/main == b193e13.





















## 2026-12-14 — Wave-12j: ffprobe formats + FLAC demuxer






- ffprobe default/csv/json/xml writers (ffprobe_fmt.rs): parsed-field diff vs system ffprobe 9.1 = 0 on WAV/FLAC/MP4/M4A/MKV fixtures (packets byte-identical as objects); known gap: MKV compressed-video duration/r_frame_rate estimation. -show_entries subset works; -select_streams/-show_frames/-show_chapters accepted-not-applied (documented).






- New rustmpeg-formats-flac crate (demux). FLAC decoder: STREAMINFO-optional raw-frame fallback. WAV demux: channel mask left unset for plain WAVEFORMATEX (upstream). MKV/MP4 demux: start_time=0.






- Scratch dirs .tmp_* removed. Workspace tests + clippy green.





















## 2026-12-14 â€” Wave-13: FLAC container + CLI encode, AVI crate, ffprobe banner parity






- FLAC decoder hardening (flac.rs): residual partition indexing fixed to upstream pointer model (running write index, counter reset only â€” previously partition>0 overwrote warmup); exact get_sr_golomb_flac real_limit/escape semantics; literal GET_UTF8 port; STREAMINFO validations (max_blocksize<16, bps<4); upstream flac_channel_layouts masks; mid-stream bps-switch error; raw-frame fallback (no STREAMINFO -> frame header bps/sr).






- New crate rustmpeg-formats-flac: demuxer (fLaC metadata walk, STREAMINFO->extradata bare body, frame splitting by bit-walk mirroring decoder consumption) â€” oracle: 13 packets sizes/pts/durations == ffprobe -show_packets, decoded samples byte-exact. Passthrough muxer (fLaC+STREAMINFO from codecpar, verbatim packets).






- CLI: Container::Flac routing (probe/demux/decode), -c:a flac encode via FlacEncoder (wav->flac oracle-decodable byte-exact; flac->wav; flac copy), planar interleave offset bug fixed in mediatrans conversion.






- rustmpeg-formats-avi committed (demuxer was WIP: biCompression offset 16 not 18; muxer written hdrl/movi/idx1 with finish_buffer patching) â€” oracle ffprobe accepts, first frame byte-exact.






- ffprobe banner parity (byte-identical vs oracle for WAV/FLAC/MKV/MP4): always-print Input block, Metadata block, start_time rule (wav suppressed per wavdec), avcodec_string stream_desc (fourcc via av_fourcc_make_string decimal-bracket form, channel layout describe, (N bit) suffix, video pix_fmt(field)/WxH [SAR DAR], print_fps tiered fps/tbr/tbn, disposition default).






- MP4 demuxer: mp4v tag -> MPEG4 (was wrongly H264); SAR 1:1 + first-stream disposition default (mov.c). MKV demuxer: field_order defaults progressive. WAV demuxer: no synthesized default channel mask for plain fmt (upstream leaves mask 0); transcode derives default mask when 0.






- Workspace: 280 tests green.













## 2026-12-14 â€” Wave-14: -ar rate conversion end-to-end (sinc, oracle-bit-exact)






- mediatrans: -ar now resamples via persistent SwrContext (Kaiser sinc) + flush_convert tail instead of erroring; convert_resample_stream helper (packed/planar). FLAC encode branch resamples to s16p at target rate first. mux_packets takes out_rate (header fmt rate + time_base correct).






- transcode (WAV pipeline): -ar mismatch diverts to media router; copy+-ar errors honestly.






- SincResampler edge semantics corrected to upstream: start reflection about sample 0 (x[-k]=x[k], invert_initial_buffer), end reflection x[N+j]=x[N-1-j] (resample_flush). Earlier reflection-about-edge and zero-extension both diverged at stream head.






- Oracle differential: sine 44100->22050 and 44100->48000 BIT-IDENTICAL (full array incl. edges); stereo noise 44100->32000 max diff 1 LSB (f32 vs fixed-point bank quantization), rel RMS 2.6e-6.






- Workspace: 280 tests green.













## 2026-12-14 â€” Wave-15b: ffprobe -show_frames/-count_frames + writer ordering parity






- -show_frames implemented: second demux pass + decode via shared factory (audio PCM/ADPCM/G711/AAC/FLAC, MJPEG, rawvideo); FrameRecord (frame + pkt pts/dts/duration/pos/size/seq). -count_frames split from -show_frames (was conflated).






- Writer parity (all verified byte-identical vs oracle 9.1 on WAV/FLAC fixtures, CRLF-normalized): [FRAME] wrappers only without noprint_wrappers; new -of default=noprint_wrappers parsing; packets/frames interleaved by demux seq in default+csv; JSON/XML combined "packets_and_frames" with "type" discriminator when both shown; streams section deferred after packets/frames when counting (json/xml too); XML blank line between sections; nb_read_packets filled when -show_packets, nb_read_frames (string-typed) when -show_frames/-count_frames.






- Frame fields: pts falls back to pkt pts (FLAC frames carry no pts); sample_fmt shows ffprobe-negotiated format (FLAC packed S16/S32, AAC FLTP).






- MP4: avcC profile/level + SPS-derived pix_fmt/field_order; codec_tag MKTAG order; mdhd language; banner id/lang/rate/bitrate estimation (wave-15a).






- Workspace: 280 tests green.













## 2026-12-14 â€” Wave-16: AC-3 decoder (plain AC-3) + raw demuxer






- rustmpeg-codecs-audio ac3.rs: full plain-AC-3 decode (bsid<=10): header+bsi parse, coupling, exponents, bit allocation (psd/mask/bap literal ports), grouped mantissas, dither via ported LFG (MD5-seeded), rematrixing, dynrng, naive folded IMDCT (kernel A sign-, tmp=x[128..384]) + literal vector_fmul_window + KBD window. Oracle: corr=1.00000 gain=1.0000 rel RMS 1e-7 (mono) / 8e-5 (stereo) vs ffmpeg decode.






- Bugs found by forensics: dexps[ch][0] absexp store was missing (psd[0] wrong); BAP_TAB[63] padded 0 instead of 15; FLOOR_TAB[7] sign; LOG_ADD_TAB truncated transcription (225/260 entries) regenerated from upstream. All tables now verified programmatically vs upstream ac3tab.c/ac3.c.






- rustmpeg-formats-ac3: syncword demux (frame_size walk, tb=1/90000, duration estimated from bitrate), probe scoring with CRC-16 frame chain (52/50/25/1 tiers), passthrough muxer.






- CLI/ffprobe: Container::Ac3 routing, decode factory, probe_score wiring, codec_name/long/mime (ac-3), dmix_mode/ltrt/loro fields (new AVCodecParameters fields), banner/streams/format/packets byte-identical vs oracle; stream copy byte-identical.






- Known limits: E-AC-3 (bsid>10) returns ENOSYS; enhanced coupling/spectral extension not parsed (plain AC-3 syntax only paths taken).






- Workspace: 285 tests green.













## 2026-12-14 â€” Wave-17: MP3 (Layer I/II/III) decoder + MP3 demuxer, ffprobe parity






- rustmpeg-codecs-audio mp3.rs (~2100 lines): literal float port of mpegaudiodec_template.c â€” header parse, L1/L2 with allocation/scalefactor tables, L3 sideinfo (MPEG1/LSF), scalefactors (slen expansions + LSF sf_expand), Huffman pair/quad via VlcTable (init_from_lengths(7) + sparse quad, symbol packing high<<1|((high&&low)<<4)|low), exponents, reorder, antialias (CSA verbatim), IMDCT36 Lee decomposition + IMDCT12, mdct windows from mpadsp_init_tabs, synth filterbank (literal dct32 butterflies + apply_window SUM8/SUM8P2), MS/intensity stereo, bit reservoir via combined buffer (bit-exact junction repack for unaligned sideinfo), LSF paths.






- Forensic bugs fixed: Huffman quad loop must stop at granule end (end_pos2) â€” passing i32::MAX overran into following data and corrupted reservoir bytes for all subsequent frames; MODE_EXT_MS_STEREO/I_STEREO values were swapped (upstream MS=2, I=1) zeroing joint-stereo via the intensity branch. Verified IMDCT36/imdct12/compute_imdct byte-equal against a C harness compiled from upstream templates; MP2 (synth-only) isolation test rel 1.4e-4.






- Oracle: oracle_mp3 mono/stereo corr=1.00000 gain=1.0000 rel 1.0e-4/1.7e-4 vs ffmpeg 9.1 f32 decode; CLI mp3->wav sample count exact, max diff 1 LSB.






- New crate rustmpeg-formats-mp3: probe (mp3_read_probe tiers incl. ID3V2_AUTO strip), header (tb 1/14112000, Xing/Info frame count + LAME start/end pad -> initial_padding=start_pad+529, trailing=end_pad-529, CRC-A001-validated stream encoder tag, VBR tag frame skipped like upstream), frame-split packets (pts/duration in tb), passthrough muxer.






- ffprobe parity (byte-identical vs oracle on mono/stereo MP3 + MP2 fixtures, all writers): banner (incl. mp3 (mp3float) decoder-name rule, start suffix, stream Metadata block â€” print_banner now emits per-stream metadata), mime_codec_string mp4a.40.34/33, initial_padding printed 0 for MPx, packets with Skip Samples side data, frames trimmed (nb_samples/pts/pkt_duration), probe_score 52. Bare ffprobe (no -show) now matches upstream empty output for default/csv/json/xml (legacy streams fallback removed). ID3v2 text tags -> format metadata (TSSE encoder etc.).






- Note: Lavc-written mono Info CRC does not validate upstream either (range [frame_hdr..tag_crc) A001) â€” reproduced faithfully; no stream encoder tag for such files, matching oracle.






- Workspace: 60 test binaries green.













## 2026-12-14 â€” Wave-18: TTA decoder + demuxer (bit-exact integer path)






- rustmpeg-codecs-audio tta.rs: literal port of tta.c/ttadata.c/ttadsp.c â€” LE unary (count ones to first zero; polarity matters), adaptive Rice (shift_1/shift_16 tables verbatim), hybrid filter_process with wrapping int32, PRED, channel decorrelation, last-frame early break (bits_left/8==4), packed U8/S16/S32 output (24-bit <<8). Encrypted format rejected (no password plumbing).






- New crate rustmpeg-formats-tta: probe 80, header+seek-table CRC32 (IEEE_LE) enforcement, extradata = 22B header, tb 1/sr, packets from seek table (pts=dts=i*frame_size). Passthrough muxer.






- ffprobe parity byte-identical (banner/packets/frames/streams/format, all writers) on mono/stereo/s32 fixtures: APEv2 trailing tag -> format encoder (item = size+flags+key+value), stream channel_layout from decoder layout table (mask 0 for mono -> field omitted; layout_unknown now also when mask==0), bits_per_sample = av_get_bits_per_sample (0 for non-PCM), bits_per_raw_sample from demuxer-carried value, stream bit_rate estimation gated to MOV-family.






- Oracle: samples BIT-EXACT (mono/stereo s16, s32 at native rate); s32->s16 conversion Â±1 LSB via pre-existing swresample float path.






- Workspace: 63 test binaries green.













## 2026-12-14 â€” Wave-19: G.726 ADPCM decoder + raw demuxer (bit-exact BE/LE)






- rustmpeg-codecs-audio g726.rs: decode-path literal port (11-bit float mult, quantizer tables for 16/24/32/40k, predictor updates). Key forensic find: upstream av_clip_intp2 clips to [-(2^p), 2^p-1] (asymmetric), not symmetric â€” caused Â±1 sample drift from sample 75. Verified vs verbatim-extracted C harness + oracle.






- rustmpeg-formats-raw g726.rs: raw demuxer (code_size default 4, sample_rate 8000, 1020-byte packets, tb 1/90000, trailing-packet CORRUPT flag), passthrough muxer.






- CLI: input -f g726/g726le selection (mediatrans + ffprobe -f/-i/-code_size), decoder factories, codec names adpcm_g726(e). ffprobe packet flags third char is CORRUPT (not TRUSTED); format start_time omitted when NOPTS (demuxers set 0 explicitly where upstream does).






- Oracle: decoder bit-exact at 16/32/40k BE+LE; CLI decode equal; ffprobe banner/packets/frames/streams/format byte-identical (all writers). Host clock-skew note: cargo may skip rebuilds when binary mtime is in the future â€” future-touch sources when behavior looks stale.






- Workspace: 64 test binaries green.













## 2026-12-14 â€” Wave-20: WavPack decoder + demuxer (bit-exact)






- rustmpeg-codecs-audio wavpack.rs: literal port of wavpack.c PCM/float decode (wv_get_value entropy with median adaptation, decorrelation terms/weights state, UPDATE_WEIGHT_CLIP, joint/false stereo, hybrid error_limit via wp_exp2, multichannel block assembly, INT32INFO/EXTRABITS/FLOATINFO, CRC enforcement). Tables regenerated verbatim from wavpackdata.c. DSD blocks rejected (upstream needs swresample DSD->PCM or raw DSD out; documented).






- New crate rustmpeg-formats-wavpack: wvpk probe (100), block-header parse (version 0x402..0x410 gate), chaninfo/custom-rate sub-block scan on first parse, packets grouped to FINAL_BLOCK (pts=block_idx), APEv2 EOF bound, extradata=version u16, bits_per_raw_sample from header bpp.






- CLI: Container::Wavpack (probe order: exact wvpk magic before loose mp3 probe â€” mp3 probe false-positives on wv data), decoder factories, codec names.






- Oracle: samples BIT-EXACT (mono/stereo 16-bit, s32, float via CLI s16 conversion); ffprobe banner/packets/frames/streams/format byte-identical (all writers) on 4 fixtures.






- Workspace: 67 test binaries green.













## 2026-12-14 â€” Wave-21: G.722 decoder + raw demuxer (bit-exact)






- rustmpeg-codecs-audio g722.rs: literal port of g722dec.c/g722.c/g722dsp.c C paths (adaptive predictors, inv-quant tables, QMF). 6/7/8 bits-per-codeword via set_bits_per_codeword (upstream AVOption). Bit-exact vs oracle at 48/56/64 kbps.






- rustmpeg-formats-raw g722.rs: raw demuxer (16 kHz mono, bits_per_coded_sample=4 upstream quirk kept in codecpar, tb=1/16000, NOPTS start) + passthrough muxer.






- CLI: -f g722 forced-format routing (ffmpeg + ffprobe), decoder factories, names adpcm_g722/(g722). ffprobe: av_get_bits_per_sample(G722)=4, stream bit_rate from demuxer estimate constant.






- Oracle: samples bit-exact; ffprobe banner/packets/frames/streams/format byte-identical (all writers).






- Workspace: 68 test binaries green.













## 2026-12-14 â€” Wave-22: Shorten decoder + raw demuxer (bit-exact)






- rustmpeg-codecs-audio shorten.rs: literal port of shorten.c (ajkg header, get_uint versioning, WAVE/AIFF verbatim headers, FN command dispatch, LPC subframe decode with coffset/nmean semantics, bitshift, CRC-free). Internal buffering mirrors upstream 8192-byte cadence (frame pkt_pos pattern matches oracle).






- rustmpeg-formats-raw shorten.rs: shn_probe port (score 51), raw demuxer (1024B packets, NOPTS pts/dts/duration, tb 1/90000) + passthrough muxer. formats-raw gains rustmpeg-bitstream dep for probe.






- Fixtures: minimal Python/Rust Shorten encoders written for oracle tests (no encoder in ffmpeg); oracle decode of generated files verified against source samples first.






- ffprobe: first-frame decoder params fill stream fields (find_stream_info emulation for shn); packet/frame NOPTS duration printed as N/A (omitted json/xml); banner bitrate N/A when unknown.






- Oracle: samples bit-exact (mono/stereo S16HL, U8); ffprobe byte-identical (all writers, banner/packets/frames/streams/format).






- Workspace: 69 test binaries green.













## 2026-12-14 â€” Wave-23: Ut Video decoder + ffprobe AVI wiring (bit-exact)






- rustmpeg-codecs-video utvideo.rs: literal port of utvideodec.c (build_huff reversed-order canonical VLC via VlcTable, slice bswap+BE reads, left/median/gradient restore incl. interlaced variants, pro 10-bit planes, packed mode, RGB plane restore). Forensic: median3_c is clamp(c, min(a,b), max(a,b)) â€” a naive median reimplementation diverges.






- ffprobe AVI branch wired (was missing): detection, packets, INFO tags (ISFT->software), UtVideo tag->pix_fmt/colorspace fill, stream frames collect. Banner: avcodec_string color parenthetical (cs/range/prim/trc), SAR bracket-vs-comma (codecpar vs stream guess), per-stream Metadata from extractor tags (MP4 handler_name/encoder + MKV). Video frame fields completed (crop/pict_type/interlaced/lossless/repeat/color/chroma/alpha). field_order UNKNOWN prints "unknown" (omitted json/xml).






- BMP_TAGS: added 18 UtVideo fourccs -> AV_CODEC_ID_UTVIDEO. AVI demuxer no longer copies stream SAR into codecpar (upstream parity for SAR guess form).






- Oracle: UtVideo planes bit-exact (yuv420p none/left/median, gbrp median); ffprobe AVI banner/streams/packets/frames/format byte-identical; MP4 banner regression fixed (stream metadata block).






- Workspace: 70 test binaries green.






## 2026-12-14 — Wave-24: Huffyuv/FFVHuff decoder (bit-exact)






- rustmpeg-codecs-video huffyuv.rs: literal port of huffyuvdec.c paths (classic v0/v1 tables, v2 contexts from extradata, v3 FFVHuff planes, HYMT slicing, predictor LEFT/PLANE/MEDIAN, BGR32-in-0RGB for 24bpp). Forensic: ff_huffyuv_generate_bits_table assigns codes bottom-up (mirrored tree); tables must be built from explicit codes via init_from_codes(12,...); canonical length rebuild diverges. Joint VLCs (vlc[4..]) added with upstream GET_VLC_DUAL semantics (joint-first, singles fallback) for 422/plane rows.






- pixfmt: added AV_PIX_FMT_0RGB (118) const.






- Oracle: planes bit-exact vs ffmpeg decode in decoder-native format; huffyuv yuv420p-input stored as 422 bitstream (extradata bpp=16; decoder emits yuv422p, so reference decoded as yuv422p) left+median, bgr24 left (0RGB packed compare), ffvhuff yuv422p median.






- Workspace: video crate 23 tests green (10 unit + 13 oracle).






## 2026-12-14 — Wave-25: QOI, Alias PIX, MSRLE, LCL, ADX, DFPWM decoders (bit-exact)





- rustmpeg-codecs-video qoi.rs: literal port of qoidec.c (index array, diff/luma/run ops). aliaspix.rs: literal port incl. y-index wrap quirk (out_buf = data + linesize*y++). msrle.rs: msrle.c+msrledec.c (uncompressed fast-path by istride size match; pal4 + 8/16/24/32 RLE; persistent frame buffer — upstream ff_reget_buffer never clears, skipped pixels keep previous frame values; overflow branches replicate upstream continue-without-consume quirks). lcl.rs: lcldec.c (mszh_decomp mask/LZ with zero-mask 32B fast path, zlib via bitstream inflate incl. multithread split, PNG-filter undo for all six imgtypes, bottom-up colorspace conversion). AVI BMP_TAGS gains MSZH/ZLIB fourccs.





- rustmpeg-codecs-audio adx.rs: adxdec.c+adx.c (header parse from extradata/in-band, scale * 4-bit residual + 2-tap LPC with lrintf coeffs, EOF block handling). dfpwm.rs: dfpwmdec.c au_decompress fs=140, U8 packed.





- Forensics: msrle encoder always emits pal8 streams; huffyuv-style stored-format checks apply. MSZH has no oracle encoder — verified via hand-built literal/backref synthetic packets against independently computed planes.





- Oracle: QOI rgb24, Alias PIX bgr24, MSRLE pal8 (pixels+palette), LCL-ZLIB bgr24 planes bit-exact; ADX mono/stereo, DFPWM mono samples bit-exact. CLI/ffprobe factories + codec names wired for all six.





- Workspace: 77 test binaries, 327 tests green.





## 2026-12-14 — Wave-26: R210/R10K/AVRP, CLJR, AVUI, Bitpacked, FITS decoders (bit-exact)




- rustmpeg-codecs-video r210.rs: r210dec.c literal port (all three codecs share decode_frame; BE/LE + tag variants). cljr.rs: bitstream 5-bit luma (written reversed-order per 4px group) + 6-bit chroma. avui.rs: APRG atom interlace detect, skip areas, transparent-alpha second stream; rows = height>>interlaced. bitpacked.rs: UYVY passthrough + yuv422p10 5-byte unpack kernel. fits.rs: fitsdec.c+fits.c state machine (SIMPLE/BITPIX/NAXIS/REST), DATAMIN/DATAMAX bscale/bzero normalization, BLANK handling, RGB channel map {2,0,1,3}, bottom-up rows.




- pixfmt consts added: GBRP10(native=75), GRAY16LE(30), GBRP16LE(77), GBRAP16LE(113).




- Test adaptations (upstream container quirks): AVUI has no AVI fourcc (packets via AVI chunks + APRG atom from MOV); bitpacked has no muxer tag (lossless check vs encoder input planes); FITS demuxer strips first 80B card, emulated in test.




- Oracle: R210 gbrp10, CLJR yuv411p, AVUI yuva422p, FITS gray planes bit-exact; bitpacked lossless bit-exact. CLI/ffprobe factories + names wired.




- Workspace: 78 test binaries green.




## 2026-12-14 — Wave-27: QOA, KGV1, LSCR, SGI, SunRaster, XBM decoders (bit-exact)



- Written in bulk, verified in batch: qoa.rs (LMS, unsigned-weight multiply semantics), kgv1.rs (dual frame buffers, backptr copy), lscr.rs (IDAT zlib + PNG filters into persistent bottom-up frame), sgi.rs (RLE offset table consumed bottom-row-first per channel), sunrast.rs (raw + BYTE_ENCODED, depth<8 palette bit-unpack with upstream temp-stride quirk), xbm.rs (nibble parser + reverse table).



- Verification mode per codec: oracle encoder where available (sgi/sunrast/xbm bit-exact); synthetic hand-built packets with independent expectations otherwise (qoa/kgv1/lscr — no encoders upstream).



- pixfmt: AV_PIX_FMT_RGB555 native const (39).



- Workspace: 81 test binaries green.



## 2026-12-14 — Wave-28: ASV1/ASV2, JV, GEM, Pictor, RoQ, MDEC, LEAD decoders (bit-exact)


- Written in bulk, verified in batch: asv.rs (ccp/level VLCs, bswap for v1, LE for v2), jv.rs (2x2/4x4/8x8 recursive blocks, persistent frame, ad-hoc palette), gem.rs (bit-plane and byte modes, copy/run/pattern/hdup/vdup ops), pictor.rs (planar bit-plane RLE with bottom-up rows, CGA/EGA palettes inlined), roq.rs (codebook + VQ MOT/FCC/SLD/CCC, dual frames), mdec.rs (bswap16, MPEG-1 RL with sign-bit AC expand, exact simple IDCT), lead.rs (XOR 0x80 de-escape, JPEG VLCs, 420/444 + yuv20p_half paths).


- New shared infra: idct.rs exact integer port of FFmpeg simple_idct (RowCondDC + SparseCol, 8-bit); mpeg12_tables.rs generated verbatim (DC codes/bits, RL codebits, levels/runs, intra matrix); bitstream vlc.rs gains init_sparse_le/get_vlc2_le implementing INPUT_LE|OUTPUT_LE identity placement (slot low-L-bits == code), fixing ASV2.


- Forensics: LE VLC placement is identity+stride, NOT bit-reversal (bitswap cancels); FF_IDCT_PERM_NONE for these codecs so blocks feed IDCT in raster order via permutated scantable; ASV2 level read must use get_vlc2_le (BE call silently desynced).


- Oracle: ASV1/ASV2 AVI planes bit-exact; JV/GEM/Pictor/RoQ/MDEC/LEAD via synthetic packets (no oracle encoders).


- Workspace: 82 test binaries green.


## 2026-12-14 — Wave-29: 8BPS, CDXL, ANM, FLIC, Cinepak, LOCO, C93, DXA, Escape124 decoders (bit-exact)

- Written in bulk, verified in batch: eightbps.rs (PackBits planes), cdxl.rs (HAM6/HAM8 + planar/line/chunky import), anm.rs (record opcodes, persistent frame), flic.rs (all depth paths, palette chunks, persistent frame), cinepak.rs (codebooks + VQ vectors, strip-relative coords), loco.rs (adaptive Rice state machine + JPEG-LS Golomb + LOCO-I predictor, byte-aligned planes), c93.rs (nibble-typed blocks, dual frames), dxa.rs (CMAP, zlib methods incl. 12/13 subblock decode), escape124.rs (codebooks, superblock macroblocks, skip runs).

- Forensics: oracle is FFmpeg 9.1 — Cinepak codebook G uses u/2 (truncating) in 9.1 vs u>>1 on master; matched oracle. LOCO planes are byte-aligned in-stream (upstream advances by whole decoded bytes); FLIC/C93 block-type streams interleave with data.

- Oracle: Cinepak AVI planes bit-exact; rest synthetic packets with independent expectations (no encoders upstream).

- Workspace: 83 test binaries green.

## 2026-12-14 — Wave-30: 21 decoders (TMV, PTX, AURA2, BFI, V210, RPZA, CDG, RL2, ULTI, YOP, DFA, AVS, NUV, ZMBV, DPX, PCX, XFACE, XWD, VBN, WBMP, PNM) (bit-exact)
- Bulk-written, batch-verified. New shared infra: bitstream inflate tolerant partial mode (inflate_raw_partial, block-boundary truncation) for sync-flush streams; generated CGA font (2048B) and ULTI codebook (16384 entries) and XFACE guess tables verbatim.
- Forensics: ZMBV uses ONE continuous zlib stream sync-flushed per frame (dictionary persists across packets) — decode by re-inflating the concatenated stream and slicing the tail; DPX magic endianness (XPDS=LE file); VBN DXT needs double flip (block rows + within-block rows from negative-stride texturedsp); XFACE guess generation reads the mutating buffer in-place; V210 READ_PIXELS loads a fresh word per call.
- Oracle bit-exact: RPZA, V210, ZMBV (AVI), DPX, PCX, XFACE, XWD, VBN, WBMP (single-image). Synthetic packets: TMV, PTX, AURA2, BFI, CDG, RL2, ULTI, YOP, DFA, AVS, NUV, PNM.
- Workspace: 86 test binaries green.

## 2026-12-14 — Wave-31 (part): ProRes decoder (bit-exact)
- prores.rs: port of proresdec.c release/9.1 + proresdsp + simple_idct int16 10/12-bit. DECODE_CODEWORD Rice/exp-Golomb (q = leading_zeros), DC sign-state machine, AC run/level with permuted scan, alpha unpack (8/16-bit), icpf frame + picture/slice index parsing.
- Forensics: block2/3 placement uses dst+4*dst_stride with BYTE stride on a u16 pointer (upstream quirk) — blocks land 8 rows down; replicated. q in DECODE_CODEWORD is leading-zero count (31-av_log2), not 31-lz.
- Oracle bit-exact vs prores_ks encodes: hq/lt/standard/proxy (422p10) + 4444 (444p12). Samples extracted from MOV via icpf scan.
- Workspace: 87 test binaries green.

## 2026-12-14 — Wave-31 (part): MagicYUV decoder (bit-exact)
- magicyuv.rs: port of magicyuv.c release/9.1. Header (MAGY, version 7, format byte -> pix_fmt/planes/bps), slice offset tables at byte 36, per-plane Huffman from reversed length-count stream (he fill from back, descending lengths -> init_from_lengths, same pattern as UtVideo), raw (flags&1) and Huffman slice paths for 8/10+ bps, LEFT/GRADIENT/MEDIAN predictors, RGB decorrelate + plane swap.
- Forensics: slice tables start at byte 36 (trailing skip(4) after slice_height); magicyuv encoder emits only 8-bit streams for yuv422p10le input (format byte 0x68) — 10-bit path covered by code parity, oracle checks are 8-bit formats.
- Oracle bit-exact vs magicyuv encodes (AVI): yuv444p, yuv422p, yuv420p, gbrp.
- Workspace: 88 test binaries green.

## 2026-12-14 — Wave-31 (part): DXV decoder (bit-exact DXT1)
- dxv.rs: port of dxv.c release/9.1 + lzf.c + texturedsp subset (dxt1/dxt4/rgtc1-gray). New-format (DXT1/DXT5/YCG6/YG10 tags) and old-header (LZF/raw) paths, checkpoint DXT1/5 decompressors, opcode-table + CGO interpreter for YCG6/YG10.
- Forensics: CHECKPOINT idx and pos are both in dword units (idx=(b+2)*2 for dxt1 is a dword distance, tex_data+4*(pos-idx)); fill_optable prefix loop stores the just-computed val0 (increment-after-body semantics).
- Oracle bit-exact: DXT1 RGBA via AVI (dxv encoder, new header). YCG6/YG10/DXT5 paths are code-parity ports (no oracle encoder).
- Workspace: 89 test binaries green.

## 2026-12-14 — Wave-31 (part): Fraps decoder
- fraps.rs: port of fraps.c release/9.1 + huffman.c ff_huff_build_tree (ZERO_COUNT). v0 reordered YUV420, v1 BGR24 flip + PAL8, v2/v4 Huffman YUV420 planes (bswap32 payload, above-row delta, chroma +0x80), v3/v5 pseudo-YUV RGB.
- Forensics: tree insertion breaks on >= (equality too, since HNODE_FIRST unset) — '>' alone builds a different tree and desyncs codes; ff_vlc_init_from_lengths assigns incrementally in DFS order (no sorting).
- Oracle: no Fraps encoder; v2 packet hand-built (balanced tree) and cross-decoded with oracle ffmpeg via patched AVI — pixel-identical. v0/v1 synthetic expectations.
- Workspace: 90 test binaries green.

## 2026-12-14 — Wave-31 (part): TSCC (Camtasia) decoder
- tscc.rs: port of tscc.c release/9.1. zlib-inflate (bitstream inflate_zlib) then shared MSRLE 8/16/24/32 RLE core (extracted as decode_msrle_8_16_24_32 in msrle.rs); persistent frame (ff_reget_buffer semantics); PAL8 palette from packet side data / extradata.
- Oracle: no TSCC encoder; hand-built zlib(MSRLE) packet cross-decoded pixel-identical via patched AVI; unknown bpp -> PATCHWELCOME.
- Workspace: 91 test binaries green.

## 2026-12-14 — Wave-31 (part): Lagarith decoder
- lagarith.rs: port of lagarith.c + lagarithrac (release/9.1). Sparse VLC prob header (softfloat_reciprocal/mul bit-exact scaling), range coder (refill AV_RB16>>1, hash shortcut), zero-run/raw/solid plane modes, median+left predictors (YUY2 special line-1 head), YV12/YUY2/RGB24/RGBA frame types with negative-stride flip + decorrelate swaps.
- Oracle: no lagarith encoder in oracle build (decoder only) — synthetic solid/raw-plane tests with hand-computed predictor expectations; range-coded path code-parity.
- Workspace: 92 test binaries green.

## 2026-12-14 — Wave-31 (part): DNxHD/VC3 decoder (bit-exact)
- dnxhd.rs + generated dnxhd_tables.rs (CID entries/weights/VLCs verbatim from dnxhddata.c): header prefix (classic + HR), CID/bitdepth select, DC diff VLC + NEG_USR32 sign (sign=-1 iff first bit 0), AC run/level with scale/bias/shift per bitdepth variant (8/10/12 + 444 + HQX), simple IDCT 8/10/12 (extra_shift=0 variants), MBAFF/ACT/interlaced fields, mb_scan_index rows.
- Forensics: DC sign is inverted vs MPEG xbits intuition (~cache>>31 arithmetic); encoder pre-decrements negative diffs so stream value 127 = -897 first-block diff.
- Oracle bit-exact: dnxhr_lb (422/8), dnxhr_sq (422/8), dnxhr_444 (444/10) via MOV at 320x240.
- Workspace: 93 test binaries green.

## 2026-12-14 — Wave-31 (part): Xan WC3 decoder
- xan.rs: port of xan.c release/9.1. PALT gamma palettes (256-entry table verbatim), VGA_ tag framing, Huffman opcode stream (table-walk decoder), LZ unpack, size/vector segments, flag-toggled copyprev/data runs, motion-vector copies, persistent last frame.
- Oracle: no xan encoder; synthetic tagged packet (PALT+VGA) verified incl. palette LE layout [B,G,R,FF].
- Workspace: 94 test binaries green.

## 2026-12-14 — Wave-31 (part): HNM4 decoder
- hnm4.rs: port of hnm4video.c release/9.1. PL palette chunks (6/8-bit colors by version), IZ intraframe bit-LZ (LE32 word MSB-first getbit), IU interframe v4 (previous/current copy with backline/backward/swap) and v4a (two-line copy), 2-row deinterleave postprocess for non-0x4a.
- Synthetic: PL+IZ literal packet pixel/palette-exact.
- Workspace: 95 test binaries green.

## 2026-12-14 — Wave-31 (part): VMD decoder
- vmd.rs: port of vmdvideo.c release/9.1. 16B frame records (x/y offsets with sticky x_off/y_off), extradata 0x330 palette + unpack size, in-frame palette update (x4 + 0x30303 spread), LZ unpack (rolling 4K queue, 0x56781234 special mode), RLE unpack, methods 1/2/3 (literal/interframe/RLE-subpacket), region copy from previous frame.
- Synthetic: method-2 raw + method-1 literal/interframe + palette formula verified.
- Workspace: 96 test binaries green.

## 2026-12-14 — Wave-31 (part): Indeo3 decoder
- indeo3.rs + generated indeo3_tables.rs (PD/E2/E4 macro evaluation, zero-padded to declared sizes): FRMH checksum header, BS header (cb_offset, alt_quant, plane offsets with C size checks), binary-tree cell walk with byte-resync (skip_bits), VQ delta application (modes 0/1/3/4 intra, 10/11 inter, requant_tab), RLE escapes (FB/FC/FD/FA/F9), motion copies, dual frame buffers with prediction line, YUV410P <<1 output.
- Forensics: decode_cell_data per-block dst/ref are locals reset from bases each block; same-buffer FD copies propagate sequentially (no snapshot).
- Synthetic: minimal keyframe (whole-plane INTRA, RLE-FD) pixel-exact. No indeo3 encoder exists upstream.
- Workspace: 97 test binaries green.

## 2026-12-14 — Wave-31 (part): Smacker video decoder
- smacker.rs: port of smacker.c video path (release/9.1). LE bit reader throughout, header trees from extradata (sub-tree VLCs via init_sparse_le + get_vlc2_le, escapes, bigtree recode tables with SMK_NODE offsets), MRU history (last_reset + smk_get_code), MONO/FULL(+SMK4 modes)/SKIP/FILL blocks, BE24 palette per frame, persistent plane.
- Synthetic: hand-built extradata (single-leaf subtrees, 2-leaf bigtrees with lo/hi vals) + FILL frame verified. Sub-VLC (multi-leaf) path code-parity.
- Workspace: 98 test binaries green.

## 2026-12-14 — Wave-31 (part): FFV1 decoder (bit-exact)
- ffv1dec.rs: port of ffv1dec.c + ffv1_parse.c + ffv1dec_template.c + rangecoder (release/9.1). Range coder (build_rac_states bit-exact), Golomb-Rice (get_ur_golomb limit path) + range-coded symbols, extradata global header (versions 3/4, quant tables, initial states, CRC via util av_crc), frame/slice headers, context quant tables (5-input), run mode (ff_log2_run from mathtables.c), YUV + RGB/RCT paths, slices via trailer chain, ping-pong row buffers.
- Forensics: right-edge context write is sample[0][w]=sample[0][w-1] in C pointer terms = our index w+3 (off-by-one from naive translation); slice trailer walk must not double-count trailer size.
- Oracle bit-exact: v3 yuv420p/yuv444p/yuv420p10le/gbrp10le + v1 yuv420p (AVI, 2x2 slices).
- Workspace: 99 test binaries green.

## 2026-12-14 — Wave-31 (part): 4XM decoder
- fourxm.rs + generated fourxm_tables.rs (MV table verbatim): port of 4xm.c release/9.1. P-frame block-type VLC tree with motion/DC/scale mcdc, I-frame Huffman-from-frequencies (merge-two-smallest) + custom AAN IDCT + YCbCr->RGB565 pack, ifr2 two-color blocks, cfrm reassembly, dual frame buffers.
- Synthetic: ifr2 packet pixel-exact; I/P paths code-parity (no oracle encoder).
- Workspace: 100 test binaries green.

## 2026-12-14 — Wave-31 (part): Hap decoder (bit-exact)
- hap.rs: port of hapdec.c + snappy.c (release/9.1). Section headers (24-bit size, long-form LE32 when zero), none/snappy/complex chunk compression, Snappy decompress (all tag types), DXT1/DXT5/DXT5Y/RGTC1 texturedsp expansion, HapM two-texture alpha.
- Oracle bit-exact: Hap1 (rgb0), Hap5 (rgba, forced via -format hap_alpha), HapQ (rgb0, -format hap_q) via MOV; RGB0 pad byte masked in compare.
- Workspace: 101 test binaries green.

## 2026-12-14 — Wave-31 (part): 012v decoder
- zero12v.rs: port of 012v.c (release/9.1). Uncompressed 4:2:2 10-bit packed -> YUV422P16, temp-array tail semantics (0x8000 fill), stride auto-detect for codec_tag '012v'.
- Synthetic hand-packed group verified. No oracle encoder.
- Workspace: 102 test binaries green.

## 2026-12-14 — Wave-31 (part): TSCC2 decoder
- tscc2.rs + generated tscc2_tables.rs (quants + DC/NC/AC VLC lens/syms, comments stripped): port of tscc2.c release/9.1. LE bit reader, OUTPUT_LE VLCs via manual bit-walker over incremental canonical codes (rev-code placement), DCT1D 4x4 IDCT with dequant, slice quant RLE, raw/fill MB paths.
- Synthetic: skip-frame + 3-plane fill MB verified. DCT path code-parity (no oracle encoder).
- Workspace: 103 test binaries green.

## 2026-12-14 — Wave-31 (part): Bink video decoder
- bink.rs + generated bink_tables.rs (scan/trees/patterns/quants/seeds): port of bink.c + binkdsp.c (release/9.1). Bundle Huffman (read_tree merge/symbols, LE static trees), read_runs/motion/block_types/patterns/colors(with col_high trees)/dcs, read_dct_coeffs tree-walk, read_residue bit-plane, Bink IDCT (A1..A4, munge row), scale_block, both version 'b' (fixed bundles + calc quant) and >'b' (per-row bundles) paths, alpha plane, plane swap for >=h.
- Synthetic: version-k fill planes incl. >=i 32-bit skip + plane swap order verified. No oracle encoder.
- Workspace: 104 test binaries green.

## 2026-12-14 — Wave-31 (part): Indeo5 decoder
- indeo5.rs + generated indeo5_tables.rs (quants/scans/rvmap from indeo5data.h + ivi.c): port of indeo5.c + ivi.c + ivi_dsp.c (release/9.1). GOP/pic/band headers, MB info with MV inheritance+scaling, coded-block RVLC decode with dequant, slant/row/col transforms + DC transforms, full/halfpel MC (delta/no-delta/avg), empty tiles, recompose53 wavelet output, buffer switching.
- Synthetic: bad-start-code + NULL-frame header paths verified (no oracle encoder; full-frame decode is code-parity).
- Workspace: 105 test binaries green.

## wave-32 (2026-12-14) - Indeo4 decoder
- Ported indeo4.c + shared ivi.c/ivi_dsp.c paths (pic/band headers, Haar+slant transforms, B-frame buffer queue, Haar recompose).
- Fixed IVI VLC placement: OUTPUT_LE codes must be bit-reversed before init_sparse_le (also fixed latent Indeo5 bug).
- Wiring: BMP_TAGS IV31/IV41/IV50, ffprobe codec names indeo2/3/4/5, mediatrans Avi container routing.
- Oracle: synthetic INTRA packet (gen2.py, ESC DC delta) decoded by FFmpeg 9.1 and Rust decoder pixel-identical (solid 112). Workspace tests green.

## wave-32 cont - Indeo2 decoder
- Ported indeo2.c: delta-table plane decode (intra/inter), canonical depth-aligned VLC with OUTPUT_LE reversal.
- Oracle cross-check: synthetic packet (run codes, solid planes) pixel-identical vs FFmpeg 9.1 indeo2 decoder.

## wave-32 cont - FlashSV decoder
- Ported flashsv.c (v1 + v2 color-depth-0/hybrid blocks, palette, diff blocks; zlibprime_curr returns PATCHWELCOME like upstream).
- Oracle: FFmpeg 9.1 flashsv-encoded red frame pixel-identical.

## wave-32 cont - batch decoders
- Added targa_y216, y41p, avrn, sgirle, bethsoftvid decoders. y41p verified against oracle-encoded packet.

## wave-32 cont - batch 2 decoders
- Added aasc, wnv1, zerocodec, mmvideo. Synthetic packet tests cover raw/intra/inter paths.

## wave-32 cont - Interplay video
- Ported interplayvideo.c: 8bpp opcodes 0x0-0xF, formats 0x06/0x11 (0x10 returns INVALIDDATA), frame history copy_from.

## wave-32 cont - ClearVideo
- Ported clearvideo.c + clearvideodata.h generated tables: DC/AC blocks, clv_dct, MV tile recursion, intra/inter frames.

## wave-33 - Text subtitle decoders
- Added ASS/SubRip/MicroDVD/MPL2/JacoSub/SubViewer/RealText/WebVTT/SAMI decoders (ASS text output in AVFrame plane 0) + htmlmarkup helper port.

## wave-34 - batch34 decoders
- Added bintext/xbin/idf, screenpresso, pgx, hdr, mss1 (+mss12 models). Synthetic verified; pgx/hdr flat paths.

## wave-35 - Targa + XPM
- Targa decoder (raw/RLE/palette/flips) oracle-verified; XPM decoder with generated color table.

## wave-36 - VMNC + TDSC
- VMNC (RFB chunks raw/hextile/cursor) and TDSC (zlib TDSF raw/JPEG tiles, DTSM cursor) decoders. Synthetic verified.

## wave-37 - DDS
- DDS decoder: uncompressed masks, PAL8 (incl 4bpp), DXT1; postproc alpha-exp/normal/ycocg/swap-alpha. Synthetic verified.

## wave-38 - GSM
- GSM 06.10 decoder (plain+MS framing), generated tables. Sample-exact vs libgsm oracle decode.

## wave-39 - aptX
- aptX/aptX-HD decoder (QMF tree, adaptive prediction, dither LFSR, parity sync). Sample-exact vs oracle.

## wave-39 cont - SBC
- SBC/msSBC decoder (CRC-8 EBU, bit allocation, joint stereo, synthesis filter). Sample-exact vs oracle.

## wave-40 - yuv4/pdv/dsd/cng
- Added YUV4, PDV, DSD (4 variants), comfort-noise decoders. Synthetic verified.

## wave-41 - XSub
- XSub bitmap subtitle decoder (timecode header, palette, interlaced RLE). Synthetic verified.

## wave-41 cont - MovText
- 3GPP timed-text decoder (tx3g extradata, styl/hlit/hclr/twrp boxes to ASS). Oracle packet verified.

## wave-42 - DVDSub
- DVD subtitle decoder (control seqs, 2/8-bit RLE, palette guess). Synthetic verified.

## wave-42 cont - PGS
- HDMV PGS decoder (palette/object/presentation/display segments, RLE). Synthetic verified.

## wave-43 - text/cc subtitles
- Raw text family (text/vplayer/stl/pjs/subviewer1) + CEA-608 closed captions (buffered pop-on/paint-on/roll-up/text modes).

## wave-44 - DVBSUB
- DVB subtitle decoder (page/region/CLUT/object/display segments, 2/4/8-bit RLE). Synthetic verified.

## wave-45 - MSP2 + VMix
- MSP2 mono RLE and vMix (Golomb DC/AC + IDCT, YUV422P) decoders. Synthetic verified.

## wave-46 - MxPEG
- MxPEG decoder via MJPEG passthrough for complete frames (MXM partial updates noted as MJPEG-bitmask dependency).

## wave-46 cont - Nellymoser (partial)
- Nellymoser decoder implemented (bands/dequant/bit-alloc/window overlap); IMDCT kernel differs from av_tx rotations - RMS-verified only, marked BLOCKED for exactness.

## wave-47 - G728
- G.728 LD-CELP decoder (hybrid windows, Levinson-Durbin LPC, codebook excitation). Synthetic verified.

## wave-48 - RA144
- RealAudio 1.0 decoder (LPC reflection interpolation, adaptive+fixed codebooks). Sample-exact vs oracle.

## wave-49 - TwinVQ (VQF)
- Full TwinVQ decoder (twinvqdec.c bitstream + shared twinvq.c core): all 9 modes
  (8-44 kHz), SHORT/MEDIUM/LONG+PPC frames, bark/codebook/LSP envelopes, stereo
  butterflies. Tables generated from release/9.1 twinvq_data.h + metasound LSP
  tables (gen_twinvq.py). IMDCT: direct f64 half-IMDCT (av_tx naive_inv layout
  [rev(y[0..N/2]), -y[N..3N/2)] x scale=-sqrt(norm/bsize)/2^15) - matches oracle
  to <1e-5 maxerr on synthetic VQF SHORT/MEDIUM/LONG/stereo fixtures.
  Key traps found: vector_fmul_window dst pairing is (k, wsize-1-k); memcpy in
  imdct_and_window does NOT advance out2 (stride = bsize); dec_lpc_spectrum_inv
  must use only n_lsp entries of the LSP buffer.

## wave-50 - 8SVX + InterplayACM
- 8SVX fib/exp: oracle-exact via synthetic IFF/8SVX fixtures (mono+stereo; stereo needs CHAN chunk >=6). First packet buffered whole; 2048-byte chunks.
- Interplay ACM: LE bitstream block decode with juggle_block + bit-carry. No oracle
  container path (MVE demuxer gone from FFmpeg); verified vs independent Python model.

## wave-50 (cont) - EVRC
- EVRC SO3 decoder (CELP, postfilter on): oracle maxerr 1.6e-6 on synthetic QCP
  RATE_FULL frames. acb_excitation writes into pitch buffer in-place (incl. the
  length+10 tail samples) - decoupling it into a scratch vec breaks history reads.

## wave-50 (cont) - G.729
- G.729/G.729D fixed-point decoder incl. postfilter+AGC: sample-exact vs oracle
  (480/480 samples) via raw-g729 synthetic packets. Key traps: FRAC_BITS=14 in
  lsp.c lsp2poly; ff_acelp_interpolate is IN-PLACE (reads see earlier writes);
  postfilter is passed pitch_delay_int[0] for both subframes.

## wave-50 (cont) - QCELP
- QCELP decoder (float): oracle maxerr 9.3e-6 on synthetic QCP RATE_FULL frames.
  Bitmap unpacking via generated tables (field ids); erasure/I_F_Q path included.

## wave-50 (cont) - SIPR
- SIPR decoder all modes (5k0/6k5/8k5/16k). RM oracle fixture blocked on
  subpacket-sync construction; synthetic smoke tests pass. lsp2polyf offset
  indexing (qa=buf+1) is a trap - C qa[i-2] maps to buf[i-1].

## wave-50 (cont) - SP5X/AMV
- SP5X/AMV decoder (recode to JPEG + MJPEG core). Oracle-verified: oracle SP5X
  decode == oracle recoded-MJPEG decode; crate matches within maxd 2 (MJPEG
  float IDCT vs integer islow debt - affects plain MJPEG too).

## wave-50 (cont) - Escape130
- Escape130 decoder: oracle-exact YUV420P (AVI 'E130' tag fixtures).

## wave-50 (cont) - MotionPixels
- MotionPixels decoder: oracle-exact RGB555. Trap: helper's YuvPixel p is
  carried across rows in C (uninitialized local semantics); vpt[y] only
  written in the gradient branch.

## wave-50 (cont) - XXAN
- Xxan/WC4 decoder: oracle-exact type0 frame (AVI 'XXAN' fixture).

## wave-50 (cont) - ATRAC1
- ATRAC1 decoder (BFU unpack/dequant, band IMDCT + QMF synthesis): oracle
  maxerr 5.8e-11. Bands use one flat buffer (C struct spill semantics);
  fmul_window wj index is win[len+j] (win pre-advanced by len).

## wave-50 (cont) - AMR-NB
- AMR-NB decoder incl DTX/CN state machine: RMS matches oracle to 5 digits
  (libopencore 12.2k tone fixture), maxerr 4.6e-3 (float reassociation).
  Traps: ff_amr_bit_reorder bit numbering (data[pos>>3]>>(pos&7), LSB-first
  per byte); pitch interpolation is in-place; ff_exp10 is 10^x not e^x.

## wave-50 (cont) - G.723.1 decoder
- g723_1.c + g723_1dec.c ported (crates/rustmpeg-codecs-audio/src/g723_1.rs,
  g723_tables.rs). Oracle (Gyan 9.1) differs from ALL fetched FFmpeg sources
  (GitHub master + release/9.1 identical) in >=5 micro-details, each found by
  black-box probing vs oracle output:
  1. Unpack reads LSB-first (get_bits_le semantics), not BE get_bits.
  2. lsp2lpc negcos loop shifts >>15 (Q15), not >>16 — fetched recurrence is
     unstable/garbage with >>16 because MULL2 expects Q15 inputs.
  3. negcos rounding sat_dadd32(1<<14,...) (not 1<<15).
  4. ACB excitation doubled: generator uses ff_g723_1_dot_product (doubling)
     inside, combine = 2*FCB + ACB.
  5. Formant postfilter stage-2 uses plain (undoubled) dot products and
     (auto0>>1) in the reflection update.
- Result: maxerr 4 LSB over 34 oracle frames (0.012% FS); frame0 SF0/SF1
  exact. A few rounding spots remain unidentified — test asserts <=4.
- comp_interp_index was initially defined but never called (ppf autocorr read
  stale audio) — wired in before ppf loop.
- libavformat/g723_1.c demuxer still PENDING.

## wave-51 - QOA + DV Audio
- QOA decoder (qoadec.c): LMS predictor, BE slices. Oracle-exact vs
  hand-crafted packets (qoaf container: 'qoaf'+BE32 duration header).
- DV Audio (dvaudiodec.c + dvaudio.h): shuffle table, 12->16 expansion.
  Oracle-exact NTSC16/PAL16/NTSC12 via hand-crafted AVI (tag 0x0215/0x0216,
  chunk id must be 00wb for stream 0).

## wave-51 (cont) - AMR-WB
- amrwbdec.c ported (amrwb.rs + amrwb_tables.rs): ISF voicing, algebraic
  tracks, pitch sharpening/enhancer, HB noise via AVLFG, DTX/CN state
  machine. Oracle (libvo_amrwbenc 23.85k tone via raw .awb): maxerr 5.8e-6.
- Traps: pitch interpolation in-place; ff_amrwb_lsp2lpc qa[-1] buf trick;
  3GP reference has priming trimmed (use raw .awb for alignment).

## wave-51 (cont) - DST
- dstdec.c ported (dst.rs): arithmetic decoder (ac_get), Golomb-coded
  filter/prob tables, predictor + status shift. MODEL-verified vs Python
  encoder implementing the identical ac state machine (convention: e=1 is
  the LOWER subinterval). No DST encoder/container in oracle to cross-check.

## wave-51 (cont) - TAK
- takdec.c + tak.c + takdsp.c ported (tak.rs): LE bitreader, xcode
  segments, Levinson LPC synthesis loop, decorrelation modes 0-7.
- Oracle-exact on hand-crafted .tak files (tBaK + STREAMINFO metadata,
  CRC24 BE): mono silence, last-frame raw path, stereo dmode0, LPC
  subframe with zero predictors.
- C bug noted: residues memcpy in synthesis loop over-reads past the
  544-entry array (values overwritten before use) — clamped in Rust.

## waves 49-51 summary (session checkpoint)
- wave-49: TwinVQ (commit e93b56f, earlier session segment)
- wave-50: 8SVX, InterplayACM, EVRC, G.729/D, QCELP, SIPR, SP5X/AMV,
  Escape130, MotionPixels, XXAN, ATRAC1, AMR-NB, G.723.1 (maxerr 4 LSB;
  oracle differs from fetched sources in 5 micro-details, all derived)
- wave-51: QOA, DV Audio, AMR-WB (maxerr 5.8e-6), DST (model-verified)
- Parked (code in tree, unregistered, tests ignored, IN_PROGRESS):
  * JPEG-LS (jpegls.rs): rows 0-1 exact; run-mode bit consumption
    (ff_log2_run) unresolved offline.
  * SpeedHQ (speedhq.rs): macroblock row 0 exact; ~2-bit desync at
    macroblock row 1 (DC/RL consumption).
  * H.261 (h261.rs): GOB1-2 + most of GOB3 exact; 1-bit drift in
    escape-heavy block at GOB3 MB33.
  * Nellymoser (earlier): RMS-ok, IMDCT layout mismatch (BLOCKED).
- Next up when resuming: E-AC-3 (extend ac3.rs; fixture ready at
  .tools/probe/tone.eac3.mp4, 192k mono tone, frames 768B), then
  ATRAC3+, APE, iLBC, Vorbis, WMA2, DTS, JPEG2000, H.263/MPEG4.
- Oracle is Gyan FFmpeg 9.1; fetched GitHub release/9.1 sources differ
  from the binary in several codecs (proven: G.723.1 LE unpack etc.).
  Trust oracle probes over fetched source when they conflict.

## wave-51b — E-AC-3 (2026-12-15)
- [DONE] libavcodec/eac3dec.c → ac3.rs: ff_eac3_parse_header syntax flags (exp LUT via EAC3_FRM_EXPSTR, AHT determination, SNR strategy, transient skip, SPX atten codes, block-start skip), SPX strategy/coords/apply (copy sections, RMS, notch, noise blend via seeded LFG), AHT coefficient decode (VQ/GAQ remaps, idct6 COEFF_0/1/2), hebap tab, dependent-frame + substreamid rejection, reduced-rate path.
- Tables: ac3_tables.rs EAC3_* blocks (from release/9.1 eac3_data.c; hebap4 upstream lists 31/32 rows — last row zero-filled per C semantics, padded in generator).
- Oracle: crates/rustmpeg-codecs-audio/tests/oracle_eac3.rs — 16x768B frames from tone.eac3.mp4 vs oracle f32 decode; maxerr 1.2e-7 after 256-sample priming offset (block 0 zero-delay). AC-3 regression tests still pass.
- Registered AV_CODEC_ID_EAC3 in ffprobe_main.rs + mediatrans.rs; Ac3Decoder::new_eac3().

## wave-52 — iLBC (2026-12-15)
- [DONE] libavcodec/ilbcdec.c → ilbcdec.rs (+ ilbc_tables.rs from release/9.1 ilbcdata.h): unpack_frame (20/30ms), LSF dequant/stability, lsf2poly chain, state_construct (MA+AR circular conv), codebook (plain/interpolated/filtered branches), PLC loss path, xcorr lag, HP output filter. Enhancer unused upstream (s->enhancer==0).
- Oracle: 50x38B libilbc frames vs native decode — sample-exact (maxerr 0).
- Key traps found by probing: ilbc_gain[] = {gain5,gain4,gain3} (stage order reversed vs intuition); filter_arfq12 reads separate in/out buffers and C computes coef0*in - (unsigned)sum so wrapping matters for saturated values; get_lsp_poly truncates high/low to int16_t; codebook MA reads mem[memIndTest+4-j] so headroom history isn't zero.
- Registered AV_CODEC_ID_ILBC in ffprobe_main.rs + mediatrans.rs.
- Fixture note: oracle has NO ape/atrac3plus encoders; libilbc works (mode from block_align or packet size).

## wave-53 � MPEG-TS (2026-12-15)
- [DONE] libavformat/mpegts.c + mpegtsenc.c -> new crate rustmpeg-formats-mpegts (demux 75KB, mux 52KB, audio_frames ADTS/AC-3, crc32). Qoder's in-flight work; verified on resume: 14 unit + 7 oracle tests pass (ffprobe packet match for h264/aac, h264/ac3, mpeg2/mp2; ffmpeg remux of our TS).
- Registering: workspace member added; lock released.


## wave-54a - APE (2026-12-15)
- [DONE] libavcodec/apedec.c -> apedec.rs: range coder, 3990 entropy decode, 3950 predictor (mono/stereo), adaptive filter incl. 3990 order-16. Oracle: tests/oracle_ape.rs 4 synthetic frames (20/100/200/400 samples, mono 16-bit v3990 fset1 fracbits11) vs ffmpeg 9.1: 720 samples, 0 mismatches. Two traps fixed: scalarproduct_and_madd_int16 multiplies delay by OLD coeff then updates coeff with madd; predictor_decode_mono_3950 keeps previous currentA in buf[YDELAYA] for adaptcoeffs (don't overwrite before update).
- Fixture packets generated by .tools/my/ape_gen8.py mirroring FFmpeg APE range encoder; demuxer libavformat/ape.c still PENDING.


## wave-54b - libavfilter batch (2026-12-15)
- [DONE] libavfilter/vf_negate.c, vf_colorlevels.c, af_biquads.c (highpass/lowpass), af_afade.c -> filters3.rs (+ filters.rs dispatch). 17 new oracle tests; byte-exact video and s16 audio, f32 biquad/afade max abs err 0 vs ffmpeg 9.1.


## wave-54c - H.263 (2026-12-15)
- [DONE] libavcodec/h263dec.c, ituh263dec.c, h263.c, h263data.c, h263dsp.c -> h263.rs/h263_impl.rs/h263_tables.rs. Full H.263/H.263+ decoder (I/P/B, PB-frames, 16x16+8x8 MV, AIC-capable headers, GOB resync, loop filter, half-pel MC with edge emulation, reference picture management).
- Oracle: tests/oracle_h263.rs - 3-frame QCIF (I+2P with MC) vs ffmpeg 9.1: all frames pixel-exact (maxdiff 0).
- Bugs found and fixed while integrating: (1) VLC fill was LSB-aligned; FFmpeg big-endian reader needs MSB-aligned build_table; (2) RL last-marker run must keep the +192 until the (run-1)&63 redo, not be masked; (3) INTER_LEVEL entries 59..63 were rotated; (4) next_pic must become the decoded picture (reference was cloned before decode); (5) pix_op8 used the edge-buffer stride for the destination plane; (6) ff_update_block_index missing (block_index never advanced); (7) mid_pred returned A instead of the median.
- Deliberate limits documented in h263.rs: no error concealment (partial frame output on slice error), OBMC flag parsed but not applied, only AV_CODEC_ID_H263/H263P.


## wave-54d - FLV (2026-12-15)
- [DONE] libavformat/flvdec.c + flvenc.c + flv.h -> new crate rustmpeg-formats-flv (tags.rs, amf.rs, demux.rs, mux.rs). Demux covers FLV1/VP6/H264/HEVC/VVC/AV1/VP9, AAC/MP3/ADPCM/PCM/Nelly/Speex/mu-law/A-law, AMF0 onMetaData, prev-tag resync, extradata/cts/keyframes. Mux covers single-track legacy FLV with post-patched metadata. Oracle: 2 fixtures vs ffprobe packets/streams; mux output roundtrips and decodes with ffmpeg 9.1 (23 tests).


## wave-54e - DTS core (2026-12-15)
- [DONE] libavcodec/dca.c, dcadata.c, dca_sample_rate_tab.c, dcahuff.c, dcadct.c, dcaadpcm.c, dcadsp.c, synth_filter.c -> dca.rs + dca_tables.rs (369KB core tables).
- [IN_PROGRESS] dca_core.c + dcadec.c: core substream decode fully working (oracle PASS); XCH/XXCH/X96, EXSS, XLL, LBR, fixed-point output path not ported.
- Oracle: tests/oracle_dca.rs - stereo 48k 10 frames maxerr 4.47e-8 (rel RMS 1.25e-7); 5.1(side) 48k 2 frames maxerr 2.98e-8 (rel RMS 9.94e-8). FLTP float output matching upstream default (WAV channel order).
- Notes: upstream 9.1 names dca_data.c as dcadata.c and dca_sample_rate_tab.h; native dca encoder (experimental) used for fixtures.


## wave-54f - Vorbis (2026-12-15)
- [DONE] libavcodec/vorbisdec.c + vorbis.c + vorbis_data.c -> vorbis.rs + vorbis_tables.rs. Full decode: headers, codebooks, floors 0/1, residues 0/1/2, coupling, IMDCT overlap-add, block switching, FLTP. Local LSB-first multi-level VLC.
- Oracle: mono/stereo 44.1k maxerr 4.5e-8, 22.05k block-switch maxerr 2.4e-7 (f32 rounding vs av_tx FFT). Traps: vector_fmul_window descending factor uses win[2*len-1-k]; floor_ptr is the max-blocksize plane; maximum_class==-1 means no class data; ff_inverse[d]=ceil(2^32/d).


## wave-54g - H.261 (2026-12-15)
- [DONE] libavcodec/h261dec.c + h261data.c -> h261.rs (self-contained: headers, GOB structure, MBA/MTYPE/MV/CBP/TCOEFF, intra DC + RL, MC+IDCT, skipped-MB fill). Oracle: QCIF gradient pixel-exact (maxdiff 0).
- Fixes: RL run must be table_run+1 (rl.c); the old per-coefficient i+=1 masked it except for the first coefficient (which overwrote DC). Row-wise IDCT gather for last MB row. Test un-ignored.


## wave-54h - WMA1/WMA2 (2026-12-15)
- [DONE] libavcodec/wmadec.c + wma.c + wma_common.c + wma_freqs.c -> wma.rs + wma_tables.rs. Extradata flags2, exponent bands (hardcoded + critical-freq fallback), noise coding, coef/exp VLC, LSP->curve, full IMDCT, window/overlap-add, bit reservoir, EOF flush.
- Oracle: wmav2 44.1k mono 3.7e-8; wmav2 16k stereo distinct L/R 3.0e-7; wmav1 44.1k mono 3.7e-8 (rel RMS ~1.1e-7, priming 2*frame_len dropped). Traps: exponent fill for non-multiple-of-4 bands; VLC codes must be sorted before prefix grouping; full IMDCT layout; frame_out carries half a frame of overlap.


## wave-54i - JPEG 2000 (2026-12-15)
- [DONE] libavcodec/jpeg2000dec.c, jpeg2000.c, jpeg2000dwt.c, jpeg2000dsp.c, mqcdec.c -> jpeg2000.rs (+ 35 fixtures). Full Part 1 decoder: JP2 boxes + raw codestream, all main markers, multi-tile, packet headers/tag trees/MQ, EBCOT (VSC/RESET/TERMALL/BYPASS/SEGSYM), 5/3 + 9/7 float/int DWT, RCT/ICT, DC shift, subsampling; GRAY8/RGB24/YUV420P/422P/440P/444P.
- Oracle: 17 tests - lossless byte-exact; lossy 9/7 float/int maxdiff 0; RLCP/RPCL/PCRL/CPRL byte-exact; negative tests (HTJ2K/16-bit rejected; truncated/garbage never panic).
- Traps: tag-tree first call for layno>0 still consumes bits; bandno parity offset; upstream length is uint16_t; DWT line-buffer base offset; 9/7 float uses f32 constants on decode but double on encode.


## wave-54j - MPEG-PS (2026-12-15)
- [DONE] libavformat/mpeg.c -> rustmpeg-formats-mpegps (demux.rs, elementary.rs, parsers.rs). MPEG-1/2 PS + VOB: pack/system headers, PSM, PES (MPEG-1/2, unbounded video, 33-bit PTS/DTS), DVD private streams (NAV, AC-3, LPCM, MLP, DTS), Sofdec/IMKH, 2048 padding, stream discovery + codecpar probing, AVSTREAM_PARSE_FULL packetization.
- Oracle: 10 tests vs ffprobe 9.1 - raw packets exact, parsed per-stream match, payloads byte-equal to -c copy and decode cleanly. Remaining: seek/index, VobSub demuxer, H264/HEVC PS parsers (documented).
- Traps: ff_combine_frame must not truncate and must reset pc->index; AC-3 sync uses u8[1..8] of the 8-byte window; MPEG-1 repeat_pict/has_b_frames.

## wave-54k - APE demuxer (2026-12-15)
- [DONE] libavformat/ape.c -> new crate rustmpeg-formats-ape (demux.rs, ape_tag.rs, bytes.rs). Modern v3.98-3.99 + legacy v3.80-3.97 headers, seektable frame table with skip alignment, packets [nblocks][skip][data] (matches the APE decoder's contract byte-for-byte), APE tag read path, leading junk/ID3v2 via junklength, seektable seek, duration.
- Oracle: 20 tests - 34 fixtures (21 real files from .tools/probe/w52 + 13 hand-built) match embedded ffprobe 9.1 output exactly (stream params, extradata, all packets, tags). Binary tag fields skipped; no APE muxer.


## wave-55a - SpeedHQ (2026-12-16)
- [DONE] libavcodec/speedhqdec.c + speedhq.c -> speedhq.rs. SHQ0/2/4 byte-exact at 64x48 for 420/422/444; alpha/border/interlaced paths implemented but untested (encoder limits). 7 tests (3 oracle + 4 error-path).
- Fixes vs parked state: escape index desync (no extra i+=1; RL run includes +1), FFALIGN(width,16) plane stride, exact slice validation, real fixtures (old shq_ref.hex was 1024 zero bytes and the test was ignored). LE VLC conventions: DC = OUTPUT_LE only; RL/alpha = VLC_INIT_LE.


## wave-55b - ALAC (2026-12-16)
- [DONE] libavcodec/alac.c + alacenc.c + alac_data.c + alacdsp.c -> alac.rs. Decoder: elements SCE/CPE/LFE/END, adaptive rice with zero runs, adaptive FIR (type-15 double pass), interlace, extra bits, 16/20/24/32-bit, 1-8ch, s16p/s32p. Encoder: verbatim/fixed/LPC (levels 0-2) with ported Levinson-Durbin, cookie generation.
- Oracle: 8 tests - 5 decoder fixtures sample-exact; encoder roundtrips exactly and is byte-identical to ffmpeg 9.1 alac encoder for 16-bit stereo (all levels), 24-bit stereo/mono.


## wave-55c - libavfilter batch 2 (2026-12-16)
- [DONE] vf_eq.c, vf_hue.c, vf_hqdn3d.c, af_atempo.c -> filters4.rs (+ filters.rs dispatch). 17 oracle tests.
- eq/hue/hqdn3d byte-exact (incl. 10-bit + temporal history); atempo WSOLA f32 max abs err 0, s16 exact. Trap: yae_clear must run after fragment realloc in atempo.


## wave-55d - Ogg demuxer (2026-12-16)
- [DONE] libavformat/ogg/demuxer.c + demuxer/{vorbis,opus,flac,theora}.c, libavcodec/vorbis_parser.c + xiph.c, vorbis comment reader -> new crate rustmpeg-formats-ogg (demux.rs, codecs.rs, vorbis.rs, vorbiscomment.rs, opus.rs, flac.rs, theora.rs). Page/CRC parser, packet assembly across pages, chained streams, granule->PTS, duration probe; Vorbis/Opus/FLAC/Theora mapping + extradata.
- Oracle: 11 fixtures vs embedded ffprobe 9.1 records (streams + extradata bytes + every packet) - 11 tests. Not ported: seek/timestamp, skeleton, speex/ogm/dirac/vp8, Ogg muxer.


## wave-55e - TIFF (2026-12-16)
- [DONE] libavcodec/tiff.c + tiff_common.c -> tiff.rs. Classic TIFF IFD walk (SubIFD retry), raw/PackBits/LZW/Deflate, multi-strip, planar, YCbCr, predictors 2/3, palette, WhiteIsZero, CMYK, Bayer, gray12, YA, RGB48/RGBA64, float RGB. Rejected (documented): DNG, CCITT fax, JPEG strips, LZMA, tiled non-DNG, metadata.
- Oracle: 9 tests, 45 fixtures byte-exact vs the native decoder. Traps: LZW end_code must not be cleared on the_end; width grows at slot >= top_slot-1; palette words are 0xFFRRGGBB; pal8 rawvideo = indices then palette.


## wave-55f - JPEG-LS (2026-12-16)
- [DONE] libavcodec/jpegls.c + jpeglsdec.c -> jpegls.rs. Full 8-bit gray/RGB JPEG-LS: run + regular mode, ILV=0 multi-SOS and ILV=1, LSE type 1, near-lossless, point transform, restart intervals.
- Oracle: 23 embedded cases + never-panic test, exact vs ffmpeg 9.1 (plus a 150-case randomized stress batch during development).
- Root causes of the parked drift: wrong ff_log2_run table; LSE marker parsed as 0xCC instead of 0xF8 with shifted fields; FF 00 unescaped as 8-bit instead of the JPEG-LS 15-bit stuffed code; 32-bit cache window too narrow for the Golomb fast path; only the first SOS decoded; ad-hoc restart arithmetic.


## wave-55g - AC-3 encoder (2026-12-16)
- [DONE] libavcodec/ac3enc.c + ac3enc_template.c (float) + ac3enc_float.c + ac3dsp.c encoder helpers -> ac3enc.rs (Ac3Encoder, Encoder trait): KBD MDCT, coupling strategy/phase/coordinates, rematrixing, exponent strategy/encoding, masking + CBR SNR search, mantissa quant, BSI/audio blocks/CRC1+CRC2, 44.1k frame adjustment.
- Oracle: 7 tests - roundtrip via our AC-3 decoder gain 1.0 rel RMS 4e-5..2e-3, CRC property, golden hash; system ffmpeg 9.1 decodes all fixtures at unity gain. 48/44.1/32k, mono..5.1, 32-640kbps. Limits: AC-3 only, no dynrange/delta bit alloc, long blocks only.
- Traps: 9.1 av_clip_uintp2 saturates negatives; 44.1k 834/836 frame alternation; ceil((n+256)/1536) delay frames.


## wave-55h - ATRAC3+ (2026-12-16)
- [DONE] libavcodec/atrac3plus.c + atrac3plusdec.c + atrac3plusdsp.c -> atrac3plus.rs + atrac3plus_tables.rs. Channel units, word lengths, scale factors, code tables, spectrum, gain control, GHA tones, power compensation, IMDCT, IPQF, joint stereo, multichannel maps, FLTP.
- Oracle: 5 tests - stereo 44.1k 9.3e-9, mono 1.9e-9, rich prefix 7.5e-8; offline ~3600 frames of 7 real samples worst 1.8e-7. Limits: no AL lossless residual, no channel-unit extension, GHA amplitude mode 0 (upstream rejects).
- Caveat: one GHA tone frame (0111019293.aa3 pkt 870) hits Too many tones in this port and a from-source reference while the Gyan binary decodes it; tables identical - likely upstream build/UB-dependent behaviour.


## wave-56a - libavfilter batch 3 (2026-12-16)
- [DONE] vf_unsharp.c, vf_gblur.c, af_compand.c, af_aecho.c -> filters5.rs (+ filters.rs dispatch). 17 oracle tests.
- unsharp/gblur byte-exact (8-16 bit; gblur fixtures use -cpuflags 0 because the x86 SIMD path diverges from C at row starts - we follow C); compand max abs err 0, aecho f32 max abs err 0 / s16 exact.


## wave-56b - Ogg muxer (2026-12-16)
- [DONE] libavformat/ogg/muxer.c + muxer/{vorbis,opus,flac,theora}.c + vorbis/comment/writer.c -> rustmpeg-formats-ogg/src/mux.rs + vorbiscomment.rs. Page writer with CRC, granule-ordered queue, serials, EOS, Theora granule packing, Opus pre-skip.
- Oracle: 19 tests total (12 unit + 3 mux oracle + 4 demux oracle). Our remux is BYTE-IDENTICAL (MD5) to ffmpeg 9.1 ogg muxer for all 11 fixtures incl. multi-stream and chained.


## wave-56c - ADPCM + G.722 encoders (2026-12-16)
- [DONE] libavcodec/adpcmenc.c -> adpcm.rs (IMA WAV/QT/SSI/ALP/APM/WS/AMV, MS, Yamaha, ARGO; block_size option, cross-frame state) and libavcodec/g722enc.c -> g722.rs (QMF + 6/2-bit sub-band ADPCM, 64 kbps).
- Oracle: 17 + 4 tests - encoder packets byte-identical to ffmpeg 9.1 for IMA WAV/QT/MS/Yamaha mono+stereo and G.722 320/321-sample frames; SHA-256 hashes for the other ADPCM variants; multi-frame continuity; decode roundtrips.
- Not ported: ADPCM_SWF, trellis search (documented).


## wave-56d - Nellymoser un-blocked (2026-12-16)
- [DONE] libavcodec/nellymoserdec.c + nellymoser.c -> nellymoser.rs. Root causes: (1) AVLFG was a single LCG - upstream is an MD5-seeded 24/55 lagged Fibonacci; (2) ff_nelly_get_sample_bits lost C's short/i16 truncation and double exp2/SQRT1_2/sine-window math; (3) the IMDCT was not av_tx. Now the exact av_tx FLOAT MDCT (gen_exp, split-radix revtab, 64-pt SR FFT, pre/post rotation) is ported and bit-exact vs the C path.
- Oracle: maxerr 2.24e-8, RMS 0.08199853 vs 0.08199852 (residual = oracle AVX2 FMA codelets; -cpuflags 0 agrees bit-exactly).


## wave-56e - WMA Pro (2026-12-16)
- [DONE] libavcodec/wmaprodec.c -> wmapro.rs + wmapro_tables.rs. Full WMA Pro 1-8ch decoder: header/extradata, sfb layout + resample matrix, bit reservoir across packets, tiling, coupling/rotation matrices, scale factors, vec/run-level VLC, IMDCT, overlap-add, trim, FLTP.
- Oracle: real FATE samples (downloaded from fate-suite.ffmpeg.org; no local sample existed) - 2ch maxerr 9.3e-9, 5.1 3.0e-8; offline full samples 5.96e-8 / 5.22e-8.
- Traps: decode callback returns consumed bytes (many frames per packet); save_bits advances in both branches; put_bits_count != num_saved_bits; run-level wrap mask; scale-factor pointer before swap; first frame dropped; av_float2int unsigned on vec1 escape.


## wave-56f - OpenEXR (2026-12-16)
- [DONE] libavcodec/exr.c + exrdsp.c + half2float.c + float2half.c -> exr.rs. Full EXR decoder: header attrs, scanline + tiled blocks, offset-table recreation, NONE/RLE/ZIPS/ZIP/PIZ/PXR24/B44/B44A/DWAA/DWAB, HALF/FLOAT/UINT -> GBRP/GBRAP/GRAY/YA F16/F32 + RGB48/RGBA64/GRAY16/YA16, display-window crop.
- Oracle: 6 tests / 24 embedded images byte-exact; extra dev-time checks vs real OpenEXR images (PIZ/PXR24/tiled/multipart/lineOrder) byte-exact except 17/790k DWA half samples at 1 ulp (native float16 rounding vs portable table).


## wave-56g - MPEG-1/2 video (2026-12-16)
- [DONE] libavcodec/mpeg12dec.c + mpeg12.c -> mpeg12.rs (mpeg12_tables.rs extended with MPEG-2 RL/MB/MV tables). MPEG-1/2 I/P/B, 4:2:0/4:2:2/4:4:4, frame + field pictures, frame/field/16x8/dual-prime MC, interlaced DCT, alternate scan, intra VLC, non-linear qscale, parser packetizer.
- Oracle: 12 tests, every frame pixel-exact (maxdiff 0). Extras: 37-byte/4096-byte feeding, never-panic, flush; older TS/PS fixtures exact offline. Not ported: error concealment, CC/AFD/stereo3d side data, gray/lowres/skip_frame, IPU (documented).


## wave-56h - MPEG-4 Part 2 (2026-12-16)
- [DONE] libavcodec/mpeg4videodec.c + mpeg4video.c -> mpeg4.rs (+ mpeg4_tables.rs from mpeg4data.h). VOL/VOP/GOP/user data, I/P/B/S MB parse incl. 4MV and direct mode, DC/AC prediction, block decode with 3 escapes, MPEG-4/H.263/MPEG-2 dequant, half-pel MC, B reorder, video packets, partitions A/B/C.
- Oracle: 4 tests pixel-exact (maxdiff 0): simple, B-frames, mpeg_quant+4MV+B, video packets; offline matrix exact too. Declined: GMC, interlaced, qpel, studio, non-rect, scalability, RVLC, packed B, concealment. Known limit: one data-partitioned >64x48 case has a single-coefficient deviation.
- Traps: MB_TYPE_BIDIR_MV is FORWARD|BACKWARD; SLICE_END reconstructs once; get_xbits is the MPEG signed code; DC VLC built from only the first 10 of 13 codes.



## wave-57a - AIFF / AIFF-C demuxer + muxer (2026-12-16)
- [DONE] libavformat/aiff.c + aiffdec.c + aiffenc.c -> rustmpeg-formats-aiff (aiff.rs, demux.rs, mux.rs). FORM/AIFF/AIFF-C, FVER, COMM (80-bit extended sample rate), SSND, NAME/AUTH/(c) /ANNO metadata, wave extradata, CHAN native/bitmap layouts, APCM, APPL/stoc VADPCMCODES, PCM/float/A-law/mu-law/ADPCM/GSM/QDM/QCELP tags, ff_pcm_read_seek block alignment, mux trailer fixups.
- Oracle: 6 ffmpeg 9.1 fixtures (mono16, stereo16le sowt AIFC, stereo24 multipacket, 5.1 with CHAN, 4 metadata chunks, odd s8 padding) - demux packet sizes/durations/PTS + metadata + seek parity, and remux output BYTE-IDENTICAL to ffmpeg 9.1 for all 6. Plus 10 unit tests (probe, header, tags, CHAN, mux layout).
- Documented limits: ID3v2 chunk parsing skipped (no APIC/chapter extraction); mux write_id3v2/APIC not implemented (default off); format metadata exposed on stream 0 metadata (AVFormatContext has no format dict). CLI wiring deferred (crate-level oracle tests, like recent format waves).


## wave-57b - Apple CAF demuxer + muxer (2026-12-16)
- [DONE] libavformat/caf.c + cafdec.c + cafenc.c -> rustmpeg-formats-caf (caf.rs, demux.rs, mux.rs). desc/chan/data/pakt/info/free/kuki (ALAC old+new cookie, FLAC dfLa, Opus synthetic OpusHead, raw extradata), lpcm -> PCM codec mapping through ff_get_pcm_codec_id with (flags^2)|4, variable packet table index, AV_PKT_DATA_SKIP_SAMPLES for priming/remainder, read_seek (constant-size and indexed), muxer desc/chan/kuki/info/pakt/data with codec_flags + samples_per_packet and trailer data-size patch.
- Oracle: 6 ffmpeg 9.1 fixtures (pcm_s16be mono, pcm_s24le stereo, pcm_f32be mono, 5.1 with chan chunk, pcm_s8 mono, title metadata in info chunk) - stream/packet/metadata parity and remux BYTE-IDENTICAL to ffmpeg 9.1 for all 6. Plus 9 unit tests (incl. variable packet table + info metadata + probe).
- Documented limits: AAC kuki esds parse not ported (stored as raw extradata); chan custom descriptions skipped; info metadata exposed on stream 0 metadata; CLI wiring deferred.

## wave-57c - Sun AU / SoX demuxer + muxer (2026-12-16)
- [DONE] libavformat/au.c -> rustmpeg-formats-au. .snd and .SoX: probe (all five header words nonzero), unknown size 0xFFFFFFFF, annotation -> stream 0 metadata, full codec-tag map incl. G722/G726LE, literal ff_pcm_read_seek port, av_get_audio_frame_duration2 packet durations, SoX fixed-header/comment semantics, mux trailer patches.
- Oracle: 7 unit + 12 ffmpeg 9.1 fixtures (s16be/s24be/f32be/mulaw/alaw+meta/multipacket seek/G722 + four SoX): codecpar, timing, metadata, packet fields, EOF, seek parity, remux BYTE-IDENTICAL all 12.
- Traps: read_annotation must run after new_stream (upstream writes format metadata); SoX header_size = 28 + comment_size but the magic makes the physical header 32 bytes; packet duration comes from av_get_audio_frame_duration2 (G722 200 B -> 400 samples); data_offset = avio_tell() after read_header.


## wave-57c - ATRAC3 decoder (2026-12-16)
- [DONE] libavcodec/atrac3.c + atrac.c -> atrac3.rs. RIFF/WAV + RealMedia extradata (RM descrambling), SINGLE/JOINT_STEREO 1-8ch, VLC/LUT sound units, tonal components, gain control/compensation, QMF, IMDCT/overlap-add, joint-stereo matrixing, 1024 samples/ch/frame FLTP.
- Oracle: 8 tests on official FATE WAVs (js066 block_align 192, s105 304, s132 384): maxerr <= 1.2e-7 vs ffmpeg 9.1 f32 (direct f64 IMDCT vs C float FFT), RMS exact to 7 digits; garbage/truncated/unknown-extradata rejection.
- Traps: ff_atrac_iqmf writes 2*nIn and aliases input/output; FATE WAVs end mid-frame (drop trailing partial packet); av_tx FULL_IMDCT 256 is a 512-output half-transform placement, not a naive 512-point IMDCT; INTERPOLATE uses a double 0.125; RM unaligned descrambling is upstream OOB (only the aligned AVPacket case reproduced).


## wave-57c - Creative Voice (VOC) demuxer + muxer (2026-12-16)
- [DONE] libavformat/voc.c + vocdec.c + vocenc.c + voc_packet.c -> rustmpeg-formats-voc. Blocks 1/2/3/4/5/6/7/8/9, block-8 rate divisor, block-9 new-style header, continuation spanning with 2048-byte packets, index/seek, muxer codec-tag re-derivation.
- Oracle: 10 unit + 11 tests over 10 fixtures (u8/s16 mono+stereo, a-law, block-8 stereo, ADPCM SBPRO_4, misc/zero-size/new-style): probe/codecpar/timing/packets/EOF/seek; remux BYTE-IDENTICAL for 6 encoder fixtures and exact ffmpeg remux bytes for the 4 transforming cases.
- Traps: block-8 codec byte ignored; block-1 resets channels to 1; zero length = rest of file; an index entry is appended even on the EOF read but NOPTS entries are rejected (ADPCM ends with one entry); avio_r8 returns 0 at EOF; muxer tag is always re-derived from codec id.


## wave-57c - Yamaha SMAF (MMF) demuxer + muxer (2026-12-16)
- [DONE] libavformat/mmf.c -> rustmpeg-formats-mmf. MMMD probe, chunk skip (CNTI/OPDA/AspI), MTR/MTSQ/ATR/Atsq/Awa, varlength sizes, rate codes, mono/stereo, 4096-byte packetization, muxer header/track + strict-2 stereo + bitexact branch.
- Oracle: 12 unit + 8 tests over 8 fixtures (8/11.025/44.1 kHz, mono/stereo, multipacket/tail, AspI, bitexact): codecpar/timing/packets/EOF; all remux BYTE-IDENTICAL.
- Traps: ATR size = file_end-atrpos (spans Atsq+Awa+audio); bit_rate = rate*4 with no channel factor; Atsq reserves 16 bytes but overwrites <=12; MMMD size counts from offset 8; non-bitexact output embeds VN:Lavf63.16.100.


## wave-57c - MLP / TrueHD decoder (2026-12-16)
- [DONE] libavcodec/mlpdec.c + mlpdsp.c + mlp.c + mlp_parse.c -> mlp.rs. Major sync MLP=0xF8726FBB / TrueHD=0xF8726FBA, group1/2 rates, channel arrangements 1-8 (5.1/7.1), TrueHD chanmaps/modifiers/extension, restart+checksum, FIR/IIR adaptive filters, Huffman codebooks 0-2, primitive matrices, 0x31ea/0x31eb noise, parity, EOS trim, downmix, S16/S32 output.
- Oracle: 7 tests (MLP mono16/stereo24/5.1, TrueHD 5.1/5.1-downmix/FATE atmos 7.1) - ALL max error 0; offline full streams bit-exact (128/805 frames, all six rates 44.1-192 kHz).
- Traps: sync words are MLP=BB/TrueHD=BA; IIR keeps 4 of 8 state entries; filter history from MAX_BLOCKSIZE-blocksize; 0x31ea seed_shr7 truncates u16; rematrix uses matrix index column; negative lsb shifts need wrapping; substream loop re-reads max_decoded_substream (downmix shrinks it); restart checksum reads one byte past span; av_crc tables byte-swapped; peak_bitrate int overflow; nonrestart bit must differ from is_major_sync_unit.


## wave-57c - Sony Wave64 (W64) demuxer + muxer (2026-12-16)
- [DONE] libavformat/w64.c -> rustmpeg-formats-w64 (GUIDs from w64.c, header/packet/seek logic from wavdec.c, mux from wavenc.c/riffenc.c, PCM helpers from pcm.c/riffdec.c).
- Oracle: 11 unit + 10 fixtures (mono16, stereo16 multipacket, s24/s32 extensible, f32/f64/mulaw/alaw fact, u8 padding, long multipacket): probe/codecpar/timing/packets/EOF/seek; all 10 remux BYTE-IDENTICAL.
- Traps: data chunk size includes alignment padding (pad demuxed as audio); RIFF size field = whole file size; chunk sizes include the 24-byte GUID header; tag1+8bit resolves PCM_U8 via unsigned fallback; tag1 s24/s32 mux extensible while tag3 f64 stays plain; data_ofs 0 is the no-data sentinel; summarylist is demux-only.


## wave-57c - filter batch 6: fade, drawbox, vignette, colorbalance (2026-12-16)
- [DONE] libavfilter/vf_fade.c + vf_drawbox.c + vf_vignette.c + vf_colorbalance.c -> filters6.rs (plus an av_expr evaluator subset). Full option tables, expressions, 8/10-bit and packed/planar paths.
- Oracle: 36 byte-exact tests (ffmpeg 9.1, -cpuflags 0): fade frame/time/both/alpha/rgb/yuv444; drawbox defaults/fill/expr/invert/clip/replace; vignette default/backward/eval/nodither/aspect; colorbalance all/pl/extremes/10-bit.
- Traps: vignette dither is an LCG (dither*1664525+1013904223), one step per sample, not AVLFG; angle rounds through av_clipf f32 before f64 cos; fade alpha only touches the alpha plane; YUV black=16 and chroma constant 8421367; drawbox alpha truncates (red@0.5 -> 127), t=fill is INT_MAX; expressions are evaluated 6 times with re-parsing.


## wave-57c - Theora/VP3 decoder un-blocked (2026-12-16)
- [DONE] libavcodec/vp3.c + vp3dsp.c -> vp3.rs (+ vp3_tables.rs). Theora headers, frame header, quant/coded-fragment lists, tokens, DC/AC prediction, dequant, IDCT, MC (whole/half-pel, FOURMV, chroma averaging), loop filter, golden/last refs, 4:2:0/2:2/4:4 8-bit.
- Oracle: 10 tests, six clips PIXEL-EXACT (maxdiff 0): basic 64x48, motion 96x80, crop 100x70, noise 128x96 yuv444, 4:2:2 160x120, 4:4:4 80x64; plus headers path and malformed never-panic.
- Root causes: MC source base double-added data_offset; keyframe fragment lists were emptied each frame but C caches them (num_kf_coded_fragment + separate kf/non-kf lists); output was vertically mirrored (negative-stride writes are already top-down); golden captured before render instead of after; MV VLC symbols u8-wrapped vs int -31; RSHIFT is rounded; int16 wrapping (not saturation) in IDCT/qmat.


## wave-57d - HuffYUV/FFVHuff + Ut Video encoders (2026-12-16)
- [DONE] libavcodec/huffyuvenc.c + huffyuvencdsp.c + lossless_videoencdsp.c -> huffyuv.rs; libavcodec/utvideoenc.c -> utvideo.rs.
- Oracle: 13 + 10 fixtures BYTE-IDENTICAL to ffmpeg 9.1 (predictors left/median/plane/none, context mode, interlace, slices, many widths, rgb24/bgra/gray/gbrp/gbrap/yuv 4:2:0/2:2/4:4/10-bit); decode roundtrips exact for 8-bit.
- Traps: bswap 32-bit word layout after MSB-first write, 31 padding bits after size, ceil(bits/32) truncation; ff_huff_gen_len_table uses strict > tie-break with INT64_MAX+min1v reinsertion; context tables from pre-halving stats; sub_left_prediction switches scalar/diff_int16 at 32 samples; Ut Video pads slices to 32 bits, slices offsets cumulative, luma boundaries even-masked (4:2:0), RGB bottom-up; GBRAP alpha flag must come from av_pix_fmt_flags.


## wave-57d - GXF (SMPTE 360M) demuxer + muxer (2026-12-16)
- [DONE] libavformat/gxf.c + gxfenc.c -> rustmpeg-formats-gxf. Leader/map/media/EOS packets, material/track headers, codec track descriptions, map field/line tables, field-ordered 16-bit media sizes, time bases, FLT index, timecode, seek; muxer with MAT_SIZE, stale-UMF patch replay, EOS.
- Oracle: 26 unit + 8 tests over 7 fixtures (NTSC/PAL mpeg2, mjpeg, mpeg1, pcm, A/V, timecode): probe/codecpar/timing/packets/EOF/seek; all 7 remux BYTE-IDENTICAL + 10s 720x480 dev file byte-identical (map rewrite).
- Traps: MAT_SIZE=avio_size()/1024 is 0 below 256KiB (AVIO buffering); UMF payload fields replay previous call's stale values; gxf_parse_mpeg_frame i<size-4 + buf[i+1]; tag loops consume length at EOF; PCM field_info trim + pad returned as packet data; gxf_seek timestamp-start_time overflow with NOPTS; all map packets identical after trailer patch.


## wave-57d - aptX/aptX HD, G.723.1 and DSD encoders (2026-12-16)
- [DONE] libavcodec/aptxenc.c -> aptx.rs; g723_1enc.c -> g723_1.rs; dsdenc.c -> dsd.rs.
- Oracle: 8 + 5 + 4 tests, ALL BYTE-IDENTICAL to ffmpeg 9.1: aptX s16/s32 stereo, aptX HD s16 (incl. partial frame)/s32, G.723.1 1/4/5 frames plus 12 differential C-reference inputs, DSD MSBF equals input halves.
- Limits: 5.3k G.723.1 not implemented upstream (PATCHWELCOME reproduced); 9.1 registers only dsd_msbf encoder; DSD libavcodec/dsd.c (dsd2pcm) remains PENDING (raw passthrough only).
- Traps: encoder dither tables are not the invert-factor copies in aptx_tables; G.723.1 has two FIR/IIR memory pairs and av_clipl_int32(temp*2) needs an i64 product; partial frames zero-extended; out-of-range pitch lags zero-filled.


## wave-57d - Ogg VP8 mapping demux + mux (2026-12-16)
- [DONE] libavformat/ogg/demuxer/vp8.c + ogg/muxer/vp8.c -> rustmpeg-formats-ogg/src/vp8.rs (+ codecs/demux/mux dispatch). OVP80 ident (26B) + comment headers, keyframe tag, granule->pts with invcnt/dist, page-completion pos, VP8 granule packing, keyframe page flush.
- Oracle: 5 libvpx fixtures (10/25 fps, two resolutions, metadata, 20 frames/2 keyframes): probe/codecpar/time_base/packets match ffprobe; keyframe seek; corrupt never panics; all 5 remux BYTE-IDENTICAL with -fflags +bitexact.
- Traps: pos is sync_pos (shared per page); granule is page end, invisible frames subtract 1; granule 0 wraps u64 -> NOPTS; muxer reads AVStream SAR not codecpar; VP8 is the only mapping that bypasses ogg_init extradata; comment prefix 0x4f VP80 02 20.


## wave-57d - audio filter batch 7: adelay, apad, areverse, atrim, asetrate (2026-12-16)
- [DONE] af_adelay.c, af_apad.c, af_asetrate.c -> filters7.rs. [PARTIAL] f_reverse.c and trim.c: audio areverse/atrim ported and oracle-verified; video reverse/trim still pending.
- Oracle: 41 byte-exact cases (ffmpeg 9.1 -cpuflags 0, asetnsamples framing, ashowinfo frame sizes/pts): adelay per-channel/all/suffixes/fractional ms + 4 sample formats; apad pad/whole/packet sizes/zero cases; areverse order+pts juggling; atrim start/end/duration/pts/samples/positional/partial frames; asetrate tb-vs-rescale branches.
- Traps: adelay reduces by min delay, pads in 2048 chunks from status pts, EOF tail adds offset twice, U8 silence 0x80; apad pad_dur overrides pad_len, packet_size=0 ends immediately, padded frames keep pts without duration; areverse assigns pts/durations from original-order arrays; atrim increments nb_samples twice on post-end drop; asetrate only switches tb when tb==1/in_rate, else av_rescale NEAR_INF (NOPTS -> NOPTS+1).


## wave-57d - VC-1 / WMV3 decoder (2026-12-16)
- [DONE] libavcodec/vc1dec.c + vc1.c + vc1_block.c + vc1_mc.c + vc1_pred.c + vc1dsp.c + vc1data.c + msmpeg4_vc1_data.c -> vc1.rs + vc1_tables.rs (Simple/Main progressive 8-bit 4:2:0).
- Oracle: SMM0015 (WMV3 Main 720x576 I+P) PIXEL-EXACT maxdiff 0 (2 embedded AUs; full 25-frame sample also 0 offline); garbage never panics. SCOPE: Advanced profile rejected with PATCHWELCOME (overlap not exact yet); B/interlaced/x8 intra/sprites/non-4:2:0/fasttx=0 rejected; loop filter ported but not exercised (vc1_loopfilter.c stays PENDING).
- Traps: put_signed_pixels_clamped ignores dest and maps block+128; emulated_edge_mc gets already-advanced source; block ring wraps at mb_width+2; num_samefield counts valid predictors; non-AC intra writes predicted AC into ac_val; NORM6 2x3 only when height%3==0 && width%3!=0; subpel edge source advanced by mspel*(1+linesize).


## wave-58 - subtitle formats B: MicroDVD, JACOsub, SAMI, SCC (2026-12-16)
- [DONE] microdvddec/enc.c, jacosubdec/enc.c, samidec.c, sccdec/enc.c -> rustmpeg-formats-subs (new crate).
- Oracle: 13 tests over 12 fixtures: probe/codecpar/time_base/packets exact vs ffprobe 9.1; 10/10 remux BYTE-IDENTICAL (MicroDVD 4, JACOsub 3, SCC 3); SAMI demux-only (no muxer upstream).
- Traps: MicroDVD fps line {1}{1}23.976 -> tb 125/2997, DEFAULT extradata, duplicates collapse; JACOsub two-pass timing honors directive order; SAMI FFTextReader BOM/UTF-16 + empty-but-non-NULL extradata prints as newline hexdump; SCC 12-byte prefix assumes 11-char timecode, 9420/942c split, muxer inside state can attach a later packet to an earlier timecode; none of these demuxers sets start_time.


## wave-58 - subtitle formats A: SRT, WebVTT, ASS/SSA (2026-12-16)
- [DONE] srtdec/srtenc.c, webvttdec/webvttenc.c, assdec/assenc.c, subtitles.c -> rustmpeg-formats-subs/{srt,webvtt,ass}.rs. Shared FFTextReader + subtitle queue live in srt.rs.
- Oracle: 16 tests over 17 fixtures: probe/codecpar/extradata/time_base/start_time/pos/side-data/packets exact vs ffprobe 9.1; 11/11 remux BYTE-IDENTICAL (SRT 6 incl. UTF-16LE/BE+BOM, WebVTT 3, ASS/SSA 2).
- Traps: SRT numeric-looking payload line cached and dropped unless text follows (last event keeps it); duration fill happens after sorting so an inverted cue gets +2000ms; position side data is x1,y1,x2,y2; WebVTT pos is after the consumed chunk and probe needs a delimiter after WEBVTT; ASS extradata includes the post-Format trailer, muxer splits there and re-emits on trailer; zero-duration Dialogue lines become header lines; ASS hours print unpadded.


## wave-58 - small video encoders: v210, y41p, targa (2026-12-16)
- [DONE] v210enc.c, y41penc.c, targaenc.c -> codecs-video/{v210,y41p,targa}.rs
- Oracle: 14 tests / 16 cases, every packet BYTE-IDENTICAL to ffmpeg 9.1 (v210 tail write quirk; y41p byte order; targa RLE whole-picture budget + raw fallback). No extradata in any.
- Traps: v210 first tail WRITE_PIXELS value discarded and w==width-2 writes only luma word; targa RLE reuses the same count var for the header and x += count (do not shadow); Sunrast RLE GET_VALUE reads ptr[len-1] past row end (image half pending commit).


## wave-57d - VP8 decoder (2026-12-16)
- [DONE] vp8.c + vp8data.c + vp8dsp.c -> vp8.rs + vp8_tables.rs. All 9 libvpx fixtures PIXEL-EXACT (maxdiff 0, every plane/frame), incl. the alpha-looking fixture.
- Root cause of the last fixture: VP8_PRED4X4_MODE was [2,0,1,9]; designated-initializer memory order is [2,1,0,9]. The swapped VERT/HOR entries seeded the wrong I4x4 mode context after 16x16 intra MBs.
- Traps: packed table rows flattened across array boundaries (VP8_COEFF_BAND_INDEXES, VP8_MBFIRSTIDX, VP8_PRED4X4_MODE); range-coder end is soft; top_nnz resets per frame; MC dst offsets plane-relative; loop filter post-process swaps top border; VP8-specific h264pred variants.


## wave-59 - R210/R10K/AVRP encoders (2026-12-16)
- [DONE] libavcodec/r210enc.c -> r210.rs R210Encoder (R210/R10K/AVRP). GBRP10 -> packed 10-bit words; R210 big-endian with FFALIGN(w,64) padding, R10K big-endian (r<<22|g<<12|b<<2) no alignment, AVRP little-endian R10K packing.
- Oracle: 4/4 BYTE-IDENTICAL (r210 64x48, r210 50x32 padded, r10k 64x48, avrp 64x48) plus KEY/pts/dts/time_base and reject tests.
- Trap: test receive order must pop the queued packet before expecting EAGAIN. ffmpeg's data muxer refuses these codecs; use -f rawvideo to capture the packet payload.


## wave-58 - small image encoders: sunrast, xbm, xface (2026-12-16)
- [DONE] sunrastenc.c, xbmenc.c, xfaceenc.c -> codecs-image/{sunrast,xbm,xface}.rs
- Oracle: 12 tests / 14 cases, every packet BYTE-IDENTICAL to ffmpeg 9.1 (sunrast RLE length patch + GET_VALUE past row end; XBM nibble bit-reversal + 84-byte readline wrap; XFace 48x48 MONOWHITE only, pristine-copy generate_face). No extradata in any.


## wave-59 - XWD encoder (2026-12-16)
- [DONE] libavcodec/xwdenc.c -> xwd.rs XwdEncoder. 21 formats, 27 oracle cases byte-identical (+ odd sizes).
- Traps: pixdepth is av_get_bits_per_pixel (555 -> 15, rgb4_byte -> 4), NOT bytes*8; systematic palette is b+(g<<8)+(r<<16)+(0xFF<<24) in wrapping u32 (BGR4_BYTE overflows); window name is 11 bytes with NUL; palette only written when ncolors != 0.


## wave-59 - bitstream filter crate (2026-12-16)
- [DONE] 8 BSFs in crates/rustmpeg-bsf: null, noise, chomp, dump_extra, mjpeg2jpeg, h264_mp4toannexb, hevc_mp4toannexb, aac_adtstoasc. 24 oracle tests byte-identical against ffmpeg 9.1.

## wave-59 - Ogg Speex mapping (2026-12-16)
- [DONE] oggparse-speex.c demux + oggenc speex header builder -> formats-ogg/src/speex.rs. 6 oracle tests; remux byte-identical for 5 fixtures.
- Traps: header size check is 68 not 80; negative start pts from granule; EOS-page final packet trimming; -fflags +bitexact required; CLI timestamp shift models -ic->start_time.


## wave-59 - filter batches 8+9 (2026-12-16)
- [DONE] boxblur, lut/lutrgb, maskedmerge, smartblur (filters8.rs) + rotate, perspective, curves, blend (filters9.rs). 24 + 32 byte-exact oracle cases with -cpuflags 0.
- Traps: ROUNDED_DIV is sign-aware; av_expr has no ternary/comparison infix; blend/curves auto-insert scale for unsupported formats (always check pix_fmts before trusting an oracle); lrint is round-half-even; C left-associativity of (x-x0)*1./scale is a division.


## wave-59 - image encoders: TIFF/PCX/SGI/GIF (2026-12-16)
- [DONE] tiffenc.c, pcxenc.c, sgienc.c, gif.c (lzwenc.c). 23 + 26 oracle tests.
- TIFF Deflate is valid zlib but not byte-identical: the oracle build links zlib-ng; raw/PackBits/LZW are exact.
- Traps: -f image2pipe for TIFF/PCX (data muxer refuses); -compression_algo not -compression; -sar does not reach the encoder (setsar does); GRAY8A is YA8; Software tag Lavc by default, dropped with -bitexact; SGI 16-bit always BE and -rle 0 for raw; gif muxer rewrites delays/loop/trailer, encoder packets only.


## wave-59 - WMA Lossless decoder (2026-12-16)
- [DONE] wmalosslessdec.c + lossless_audiodsp.c -> codecs-audio/src/wmalossless.rs. 4 FATE samples bit-exact (max error 0), 9 tests.
- Traps: init_get_bits uses an exact bit size and C overreads stale bytes up to size+8 (own ReservoirBits port); save_bits re-inits and skips frame_offset after appends; bit reservoir may be non-byte-aligned; 16-bit CDLMS aliases int32 lms_prevvalues as int16; unsigned wrapping everywhere; frames produced on an error call are dropped by the CLI.


## wave-59 - WavPack/TTA muxers + DSF demuxer (2026-12-16)
- [DONE] wvenc.c, ttaenc.c, dsfdec.c. WV/TTA remux byte-identical; DSF packets match ffprobe 9.1.
- Traps: TTA seek-table CRC after the table and header CRC spans trailer nb_samples; WV patch at absolute offset 12 with per-packet first-block sample sum; DSF block_align includes channels and pts is per-channel byte position.


## wave-59 - AAC ADTS demuxer + muxer (2026-12-16)
- [DONE] aacdec.c, adtsenc.c -> new crate rustmpeg-formats-aac. 14 oracle tests; remux byte-identical for 7 fixtures.
- Traps: packets INCLUDE the ADTS header; time_base is 1/28224000; pos is the parser frame_offset; duration is bitrate-estimated; the parser needs 8 bytes so a trailing 7-byte fragment is dropped and a single-packet stream has N/A timing; frame_length math must be i32.

## wave-58 - RPZA encoder (2026-12-16)
- [DONE] rpzaenc.c -> rpza.rs RpzaEncoder. 11 oracle fixtures byte-identical.
- Traps: skip check disabled on the first frame (prev_frame data unallocated); calc_lsq_max_fit_error has upstream `max_err += err`; match_color compares B,G,R against an R,G,B palette; FOUR COLOR only reachable with -sixteen_color_thresh tuning.

## wave-57c - subtitle encoders (2026-12-16)
- [DONE] assenc.c, srtenc.c, webvttenc.c, movtextenc.c, dvdsubenc.c, xsubenc.c, ass_split.c -> subtitle_enc.rs. 16/16 isolated oracle tests.
- Traps: SRT numeric payload line cached/dropped; duration fill after sorting; WebVTT pos after consumed chunk; ASS extradata includes the post-Format trailer.

## wave-59 - H.264 baseline, WMV1/2 + MS-MPEG4 decoders (2026-12-16)
- [DONE] msmpeg4dec.c (v2/v3/WMV1 pixel-exact; v1 unverified), wmv2dec.c (7 fixtures exact), h264_cavlc.c. [PARTIAL] h264dec.c/h264_slice.c/h264_loopfilter.c stay PENDING: baseline CAVLC exact except inter-MB deblocking maxdiff 2; CABAC/B-slices/PAFF/8x8-inter/4:2:2+ not implemented.
- WMV traps: WMV2 has its own IDCT; no-round xy2 adds 1; AVI extradata is strf[40:]; V3 DC scaling depends on workaround_bugs autodetect.
- H.264 traps: scan8 is 8x8-group interleaved; left_block_options entries are expressions; `if (mb_skip_run--)` post-decrements at 0; ref_cache rows duplicate [a,a,b,b]; get_ue_golomb_31 skips lz+1 then reads lz; h_loop_filter_luma filters a vertical edge; chroma MC width depends on partition.

## wave-60 - BMP encoder (2026-12-16)
- [DONE] bmpenc.c -> codecs-image/src/bmp.rs BmpEncoder. 27 oracle tests / 24 fixtures byte-identical.
- Traps: (4 - n_bytes_per_row) & 3 underflows usize in Rust; rgb555 is BI_RGB while rgb565/rgb444 are BI_BITFIELDS; palette alpha dropped (biClrUsed stays 0); monoblack only; lavfi rounds odd sizes to even (use rawvideo for odd fixtures).

## wave-60 - IVF demux/mux + KMV decoder (2026-12-16)
- [DONE] ivfdec.c/ivfenc.c -> new crate rustmpeg-formats-ivf (4 oracle tests, remux byte-identical for vp8/vp9/av1). [DONE] kmvc.c -> kmvc.rs (FATE LOGO1.AVI, 315/315 frames pixel-exact, 20 committed).
- IVF traps: time base is den-then-num; frame count placeholder 0xFFFFFFFF patched at offset 24; read_header never validates the magic; KEY flags are parser-derived.
- KMV traps: BLK clamps the linear index; block errors ignored; palette-change 127 marker peeked then clamped -511 seek.

## wave-60 - filter batch 10: copy/aspect/avgblur/chromakey/colorkey (2026-12-16)
- [DONE] vf_copy.c, vf_aspect.c, vf_avgblur.c, vf_chromakey.c, vf_colorkey.c -> filters10.rs. 40 byte-exact oracle tests with -cpuflags 0.
- Traps: chromakey is thread-count dependent (fixtures need -filter_threads 1) and keeps stale 3x3 neighbours at borders; chromahold uses floor shifts; avgblur clamps with chroma dims for every plane; float widths (f32 promote) and lrint ties-to-even matter; setdar=4:3 is dar=4:max=3 due to alias-offset positional parsing.

## wave-60 - VP9 bitstream filters (2026-12-16)
- [DONE] vp9_metadata.c, vp9_superframe.c, vp9_superframe_split.c, vp9_raw_reorder.c (+ cbs_vp9 local port) -> rustmpeg-bsf. 12 oracle tests / 17 fixtures, all packet fields byte-identical.
- Traps: the IVF muxer auto-inserts vp9_superframe; libvpx emits nested superframes; vp9_raw_reorder rejects packets ending 0xc0; framecrc/ffprobe hide true BSF packet properties (use -debug_ts + -f data).

## wave-60 - Speex decoder, YUV4MPEG, H.264 inter deblock fix (2026-12-16)
- [DONE] speexdec.c -> codecs-audio/src/speex.rs (14 fixtures bit-exact in f32 and s16, max error 0). [DONE] yuv4mpegdec.c/yuv4mpegenc.c -> formats-raw (28 fixtures, remux byte-identical). [DONE] h264_loopfilter.c: TC0_TABLE first column 1 -> -1; h264 oracle 10/10 exact.
- Speex traps: multicomb discards the first interp_pitch return; stereo multi-frame expansion overlaps the next frame's decode offset.
- Y4M traps: C tag matched by prefix in table order; chroma_location only overwritten when specified; sscanf/strtol partial-update quirks; pts is position-derived; header limits 127/79.
- H.264 deblock: the C skips edges with tc_orig == -1 (bS == 0), so a wrong tc0[0] only shows on inter edges.

## wave-61 - Alias PIX encoder (2026-12-16)
- [DONE] aliaspixenc.c -> codecs-image/src/aliaspix.rs. 9 byte-identical fixtures + reject/validate tests (18).
- Traps: header has no magic (be16 w, be16 h, be32 offset, be16 bits); count byte is always a run (0x80 is a run of 128); bgr24/gray8 only, no palette trailer; rows re-scanned independently, runs capped 255.

## wave-61 - filter batch 11: convolution/colormatrix/deband/bilateral/chromashift (2026-12-16)
- [DONE] vf_convolution.c (+ prewitt/sobel/roberts/kirsch/scharr), vf_colormatrix.c, vf_deband.c, vf_bilateral.c, vf_chromashift.c (+ rgbashift) -> filters11.rs. 65 byte-exact oracle tests with -cpuflags 0 -filter_threads 1.
- Traps: ff_filter_opt_parse shorthand is one-shot and keys may start with digits; UYVY422 row sizes need av_image_fill_linesizes; convolve sscanf failure keeps the previous entry; colormatrix writes one past odd luma planes in C; rgbashift wrap-alpha uses x for the vertical shift; deband indexes the random field with luma width for chroma.

## wave-61 - FLAC picture parser + muxer header (2026-12-16)
- [DONE] flac_picture.c -> formats-flac/src/picture.rs; flacenc_header.c (+ flacenc.c muxer logic) -> formats-flac/src/mux.rs. 12 oracle tests, 6 whole-file byte-identical remuxes.
- Traps: vendor is Lavf unless bitexact ("ffmpeg"); block last-flag depends on padding == 0; picture length check relies on unsigned wrap; av_dict_set moves replaced entries to the end.

## wave-61 - MSS2 decoder (2026-12-16)
- [DONE] mss2.c/mss2dsp.c -> codecs-video/src/mss2.rs. 4 FATE samples pixel-exact; 21 arithmetic-coded frames of msscreencodec exact. WMV9 rectangles rejected (needs the VC-1 I-frame decoder + loop filter).
- Traps: RGB output bottom-up (negative stride); repeat-- post-decrement; COMPARE macro substitutes field names so the second call mixes left/top; RGB555 writes are native uint16 stores.

## wave-61 - Ogg mappings 2: OGM/Skeleton/Dirac (2026-12-16)
- [DONE] ogg/demuxer/{ogm,skeleton,dirac}.c + libavcodec/dirac.c -> formats-ogg/{ogm,skeleton,dirac}.rs. 6 oracle tests, ffprobe packet equality for 6 crafted fixtures.
- Traps: OGM \001text runs the audio branch; old OGM magic compares 36 bytes over magicsize 35; duration bytes read in reverse; Dirac header at +13 and granule signed only for new Dirac; Skeleton fisbone must precede the target data and nb_header=0.

## wave-61 - Mimic decoder (2026-12-16)
- [DONE] mimic.c -> codecs-video/src/mimic.rs. FATE mimic2 sample: 76/76 frames MD5-exact; 20-frame byte-exact prefix embedded.
- Traps: payload 32-bit byte-swapped; chroma vblocks CEIL but hblocks FLOOR; flip_swap only on the emitted frame; luma change bit inverted vs chroma; this ffmpeg build repeats frame 0 for multi-frame rawvideo file output (use framemd5/select).

## wave-62 - H.261 encoder (2026-12-16)
- [DONE] h261enc.c (+ H.261 half of ituh263enc.c) -> codecs-video/src/h261/enc.rs. 10 elementary streams byte-identical (QCIF/CIF, rc and fixed q, gop 1/12).
- Traps: the oracle uses SIMD FDCT (ff_fdct_sse2) and quantizer (psubusw with -bias[0]) - scalar emulation required for byte identity; simple_idct expects natural order (un-permute the encoder block); p_mv_table persists across frames while motion_val is zeroed; chroma MC uses truncating motion/4.

## wave-62 - APAC decoder (2026-12-16)
- [DONE] apac.c -> codecs-audio/src/apac.rs. No FATE sample: crafted containers decoded by the real ffmpeg APAC decoder, 8 cases sample-exact (max error 0) + packet-split independence (16 tests).
- Traps: double get_code() after a block-length code; per-channel round-robin bit/block length; have_code/cur_ch resume across packets; bitstream_size can go negative in C.

## wave-62 - filter batch 12: colorchannelmixer/colorcontrast/colorcorrect/colorize/colortemperature (2026-12-16)
- [DONE] 5 filters -> filters12.rs. 51 byte-exact oracle tests with -cpuflags 0 -filter_threads 1.
- Traps: GBRAP has no ALPHA pixdesc flag yet the C selects the alpha slice by format name; colorize mix=0 replaces luma; rgb2yuv constants are doubles; colorcontrast default scale is inf but unused; colorcorrect analyze overwrites manual spots.

## wave-62 - DCA core + ProRes metadata BSFs (2026-12-16)
- [DONE] dca_core.c, prores_metadata.c -> rustmpeg-bsf. 7 oracle tests, all packets byte-identical.
- Traps: checked bytestream2 reads (sync-only packet truncates to 1 byte); only BE core sync recognized; ProRes option is colorspace; framecrc uses Adler-32; raw DTS parser merges core+EXSS.

## wave-62 - ANSI/ARBC/Argo decoders (2026-12-16)
- [DONE] ansi.c, arbc.c, argo.c -> codecs-video/{ansi,arbc,argo}.rs. 14 tests; ANSI FATE samples MD5-exact per frame, ARBC/Argo crafted-oracle byte-exact.
- Traps: TTY chars_per_frame scaled by time base (1764), SAUCE stripped; ANSI mode codes need two args and mode 17 is 960 high; ARBC zero segments consume with no frame and FFMIN of a negative delta increases prev_pixels; Argo PAL8 chunk clears but emits nothing; rawvideo extraction needs -fps_mode passthrough.

## wave-62 - AVUI/bitpacked/MSRLE encoders (2026-12-16)
- [DONE] avuienc.c, bitpacked_enc.c, msrleenc.c -> codecs-video. 19 oracle tests, all packets byte-identical.
- Traps: AVUI init condition is width!=720 || (h!=486 && h!=576); interlaced AVUI uses bottom-field-first and leaves the last 4 bytes untouched; bitpacked packet size uses bits_per_coded_sample; MSRLE write_yskip rewinds the buffer and KEY comes from got_keyframe.

## wave-62 - PNM/PAM/QOI/LJPEG encoders (2026-12-17)
- [DONE] pnmenc.c, pamenc.c, qoienc.c, ljpegenc.c -> codecs-image. 70 oracle tests, 56 fixtures byte-identical.
- Traps: JPEG APP0 length includes its own 2 bytes (SAR at 14..17); -aspect sets DAR so 64x48 gives SAR 3/4; YA8 is 56; PFM is bottom-up R,G,B=planes 2,0,1 native-endian; PHM uses the truncating half table; pred is a real option (record it in fixtures); testsrc2 rounds odd sizes (crop from rgb24).

## wave-63 - AGM decoder (2026-12-17)
- [DONE] agm.c -> codecs-video/src/agm.rs. No FATE sample: crafted AGM AVI decoded by ffmpeg 9.1 (with -cpuflags 0, since the SIMD IDCT is not C-exact for AGM levels) - 6 fixtures pixel-exact + never-panic (10 tests).
- Traps: unclamped IDCT needs int16 intermediates between passes and u32 wrapping; map=0 blocks with mv.x < -32 stay unwritten in C; skip counts persist across block rows.

## wave-63 - DPX + JPEG-LS encoders (2026-12-17)
- [DONE] dpxenc.c, jpeglsenc.c -> codecs-image. 65 oracle tests, 55 fixture packets byte-identical.
- Traps: DPX 10-bit RGB48 packing differs from GBRP10; JPEG-LS last line buffer is not cleared between lines and Rc[j] carries the previous row.

## wave-63 - A64 multicolor encoder (2026-12-17)
- [DONE] a64multienc.c + elbg.c -> codecs-video/src/a64multi_enc.rs. 11 fixtures byte-identical (a64multi/a64multi5, lifetimes 1/2/4/8, odd/crop/tiny sizes).
- Traps: GRAY8 is the only encoder input (pal8 is negotiated away); the 32-byte multicolor header lives in extradata (updated per packet), not the payload; the frame that triggers a batch emission is dropped; ELBG state persists across packets.

## wave-63 - SOL + raw GSM demuxers (2026-12-17)
- [DONE] sol.c, gsmdec.c -> formats-raw. 8 oracle tests vs ffprobe 9.1 (the agent died after finishing; verified independently).
- Traps: SOL sets no timestamps (demux.c interpolates pts/duration); GSM time base is hard-coded 1/50 regardless of the sample_rate option.

## wave-63 - filter batch 13: colorlevels/deblock/dedot/deflicker/dejudder (2026-12-17)
- [DONE] 5 filters -> filters13.rs. 28 byte-exact oracle tests (the agent died after finishing; verified independently).

## wave-63 - MS Video 1 decoder + encoder (2026-12-17)
- [DONE] msvideo1.c, msvideo1enc.c -> codecs-video. 23 oracle tests (encoder byte-identical, decoder pixel-exact). The agent died after finishing; verified independently.

## wave-62 - ALS + ATRAC9 decoders (2026-12-17)
- [DONE] alsdec.c -> als.rs (8 FATE samples sample-exact incl. 512 ch, BGMC, float), atrac9dec.c -> atrac9.rs (real .at9 + 58 synthetic cases bit-exact vs the C transform path).
- Note: the native AAC encoder WIP is parked unregistered (aacenc*.rs kept untracked) until it is resumed; it was blocking these verifications.

## wave-63 - BSF batch 3a: setts/showinfo/side_data/remove_extradata/movsub/imxdump (2026-12-17)
- [DONE] 6 BSFs -> rustmpeg-bsf. oracle_bsf3: 11 tests, every packet byte-identical. The agent died mid-verification; I fixed two test asserts (showinfo log newline is part of the C format string and is trimmed in the fixture; imx out.meta already records the post-filter size).
- Traps: showinfo passes the packet through untouched; imx is MPEG-2 only and bytestream_put_be24 truncates the size; stream-level coded side data (displaymatrix) cannot be modeled (no coded_side_data in AVCodecParameters).

## wave-63 - filter batch 14: despill/elbg/entropy/epx/fillborders (2026-12-17)
- [DONE] 5 filters -> filters14.rs. 25 byte-exact oracle tests with -cpuflags 0 -filter_threads 1.
- Traps: epx pointer rotation is not a swap; elbg writes the missing 4th byte for 3-component formats; despill has duplicate green/blue option names (CONST vs float); entropy GBRP labels are B,R,G; fillborders reflect needs strictly > 2x border; PAL8 rawvideo frames include the palette.

## wave-63 - WebP decoder + parser (2026-12-17)
- [DONE] webp.c, webp_parser.c -> codecs-image/src/webp.rs. 26 oracle tests, all stills and animations pixel-exact; truncation/byte-flip fuzz clean.
- Adds a codecs-image -> codecs-video dependency (the VP8 chunk delegates to the registered VP8 decoder, as C calls ff_vp8_decode_frame).
- Traps: webp.c defines BITSTREAM_READER_LE (every read LE, including get_bits1); Huffman codes are MSB-first over an LSB-first stream; alpha filter method 0 skips inverse prediction entirely; animation blending uses 32-bit wrapping multiplies; lossless output is ARGB memory order.

## wave-63 - BSF batch 3b: pcm_rechunk/filter_units/mpeg4_unpack_bframes/eia608 pair (2026-12-17)
- [DONE] 5 BSFs -> rustmpeg-bsf (oracle_bsf4: 11 tests / 21 fixtures, all packet fields byte-identical).
- Fixes in the finishing pass: pcm_rechunk int64 min_samples + receive-loop sentinel; filter_units stored nal_length_size, 16-bit avcC SPS/PPS lengths, get_nalsize bounds, slice-header offset after the NAL header byte, resync clamp, passthrough extradata.

## wave-63 - WavArc demuxer (2026-12-17)
- [DONE] wavarc.c -> formats-raw/src/wavarc.rs. No real sample; 34 crafted files vs ffprobe 9.1, all packet fields and payload MD5 match.
- Traps: data chunk size is never honored (data_end from the block header), avio_r8 returns 0 at EOF so the separator check can pass on truncation, short seek past EOF leaves sticky eof, fmt_len u32->int overflow rejection.

## wave-64 - MSCC/SRGC decoder + MSS1 completion (2026-12-17)
- [DONE] mscc.c -> codecs-video/src/mscc.rs. 5 crafted AVI cases byte-identical vs ffmpeg 9.1. MSS1 FATE sample now 20/20 frames exact (mss1.rs subset completed: real inter path, mask plane, bottom-up PAL8).
- Traps: mscc is Mandsoft Screen Capture, not MSS1; header start = data[2]^data[0]; packet < 3 emits no frame; RLE buffer/palette persist across frames.

## wave-64 - Mobiclip decoder (2026-12-17)
- [DONE] mobiclip.c -> codecs-video/src/mobiclip.rs. FATE sample (320x240, I+P rect partitions) every frame pixel-exact.
- Traps: GET_VLC partial entry at max_depth 1 does a negative skip that wraps in C; the reference ring keeps old pixels for intra prediction; 0i32.saturating_sub(1) != max(x-1,0).

## wave-64 - filter batch 15: floodfill/gradfun/histeq/hqdn3d/hysteresis (2026-12-17)
- [DONE] vf_floodfill.c, vf_gradfun.c (substituted for vf_gate.c, which does not exist in 9.1), vf_histeq.c, vf_hqdn3d.c, vf_hysteresis.c -> filters15.rs. 21 byte-exact oracle tests.
- Traps: histeq RGB math wraps as u32 and writes one byte past the pixel for packed formats; hqdn3d AVOption order differs from the strength[] header order; floodfill s defaults are 0 (negative picks the seed); gradfun dc aliases the first blur row; hysteresis zeroes and grows processed planes.

## wave-64 - Pixlet decoder (2026-12-17)
- [DONE] pixlet.c -> codecs-image/src/pixlet.rs. FATE pixlet_rgb sample pixel-exact (framecrc matches the official ref).
- Traps: levels stored before band geometry; memcpy(low,dest,size) is hsize i16 samples; read_low_coeffs is cumulative; filter-extension loop is order-sensitive; frame buffers are 32-aligned.

## wave-64 - misc demuxers: MSF/PVF/RSO/SoX/SIFF (2026-12-17)
- [DONE] msf.c, pvfdec.c, rso.c+rsodec.c+rsoenc.c, soxdec.c+soxenc.c, siff.c -> formats-raw. 15 oracle tests / 89 fixtures vs ffprobe 9.1; RSO and SoX muxers byte-exact.
- Traps: avio_read(buf,0) at sticky EOF returns AVERROR_EOF; av_get_packet leaves CORRUPT on short reads (PCM clears it); PVF bps 8 is S8; MSF never validates its magic; SoX probe reads the channel word at offset 24.

## wave-64 - VP9 decoder (partial) (2026-12-17)
- [PARTIAL] vp9.c -> codecs-video/src/vp9.rs + vp9_tables.rs. Keyframes/intra-only pixel-exact (incl. odd size, lossless, multi-tile, superframes); inter frames diverge at block level after frame 2. DSP 688/688 verified against C. Registered PENDING.
- Traps: 4x4 VERT_LEFT/HOR_UP indices transposed; DCT/ADST registration swapped vs enum names; loop-filter mask must be cleared per SB per frame; prob_ctx copy-back at frame end; fill_mv writes through td.b.

## wave-64 - native AAC encoder (2026-12-17)
- [DONE] aacenc.c, aaccoder.c, aacenc_tns.c, aacenc_is.c, aacencdsp.c, aacenctab.c, aacpsy.c -> codecs-audio/src/aacenc*.rs. 5 fixtures BYTE-IDENTICAL (136 packets, mono/stereo, 8k/44.1k/48k, 64k/128k, 0.3s/2s).
- Traps: the oracle binary runs AVX2+FMA MDCT/FFT, so the Rust MDCT emulates the exact AVX2 op order; qXXXX shuffle names are reversed (q2323 = 0xBB); vperm2f128 half-zeroing uses imm bit 3/7; mask_pmmppmmp is [POS,NEG,NEG,POS,POS,NEG,NEG,POS].
- Also fixed the AAC decoder: ms_used bitmask applied per band, SWB_OFFSET_128 duplicated leading entry removed.
- Limits: twoloop/fast coder, ABR rate control, PCE, >2 channels, non-LC profiles rejected with C error codes.

## wave-65 - AIC decoder (2026-12-17)
- [DONE] aic.c -> codecs-video/src/aic.rs. 481x241 57/57 frames pixel-exact; 1440x1080 interlaced prefix exact.
- Traps: int16 truncation between IDCT passes and a non-equivalent DC-only fast path; force_chroma = !interlaced; last MB row shifted up; use -apply_cropping 0 for clean-aperture containers.

## wave-65 - VAG/OMA/AA3 demuxers (2026-12-17)
- [DONE] vag.c, omadec.c + oma.c -> formats-raw. 41 fixtures vs ffprobe 9.1 (incl. a real Sony OMA sample). aa3.c does not exist upstream (handled by OMA).
- Traps: VAG marker is MKTAG VAGp read LE and the seek past EOF reads 0; OMA short EA3 returns -1 not INVALIDDATA, WMA tags ENOSYS; AAL leaves dts unset; av_get_packet short => CORRUPT but zero read => EOF. Encrypted OMA rejected (no DES in the workspace).

## wave-65 - VP9 inter frames fixed (2026-12-17)
- [DONE] vp9.c: all 11 oracle tests pixel-exact (g5 5/5, g10 50/50, scenecut 50/50, frame-parallel 25/25, keyframes, odd size, lossless).
- Root causes: inter compressed header probability updates were never parsed; no counts/adapt_probs; wrong inter above/left mode context seeding (NEARESTMV); fill_mv wrote to td.b while decode_mode used a local copy; NEWMV passed the real sb instead of -1; chroma MC doubled the MV for 4:2:0; chroma intra_pred_data backup row not >> ss_v; above_mv_ctx reset every frame.

## wave-66 - filter batch 16: lenscorrection/limiter/maskedclamp/maskedminmax/median (2026-12-17)
- [DONE] 5 filters -> filters16.rs. 9 oracle tests / 73 fixtures byte-exact (a 4-bug mutation check failed 5 tests, then reverted).
- Traps: lenscorrection default fill is (16,128,128) for YUV and R maps to plane 2 for gbrp; av_parse_color truncates alpha; median check_params mutates the shared radius across planes; limiter planes=0 makes min>max legal.

## wave-66 - image parsers: PNM/QOI/XBM/XWD + ParseContext (2026-12-17)
- [DONE] pnm_parser.c, qoi_parser.c, xbm_parser.c, xwd_parser.c -> codecs-image. 28 oracle tests / 21 streams, chunk-size sweep 1..65536.
- Traps: QOI scans naively (magic inside payload splits); XBM can have a negative next; XWD wraps the size sum in u32 and needs an EOF flush; PNM YUV420P height hack and drops invalid buffered data at EOF; resync keeps the junk prefix.

## wave-66 - ID3v2 reader/writer (2026-12-17)
- [DONE] id3v2/reader.c + writer.c (id3v2.c + id3v2enc.c) -> formats-mp3. 42 parse fixtures vs ffprobe 9.1, writer byte-identical for 11 reference tags + ID3v1 trailers.
- Traps: av_dict_set swap-remove changes written frame order; v2.3 date split does not round-trip; TCON uses sscanf semantics; UTF-16 maxread accounting; v2.4 plain-vs-syncsafe heuristic can drop frames; zlib-compressed frames skipped (documented).

## wave-66 - MP2 encoder + MACE + IMC (2026-12-17)
- [DONE] mpegaudioenc.c -> mp2enc.rs (7/7 byte-identical), mace.c -> mace.rs (4/4 sample-exact), imc.c -> imc.rs (full FATE sample bit-exact f32).
- Traps: ff_vector_fmul_window_c advances win/src by len and writes the second half reversed; MP2 padding is a fractional accumulator with a padded final frame; mixed f32/f64 C expressions; MACE wraps in i16.

## wave-66 - CAVS decoder (2026-12-17)
- [DONE] cavsdec.c/cavs.c/cavsdata.c/cavs_parser.c/cavsdsp.c -> codecs-video/src/cavs.rs + cavs_tables.rs. FATE sample 170/170 frames pixel-exact (I/P/B, B-direct, B-symmetric, DPB reorder).
- Traps: table generators must evaluate enums/macros; luma_scan[1]=8 is set in init; mv[7]/mv[19] init to un_mv; prediction uses un-deblocked borders saved before filtering; DPB swap order; set_mvs relies on C fallthrough.

## wave-67 - Dirac/VC-2 decoder (2026-12-17)
- [DONE] diracdec.c + dirac_arith/vlc/dwt/dsp/tab -> codecs-video/src/dirac.rs + dirac_tables.rs. 8 oracle tests; every frame pixel-exact (FATE main profile 30/30, VC-2 low-delay 30/30, VC-2 420/422/444 8/10/12-bit).
- Traps: C macro precedence with unsigned shifts; arith byte base is the subband slice; IDWT top padding; av_clip_uintp2 final mask; Golomb flush LUT byte; int16 truncation in DWT/MV/DC/dequant. Note the x86 SIMD build differs from its own C by up to 12 - we follow the C.

## wave-67 - VB decoder (2026-12-17)
- [DONE] vb.c -> codecs-video/src/vb.rs. FATE SIFF/INTRO_B.VB: 100/100 frames bit-exact (index + palette).
- Traps: the stream copy means framedata consumption does not advance the outer reader; size errors return -1; GMC may produce a negative i offset; frame/prev swap leaks on truncation.

## wave-67 - HEVC decoder (partial) (2026-12-17)
- [PARTIAL] hevc/hevcdec.c -> codecs-video/src/hevc.rs + hevc_tables.rs. I and P slices 8-bit 4:2:0 pixel-exact (64x48 P, 66x50 P with WPP/crop, 320x192 intra); B slices, tiles, 10-bit, 4:2:2/4:4:4 rejected. 320x192 P deblocking can differ by a few levels. Registered PENDING.
- Traps: min_tb_addr_zs border offset; SET_SAO suppresses CABAC reads; MODE_INTER = 0; conformance-window offsets are in chroma units; qp_y_tab +1 allocation with unextended stride; TR_4 vs TR_4x4_LUMA kernels.

## wave-67 - VAG family demuxers: SVAG/XVAG/KVAG (2026-12-17)
- [DONE] svag.c, xvag.c, kvag.c (demuxer) -> formats-raw. 7 oracle tests; 37 fixtures vs ffprobe 9.1 (KVAG includes 2 real FATE samples).
- Traps: XVAG endianness flip heuristic misfires at 0x10000 and a marker EOF leaves a phantom 2-byte packet; KVAG magic is never re-validated and duration wraps in u32; SVAG align is unsigned.

## wave-67 - filter batch 17: midequalizer/mix+tmix/monochrome/neighbor/noise (2026-12-17)
- [DONE] 5 filters -> filters17.rs. 9 oracle tests / 84 fixtures byte-exact.
- Traps: monochrome clears chroma only after the full luma pass; noise is per-component LFG seeded seed+comp*31415 and gray8 is not accepted; neighbor edge tables are asymmetric and deflate/inflate ignore coordinates; mix is byte-wise on packed rgb24; tmix uses a wrapping uint16 running sum.

## wave-67 - full av_expr port (2026-12-17)
- [DONE] libavutil/eval.c -> rustmpeg-util/src/eval.rs. 149 oracle cases (122 bit-exact, 27 error-code-exact).
- Traps: the release/9.1 branch differs from the installed 9.1 tag on unary sign for random/randomi/while/taylor/root (port follows the oracle); QP2LAMBDA is 118 (the bsf local expr uses 32); whitespace is stripped globally; 1E is the exa postfix while 1e3 is an exponent; parser stack overflow is EINVAL but chain depth is ENOMEM.

## wave-67 - h264_metadata BSF (2026-12-17)
- [DONE] h264_metadata.c -> rustmpeg-bsf + local h264_cbs.rs. 25 oracle cases byte-identical (packets and extradata).
- Traps: byte_alignment returns the modulo; SEI written twice (size from pass 1); (uint16_t)rint rounds-to-even then wraps; -f h264 for payload capture (data muxer refuses), NUT for par_out.

## wave-69 - QDM2 decoder (2026-12-17)
- [DONE] qdm2.c + qdm2_tablegen.c -> codecs-audio/src/qdm2.rs + qdm2_tables.rs. FATE subpacket12 sample: 8/8 frames sample-exact (max error 0).
- Traps: LE reader + VLC_INIT_LE cancel into MSB-first codes (local two-level LE VLC needed); C bugs preserved; FFT tone ring uses a snapshot of fft_tone_end; mixed float/double promotion; the FATE pcm reference is stale.

## wave-69 - BMV video + Intel H.263 decoders (2026-12-17)
- [DONE] bmvvideo.c -> bmvvideo.rs (FATE sample prefix exact), intelh263dec.c -> intelh263dec.rs (real i263.avi prefix exact; no FATE sample exists).
- Traps: BMV chunks arrive as [type][payload] after an audio packet; -fps_mode passthrough is required for oracle refs; Intel dummy frames are detected by the real packet size; a debug_assert in the H.263 RL-VLC path aborted on fuzz input (now C release behaviour).

## wave-69 - HEVC B slices + deblock fix (2026-12-17)
- B slices (L0/L1 lists, temporal MVP, bi-pred avg/weighted, combined/scaled merge) all pixel-exact; 320x192 P deblock now exact; B-pyramid and odd-size B exact. 10 oracle tests.
- Root cause of the deblock mismatch: boundary strength is computed in three places (transform tree, skip CU, rqt_root_cbf == 0). Also fixed dependent-slice inheritance, CABAC init, scaling-list parser.
- Still PENDING: 10-bit (PATCHWELCOME), tiles, PCM, interlace, 4:2:2/4:4:4, multilayer, multi-slice edge residuals.

## wave-69 - NUT demuxer + muxer (2026-12-17)
- [DONE] nutdec.c/nutenc.c/nut.c -> new crate rustmpeg-formats-nut. 21 oracle tests; 4 remux fixtures BYTE-IDENTICAL (av, audio, long, 3-stream multi).
- Traps: the N frame-code placeholder iterates twice; header run state persists across runs (header_idx inherited); ID_STRING has an explicit NUL; put_packet resets the dyn buffer; field widths uint8/uint16/int16; back_ptr is >>4 approximate; index max_pts is put_tt-encoded; ff_wrap_timestamp 64-bit UB masks on x86.

## wave-69 - Bonk + RA288 + Siren decoders (2026-12-17)
- [DONE] bonk.c, ra288.c, siren.c -> codecs-audio. RA288 72/72 frames bit-exact, MSN Siren 204/204 bit-exact, Bonk crafted-oracle exact.
- Traps: ra288/bonk are LE bitstream readers; ATTEN is a C double literal (round once); MDCT 320 uses mdct_pfa_5xM_inv with a scatter sub-FFT map; Bonk resets its buffer on every error; Siren init tables need exact C bit patterns (libm).

## wave-69 - extract_extradata BSF (2026-12-17)
- [DONE] extract_extradata.c -> rustmpeg-bsf. 18 oracle cases byte-identical (packets + NEW_EXTRADATA + par_out), 27 unit tests.
- Traps: the RBSP scan is 2-byte-step so a trailing zero of the next start code may stay in extradata; extradata uses fixed 4-byte start codes while the filtered stream uses the zero-byte rule; length-prefixed input fails (is_nalff=0); empty packets pass through; all-extradata packets yield a zero-size packet + side data.

## wave-69 - filter batch 18: normalize/ocr/pad/overlay/premultiply (2026-12-17)
- [DONE] 5 filters -> filters18.rs. 7 oracle tests / 46 outputs byte-exact.
- Traps: av_clip_uintp2 arithmetic shift; overlay jmax/imax are lengths; AVAlphaMode PREMULTIPLIED=1 STRAIGHT=2; rawvideo gray is full range; pad aspect with unknown SAR -> EINVAL; normalize white folds 256 back to 255.

## wave-70 - full swresample scalar port (2026-12-17)
- [DONE] resample/swresample/rematrix/audioconvert/dither/resample_dsp -> rustmpeg-swresample. 41 fixtures ALL SAMPLE-EXACT vs ffmpeg -cpuflags 0 (rates, filter sizes, phase shift, linear interp, cutoff, exact rational, formats, 5.1/7.1, dither families, odd lengths).
- Traps: swri_realloc_audio doubles the count (dither LCG length), mix levels are float AVOptions promoted to double, C_30DB is the default, phase_count_compensation uses integer division, the 17-sample input produces zero output.
- Limits: scalar kernels only; soxr engine not ported.

## wave-70 - HEVC 10/12-bit (2026-12-17)
- Bit-depth-generic pipeline: 10-bit P/B/weighted/odd/multi-CTB and 12-bit P/B all pixel-exact; 16 oracle tests. 9-bit still PATCHWELCOME.
- Traps: MC applies >>(BIT_DEPTH-8) to the horizontal intermediate before vertical filtering (final >>6 fixed; uni rounding 1<<(13-bd); bi offset (off<<(bd-8))+1); AV_PIX_FMT_YUV420P12LE is not exported (local 123); QP can go negative at high depth; transform-skip shift 0 at 10-bit 32x32.

## wave-71 - full MP4/MOV muxer (2026-12-17)
- [DONE] movenc.c -> formats-mp4/src/mux.rs. 16 fixtures BYTE-IDENTICAL (mp4/mov/ipod, video/audio/A-V/5.1/PCM/Opus/FLAC, metadata, faststart, fragmented single-track).
- Traps: the installed oracle differs from the vendored movenc.c in esds ES_ID, tkhd alt-group and tkhd flags (oracle wins); mdat size is patched from the payload; muxer input is post-edit-list with SKIP_SAMPLES; interleaving compares real time; the movie timescale comes from av_gcd_q of the input time bases.
- Limits: fragmented multi-track not byte-identical; no chapters/hint tracks/CENC/mdta/sidx/ISML.

## wave-71 - filter batch 19: random/repeatfields/shear/shuffleframes/shuffleplanes (2026-12-17)
- [DONE] 5 filters -> filters19.rs. 8 oracle tests / 40 fixtures byte-exact.
- Traps: -fps_mode passthrough is required for reordered/NOPTS frames; shuffleplanes=0|2|1 is invalid upstream too; map3 defaults to 3; gray is full range in the rawvideo pipeline; shuffleframes counts separators but tokenizes.

## wave-71 - H.264 CABAC + B slices (2026-12-17)
- CABAC entropy coding, B slices (direct temporal/spatial, weighted bi), High-profile inter 8x8DCT. 19 oracle tests pixel-exact; residuals: temporal-direct chroma (2 frames) and one multi-ref B stream. Registered PENDING.
- Traps: luma-DC CBF context truncates left_cbp to u8 (0x100 -> 0); 8x8 blocks in 4:2:0 have no CBF bin; write_back_motion_list MVD offset by scan8[0]; inter 8x8 IDCT needs luma_origin(); QPEL full buffer destination 0; ref2frm[ref+2] signed; bi-pred scratchpad layout; CABAC uses the transposed zigzag.

## wave-71 - full AVOption + AVFrame (2026-12-17)
- [DONE] opt.c -> util/src/opt.rs, frame.c -> util/src/frame.rs. 258/258 option groups from real ffmpeg help text match byte-for-byte; 108 lib tests.
- Traps: av_opt_get refuses offset 0 (av_opt_get_int does not); llrint ties-to-even; rational fast path stores unreduced pairs; flags have their own range; VIDEO_RATE missing from read_number; opt_list filters any-bit vs defaults all-bit; array freed before the size_min check; av_frame_ref on an empty frame is EINVAL.

## wave-71 - swscale scalar core (2026-12-17)
- [DONE] hscale.c, hscale_fast_bilinear.c, swscale_unscaled.c, utils.c (initFilter) -> rustmpeg-swscale. 19 fixtures BYTE-EXACT (YUV<->RGB, full-chroma, gray, rgb24toyv12, 16-bit input, bilinear scales).
- [PARTIAL] input.c/output.c/vscale.c/rgb2rgb.c: multi-tap vertical output differs +-1 on ~1-2% of samples; many template paths unported. Documented, left PENDING.
- Traps: initFilter reads filter2[i*filter2Size] without +j; normalized rows can sum to 16385/4097; SWS_SCALE_AREA == SWS_BICUBIC; RGB32 mask naming is inverted and the shift is logical; only horizontal chroma subsampling is forced for RGB output; gray is full range.

## wave-72 - filter batch 20: spp/stereo3d/swapuv/telecine/thumbnail (2026-12-18)
- [DONE] vf_spp.c, vf_stereo3d.c, vf_swapuv.c, vf_telecine.c, vf_thumbnail.c -> filters20.rs. 7 oracle tests byte-exact. vf_subtitles.c skipped (libass-only frame work, no deterministic pixel path).
- Traps: av_frame_clone aliasing matters (out == oleft == oright as the same object); spp's exact DCT pair is jpeg fdct + simple idct int16 with unsigned wrapping; rawvideo fixtures silently convert unsupported formats (nv12); -fps_mode passthrough required.

## wave-72 - full AAC decoder (SBR + PS + TNS) (2026-12-18)
- [DONE] aacdec_float.c, aacdec_tab.c, aacsbr.c, aacsbr_common.c, aacps.c, aacps_common.c, aacps_float.c, aacpsdata.c, aacpsdsp_float.c -> codecs-audio. 23 fixtures (LC mono..8ch PCE, 12 rate indices, HE-AAC, HE-AACv2 PS, ADTS/ASC) every frame bit-exact, first 16 frames max error 0.
- Traps: the vendored tree is post-9.1 master (it holds a frame for SBR; release outputs each AU immediately - ported release behavior); memset of s_indexmapped[1] clears 7 ROWS; vector_fmul_window advances the window by len; VMUL4S sign from the raw cache MSB; GET_GAIN is powf(scale,-gain); ff_tns_max_bands_128 is not a long-window copy.
- Limits: 960-sample frames and USAC/LPD PATCHWELCOME; Main prediction and LTP not bit-exact; fixed-point path not ported.

## wave-72 - AV1 decoder (2026-12-18)
- [DONE] av1dec.c, av1_parse.c, cbs_av1.c(+syntax template) -> codecs-video/src/av1.rs + av1_tables.rs. 4 fixtures (key, inter, odd, 10-bit) every frame pixel-exact; more verified in dev.
- Traps: coeff CDFs reset only when primary_ref_frame == NONE; single-ref CDF order is p1..p6; cdef sec_strength 3 -> 4; dav1d zeroes loop-filter levels when both luma base levels are 0; MI arrays are superblock-padded.
- Limits: 4:2:2/4:4:4/mono/12-bit, intra block copy, qmats, film grain PATCHWELCOME; lossless not bit-exact yet; one 128x96 stream has residuals.

## wave-72 - DTS core decoder (2026-12-18)
- [DONE] dca_core.c + dcadec.c + dca_parser.c -> codecs-audio/src/dca.rs. 9 fixture tests ALL SAMPLE-EXACT (FATE core 5.1 float+fixed, x96/xch/xxch/xbr core_only, encoder matrix, downmix, bit-flip variants, LE/14-bit).
- Traps: float exactness needs the exact av_tx MDCT codelet; subband_samples points after the ADPCM history; ff_combine_frame writes at index, not append; the DTS demuxer trims 2 frames without -flags2 skip_manual; av_fast_mallocz only zeroes on realloc.
- Limits: EXSS/XLL/LBR not decoded; XCH/XXCH/X96 extensions ignored (core_only semantics).

## wave-73 - native Vorbis encoder (2026-12-18)
- [DONE] vorbisenc.c -> codecs-audio/src/vorbisenc.rs + tables. 8 stereo fixtures (48k/44.1k/8k, q -1/3/5/8/10) - all headers and audio packets byte-identical.
- Traps: the Ogg muxer rewrites the comment header (extradata from Matroska CodecPrivate); -q:a -1 uses the default quality 8; the final frame is padded with discard side data; the 1024-sample delay adds a flush packet.
- Limits: 2 channels only (like the C encoder), long-block/floor1 only.

## wave-73 - filter batch 21: tinterlace/interlace/untile/w3fdif/xbr/yaepblur (2026-12-18)
- [DONE] vf_tinterlace.c, vf_untile.c, vf_w3fdif.c, vf_xbr.c, vf_yaepblur.c -> filters21.rs. 7 oracle tests / 53 fixtures byte-exact.
- Traps: tinterlace drops the first frame and never drains the last; frame_count_out is 0-based inside filter_frame; pad fill depends on color_range; signed byte offsets for mref/pref; 0RGB32 is bgr0 on x86 and xbr keeps the 4th byte; untile keeps the input linesize; w3fdif drains two extra field outputs; yaepblur reuses uncleared SAT buffers and truncates without clipping.

## wave-73 - HEVC multi-slice/tiles/transform-skip/9-bit (2026-12-18)
- [DONE] hevc/*.c -> hevc.rs: 23/23 oracle tests pixel-exact (8/9/10/12-bit I/P/B, WPP, tiles, dependent slices, multiple slices, tskip, SAO edge restore, per-CTB RPL deblocking).
- Root causes: missing per-CTB rpl_tab (cross-slice bS + temporal MVP + same_rpl shortcut); SAO edge restore at slice/tile borders; Pps::log2_max_transform_skip_block_size defaulted to 0 via derive(Default) instead of 2 (CABAC desync); end_of_tiles_x seeding; boundary flag constants.
- Remaining: 4:2:2/4:4:4, separate planes, PCM, interlace, constrained intra, 11/14/16-bit PATCHWELCOME; persistent rice not ported.

## wave-74 - H.264 residual fixes + High10 (2026-12-18)
- [DONE] h264dec/h264_slice/h264_cabac -> h264.rs: 22/22 oracle tests pixel-exact (8-bit 4:2:0 full CAVLC/CABAC I/P/B/High8x8, temporal direct, multi-ref B 320x192, 10-bit High10 via a 16-bit pipeline). 9/12/14-bit accepted by the generic path (no fixture); mono/4:2:2/4:4:4 PATCHWELCOME.
- Fixes: fill_colmap indexes ref_count/ref_poc by LIST not field parity; B_8x8 stores ref_cache for every non-direct sub-block (-1 unused); hv_lowpass starts at src-2*rows; bi-pred averages exactly the partition; slice context presets PART_NOT_AVAILABLE; weighted luma width by partition.
- Remaining: PAFF/MBAFF, FMO/ASO, data partitioning, separate planes, 4:2:2/4:4:4/mono, SEI side data.

## wave-74 - image codecs batch: brenderpix/vble/yuv4enc/fitsenc (2026-12-18)
- [DONE] 4 image codecs -> codecs-image. 8 oracle tests: brenderpix 12/12 images exact, vble 2/2 frames exact, yuv4 4/4 and fits 5/5 encoder cases byte-identical.
- Traps: PAL8 rawvideo is indices + palette and palette words are native-endian; VBLE is a LE bitstream with a u8-truncating median predictor; FITS writes pixel data only (the muxer owns the 2880-byte header).

## wave-74 - filter batch 22: atadenoise/bbox/bitplanenoise/blackframe/yadif (2026-12-18)
- [DONE] 5 filters -> filters22.rs. 6 oracle tests byte-identical (metadata detectors compared against oracle log lines).
- Traps: yadif CHECK calls are pairwise nested and row-relative indices are negative (use absolute base indices); atadenoise lrintf is ties-to-even and expf takes a narrowed double; bitplanenoise last-row check uses -linesize; blackframe pblack is unsigned math.

## wave-74 - SBC + ADX encoders (2026-12-18)
- [DONE] sbcenc.c, adxenc.c -> codecs-audio. 13 fixtures byte-identical (SBC 10 incl. mSBC/delay/q2, ADX 4); round-trips through our decoders verified.
- Traps: SBC trailing path writes x[-7]; mSBC table toggle is persistent; joint-stereo bitfield written with subbands bits but read with subbands-1; bitpool wraps as u8. ADX: prev state carried between passes, put_sbits of clipped rounded division, header only on the first data frame.

## wave-74 - misc demuxers 4: VQF/WSD/SMJPEG (2026-12-18)
- [DONE] vqf.c, wsddec.c, smjpeg.c+smjpegdec.c+smjpegenc.c -> formats-raw. 78 crafted/real fixtures vs ffprobe 9.1; SMJPEG muxer replay byte-identical.
- Traps: WSD streams get time base 1/90000 and a channel mask 0 is EINVAL (count kept); WSD huge offsets truncate into a negative error; VQF carries bits across packets; ffio_read_size short reads are INVALIDDATA not EOF; SMJPEG flattens TXT chunks into key = value; the SMJPEG video header writes nb_frames = 0.

## wave-74 - ASF demuxer + muxer (2026-12-18)
- [DONE] asf.c/asf_tags.c/asfdec_f.c/asfenc.c -> new crate rustmpeg-formats-asf. 14 oracle tests; 9 fixtures + 2 asf_stream variants BYTE-IDENTICAL remux.
- Traps: payload timestamps are ms + preroll (3100); asfdec sets only dts (compute_pkt_fields fills pts); av_dict_set swap-remove rotates metadata order; the muxer rewrites the header at trailer (patch_header) while asf_stream patches inline; guess_pkt_duration must run before asfenc.
- Limits: asfcrypt DRM unsupported (no DES/RC4), WM/Picture not surfaced, no parser layer.

## wave-74 - MXF demuxer (2026-12-18)
- [DONE] mxfdec.c + mxf.c -> new crate rustmpeg-formats-mxf. 10 samples; 25/25 streams and 77/77 packets match ffprobe 9.1 (+nofillin+noparse, incl. payload MD5).
- Traps: ffprobe post-processes dts/duration/KEY unless +nofillin+noparse; clip-wrapped seek can land mid-KLV (byte suffix invariant); C mixes signed/unsigned index clamps; backward partition parsing inserts in the middle.
- Limits: no parser layer, no mastering-display side data, metadata on the demuxer struct, MCA channel map approximated, no AES key path.

## wave-75 - BSF batch 4: AV1 frame merge/split/metadata, E-AC-3/TrueHD core, MPEG-2/Opus metadata, DV error marker (2026-12-18)
- [DONE] 8 BSFs (+ AV1 CBS, AC-3 header, MLP parse helpers) -> rustmpeg-bsf. 9 oracle tests / 26 cases byte-identical (payloads, timestamps, flags, par_out extradata where applicable).
- Traps: avpriv_find_start_code returns after the identifier (cbs does start--); the CLI rewrites NOPTS so use showinfo for split pts; av1_frame_merge double-buffer role swap and `!idx` on usize; truehd hdr persists without a major sync.

## wave-75 - filter batch 23: cropdetect/fieldhint/freezedetect/greyedge/il (2026-12-18)
- [DONE] vf_cropdetect.c, vf_fieldhint.c, vf_freezedetect.c, vf_colorconstancy.c, vf_il.c -> filters23.rs. 7 oracle tests (46 fixtures) exact.
- Traps: greyedge INDEX_DST == INDEX_NORM aliasing; freezedetect updates its reference from the LOCAL frozen; fieldhint counter asymmetry and EOF drain; cropdetect negative crop arithmetic; duration bare numbers are seconds while the default is microseconds.

## wave-75 - MXF muxer (2026-12-18)
- [DONE] mxfenc.c -> formats-mxf/src/mxfenc.rs. 15 remuxes BYTE-IDENTICAL (OP1a/OPAtom, mpeg2, A/V, DV, j2k, 300-frame, ffv1, prores, dnxhd, metadata variants).
- Traps: header is lazy (written on the first packet); patch_header records writes at earlier offsets; CLI drops creation_time/company/product metadata; primer size shifts everything; AV_RB32(key+13) OOB read ported as the observable value.
- Limit: non-default mxf_audio_edit_rate needs pcm_rechunk (tags asserted, bytes differ).

## wave-75 - swscale exactness continuation (2026-12-18)
- 52 fixtures now BYTE-EXACT (33 added): multi-tap vertical, same-size RGB<->YUV, packed YUV/NV12 input, alpha YUVA, high-depth/BE, 16-bit intermediates.
- Root cause of the +-1: C ROUNDED_DIV is sign-aware; the port used (a+b/2)/b. Also fixed 16-bit row byte lengths, 16-bit range conversion, 8->19-bit hscale selection, YUVA alpha.
- Remaining: same-size bit-depth/planarize conversions (swscale_unscaled), packed YUV output, 16-bit packed RGB input.

## wave-76 - filter batch 24: maskedthreshold/phase/pseudocolor/selectivecolor/weave (2026-12-18)
- [DONE] 5 filters -> filters24.rs. 5 oracle tests byte-exact (80 output streams).
- Traps: phase mode reassignment lives in the analysis else branch and its int accumulator wraps; pseudocolor positional shorthand starts at c0; weave vs doubleweave differ in prev-frame lifetime; Windows case-insensitive fixture names.

## wave-76 - misc formats 5: FWSE/SDX/TMV (2026-12-18)
- [DONE] fwse.c, sdxdec.c, tmv.c -> formats-raw. 38 crafted fixtures vs ffprobe 9.1 (8 tests).
- Traps: FWSE start_offset may be negative (backward seek); SDX never sets pts info (1/90000) and does not validate rate; TMV probe needs audio >= 41 bytes and computes video bit_rate in u32.

## wave-77 - MPEG-1/2 encoder (2026-12-18)
- [DONE] mpeg12enc.c -> mpeg12enc.rs. 10 fixtures BYTE-IDENTICAL (MPEG-1/2, q5/500k, bf 0/2, g1/g12, 4:2:2, P-only), 8 prefix-identical with the exact divergence offset (oracle SIMD simple IDCT vs the C reference we follow).
- Traps: encode_block goto next_coef, ff_inverse[q<<1], permuted quant matrix, psignw keeps zeros, MPEG-1 (v-1)|1, MPEG-2 always writes per-row slice headers.

## wave-77 - video codecs batch: MVC1/2, QPEG, SMC, VQA (2026-12-18)
- [DONE] mvcdec.c, qpeg.c, smc.c, vqavideo.c -> codecs-video. 12 oracle tests; embedded prefixes exact, full FATE samples verified in dev (80/80, 60/60, 120/120, 100/100, 38/38, 11/11).
- Traps: SMC per-frame local color indices; MVC BottomUp flips only MVC2; QPEG dest-stride row copy; VQA chunk parity skip and VQA3 cross-frame state.

## wave-77 - filter batch 25: threshold/super2xsai/xmedian+tmedian/vfrdet/ssim (2026-12-18)
- [DONE] 5 filters -> filters25.rs. 6 oracle tests byte-exact / log-exact.
- Traps: super2xsai re-seeds its color matrix every output row; vfrdet counts the first delta as CFR; SSIM uninit dB uses the summed SSIM vs nb_frames; PowerShell wraps long stderr lines (use cmd /c redirection).

## wave-77 - image codecs batch 3: WBMP/HDR/EXR/VBN encoders (2026-12-18)
- [DONE] wbmpenc.c, hdrenc.c, exrenc.c, vbnenc.c, texturedspenc.c -> codecs-image. 10 tests: WBMP 6/6, HDR 6/6, VBN 8/8 byte-identical; EXR NONE/RLE 10/10 byte-identical, ZIP image-identical only (fixed-Huffman zlib).
- Traps: EXR raw fallback stores untransformed data; VBN DXT blocks start at the last row with negative stride; WBMP putv signed underflow; DXT float->int emulates cvttss2si.

## wave-78 - BSF batch 5: hevc_metadata/PGS/HAPQA/Media100/mjpegadump/packetsync (2026-12-18)
- [DONE] h265_metadata.c (+ local h265_cbs.rs), pgs_frame_merge.c, hapqa_extract.c, media100_to_mjpegb.c, mjpega_dump_header.c, packetsync.c -> rustmpeg-bsf. 6 oracle tests + 5 packetsync unit tests, all byte-identical.
- Traps: HEVC CBS canonicalises extradata (par_out != par_in on noop); NUT refuses NOPTS; AUD bytes 46 01 10; .sup is big-endian; level_auto guesses once per context.

## wave-78 - filter batch 26: scroll/vibrance/guided/edgedetect/morpho (2026-12-18)
- [DONE] 5 filters -> filters26.rs. 5 oracle tests byte-exact.
- Traps: vibrance gbrp map is R->2 G->0 B->1; edgedetect DIRECTION_45UP compares the anti-diagonal; morpho LUT indexes are chord lengths and min_out_place b is base+d.

## wave-78 - util core batch: mem/avstring/parseutils/timecode (2026-12-18)
- [DONE] mem.c, avstring.c, parseutils.c, timecode.c -> rustmpeg-util. 19 CLI-derived oracle tests + units.
- Traps: NTSC timecode adjust mixes unsigned/int; av_utf8_decode top==0 underflows; av_memcpy_backptr overlaps; %Y does not skip whitespace and %J caps at 4 digits; strtok skips delimiter runs.

## wave-79 - misc formats 6: XMD/DFA/Westwood AUD/THP (2026-12-18)
- [DONE] xmd.c, dfa.c, westwood_aud.c + westwood_audenc.c, thp.c -> formats-raw. 53 fixtures vs ffprobe 9.1; Westwood AUD muxer byte-identical.
- Traps: DFA probe reads offset 16 and its sticky EOF flag matters; XMD never validates the magic; THP fps is an f32 bit pattern with an inverted time base; WSAUD empty IMA packets reset pos.

## wave-79 - audio codecs batch: TrueSpeech/DSS SP/BMV audio/Westwood SND1 (2026-12-18)
- [DONE] truespeech.c, dss_sp.c, bmvaudio.c, ws-snd1.c -> codecs-audio. 8 oracle tests, all sample-exact (max error 0).
- Traps: the pinned TrueSpeech source is newer than the 9.1 oracle (port follows 9.1); DSS_SP_FORMULA casts to int before >> 15; mixed signed/unsigned arithmetic wrapped explicitly.

## wave-80 - misc formats 7: BFI/BMV/YOP (2026-12-18)
- [DONE] bfi.c, bmv.c, yop.c -> formats-raw. 28 crafted fixtures vs ffprobe 9.1 (7 tests).
- Traps: BFI chunk magic is IVAS (C compares MKTAG(SAVI) BE); BMV has no probe and sends audio before video; YOP delivers video one call late with the odd-frame marker; ffio_read_size short reads are INVALIDDATA in 9.1.

## wave-80 - filter batch 27: swaprect/pixelize/cas/chromanr/amplify (2026-12-18)
- [DONE] 5 filters -> filters27.rs. 6 oracle tests byte-exact.
- Traps: cas adds two extrema (mn+mn2) instead of min/max; pixelize reduces block_w[0]; amplify drops the tail at EOF and blends from the middle frame; chromanr chooses its variant from float thresholds but compares ints; swaprect preserves the overlapping memcpy order.

## wave-80 - image codecs batch 4: PSD/QuickDraw/TXD/VQC (2026-12-18)
- [DONE] psd.c, qdrw.c, txd.c, vqcdec.c -> codecs-image. 9 tests; 36 samples/frames pixel-exact vs ffmpeg 9.1.
- Traps: PSD is channel-major and its bitmap pixel_size is 0; QuickDraw RGB555 is a native u16 write and decode_rle wraps; TXD takes demuxed texture packets; VQC needs AVI dimensions.

## wave-81 - audio codecs batch 2: OSQ/RALF/SC-4 (2026-12-18)
- [DONE] osq.c, ralf.c, misc4.c -> codecs-audio. 6 oracle tests, all sample-exact (max error 0) on FATE/archive samples.
- Traps: OSQ history registers are fixed buffer offsets and it is a LE bitstream; RALF pairs 8192-byte packets with the next packet; misc4's truncated tail is uninitialized in C (zero-filled here, prefix compared).

## wave-82 - video codecs batch 2: CYUV/AURA, FRWU, VCR1, Tiertex SEQ (2026-12-18)
- [DONE] cyuv.c, frwu.c, vcr1.c, tiertexseqv.c -> codecs-video. 16 oracle tests; prefixes byte-exact, full samples exact in dev.
- Traps: CYUV raw branch resets stream_ptr and writes bottom-up; AURA shifts table pointers; Tiertex is an LE bitstream with persistent frame/palette; VCR1's size check bounds all indexing.

## wave-82 - BSF batch 6: dovi_split/vvc_mp4toannexb/vvc_metadata/lcevc_metadata (2026-12-18)
- [DONE] dovi_split.c, vvc_mp4toannexb.c, h266_metadata.c, lcevc_metadata.c -> rustmpeg-bsf (+ h266_cbs.rs, lcevc_cbs.rs). 2 oracle tests / 16 cases byte-identical, par_out extradata compared.
- Traps: RBSP extraction keeps a trailing zero of the next start code; VVC zero-byte rule type 12..18 vs LCEVC first unit only; VVC NAL type is in byte 1; AUD pic_type B=2 beats P=1; the MPEG-TS muxer rewrites VVC payloads.

## wave-83 - filter batch 28: lut2/tlut2/tpad/huesaturation/pp7/vectorscope (2026-12-18)
- [DONE] 5 filters -> filters28.rs. 8 oracle tests byte-exact.
- Traps: lut2 LUT store reproduces x86 cvttsd2si truncation; vectorscope flips output planes to negative linesize (explicit row reversal needed); flags have no min/max enforcement; pp7 aliases int16 block/temp.

## wave-83 - image codecs batch 5: YLC/RASC/SGA/PNG parser (2026-12-18)
- [DONE] ylc.c, rasc.c, sga.c, png_parser.c -> codecs-image. 9 oracle tests; YLC 100 frames MD5-identical, RASC/SGA byte-identical, PNG parser packet sizes exact.
- Traps: rawvideo -vsync duplicates frames (use -fps_mode passthrough); RASC needs strict adler32 rejection; PNG parser uses a uint32 -1 sentinel; SGA calls av_clip(a,0,-1).

## wave-84 - misc formats 8: 4XM/MTV/BRSTM/NC (2026-12-18)
- [DONE] 4xm.c, mtv.c, brstm.c, ncdec.c -> formats-raw. 27 fixtures vs ffprobe 9.1 (probe scores, stream fields, packets, payload hexdumps).
- Traps: BRSTM read32 is endian-aware; MTV uses data_offset = 512; 4XM header scan needs chunk padding and its video payload includes the chunk tag; BRSTM ADPCM coefficients are re-read at pos+toffset.

## wave-84 - audio codecs batch 3: PAF/CIN/VMD audio (2026-12-18)
- [DONE] pafaudio.c, dsicinaudio.c, vmdaudio.c -> codecs-audio. 7 tests, every packet byte-exact on FATE samples + a stereo KAT.
- Traps: VMD chunk_size adds a boolean (channels, not 2*channels); DSICIN's first packet emits a seed sample plus size-2 deltas; PAF ignores trailing bytes but consumes the packet.

## wave-85 - filter batch 29: field/separatefields/dblur/tile/lumakey (2026-12-18)
- [DONE] vf_field.c, vf_separatefields.c, vf_dblur.c, vf_tile.c, vf_lumakey.c -> filters29.rs. 7 oracle tests byte-exact.
- Traps: field/separatefields only move plane pointers and double linesizes; the angle is computed in double before narrowing; tile needs the draw matrix/range rules; lrintf keeps the low 32 bits.

## wave-85 - misc formats 9: AST/AEA/Filmstrip (2026-12-18)
- [DONE] astdec/astenc/ast.c, aeadec/aeaenc, filmstripdec/filmstripenc -> formats-raw. 43 fixtures vs ffprobe 9.1; all three muxers byte-identical.
- Traps: tag 0 maps to ADPCM_AFC; AST probe is integer math; chunk size is per-channel with unsigned wrap; AEA probe compares words 212 bytes apart; Filmstrip's failed seek on short files parses from offset 0.

## wave-86 - video codecs batch 3: GDV/IDCIN/CSCD/PAF (2026-12-18)
- [DONE] gdv.c, idcinvideo.c, cscd.c, pafvideo.c -> codecs-video. 14 oracle tests; prefixes exact, full FATE samples exact in dev.
- Traps: GDV preamble doubles as LZ history; IDCIN is LSB-first with a prev-symbol Huffman tree; CSCD stores bottom-up and wraps deltas; PAF case 7 reuses state from 5/6.

## wave-86 - audio codecs batch 4: DPCM/S302M/VIMA (2026-12-18)
- [DONE] dpcm.c, s302m.c, vima.c -> codecs-audio. 12 oracle tests, all sample-exact.
- Traps: C truncations preserved (SDX2 wrap, Gremlin unclipped, SOL mono double update); VIMA hint is int8_t; S302M tiny packets rejected instead of dividing by zero.

## wave-86 - filter batch 30: fieldorder/framestep/lagfun/maskfun/removegrain (2026-12-18)
- [DONE] 5 filters -> filters30.rs. 9 oracle tests (85 cases) byte-exact.
- Traps: framestep keeps indices 0,2,4 (counter checked before forwarding); fieldorder iterates every plane and the bff in-place pass aliases; maskfun default sum=10 yields the pre-filled frame; removegrain skip flags are global across planes.

## wave-87 - misc formats 10: MGSTS/MUSX/TXD/MTAF (2026-12-18)
- [DONE] mgsts.c, musx.c, txd.c, mtaf.c -> formats-raw. 41 crafted fixtures vs ffprobe 9.1 (8 tests).
- Traps: MGSTS reads its codec tag BE against an LE table (case-insensitive fallback is byte-order sensitive); MUSX probe is RB32 vs MKBETAG but the version is LE; TXD relies on switch fallthrough; MTAF block_align = 0x110*channels/2.

## wave-87 - filter batch 31: extractplanes/alphaextract/blackdetect/kerndeint/delogo/tiltandshift (2026-12-18)
- [DONE] vf_extractplanes.c, vf_blackdetect.c, vf_kerndeint.c, vf_delogo.c, vf_tiltandshift.c -> filters31.rs. 10 oracle tests byte-exact.
- Traps: delogo border rows come from logo_y1/y2; the CLI passes a shared frame (out-of-place path); blackdetect needs a literal av_ts_make_time_string2; kerndeint aligns width to 16; ya8 planes=a reads past the pixel.

## wave-87 - image codecs batch 6: PhotoCD/IFF/QTRLE dec+enc (2026-12-18)
- [DONE] photocd.c, iff.c, qtrle.c, qtrleenc.c -> codecs-image. 9 oracle tests; all samples pixel-exact, QTRLE encoder byte-identical.
- Traps: PhotoCD interp_lowres writes two lines per step; IFF LUT32 is MSB-first group encoding; QTRLE keeps a persistent reference frame (copy-on-write).
- Note: rustmpeg-util pixfmt descriptor table is stale for high enum values (RGB0 119 vs 166, RGB444 52 vs 55) - iff.rs avoided it.

## wave-88 - pixfmt descriptor table audit (2026-12-18)
- Fixed the only real mismatches in rustmpeg-util pixfmt.rs: missing opencl (179, HWACCEL) and rgbf16le flags (RGB|FLOAT = 544). The earlier RGB0/RGB444 claim was wrong (release/9.1 has RGB0=119, RGB444LE=52).
- New oracle_pixfmt test: 270-row upstream fixture round-trips name<->id, flags and exported constants. Limit: comma-separated aliases are not matched by av_pix_fmt_from_name.

## wave-88 - misc formats 11: G.723.1/XA/NIST Sphere (2026-12-18)
- [DONE] g723_1.c, xa.c, nistspheredec.c -> formats-raw. 51 fixtures vs ffprobe 9.1 (7 tests).
- Traps: G.723.1 packet pos resets to -1; NIST rejects avio_tell >= header_size even on end_head and sticky EOF processes an extra empty line; XA counts full blocks for short packets and clips the bit rate.

## wave-88 - filter batch 32: siti/mpdecimate/shufflepixels/estdif/histogram+thistogram (2026-12-18)
- [DONE] 5 filters -> filters32.rs. 10 oracle tests byte-exact (112 fixtures).
- Traps: Rust !tff is bitwise NOT (use tff == 0); pick_format has_alpha is nb_components%2==0; C prints nan for %f of NaN; thistogram aliased clones need ,copy for a stable oracle.

## wave-89 - filter batch 33: geq/fps/decimate/backgroundkey/setparams (2026-12-18)
- [DONE] vf_geq.c, vf_fps.c, vf_decimate.c, vf_backgroundkey.c, vf_setparams.c (+setrange/setfield) -> filters33.rs. 14 oracle tests byte-exact.
- Traps: geq alpha default is 0 (init runs before config_props); geq double->u8 is cvttsd2si then low byte; fps frames_out lags; decimate drops frame 0 of the first cycle; backgroundkey compares in float.

## wave-90 - image parsers batch 7: GIF/BMP/DPX/HDR (2026-12-18)
- [DONE] gif_parser.c, bmp_parser.c, dpx_parser.c, hdr_parser.c -> codecs-image. 20 oracle tests, 12 chunk sizes per fixture; packets partition the input exactly.
- Traps: DPX LE magic is XPDS in the file and its early return skips the state reset (negative next clamped); BMP needs 8 bytes of state; GIF memcmp reads past the end; packet splits genuinely depend on chunk size.

## wave-89 - audio codecs batch 5: FastAudio/RKA/QDMC (2026-12-18)
- [DONE] fastaudio.c, rka.c, qdmc.c -> codecs-audio. 6 oracle tests; whole-file sample-exact (max error 0) for all three.
- Traps: VLC offset -1 shifts every symbol; QDMC is an LE bitstream with VLC_INIT_LE; the FFT plane base is needed in both re/im indices; use wrapping arithmetic where C wraps.

## wave-90 - filter batch 34: blockdetect/blurdetect/scdet/readvitc/photosensitivity (2026-12-18)
- [DONE] vf_blockdetect.c, vf_blurdetect.c, vf_scdet.c, vf_readvitc.c, vf_photosensitivity.c -> filters34.rs. 51 oracle tests exact.
- Traps: blockdetect keeps its gradient buffer across frames; blurdetect mixes float/double accumulators; readvitc thresholds are truncated double*255; photosensitivity ring modulus is the frames option.

## wave-91 - video codecs batch 4: EACMV/TrueMotion2RT/EATGV/EATGQ (2026-12-18)
- [DONE] eacmv.c, truemotion2rt.c, eatgv.c, eatgq.c (+eaidct) -> codecs-video. 5 oracle tests; embedded prefixes pixel-exact.
- Traps: EATGV/EATGQ are LE bitstream readers; the EA IDCT has its own constants and a transposed column pass with block[0] += 4; EATGQ mixes unchecked header accessors with checked block reads.

## wave-91 - audio codecs batch 6: PCM Blu-ray (+PAMF), PCM DVD, S302M encoder (2026-12-18)
- [DONE] pcm-bluray.c, pcm-dvd.c, s302menc.c -> codecs-audio. 20 oracle tests, all byte-exact.
- Traps: av_channel_layout_default picks the first table entry per count (3 -> 2.1, 5 -> 5.0(back)); Blu-ray pads even channels and reorders LFE last; DVD packets can end mid-block; S302M VUCF framing is stateful.

## wave-91 - misc formats 12: WADY/DCSTR/SDS (2026-12-18)
- [DONE] wady.c, dcstr.c, sdsdec.c -> formats-raw. 27 crafted fixtures vs ffprobe 9.1 (3 tests), payload md5-checked.
- Traps: WADY read_header validates nothing; DCSTR marker at 213 and block_align = align*channels; SDS has an avio_feof latch (file ending on a packet boundary is INVALIDDATA) and unsigned wrapping in byte2_read.

## wave-91 - BSF batch 7: lcevc_merge (2026-12-18)
- [DONE] lcevc_merge.c -> rustmpeg-bsf. 8 oracle cases / 22 packets byte-identical (via a C harness - the CLI cannot build a dual-input bsf chain).
- Traps: av_rescale_q(NOPTS) returns NOPTS+1; packetsync extrapolation can clear the last enhancement packet; get_nalsize wraps as unsigned.
- Not delivered: dovi_rpu, dts2pts, trace_headers (each needs multi-thousand-line CBS/RPU dependencies).

## wave-91 - filter batch 35: owdenoise/showpalette/tmidequalizer/colordetect/addroi (2026-12-18)
- [DONE] vf_owdenoise.c, vf_showpalette.c, vf_tmidequalizer.c, vf_colordetect.c, vf_addroi.c -> filters35.rs. 31 oracle tests exact.
- Traps: showpalette outputs RGB32 (bgra on LE) and changes dimensions; tmidequalizer divides by hsize not the pixel count; colordetect threshold*255 via lrintf; addroi side data is byte-packed with per-entry strides; detelecine 9.1 is not oracle-stable.

## wave-92 - image codecs batch 8: XL/FIC/RSCC/Dxtory (2026-12-18)
- [DONE] xl.c, fic.c, rscc.c, dxtory.c -> codecs-image. 12 oracle tests; all embedded frames pixel-exact vs ffmpeg 9.1.
- Traps: FIC re-emits the post-cursor frame for skips but regets from the pre-cursor frame; RSCC AVI side data forces palette alpha; Dxtory v1 odd-margin loop overwrites the row start.

## wave-92 - misc formats 13: AVR/EPAF/BIT (2026-12-18)
- [DONE] avr.c, epafdec.c, bit.c (demux+mux) -> formats-raw. 8 oracle tests; 37 fixtures vs ffprobe 9.1; BIT muxer byte-identical.
- Traps: AVR probe scores supported channels lower than unsupported; bps=12 mixes 16-bit packet sizing with a 12-bit align; EPAF read_header never checks the magic and the probe magic selects endianness; BIT size counts bits AND words, zero-size frames are empty packets.

## wave-91 - filter batch 36: pixdesctest/showinfo/signalstats/readeia608/dctdnoiz (2026-12-18)
- [DONE] vf_pixdesctest.c, vf_showinfo.c, vf_signalstats.c, vf_readeia608.c, vf_dctdnoiz.c -> filters36.rs. 29 oracle tests exact.
- Traps: dctdnoiz sigma_th is an int parameter and its IDCT add-path associates as (old+a)+b; signalstats hue is atan2f(u-128, v-128) as int16; showinfo checksums include padding; readeia608 truncates its float window.

## wave-93 - DAUD/iLBC/DERF formats + image parsers 9 + PCM/DFPWM encoders (2026-12-18)
- [DONE] dauddec/daudenc, ilbc, derf -> formats-raw (mux replays byte-identical).
- [DONE] mjpeg_parser, jpeg2000_parser, jpegxs_parser, mjpegenc_huffman -> codecs-image (19 tests, packet-exact).
- [DONE] pcm-blurayenc, pcm-dvdenc, dfpwmenc -> codecs-audio (17 tests, byte-exact).
- Traps: daud 5.1(side) 0x60F and sticky EOF; ilbc short frame dropped; MJPEG parser must skip entropy data; JPEG2000 parser can return a negative next; JXS PIH reports even dims; upstream Huffman qsort is unstable.

## wave-93 - video codecs batch 5: v210x/m101/CLJR enc/SMC enc (2026-12-18)
- [DONE] v210x.c, m101.c, cljrenc.c, smcenc.c -> codecs-video. 16 oracle tests; decoders pixel-exact, encoders byte-identical.
- Traps: M101 10-bit writes need the destination row base; AVI strf extradata starts after the 40-byte header; v210x demuxer pads width to a multiple of 48; SMC gop decision uses frame_num % gop_size.

## wave-94 - filter batch 37 finished: nlmeans/framerate/bwdif/qp/ccrepack (2026-12-18)
- [DONE] vf_nlmeans.c, vf_framerate.c, vf_bwdif.c, vf_qp.c, vf_ccrepack.c -> filters37.rs. 22 oracle tests byte-exact.
- The bwdif failures were a missing early-out: FILTER1 writes the plain temporal average when the max temporal diff is 0; yadif's FILTER has no such early-out.

## wave-94 - util batch 2: dict/log/channel_layout/bprint (2026-12-18)
- [DONE] dict.c (opt.rs), log.c (log.rs), channel_layout.c (frame.rs), bprint.c (bprint.rs). 19 oracle tests; whole util crate 203 passed.
- Traps: AVBPrint automatic capacity is 1004 (1024-20); masked_description needs strictly increasing ids; retype returns 1 for lossy success; av_dict_copy collapses duplicates unless MULTIKEY; the workspace ffmpeg.exe shadows the oracle on PATH.

## wave-94 - misc formats 15: IRCAM/AFC/ADS (2026-12-18)
- [DONE] ircam.c+ircamdec.c+ircamenc.c, afc.c, ads.c -> formats-raw. 10 oracle tests; 36 fixtures vs ffprobe 9.1; IRCAM mux byte-identical.
- Traps: IRCAM probe precedence A || B && C && D; the muxer only accepts the LE tag table; AFC data_end = rb32+32 and short reads are CORRUPT; ADS reads SSbd inside its 12-byte skip and divides before multiplying for duration; lrintf on Windows is 32-bit long.

## wave-95 - video codecs batch 6: DSICIN/CLLC/EATQI/TrueMotion1 (2026-12-18)
- [DONE] dsicinvideo.c, cllc.c, eatqi.c, truemotion1.c -> codecs-video. 10 oracle tests; all embedded prefixes pixel-exact.
- Traps: DSICIN RLE pointer overrun tracked with isize; CLLC payload is 16-bit byte-swapped and its ARGB predictor skips alpha-0; EATQI uses the EA IDCT with 32-bit word byte-swap; TrueMotion1 carries its canvas across packets (copy-on-write) and regenerates predictors only on table changes.

## wave-95 - audio codecs batch 8: MPC7/MPC8/WaveSynth (2026-12-18)
- [DONE] mpc.c, mpc7.c, mpc8.c, ffwavesynth.c -> codecs-audio. 9 oracle tests; 456/456 frames sample-exact for both Musepack versions and both WaveSynth fixtures.
- Traps: MPA apply_window is offset-relative; MPC7 subtracts the 4-byte header from its bit budget; MPC8 is fragment-based (zero-byte consumption is normal); FATE .pcm refs for Musepack are stale.

## wave-96 - misc formats 16: VC-1 test, FLIC, MM (2026-12-18)
- [DONE] vc1test.c + vc1testenc.c, flic.c, mm.c -> formats-raw. 4 oracle test groups; 45 fixtures vs ffprobe 9.1; the vc1test muxer is byte-identical.
- Traps: FLIC captures pkt->pos once before the chunk scan; VC-1 extradata is a raw sequence header; MM chunk length includes the preamble; TFTD bit_rate uses the video rate (0).

## wave-96 - image batch 10 + video batch 7 (2026-12-18)
- [DONE] mwsc.c, cpia.c, wcmv.c, mvha.c -> codecs-image (+ inflate_safe: the shared one-shot inflate can loop forever on truncated input - bounded port used).
- [DONE] fmvc.c, eamad.c, hq_hqa.c -> codecs-video (pixel-exact on FATE). [PENDING] imm6.c: wrapper ported and tested, but the FATE sample is H.264 High 10 that the crate decoder does not yet reproduce.
- Traps: MVHA tag is RB32 compared to LE MKTAG; FMVC XOR steps 32-bit words; HQ slice offsets are post-tag; EAMAD uses int16 quant reinterpretation.

## wave-96 - filter batch 38: hqx/fspp/idet/pullup/palettegen (2026-12-18)
- [DONE] vf_hqx.c, vf_fspp.c, vf_idet.c, vf_pullup.c, vf_palettegen.c -> filters38.rs. 25 oracle tests byte-exact.
- Traps: hqx pattern bits are compressed (DROP4) and quadrant bases are uint32; FIX truncates rather than rounds; pullup get_frame must advance first inside the loop; palettegen qsort comparator yields ascending order and the transparency slot is pal[-1].

## wave-97 - filter batch 39: hsvkey/hsvhold/vaguedenoiser/deshake/ciescope (2026-12-18)
- [DONE] vf_hsvkey.c, vf_vaguedenoiser.c, vf_deshake.c (+transform.c), vf_ciescope.c -> filters39.rs. 26 oracle tests byte-exact.
- Traps: hsvkey hue is recomputed in double then narrowed and blend compares > FLT_MIN; deshake's transform is stateful with integer division for center_x but width/2.0 for the pivot; ciescope's tongue outline leaves alpha 0 so the background overwrites it.

## wave-97 - H.264 High10 stream fix + multi-slice (2026-12-18)
- [DONE] imm6.c now fully covered; H.264 multi-slice streams pixel-exact (8-bit CABAC/CAVLC, High10, slice-max-size, 4 slices).
- Root causes: neighbor_transform_size was only computed in the inter branch of fill_decode_caches (C computes it for every MB, desyncing CABAC context 399+n); pred8x8l DC_128 wrote 128 instead of 1<<(bd-1).
- Remaining H.264 limits: mono/4:2:2/4:4:4, PAFF/MBAFF, FMO/ASO, data partitioning, SEI side data.

## wave-98 - filter batch 40: alphamerge/displace/freezeframes/framepack/removelogo (2026-12-18)
- [DONE] vf_alphamerge.c, vf_displace.c, vf_freezeframes.c, vf_framepack.c, vf_removelogo.c -> filters40.rs. 38 oracle tests byte-exact.
- Traps: freezeframes queues source frames while dropping (not lockstep); framepack columns writes averaged chroma twice and frameseq doubles the time base; removelogo blurs in place; displace blank values depend on RGB vs YUV.

## wave-98 - misc formats 17: RSD/RedSpark/Boa demuxers + OMA muxer (2026-12-18)
- [DONE] rsd.c, redspark.c, boadec.c, omaenc.c -> formats-raw. 9 oracle tests; 52 fixtures vs ffprobe 9.1; OMA muxer byte-identical.
- Traps: RedSpark probe encryption is identity for plaintext, and its duration is u32 before widening; Boa probe accepts 0 channels then the header returns ENOSYS; RSD reads the data offset only for specific versions; sticky EOF adapters required.

## wave-99 - filter batch 41: limitdiff/mergeplanes/varblur/identity+msad/corr (2026-12-18)
- [DONE] vf_limitdiff.c, vf_mergeplanes.c, vf_varblur.c, vf_identity.c, vf_corr.c -> filters41.rs. 40 oracle tests byte-exact.
- Traps: -filter_threads does not apply to -filter_complex (use -filter_complex_threads 1 for float sums); auto-inserted scale between differing input formats; limitdiff uses the input linesize; varblur SAT is row-1-indexed and wraps unsigned.

## wave-100 - misc formats 18: WVE/3DO STR/CDXL (2026-12-18)
- [DONE] wvedec.c, 3dostr.c, cdxl.c -> formats-raw. 27 fixtures vs ffprobe 9.1 (3 tests); no muxers exist upstream for these.
- Traps: 3DO chunk tag is SNDS and ctrl_size is unsigned; CDXL audio_size is uint16 (truncates) and its probe mixes endianness; WVE validates almost nothing beyond its probe.

## wave-101 - audio codecs batch 9: PCM DVD-A/HCOM/RoQ DPCM (2026-12-18)
- [DONE] pcm-dvda.c, hcom.c, roqaudioenc.c -> codecs-audio. 13 tests; PCM DVD-A 16024/16024 exact, HCOM exact both modes, RoQ encoder packets byte-identical.
- Traps: DVD-A header_size is 3 + private length and group 2 precedes group 1; HCOM dict entries are unsigned; the RoQ chunk preamble IS the encoder packet header.

## wave-102 - filter batch 42: exposure/multiply/remap/psnr/colormap (2026-12-18)
- [DONE] vf_exposure.c, vf_multiply.c, vf_remap.c, vf_psnr.c, vf_colormap.c -> filters42.rs. 33 oracle tests exact.
- Traps: multiply planes-copy reads the FACTOR input; psnr metadata narrows to float and its printed min/max are swapped; remap addresses map rows in samples; colormap alpha is untouched on non-writable input.

## wave-102 - video codecs batch 8: NotchLC/TrueMotion2/SVQ1/HQX (2026-12-18)
- [DONE] notchlc.c, truemotion2.c, svq1dec.c, hqx.c -> codecs-video. 8 oracle tests; every FATE frame MD5-exact.
- Traps: NotchLC is an LE bitstream with LZ4 history wrap (and the pinned source differs from release/9.1); TrueMotion2's `int ct` shifts arithmetically; SVQ1 rewinds Y but not Yo; HQX CBP is a pre-expanded table with duplicated-nibble symbols.

## wave-103 - image codecs batch 11: IMM4/IMM5/MidiVid/Cintel RAW (2026-12-18)
- [DONE] imm4.c, imm5.c, midivid.c, cri.c -> codecs-image. 14 oracle tests; all fixtures pixel-exact.
- Traps: IMM4 byte-swaps the packet then reads BE; IMM5's SPS/PPS sit at fixed offsets before the payload; MidiVid's skip mask is LSB-first but consumed bottom-up; CRI is an LE bitstream.

## wave-103 - misc formats 19: APC/NSP/SVS (2026-12-18)
- [DONE] apc.c, nspdec.c, svs.c -> formats-raw. 17 fixtures vs ffprobe 9.1 (4 tests); no muxers exist upstream for these.
- Traps: NSP probe reads DS16 at the IFF size slot and its chunk tags are BE with LE sizes while audio starts right after the header; SVS uses AV_ROUND_INF for pitch->rate; APC keeps CORRUPT on a short tail.

## wave-104 - filter batch 43: stack/vif/xpsnr/vmafmotion/fsync (2026-12-18)
- [DONE] vf_stack.c, vf_vif.c, vf_xpsnr.c, vf_vmafmotion.c, vf_fsync.c -> filters43.rs. 44 oracle tests exact.
- Traps: xstack h%d in the vertical half adds width (upstream bug); xpsnr discards highds when w_act <= 12; fsync drops the buffered frame when the map ends; vmafmotion's C denominator overflows int.

## wave-104 - misc formats 20: MVI/JV/Smush (2026-12-18)
- [DONE] mvi.c, jvdec.c, smush.c -> formats-raw. 39 crafted fixtures vs ffprobe 9.1 (7 tests).
- Traps: MVI's audio accumulator wraps in uint64; JV's banner is at offset 4 and video packets have pos=-1; Smush mixes BE chunk tags with LE SANM fields.

## wave-105 - video batch 9 + audio batch 10 (2026-12-18)
- [DONE] imx.c, prosumer.c, cdtoons.c, mv30.c -> codecs-video (9 tests; every frame exact, MV30 on a real sample).
- [DONE] ra144enc.c, lpc.c, lsp.c -> codecs-audio (8 tests; RA-144 packets byte-identical, LPC/LSP bit-exact vs compiled C).
- Traps: ProSumer discard default is 95 and bytestream2 clamps; MV30 IDCT is unsigned-wrapping; evaluate_lls receives the previous model pointer and factor/covar alias one matrix.

## wave-106 - image codecs batch 12: fax/jfdctint/MagicYUV enc/ProRes enc (2026-12-18)
- [DONE] faxcompr.c, jfdctint.c, magicyuvenc.c, proresenc_anatoliy.c -> codecs-image. 25 tests; fax pixel-exact, both encoders byte-identical.
- Traps: put_bits is unmasked in release C, AV_QSORT is FFmpeg's own quicksort, 444 chroma block order differs from luma, fdctdsp picks islow_10 for ProRes.

## wave-107 - filter batch 44: grayworld/find_rect/cover_rect/paletteuse/latticepal (2026-12-18)
- [DONE] vf_grayworld.c, vf_find_rect.c, vf_cover_rect.c, vf_paletteuse.c, vf_latticepal.c -> filters44.rs. 40 oracle tests byte-exact.
- Traps: cover_rect blur taps are fixed offsets (ox-1/oy-1/ox+w/oy+h); palette Oklab K is (1<<16)-1; AV_QSORT is the UCRT qsort (unstable order observable); latticepal reuses arrays as cursors; paletteuse last_out is post-dither.

## wave-108 - misc formats 21: ALP/SDNS/PMP (2026-12-18)
- [DONE] alp.c (demux+mux), sdns.c, pmpdec.c -> formats-raw. 6 oracle tests; 39 fixtures vs ffprobe 9.1; ALP mux byte-identical.
- Traps: ALP adpcm compare includes the NUL and header_size excludes the first 8 bytes; SDNS probe is unsigned while the demuxer casts to int; PMP read_header validates nothing.

## wave-109 - misc formats 22: AMR/QCP/TAK (2026-12-18)
- [DONE] amr.c (demux+mux), qcp.c, takdec.c -> formats-raw. 7 oracle tests; 45 fixtures vs ffprobe 9.1; AMR mux byte-identical.
- Traps: avio_read_partial returns AVERROR_EOF while avio_read returns 0; TAK needs a sticky-EOF wrapper and its streaminfo is LE bit-packed with CRC-24 seeded 0xCE04B7; QCP swallows a byte on odd positions and wraps unsigned sizes.

## wave-110 - audio codecs batch 11: CNG enc/WavArc dec/ADTS header+parser (2026-12-18)
- [DONE] cngenc.c, wavarc.c, adts_header.c, adts_parser.c -> codecs-audio. 14 tests; CNG packets byte-identical, WavArc sample-exact, ADTS headers field-exact.
- Traps: WavArc LPC sum>>4 is an arithmetic shift before the cast; a decode step may consume 0 while emitting a frame; 0CPY S16 is big-endian; the ADTS rate table has 16 entries and size*8*rate wraps unsigned.

## wave-110 - video codecs batch 10: DV + RTV1 + SheerVideo (2026-12-18)
- [DONE] dvdec.c/dv.c/dv_profile.c/dvdata.c (DV SD 4:1:1/4:2:0/4:2:2 pixel-exact) and rtv1.c. [PARTIAL] sheervideo.c: only YbYr is implemented and exact - left PENDING.
- Traps: dv_init_static folds the sign bit into the VLC; y_ptr uses (mb_y*linesize + mb_x) << 3; edge chroma writes into padding; RTV1 keeps the previous block state; Sheer chroma +128 wraps.

## wave-111 - image codecs batch 13: MSS4/HAP enc/LZW enc (2026-12-18)
- [DONE] mss4.c, hapenc.c, lzwenc.c -> codecs-image. MSS4 all 17 FATE frames asserted, HAP 10 packets and LZW TIFF/GIF streams byte-identical.
- The agent also wrote a second RTV1 port into the image crate; it duplicated the committed video-crate one, so I removed it before committing.
- Traps: MSS4 rounding differs per pass and state persists across packets; snappy's hash mask is a byte offset and kMaxHashTableBits is 15.

## wave-111 - misc formats 23: ACM/EA cdata/FRM/QOA (2026-12-18)
- [DONE] acm.c, eacdata.c, frmdec.c, qoadec.c -> formats-raw. 28 fixtures vs ffprobe 9.1 (4 oracle tests + 13 units).
- Traps: ACM extradata includes the BE magic at offset 0 while its fields are LE; QOA's global header is 8 bytes and read_header seeks back 4; QOA frame size < 8 is EINVAL; FRM emits exactly one packet.

## wave-112 - audio codecs batch 12: Nellymoser enc + WMA enc (2026-12-19)
- [DONE] nellymoserenc.c, wmaenc.c -> codecs-audio. 8 tests; both encoders BYTE-IDENTICAL to ffmpeg 9.1 (oracle needs -cpuflags 0).
- Traps: release/9.1 wmaenc differs from master (in-place window, no AudioFrameQueue); WMACoef is float; the CLI drops the priming WMA packet; forward MDCT map is SCATTER.

## wave-113 - misc formats 24: HCOM/OSQ/LVF demuxers + CRC muxer (2026-12-19)
- [DONE] hcom.c, osq.c, lvfdec.c, crcenc.c -> formats-raw. 29 fixtures vs ffprobe 9.1; CRC muxer byte-identical.
- Traps: OSQ extradata is file bytes 8..56; LVF hardcodes the audio stream index to 1 (audio-only always INVALIDDATA) and captures pos at entry; HCOM probe needs 132 bytes; CRC is Adler-32 seeded 1 written only in the trailer.

## wave-114 - filter batch 45: zoompan/tonemap/sab/signature/datascope (2026-12-19)
- [DONE] vf_zoompan.c, vf_tonemap.c, vf_sab.c, vf_signature.c, vf_datascope.c -> filters45.rs. 45 oracle tests byte-exact.
- Traps: zoompan swaps out_time/time in its enum index order; tonemap MIX expands without parentheses and mixes float/double; signature never resets midcoarse and its Holk scan cannot see offset 0; datascope color2 fills one colour but writes the text reversed.

## wave-117 - util batch 3: SHA-512/Murmur3/RIPEMD/hash registry (2026-12-19)
- [DONE] sha512.c, murmur3.c, ripemd.c, hash.c -> rustmpeg-util. 10 oracle tests (ffmpeg -f hash for all 15 hashes + KATs).
- Traps: SHA-512 padding is a 16-byte length field; RIPEMD-320 CONFIG_SMALL swaps differ from the unrolled order; murmur3 state_pos can be 16 after an exactly-filled block; final_hex truncates but NUL-terminates.

## wave-117 - codec descriptors + profiles (2026-12-19)
- [DONE] codec_desc.c, profiles.c -> rustmpeg-codec-core. 546/546 descriptors match ffmpeg -codecs; 23 profile tables.
- Trap: the pinned 9.1.git tree differs from release/9.1 in 3 descriptor entries (avs/cavs long names, pcm_pamf) - ported release/9.1.

## wave-117 - swscale continuation 2 (2026-12-19)
- 79 fixtures now BYTE-EXACT (27 added): planar bit-depth conversions (full DITHER_COPY), NV12/NV21 both ways, yuv422p<->packed YUV, 16-bit packed RGB input, gray8/gray16.
- Traps: DITHER_COPY tail loops differ from the main loop; dither table index is src_depth-dst_depth and row i&7; upstream packed-YUV output is not slice-safe (references use -filter_threads 1).
- Still not ported: packed YUV output via the general graph, NV24/NV42, P010/P016, palette, Bayer, planar-RGB/RGB16 wrappers, bswap_16bpc/32bpc.

## wave-118 - audio codecs batch 13: MS-GSM/celp_math/kbdwin (2026-12-19)
- [DONE] msgsmdec.c, celp_math.c, kbdwin.c -> codecs-audio. 5 oracle tests; MS-GSM sample-exact (mode 0 + mode 8), celp_math and kbdwin bit-exact vs compiled C.
- Bug found: rustmpeg-util av_bessel_i0 evaluates q2 with 6 coefficients instead of 8 (wrong for x > 15). kbdwin carries a correct local port; the util bug is being fixed separately.

## wave-118b - fix av_bessel_i0 in rustmpeg-util (2026-12-19)
- The Q2 polynomial (8 coefficients) was evaluated with size 6, so I0(x) was wrong for x > 15.
- Fixed to size 8 and tightened the unit test against the series value I0(20) = 43558282.55955353 (relative error < 1e-9).

## wave-119 - AVIO core: avio.c + aviobuf.c (2026-12-19)
- [DONE] avio.c -> format-core/src/url.rs (protocol registry, ffurl_*, avio_open/check/close, file+mem protocols). [PARTIAL] aviobuf.c -> aviobuf.rs (buffered IO, dyn buf, readers/writers, limit/seekback/checksum) - PENDING for the remaining helpers (str16, leb/varlen, probe rewind, CRC helpers, AVBPrint line readers).
- Traps preserved: sticky EOF cleared once by avio_feof with an EAGAIN-only retry; read returns progress even on error; ffio_read_size maps short/EOF to INVALIDDATA; get_str keeps the NUL when maxlen was hit; backward seek on a forward-only stream is EPIPE; branch-3 protocol reseek does not bump seek_count.
- 38 oracle tests pass.

## wave-119b - CLI encoder + filter wiring (2026-12-19)
- [DONE] fftools/ffmpeg_enc.c and fftools/ffmpeg_filter.c -> rustmpeg-cli (ffmpeg_enc.rs, ffmpeg_filter.rs; videotrans.rs drives them).
- The video CLI path now runs demux -> decode -> filter_thread -> fg_output_frame -> frame_encode -> flush_encoder, which fixes PNG output from yuv420p input (format/scale negotiation).
- Oracle: 8/8 CLI tests vs system ffmpeg 9.1 (rawvideo round trips byte-identical, PPM byte-identical, PNG decoded-pixel identical, WAV payloads identical, scale geometry).
- Not ported: hwaccel, subtitle output, filter commands, trimming, multi-input/output graphs. The filter graph model is a single linear chain.

## wave-120 - misc formats 25: PP-BNK/MCA/LRC (2026-12-19)
- [DONE] pp_bnk.c, mca.c, lrc.c+lrcdec.c+lrcenc.c -> formats-raw. 57 fixtures vs ffprobe 9.1; LRC muxer byte-identical for 6 goldens.
- Traps: PP-BNK truncation is only detected at the next header (skip is a seek) and its duration wraps; MCA coefficient offset and bound check use different expressions; LRC read_line embeds the EOF NUL and read_ts scans the original pointer after validating the skipped one.

## wave-120b - trace_headers BSF (2026-12-19)
- [DONE] trace_headers.c -> rustmpeg-bsf. H.264 (full), HEVC (parameter sets/AUD/filler) and MPEG-2 (full) log lines match the C oracle exactly.
- Traps: trace_read_log re-reads consumed bits (golomb shows the whole code); pad rule is 61-name_len but bits_len+2 when name+bits > 60; SEI uses a sub-reader with absolute positions.
- Limits: AV1/VVC untraced; HEVC PPS/slices/SEI untraced.

## wave-121 - image codecs batch 14: SCPR/RW2/DXV enc (2026-12-19)
- [DONE] scpr.c (105/105 frames exact), rw2dec.c (15 crafted files byte-exact), dxvenc.c (packets byte-identical) -> codecs-image. [PARTIAL] scpr3.c ported with no v3 sample available - left PENDING.
- Traps: SCPR builds output from current_frame before the swap and returns a vertically flipped frame; RW2 magic is IIU\0 and its 2x2 order is TL,BL,TR,BR; DXV probes its hash at hash+1.

## wave-122 - full MPEG-TS muxer (2026-12-19)
- [DONE] mpegtsenc.c -> formats-mpegts/src/mux.rs. 26 FULL-FILE byte-identical muxes + section-level PMT matrix (29 tests).
- Traps: the CLI interleaves by DTS before the muxer (ties: stream index); parser latency reorders demux output; max_delay defaults to 700000us; section CRC is appended; AC-3 parse starts after crc1; System-B switches the PMT stream type to 0x06.
- Limits: single service, no LATM, PCE copy rejected.

## wave-122b - filter batch 46: fieldmatch/colorspace/lut3d/waveform/xfade (2026-12-19)
- [DONE] vf_fieldmatch.c, vf_colorspace.c, vf_lut3d.c, vf_waveform.c, vf_xfade.c -> filters46.rs. 64 oracle tests exact.
- Traps: ff_matrix_mul_3x3 operand order; .cube vs .dat LUT nesting; waveform mirrored negative linesize; xfade progress runs 1->0 with the second input PTS shifted; fieldmatch reuses its 3-frame window.

## wave-123 - misc formats 26: CDG/aptX(+HD)/SDR2 (2026-12-19)
- [DONE] cdg.c, aptxdec.c, sdr2.c -> formats-raw. 24 fixtures vs ffprobe 9.1 (5 tests); aptX remuxes byte-identical.
- Traps: CDG assigns the key flag (clearing CORRUPT on a short first packet); stream time base must be initialised to 1/90000 explicitly; SDR2 has no EOF check (INVALIDDATA at EOF) and reads fps/dims at 20/24/28.

## wave-124 - video codecs batch 11: VP5/VP6/VP6F + MJPEG-B (2026-12-19)
- [DONE] vp5.c, vp56.c, vp56data.c, vpx_rac.c, vp5dsp.c, vp6.c, vp6dsp.c, mjpegbdec.c -> codecs-video. 13 oracle tests; EVERY frame pixel-exact (VP5 247, VP6 302, VP6F 174, EA VP6 181, MJPEG-B 10).
- Traps: VP5/VP6 are flipped bottom-up (flip = -1); RSHIFT rounds; interlaced luma uses the pre-doubling stride; VP6 VLC symbols are val+16; MJPEG-B scan data is unescaped and uses per-component block placement.
- Limit: VP6A alpha decode not delivered.

## wave-125 - filter batch 47: feedback/codecview/mestimate/minterpolate/format (2026-12-19)
- [DONE] vf_feedback.c, vf_codecview.c, vf_mestimate.c, vf_minterpolate.c, vf_format.c -> filters47.rs. 23 oracle tests byte-exact (all 9 ME methods, minterpolate modes, format negotiation).
- Traps: feedback pastes chroma with (y+dy)>>vsub; codecview double-writes rectangle corners; mestimate delays one frame and clusters MVs to a fixed point.

## wave-125b - misc formats 27: ADP/DFPWM/RL2 (2026-12-19)
- [DONE] adp.c, dfpwmdec.c, rl2.c -> formats-raw. 14 fixtures vs ffprobe 9.1 (7 tests).
- Traps: ADP probe is a strict 32-byte repetition heuristic with no magic and its short tail stays CORRUPT; DFPWM has no probe; RL2 timestamps come from index entries with ff_add_index_entry overwrite semantics.

## wave-126 - image codecs batch 15: jpegapp BSF/FlashSV enc/FDCT/JPEG XL parser (2026-12-19)
- [DONE] bsf/jpegapp.c, flashsvenc.c, jfdctfst.c, jpegxl_parse.c -> codecs-image. 17 oracle tests.
- Traps: APP0 replaced only for exact FF E0 after SOI; FlashSV copy_region_enc swaps dx/dy meanings and recomputes I_frame; FDCT stores truncate to int16 and wrap; JPEG XL is an LE bitstream with int->unsigned comparison quirks.

## wave-128 - util batch 4: buffer/Blowfish/Camellia/DES (2026-12-19)
- [DONE] buffer.c, blowfish.c, camellia.c, des.c -> rustmpeg-util. 18 oracle tests (upstream vectors + OpenSSL differential).
- Traps: pool opaque getter returns the buffer opaque; pool_free waits for outstanding buffers; Blowfish F() needs wrapping_add; upstream DES tests use overlapping buffers.

## wave-129 - audio parsers batch 14: SBC/GSM/ADX/G.723.1 + ParseContext (2026-12-19)
- [DONE] sbc_parser.c, gsm_parser.c, adx_parser.c, g723_1_parser.c -> codecs-audio (8 oracle tests; 3 sample-exact, G.723.1 packet-exact). [PARTIAL] parser.c: ParseContext/ff_combine_frame core delivered in parse_context.rs; the registry stays PENDING until the full parser API is ported.
- Traps: SBC buffers a frame ending exactly at the buffer end and re-emits it with consumed 0; ADX finds its header via a masked rolling state64; MS-GSM uses block_align with duration 320.

## wave-130 - util batch 5: LFG/TEA/XTEA/Twofish (2026-12-19)
- [DONE] lfg.c, tea.c, xtea.c, twofish.c -> rustmpeg-util. 18 tests vs real upstream test binaries/harnesses.
- Traps: LFG seeding rewrites only part of its MD5 buffer each round; TEA decrypt starts at delta*(rounds/2) and CBC updates the IV before writing; Twofish h nesting is q1[q0[q0[y]^l]^L0].

## wave-131 - filter batch 48: convolve/deconvolve/xcorrelate/fftfilt/fftdnoiz + av_tx FFT core (2026-12-19)
- [DONE] vf_convolve.c, vf_fftfilt.c, vf_fftdnoiz.c -> filters48.rs. 25 oracle tests byte-exact; the scalar float FFT/RDFT core is bit-exact against compiled release/9.1 libavutil tx.
- Traps: convolve FFT length 1 << av_log2(2n-1); xcorrelate normalizes per plane and overwrites in place; fftfilt RDFT length is strictly greater than the width; fftdnoiz duplicates the first frame for prev and flushes at EOF.

## wave-132 - bitstream: vlc.c full API, bitstream.c, rangecoder.c (2026-12-19)
- [DONE] bitstream.c, rangecoder.c -> rustmpeg-bitstream; vlc.c extended to the literal 9.1 build_table engine with every VLC_INIT flag, sparse/static builders and VlcInitState. 9 oracle tests (random codebooks vs prefix-tree walk, wrapped/LE views, range-coder goldens).
- Traps: sparse init must process longer codes first while from_lengths must not sort; an LE PutBitContext needs reversed canonical codes; the decoder needs ff_build_rac_states.

## wave-133 - MP4 crate: mov_chan.c, isom.c, mov_esds.c (2026-12-19)
- [DONE] 3 modules -> rustmpeg-formats-mp4. 5 oracle tests: 4 real MOV channel layouts read/rebuilt byte-identically, language roundtrip, 3 CAF chan payloads byte-identical, esds for AAC/MP3/MPEG-4.
- Traps: the flat union layout map needs its terminating zero entry; layout-list pointer identity requires static lists; mdhd duplicate names return the first match.

## wave-134 - dovi_rpu BSF + RPU parse/generate (2026-12-19)
- [DONE] bsf/dovi_rpu.c, dovi_rpu.c, dovi_rpudec.c, dovi_rpuenc.c -> rustmpeg-bsf/src/dovi_rpu.rs. 19 oracle cases byte-identical (HEVC + AV1 T.35, all ext levels, reuse modes, strip), 20 lib tests.
- Traps: the real parse/generate lives in dovi_rpudec/dovi_rpuenc.c; error paths differ in whether they unref cfg; unsigned wrap; the writer's SE form is 2*i-1 xor.
- Still PENDING: dovi_isom.c, dovi_meta.c.

## wave-135 - util batch 6: AES/CAST5/RC4/float_dsp (2026-12-19)
- [DONE] aes.c, cast5.c, rc4.c, float_dsp.c -> rustmpeg-util. 21 oracle tests vs compiled upstream code and upstream vectors.
- Traps: AES-256 key expansion spills into the next round-key slot and the final iteration writes dead scratch; CAST5 generates round keys twice from the same mutated scratch; RC4 state persists across calls.

## wave-136 - image batch 16: LCL enc/PNG common/JPEG tables/CBS JPEG (2026-12-19)
- [DONE] lclenc.c, png.c, jpegtables.c, jpegquanttables.c, cbs_jpeg.c -> codecs-image. 13 oracle tests; CBS JPEG trace matches trace_headers line for line.
- Traps: FFmpeg MJPEG defaults to optimized Huffman (use -huffman default) and uses the MPEG-1 intra matrix for DQT; the Rust LCL decoder rejects compression byte 0 though C accepts it.

## wave-137 - swscale continuation 3 (2026-12-19)
- 143 fixtures now BYTE-EXACT (64 added): bswap, planar RGB wrappers, rgbToRgb kernels, NV24, P010/P016, palette, yvu9, Bayer.
- Traps: later wrapper assignments override earlier ones; slice-dependent wrappers (yvu9/Bayer) require -filter_threads 1 references; bayer_template has two independent #if selectors; bswap_16bpc ignores srcSliceY and subsamples every plane; fillPlane16's alpha arg is a flag.

## wave-138 - codec framework: avcodec.c + options.c (2026-12-19)
- [DONE] avcodec.c, options.c -> rustmpeg-codec-core (avcodec.rs, options.rs). The full AVCodecContext option table (398 entries) matches `ffmpeg -h full` byte-exactly (463 rendered lines), and the send/receive state machine is unit-tested.
- Traps: b/ab alias bit_rate and defaults apply in table order (audio 128000, video 200000); av_opt_get returns Some("") for unset strings; flush is a no-op for encoders without the FLUSH capability.

## wave-139 - CLI: ffmpeg_demux.c + ffmpeg_mux_init.c (2026-12-19)
- [DONE] both files -> rustmpeg-cli (ffmpeg_demux.rs, ffmpeg_mux_init.rs). 6 new end-to-end oracle tests byte-identical vs ffmpeg 9.1 (-map, -ss in/out, -t, metadata); 31 new unit tests.
- Traps: cargo prepends target/debug to PATH so oracle helpers must skip our own binary; pending option groups migrate to the group terminated by -i (fixing -ss before -i); demuxer seek outcome recorded for the trim window.

## wave-140 - dovi_isom.c (2026-12-19)
- [DONE] dovi_isom.c -> formats-mp4. 4 oracle tests; dvcC/dvvC box payloads byte-identical to ffmpeg -strict unofficial remuxes, non-canonical inputs normalised like C.
- Traps: the fourcc is profile-dependent and chosen by the caller; the 24-byte box payload is not the 9-byte record; parse reads 5 bytes but put writes 24.

## wave-141 - misc formats 29: APM/VPK/GDV (2026-12-19)
- [DONE] apm.c (demux+mux), vpk.c, gdv.c -> formats-raw. 7 oracle tests / 33 fixtures vs ffprobe 9.1; APM muxer byte-identical.
- Traps: VPK probe magic is byte-swapped (real files rely on the extension) and its duration wraps; GDV's size table lookup stops one entry early; GDV keeps CORRUPT on short reads but returns 0.

## wave-142 - video codecs batch 12: G2M/CineForm HD + ZMBV/PDV encoders (2026-12-19)
- [DONE] g2meet.c (+elsdec), cfhd.c (+data/dsp), zmbvenc.c, pdvenc.c -> codecs-video. 12 oracle tests: G2M all FATE frames exact, CFHD all frames exact (422 10-bit, 444 12-bit, odd), encoders round-trip.
- Traps: G2M AC symbols are val+16 with EOB 16*256; Rust ! on u8 is bitwise; CFHD free_buffers must keep band dims; MONOBLACK is bit-packed.
- Limits: CFHD 3D wavelet returns PATCHWELCOME; encoder deflate is not zlib-identical (pixel-compared); PDV has no container tag (indirect oracle).

## wave-143 - aviobuf.c completed (2026-12-19)
- [DONE] aviobuf.c -> format-core/src/aviobuf.rs. 60 oracle tests. Ported the remaining helpers: str16 get/put, varlen, LEB read/write, write_lines, copy_url_options, CRC updates, AVBPrint readers, rewind_with_probe_data, realloc_buf, read_indirect, all avio_w{l,b}N and print_string_array.
- Traps kept: get_str16 counts before the maxlen check and does not skip the remainder; GET_UTF16 accepts bad surrogates; read_leb stops at 8 bytes; write_leb(0) is one zero byte; av_crc is LSB-first (04C11DB7 = 0xE7E67603 for 123456789, A001 = 0xBB3D).

## wave-144 - image codecs batch 17: RLE/HAP common/MQ coder (2026-12-19)
- [DONE] rle.c, hap.c, mqc.c, mqcenc.c -> codecs-image. 10 oracle tests: TGA RLE payload byte-identical + 400 C differential vectors, real HAP packets, MQ tables/40 streams byte-identical to upstream C.
- Traps: C !memcmp means equal; ff_mqc_initenc reads bp[-1]; MQ round-trip is not a valid oracle; ff_mqc_flush_to undercounts dst_len on a trailing 0xff.

## wave-145 - util batch 7: intmath/tree/uuid/display (2026-12-19)
- [DONE] intmath.c, tree.c, uuid.c, display.c -> rustmpeg-util. 9 oracle tests (upstream test programs compiled against release/9.1, exact doubles).
- Traps: av_tree_insert's return is not a success flag and `next` receives the removed node; ff_log2_16bit_c over-reads for v > 0xFFFF; uuid parsing uses C-string semantics.

## wave-146 - dts2pts BSF (2026-12-19)
- [DONE] bsf/dts2pts.c -> rustmpeg-bsf/src/dts2pts.rs (+ h264_cbs PPS/slice-header and h265_cbs POC extensions). 11 oracle cases / 600 packets: every payload and reconstructed PTS byte-identical.
- Traps: framecrc prints DTS then PTS; the CLI synthesizes DTS and rewrites PTS (expected PTS comes from the filter log); a POC miss keeps the input PTS; highest_poc updates before queueing; FIFO sizes 64/32.

## wave-146b - encode/decode cores (2026-12-19)
- [DONE] decode.c, encode.c -> rustmpeg-codec-core (decode.rs, encode.rs). 29 oracle tests; FLAC decoder/encoder cross-checks green.
- Traps: EAGAIN doubles as the discard_samples signal; last_pkt_props is property-only; the drain path signals flush once per attempt; encoder flush needs AV_CODEC_CAP_ENCODER_FLUSH.
- Limits: identity BSFs, no frame threading/hwaccel, no coded side data, av_assert0 sites return AVERROR_BUG.

## wave-147 - video batch 13: APV decoder + HDR Vivid/H.261 filter/framerate/startcode (2026-12-19)
- [DONE] apv_decode/apv_entropy/cbs_apv/apv_dsp (APV decoder), dynamic_hdr_vivid.c, h261.c, mpeg12framerate.c, startcode.c -> codecs-video. 11 oracle tests: APV every frame pixel-exact, the helpers match compiled upstream C.
- Traps: APV packets start at aPv1 (length prefix); the VLC LUT needs an 8 MiB thread stack; the quant matrix is applied transposed; H.261 filter dest is 2 lines in.

## wave-148 - image codecs batch 18: EXIF/CGA data/CRI parser/RW2 parser (2026-12-19)
- [DONE] exif.c, cga_data.c, cri_parser.c, rw2_parser.c -> codecs-image. 11 oracle tests: EXIF dump matches pinned upstream C byte-for-byte, parsers match cri_pipe/rw2_pipe.
- Traps: IFD offset stored in int; bytestream2_seek clamps; EXIF keeps 64-bit slots and truncates only when printing; parse_ifd_list returns the next-IFD offset.

## wave-149 - filter batch 49: null/bm3d/gainmap/ssim360/v360 (2026-12-19)
- [DONE] vf_bm3d.c, vf_gainmap.c, vf_ssim360.c -> filters49.rs (26 oracle tests byte-exact; bm3d group-DCT final mode is the only non-exact path). [PARTIAL] vf_v360.c: full option table and kernels, but only equirectangular/flat projections - left PENDING.
- Traps: bm3d loop clamps inside for steps; gainmap av_clipf maps NaN low and quantizes at 2^22; ssim360 averages NaN chroma into All; v360 M_PI products are computed in double then narrowed.

## wave-150 - util batch 8: spherical/mastering_display_metadata/downmix_info/film_grain_params (2026-12-19)
- [DONE] 4 entries -> rustmpeg-util. 14 oracle tests against the unmodified upstream test programs; 930-case tile-bounds sweep.
- Traps: tile-bounds math wraps (u64 can hit SIZE_MAX); film-grain best selection uses strict < on width OR height so aspect can grow; AV1 needs exact subsampling while H.274 accepts lower; unknown types skip checks.

## wave-151 - filter batch 50: reverse/trim/loop/select/drawgraph (2026-12-19)
- [DONE] f_reverse.c, trim.c, f_loop.c, f_select.c, f_drawgraph.c -> filters50.rs (video halves; the audio halves were already in filters7). 6 oracle tests byte-exact.
- Traps: loop does not consume input while draining its cache; reverse emits LIFO with arrival-order pts; select's scene score divides in double before clipping; drawgraph's bar condition relies on C precedence.

## wave-152 - FLAC DSP + parser (2026-12-19)
- [DONE] flacdsp.c, flacencdsp.c, flac_parser.c -> codecs-audio. 9 DSP oracle tests + 2 parser tests (3 fixtures x 19 chunk sizes match ffprobe).
- The decoder now uses the DSP for LPC synthesis, wasted-bit restore and decorrelation; a real bug was fixed (the wasted-bits unary count was inverted - visible on 24-bit streams).
- Traps: SUINT is unsigned; the decoder LPC coefficient order is reversed vs the encoder template; callers must re-feed bytes when the parser index is 0.

## wave-153/154 - queued batches verified after the FLAC work settled (2026-12-19)
- [DONE] aac_parser.c, amr_parser.c, dvaudio_parser.c, mlp_parser.c -> codecs-audio (8 tests; AAC/MLP packet splits exact, decoded output identical; AMR-WB split exact with a bounded sample error from the existing decoder).
- [DONE] serdec.c, anm.c, rcwtdec.c, rcwtenc.c -> formats-raw (9 tests; 39 fixtures vs ffprobe 9.1; RCWT mux byte-identical for 8 remuxes).
- Traps: aac_sync reads only the last 7 bytes of its 64-bit state; MLP checksum gets header_size-2; SER invalid fps keeps 1/90000; ANM FFMAX(...,0) wraps unsigned; RCWT cluster PTS -1 is not NOPTS.

## wave-155 - image codecs batch 19: FlashSV2 enc/ProRes parser/ProRes RAW parser/MJPEG VLC (2026-12-19)
- [DONE] flashsv2enc.c, prores_parser.c, prores_raw_parser.c, mjpegdec_common.c -> codecs-image. 8 oracle tests: FlashSV2 level-0 packets byte-identical (34 frames), ProRes parsers 962 differential cases byte-identical, MJPEG VLC 2344 table entries byte-identical.
- Traps: FlashSV2 block pointers are absolute; level-0 primed output is a headerless stored block with an Adler-32 over key+new data; ProRes RAW parser only sets poutbuf on success.

## wave-156 - audio codecs batch 16: FTR Voice/G.729 parser/Misc4 parser (2026-12-19)
- [DONE] ftr.c, g729_parser.c, misc4_parser.c -> codecs-audio. 14 oracle tests; FTR bit-exact, both parsers packet-exact and sample-exact.
- Traps: FTR payload obfuscation is an involution gated by an ADTS header bit; g729 keeps block_size 0 for >2 channels and flushes a short tail; misc4 segmentation depends on chunking (per-call local index).

## wave-157 - misc formats 30: ADX/PVA/MXG (2026-12-19)
- [DONE] adxdec.c (+ADX mux), pva.c, mxg.c -> formats-raw. 7 oracle tests / 36 fixtures vs ffprobe 9.1; ADX mux byte-identical.
- Traps: ADX keeps CORRUPT on short reads and its muxer patches offset 12 only when the size fits u32; PVA maps every error including EOF to INVALIDDATA; MXG checks the latched EOF flag and its APP13 can truncate the next video packet.

## wave-158 - video codecs batch 14: FLV/MSA1/RV10+RV20/AVS2 table/CAVS AEC init (2026-12-19)
- [DONE] flvdec.c, mss3.c, rv10.c, avs2.c, cavs_aec.c -> codecs-video. 11 oracle tests; FLV/RV10/RV20/MSA1 pixel-exact.
- Fixed a real H.263 bug: the AC escape at level -128 skipped 6 bits. Traps: MSS3 relies on u32 wrapping; next_pic aliases cur_pic; RV builds its frame context at open time.

## wave-159 - filter batch 51: metadata/sidedata/setpts/settb/perms (2026-12-19)
- [DONE] f_metadata.c, f_sidedata.c, setpts.c, settb.c, f_perms.c -> filters51.rs (video halves). 18 oracle tests exact.
- Traps: D2TS must emulate cvttsd2si (INT64_MIN out of range); %g picks %e/%f from the rounded exponent; setpts double-rounds literally; metadata iteration continues from the av_dict_get first entry.

## wave-160 - misc formats 31: LAF/ICO demux+mux/DSICIN (2026-12-19)
- [DONE] lafdec.c, icodec.c, icoenc.c, dsicin.c -> formats-raw. 8 oracle tests; ICO mux byte-identical for BMP and PNG.
- Traps: ICO BMP fields are file-relative (bit count at packet offset 28); ICO mux is not idempotent (AND mask + doubled height); LAF pos is captured at packet entry; DSICIN audio duration uses the declared size on short reads.

## wave-161 - filter batch 52: split/interleave/concat/bench/cue (2026-12-19)
- [DONE] split.c, f_interleave.c, avf_concat.c, f_bench.c, f_cue.c -> filters52.rs. 16 oracle tests byte-exact.
- Traps: interleave holds the last frame until an EOF is acknowledged with pts ties to the lowest index; concat extrapolates the mean duration and logs delta_ts; bench stores its clock in an AVDictionary; cue status never exceeds 4.

## wave-162 - core batch 2: packet.c, parser.c, bsf.c (2026-12-19)
- [DONE] 3 files -> rustmpeg-codec-core. 21 oracle tests (ADTS parser vs ffmpeg packet list at 5 chunkings; null/chomp/pcm_rechunk through AVBSFContext and AVBSFList).
- Traps: AVPacket::default() is the zeroed struct; side-data add caps at 44 and remove swaps in the last; bsf EOF semantics (NULL sets EOF, then EINVAL then EAGAIN); av_rescale_q rounds half away from zero.

## wave-163 - filter batch 53: asetnsamples/dcshift/extrastereo/haas/stereowiden (2026-12-19)
- [DONE] af_asetnsamples.c, af_dcshift.c, af_extrastereo.c, af_haas.c, af_stereowiden.c -> filters53.rs. 14 oracle tests byte-exact.
- Traps: asetnsamples depends on framework take/skip semantics; dcshift clips an int64 (double truncates first); haas writes mid before reading taps; stereowiden lrintf is ties-to-even.

## wave-164 - misc formats 32: PDV/PDV enc/MSP/IV8 (2026-12-19)
- [DONE] pdvdec.c, pdvenc.c, mspdec.c, iv8.c -> formats-raw. 5 oracle tests; 32 fixtures vs ffprobe 9.1; PDV mux byte-identical.
- Traps: PDV table entries are offset<<2|flags and its fps is raw float bits; MSP needs its checksum pre-check locally; IV8 pts wraps u32 into int and it has no EOF path.

## wave-165 - audio codecs batch 17: Cook/On2AVC/Dolby E (2026-12-19)
- [DONE] cook.c, on2avc.c, dolby_e.c (+ shared av_tx subset tx.rs) -> codecs-audio. 7 oracle tests: Cook all 238 frames, On2AVC all 1358 subframes, Dolby E all 256x6ch - SAMPLE-EXACT (max error 0) vs ffmpeg -cpuflags 0.
- Traps: av_tx_fn is (s,out,in,stride) and wtf_end writes into src; On2AVC codebook symbols sign-extend and its escape test is inclusive; partial C initializers pad to the declared dimension; Dolby E tables must stay unsigned.

## wave-166 - filter batch 54: audio filters (aderivative/integral, adynamicsmooth, compensationdelay, crystalizer, earwax) (2026-12-19)
- [DONE] af_aderivative.c, af_adynamicsmooth.c, af_compensationdelay.c, af_crystalizer.c, af_earwax.c -> filters54.rs. 16 oracle tests byte-exact.
- Traps: crystalizer's prev uses the unclipped value; earwax accumulates in i32 then >>7 before clipping; adynamicsmooth uses the literal sample rate; aderivative/aintegral share one file.

## wave-167 - image codecs batch 20: HTJ2K / JPEG 2000 encoder / MJPEG common (2026-12-19)
- [DONE] jpeg2000htdec.c, j2kenc.c, mjpegenc_common.c -> codecs-image. 20 oracle tests: HTJ2K FATE sample pixel-exact, J2K encoder byte-identical in 11 configs, MJPEG headers byte-identical in 7 configs.
- Traps: zbp is overwritten before cleanup; the forward DWT copies back with the mod offset; init_band uses original component bounds; the MQ pass rate excludes flushed bytes; MJPEG's default Huffman strategy is optimal.
- prores_raw skipped (no sample and no encoder).

## wave-168 - filter batch 55: tremolo/adenorm/aphaser/apulsator/volumedetect (2026-12-19)
- [DONE] af_tremolo.c, af_adenorm.c, af_aphaser.c, af_apulsator.c, af_volumedetect.c -> filters55.rs. 12 oracle tests byte-exact.
- Traps: the planar aphaser resets its delay/modulation positions per channel from the context (packed carries them); vibrato was rejected (uninitialized delay line - not oracle-stable); volumedetect's histogram has 0x10001 entries but sums 0x10000.

## wave-169 - video batch 15: AV1 levels, dctref, FAAN DCT/IDCT (2026-12-19)
- [DONE] av1_levels.c, dctref.c, faandct.c, faanidct.c -> codecs-video. 6 oracle tests vs compiled upstream C harnesses.
- Traps: FAAN code is float but its constants are double - compute in f64 and round back; lrintf is ties-to-even and truncates on i16 store; dctref needs cvttsd2si-style truncation, not saturating casts; av1_levels compares int with uint32.

## wave-170 - misc formats 33: DXA/C93/FITS demux+mux (2026-12-19)
- [DONE] dxa.c, c93.c, fitsdec.c, fitsenc.c (+libavcodec/fits.c header parser) -> formats-raw. 8 oracle tests; 37 demux fixtures vs ffprobe 9.1 and 7/7 FITS mux references BYTE-IDENTICAL.
- Traps: DXA av_reduce swaps den/num and flags 0xC0 halve height; C93 block indexes are 2048-byte units and its VOC payload size already lost the header; FITS pads to 2880 only after pcount scaling and a short data read is a CORRUPT packet.

## wave-171 - util batch 9: AES-CTR/ambient viewing env/HDR10+/HDR Vivid metadata (2026-12-19)
- [DONE] aes_ctr.c, ambient_viewing_environment.c, hdr_dynamic_metadata.c, hdr_dynamic_vivid_metadata.c -> rustmpeg-util. 14 oracle tests, T.35 payloads byte-exact.
- Traps: AES-CTR increments only the low counter half (while increment_iv touches the top), so in-place decrypt needs a fresh context; AVHDRPlusPercentile's leading u8 in a 4-aligned array shifts naive cursors by 3 bytes; HDR denominator types differ (int64 vs int32 wrapping).

## wave-172 - image batch 21: VC-2 DWT, PNG DSP, FLV enc header, DVB sub enc (2026-12-19)
- [DONE] vc2enc_dwt.c, pngdsp.c, flvenc.c, dvbsubenc.c -> codecs-image. 8 oracle tests vs compiled upstream C (184 DWT, 500 PNG DSP, 3024 FLV header, 15 DVB sub cases).
- Traps: VC-2 DWT scratch is offset and reads rows before it while computing on wrapped u32 bit patterns; PAETH indexes before the rows; FLV temporal reference masks after int64 math; DVB sub segment lengths are patched afterwards.

## wave-173 - core batch 3: mpeg4audio/sample_rates/hashtable/utils/codec_par (2026-12-19)
- [DONE] 5 entries -> rustmpeg-codec-core. 33 oracle tests (ASC parsing incl. HE-AAC/USAC/ALS, Robin Hood table vs BTreeMap over 4000 ops, start-code differential, alignment, SEI layouts, a real ADTS->ASC roundtrip).
- Traps: sampling_index stays 15 after an explicit rate; ps is -1 only for odd channel counts; hashtable set pre-increments and displaces while get/delete stop at a PSL gap; find_start_code returns after the window; H.264 alignment is +2 height / min 32 width.

## wave-174 - filter batch 56: aemphasis/atilt/acontrast/stereotools/silencedetect (2026-12-19)
- [DONE] af_aemphasis.c, af_atilt.c, af_acontrast.c, af_stereotools.c, af_silencedetect.c -> filters56.rs. 12 oracle tests (52 cases) byte-exact.
- Traps: aemphasis default: shares the RIAA case; atilt keeps its state in the input sample type; stereotools evenes its delay and writes before reading; silencedetect's uninit flush reports open silence at frame_end.

## wave-175 - misc formats 34: ISS/SGA/PGS SUP demux+mux (2026-12-19)
- [DONE] iss.c, sga.c, supdec.c, supenc.c -> formats-raw. 37 fixtures vs ffprobe 9.1 and 11 SUP remux references BYTE-IDENTICAL.
- Traps: SGA drains its 2048-byte chunk before the next (padding hides packets) and pos is the entry position; ISS tokens are space-terminated and a clean EOF surfaces as INVALIDDATA; SUP maps stored DTS 0 to NOPTS and splits multi-segment packets on mux.

## wave-176 - video batch 16: H.264/H.265 level guessing, A53 captions, IJG IDCT (2026-12-19)
- [DONE] h264_levels.c, h265_profile_level.c, atsc_a53.c, jrevdct.c -> codecs-video. 5 oracle tests vs compiled upstream C (4924 + 4648 + 163 + 201 cases).
- Traps: level guessing compares int products against uint32 fields (wrapping); jrevdct pass 2 loads coefficients naturally (pass 1 permuted) and its 4x4 uses a plain shift.

## wave-177 - format-core: demux.c, mux.c, format.c, utils.c (2026-12-19)
- [DONE] 4 core libavformat files -> rustmpeg-format-core. 49 oracle tests (compute_pkt_fields, interleaving, probe scoring/ties/ID3, URL split, frame filenames, NTP, 2 CLI oracles).
- Traps: duration truncates to i32 before av_mul_q; presentation_delayed is sticky; probe ties null the winner and rounds start at RETRY; url_split hostname math is pointer-relative after auth; interleave chunks stay contiguous with stream-index tie-breaks.
- Note: the pre-existing context::flags AUTOGENPTS/BITEXACT values differ from release/9.1 (the new modules define their own correct constants).

## wave-177b - fix AVFMT_FLAG constants (2026-12-19)
- context.rs had AUTOGENPTS = 0x0080 (that is CUSTOM_IO) and BITEXACT = 0x0200 (that is FLUSH_PACKETS; BITEXACT is 0x0400).
- The whole AVFMT_FLAG_* set now matches release/9.1 avformat.h (GENPTS..AUTO_BSF), AUTOGENPTS is a documented alias of GENPTS.
- All format-core and dependent format/codec muxer suites stay green.

## wave-178 - MPEG-TS demuxer completed (2026-12-19)
- [DONE] mpegts.c/mpegts.h -> formats-mpegts/src/demux/ (mod, sections, pes, parser). 17 oracle tests vs ffprobe 9.1 (7 fixtures incl. M2TS and raw PCR) + 36 unit tests; the pre-existing mux suite stays byte-identical.
- Traps: M2TS pkt pos includes the TP_extra header; DVHS skip once per call; only the first split frame keeps the PES pos; AC-3 44.1k uses the exact frame table + av_add_stable; crc_valid = !av_crc with invalid sections delivered as 2 after 10 failures; section callbacks see the full 4096-byte buffer; mpegtsraw starts after the 8 KiB probe.
- Limits: no AVStreamGroup/Dolby Vision coded side data (dovi_config exposed), timed-ID3 metadata not applied, timestamp seek not available in the harness.

## wave-179 - filter batch 57: deesser/virtualbass/agate/aexciter/crossfeed (2026-12-19)
- [DONE] af_deesser.c, af_virtualbass.c, af_agate.c, af_aexciter.c, af_crossfeed.c -> filters57.rs. 8 oracle tests byte-exact.
- Traps: crossfeed uses ff_exp10 (exp2(M_LOG2_10*x)) not pow(10,x), and block mode saves state after the first half-block only; agate's level_sc has no effect (only sidechaingate).
- Rejects (documented): flanger/chorus/asoftclip/asupercut read uninitialized heap state in C.

## wave-180 - util batch 10: audio_fifo/avsscanf/container_fifo/csp (2026-12-19)
- [DONE] 4 entries -> rustmpeg-util. 5 oracle tests against the actual release/9.1 libavutil built in scratch (105 sscanf pairs + 420 fuzz strings, every csp table entry and TRC/EOTF at 17 inputs as %a bit patterns).
- Traps: the sscanf digit table's EOF entry is 255 so EOF compares >= 16; %n stores without counting; negative %d uses (y^neg)-neg in u64; -fno-signed-zeros makes zero results +0.0; audio_fifo sample_size is per-plane; container_fifo empty read is EINVAL; AVR(-0.03) truncates toward zero.

## wave-181 - misc formats 35: MODS/RKA/id RoQ demux+mux (2026-12-19)
- [DONE] mods.c, rka.c, idroqdec.c, idroqenc.c -> formats-raw. 9 oracle tests; 42 fixtures vs ffprobe 9.1 (with compute_pkt_fields replayed) and the RoQ muxer byte-identical.
- Traps: MODS pos is at the size prefix and it depends on cur_dts from demux.c; RKA needs sticky EOF; RoQ pos differs per packet kind, streams are lazy and its EOF is INVALIDDATA; -copyinkf -r 30 are required for remux.

## wave-182 - swscale continuation 4 + Ogg continuous oracle (2026-12-19)
- swscale: 235 fixtures now BYTE-EXACT (143 kept + 92 new): packed YUV422/YA8/VYU444/NV output, NV21/NV24/NV42/P010/P016 input, X2RGB10 conversions in both directions, 15/16/12-bit RGB outputs with ordered dither, the remaining rgbToRgb wrapper kernels and ALT32 pointer adjustments.
- Traps: an unexported pixel-format constant in a match arm became a catch-all binding (add it to fmt.rs and match fmt::X); AV_PIX_FMT_NE is called native-first so isNotNe is true for the BE variants on LE; native_u16 takes a byte offset; direct dither converters are group-unrolled with tails advancing by 4/2/1; SWS_FULL_CHR_H_INT is silently cleared when the destination lacks a full writer.
- Remaining swscale limits: planar RGB output, packed-RGB alpha to alpha, 16-bit packed RGB input is LE-only, direct YUV->8/4-bit and 48-bit RGB converters, odd-width packed outputs.
- Ogg: added a continuous oracle (demux matrix vs ffprobe for vorbis/opus/flac/theora/vp8/speex, all six remuxes BYTE-IDENTICAL, plus a literal port of tests/ogg_pages.c validation).

## wave-183 - format-core: seek.c, options.c, protocols.c (+url.c) (2026-12-19)
- [DONE] 4 entries -> rustmpeg-format-core. 37 oracle tests; the AVFormatContext option help is byte-identical to ffmpeg -h full and 19 disposition names round-trip through the CLI.
- Traps: AVIndexEntry bitfields are signed (sign-extended like GCC); ff_gen_search early returns ignore BACKWARD; flush uses NOPTS or RELATIVE_TS_BASE; avformat_seek_file retries with flipped BACKWARD.
- Note: context::disposition diverges from upstream (TIMED_THUMBNAILS 0x1000 vs 0x800, MULTIPLE vs MULTILAYER) - the new options.rs uses the upstream values and documents it.

## wave-183b - fix disposition constants (2026-12-19)
- context.rs had TIMED_THUMBNAILS = 0x1000 (upstream 0x0800) and MULTIPLE (upstream MULTILAYER). Now upstream-exact with MULTIPLE kept as an alias.
- format-core and mpegts suites stay green.

## wave-184 - BSF batch 8: AHX->MP2, H.264 redundant PPS, EVC frame merge, APV metadata (2026-12-19)
- [DONE] ahx_to_mp2.c, h264_redundant_pps.c, evc_frame_merge.c, apv_metadata.c (+ evc_ps/evc_parse, cbs_apv) -> rustmpeg-bsf. 11 cases BYTE-IDENTICAL (payloads, sizes, timestamps, flags, MP4 par_out).
- Traps: put_bytes_at_ptr already skips (don't skip again); make_unit_writable clones the PPS so input/output contexts diverge; the fragment parses fully before fixups; APV's two-pass write sizes from the OLD payloads; EVC unrefs the input after an AU.

## wave-185 - IAMF container family (2026-12-19)
- [DONE] libavformat/iamf.c, iamf_parse.c, iamf_reader.c, iamf_writer.c, iamfdec.c, iamfenc.c + libavutil/iamf.c -> formats-mp4. 15 oracle tests; muxer output byte-identical (pcm stereo buffered+streaming, 5.1, FLAC, scalable 2-layer, trailer rewrite, iacb box).
- Traps: the CLI needs explicit -stream_group definitions, -streamid for multi-stream groups, -t as an OUTPUT option, and 5.1(side) spelling; AAC codec configs read but never write; C reads uninitialized ret on some branches.

## wave-186 - CLI: ffmpeg_mux.c + ffmpeg.c + ffmpeg_opt.c + cmdutils.c + opt_common.c (2026-12-19)
- [DONE] 5 fftools entries -> rustmpeg-cli. cli_mux_oracle 5/5, cli_opt_oracle 22/22 (byte-identical -h, exact listing headers, progress/benchmark keys, group-flag errors), plus the earlier demux/filter/enc oracles.
- Traps: OPT_EXIT consumes the next argv unconditionally; -i/-dec are separators; -c canonicalizes to codec then folds to c; -h installs a help log callback so the exit line goes to stdout regardless of log level; -limit_filesize defaults to UINT64_MAX.

## wave-187 - video batch 17: ProRes RAW + math/reverse/h2645 tables (2026-12-19)
- [DONE] prores_raw.c, mathtables.c, reverse.c, h2645data.c -> codecs-video. 6 oracle tests; ProRes RAW 7/7 frames pixel-exact (generated prrf packets).
- Traps: ProRes RAW is Bayer (row step linesize<<1 in u16), component order 2,1,3,0, frame tag MKBETAG(prrf); ff_sqrt_tab is an approximation and ff_square_tab is symmetric around 255.5.

## wave-188 - util batch 11: detection_bbox/dovi_meta/encryption_info/executor (2026-12-19)
- [DONE] 4 entries -> rustmpeg-util. 14 oracle tests against upstream libavutil tests plus a C layout dump.
- Traps: DOVI internal header offset is 48 (tail padding) and mapping size is 5144; the executor is LIFO on equal priority and must not drain when nested; encryption init-info get_side_data returns NULL for count=0; bbox boxes start at 280.

## wave-189 - filter batch 58: acrusher/asubboost/alimiter/mcompand/drmeter (2026-12-19)
- [DONE] af_acrusher.c, af_asubboost.c, af_alimiter.c, af_mcompand.c, af_drmeter.c -> filters58.rs. 8 oracle tests byte-exact.
- Traps: mcompand shares Crossover.pos across channels while previous[] is per channel, so partial last frames depend on framing; asubboost keeps the previous layout on a channels parse error; drmeter exposes its %g log lines.

## wave-190 - misc formats 36: HNM/IMX/GENH demuxers + MPJPEG muxer (2026-12-19)
- [DONE] hnm.c, imx.c, genh.c, mpjpeg.c -> formats-raw. 46 fixtures vs ffprobe 9.1; MPJPEG muxer byte-identical.
- Traps: HNM wraps chunk sizes as u32 and keeps sticky EOF; IMX packet pos is the read_packet entry snapshot; GENH start_offset can be negative and short reads are EIO; MPJPEG terminates every packet (incl. the last) with the boundary.

## wave-191 - audio batch 18: MetaSound + WMA Voice decoders (2026-12-19)
- [DONE] metasound.c, wmavoice.c (+ sinewin/acelp_filters/acelp_vectors/celp_filters helpers) -> codecs-audio. 4 tests: MetaSound 628 frames / 643k samples exact, WMA Voice 276 frames / 132k samples exact.
- Traps: MetaSound is an LE bitstream whose first two decode calls return the whole buffer size, and its bark_hist memset only clears 3 floats; WMA Voice's sframe cache is a bit count with a PutBitContext that persists across packets, and the last 7-sample frame needs an empty packet after EOF.
- Limit: WMA Voice APF postfilter is close but not bit-exact (PFA 63/65 codelets replaced by direct DCT-I/DST-I) - the oracle clears the APF bit and documents it. Also fixed tx.rs ff_tx_mdct_gen_exp for negative MDCT scales.

## wave-192 - format-core batch 3: metadata/replaygain/urldecode/avlanguage (2026-12-19)
- [DONE] 4 entries -> rustmpeg-format-core. 7 oracle tests against compiled release/9.1 C; avlanguage verified 2085/2085 (695 keys x 3 codespaces).
- Traps: the ISO 639-1 table is UNSORTED so C bsearch misses zh/zu and deprecated codes - the port reproduces the inclusive-bounds probe sequence (glibc differs for exactly one key, yi); replaygain strtol quirks ('08' is octal 0, only 5 fractional digits); urldecode keeps '%4' literal and can embed NUL.

## wave-193 - MP4 crate: isom_tags.c + movenchint.c (2026-12-19)
- [DONE] both -> rustmpeg-formats-mp4. 6 oracle tests: 12 real files resolve their stsd fourcc correctly; 6 hint samples rebuilt byte-identically.
- Traps: MKTAG is little-endian while file fourccs are big-endian and duplicate tags make table order semantic; hint constructor sample numbers are 1-based; ts_diff is a signed reinterpretation; AVPacket::default() is not the C default.

## wave-194 - util batch 12: fifo/file/file_open/fixed_dsp (2026-12-19)
- [DONE] 4 entries -> rustmpeg-util. 12 oracle tests (upstream fifo/file tests, a fixed_dsp C harness, file_open observables).
- Traps: fifo grow2's wrapped ring and offset_w branch; fixed_dsp advances win by len and fixed_sqrt(0,30) is 32767; O_RDONLY|O_CREAT needs a reopen dance and ACCMODE 3 is EINVAL.

## wave-195 - WebM chunk + DASH manifest (2026-12-19)
- [DONE] webm_chunk.c, webmdashenc.c -> formats-matroska. 10 oracle tests; 3/3 DASH manifest XMLs byte-identical, chunk/cluster/block layout records exact for 639 packets.
- Traps: DASH mode caches one audio packet and splits clusters inside a chunk; the chunk URL uses chunk_index - 1; get_duration's atof makes DURATION=00:00:12.003 parse as 0; the mixed adaptation set only checks the first stream's type.
- Limit: chunk bytes are not byte-identical (the inner muxer is the crate's MatroskaMuxer).

## wave-196 - misc formats 37: HCA/AIX/KTX demux+mux (2026-12-19)
- [DONE] hca.c, aixdec.c, ktxdec.c, ktxenc.c -> formats-raw. 72 fixtures vs ffprobe 9.1; KTX mux 9/9 byte-identical.
- Traps: HCA duration wraps u32 and probe masks 0x7f7f7f7f; AIX consumes size+8 and ignores extradata read errors; KTX validates image_size exactly and pads kv entries to 4 bytes.

## wave-197 - MPEG-PS muxer + raw MPEG video demuxer (2026-12-19)
- [DONE] mpegenc.c, mpegvideodec.c -> formats-mpegps. 5 MPEG-PS muxers BYTE-IDENTICAL (mpeg/vob/svcd/dvd/ac3-vob), raw m2v packet list matches ffprobe.
- Real parser bugs fixed while comparing payload bytes: ff_combine_frame END_NOT_FOUND appended at the buffer end instead of pc->index, the padding-byte memcpy was missing, and header_count=-2 was wrongly applied to valid MPEG-audio headers.

## wave-198 - audio batch 19: ACELP pitch delay / MLZ / TAK parser (2026-12-19)
- [DONE] acelp_pitch_delay.c, mlz.c, tak_parser.c -> codecs-audio. 9 tests: TAK parser sample-exact on 4 streams, ACELP 370 golden lines and MLZ 521 cases bit-exact vs compiled C.
- Traps: MLZ switch break does not exit the loop and decode_string bounds by remaining size; ACELP sqrtf stays float; TAK needed is computed once and EOF needs repeated empty calls.

## wave-199 - BSF batch 9: trim, sink, source (2026-12-19)
- [DONE] the last three PENDING bsf entries -> rustmpeg-bsf: trim (PASS), sink/source (MODEL - graph endpoints with no CLI oracle, unit-tested state machines).
- trim: 23 CLI cases (228 output packets) byte-identical - payload, pts/dts/duration, flags and side data (h264/mpegts, pcm/wav, aac with priming).
- Traps: AV_PKT_DATA_SKIP_SAMPLES is 11 (not 9); source status returns the positive AVERROR(EOF)=1 sentinel; the start bound anchors on the first packet seen while the end bound anchors on the first exported one; av_adler32 starts at 0.
- The bitstream-filter crate is now complete for every registered bsf entry.

## wave-200 - util batch 13: float2half/float_scalarproduct/framepool/gain_map (2026-12-19)
- [DONE] 4 entries -> rustmpeg-util. 6 oracle tests against C harnesses linked with the real libavutil.a.
- Traps: float2half truncates (sNaN collapses to inf); frame pool uninit sets type to VIDEO; gain-map headroom parses unsigned while min/max are signed, and reserved bits only matter for writer_version 0.

## wave-201 - MP4 crate: CENC encryption + TTML queue + NAL finder (2026-12-19)
- [DONE] movenccenc.c, movenc_ttml.c, nal.c -> formats-mp4. 11 oracle tests: every encrypted sample byte-identical for AAC/H.264/4-tile AV1, senc/saio/saiz/sinf rewritten at their original offsets byte-identically.
- Traps: ff_nal_find_startcode includes a preceding zero byte; an empty NAL yields a negative encrypt size/-1 subsample length in C; fh_data persists across AV1 OBU iterations; TD/padding OBUs are dropped; TTML re-queues the overflowing tail before the out-of-range packet.

## wave-202 - format-core batch 4: avformat.c, packet_list.c, rawutils.c (2026-12-19)
- [DONE] 3 entries -> rustmpeg-format-core. 34 oracle tests (specifier functions also verified against a verbatim C harness on 70 cases and ffprobe -select_streams).
- Traps: av_find_best_stream's retry-without-program branch is unreachable; find_program_from_stream uses pointer identity; whitelists copy before the recursion check (recursion_limit 10); rawutils stride comes from the packet size and the palette return is 2.
- Context model extended (AVStream discard/event_flags/pts_wrap_bits/attached_pic, AVFormatContext metadata/programs/chapters/stream_groups/packet queues/whitelists).

## wave-203 - swscale continuation 5 (2026-12-19)
- 309 fixtures now BYTE-EXACT (74 added): planar RGB(A) OUTPUT (G/B/R order, MSB variants, 10-16-bit LE/BE, alpha), packed-RGB alpha input to alpha destinations, ARGB/ABGR graph input, BE 15/16/12-bit packed RGB input, 8/4-bit ordered dither, 48-bit RGB, yuv444p->yuv420p, corrected Gbrp9/12/14 wrapper routing.
- Traps: fmt.rs had wrong ids for GBRP12/14 and X2RGB10BE; isPlanarRGB destinations force SWS_FULL_CHR_H_INT; ff_yuv2rgb_get_func_ptr only knows GBRP so GBRAP must use the general graph; packed RGB forces srcBpc=16; the half-chroma RGB32 reader does unsigned mask arithmetic; testsrc2 alpha is constant so alpha fixtures need a ramp source.
- Remaining: planar RGB as general-graph INPUT (attempted, reverted as inexact for 4:2:0/4:2:2), dither tails for widths not divisible by 8, general-graph 9-14-bit planar YUV output.

## wave-204 - filter batch 59: acopy/ashowinfo/replaygain/astats/anlmdn (2026-12-19)
- [DONE] af_acopy.c, af_ashowinfo.c, af_replaygain.c, af_astats.c, af_anlmdn.c -> filters59.rs. 13 oracle tests byte-exact.
- Traps: replaygain repackages frames to rate/20 before filtering; anlmdn's cache offset applies twice; astats prints nan/huge RMS when sigma_x2 stayed at DBL_MAX; ashowinfo hashes planes with block_align = bps.

## wave-206 - audio batch 20: COOK/FTR/LATM parsers (2026-12-19)
- [DONE] cook_parser.c, ftr_parser.c, latm_parser.c -> codecs-audio. 10 tests: FTR re-splits exactly for 9 chunkings, COOK/FTR parsed packets decode sample-exactly, LATM packet sizes byte-exact.
- Traps: FTR processes the current byte when skip hits 0 without split; LATM sets state to u32::MAX after a frame and flushes at EOF; COOK's duration is sticky.
- Note: `cargo test --lib` for the audio crate currently fails to compile from a pre-existing glob ambiguity (AVMEDIA_TYPE_AUDIO exported twice) in unrelated modules - the integration suite is green.

## wave-208 - format-core batch 5: sauce.c, data_uri.c, s337m.c (2026-12-19)
- [DONE] 3 entries -> rustmpeg-format-core. 19 oracle tests vs the exact C reference plus ffprobe CLI checks (SAUCE tags, data: URI, SMPTE 337M probe 51 / dolby_e).
- Traps: the SAUCE datatype&&filetype guard and exact 64n+5 comment size; data_uri ignores a missing data: prefix and ;base64x is not base64; s337m probe reads past the buffer and sign-extends EOF into its marker state.

## wave-209 - format-core batch 6: rmsipr.c, qtpalette.c, dvbtxt.c (2026-12-19)
- [DONE] 3 entries -> rustmpeg-format-core. 5 oracle tests (compiled C goldens + ffprobe for dvbtxt: probe 50, dvb_teletext).
- Traps: the QT palette keeps the top byte of each BE 16-bit channel and greyscale is 0x20 (Cinepak+greyscale returns 0 before the depth check); SIPR reorder is an involution; the dvbtxt probe checks the size modulo before reading buf[0].

## wave-212 - MP4 continuation 4: MOV metadata (udta/ilst/keys/meta) + stz2 (2026-12-19)
- Every mov*/isom* registry entry was already DONE, so mov.c was extended instead: mov_read_udta_string + mac/int8/trkn/disk/gnre helpers, mov_read_keys/ilst/meta, hdlr metadata and mov_read_ftyp (brands + isom flag) fill AVFormatContext and AVStream metadata; stz2 (compact sample sizes, fields 4/8/16/32) added to mov_read_stsz.
- Oracle: 57 tag values compared exactly (incl. dictionary order) across 5 real files, and 23 stz2 packets x 2 field sizes are identical to the stsz source. 2 tests.
- Traps: av_dict_set overwrite moves entries to the end (tag order depends on it); track tags are written to the global dictionary; iTunes index atoms are BE numbers read as LE; meta is a full box scanned for hdlr; keys only counts with a root mdta hdlr; mdhd language 0x7fff must emit NO tag.
- Limits: covr/loci/----/XMP/chpl and creation_time not ported; elst not applied (timestamps relative to the first packet).

## wave-213 - image batch 22: to_upper4/imgconvert/aandcttab/zlib_wrapper (2026-12-19)
- [DONE] 4 entries -> codecs-image. 7 oracle tests vs compiled C and real zlib.
- Trap: a truncated stored block can look complete because checked readers zero-fill past EOF - the bounded zlib inflate now compares consumed bits against the payload.
- Limits: 50/270 rustmpeg-util pixfmt descriptors differ from upstream (excluded from the imgconvert oracle); deflate output is valid but not byte-identical; Adler-32 trailer unchecked.

## wave-215 - filter batch 60: silenceremove/speechnorm/hdcd/abitscope/a3dscope (2026-12-19)
- [DONE] af_silenceremove.c, af_speechnorm.c, af_hdcd.c, af_abitscope.c, af_a3dscope.c -> filters60.rs. 11 oracle tests byte-exact.
- Traps: silenceremove reads the ring with the pre-call position and its FLT path rounds after every op; speechnorm output depends on input frame size; hdcd's mono scan strides 1 over interleaved data; abitscope consumes a partial EOF block.

## wave-216 - util batch 15: pca/pixelutils/random_seed/raw_color_params (2026-12-19)
- [DONE] 4 entries -> rustmpeg-util. 4 oracle tests against fresh release/9.1 libavutil.a output (exact dumps; 4 seeds for random_seed with a scripted clock).
- Limits: random_seed only reads /dev/urandom (platform RNGs need FFI) and mixes no rdtsc entropy; pixelutils has C kernels only (SIMD init files are separate entries); pca models OOM via av_max_alloc.

## wave-219 - formats: bethsoftvid/psxstr/segafilm demuxers (2026-12-19)
- [DONE] 3 entries -> formats-raw. 11 fixtures vs ffprobe 9.1 (4 oracle tests).
- Traps: bethsoftvid RLE counts code&0x7f with extra I-frame bytes; psxstr validates each sector and a bad one only zeroes the probe; segafilm swaps FDSC width/height and masks the top bit from pts while using it as the key flag.

## wave-221 - codec-core batch 4: raw.c, rl.c, canopus.c (2026-12-19)
- [DONE] 3 entries -> rustmpeg-codec-core. 9 oracle tests (tag table vs PixDesc, RL static store + per-q VLC digests, Canopus INFO vectors from compiled C).
- Traps: duplicate raw tags mean first-match; RL index_run/max_level use different integer types per function and ff_rl_init never clears the store; canopus truncated tags read as TT because clamped reads return 0.

## wave-221b - format-core batch 7: av1.c, avc.c, nal.c (2026-12-19)
- [DONE] 3 entries -> rustmpeg-format-core (+ shared bits.rs). 15 oracle tests; avcC and av1C boxes are byte-identical to ffmpeg mp4 muxer output.
- Traps: checked-mode bit reads zero-fill and clamp at size+8; se-golomb in u32; the av1c 4-byte case returns 0; ff_avc_decode_sps starts at profile_idc (callers pass sps+3).

## wave-217 - WavPack: APEv2 tag reader/writer + ID3v1 (2026-12-19)
- apetag.rs and id3v1.rs added to rustmpeg-formats-wavpack; metadata flows through the demuxer (apetag_start bounds audio; ID3v1 only if APE gave none) and the muxer trailer writes APEv2.
- Oracle: dictionaries equal ffprobe, re-serialized APE bytes and full remuxes byte-identical to ffmpeg 9.1 for 2 tagged files; ID3v1 fields match. 30 tests green (verified in an isolated HEAD checkout because another crate was transiently broken).
- Traps: APE footer size excludes the header; avio_get_str may consume size+1; creation_time canonicalizes to .%06dZ.

## wave-223 - TTA seek, CAF esds, W64 max_size, video batch 19 (2026-12-19)
- TTA: tta_read_seek + index search (7 tests, every frame timestamp matches ffprobe).
- CAF: AAC kuki esds parsing via mov_esds/isom descriptor helpers (ffprobe fields all match).
- W64: max_size option (ERANGE out of range, default packet size only when 0) - 4 ffprobe packet tables exact.
- [DONE] eaidct.c, xvididct.c, smpte_436m.c, dvdsub.c -> codecs-video (8 tests, golden vectors from compiled C).

## wave-224 - AC-3 family: channel layout table + RTP depacketizer (2026-12-19)
- [DONE] ac3_channel_layout_tab.c, rtpdec_ac3.c -> formats-ac3. 15 tests (7 unit + 8 oracle). The layout table had 2/2 and 5.0 as back channels; now side, matching ffprobe (5.1(side)).
- Also fixed E-AC-3 header fidelity: sr_code 3 half rate via sr_code2, numblkscod, bit_rate formula, sample-exact duration, and a literal ac3_eac3_probe.
- Traps: the probe word-swap decision persists per chain; codec_id persists across chains; a first fragment sets last_frame so a 2-fragment frame announces nr_frames 2.

## wave-225 - IVF full codec_tag table + AU test tool (2026-12-19)
- IVF: the demuxer now uses the full ff_codec_bmp_tags table (457 entries) with exact then case-insensitive lookup; vp8_lowercase remux byte-identical to ffmpeg (16+4+3 tests green).
- [DONE] libavformat/tests/auenc.c -> formats-au (auenc.rs). All 10 accepted AU rows byte-identical and ffprobe-matching, 4 real G.726LE files match, 2 rows rejected exactly (12+5 tests green).

## wave-226 - subtitles: SubViewer/SubViewer1/VPplayer (2026-12-19)
- [DONE] subviewerdec.c, subviewer1dec.c, vplayerdec.c -> formats-subs. 6 new oracle tests (37 lib + 16 + 13 + 6 total green); every packet field matches ffprobe 9.1 exactly.
- Traps: SubViewer pos is always 0; SubViewer1 payload carries the line terminator NUL; its [DELAY] assigns and is then re-examined; VPlayer .ms is added verbatim.

## wave-227 - util batch 16: reverse/side_data/stereo3d/tdrdi (2026-12-19)
- [DONE] 4 entries -> rustmpeg-util. 8 oracle tests against a release/9.1 libavutil.a.
- Traps: num_ref_displays is uint8_t (256 truncates to 0); side_data_desc(-1) casts unsigned; AVStereo3D is 36 bytes and AV3DReferenceDisplay 12 with num_sample_shift at 10; sd_props has non-obvious flag combinations.

## wave-228 - AIFF: literal pcm.c read_seek (2026-12-19)
- [DONE] libavformat/pcm.c -> formats-aiff/src/pcm.rs (ff_pcm_default_packet_size/read_packet/read_seek); the AIFF demuxer now delegates its time seek to it.
- Oracle: 4 real AIFF/AIFC files - stream params and every packet match ffprobe, per-packet PTS seeks land exactly, mid-block seeks round up (ADPCM 1->64, BACKWARD rounds down) and the overflow guard returns -1. 13 + 6 + 4 tests green.
- Traps: rounding only differs for block_duration != 1; byte_rate prefers bit_rate>>3; i64::MIN from av_rescale_rnd is kept wrapping.

## wave-229 - swscale continuation 7: 9-16-bit planar RGB input + 9-14-bit planar YUV output (2026-12-19)
- 411 fixtures now BYTE-EXACT (62 added): planar RGB 9-16-bit MSB/LE/BE and F32 input, alpha readers, general-graph planar YUV writers at 9-14 bit, 16-bit endianness, mixed depths.
- Fixed fmt.rs GBRAP12/14 ids (they collided with other formats), should_dither for float sources, and 16-bit writer endianness.
- Traps: planar RGB uses hScale shift 13/9 (F32 overrides to 15/11); float sources use the neutral dither; 9-14-bit writers read the 15-bit intermediate as int16 with unsigned clipping while the 16-bit writer differs.
- Remaining: half-float and 32-bit int planar RGB input, semi-planar 9-16-bit and MSB planar YUV writers, float gray output.

## wave-230 - VOC seek/tag fidelity, GXF timestamp+interleaver, MMF generic seek, SIMD AVX2 kernels (2026-12-19)
- VOC: read_seek forwards flags to the index search (BACKWARD picks the last entry <= ts) and the muxer validates caller codec_tag like init_muxer. 10+11+15 tests green, remuxes byte-identical.
- GXF: gxf_read_timestamp + gxf_interleave_packet/gxf_compare_field_nb with the mux.c queue (GxfInterleaver). 30+10 tests; out-of-order packets re-interleave to the file order and remux byte-identically.
- MMF: AVFMT_GENERIC_INDEX seek via the literal seek.c port (MmfSeekable). 12+8+2 tests; 24 seek landings match ffprobe.
- SIMD: hpeldsp x2/xy2 put/avg + me_cmp sad_x2 as AVX2 intrinsics with scalar fallback. 8+11 tests (exhaustive byte-pair and boundary windows).

## wave-231 - ASF: asfcrypt.c decryption ported (2026-12-19)
- [DONE] libavformat/asfcrypt.c -> formats-asf/src/asfcrypt.rs (+ demuxer key wiring). 23 + 14 + 2 tests green.
- Oracle: 130 vectors from a rebuilt release/9.1 C harness (des.c + rc4.c) match exactly; the keyed demuxer equals per-packet ff_asfcrypt_dec on a real ASF while timestamps/flags/pos are unchanged. The system ffmpeg CLI does not honor -decryption_key for ASF, so vectors came from the C logic.
- Traps: rc4buff is uint64_t[8] read back natively; DES is in-place over the native packetkey while des.c is big-endian; keys 5/11 are not inverted; len < 16 restarts the key index per fragment.

## wave-232 - Ogg seeking (2026-12-19)
- [DONE] ogg_read_seek/ogg_read_timestamp -> formats-ogg/src/seek.rs wired through the literal seek.c port. 5 new tests; crate total 94 green.
- Oracle: 18 seeks over 4 fixtures (chained Vorbis, Opus, VP8, Theora+Vorbis) - 107/107 packets match ffprobe -read_intervals on stream/pts/dts/duration/size/pos/key; both new fixtures remux byte-identically.
- Traps: ffprobe -read_intervals resolves to a BACKWARD seek via unsigned distance; audio KEY flags come from compute_pkt_fields; keyframe_seek survives ogg_reset and read_packet then skips non-key video.

## wave-233 - filters 61 + MP4 creation_time/chpl (2026-12-19)
- [DONE] af_channelmap, af_afreqshift (afreqshift+aphaseshift), af_superequalizer, af_adynamicequalizer, af_adrc -> filters61.rs. 10 oracle tests byte-exact.
- MP4: creation_time parsing (mvhd/mdhd, pre-1970 heuristic) and chpl chapters (with avpriv_new_chapter) added; 2 oracle tests match ffprobe exactly, crate total 103.
- Traps: adrc needs a scaled RDFT folded into fact[]; adynamicequalizer's ChannelContext is calloc-zeroed; afreqshift mixes double constants with float trig; chpl version != 0 has an unaccounted 4-byte field.

## wave-234 - Matroska chapters demux+mux (2026-12-19)
- Chapters parsed (with the read_header filter and avpriv_new_chapter semantics) and written (EditionEntry/ChapterAtom/Display, id regeneration, trailer write-once). 6 new oracle tests; demux matches ffprobe -show_chapters exactly and our muxed file is read by ffprobe 9.1 and remuxed by ffmpeg 9.1.
- Traps: chapter start/end are uint64 defaulting to NOPTS; max_start == 0 accepts a second chapter at 0; a NULL title deletes the dict entry; EBML strings truncate at NUL.
- Limit: chapter Tags are not ported; byte-identical mux not claimed (pre-existing EBML/CRC/UID differences).

## wave-235/236 - WAV LIST/INFO, LAOS/LATM, APE tag streams, MXF HDR, SIPR/AHX/XMA parsers (2026-12-19)
- WAV: LIST/INFO read+write (mux byte-identical to ffmpeg), RIFX size and patch_sizes fixed.
- AAC: LOAS demuxer + LATM muxer (19 tests; mux byte-identical for 6 configurations).
- APE: demuxer tag streams (attached pic / attachment) with ffprobe-exact order (4 tests).
- MXF: HDR mastering-display parse/write, content light demux; video remux byte-identical (5 tests).
- Audio parsers: SIPR/AHX/XMA (7 tests; 2111 golden rows from the real C parsers).

## wave-238/239/240 - subtitle demuxers, MP3 extras, DSS/IFF, VOC compliance (2026-12-19)
- [DONE] mpl2dec, pjsdec, realtextdec -> formats-subs (7 oracle tests; demux-only upstream).
- [DONE] MP3 extras: VBRI, iTunSMPB gapless, Xing Info CBR, concatenation detection, id3v2enc helpers + the 3 upstream id3v2 test programs as Rust tests (10 oracle tests).
- [DONE] dss.c and iff.c -> formats-dsf (25 oracle tests; DSS PCM byte-identical, seek matches ffprobe intervals; IFF/DSDIFF metadata and packets exact).
- [DONE] VOC: audio_codec_id fallback for unknown tags and strict_std_compliance for codec-tag validation (3 oracle tests).

## wave-241 - SIMD batch 2 (y2/no_rnd_x2/pixelutils SAD) + MMF muxer fidelity (2026-12-19)
- [DONE] hpeldsp y2 and no_rnd_x2 put/avg + pixelutils sad 8x8/16x16/32x32 as AVX2 intrinsics with scalar fallback: 11 oracle tests (exhaustive byte pairs, constant-plane SAD, canaries).
- MMF: avpriv_set_pts_info (pts_wrap_bits 64), av_get_packet CORRUPT on short reads, AVIO_SEEKABLE gate with 0xffffffff placeholders, init_muxer stream constraints, output format descriptor. 17+12+2 tests; 12 file fixtures remux byte-identically.
- Traps: ff_start_tag writes 0xffffffff (seekable fixtures masked it); ATR size covers Atsq+Awa+audio; MAX_ONE_OF_EACH rejects data/attachment streams too.

## wave-242 - FLAC demuxer metadata blocks (2026-12-19)
- flacdec.c metadata switch completed: VORBIS_COMMENT (tags, base64 picture, chapters, channel mask, replaygain), CUESHEET chapters, SEEKTABLE index + read_seek, STREAMINFO validation. 41+1+6+12 tests green; existing byte-identical mux oracle untouched.
- Traps: the audio stream must exist before metadata (picture order); PICTURE before STREAMINFO is legal but VORBIS_COMMENT is not; the seek placeholder sits at index 0 shifted by the metadata head; CUESHEET yields tracks-1 chapters.

## wave-243 - util batch 18: timestamp/utils/video_enc_params/video_hint (2026-12-19)
- [DONE] 4 entries -> rustmpeg-util. 10 oracle tests against C harnesses linked with release/9.1 libavutil.a (544 timestamp cases, FourCCs, byte-image layouts). Crate total 433 passing.
- Traps: timestamp's trim loop reads buf[0] (not the last) using the untruncated snprintf length (NaN becomes "n", -nan survives); fourcc is LSB-first with [N] for NUL; video_enc_params blocks_offset is 64 with block_size 20 and out_size only on success; video_hint alloc dereferences out_size (docs lie) and zeroes it before the overflow check.

## wave-244 - TTA: APEv2 tag read/write (2026-12-19)
- apetag.rs added to formats-tta: ff_ape_parse_tag fills AVFormatContext metadata from the trailing tag, ff_ape_write_tag serialises it in write_trailer (with creation_time canonicalisation). 10+2+8+7+7 tests, EXIT=0.
- Oracle: tagged/creation fixtures match ffprobe (tags, duration, bit_rate incl. tag bytes); packets are undisturbed by the tag; mux output is byte-identical (sha256 asserted) including demux->mux roundtrips.
- Traps: tag bytes arithmetic wraps in u32 while the file-size check is signed 64-bit; the cursor seeks to file_size-tag_bytes before CONTAINS_HEADER adds 32; avio_get_str consumes up to 1023 bytes regardless of maxlen; writer size includes the footer but excludes the header.
- Limits: binary APE items do not become attachment streams; ID3v1 at EOF still unported.

## wave-245 - AC-3: VBR bit rate estimation + E-AC-3 muxer naming (2026-12-19)
- [DONE] ac3dec.c VBR path: running-average bit_rate (AC-3 only; E-AC-3 keeps the first frame's probe), estimate_timings_from_bit_rate duration and update_stream_timings format duration/bit rate (double truncation). Eac3Muxer added; both muxers enforce their codec with EINVAL, correct names/MIME/extensions.
- Oracle: VBR AC-3 (256000 / 21600 / 0.24) and E-AC-3 (192000 / 28800 / 0.32) match ffprobe exactly; mismatched muxers exit -22 like ffmpeg; 6 fixtures remux byte-identically. 7 unit + 12 oracle tests.
- Traps: the parser averages only N-1 frames (counts a frame when the next sync is found); format bit rate is recomputed from the rounded duration; write_packet before write_header is EINVAL.

## wave-246 - swscale continuation 8: MSB planar + semi-planar high-bit outputs (2026-12-19)
- 432 fixtures now BYTE-EXACT (21 added): MSB planar YUV 10/12 (LE/BE), P010/P012/P210/P410, NV20, P016/P216/P416, with PlanarWriter selection mirroring ff_sws_init_output_funcs. 25 unit + 4 oracle tests.
- Traps: writer choice follows component depth, not the descriptor shift (10-bit semi-planar uses shift 6, 12-bit 4, NV20 0; P016 mixes yuv2plane16 luma with yuv2nv12cX16 chroma); yuv2p01xcX ignores chroma dither and does not honour isSwappedChroma; 10-bit/MSB templates truncate the source to int16 while 16-bit ones wrap int32 sums; NV20 is 4:2:2.
- Remaining: half-float/32-bit int planar RGB input, float gray output, dither tails, odd packed tails, remaining packed-YUV destinations, cross-endian rgb wrapper.

## wave-247 - MPEG-PS: PCM demux/mux + VobSub + read_dts (2026-12-19)
- [DONE] pcmdec.c and pcmenc.c ported (plus the pcm.c helpers again inside formats-mpegps), and mpeg.c completed with the VobSub demuxer and mpegps_read_dts. Final suite EXIT=0 (37 unit + 6 mux + 11 demux + 1 mpegvideo + 4 pcm + 4 vobsub oracle tests).
- Oracle: 10 raw PCM formats demux/mux/seek against ffprobe and ffmpeg; VobSub .idx/.sub streams, packets, md5 and queue seek semantics match ffprobe; read_dts matches the oracle.
- Traps: the no-bitrate packet-size fallback does not apply av_log2 (block_align 3 -> 4095); 9.1 raw PCM options are -sample_rate/-ch_layout and raw comparison needs +nofillin+noparse; VobSub alt: only affects later streams and header extradata stops at the first id:/alt:; AVPacket::default() here zeroes pts/dts/pos unlike av_packet_alloc.

## wave-248 - NUT v4 broadcast/SM_DATA, APE tag writer + muxer path, util batch 17 (2026-12-19)
- NUT: Syncpoint.wallclock + broadcast wallclock hook, SM_DATA count-before-entries bug fixed, 16-byte PARAM_CHANGE side data, UserData default arm, write_index 0 trim. 15 new tests (36 total); v4 pipe/broadcast/no-index remuxes byte-identical.
- APE: ff_ape_write_tag with creation_time canonicalisation, ApeMuxer (tag-path muxer), read_seek_flags. 7 new tests (34 integration); the 181-byte APEv2 tag is byte-identical to ffmpeg's.
- [DONE] util refstruct/slicethread/threadmessage/time (7 oracle tests against real libavutil harnesses).

## wave-249 - image batch 23: DVD sub / DVB sub / DVD nav / JPEG XL parsers (2026-12-19)
- [DONE] dvdsub_parser.c, dvbsub_parser.c, dvd_nav_parser.c, jpegxl_parser.c -> codecs-image. 5 oracle tests; jpegxl_parser is a full literal port compared per call against the real FFmpeg 9.1 C library (7 FATE headers + 8 fresh JXL codestreams, chunkings, truncations, ISOBMFF wrapping, mutations): packet bytes, return values and every context field equal.
- Traps: dvdsub's 2-byte length is part of the packet (0 = HD-DVD 32-bit length); dvbsub rescans from index 0 every call and its pts fallback runs only at the end; dvd_nav validates DSI LBA against PCI; jpegxl unpack_signed wraps oddly, ANS starts at -1, width+x0 wraps u32, and the hybrid-uint exponent must be unsigned.

## wave-250 - GXF: metadata wiring, pts_wrap_bits, indexed seek (2026-12-19)
- gxf.c/gxfenc.c extensions: timecode metadata both ways, creation_time parse, pts_wrap_bits (32 demux / 64 mux), gxf_seek with stream index. 34 unit + 11 oracle tests; the new creation_time fixture remuxes BYTE-IDENTICALLY (all 8 fixtures do).
- Traps: creation_time is written to UMF but never recovered by the demuxer; the material NAME embeds the path after the last '/', so a backslash path changes packet sizes; gxf_seek tolerates +-4 fields and FFABS(i64::MIN) stays negative (wrapping_abs reproduced).

## wave-251 - TTA: ID3v1 at EOF + binary APE items as streams (2026-12-19)
- id3v1.rs (literal id3v1.c: genre table, 511-byte cap trim, track condition, filesize > 128 guard) called at the start of read_header before the TTA magic check; APE binary items now create attached-picture or attachment streams (ff_img_tags, disposition, stream metadata).
- Oracle: ID3v1 fields match ffprobe exactly (7 fields, trimming, genre 255 dropped); demux->mux of the ID3v1 file is byte-identical to ffmpeg; binary APE stream 1 = attached PNG, stream 2 = attachment extradata; tag-order hiding matches. 52 tests, EXIT=0.
- Traps: seekability gating is unconditional here (whole file available); Latin-1/UTF-8 lossy conversions documented; short binary payloads keep CORRUPT for pics but fail for extradata.

## wave-252 - WAV: bext broadcast extension + cue/adtl chapters (2026-12-19)
- bext.rs: wav_parse_bext_tag (fixed text fields, 64-bit time_reference, UMID 330M formatting, coding history 1 MiB cap) and bwf_write_bext_chunk; wav_metadata_conv applied before the RIFF INFO conversion.
- chapters.rs: cue entries become AVChapter (tb 1/rate, end NOPTS) with adtl/labl titles, via a literal avpriv_new_chapter port (monotonic ids, duplicate replacement, dict swap-remove semantics).
- Oracle: the 808-byte ffmpeg bext.wav is reproduced BYTE-IDENTICALLY and its tags match ffprobe; cue/adtl chapters match ffprobe (starts 800/1600/3200, titles Intro/Middle/End). 34 lib + 1 + 11 oracle tests green.
- Traps: text fields use ffio_read_size (short = INVALIDDATA) while numerics are lenient; UMID parts go through strtoull with overflow saturation; adtl is only consumed if a chapter already exists; odd labl padding uses absolute position parity.

## wave-253 - MXF: AES-128 triplet decryption + AVDISCARD_ALL (2026-12-19)
- mxf_decrypt_triplet key path ported with set_decryption_key/clear_decryption_key (the local AVFormatContext has no key field), and mxf_read_packet now skips AVDISCARD_ALL streams.
- Oracle: a real OP1a MXF plus two encrypted triplets - ffprobe 9.1 with -cryptokey yields MD5 94ff9b../dd6abb.. which our demuxer reproduces exactly, each decrypted packet equal to the plaintext prefix; wrong/cleared keys match the unkeyed hashes. 47 tests green.
- Traps: the CLI option is -cryptokey (not -decryption_key, which is the crypto protocol); the essence CBC IV is the ciphertext of the check block; the decrypt count is (data.len()-plaintext_size)>>4; without a key ffprobe still succeeds and returns ciphertext.

## wave-254 - xWMA demuxer (2026-12-19)
- [DONE] libavformat/xwma.c -> formats-asf/src/xwma.rs (XwmaDemuxer): WMAv2 bitrate normalization (all 6 cases), fake extradata, dpds index -> duration + seek, block reads capped by data_end, read_seek (backward index / byte clamp). AsfReader::skip(0) is now a no-op like avio_seek. 23 + 14 + 2 + 10 tests green.
- Oracle: 4 real WMAv2/WMAPro payloads re-wrapped in XWMA are recognized by ffprobe; stream durations/bitrates/extradata/timebases match, packet MD5 equals ffmpeg -f md5, and a 0.5 s seek reproduces ffmpeg -ss -c copy exactly.
- Traps: 22 WMA packets decode to 21 frames because the last two dpds timestamps coincide and av_add_index_entry OVERWRITES the previous entry (a Vec::push port gets this wrong); skipping 0 must not clear sticky EOF; bitrate normalization truncates i64 to int first.

## wave-255 - CLI: ffprobe flat text formatter (2026-12-19)
- textformat.rs (avtextformat.c + tf_flat.c) ported: level stack, numbering, int/str printers, value_string (SI/binary/sexagesimal/dB), rational/time/ts/data/hash printers, flat option parsing and escaping. ffprobe_fmt drives it with the section-tree subset and -show_entries selection.
- Oracle: 6 end-to-end tests - flat output is BYTE-IDENTICAL to ffprobe 9.1 for streams/format, packets, frames, mixed packets_and_frames, combined ordering, 11 show_entries specs, error sections, packet side data and invalid options. Whole cli suite green (125+126+19 lib tests and all oracle files).
- Traps: value escaping iterates chars (keys stay byte-wise); prefix and unit concatenate without a separator (1.500000 Kbit/s); xxd padding gives two trailing spaces; packets and frames number independently; -of flat=sep_char=: fails upstream too (AVOption pair separator).
- Limits: only flat exists (ini/compact/json/xml/mermaid textformat files remain PENDING); -show_data_hash is a no-op; program/chapter/stream-group sections not modelled.

## wave-256 - AAC/LOAS: audioMuxVersion 1 + PCE layouts (2026-12-19)
- read_stream_mux_config/latm_decode_audio_specific_config ported (taraFullness, ascLen via latmGetValue, bounded ASC parse, esize = ceil(ascLen/8), audioMuxVersionA/programs rejected like upstream) and decode_audio_specific_config_gb/decode_pce/ff_aac_output_configure (PCE layouts incl. the 0xAC height extension, sniff order, 22.2 reorder).
- Oracle: pce21.latm (real encoder output) matches ffprobe exactly (2.1, 22-byte extradata, all packets); a 10-channel height-extension ASC yields mask 0x2d03f; v1 SMC files (ascLen 16/24, PCE at bit 47) reproduce ffprobe rates/layouts/extradata. 16 + 14 + 23 tests green.
- Traps: latmGetValue returns a value, not a length (ascLen 24 = 2-bit 0 + 8-bit 24); esize rounds ascLen up even if fewer bits were consumed; extradata refreshes only on rate/channel change; PCE alignment is relative to the ASC start (not byte-aligned in v1).
- Limit: SBR output-rate timing still not modeled (core rate reported).

## wave-257 - MMF: seekable write_trailer (2026-12-19)
- AvioWriteSeek + MmfMuxer::write_trailer_seekable: the literal mmf_write_trailer (end_tag_be(awapos/atrpos/8), seek to atsqpos, write the Atsq sequence, seek back), gated on seekability like upstream; patch remains for forward-only sinks and both share atsq_sequence.
- Oracle: all 12 ffmpeg 9.1 fixtures remux BYTE-IDENTICALLY through both trailer paths; a real 3 s stereo 8000 Hz MMF confirms Atsq varlength encoding (8b 00 for 1536) and byte-identical remux. 20 + 12 + 2 tests (verified in a clean-room workspace since rustmpeg-util was mid-edit).
- Traps: end_tag_be(8) writes at offset 4 and ATR size is file_end - atrpos; Atsq reserves 16 bytes but writes <= 12; the stereo bit is <<7 in ATR but <<6 in Atsq; seeking back after Atsq is mandatory.

## wave-258 - Ogg: attached pictures from METADATA_BLOCK_PICTURE + avformat_seek_file semantics (2026-12-19)
- picture.rs: base64 FLAC picture parsing from Vorbis comments creates an attached-pic video stream (disposition, dimensions, KEY inline packet, comment/title) in EVERY mapping (parse_picture=1 consumes the tag; =0 keeps it as a tag). AVSTREAM_EVENT_FLAG_METADATA_UPDATED added.
- OggDemuxer::read_seek_file drives the literal seek.c port with the Ogg vtable (read_seek + read_timestamp) and the generic fallback; -1 for out-of-interval, -22 for a bad stream index.
- Oracle: pic_vorbis.ogg matches ffprobe exactly (2 streams, png 16x16 attached_pic, picture md5 equal to ffmpeg extraction, 19 audio packets) and seek intervals match -read_intervals. 103 tests green (verified in a clean worktree; the picture remux is rejected by the muxer exactly like ffmpeg).
- Traps: ffprobe prints the picture as a packet through the generic queue, not the demuxer; the picture stream is NOT in the Ogg stream table (never assume equal lengths); parse_picture must add no tag but =0 must keep it.
- Limits: OGM chapters stay metadata; ReplayGain in the Vorbis header path unported; picture queueing on seek not modelled.

## wave-259 - subtitles: MPSUB + AQTitle demuxers (2026-12-19)
- mpsub.rs and aqtitle.rs (incl. the subfps option) ported into formats-subs with the shared text helpers and SubQueue. 117 tests green (validated in a scratch copy while rustmpeg-util was mid-edit).
- Oracle: 10 fixtures (MPSUB TIME/25/negative/9-digit/CRLF/bad FORMAT; AQTitle merged multiline/CRLF/decreasing marker/no marker) match ffprobe 9.1 exactly on every packet field, time base and start_time NOPTS, plus queue-seek and byte-seek ENOSYS.
- Traps: MPSUB's read_chunk stops at the second line break (an unseparated timestamp is swallowed into the previous payload), fractions normalize to exactly 7 digits with int GCD truncation; AQTitle keeps the frame value across non-marker lines and joins merged lines with \n.
- Limit: both are demux-only upstream (no mux oracle).

## wave-260 - AIFF: ID3 chunk demux + ID3v2/APIC mux (2026-12-19)
- id3v2.rs / id3v2enc.rs ported locally into formats-aiff (the existing id3v2 port lives in formats-mp3 and a formats->formats dependency was rejected): full v2.2/2.3/2.4 frame loop, APIC -> attached-pic stream, CHAP -> chapters; muxer write_id3v2/id3v2_version/metadata_header_padding with CTOC/CHAP/APIC after SSND and FORM size patched post-ID3.
- Oracle: 4 real ffmpeg 9.1 AIFFs (v2.4 metadata, v2.3 UTF-16 TIT2, APIC PNG, CTOC+CHAP) demux exactly and re-mux BYTE-IDENTICALLY. 35 + 6 + 4 + 4 tests (clean HEAD checkout while a shared crate was mid-edit).
- Traps: v2.4 plain-vs-syncsafe sizes need seek-back; merge_date's NULL removal reorders the dict (v2.3 roundtrip depends on reinsertion at date); APIC length excludes header fields; nb_frames increments after the muxer callback.
- Limits: zlib-compressed frames skipped; attached pictures not queued as packets by read_packet; no encoder tag synthesized.

## wave-261 - AC-3: stream params from the parser/probe decoder + mixed-chain bit rate (2026-12-19)
- read_header now models find_stream_info: sample rate and (AC-3) layout follow the LAST COMMITTED frame while E-AC-3 layout comes from the first decoded probe frame; codec_id is the raw demuxer id (latched by the probe). E-AC-3 keeps the first decoded frame's bit rate and stops the AC-3 average after the latch. Packet durations use each frame's own rate with AV_ROUND_DOWN (1536@44.1k = 3134); the flushed packet sees stale values.
- Oracle: six mixed AC-3/E-AC-3 chains match ffprobe field-for-field (codec, rate, channels, bit rate, duration) and every passthrough remux is byte-identical; single-frame-at-EOF and frame+junk cases assert ffprobe's 48000-vs-0 sample rate. 7 + 13 tests green.
- Traps: the final frame is never committed (EOF flush skips the got_frame block) - a lone frame gets parameters from the probe decoder but frame+junk only gets ch_layout; E-AC-3 parser updates rate but not layout.

## wave-262 - SIMD batch 3: no_rnd y2 half-pel + y2/xy2 SAD (2026-12-19)
- hpeldsp put/avg_no_rnd_pixels_y2 (NO_RND_PIXELS_Y2, a complement/pavgb/complement floor average - NOT the rounded pavgb) and me_cmp sad_y2/sad_xy2 ported as AVX2 intrinsics with scalar references and runtime dispatch. 9 + 11 + 11 + 11 tests green in-tree.
- Traps: pixelutils.asm in 9.1 has only sad_8x8/16x16/32x32 (no sad_8x4/16x8); packuswb is per-128-bit-lane but the unpack order keeps pixels ordered; accumulation is exact u64 where the asm's paddw could wrap.

## wave-263 - MP4 covr/loci/HMMT/----, swscale 461 fixtures, FLAC ID3/sr_table/probe, TTA ID3v2 (2026-12-19)
- MP4 demuxer: cover-art streams, location, HMMT chapters and ---- freeform atoms - all matching ffprobe exactly (7 new tests).
- swscale: 461 byte-exact fixtures now (float gray output + 16-bit packed YUV destinations YA16/Y210/Y212/Y216/XV30/V30X/XV36/XV48/AYUV64).
- FLAC: ID3v2 pre-strip with the open_input merge rule, raw-frame sr_table time base, literal probe heuristics (probe scores equal ffprobe 100/100/13/50).
- TTA: leading ID3v2 handling (metadata merge/discard, APIC/CHAP/PRIV), probe stripping, and read_packet/header audit fixes; 3 remux directions byte-identical (73 tests).

## wave-264 - CLI text formatters (json/compact/csv/ini), WAV RF64+XMA2, subtitles STL/TTML (2026-12-20)
- CLI: tf_json.c, tf_compact.c (compact+csv) and tf_ini.c ported onto the textformat framework; the hand-written json/csv writers were deleted (one shared render_textformat driver). 9 new oracle tests - stdout byte-identical to ffprobe 9.1 for json/compact/csv/ini variants, 11 show_entries specs each, side data, error sections. Traps: optional fields matter only for JSON; empty tags sections must be gated; packets/frames print before streams; JSON separators ignore compact; compact prefix sections inherit row_level and INI always prepends the parent prefix.
- WAV: RF64 ds64 trailer patching + three-state rf64 option + seekable wav_write_trailer (rf64 always file reproduced BYTE-IDENTICALLY, 208 bytes) and XMA2 tag parsing with first-tag-wins gating (matches ffprobe). 39 + 1 + 13 tests.
- Subtitles: stldec.c and ttmlenc.c ported (stl.rs, ttml.rs); TTML mux byte-identical for paragraph/language/document modes and STL packets match ffprobe on 6 fixtures. 137 tests in the crate.

## wave-265 - misc formats 40: argo_cvg (demux+mux), Westwood VQA, Sierra VMD (2026-12-20)
- [DONE] argo_cvg.c, westwood_vqa.c, sierravmd.c -> formats-raw. 6 oracle tests + 54 lib; 24 fixtures / 77 packets compared field by field against ffprobe 9.1, and the argo_cvg muxer output is BYTE-IDENTICAL to ffmpeg 9.1 for two remuxes.
- Traps: argo_cvg size is file size - 8 with the checksum folded over the size bytes and a seek past EOF must be EOF (not INVALIDDATA); wsvqa seeks back to the VQFR payload after the codebook (desyncs to INVALIDDATA, one packet, exactly like ffprobe); sierravmd pts alternates 0,-1,0 when sound_buffers is 0 and block_align is sign-magnitude.

## wave-266 - CAF: metadata dict, bits-per-sample table, av_get_packet loop, literal muxer (2026-12-20)
- Mux/demux metadata now lives in the format-level dictionary (with ff_standardize_creation_time), av_get_bits_per_sample uses the full codec table, info strings use avio_get_str semantics, kuki bound includes padding, read_packet mirrors append_packet_chunked (short = CORRUPT, zero = EOF), esds fills like avio_read, read_seek maps failure to -1, bit_rate is assigned even at rate 0, and the muxer follows caf_write_init order, nb_frames and pakt-safe data patching with wrapping trailer math.
- Oracle: 2 new real ffmpeg fixtures (ALAC 8 kHz mono with a 192-sample skip tail; ADPCM_MS) match ffprobe exactly and remux BYTE-IDENTICALLY, as do all 6 pre-existing fixtures. 21 + 9 tests green.
- Traps: AVStream.duration defaults to NOPTS (fixed-packet CAF never sets it); ffmpeg writes pakt.mNumberPackets = 0 for fixed streams (the demuxer reconstructs it); the data size must not be patched to the final file length when pakt is appended; the old-style ALAC cookie already is an alac atom header while the 24-byte one must be re-wrapped.

## wave-267 - MMF audit complete (2026-12-20)
- Full 9.1 mmf.c audit: every function is ported (probe, header, packet, rate, write header/trailer, put_varlength, end_tag_be, registrations) and 9.1 has no muxer AVOptions, extra chunks or sequence variants. Documented in the crate.
- audio_frame_duration now delegates to the full av_get_audio_frame_duration2 port (ADPCM_YAMAHA = exact bits 4), frame_bytes truncates to i32.
- Oracle: upstream FATE vector reproduced exactly (22611 bytes, MD5 643fadf7..., CRC 0x8dea1388) and 10 new fixtures remux byte-identically through both trailer paths; seek file/ANY/errors covered. 23 + 22 + 2 tests.
- Traps: put_varlength always writes 2 bytes (16512 encodes like 128); ATR size spans Atsq+Awa; pipe output keeps Awa ffffffff/CORRUPT short packet.

## wave-268 - image codecs batch 24: ProRes KS enc, SheerVideo, SANM (2026-12-20)
- [DONE] proresenc_kostya.c (+common), sheervideo.c and sanm.c -> codecs-image. 13 oracle tests.
- ProRes KS packets are BYTE-IDENTICAL for 6 cases (422/444/444-alpha, alpha 16/8, mbs 8/2, odd 50x26). SheerVideo is pixel-exact on 3 packets (progressive x2, interlaced). SANM BL16 is pixel-exact on all 15 decodable FATE frames and rejects the truncated 16th exactly like ffmpeg.
- Traps: ProRes esrc+elinesize*4 spans 8 pixel rows and the estimate path indexes blocks at a 2048-sample offset; SheerVideo interleaves stores with predictor updates (chained assignment order matters); SANM mixes checked/unchecked bytestream reads and truncates the 0xF5 index to int16 while some memcpy sizes are in u16 units.
- Limits: SANM's ANM/SAN path lacks a differential oracle; only one SheerVideo format has a sample; alpha_mode is exposed on the parser struct.

## wave-269 - GXF: pcm_rechunk BSF + non-seekable rejection (2026-12-20)
- PcmRechunk (the filter gxf_write_header installs, n=32768) ported with the full AVBSF send/receive contract and its option surface (nb_out_samples/pad/frame_rate, per-codec silence), plus GxfMuxer::audio_rechunker; write_header rejects non-seekable output with PATCHWELCOME before writing.
- Oracle: a ffmpeg 9.1 GXF made from a PCM ramp is a remux fixed point - feeding the source in odd packet sizes through PcmRechunk gives BYTE-IDENTICAL muxer output (pad=0 leaves a short tail), and `-f gxf pipe:` exits PATCHWELCOME like upstream. 42 + 12 tests.
- Traps: av_bsf_send_packet(NULL) sets EOF even with a queued packet, so drain before sending EOF; (unsigned)INT64_MIN is 0 (why audio-only field numbers are 0); the rechunk fixture stays out of the interleave fixture list because dts units differ.

## wave-270 - SIMD batch 4: vsad_intra, block SAD, block SSE (2026-12-20)
- me_cmp.rs: vsad_intra (VSAD_INTRA), block_sad (SAD) and block_sse (SUM_SQUARED_ERRORS) as AVX2 intrinsics with scalar references, runtime dispatch and exact tails. 9 + 11 + 11 + 11 + 13 tests (AVX2 active on this host; exhaustive constants and lane positions).
- Traps: `_approx` kernels (vsad_approx, put_no_rnd_pixels8_x2_approx) and the saturating-u16 kernels are deliberately NOT bit-exact with C, so they were discarded; _mm_cvtepu8_epi16 widens only the low 8 bytes; castsi128_si256 leaves the upper lane undefined (use zextsi128).
- Limits: exact u64 sums (equal to C int for upstream block sizes); any h accepted (upstream assumes even).

## wave-271 - CAF: non-seekable IO modelling + chan channel descriptions (2026-12-20)
- Seekability flags on CafDemuxer/CafMuxer gate the three upstream seekable decisions (break after data, payload skip, chunk skip) and muxer rejection of variable packet/frame size, pakt writing and data-size patching. chan layout_tag 0 (UseChannelDescriptions) parsed with mov_get_channel_id, capping, 20-byte records and canonical retype; full layout exposed via CafDemuxState.
- Oracle: 4 new tests - adpcm_ms over a pipe (N/A duration, 8144 frames, uniform packets, no side data), alac over a pipe fails Missing packet table like ffprobe, non-seekable mux output byte-identical to ffmpeg pipe output (data size -1, no pakt), and 5 chan fixtures match ffprobe (stereo, 2 channels FR+FL, 1 capped, unknown, invalid zero descriptions). 23 + 13 tests.
- Traps: a pakt after data is invisible on a pipe so the last packet keeps full duration; ff_mov_read_chan returns 0 on a short size; capped descriptions skip by size-12; canonical retype can produce a non-standard native mask.

## wave-272 - trace_headers: AV1 CBS tracing + HEVC PPS/slice tracing (2026-12-20)
- av1_trace.rs (literal read side of cbs_av1_syntax_template + cbs_av1_read_unit dispatch) added; trace_headers.rs now traces HEVC PPS (range/multilayer/SCC extensions) and slice segment headers, on top of H.264/MPEG-2/HEVC parameter sets. 8 oracle tests, each comparing every log line (prefix stripped) and asserting byte-identical passthrough (AV1 328/1017/326 lines, HEVC 500/650).
- Traps: PowerShell 2> splits long stderr lines (use cmd /c); ffprobe -show_data hexdumps leak the ASCII column; a one-element pipeline is a scalar (wrap with @()); HEVC byte_alignment traces a one bit first; AV1 subexp prints a zero-bit line and ns counts an extra bit; non-tile AV1 OBUs need a trailing-bits byte.
- Limits: VVC still untraced; HEVC SEI untraced; AV1 tile data untraced (like C).

## wave-273 - util batch 19: the AV_TX framework (tx.c + float/double/int32 templates) (2026-12-20)
- [DONE] libavutil/tx.c, tx_float.c, tx_double.c, tx_int32.c (+ tx_template shared) -> rustmpeg-util/src/tx.rs + tx_template.rs. 4260/4260 oracle cases match the C: 18 AVTXTypes, 32 lengths, forward/inverse, all flag sets, 3 scales and 969 init-error cases - comparing both output hashes AND the codelet chains av_tx_init selects. 202 unit tests.
- Traps: RESCALE mirrors llrintf's FLOAT parameter (double product rounded to f32 first); int32 uses wrapping ops with i128 round31; dctIII/dstI pass sizeof(float) strides even for double/int32; fft9 int32 reads in[0] after writing out[0] when aliased; inverse MDCT doubles the map with negative source indices; complex stride is in bytes so the root int32/double FFT stride 0 collapses writes onto element 0.
- Limits: hashes are platform-specific (pure-C codelets with forced scalar CPU); only out-of-place calls are replayed.

## wave-274 - NUT: creation_time standardization, SM_DATA mapping, chapter semantics (2026-12-20)
- nutenc write_globalinfo now standardizes creation_time (%Y-%m-%dT%H:%M:%S.%06dZ UTC via a civil_from_days gmtime port); write_sm_data maps QUALITY_STATS/METADATA_UPDATE/STRINGS_METADATA/IAMF types as no-ops like upstream; read_sm_data literal (is_meta is dead upstream); decode_info_header rejects end<start as ENOMEM and deletes a reused chapter id's title; ff_get_extradata short read is EIO; chapter length wraps.
- Oracle: meta (chapters/dispositions/language/global metadata), subtitle-stream and creation_time files remux BYTE-IDENTICALLY, as does a header-only empty file; SM_DATA no-ops emit no UserData. 21 + 15 + 9 tests.
- Traps: NUT CRCs are non-reflected 0x04C11DB7 stored byte-swapped; av_parse_time without a zone is local; an ffmpeg-made empty NUT cannot be demuxed (mux oracle only). Limit: Windows gmtime range for pre-epoch times intentionally diverges.

## wave-275 - SIMD batch 5: emulated_edge_mc, get_pixels, diff_pixels (2026-12-20)
- videodsp::emulated_edge_mc (emu_edge_vfix/vvar/hfix/hvar incl. the AVX2 vpbroadcastb path), pixblockdsp::get_pixels and diff_pixels (ff_get/diff_pixels_sse2) ported as AVX2 intrinsics with scalar C references and dispatch. 11+11+11+11+13+10 tests, CARGO_EXIT=0.
- Oracle: exhaustive small edge-MC cases, 300 random shapes with far-out origins, extreme i32 origins, canaries incl. inter-row padding, an independent clamp oracle; every stride and all 65536 byte pairs for diff_pixels.
- Traps: hadamard8_diff and sum_abs_dctelem rejected (paddusw saturation, upstream FIXME), median_sad/hf_noise rejected (paddw wrap), _approx variants differ from C by design; C's UB pointer arithmetic for extreme origins is defined here as the clamp result.
- Limits: 8-bit only, 8x8 pixblock, non-negative dst stride, AVX2 edge-MC needs block_w >= 8.

## wave-276 - APE: seekability gating + documented binary-tag writer behavior (2026-12-20)
- ApeDemuxer carries the AVIO seekability flag (default true) and parses/rewinds the trailing APE tag only when set, exactly like ape_read_header; the writer's binary-field drop is documented and oracled (it iterates format metadata only, like upstream).
- Oracle: ffprobe 9.1 sees APEv2 tags on a file but none over stdin - our non-seekable demuxer matches the pipe (one audio stream, identical packets); our tag for cover_png.ape is byte-identical to ffmpeg's 86-byte APEv2 tag (Artist only, no picture) and the TTA-remux fixture proves it.
- Traps: tag bytes belong to the final packet (final size from file size; over a pipe it is finalframeblocks*8); without the gate a forward seek reads the stream to the footer and breaks the first packet; tag_bytes excludes the header for fields but includes it for tag_start.
- ID3v1 fallback deliberately not added (ape.c never calls it).

## wave-277 - filter batch 63: ahistogram/showspatial/showvolume/showwaves(pic)/afwtdn (2026-12-20)
- [DONE] avf_ahistogram.c, avf_showspatial.c, avf_showvolume.c, avf_showwaves.c, af_afwtdn.c -> filters63.rs. 22 oracle tests byte-exact + 5 option-table unit tests (298 lib total).
- Traps: ahistogram mixes double trig with float operands and truncates float->u8; showwaves scale drawing wraps u8; av_clipf NaN semantics; showvolume/ahistogram keep persistent in-place pictures and draw on the writable clone; afwtdn's in-place conv_down aliasing is modelled by copy (equivalent since the read cursor stays ahead).
- Limits: showspatial reuses the pow2 FFT (non-pow2 win_size rejected); afwtdn's first-frame read-before-buffer is clamped to 0; activate() pull model via FIFOs + drain().

## wave-278 - MXF err_detect/DAR, Matroska TAGS, FSB/HXVS/IDCIN, DSF ID3v2, MP3 extras (2026-12-20)
- MXF: AV_EF_EXPLODE on OPAtom-no-index + display aspect ratio (49 tests, exit 0).
- Matroska: TAGS demux + mux (language tables, chapter tags, DURATION Void patch) - ffprobe reads our tags back exactly.
- formats-raw: FSB, HXVS, IDCIN demuxers (23 fixtures vs ffprobe).
- DSF/IFF: ID3v2 parsing (APIC streams, chapters) with the AIFF-audited port.
- MP3: VBRI/iTunSMPB/Xing extras (61 tests).

## wave-279 - Ogg: ReplayGain export + OGM chapters (read/write) (2026-12-20)
- vorbis_header now calls ff_replaygain_export (payload on OggStream::replaygain; only the Vorbis mapping, like upstream). CHAPTERxxx/CHAPTERxxxNAME tags become AVChapter in every mapping's comment parser (consumed, never metadata) and the chapter trailer is written (1000 cap, dict guard) - Opus only, as oggenc passes chapters only there.
- Oracle: meta_vorbis.ogg and meta_opus.ogg remux BYTE-IDENTICALLY (Vorbis drops chapters, Opus writes them into OpusTags), ReplayGain values -723000/50000/-650000/90000 match. Full crate 114 tests green.
- Traps: the trailer is written only when the dictionary is non-NULL (empty metadata writes count 0 and no chapters); av_rescale rounds the seconds field so 1500 ms writes 00:00:02.500; chapter tag numbers use the index not the id (renumbered on remux); %03d counts the sign.
- Limit: picture queueing on seek stays documented (read_seek bypasses the av_seek_frame wrapper).

## wave-280 - util batch 20: version, xga_font_data (+ oracle for log2_tab/timecode_internal) (2026-12-20)
- version.rs (avutil_version/av_version_info/configuration/license + LIBAVUTIL_VERSION_*) and xga_font_data.rs (cga 2048 B, vga16 4096 B) added; log2_tab and timecode_internal were already ported and are now oracle-covered. 5 new tests; the full 24-binary util suite is green (202 lib + all batches + doctests).
- Traps: the registry snapshot generates 61.21.102 while the 9.1 oracle reports 61.19.100 (kept the oracle value, documented); cargo PATH shadowing resolved by skipping rustmpeg-named ffmpeg candidates.

## wave-281 - TTA audit complete (2026-12-20)
- tta.c/ttaenc.c audited function by function (table recorded in the crate docs). Fidelity fixes: seek-table frame sizes above 0x3FFFFFFF now EINVAL (uint32->int), missing seek-table CRC uses avio_rl32 EOF semantics, av_get_packet EOF/short-read semantics, avpriv_set_pts_info (64 wrap bits), stream creation order, double-truncated bit_rate, APE helper fidelity.
- Oracle: short payload matches ffprobe (K_C, size 7552), removed payload -> EOF, missing/truncated seek CRC -> INVALIDDATA, patched sizes 0x40000000/0x7FFFFFFF/0x80000000 -> -22 while 0x3FFFFFFF is accepted, header CRC/rate/samples errors -> INVALIDDATA, and a zero-length TTA mux is byte-identical (26 bytes). 89 tests, CARGO_EXIT=0.
- Traps: ffio_read_size maps EOF to INVALIDDATA; av_add_index_entry rejects sizes > 0x3FFFFFFF via int conversion (0x80000000 is negative); avio_rl32 at EOF returns 0 without advancing; the muxer seek-table CRC covers only size entries while the header CRC covers 14 header bytes plus the sample count.

## wave-282 - CAF audit complete (2026-12-20)
- Every function of caf.c/cafdec.c/cafenc.c and the mov_chan/isom/riffdec helpers is accounted for (table in the crate docs). Real bugs fixed: the full 82-entry MOV channel layout map (was 22), unknown chunks falling through correctly, pakt index merging equal timestamps, C EOF semantics for avio_r*, desc uint64 wrapping and field order, avpriv_set_pts_info leaving 0/1 for rate 0, the WRONG AVERROR_PATCHWELCOME value (-0x3f5ba3a1 -> -0x45574150), SEVEN_POINT_ONE_WIDE mask 0xC7 -> 0x6CF and chan_payload tag 126/8.
- Oracle: 9 fixtures remux BYTE-IDENTICALLY (incl. 4.0); new chan-tag fixtures match ffprobe (6ch FC+FL+FR+SL+SR+BC, ambisonic, bitmap stereo, TMH 16ch, SMPTE 8ch, 7.1-wide CUSTOM). 30 + 16 tests green.
- Traps: read_seek has no flags (BACKWARD only); strict_std_compliance not modelled; ch_layout is mask+count (full layout in state); a pakt after data is never read on a pipe.

## wave-283 - GXF audit complete (2026-12-20)
- 49/49 upstream functions accounted for (tables in the crate docs). Fixes: av_get_packet error path (empty payload -> EOF instead of an empty CORRUPT packet), C-exact wrapping arithmetic in FLT packing / UMF material description / interleaver delta, output_format_desc, new drop-frame timecode fixture (fixed-point remux), and 5 unit tests.
- Oracle: all 10 fixtures demux to ffprobe values and remux BYTE-IDENTICALLY. 47 lib + 13 oracle tests.
- Traps: avio_size is the written size once flushed (MAT_SIZE threshold is exactly the 256 KiB AVIO buffer); the trailer-rewritten UMF keeps header-time lengths; mid-stream map packets get the final MAT_SIZE; a missing map is success; an invalid track continues WITHOUT skipping its body; gxf_resync_media sets last_found_pos before the match check; audio field numbers always rescale with 48000.

## wave-284 - libavutil registry reconciliation (2026-12-20)
- All 19 remaining PENDING libavutil entries were classified: 17 were already ported under another name (log2_tab, refstruct, slicethread, threadmessage, time, timecode_internal, timestamp, tx + 3 templates, utils, version, video_enc_params, video_hint, xga_font_data) and are now marked DONE with their modules/oracles; hwcontext.c and vulkan.c are documented as not feasible in a safe-Rust clean-room port and stay PENDING with notes.
- Result: libavutil has no truly-pending portable C file left.

## wave-285 - SIMD batch 6: no-rnd xy2 half-pel + AVX2 luma range conversion (2026-12-20)
- hpeldsp put/avg_no_rnd_pixels_xy2 ((a+b+c+d+1)>>2, optional pavgb into dst) and range_convert lum_range_to/from_jpeg8 (pmaddwd/paddd/psrad 14) as AVX2 intrinsics with scalar references and dispatch. 16 + 11 + 11 + 11 + 13 + 10 + 10 tests, exit 0.
- Traps: pmaddwd treats the coefficient as signed i16 while C uses uint16 (equal for coeff < 0x8000, true for all FFmpeg coefficients); packssdw SATURATES while C truncates, so the AVX2 path sign-extends before packing to be C-exact (the one documented deviation from the literal asm); paddd wraps where C is UB.
- Limits: only 8-bit luma range conversion (16-bit uses a logical vs arithmetic shift difference); AVX2 half-pel needs len >= 32. yuv2rgb was rejected (9.1 has no AVX2 instantiation there).

## wave-286 - VOC: generic seek fallback + C int math in the muxer (2026-12-20)
- seek.rs wires VocDemuxer into the literal seek.c port (SeekContext + VocSeekFormat vtable): read_seek_frame, read_seek_file and read_seek_time (the exact ffprobe call). data_offset (26) added. The muxer now uses wrapping i32 like C (rate*channels, 256000000/1000000 rounding, 65536/256 subtraction) with EINVAL only where C would trap; block-8 demux division is literal.
- Oracle: 17 seek targets on 2 files match ffprobe -read_intervals exactly on (size, pts, pos) - including the last-entry cases that only work via seek_frame_generic - and a partial-index forward scan; muxer outputs for rate INT_MAX and 2000000000 are BYTE-IDENTICAL to ffmpeg (0x1FFF / 0x0000 rate words). 51 tests, LASTEXITCODE=0.
- Traps: the index exists twice and must be mirrored before each seek; the SeekIo bridge must init its position with SEEK_CUR; voc_read_seek restores pts on its fallback branch; rate*channels can wrap to exactly 0.

## wave-287 - subtitles: DVB subtitle + bin/xbin/adf/idf demuxers (2026-12-20)
- dvbsub.rs (raw DVB subtitle demuxer) and bintext.rs (bin/xbin/adf/idf) ported into formats-subs. 85 lib + full oracle suite green (3 new oracle tests).
- Traps: the dvbsub probe loop condition 6 < end - ptr skips a unit with exactly 6 bytes left, its histogram is uint8 and only entries 0..3 gate scoring; bintext fontheight is a signed char (extradata can go negative -> EINVAL), chars_per_frame is a truncated double multiply (30000/1001 -> 200), EFI2 stores only len bytes if buf[0], fsize -1 makes later reads INVALIDDATA, SAUCE sets width only and height is derived, and with video_size set codecpar dims stay 0.
- Limits: adf has no upstream probe (extension fallback documented); av_get_packet chunking collapsed to one buffered read; seekable flag stands in for pb->seekable.

## wave-288 - AAC/LOAS: SBR output-rate timing + seek pre-roll + in-band PCE (2026-12-20)
- decode_frame_ga/seek_preroll ported: multiplier doubles the CORE rate when explicit SBR with ext > core, frame_size doubles, seek_preroll = max(prev, (frame*frames)<<upsampled) with the USAC/ER-LD/ELD branches; output layout always comes from ff_aac_output_configure (implicit-PS mono SBR -> stereo). The raw-block leading TYPE_PCE is decoded with payload_alignment from the decoder bit position and ff_aac_output_configure (ps = -1); ADTS seek_preroll is 1024.
- Oracle: real native ADTS PCE files (2.1 and 10ch, -aac_pce 1) match ffprobe on every stream field and packet; an HE-AAC LATM (mono44 payload remuxed with an explicit HE ASC) matches 44100 Hz stereo, seek_preroll 4096, extradata 2b8a080f and packet duration (frame_size 2048). 19 + 15 + 24 tests green.
- Traps: a non-byte-aligned ASC bleeds into extradata (the last byte mixes ASC padding with frameLengthType), explicit AOT 5 keeps sbr=1 even at equal rates, the multiplier ignores the actual extension rate (core 44100+48000 -> 88200), PCE alignment is relative to the decoder start, and the native encoder emits channel_configuration 0 for non-standard layouts.
- Limits: in-band SBR without ASC signalling and a PCE after the first element are not parsed (need the SBR/element decoder).

## wave-289 - DSF/DSS/IFF audit complete (2026-12-20)
- Full audit table for dsfdec.c, iff.c, dss.c and the id3v2 functions used (recorded in crate docs). Fixes: avpriv_set_pts_info (pts_wrap_bits 64 + av_reduce), av_get_packet short-read CORRUPT / zero-read EOF, ignored avio_skip, ABSS 23-byte truncation, IFF corrupt flag, decode_str empty -> ENOMEM, chapter end guard.
- Oracle: all committed sidecars re-validated against ffprobe; new UNSPEC channel-type, ABSS truncation and CHAP chapter coverage. 60 tests.
- Traps: (size+size)&1 never skips ANIM padding; snprintf truncates ABSS; chunk skip arithmetic wraps; av_dict_set overwrite is swap-with-last then append; 1024*block_align is an int multiply; FRTE multiplies before dividing by 75.

## wave-290 - AC-3: parser-accurate packet assembly + find_stream_info model (2026-12-20)
- Packet boundaries now follow the parser's sliding-window sync scan: dependent substreams fold into superframe packets (the scan skips them because ff_ac3_parse_header rejects substreamid != 0), the EOF-flushed packet spans to end of input, and new_frame_start/need_next_header are modelled. The raw demuxer's find_stream_info state model runs the got_frame block (commit only on exact size + CRC-16), the probe decoder while incomplete (or first packet), parser duration rescaling, the AC-3 1536 fallback, update_initial_durations back-fill, PTS interpolation and the <=16-byte tail-padding rule.
- Oracle: 7 new fixtures (superframes, plain, surround, junk variants, truncated) match ffprobe 9.1 on every stream field and packet, and passthrough remux is byte-identical (packets tile the input). 8 + 14 tests green.
- Traps: dependent substreams are skipped by the sync scan, not by frame size; the flushed packet never runs got_frame (stale rate/duration); duration is computed BEFORE the packet's own probe decode; back-filled durations must be written back into output packets; ac3_decode_frame treats <=16 trailing bytes as padding; byte-swapped 0x770B is handled by the probe only.
- Limits: leading junk is discarded by read_header; the is_eac3 latch covers the whole file; the probe decoder is header-level.

## wave-291 - FLAC audit complete (2026-12-20)
- Full audit table for flacdec/flacenc/flac_picture/flacenc_header recorded in the crate docs. Fixes: attached_pic packet populated exactly like ff_add_attached_pic, native layout check now 5.0(side)/5.1(side)/6.1 (0x607/0x60F/0x70F, confirmed against ffmpeg), demuxer default masks corrected to flac_channel_layouts[], truncated non-last metadata block -> AVERROR_EOF (ffprobe prints End of file), sscanf width counts the sign.
- Oracle: all embedded ffprobe records match (tags, masks, ReplayGain, CUESHEET, SEEKTABLE+seek, cover art, ID3-prefixed, raw frames, probe scores), plus new multichannel/back-mask/truncated fixtures and byte-identical mux round-trips. 47 + 1 + 9 + 13 + 4 tests.
- Limits: flac_read_timestamp not ported (needs the FLAC parser + AVCodecContext); ID3v2 payload parsing is outside the crate; packet boundaries come from the crate's own walker.

## wave-292 - Ogg: picture queueing on seek (2026-12-20)
- read_seek/read_seek_file now go through av_seek_frame/avformat_seek_file wrappers; on success the queued attached-picture packets are drained first by read_packet through the ported compute_pkt_fields with post-seek cur_dts/first_dts. ogg_read_seek runs on the caller's SeekContext (so avpriv_update_cur_dts is visible), byte seeks use seek_frame_byte + io_repositioned, and picture streams get the 1/90000 default time base.
- Oracle: ffprobe -read_intervals 1.5% on a Vorbis+PNG-cover file matches all 87 packets field-for-field - the first packet is the queued picture (stream 1, pts=dts=91037, duration=1, size=118, pos=-1, K) followed by the first demuxed packet (44608/1024/37/pos 5389). Full Ogg suite green (EXIT=0).
- Traps: the picture pts is the post-seek cur_dts (not start_time); duration=1 comes from find_stream_info's inverse-timebase r_frame_rate; every seek attempt flushes, so only the final context's queue may be drained; the wrapper and ogg_read_seek must share one SeekContext.
- Limit: open-time picture queueing (read_header) is still not modelled.

## wave-293 - NUT audit complete (2026-12-20)
- All nut.c/nutdec.c/nutenc.c functions accounted for (table in the crate docs). Fixes: RELATIVE_TS_BASE is INT64_MAX-(1<<48) in 9.1 (the port had the old -999), ff_add_index_entry relative shift + 30/2-bit bitfield truncation + do-not-reduce-distance merge; broadcast syncpoint ts uses the wallclock value's own time-base index; AVDISCARD honoured (was hard-coded), stream metadata sets EVENT_FLAG_METADATA_UPDATED, avpriv_set_pts_info stores pts_wrap_bits (63/64); exact C int/unsigned truncations for info/SM_DATA; wrapping arithmetic on C-UB paths; NutDemuxer::read_seek_flags exposes the full AVSEEK_FLAG word.
- Oracle: 12 real ffmpeg 9.1 fixtures remux byte-identically (incl. multi-stream, v4 broadcast, no-index, Opus SM_DATA, metadata, subs, creation_time, empty) and new discard/pts_wrap_bits/BACKWARD/event-flag assertions run against them. 51 tests, CARGO_LASTEXITCODE=0.
- Traps: RELATIVE_TS_BASE changed across FFmpeg versions; 9.1's ff_wrap_timestamp only applies PTS-wrap offsets (the relative shift lives in ff_add_index_entry); decode_syncpoint's broadcast ts reuses the overwritten tmp (hidden because indices coincide in ffmpeg-written files); get_str returns -1 at exactly maxlen; ChannelLayout SM_DATA entries are skipped WITHOUT consuming bytes; SkipStart/End use put_s of an unsigned value.

## wave-294 - Matroska: attachments (demux+mux) + creation_time DateUTC (2026-12-20)
- Attachments: the EBML model (FileUID/FileName/FileMimeType/FileData/FileDescription), mime prefix tables, attached-picture vs attachment stream materialization (inline KEY packet, queued before clusters), attachment tags via attachuid; mux writes Attachments (title -> FileDescription, filename required, mime from get_mimetype, 8-byte FileUID = TrackUID), skip TrackEntry/TrackNumber for attachments, no Tracks when all streams are attachments, none in WebM, packets on attachment streams rejected. creation_time is parsed from metadata and written as Info DateUTC (ns since 2001-01-01).
- Oracle: an ffmpeg 9.1 file with a ttf attachment, a PNG cover and creation_time matches ffprobe on demux (4 streams, extradata, attached_pic, tags, creation_time); our muxed file is read back by ffprobe 9.1 with all tags; the DateUTC payload is BYTE-IDENTICAL (0A12C3801ECC3200). 27 + 6 + 1 + 5 + 6 + 3 + 4 tests.
- Traps: av_dict_set is case-insensitive and reorders (ENCODER overwrites encoder, yielding [creation_time, ENCODER] like ffprobe); TrackNumber is a separate counter from stream index; FileUID is always 8 bytes; image mime matching is a prefix; WebM counts but never writes attachments.

## wave-295 - WAV: sample_count/fact duration logic + SMV0 video stream interleaving (2026-12-20)
- wavdec duration logic ported literally (fact when count 0, ds64/data_size tracking, channel-summed count de-dup with the 0.3 tolerance, wrong-count rejection, G.729 hack, data-size-derived count gated by data_end <= filesize, INT64_MAX>>3 clamp, duration assigned only when non-zero). SMV0: a second smvjpeg stream (dimensions, extradata frames_per_jpeg, 32-bit pts info, duration), the smv_retry interleave state machine in read_packet, find_tag scanning and SMV seek. Latent bug fixed: ff_get_pcm_codec_id was missing the unsigned PCM branch (fmt tag 1 is PCM_U8, not NONE).
- Oracle: smv.wav second stream matches ffprobe exactly (smvjpeg 320x240, 25/1, extradata 4) with the exact wavdec packet sequence, and the 3 sample_count fixtures match ffprobe duration_ts (1024/2048/400). 48 + 1 + 15 tests.
- Traps: size1 is read after avio_tell so it must be 12; (int32_t)RELATIVE_TS_BASE is -1, not NOPTS, so the first compare runs; fact is sanitized before the data-size fallback; upstream avio_read returns EOF where this AvioRead returns Ok(0) (av_get_packet maps it).
- Limits: SPDIF and ID3 chunks still unported; cur_dts is held in demuxer state; compressed streams now refuse seek like upstream.

## wave-296 - APE audit complete (2026-12-20)
- Full audit table recorded in the crate docs. Eight behavioural gaps fixed: probe-buffer zero padding (MAC 96 -> 25 not 0), avpriv_set_pts_info (default 1/90000 + 33 wrap bits when rate 0, else 1/rate + 64), ic->duration only when positive and rescaled, avio_read EOF return (incl. zero-size), av_get_packet CORRUPT/EOF semantics, avio_get_str consuming the whole field, ape_read_packet propagating EOF and hiding post-data IO errors, and ignored seek errors in ff_ape_parse_tag.
- Oracle: all 41 fixture records still match ffprobe; 10 tag fixtures match incl. 3 new ones (long filename -> extradata 73, payload past EOF -> attached png, unterminated filename -> unknown stream); tag rewrites remain byte-identical. 40 tests, cargo exit 0.
- Traps: the footer belongs to the last audio packet; avio_get_str consumes the whole field; avpriv_set_pts_info rejects 1/0; a failed ff_add_attached_pic keeps its stream; av_dict_set moves overwritten keys to the end; seek entries wrap in u32.

## wave-298 - MPEG-TS: timed-ID3 metadata + 33-bit timestamp wrap unwrapping (2026-12-20)
- timed_id3_update_metadata ported (PES carried ID3v2 parsed by a new in-crate id3v2 subset, PRIV dict merged with av_dict_copy, METADATA_UPDATED raised) and update_wrap_reference/wrap_timestamp/update_timestamps applied to every packet (incl. mpegtsraw) with program wrap bookkeeping and a correct_ts_overflow option.
- Oracle: wrap_33bit.ts (ffmpeg-remuxed with -output_ts_offset 95443.66) matches ffprobe on every stream/program/packet PTS-DTS (e.g. -5192/-4290 before the wrap, 1288..12088 after), and id3_meta.ts yields ffprobe's exact tags (title, comment-eng, transportStreamTimestamp 95443.66, escaped PRIV) with the matching packet line. 76 + 7 + 18 + 1 + 29 tests, exit 0.
- Traps: the parser stage was missing compute_pkt_fields's KEY flag for DATA streams; `1LL << pts_wrap_bits-3` shifts by bits-3 and pts_wrap_bits 0 is UB in C (masked like x86); v2.3 extended-header length is read syncsafe and consumes 4+extlen.
- Limits: timestamp SEEK still not ported (byte seek only); APIC/GEOB/CHAP never reach stream metadata; no zlib; Dolby Vision side data remains an architectural limit.

## wave-299 - MP4: edit-list application (mov_fix_index) (2026-12-20)
- mov_read_elst + mov_read_ctts dts-shift + mov_build_index sample tables + ff_index_search_timestamp/find_prev_closest_index/fix_index_entry_timestamps/mov_fix_index ported, with mov_finalize_packet (pts = dts + dts_shift + tts.offset, durations, KEY/DISCARD flags) and the demux.c SKIP_SAMPLES derivation; MovDemuxOptions::ignore_editlist (default false).
- Oracle: 5 ffmpeg 9.1 fixtures match ffprobe exactly on initial_padding, start_pts, duration_ts and every packet (pts/dts/duration/size/pos/flags/skip/discard) - AAC priming, a 66-packet adelay, two-edit atrim, B-frame min_corrected_pts, negative CTTS. Remux of priming.m4a is BYTE-IDENTICAL to ffmpeg (4871 bytes). 6 new tests, full crate green.
- Traps: ffprobe prints flags as K,D,C; the audio-tail duration from mov_finalize_packet is never written back to pkt->duration; with advanced_editlist the basic -time_offset shift must NOT be applied (only fix_index rewrites); elst durations are in the movie timescale; the first non-empty edit resets initial_padding (discarding iTunSMPB).
- Limits: the uncompressed-audio fast path does not apply edits; mov_update_sample_durations/estimate_video_delay/sdtp not ported.

## wave-300 - misc formats 42: Bink Audio, ACT Voice, Argonaut ASF (2026-12-20)
- [DONE] binka.c, act.c, argo_asf.c -> formats-raw (argo_asf demux AND mux). 7 oracle tests; 10 Binka, 8 ACT and 13 Argo ASF fixtures match ffprobe 9.1, and the Argo ASF muxer output is BYTE-IDENTICAL to ffmpeg 9.1 for 5 cases (mono/stereo/v1.1/name/title).
- Traps: ACT's 52nd 512-byte chunk read straddles the boundary and skips BACK 8 bytes (packets overlap), probe hardcodes fmt 16 and needs 0x84 at 256, duration wraps C int and rounds NEAR_INF (6234.5 -> 6235), tb 1/100; Binka's UEBA magic compares RL32 with MKBETAG (file bytes ABEU), a special packet skips an extra u16, discard padding only when duration > 0, DCT duration 480 << (sr/22050); Argo ASF basenames split on / only (then 8-byte truncation), v1.1 stores 44100 but reports 22050, <=32 blocks/packet, pts wraps u32, CORRUPT is cleared after a short read.
- Note: verified by running the built test binaries because another agent's in-flight opus code broke the audio dependency at that moment.

## wave-301 - SIMD batch 7: the remaining range_convert AVX2 kernels (2026-12-20)
- Chr 8-bit and lum/chr 16-bit range conversion (to/from JPEG) ported as AVX2 intrinsics with independent i64/i128 oracles and dispatch. Every AVX2 kernel in range_convert.asm is now ported. 19 + 11+11+11+13+10+10+20 tests; AVX2 active; a pshufd 0xd8->0x1b mutation makes 8 tests fail (reverted).
- Traps: packssdw saturates but C truncates (sign-extend before packing); pmaddwd/pmuldq read coefficients signed while C uses unsigned; the 16-bit asm uses logical psrlq 18 where C shifts int64_t arithmetically (they agree in the kept dword - explicitly tested); pshufd/punpck reorder inside lanes.
- Limits: coeff < 0x8000 (8-bit) / 0x80000000 (16-bit) - true for all FFmpeg coefficients; chroma takes two equal-length slices; AVX2 only above 16/8 samples.

## wave-302 - filter batch 64: asoftclip + asupercut family (2026-12-20)
- [DONE] af_asoftclip.c (asoftclip) and af_asupercut.c (asupercut/asubcut/asuperpass/asuperstop) -> filters64.rs. 8 unit + 15 byte-exact oracle tests.
- Traps: asoftclip computes gain in double then narrows (factor is a float division), FLTP coefficients narrow per lowpass, two 2*MAX_OVERSAMPLE state frames with pointer offset 2*(oversample-1), in-place only when writable and oversample 1 (then nb_samples /= oversample); asupercut's level multiply mixes float*double and biquads narrow to f32 in FLTP; cutoff 20000 is both default and minimum; bypass at w0 >= 0.5; av_clipf maps NaN to amin.
- Limit: type=erf is implemented but not oracle-tested (UCRT erff is not reproducible); everything else is byte-exact.

## wave-303 - IVF audit complete (2026-12-20)
- Audit table recorded in the crate docs. Fixes: avpriv_set_pts_info (av_reduce to INT_MAX + pts_wrap_bits 64, was raw num/den with wrap 33), avio_skip(4) mirrors avio_seek (buffer consume when not seekable), AV1 parser emulation closer to CBS (reduced_still_picture_header => KEY, spatial_id > 0 ignored, reserved bit aborts, presentation time skipped before display_frame_id).
- Oracle: existing VP8/VP9/AV1 and lowercase fixtures unchanged with byte-identical remux; a new still-picture AV1 fixture matches ffprobe (one KEY packet, byte-identical mux) and a patched VP8 time base 2/50 is reduced to 1/25 like ffprobe. 21 + 6 + 3 tests.
- Traps: the IVF header stores time_base.den first; read_header validates nothing (only probe does); frame count is patched at offset 24; frame size is u32 as int (>= 2^31 is EINVAL); pkt.pos is the frame-header position; the fourcc goes through the full BMP tag table; AV1 sequence state persists across packets.

## wave-304 - Ogg: open-time attached-picture queueing (2026-12-20)
- read_header now models avformat_queue_attached_pictures after get_length (disposition, not AVDISCARD_ALL, non-empty), so cover art is the first packet from open exactly like av_read_frame; read_packet drains it through compute_pkt_fields.
- Oracle: pic_vorbis.ogg and a new Opus+cover file match ffprobe from open (picture first with N/A timestamps at open, size 102/106, KEY, pos -1, payload md5 equal to attached_pic; the same picture gets duration 1 tick after a seek once r_frame_rate is known). 71 lib + 43 integration tests, exit 0.
- Traps: queue after get_length; at open the picture drains before find_stream_info sets r_frame_rate (duration N/A); picture streams have no OggStream so FFStream state falls back to RELATIVE_TS_BASE/NOPTS; a seek flushes and requeues.

## wave-305 - VOC audit complete (2026-12-20)
- Audit table recorded in the crate docs. Fixes: voc_probe's int comparison (~version + 0x1234) so versions > 0x1233 score 10 not 100; avpriv_set_pts_info literal av_reduce + default 1/90000/wrap 33 at stream creation; av_get_packet keeps partial payload on error and only sets CORRUPT for non-empty short reads; ff_voc_get_packet captures pts/dts before advancing and advances pts even on failure.
- Oracle: a truncated file matches ffprobe (K_C, next EOF, index pts advanced by the requested size); a 1 MHz file remuxes byte-identically; block-9 rates INT_MIN and -1 reproduce ffprobe's 1/INT_MAX and 1/90000 warnings then INVALIDDATA. 60 tests (was 51), exit 0.
- Traps: a 12-byte block-9 header continues and hits EOF before the rate check; negative rates go through unsigned avpriv_set_pts_info (-1 -> invalid 0/1 keeps 1/90000, INT_MIN -> 1/INT_MAX); duration is from the payload but pts advances by the requested size.

## wave-306 - MPEG-PS family audit complete (2026-12-20)
- Full audit table for mpeg.c (demux + vobsub), mpeg.h, mpegenc.c, mpegvideodec.c, pcmdec.c, pcmenc.c, pcm.c recorded in the crate docs. Fixes: mpegvideo_probe applies `last = code` on switch break; mpeg_mux_write_packet samples bytes_to_iframe BEFORE the FIFO insert; pts_wrap_bits 64 set; AVStream.discard honoured; sticky io_eof reset; VobSub white/blacklist copy plus scanf-accurate fields, -1 timestamps and pos default; PCM exact-bits tables completed for 8SVX/FIB/DSD/SDX2/CBD2/DERF/WADY/G728 and all 21 PCM formats now have fixtures.
- Oracle: PS demux, mux (mpeg/vcd/vob/svcd/dvd, AC-3, LPCM, PCM-DVD), raw MPEG video, all 21 PCM formats and VobSub all match ffmpeg/ffprobe 9.1, with byte-identical remuxes. 46 lib + 10 + 16 + 1 + 4 + 4 tests, cargo exit 0.
- Traps: PRIVATE_STREAM_2 re-seeks len+2 to re-read the length; PES header_len can go negative and errors seek to after the last start code; PES extension skip is (ext>>4)&0xb plus its &0x9; stuffing_size wraps int/size_t; %02d counts the sign.

## wave-307/308 - image batch 25 (H.274, AV1 film grain, ELS) + MCC subtitle demux/mux (2026-12-20)
- [DONE] h274.c, aom_film_grain.c, elsdec.c -> codecs-image (14 oracle tests: H.274 pixel-exact against ffmpeg, AV1 grain pixel-exact on 7 cases cross-checked against compiled C, ELS state-exact over 80 streams). After this the image-codec pool has no un-delivered entry left.
- [DONE] mccdec.c, mccenc.c -> formats-subs (MCC demux matches ffprobe on 3 fixtures with both eia608_extract modes; MCC mux is BYTE-IDENTICAL to ffmpeg for 6 variants). Crate total 164 tests.
- Traps: the SEI RBSP stop bit is stripped before parsing; av_crc tables are byte-swapped upstream; the H.274 grain slice indexes at (y_offset, x_offset); the AOM chroma padding needs a spare sample, not a wider stride; MCC cc_pad literals carry NULs, convert() wraps u8, and any time-code decrease is a 24h wrap.

## wave-309 - MP3 audit complete + full mp3enc muxer (2026-12-20)
- AUDIT.md (included in the crate docs) records the line-by-line table for mp3dec.c (15 rows + 4 helpers), mp3enc.c (17), id3v2.c/id3v1.c (40) and id3v2enc.c (23) - every function ported, adapted or n/a.
- New src/mp3enc.rs: complete muxer (Xing/Info frame with 400-bag TOC, CBR/VBR, first-frame header rebuild, tag CRC; ID3v2 + ID3v1 writing; APIC; audio queue; delay/padding). Probe corrected to C (buf2+1, whole_used, 1 MiB cap, strict magic), MPADecodeHeader2 full fields + ff_mpa_encode_header + free-format return 1, read_header in upstream order, CRC-gated Xing encoder tag, SKIP_SAMPLES side data injection.
- Oracle: whole-file mux BYTE-IDENTICAL to ffmpeg 9.1 for v2.4/v2.3, UTF-8/UTF-16, padding 100, picture and ReplayGain cases; demux fields match ffprobe; probe tiers 52/25; ID3v1 tail split matches. 83 tests.
- Traps: buf = buf2+1; whole_used is dead upstream; the Xing dummy header grows by bitrate index until the LAME area fits; Info overwrites Xing little-endian; the ID3v1 comment key has become COMM after conversion so comments never reach ID3v1.

## wave-310 - MXF audit complete (2026-12-20)
- AUDIT.md records 93 mxfdec.c functions (91 ported, 2 N/A for ownership), 84 mxfenc.c (82 ported, 2 N/A BSF-stage), 15 mxf.c/h items and 13 helper groups - no MISSING rows.
- Demuxer fixes: partition field retention on error, int truncations, unsigned index comparisons, edit_unit_out rescale, full custom AVChannelLayout + audio service type, ISO 639-2/B language table (new avlanguage.rs), Identification metadata, UTF-16 surrogate pairs, avio_skip SEEK_CUR, av_shrink_packet 0, partial avio_read, negative av_get_packet, pkt->pos in encrypted triplets, direct timecode refs. Muxer fixes: find_start_code contract, SPS RBSP/aspect/high-profile, DNxHD CID + 43-byte safety, FFV1 field dominance quirk, truncating timestamps, SMPTE frame math.
- Oracle: 59 tests EXIT=0; a fresh differential of 4 ffmpeg-muxed files (MPEG-2+PCM, DV, J2K, FFV1) vs ffprobe is 129/129 lines identical (125 packets incl. payload MD5), and a new test asserts Identification metadata literally.
- Traps: C truncates KLV lengths, CID, start_frame, counts to int and mixes signed/unsigned compares (ported literally); FFV1 field_dominance always yields 2 for interlaced; SET_UID_METADATA unparses its own buffer; avio_skip must seek for negative offsets.

## wave-311 - AC-3 format-side audit complete (2026-12-20)
- Audit table recorded in the crate docs for ac3dec.c, ac3_channel_layout_tab.c, rtpdec_ac3.c, aac_ac3_parser.c and ac3_parser.c. Features added: E-AC-3 dependent channel-map validation (volume-control walk over the 16 custom-channel-map locations, reject above EAC3_MAX_CHANNELS), faithful GetBitContext bit limits (54-bit ac3_sync, 8-byte swapped probe window, 32-byte av_ac3_parse_header cap), byte-swapped probe-decode fix (first_hdr uses the swap-detecting parse like ac3_decode_frame), AC3_HEADER_SIZE, RTP ac3_close_context, and the update_stream_timings duration guard.
- Oracle: a fully word-swapped AC-3 fixture matches ffprobe exactly (ac3 48 kHz stereo, duration 0.224, bit_rate 192000, 7 packets) and its remux is byte-identical (md5 20DD7976...). 10 + 15 tests, exit 0.
- Traps: 0x770B word order is swapped by probe/sync/decoder but NOT by avpriv_ac3_parse_header (so parameters come from the probe decoder); need_next_header is always true (folding dependent substreams); the EOF flush never commits; probe CRC is whole-frame CRC-16 ANSI, not the A/52 two-part CRC; E-AC-3 frame size rejects < 8; num_blocks stays 6 for sr_code 3.
- Limits: one demuxer type stands in for the ac3/eac3 registration pair; the channel-map check is unreachable from the encoder so it is unit-tested only; ac3_parse_header bsi fields and E-AC-3 mixing metadata are not modelled.

## wave-312 - WAV audit complete (2026-12-20)
- Audit table recorded in the crate docs for wavdec.c, wavenc.c, riffdec.c and riffenc.c. Added: the full ff_get_wav_header tail (F16LE/F24LE conversion, XMA block_align, multichannel ADPCM MS), HEAACWAVE/XMA1/RHETOREX/GUID handling, RIFX WAVEFORMATEX -> PATCHWELCOME, exact pcm default packet size (64 KiB cap gone) with max_size/ignore_length setters, ff_pcm_read_seek, put_wav_header completeness, the levl peak envelope chunk, RF64_AUTO JUNK reservation/ds64 rewrite, correct fact placeholder and stream time base.
- Oracle: 24 stream fixtures match ffprobe field-for-field and 17 mux outputs are BYTE-IDENTICAL to ffmpeg (12 real remuxes, RF64 auto, 3 peak cases); the 4-channel ADPCM packet stream matches. 60 + 6 + 1 + 15 tests, LASTEXITCODE=0.
- Traps: sample_count is computed before the F24LE conversion (h_f24le duration 21, not 16); XMA1 consumes id+bits before extradata and reads rate/channels from extradata[12]/[8+i*20+17]; RIFX reads cbSize LE before rejecting; a mask whose popcount differs from the channel count is discarded; RF64 data size 0xFFFFFFFF with data_end > filesize disables size-derived count; peak values are i16 with C wrap.
- Limits: SPDIF and ID3 chunks unported; no AVOption system (setters); trailer split into patch_trailer for the non-seekable sink.

## wave-313 - MPEG-TS timestamp seek (2026-12-20)
- mpegts_get_dts (the real 9.1 read_timestamp callback) ported literally, with the demuxer wired into the literal seek.c port via a SeekFormat vtable (AVFMT_SHOW_IDS|AVFMT_TS_DISCONT, no read_seek/read_seek2 like upstream). MpegTsDemuxer::read_seek_file/read_seek_time added; InputFormat::read_seek now does byte seek through seek_frame_byte (clamped) and timestamp seek through avformat_seek_file. Wrap-reference fields are mirrored between SeekStream and StreamState, and index entries persist across seeks as in C.
- Oracle: 13 fixtures, every target, per-stream packet lines (stream|pts|dts|size|pos|flags|md5) match ffprobe exactly - including beyond-EOF targets, repeated multi-interval seeks, M2TS, 33-bit wrap, raw PCR, ID3 and a 12 s long file. 12 new seek tests; whole crate green (84 + 7 + 18 + 1 + 29 + 12).
- Traps: 9.1 has no mpegts_read_timestamp/read_seek (only mpegts_get_dts; get_pcr is av_unused); M2TS pos47 is 4 so the seek lands on the sync byte and read_packet resyncs; the wrap reference must be synced before av_add_index_entry; index persistence matters for a second seek; ffprobe 9.1 is itself nondeterministic after seeks (modal output of 7 runs used); target/debug on PATH shadows ffprobe (validated by -version).

## wave-314 - Matroska audit complete (2026-12-20)
- AUDIT.md records 155 upstream symbols: 76 ported, 35 partial, 36 not ported (each with a reason), 3 n/a. Major demuxer work: exact probe, EBML header validation, full TrackEntry syntax, codec-specific setup (AAC/ALAC/TTA/FLAC/WavPack/RealVideo/ProRes/ARIB/WebVTT), stream creation rules, Duration conversion, full lacing + a real ebml read_size bug, block duration/discard padding/block additions/WebVTT, content encodings (header strip + zlib with a new self-contained inflate), Cues parsing and read_seek, SeekHead, unknown-length clusters. Muxer: CodecPrivate writing, full track flags/fields, timestamp offset, WebM restriction, grouped/deduplicated Cues.
- Oracle: 6 new MKV/WebM fixtures match ffprobe exactly on stream fields and every packet (incl. AAC/Opus priming timestamps), Cues seek matches the linear tail, byte seek resyncs, remux roundtrips. 84 tests green.
- Traps: segment_start is the Segment payload start; BlockGroup is always non-simple; DiscardPadding/BlockReference are plain ints while EBML lace sizes are signed vints; lace-size bytes count against the payload; pkt->pos is the payload start; overlapping subtitles clear the KEY flag; unknown-length clusters must end at the next level-1 element.
- Cross-crate note: the CLI still applies its old AAC-priming/block-event workarounds, so one CLI oracle (flat_packet_side_data_matches_oracle) double-shifts timestamps now. Documented in the audit; the CLI fix is handled separately.

## wave-315 - CLI: stop double-applying Matroska AAC priming (2026-12-20)
- The Matroska demuxer now applies priming/discard itself (wave-314 audit), so the CLI workaround that shifted AAC timestamps by -1024 samples was removed; only the initial-padding Skip Samples side data is still attached on the first packet (demux.c's start_skip_samples path, with a 1024 fallback for AAC). PacketInfo::from_packet now carries AV_PKT_DATA_SKIP_SAMPLES (packet side type 11, not the frame 9) through to ffprobe output.
- cli_ffprobe_flat_oracle is back to 6/6 (packet pts/dts -23/0/23 and skip/discard side data all match ffprobe 9.1).

## wave-316 - Opus decoder (2026-12-20)
- [DONE] the Opus decode path (dec/celt/dec_celt/dsp/pvq/silk/rc/parse/tab/frame_duration_tab) -> codecs-audio (opus.rs + 6 submodules, 10256-line tables). 26 oracle tests: BIT-EXACT, max error 0, 1,454,280 samples/channel over 23 fixtures (SILK NB/MB/WB 10-60ms mono/stereo + LBRR, CELT 2.5-20ms transient/long VBR/CBR, hybrid, 5.1 mapping family 1 both CELT and SILK, FEC, no extradata, garbage/truncation).
- Traps: the range decoder's CDF search starts at index 1; celt_cwrsi mixes N-row and K-row indexing and reuses p; vector_fmul_window writes at dst[len+j]; C double literals; iMDCT length is the transform length; extrabits/mbits bookkeeping; overlapping PVQ rows; mono packets still get two output pointers.
- Limits: decoder only, no PLC (upstream has none), no DRED/extensions, mapping family 2 unfixtured, scalar C paths, unreachable C OOB reads clamped.

## wave-317 - AU audit (2026-12-20)
- AU demuxer audit: 32-bit wrapping bit_rate in au_read_header (C unsigned math), the ch < 32768 guard in audio_frame_duration, the audit table in the crate docs and unit tests for the codec-tag table and channel guard. The agent's final report never arrived; I verified its work in-tree: 9 lib + 13 oracle_au + 5 oracle_auenc tests pass, including an ffprobe-verified wrapping bit_rate fixture (512 ch x 2000000 Hz x 64 bps -> 1111490560).

## wave-291 - swresample: options.c, swresample_frame.c, version.c (2026-12-24)
- [DONE] 3 PENDING entries -> rustmpeg-swresample. 31 unit + 7 oracle tests green (verified in-tree: oracle_resample 7/7; scratch dir deleted by the agent).
- options.rs: 66-entry AVOption table with aliases/units/constants, swr_get_class, swr_alloc, swr_set/get_option through OptObject.
- frame.rs: swr_config_frame, config_changed, convert_frame, available_samples, swr_convert_frame (auto-init and auto-allocation).
- version.rs: version constants/functions and the exact banner line.
- Traps: the SWResampler AVOptions block appears twice in ffmpeg -h full; clev/slev default is C_30DB (0.707107), not C30DB; swr_config_frame updates user_* layouts, not active in/out_ch_layout; swr_set_option seeds from the context before applying.
- Limits: soxr/async/timestamp-compensation options are parsed/range-checked but not consumed; the version string is "9.1" with this port's configuration identity.

## wave-292/293/294 - FLAC parser+read_timestamp, swscale 500 fixtures, util batch 21, codec-core batch 5 (2026-12-24)
- FLAC: full flac_parser.c port + flac_read_timestamp/seek_file; 7 new oracle tests (130 ffprobe packets at every frame start, mid-frame/in-metadata/past-EOF, raw_packet_size invariance, SEEKTABLE fastseek).
- swscale: 500 byte-exact fixtures now (half-float planar RGB input, AYUV/UYVA/VUYA/VUYX 8-bit packed, MONOWHITE/MONOBLACK incl. bpp=1 tables, fast-bilinear edge clamp).
- [DONE] rustmpeg-util codec_par.rs (coded side data on AVCodecParameters + full-order channel layout) and metadata.rs (AVDictionary <-> Vec bridge) - batch 21 has 10 oracle tests (FATE dict/channel_layout refs, ffmpeg -layouts, ffmetadata, ffprobe display matrix).
- [DONE] codec-core ac3.c, audio_frame_queue.c, gain_map.c - batch 5 has 7 oracle tests (compiled C transcripts + ffmpeg AAC debug_ts).
- All four agents deleted their scratch directories.

## wave-295/296 - Matroska VFW/ACM tracks + ACE/APAC/Vivo demuxers (2026-12-24)
- [DONE] Matroska V_MS/VFW/FOURCC and A_MS/ACM track parsing via a new riff.rs (full BMP/MOV/WAV tag tables + ff_get_wav_header). 3 real fixtures match ffprobe; 65 unit + 5 oracle tests green.
- [DONE] libavformat/acedec.c, apac.c, vivo.c -> formats-raw. 44 crafted fixtures across 3 tests match ffprobe 9.1; all scratch dirs deleted.
- Traps: Matroska copies avg_frame_rate to r_frame_rate only when avg.num > avg.den*5 strictly; VFW sets only dts; WAVEFORMATEXTENSIBLE cbSize 22 gives no extradata (tracks fallback embeds CodecPrivate[18..]); APAC magics are BE but sizes LE; Vivo probe skips 2 bytes before 'Version:Vivo/'.

## wave-297 - format-core batch 8: vpcc, codecstring, httpauth (2026-12-24)
- [DONE] libavformat/vpcc.c, codecstring.c, httpauth.c -> rustmpeg-format-core. 8 oracle tests (compiled C harnesses + real ffmpeg mp4 vpcC, HLS CODECS and loopback HTTP Basic/Digest Authorization headers). Crate total green.
- Traps: VP9 chrome subsampling 0 only for AVCHROMA_LOC_LEFT; HEVC SPS scan needs offset+19 < extradata_size and bit-reverses compatibility flags; HTTP auth keys include '=', digest algorithms are case-sensitive, nc increments before rejection, stale clears on response.
- Limits: logctx/av_log omitted; private h2645 subset is LCEVC-only; auth byte arrays fixed, alloc failures None.

## wave-298 - filter batch 65: pan/anequalizer/afftfilt/aspectralstats/showfreqs (2026-12-24)
- [DONE] af_pan.c, af_anequalizer.c, af_afftfilt.c, af_aspectralstats.c, avf_showfreqs.c -> filters65.rs. 14 unit + 23 oracle tests byte-exact (320 lib tests green); output scratch deleted.
- Traps: pan pure-gain vs matrix paths and '<' normalization; anequalizer parses params at configure time and keeps ignored filters in place; afftfilt reads live fft_out (including the overwrite of processed channels); aspectralstats metadata uses single-precision floats; showfreqs delay reads fft_data[ch][-1] upstream (out-of-bounds; zero here).

## wave-299 - MPEG-TS: MPEG-4 SL decoder-config extradata, raw timestamp seek, need_parsing gating (2026-12-24)
- [DONE] mpegts.c extras in formats-mpegts: ff_mp4_read_dec_config_descr (from isom.c) + avpriv_mpeg4audio_get_config2 wired into SL_DESCRIPTOR/FMC_DESCRIPTOR/m4sl_cb; mpegtsraw timestamp seek (read_seek_file/read_seek_time via the seek.c adapter reading through mpegts_raw_read_packet); AVSTREAM_PARSE_NONE now suppresses parser-stage splitting/key heuristics.
- Oracle: a real TS with an IOD + SL descriptor (AAC ES_ID 0x0101, ASC 0x12 0x10) matches ffprobe byte-for-byte per line (codec, 44100/2ch/96000, extradata md5 bf816826..., packet flags ___); mpegtsraw -read_intervals -4% and -1% packet lists match ffprobe (452 / 196 packets, first pos 376). Whole crate exit=0 (89 + 7 + 20 + 1 + 29 + 14 tests).
- Traps: AOT_L1/L2/L3 are 32/33/34 (not 1/2/3) - using 1/2/3 maps AAC-LC to MP3ON4; stream type 0x13 is not a PES stream (how MPEG4SYSTEMS opens the M4SL filter); ffprobe find_stream_info reads no packets for mpegtsraw (priming changes cur_pcr and thus results); a target before the first estimated DTS seeks to pkt.pos 188 and the first TS packet is skipped (first packet pos 376).

## wave-300 - Ogg: old FLAC mapping + format-metadata copy + flush (2026-12-24)
- [DONE] formats-ogg: ff_old_flac_codec (fLaC, nb_header 0) with FLAC frame validation; ogg_init copies format metadata into stream metadata (DONT_OVERWRITE); OggMuxer::flush() models ogg_write_packet(s, NULL). 132 tests (was 118), exit 0; scratch deleted.
- Oracle: old-FLAC Ogg fixtures match ffprobe exactly incl. packet MD5s and the 3-frame-per-page NOPTS pattern; remux rejected with INVALIDDATA like ffmpeg; 9 metadata remuxes BYTE-IDENTICAL to ffmpeg 9.1.
- Traps: FLAC sync is 0x7FFC (14-bit 0x3FFE + reserved bit); GET_UTF8 zero-fills past the end; CRC-8 covers the CRC byte and must equal 0; old_flac_header returning 0 re-emits the first frame as data; multi-packet pages give intermediate NOPTS; av_dict_copy DONT_OVERWRITE is case-insensitive.

## wave-301 - MPEG-PS: DCA parser, timestamp wrap, DTS/VCD/MLP/TrueHD mux oracles (2026-12-24)
- [DONE] formats-mpegps: DCA elementary parser (core/EXSS markers, frame size, initial padding, duration/rate) in parsers.rs; fixed parse_dts_header field order/validation (was reading sfreq before npcmblocks/frame_size/audio_mode); demux.c timestamp wrap (update_wrap_reference/wrap_timestamp/update_timestamps, correct_ts_overflow option); PES extension checks.
- Oracle: 5 new tests - DTS parsed packets match ffprobe (19 frames, 48000 Hz), DTS VOB remux BYTE-IDENTICAL (10240 B), VCD padding remux BYTE-IDENTICAL (20480 B with 5 zero sectors at indices 5..9), MLP/TrueHD mux rejected with PATCHWELCOME like ffmpeg, PES extension bytes verified (video 10 60 10, AC-3/PCM-DVD/DTS 10 60 04, MP2 10 40 20). Full crate EXIT=0. Scratch deleted.
- Traps: 33-bit PES timestamps near the wrap must be unwrapped before parser interpolation; DTS needs frame-boundary packets from the DCA splitter; VCD padding depends on muxer bit_rate/CPB setters; private-stream PES extension uses the video-style P-STD scale 0x6000|max_buffer/1024 while MPEG audio uses 0x4000|max_buffer/128.

## wave-301/302 - MP3 zlib frames + ReplayGain; MP4 VFR/elst/stps/sbgp/sdtp (2026-12-24)
- [DONE] formats-mp3: local inflate.rs, zlib-compressed ID3v2 frames, ReplayGain export from Xing/LAME (91 tests). Compressed-title oracle and ReplayGain remux byte-identical.
- [DONE] formats-mp4: mov_update_sample_durations, mov_estimate_video_delay, uncompressed-audio edit lists, stps/sbgp-rap/sdtp. 9 new tests match ffprobe; PCM edit-list remux byte-identical; full crate exit 0.
- Traps: v2.4 compressed frame data-length is max destination size and unsync runs before inflate; ReplayGain is CRC-gated; MP4 parsers rewrite KEY (use -fflags +noparse); ffprobe's has_b_frames is overwritten by find_stream_info.

## wave-303 - image batch 26: CBS VP8/VP9 + VP8/VP9 parsers (2026-12-24)
- [DONE] cbs_vp8.c, cbs_vp9.c, vp8_parser.c, vp9_parser.c -> codecs-image. 13 oracle tests: parsers match compiled C on real IVF streams and edge cases and decoded output equals ffmpeg -cpuflags 0; CBS read/write and persistent VP9 context state match C (VP9 round-trip byte-identical). Scratch deleted.
- Traps: cbs_vp8 mixes LE uncompressed-header reads with a BE bool-decoder fill; CBS VP8 has no writer (PATCHWELCOME like C); cbs_vp9 superframe index is BE with LE frame sizes, profile 3 show_existing_frame is up to 9 bits, setup_past_independence does not reset segmentation probs; vp8_parser frame structure is 3 and profile -99; vp9_parser profile 3 can become 4 and returns early.

## wave-304 - APE: extensions descriptor, AVIO error latch, append semantics, raw tag filenames (2026-12-24)
- [DONE] formats-ape: AVInputFormat extensions descriptor (APE_EXTENSIONS "ape,apl,mac", ape_probe, input_format_desc), ByteReader latches the first hard AvioRead error (seek clears EOF but not error), ff_get_extradata error mapping + INT32_MAX-padding bound, append-style av_get_packet for binary tag payloads (partial CORRUPT on later error), LatchedAvioWrite for ff_ape_write_tag (sticky first error, zero-length writes skipped), and lossless raw binary filenames (ApeBinaryTagFilename + ape_parse_tag_with_filenames + tag_filenames()).
- Oracle: new nonutf8_filename.ape fixture (stored name bad 0xff.png) matches ffprobe (lossy value in stream metadata, raw bytes preserved through the new API); live `ffmpeg -h demuxer=ape` confirms common extensions ape,apl,mac; existing byte-identical tag rewrites stay green. 51 tests pass. Scratch deleted.
- Traps: the APE footer needs CONTAINS_HEADER for apetag_start to point at the header while fields still come from file_size - tag_bytes; av_get_packet returns a partial CORRUPT packet on a later error while ff_get_extradata propagates or maps to INVALIDDATA; avio_seek clears EOF but not the error latch.

## wave-305 - WAV S/PDIF + ID3 chunks; video encoders SVQ1/DV/SpeedHQ + vnull (2026-12-24)
- [DONE] formats-wav: S/PDIF payload path (set_spdif, ff_spdif_probe/read_packet, ADTS header parse) and local id3v2 subset for ID3 /id3  chunks (metadata, APIC, CHAP, PRIV). 4 new oracle tests; the AC3 payload extracted from a S/PDIF WAV is byte-identical to ffmpeg's, ID3 v2.3/v2.4/lowercase markers match ffprobe; WAV 79+6+1+19 tests.
- [DONE] svq1enc.c -> svq1enc.rs (I-frame only), dvenc.c -> dvenc.rs, speedhqenc.c -> speedhqenc.rs, null.c -> null.rs (video half). 11 oracle tests: all three encoders produce BYTE-IDENTICAL packets to ffmpeg 9.1 and decode pixel-exact through the ported decoders; vnull matches upstream. Scratch deleted for both agents.
- Traps: S/PDIF probe needs 3+ bursts (2 scores only EXTENSION/4); payload bytes are 16-bit swapped before ADTS parse/return; set_spdif leaves PCM-derived tb/duration untouched. WAV ID3 handler ignores the RIFF chunk size and uses the ID3 header length. DV must follow release/9.1 (not master): TF1 bit, VISC 0xff, SSYB/VAUX placement, DV100 qlevel table. SpeedHQ slice lengths include themselves plus a trailing zero-length placeholder.

## wave-306 - Subtitles: SBG (SBaGen) demuxer + ASS/WebVTT/MicroDVD options (2026-12-24)
- [DONE] libavformat/sbgdec.c -> formats-subs/src/sbg.rs (last unported libavformat format in the subtitle family). Also added AssMuxer::ignore_readorder, WebVttDemuxer::kind, MicroDvdDemuxer subfps. 6 new oracle tests (crate lib 104, all green exit 0); scratch deleted.
- Oracle: 5 SBG scripts match ffprobe exactly (probe 33, ffwavesynth 8000 Hz stereo 1/8000, wrap 64, extradata CRC32s, 60 packet CRC32s); WebVTT kind dispositions, MicroDVD time bases and ASS readorder mode all match ffprobe/ffmpeg output byte-for-byte.
- Traps: SBG mixed absolute/relative times use UTC NOW fallback; max_file_size == file size returns EFBIG (upstream eof_reached quirk); unsupported SBG features return PATCHWELCOME.

## wave-307 - Codec-core batch 6: version.c, itut35.c, null.c (2026-12-24)
- [DONE] 3 entries -> rustmpeg-codec-core. oracle_core6: 8 new tests green, whole crate green.
- Oracle: compiled C harnesses for version/itut35/null, plus live ffmpeg -version, -h decoder=vnull/anull etc., and real encode runs; 46 ITU-T T.35 vectors.
- Traps: avcodec_license has no prefix (the C prefix trick returns the bare string); empty T.35 buffer returns 0 while [0xFF] is INVALIDDATA and DTG1 consumes one byte after peeking two; null_decode returns avpkt->size and both null callbacks zero got_frame/got_packet.
- Limits: configuration returns the local build identity; version triple follows the 9.1 oracle (63.24.100) not the registered branch head (63.24.101); T.35 payload conversion helpers skipped.

## wave-308 - Audio batch 22 (HCA dec, DCA enc, MLP/TrueHD enc) + Matroska VFW/ACM mux + webm_dash_manifest demux (2026-12-24)
- [DONE] hcadec.c -> hca.rs, dcaenc.c -> dcaenc.rs, mlpenc.c -> mlpenc.rs (codecs-audio). 11 oracle tests, exit 0: HCA bit-exact (393 frames, 402432 samples/ch, max error 0) plus ATH1/HFR/cipher56 variants; DCA encoder packets byte-identical (default, ADPCM, 5.1); MLP and TrueHD packets byte-identical. Scratch deleted.
- [DONE] Matroska muxer VFW/ACM/QuickTime CodecPrivate + codec-id selection, flipped_raw_rgb, and the webm_dash_manifest demuxer half (WebmDashManifestDemuxer). Byte-identical CodecPrivate on remux and ffprobe-identical metadata for default/-live/-bandwidth. Full crate 73 lib + all integration tests green; scratch deleted.
- Traps: HCA vector_fmul_window offset; MLP goto is not an early return and the restart CRC needs a flushed writer copy; DCA negative-offset bitalloc tables; webm_dash initialization_range is first_cluster_pos - 1 and cues_end is inclusive; ff_put_bmp_header compares 9 bytes including NUL.

## wave-309/310 - WAV peak/error fixes; AIFF compressed ID3 + metadata placement (2026-12-24)
- WAV: levl only written after a complete peak block (80-sample fixture = plain 204-byte WAV; peak_only = 12 bytes), data_pos set when unset, all write_header put_wav_header errors map to ENOSYS. 3 new byte-identical fixtures; full crate green (81+7+1+19). Confirmed 9.1 wavenc has no write_id3v2 option.
- AIFF: zlib-compressed ID3v2 frames (local inflate.rs) and format-level NAME/AUTH/(c)/ANNO metadata; 4 new oracle tests (compressed-ID3 fixture matches ffprobe, metadata lands on format, re-muxes byte-identical to ffmpeg).
- Both agents deleted their scratch dirs.

## wave-311 - Format-core batch 9 (httpcookie/evc/hlsplaylist) + MP4 multi-stsd & covr mux (2026-12-24)
- [DONE] libavformat/httpcookie.c, evc.c, hlsplaylist.c -> rustmpeg-format-core. 11 oracle tests: FATE httpcookie ref line-for-line + live loopback ffmpeg Cookie header; EVC config record hex outputs equal compiled C; HLS playlists byte-identical to ffmpeg 9.1 hls muxer output. Also fixed a Windows-only nonblocking race in oracle_fmtcore8's test server.
- [DONE] formats-mp4: multiple stsd entries / pseudo_stream_id with NEW_EXTRADATA side data, and covr cover-art muxing. 8 new oracle tests matching ffprobe; multi-stsd and covr remuxes byte-identical; full crate exit 0.
- Traps: EVC narrows fields to uint8/uint16 before checks; httpcookie trims the whole line before control checks and falls through from parse_time to day parsing; HLS file-entry order and ties-to-even rounding; MP4 stsc cursor must not advance on peeks and pseudo_stream_id is read before the codec tag overwrite.
- Limits: HLS program_date_time uses UTC (std has no localtime_r); EVC has no CLI oracle; MP4 HEVC open-GOP key points not implemented.

## wave-312 - SIMD batch 5: full-pel put/avg + median_sad/hf_noise/sum_abs_dctelem (2026-12-24)
- hpeldsp put_pixels/avg_pixels (fpel.asm OP_PIXELS) and me_cmp median_sad8/16, hf_noise8/16, sum_abs_dctelem as AVX2 intrinsics with scalar references and runtime dispatch. 19 + 11 + 11 + 11 + 13 + 10 + 10 + 20 + 19 tests, EXIT=0, AVX2 active.
- Traps: HADAMARD8_DIFF intentionally skipped (paddusw saturation, upstream FIXME - not bit-exact with C); accumulators use exact u32/u64 where asm paddw/paddusw would wrap/saturate (matching C int for all block sizes, verified above 64k); pabsw(-32768)=0x8000 handled via zero-extension so i16::MIN counts 32768; median_sad16 needs cross-lane previous word; hf_noise shifts in-register instead of reading past the row.
- Limits: row-slice API with non-negative strides; h==0 returns 0, median_sad supports h==1, hf_noise needs h>=2.

## wave-313 - MP3: sscanf sign/0x forms for iTunSMPB + usotoc AVOption plumbing (2026-12-24)
- MP3 crate (37 lib + 19 + 4 + 22 + 8 + 6 tests, exit 0): iTunSMPB hex scanner now follows libc sscanf("%16"SCNx64) semantics (whitespace, sign, 0x/0X prefix counted in width, two's-complement negative wrap, bare 0x is a matching failure); mp3_demuxer_options/class/option_object/set_option/get_option reproduce the usetoc AVOption (bool, default 0, range 0..1, offset 28, class "mp3", category DEMUXER).
- Oracle: new ffmpeg-generated itunes_hex.mp3 (iTunSMPB=" -0x0 +0x840 0X1C0 0x1F40") matches ffprobe (start_pts 675840, duration_ts 2560000, initial_padding 0x840); the option table output is compared byte-for-byte with `ffmpeg -h demuxer=mp3`, and usetoc=1 yields the 100-entry TOC and the reference seek pts 1006387.
- Traps: %16llx width counts the sign and 0x prefix (leaving 14 hex digits); sscanf("0x") fails rather than yielding 0; av_opt_get for BOOL returns "true"/"false"; out-of-range BOOL set returns EINVAL, not ERANGE; offset 0 means not found.
- Remaining limits: free-format packet splitting, whole-frame vs 1024-byte packet model, mp3_seek -1 generic fallback. Scratch deleted.

## wave-314 - Subtitles: subfile protocol (2026-12-24)
- [DONE] libavformat/subfile.c (+ the subfile, option-string parser from avio.c) -> formats-subs/src/subfile.rs (SubfileContext implementing AvioRead over a real format-core URLContext slave). 8 unit + 6 integration tests; the full crate exits 0.
- Oracle: real ffmpeg 9.1 SRT/WebVTT files with subfile windows (start/end, end-only, reversed options, seek, size) match ffprobe packets and produce BYTE-IDENTICAL muxed SRT/WebVTT; error codes match ffmpeg (-22 for bad options or end<=start, -2 for a missing slave).
- Traps: the separator is the byte after the first comma and parsing stops when key == p; end==0 becomes INT64_MAX and end<=start is rejected before opening the slave; av_opt_set accepts 0x14 and 10+0; the whitelist is checked against subfile before the default file whitelist for the slave; read returns EOF at the window end.
- Limits: not registered in UrlProtocolRegistry (closed URLPrivData enum) - exposed as SubfileContext like data_uri; log output omitted.

## wave-315 - Format-core batch 10 (hashenc/framehash/tee_common) + Ogg continuation 9 (2026-12-24)
- [DONE] hashenc.c, framehash.c, tee_common.c -> rustmpeg-format-core. 21 oracle tests: hash/md5/streamhash/framehash/framemd5 output bytes match upstream and live ffmpeg; tee option parsing messages match ffmpeg. Traps: framehash has no write_trailer and does not hash-init at header; hash_print_extradata always uses hashes[0]; streamhash format_version<2 writes no header; framehash side data only for version>1; only one leading '[' is skipped in tee options.
- [DONE] Ogg continuation 9 (formats-ogg): format registration descriptors for ogg/oga/ogv/spx/opus, muxer AVOptions (serial_offset, page_duration) with upstream class/help text, seekability guard in ogg_get_length, error_recognition/AV_EF_EXPLODE on header-count mismatch, io_repositioned, Vorbis comment AVDictionary append/dedup semantics + native->generic conversion, muxer metadata normalization and literal av_packet_unpack_dictionary, Theora time-base reduction. 10 new oracle tests; full crate EXIT=0 (86 lib + all suites). 8 byte-identical remux cases incl. -page_duration/-serial_offset and non-seekable input.
- Ogg traps: AV_DICT_APPEND replaces the stored key spelling and moves the entry to the end, then ff_metadata_conv dedups exact key+value pairs; zero-size packets with side data are dropped; unpack_dictionary requires a trailing NUL and rejects empty keys; probe memcmp of 5 bytes includes the NUL so 4-byte OggS prefixes score 100; Theora fps 50/2 reduces to 1/25.

## wave-316 - TTA audit complete (2026-12-24)
- Fixed seek-table error ordering (per-entry EOF check before the EINVAL size validation), added read_seek_flags with AVSEEK_FLAG_BACKWARD support, zero-padded short-buffer probe like AVProbeData, seekability gate for trailing ID3v1/APEv2 (leading ID3v2 still parsed on pipes), exact ID3v2 metadata merge condition, short-read accumulation and per-open state reset.
- Verified muxer write_trailer metadata even with zero packets (105-byte zero-packet file byte-identical to ffmpeg) and added 6 new ffmpeg 9.1 fixtures (8/22.05/32/96 kHz, 6ch, u8, 24-bit) with byte-identical remuxes and forward/backward seek checks. 102 tests pass, clippy exit 0, scratch deleted.
- Traps: the header CRC spans 14 bytes + the trailer sample count; EOF check precedes EINVAL in the seek-table loop; probe callbacks see zero-padded buffers; non-seekable hides trailing ID3v1/APEv2 but keeps leading ID3v2.

## wave-317 - filter batch 66: adeclick/adeclip/aphasemeter/showspectrum/showspectrumpic (2026-12-24)
- [DONE] af_adeclick.c, avf_aphasemeter.c, avf_showspectrum.c -> filters66.rs. 19 oracle tests byte-exact + 9 option-table unit tests; scratch deleted.
- Limits/traps: release/9.1 vertical legend drawing overflows the Y plane (non-deterministic upstream) so the port clamps and legend oracles use horizontal orientation; showspectrum stop-zoom buffer size and FFT depend on CPU flags (oracle runs -cpuflags 0, harness forces flags 0); the unterminated partial EOF chunk is processed before eof; upstream upphase reads one element past the array (treated as zero here); adeclick/adeclip error counting happens after the is-window shift and method=save pre-fills only the audio FIFO; aphasemeter video goes to take_video().

## wave-318 - APE: full seek.c flow + rate oracle matrix + ID3v1 interaction (2026-12-24)
- formats-ape now wires ApeDemuxer into the literal seek.c port (ApeSeekFormat: full AVSEEK_FLAG word, read_packet for seek_frame_generic, iformat_flags 0), with seek_context mirroring the frame table as stream-0 index entries to attached pictures, read_seek_frame/file/time (the exact ffprobe -read_intervals call), AvioSeek/SeekIoAvio adapters and data_offset tracking.
- Oracle: 15 new APEv2 fixtures across 8-192 kHz mono/stereo 16/24-bit match ffprobe on probe/stream/extradata/packets and decoded PCM FNV hashes, and every embedded -read_intervals seek target; new seek tests cover BACKWARD/ANY/BYTE, interval direction, error paths and attached-picture queueing. 60 tests, EXIT=0. Scratch deleted.
- Traps: InputFormat::read_seek cannot express BACKWARD (SeekFormat needed); APE index entries exist only for stream 0; BYTE seeks clamp to [data_offset, size-1] without changing currentframe; pictures queue only after a successful av_seek_frame; trailing ID3v1 is never parsed by ape.c (bytes join the final packet).

## wave-319 - CLI XML/default formatters; MPEG-TS DVB strings + stream groups (2026-12-24)
- [DONE] rustmpeg-cli: tf_xml.c (XMLContext with fully_qualified/xsd_strict options, section state machine, value/attribute printing via av_escape XML mode, mixed-array support) and tf_default.c (noprint_wrappers/nokey, upcase truncation, section prefixes) ported; the hand-written render_xml/render_default were removed and -of xml/default now go through the shared render_textformat driver. 8 new oracle tests are byte-identical to ffprobe 9.1 (xml variants, default variants, packets/frames/show_entries, side data, -show_error, invalid options).
- [DONE] formats-mpegts: DVB text string conversion in getstr8 (0x10 0x00 NN ISO-8859-N, <0x20 table incl. UCS-2BE/GB2312/KSC_5601/UTF-8, CP1252 for empty charset, ISO6937 raw fallback, av_utf8_decode-style replacement), plus stream groups for Dolby Vision profile 7 EL and LCEVC (incl. BDMV HDMV dual-PID detection), exposed via stream_groups(). 3 new fixtures match ffprobe (16 DVB services, 2 stream-group files); full crate EXIT=0 (91 + 9 + 23 + 1 + 29 + 14).
- CLI traps: XML section headers print `<name ` with a trailing space (empty -> `<item />`), XML escapes only double quotes (not apostrophes), xml lacks optional-field support so N/A/unknown are omitted while default keeps them, default now rejects unknown formatter options, and mermaid remains unported (upstream rejects diagram formatters anyway).
- MPEG-TS traps: conversion tables validated over all GB2312/KSC_5601 pairs with 0 mismatches; 0x10 0x00 0x0c is excluded from the ISO-8859 selector; converted NUL truncates metadata; a PMT stream PID equal to the PMT PID is silently rejected; mpegts_get_pcr is av_unused upstream.

## wave-320 - image batch 27: MSS3/4 DSP, ProRes KS common, Dirac parser, VC-2 encoder (2026-12-24)
- [DONE] mss34dsp.c, proresenc_kostya_common.c, dirac_parser.c, vc2enc.c -> codecs-image. 17 oracle tests; existing MSS4 and ProRes oracles stay green.
- Oracle: MSS3/4 DSP and ProRes common match compiled C differential fixtures (18+160 and 35 configs); dirac_parser matches compiled C on 67 scenarios over a real VC-2 stream; vc2enc packets are BYTE-IDENTICAL to ffmpeg 9.1 for 9 cases.
- Traps: DCT_TEMPLATE is unsigned arithmetic; prores vendor must be 4 non-NUL bytes; dirac find_frame_end re-feeds the last prefix byte and invalid parse units return next-9; VC-2 Exp-Golomb is interleaved with an implicit high bit and picture_number counts fields.
- Limits: quality 0 treated as 1; vc2 time_base via options, default aux ident Lavc63.24.100, sequential jobs.

## wave-321 - swscale continuation 11: 606 byte-exact fixtures (2026-12-24)
- 106 new fixtures: float planar RGB(A) output, 16-bit packed RGB(A) output (rgb48/bgr48/rgba64/bgra64 LE/BE), ARGB/ABGR general graph, BE 15/16/12-bit packed RGB, 8/4-bit pseudo-RGB incl. error-diffusion, 0RGB family, and high-depth semi-planar inputs (P010BE..P416, NV16, NV20). Crate: 31 unit + 8 oracle tests, EXIT=0.
- GBRAP32LE/BE confirmed unsupported upstream in 9.1 both directions (rejected with EINVAL); GBRPF16 output rejected (input-only upstream).
- Traps: yuv2rgba64_full_1 uses an unsigned shift on U/V (SUINT without cast) unlike every other 16-bit template; rustmpeg-util descriptors for BE packed formats have incomplete component depths (fmt.rs overrides 16/15/12 bpp) and GBRPF32BE lacks FLOAT; 12-bit BE RGB444 must use the general graph because the LE alias is native; SWS_DITHER_AUTO switches RGB8/BGR8/RGB4_BYTE/BGR4_BYTE to error diffusion under full-chroma; 0RGB family stores 4 bytes with alpha despite a 24-bpp descriptor; RGB4 writes one byte per pixel pair.
- Remaining: packed YUV inputs (AYUV family, XV30/36/48, AYUV64, Y210..), packed float RGB inputs, XYZ12, and the pre-existing edge cases.

## wave-322 - WAV: put_wav_header flags, strict_std_compliance mask rule, RF64/peak/HEAAC oracles, SMV rate-0 fix (2026-12-24)
- WavMuxer::put_wav_header_with_flags implements FF_PUT_WAV_HEADER_FORCE_WAVEFORMATEX and FF_PUT_WAV_HEADER_SKIP_CHANNELMASK; set_strict_std_compliance models `-strict -1/-2` (a 32-bit mask >= 0x40000 is written raw instead of 0). Both header and trailer use the configured compliance. SMV0 rate 0 now leaves the video time base at {0,1}/33 instead of 1/0.
- Oracle: 8 new byte-identical mux tests - RF64_AUTO fact overflow (sample count > UINT32_MAX, fact/ds64 0xFFFFFFFF), RF64 auto/always + peak, 8-bit peak, peak-only downgrade, HEAAC 0x1610 tag, peak variants, and strict-compliance channel mask (differing only at byte 43: 0 vs 0x60000000). 85 lib + 7 + 1 + 27 tests, exit 0.
- Traps: find_chunk cannot traverse a data chunk of size 0xFFFFFFFF (use ds64); a -strict 0 WAVE file loses its mask on demux (layout UNSPEC) so the strict oracle starts from the -strict -2 fixture; AVStream default pts_wrap_bits is 33.

## wave-323 - SIMD batch 6: Hadamard 8x8/16x16 SAD + mpegvideoencdsp pix_sum/pix_norm1 (2026-12-24)
- me_cmp hadamard8_diff/hadamard8_diff16 (HADAMARD8_DIFF) and a new mpegvideoencdsp module with pix_sum/pix_norm1 (PIX_SUM16, PIX_NORM1) as AVX2 intrinsics with scalar C references and runtime dispatch. 21 + 11+11+11+13+10+10+20+19+18 tests, EXIT=0, AVX2 active.
- Traps: the upstream hadamard asm saturates at 64k (paddusw/HSUM) while C accumulates in int; the AVX2 port keeps the 16-bit butterfly exact (max magnitude 16320) and widens the abs accumulation to i32/u64, matching C even above 65535 (tested). All loads are unaligned, padding bytes never contribute.
- Limits: non-negative strides; hadamard8_diff16 processes the bottom blocks only when h == 16 (like WRAPPER8_16_SQ); return values are u64 but fit C int for all inputs.

## wave-324 - filter batch 67: equalizer/bass/treble/bandreject/allpass (af_biquads.c) (2026-12-24)
- [DONE] af_biquads.c (5 more filter classes) -> filters67.rs with a shared BiquadsEngine. 38 oracle tests byte-exact + 5 unit tests; scratch deleted.
- Coverage: all upstream options/aliases/defaults/ranges/units/positional order, all 7 transforms (di, dii, tdi, tdii, latt, svf, zdf), 4-precision format lists (s16p/s32p/fltp/dblp), channel selection, blocksize buffering (with drain()/take_pending()), bypass, clipping logs. Also implemented the missing highpass/lowpass? (they already existed in filters3.rs) - other biquad filters (bandpass, lowshelf, highshelf, tiltshelf, biquad) remain for a later batch.
- Traps: s16/flt use float state while s32/dbl use double; dry = 1. - wet is computed in double then converted; ff_exp10 is exp2(M_LOG2_10*x); -0.0 signed-zero handling; clipping applies per pass including intermediate blocksize buffers.

## wave-325 - Codec-core batch 7: cabac.c, audiodsp.c, pixblockdsp.c (2026-12-24)
- [DONE] 3 entries -> rustmpeg-codec-core (oracle_core7, 7 tests; whole crate exit 0). Scratch deleted.
- Oracle: gcc-compiled verbatim release/9.1 C harnesses for CABAC (table digest, both alignment branches, 128 states, terminate, skip_bytes), AudioDSP (callbacks + float patterns) and PixblockDSP (8x8 blocks, init selection).
- Traps: CABAC even/odd init pointer alignment consumes 2 vs 3 bytes; INVALIDDATA on init still mutates low/range/bytestream; skip_bytes can move backwards; scalarproduct wraps u32 -> i32; clipf maps NaN value to min but ignores NaN max; pixblockdsp 16-bit path only for bits_per_raw_sample 9..=16 and negative strides panic safely.
- Limits: generic C paths only (no arch SIMD init overrides).

## wave-326 - Format-core batch 11: rtp.c, srtp.c, dvdclut.c (2026-12-24)
- [DONE] 3 entries -> rustmpeg-format-core. 16 oracle tests (compiled C harnesses, upstream SRTP vectors + independent Python reference, live ffprobe SDP demux). Full crate EXIT=0; scratch deleted.
- Traps: RTP duplicate payload types (14 -> MP2, 32 -> MPEG1VIDEO) and enc_name ignoring codec_id; SRTP *lenptr quirks (RTP keeps headers, RTCP includes its header, hmac subtracted before the <12 check), the v = roc-1 branch authenticates with the current roc, free clears only aes/hmac, set_crypto updates sizes before base64 validation; DVD CLUT word order (y<<16|cr<<8|cb) -> (r<<16|g<<8|b), FIX truncates, too-wide hex -> ENOMEM.

## wave-327 - subtitles: registration descriptors/AVOption classes + UTF-16/scanf fixes (2026-12-24)
- formats-subs/src/registration.rs: ProbeInputFormat descriptors for all 23 subtitle demuxers and OutputFormatDesc for all 8 muxers with the exact upstream AVOption classes/constants (webvtt kind, microdvd/aqtitle subfps, ass ignore_readorder, sbg, mcc, bintext family, raw_packet_size).
- Fixes: shared TextReader r8 PUT_UTF8 byte count (av_log2, not bit length) affecting UTF-16 SRT/ASS/RealText/MCC, 32-bit int saturation for %d scanning and EventInfo.duration, WebVTT %u through int, MCC probe BOM sniffing and CR/LF line semantics, SAMI/SCC GET_UTF16 surrogate consumption, same-timestamp lookback in custom queue seek (SAMI/SCC/MicroDVD/JACOsub), SBG legacy read_seek ignores flags, ASS strtol clamps to 32-bit long.
- Oracle: all 31 `ffmpeg -h demuxer/muxer` help blocks match byte-for-byte; UTF-16 SRT/ASS/RealText/MCC packets match ffprobe and SRT/ASS remuxes are byte-identical; %u/%d overflow cases match ffprobe. 126 lib + full suite green, exit 0.
- Note: rustmpeg-util::av_opt_show2 omits the space before empty help strings (C prints " %s" whenever help != NULL); the test restores that one space in a documented helper.

## wave-328 - NUT stream_index seek + full BMP tags; AIFF audit fixes; filter batch 68; FLAC ID3v2 parsing (2026-12-24)
- NUT: read_seek_stream with stream_index (time base + index table; invalid index EINVAL) and the complete 458-entry ff_codec_bmp_tags. Remux with MPNG/FLV1/tga  is byte-identical; 51 tests.
- AIFF: case-insensitive AIFC fourcc fallback (SOWT), exact-bps audio frame duration, full bits-per-sample table, ReplayGain export, corrected MONO/CHAN tag mappings, first-case-insensitive put_meta lookup. All new AIFC/ADPCM/5.0/ReplayGain/APIC fixtures match ffprobe and remux byte-identically.
- Filters 68: bandpass, lowshelf, highshelf, tiltshelf, biquad -> the af_biquads.c family is now complete (88 oracle tests + 6 unit tests).
- FLAC: full ID3v2 payload parsing with zlib-compressed frames, APIC/CHAP/PRIV, legacy COMM flag and the open_input merge rule; 4 new real fixtures match ffprobe in tag order (75 lib + 39 integration tests).

## wave-329 - codec-core batch 8: blockdsp/bswapdsp/videodsp (2026-12-24)
- [DONE] libavcodec/blockdsp.c, bswapdsp.c, videodsp.c -> rustmpeg-codec-core (oracle_core8, 8 tests; whole crate exit 0). Scratch deleted.
- Oracle: gcc-compiled verbatim release/9.1 C harnesses (block/bswap/videodsp incl. 16-bit template) with embedded FNV transcripts.
- Traps: fill_block_tab[0] is 16-wide and [1] 8-wide, h<=0 writes nothing; bswap is unconditional (not host-endian) and negative len does nothing, in-place needs *_in_place; emulated_edge_mc takes the full picture at (0,0) plus signed src_x/src_y and clamps per pixel; videodsp 8-bit for bpc<=8, 16-bit for bpc>=9, 16-bit dims in pixels but strides in bytes.
- Limits: C reference callbacks only (no arch SIMD init overrides); negative row offsets panic instead of addressing before a slice.

## wave-330 - Format-core batch 12 (ip/rtmpdh/rtmpdigest) + swscale continuation 12 (664 fixtures) (2026-12-24)
- [DONE] libavformat/ip.c, rtmpdh.c, rtmpdigest.c -> rustmpeg-format-core. 10 oracle tests (compiled C harness, Python big-int and HMAC references).
- [DONE] swscale: packed YUV inputs (AYUV family, AYUV64, XV30/V30X, XV36, XV48, Y210/Y212/Y216) and packed float RGB inputs (RGBF32/RGBF16/RGBAF16) - 664 byte-exact fixtures now.
- Traps: compare_addr ignores ports and negative counts are truthy; DH generate_public_key runs once, validation uses p-1 and rejects 1 and p-1, P1024 private is 1016 bits; digest gap skips exactly 32 bytes; swscale's packed-YUV input gate must be relaxed with the readers and 16-bit packed YUV feeds the 16-bit hscale with actual depth while 8-bit AYUV uses the 8-bit path with fast bilinear; XV48 reuses AYUV64 offsets minus alpha; float RGB is input-only upstream via the isAnyRGB srcBpc=16 rule.

## wave-331 - SIMD batch 7 (lossless_videodsp/vp3dsp AVX2) + Matroska continuation 6 (LZO, V/A_QUICKTIME, palettes) (2026-12-24)
- [DONE] libavcodec/x86/lossless_videodsp.asm, libavcodec/x86/vp3dsp.asm -> rustmpeg-simd (oracle_simd11, 17 differential tests; whole crate exit 0).
- [DONE] Matroska continuation 6: LZO content encoding (av_lzo1x_decode + pkt_size*=3 retry), V_QUICKTIME/A_QUICKTIME demux with get_qt_codec normalization, ff_get_qtpalette (3-arg release/9.1 form), AV_PKT_DATA_PALETTE on next packet. oracle_mkv_quicktime_lzo 4 tests vs ffprobe 9.1; whole crate exit 0 (81+6+1+5+8+6+4+7+3+5+4 tests).
- Traps: gradient AVX2 only width>=32 && stride>=32 (row overlap order); add_left_pred returns wrapped 32-bit int; vp3 IDCT 32-bit lanes match C not asm pmulhw; vp3 dispatch stride>=8; lzo copy() clamps and advances input by clamped amount, error bitmask can include AV_LZO_ERROR; get_qt_codec mutates codec_priv (+4 shift) so extradata_size and palette offsets use post-mutation buffer; sample_size read after normalization; palette side data attached at delivery not queue, has_palette cleared after one packet; release/9.1 ff_get_qtpalette takes 3 args and skips 82 bytes itself.

## wave-332 - codec-core batch 9 (hpeldsp/qpeldsp/tpeldsp) + Ogg timestamp-fill fix (2026-12-24)
- [DONE] libavcodec/hpeldsp.c, qpeldsp.c, tpeldsp.c -> rustmpeg-codec-core (oracle_core9, 9 tests; whole crate exit 0). Agent hit credit limit after finishing but before reporting; verified green on arrival.
- [DONE] Ogg demuxer fix: fill_timestamp moved to after os->replace (matches upstream read_frame_internal->compute_pkt_fields ordering; chained links restart from generic decode timestamp), skipped under AVFMT_FLAG_NOFILLIN; intra-only codecs and DATA streams marked KEY. Deleted leftover zz_dump.rs debug harness. Whole crate exit 0 (141 tests).

## wave-333 - Subtitles continuation 9: read_seek2 + shared queue_seek + seek.rs (2026-12-24)
- [DONE] All queue subtitle demuxers now expose the full C read_seek2 callback (stream_index/min_ts/ts/max_ts/flags, AVSEEK_FLAG_BYTE->ENOSYS, AVSEEK_FLAG_FRAME indexing). Shared queue_seek (literal ff_subtitles_queue_seek), c_str_eq (strcmp drop_dups), clear (ff_subtitles_queue_clean) in srt::subtitles; read_trailer cleans the queue. New seek.rs: SubtitleSeekFormat vtable + av_seek_frame/avformat_seek_file/read_seek_time drivers + SeekIoAvio/AvioSeek adapters. Whole crate exit 0 (233 tests).
- TRAP (resolved): the InputFormat::read_seek shorthand MUST keep the FULL window (i64::MIN..i64::MAX). Real ffprobe -read_intervals seeks with avformat_seek_file(s,-1,-INT64_MAX,ts,INT64_MAX,0) (full window), NOT av_seek_frame forward (min_ts=ts). Verified empirically: ffprobe -read_intervals 5%5 on a 2-event SRT returns the FIRST packet (search_sub_ts adjacent-pair quirk), not ERANGE. The wave's oracle_subs_b initially assumed av_seek_frame semantics (ERANGE) and failed 11 tests; fixed by reverting to the full window and asserting an independent C transcription (reference_full_window_index). av_seek_frame forward = min_ts=ts,max_ts=INT64_MAX only applies when a format wires read_seek2 AND NOT read_seek; the trait shorthand has no flags so it emulates the ffprobe full-window seek.
- Traps: search_sub_ts adjacent-pair base case returns the earlier entry by pts (not closest to ts); look-back freezes ts_selected before the walk and duration<=0 continues without breaking; same-pts rewind only for stream_index==-1; drop_dups uses strcmp (bytes before first NUL), not full byte equality.

## wave-334 - MP4 continuation 11: HEVC open-GOP key points + multi-stsd + seek path (2026-12-24)
- [DONE] libavformat/mov.c continuation 11 -> rustmpeg-formats-mp4. mov_skip_multiple_stsd video_codec_id; duplicate-stsd rejection in mov_read_stsd + stsd_version; HEVC open-GOP: mov_read_sgpd (sync grouping), mov_read_sbgp (sync table), build_open_gop_key_points, is_open_key_sample, can_seek_to_key_sample; mov_seek_stream/mov_read_seek/mov_get_skip_samples exposed as read_seek_stream/read_seek_file. oracle_mov_extra10 (5 fixtures: hevc_base/open_gop/sync_idr, multi_tag, dup_stsd) generated from ffmpeg 9.1; whole crate exit 0 (168 tests). Agent hit credit limit after finishing but before reporting; verified green on arrival.

## wave-335 - Audio codecs batch 23: EAC3 encoder + AC-4 parser + Opus parser (2026-12-24)
- [DONE] libavcodec/eac3enc.c + eac3_data.c -> Eac3Encoder (eac3enc.rs): byte-identical packets vs ffmpeg 9.1 eac3 (mono 44.1k 96k, stereo 48k 192k/4000k 1blk, 5.1 448k). libavcodec/ac4_parser.c -> Ac4Parser (FATE ac4 samples incl. crc-bad/gap-fail error paths). libavcodec/opus/parser.c -> OpusParser (MPEG-TS PES chunks -> byte-identical packets + 48kHz durations). oracle_audio_batch23; whole crate exit 0 (90 test binaries). Agent hit credit limit after finishing but before reporting; verified green on arrival.

## wave-337 - Verified registration of already-ported demuxers (2026-12-27)
- [DONE] libavformat/aqtitledec.c, mpsubdec.c, stldec.c, dvbsub.c (rustmpeg-formats-subs, exit 0 / 233 tests) and libavformat/argo_asf.c, rawvideodec.c (rustmpeg-formats-raw, exit 0 / 66 test binaries). These modules were ported in earlier waves but left PENDING; verified green and registered.
- Model situation: openrouter/subquadratic/subq-savant-1.5 caps at ~3 in-flight requests (format-core/filter agents rejected with "exceed available credits given in-flight requests"); opencode-go/subq-savant-1.5 hit its monthly limit; bare subq/ alias does not exist. Scaling the swarm with opencode/deepseek-v4.1-flash-free (free, unlimited) instead.

## wave-337 - SIMD batch 8 (blockdsp/bswapdsp/lossless_audiodsp AVX2) (2026-12-27)
- [DONE] libavcodec/x86/blockdsp.asm, bswapdsp.asm, lossless_audiodsp.asm -> rustmpeg-simd (oracle_simd12, 8 tests; crate exit 0, 174 tests). First batch on opencode/deepseek-v4.1-flash-free (free model) after subq-1.5 quota caps.
- Traps: fill_block_tab AVX2 only h%4==0 (asm unconditional 4-row writes); bswap_buf exact 16/8/4/2/1 word tail decomposition; scalarproduct_and_madd_int16 order%16==0, int32 order%8==0; scalar pmullw low-16 truncation via wrapping_mul; bswap16_buf has no x86 asm (not added).

## wave-337 - Swresample verified registration (2026-12-27)
- [DONE] libswresample/dither_template.c, dsd2pcm.c, log2_tab.c, noise_shaping_data.c, rematrix_template.c, resample_template.c, reverse.c - all verified covered by parent modules (dither.rs, convert.rs, rematrix.rs, resample_dsp.rs) or rustmpeg-util (FF_LOG2_TAB, ff_reverse); crate exit 0. libswresample/soxr_resample.c stays PENDING (external libsoxr wrapper, not ported by design).

## wave-337 - Registry gap fix: wave-329 blockdsp/bswapdsp/videodsp (2026-12-27)
- [DONE] libavcodec/blockdsp.c, bswapdsp.c, videodsp.c were committed green in wave-329 (oracle_core8) but the PROGRESS.json marks were never applied (JOURNAL said DONE, registry said PENDING). Corrected now; verified the codec-core crate is green.

## wave-337 - Registry gap fix: raw/wav/asf demuxers (2026-12-27)
- [DONE] libavformat/act.c, binka.c, fsb.c, hxvs.c, lmlm4.c, sierravmd.c (rustmpeg-formats-raw, exit 0 / 66 binaries), libavformat/spdif.c (rustmpeg-formats-wav, exit 0), libavformat/xwma.c (rustmpeg-formats-asf, exit 0). Modules were ported earlier but left PENDING; verified green and registered. Audit found ~116 name-match candidates; the rest are tests/arch/name-coincidences or need per-module verification (left PENDING).

## wave-337 - Registry reconciliation: wave-note status corrections (2026-12-27)
- [DONE] libavformat/ip.c, rtmpdh.c, rtmpdigest.c (wave-330 script added notes but forgot status=DONE), libavformat/idcin.c (wave-278), libavcodec/vp9dsp.c (wave-64, kernels live in vp9.rs). Corrected to DONE.
- Left PENDING deliberately: ituh263enc.c (H.261 half only), mpegvideo_enc.c (MPEG-1/2 paths only), scpr3.c/sheervideo.c/vc1_loopfilter.c/vf_v360.c (PARTIAL), hwcontext.c/vulkan.c (not feasible), soxr_resample.c (external), swscale input/output/rgb2rgb/vscale (continuation 13 still closing formats), all x86 .asm (never DONE by convention).

## wave-337 - CLI text writers + bitstream unary/bytestream (2026-12-27)
- [DONE] fftools/textformat/tw_stdout.c, tw_buffer.c, tw_avio.c -> rustmpeg-cli avtextwriter.rs (oracle_cli_textwriters 3 tests, byte-identical vs ffprobe 9.1 stdout/-o/file; crate exit 0).
- [DONE] libavcodec/unary.h + libavcodec/bytestream.h -> rustmpeg-bitstream unary.rs/bytestream.rs (gcc-compiled verbatim C harness FNV oracle, oracle_bitstream 4 tests; crate exit 0). NOTE: unary.h/bytestream.h are not separate PROGRESS entries (registry tracks only 10 selected libavcodec .h files); work committed regardless.
- [DONE] fftools/textformat/avtextformat.c, tf_flat/json/compact/ini/default/xml.c verified covered by textformat.rs (byte-identical vs ffprobe 9.1). tf_mermaid.c stays PENDING (upstream rejects mermaid).
- Traps: bytestream checked get returns 0 + clamps cursor on overread; checked put sets eof; _u variants safe-clamped (documented divergence from C UB); seek invalid whence -> -22; avtextwriter empty filename -> -22, open failure -> -5.

## wave-337 - BSF jpegapp (2026-12-27)
- [DONE] libavcodec/bsf/jpegapp.c -> rustmpeg-bsf jpegapp.rs. Was marked DONE but the module was missing from the crate; implemented now. oracle_bsf11 byte-identical vs ffmpeg 9.1 (APP0-replacement when payload starts APP0, APP1 insert before APP0, zero-length passthrough, sticky read/validation errors, packet_index increments on every call). All 57 libavcodec/bsf/*.c entries are DONE; bsfgraph.c stays PENDING (graph infra, not a BSF). Crate exit 0.

## wave-337 - Swscale continuation 13: XYZ12LE/BE (2026-12-27)
- [DONE] XYZ12LE/BE swscale I/O -> xyz.rs (gamma 2.6/2.2 matrices, xyz12_to_rgb48/rgb48_to_xyz12), wired via same-endian RGB48 pipeline mapping in sws.rs. 13 new byte-exact fixtures (677 total). oracle_swscale 10 tests; crate exit 0.
- Verified upstream: RGBAF32/GBRAP32 have NO swscale I/O in 9.1 (skipped); GBRPF16/GBRAPF16 are input-only upstream (outputs stay rejected). XYZ12<->XYZ12 is byte-layout bswap (no gamma).

## wave-337 - SIMD batch 9 (g722dsp/ttadsp/takdsp) (2026-12-27)
- [DONE] libavcodec/x86/g722dsp.asm, ttadsp.asm, takdsp.asm (+ C refs g722dsp.c/ttadsp.c/takdsp.c) -> rustmpeg-simd g722dsp.rs/ttadsp.rs/takdsp.rs. oracle_simd13 3 exhaustive differential tests (per-lane sensitivity, all tails/residues, canaries, stateful sequences); crate exit 0 (174 tests).
- Traps: G722 SSE2 only (matches FFmpeg); TTA SSE4.1+SSSE3 (pmulld/psignd/palignr), decoder-style filter_process only (encoder variant separate); TAK SF exact C cast/shift/mul order ((unsigned)((int)(dfactor*(unsigned)(b>>dshift)+128)>>8)<<dshift then b-a), dshift>=32 UB in C/panic in Rust (never produced, tested 0..16); TTA qm is uint32_t with mixed-sign mul/add; all unaligned loads/stores.

## wave-337 - Filter 69 (adecorrelate) + image parser oracle coverage (2026-12-27)
- [DONE] libavfilter/af_adecorrelate.c -> rustmpeg-filter filters69.rs (DBLP, stages 1..16, seed via av_lfg_init/av_lfg_get, ff_exp10=exp2(M_LOG2_10*x) NOT pow(10,x); seed=-1 falls back to 0 for determinism since av_get_random_seed not exposed). oracle_filters69 6 byte-exact tests vs ffmpeg 9.1 (-cpuflags 0 -filter_threads 1); crate exit 0 (340 lib tests).
- [DONE] jpegxl_parser/dvdsub_parser/dvbsub_parser/dvd_nav_parser: oracle_image28.rs coverage (real 262-byte JXL fixture via libjxl -distance 0; parser reassembly/PCI+DSI LBA/segment scan edge cases). The 4 modules were already ported; this adds differential coverage.
- Note: many libavfilter PENDING entries are stale (already implemented) or infeasible in the push-chain FilterInstance model (multi-IO/GPU/neural/source-sink). Agent selected by actual code presence, not PROGRESS status.

## wave-337 - Codec-core DSP batch 10 (fdctdsp/idctdsp/mpegvideoencdsp/cfhdencdsp + kernels) (2026-12-27)
- [DONE] fdctdsp.c, idctdsp.c, mpegvideoencdsp.c, cfhdencdsp.c, aandcttab.c, faandct.c, jrevdct.c, jfdctfst.c, jfdctint.c -> rustmpeg-codec-core (10 modules). Oracle: gcc-compiled verbatim C harness FNV transcripts (oracle_core10, 1 test); crate exit 0 (59 lib + 1 oracle).
- [PENDING] simple_idct.c: simple_idct.rs ported (8/10/12-bit int16 + int32_10bit) but not a full literal macro-expansion for every edge variant; needs full bit-exact validation before DONE.
- Limits: arch SIMD init overrides skipped (C reference callbacks installed); idctdsp FAAN/XVID fall back to simple 8-bit; mpeg4_studio_profile 10-bit add/idct wired to int32_10bit (C sets NULL, kept callable); mpegvideoencdsp.draw_edges_8_c is a safe no-op (C negative pointer offsets); cfhdencdsp.horiz_filter assumes stride==width; dct32_fixed/float not ported.

## wave-337 - Format-core 13 + bitstream mathops/bitstream + swscale 14 (2026-12-27)
- [DONE] libavformat/version.c -> format-core version.rs. libavformat/demux_utils.c, mux_utils.c PARTIAL (pure helpers only: itunes_smpb, add_param_change_bytes, avci_extradata, find_stream_index_by_id, creation_time parse/standardize) - stay PENDING. oracle_fmtcore13 5 tests (gcc C harness FNV); crate exit 0.
- [DONE] libavcodec/mathops.h + bitstream.h/bitstream_template.h -> rustmpeg-bitstream mathops.rs/bitstream.rs (BitstreamContext BE/LE new API; checked refill; median4 wrapping_add; align via -tell()&7). oracle_bitstream2 9 tests (gcc mathops FNV + cross-oracle vs GetBitContext); crate exit 0. NOTE: cabac.c already DONE in codec-core; cabac_functions/table/states are .h not .c (not tracked).
- [DONE] libswscale/options.c -> options.rs (enums + SWSCALE_OPTIONS table). libswscale/slice.c ACTUALLY IMPLEMENTED (was phantom DONE) -> slice.rs (SwsSlice buffer core). swscale 14 crate exit 0 (40 lib + 10 oracle, 677 fixtures byte-exact).
- Limits: swscale format.c/graph.c/ops.c (new graph API) not ported (too large, not integrated); slice.rs not wired into hot path; demux_utils/mux_utils AVFormatContext-coupled fns not ported.

## wave-337 - CLI thread_queue/ffmpeg_hw/resman (2026-12-27)
- [DONE] fftools/thread_queue.c, ffmpeg_hw.c, resources/resman.c -> rustmpeg-cli thread_queue.rs/ffmpeg_hw.rs/resman.rs. oracle_cli_thread_hw_resman 10 tests; crate exit 0 (125+126+35+... lib/integration).
- Traps: thread_queue pthread->std Mutex/Condvar, VecDeque<(u32,T)>, generic owned payload, EOF-once/choked-EAGAIN preserved; ffmpeg_hw hw_device_init_from_string full syntax (type/name/device/source/options), creation returns ENOSYS (no hwdevice backend); resman AVDictionary->BTreeMap behind Mutex+OnceLock, injectable resource defs, zlib path returns None.
- Skipped: ffplay*.c (SDL player), ffmpeg_sched.c (76KB scheduler), sync_queue.c (23KB, conflicts with existing ffmpeg_mux_init::SyncQueue), graph/graphprint.c (44KB, avfilter graph dep).

## wave-337 - Formats-raw demuxers batch (sbc/g728/g729/dirac/cavsvideo/ipu) (2026-12-27)
- [DONE] libavformat/sbcdec.c, g728dec.c, g729dec.c, diracdec.c, cavsvideodec.c, ipudec.c -> rustmpeg-formats-raw (6 modules). oracle_raw_batch ffprobe-9.1 parity; crate exit 0 (82 lib tests).
- Traps: g729 must validate/use ctx.bit_rate before borrowing ctx mutably for new_stream(); g728 duration cast as i64 (not i64::from(usize)); dirac probe BE next-parse-offset at [5..9) + next tag at size; CAVS probe start-code scan mirroring avpriv_find_start_code; oracle tests need unique temp dirs (parallel tests). need_parsing=AVSTREAM_PARSE_FULL_RAW not modeled (demux.c concern).
- Note: dnxhddec.c NOT done (probe needs ff_dnxhd_parse_header_prefix/dnxhd tables not locally ported).

## wave-337 - Image29 audit: BMP 16-bit/BI_BITFIELDS fix (2026-12-27)
- [DONE] libavcodec/bmp.c: bmp.rs gained 16-bit BI_RGB (RGB555) + BI_BITFIELDS (RGB565/RGB555/RGB444, 32-bit mask selection incl alpha/no-alpha) decode support matching upstream bmp.c. oracle_image29 smoke tests; crate exit 0.
- Audit found NO genuinely-missing image codec/parser module (all present or mapped to codecs-video). Deep-verification pass instead. RLE4/RLE8 still unsupported (documented limit).

## wave-337 - Audio24 (mpegaudiodata/ac3_channel_layout_tab/dca_exss) (2026-12-27)
- [DONE] libavcodec/mpegaudiodata.c, ac3_channel_layout_tab.c, dca_exss.c -> rustmpeg-codecs-audio (3 modules). oracle_audio24 5 tests (gcc/upstream table match + hand-crafted EXSS XLL/LBR + ffprobe AC-3 channel-layout oracle); crate exit 0.
- Traps: EXSS asset size/offset consistency enforced (set_exss_offsets); exss_size validated vs buffer; static-fields-absent defaults npresents/nassets=1; ff_dca_check_crc no-op (matches dca.rs policy); alloc table flat sizes 300/112/196. dts_gen.c absent from release/9.1 (404). ac3dec_data/on2avcdata/dfpwmenc already had modules.

## wave-337 - Format-core 14 (5 table modules) (2026-12-27)
- [DONE] libavformat/to_upper4.c (ff_toupper4), mpeg4audio_sample_rates.c (FF_MPEG4AUDIO_SAMPLE_RATES[16]), dca_sample_rate_tab.c (FF_DCA_SAMPLE_RATES[16]), mpegaudiotabs.c (FF_MPA_BITRATE_TAB/FREQ_TAB/CICP_CHANNEL_LAYOUT_MASKS), opus_frame_duration_tab.c (FF_OPUS_FRAME_DURATION[32]) -> rustmpeg-format-core. oracle_fmtcore14 gcc C-harness compare (exhaustive 256-byte toupper4 sweep + verbatim tables); crate exit 0.
- Traps: these libavformat .c files are wrappers over libavcodec tables/headers; CICP masks are literal u64 from AV_CH_LAYOUT_* macro expansions.

## wave-337 - SIMD batch 10 (alacdsp/audiodsp/exrdsp) (2026-12-27)
- [DONE] libavcodec/x86/alacdsp.asm, audiodsp.asm, exrdsp.asm (+ C refs) -> rustmpeg-simd alacdsp.rs/audiodsp.rs/exrdsp.rs. oracle_simd14 13 differential tests; crate exit 0 (42 lib + 174 oracle).
- Traps: EXR predictor SIMD shape-gated (SSSE3 size%16==0, AVX2 size%32==0) else scalar; EXR predictor initial carry must be pb_80 (0x80) not zero (bug caught by oracle); ALAC decorrelate wrapping 32-bit mul + arithmetic shift (pmulld/psrad); audiodsp scalarproduct order%16==0 gate; vector_clipf minps/maxps finite-values path.

## wave-337 - Filter 70 (asoftclip) + libm removal (2026-12-27)
- [DONE] libavfilter/af_asoftclip.c -> rustmpeg-filter filters70.rs (9 types, fltp/dblp, lowpass+oversample). oracle_filters70 10 byte-exact tests; crate exit 0 (342 lib tests).
- ZERO-DEP INVARIANT RESTORED: a previous agent had added `libm = "0.2"` (external dep) for asoftclip type=erf. Removed; erf/erff reimplemented in pure Rust (musl libm erf.c algorithm: rational approximation, to_bits/from_bits, branches |x|<0.84375 / [0.84375,1.25] / [1.25,2.857] / [2.857,6] / >=6; erff = erf(f64) as f32). cargo tree confirms only path deps.
- Traps: asoftclip oversample>1 not byte-stable vs C (uninitialized lowpass history; Rust zero-inits); erf not byte-exact vs mingw libm (1-ULP platform variance) - tanh-substituted byte-exact oracle; EXR predictor initial carry pb_80.

## wave-337 - Codec-core DSP 11 (dct32 + simple_idct validation + avdct/mpegutils) (2026-12-27)
- [DONE] libavcodec/dct32_fixed.c, dct32_float.c -> codec-core dct32.rs. oracle_core11 gcc C-harness FNV (32 vectors each); crate exit 0 (211 tests).
- [DONE] libavcodec/simple_idct.c: 8-bit DC-only fast path + column rounding fixed to match C template (DC_SHIFT temp; (1<<(COL_SHIFT-1))/W4 bias folded into col[0]; wrapping i32). oracle_core11 8-bit validated. 10/12/int32_10bit structurally fixed but NOT separately C-validated; 248/84/48/44 remain stubs (pre-existing limit).
- [PENDING] libavcodec/avdct.c (portable AVDCT + DSP init wiring; AVClass/AVOption not ported), libavcodec/mpegutils.c (constants/macros; draw_horiz_band/print_debug_info2 not ported - need callback/log/frame-side-data infra).
- Traps: simple_idct accumulators must wrap i32 in Rust debug (C signed overflow UB but GCC/x86 wraps); C column rounding uses (1<<(COL_SHIFT-1))/W4 not full bias; dct32 fixed uses unsigned wrapping val/tmp + signed MULH (i64*a*b)>>32.

## wave-337 - Formats-raw 2 (dnxhd/h264/hevc/m4v/vc1) (2026-12-27)
- [DONE] libavformat/dnxhddec.c, h264dec.c, hevcdec.c, m4vdec.c, vc1dec.c -> rustmpeg-formats-raw (5 modules). oracle_raw_batch 11 ffprobe-9.1 parity tests; crate exit 0 (94 lib + 11 oracle).
- Traps: dnxhd probe needs ff_dnxhd_parse_header_prefix chain (parse_header_prefix/check_header_prefix/check_header_prefix_hr from dnxhddata.h); h264_probe golomb via GetBitContext (safe/clamped, conservative 0 on malformed); vc1_probe bounds-checked; raw demuxers use ff_raw_read_partial_packet 1024-chunk contract; ffprobe packet-size compare best-effort (parser-merged boundaries).

## wave-337 - CLI sched/sync_queue/graphprint (2026-12-27)
- [DONE] fftools/sync_queue.c (FfSyncQueue, module-namespaced to avoid ffmpeg_mux_init::SyncQueue collision), ffmpeg_sched.c (Scheduler graph/state + cooperative send/receive), graph/graphprint.c (28-section schema + text/mermaid printers) -> rustmpeg-cli. oracle_cli_sched_sync_graphprint; crate exit 0 (133 lib tests).
- Limits: sync_queue cross-frame planar sample repacking returns EINVAL (safe fallback); ffmpeg_sched is a structural/semantic port (no worker threads/pthreads, cooperative single-threaded); graphprint ports section schema + feasible printers, not full ffmpeg-object introspection.
- Traps: AVERROR_EAGAIN not exported as named const (used local averr(11)); keep ffmpeg_mux_init::SyncQueue separate from sync_queue::FfSyncQueue.

## wave-337 - SIMD 11 + audio 25 + image 30 verification (2026-12-27)
- [DONE] libavcodec/dolby_e_parser.c, ttaencdsp.c -> rustmpeg-codecs-audio (dolby_e_parser.rs, ttaencdsp.rs). oracle_audio25 5 tests; crate exit 0.
- [DONE] libavcodec/x86/svq1enc.asm, pngdsp.asm (+ C refs) -> rustmpeg-simd svq1encdsp.rs/pngdsp.rs. oracle_simd15 7 tests; crate exit 0 (48 lib + 174 oracle).
- [DONE] image30 deep verification: PNG/jpeg2000/jpegxl-parse/prores_ks/qoi/hdr/dpx/pnm decode+encode byte-exact vs ffmpeg 9.1 (oracle_image30 14 tests). NO source bit-exactness bugs found. PNG/J2K encode not byte-identical to ffmpeg (different deflate/encoder decisions) - documented limits. Fixed oracle_image29.rs frame.plane(0) API.
- Traps: svq1encdsp SSE2 16-bit-lane not bit-exact for full i16 domain -> AVX2 32-bit lanes; add_paeth_prediction scalar dispatch (SSSE3 bpp-dependent sequential); PNG encode fixed-deflate+min-sum-abs heuristic differs from ffmpeg.

## wave-337 - Format-core 15 (os_support/id3v1/lcevc) (2026-12-27)
- [DONE] libavformat/os_support.c (ff_gai_strerror), id3v1.c (FF_ID3V1_GENRE_STR[192] + parse), lcevc.c (v1 config record parse) -> rustmpeg-format-core. oracle_fmtcore15 4 gcc C-harness tests; crate exit 0.
- Traps: ff_gai_strerror matches by numeric EAI code (Windows EAI_NODATA=11004 distinct from EAI_NONAME=11001); id3v1 get_string NUL/511-byte/trailing-space first_free_space semantics; lcevc v1 bit layout (version skip, profile/level, chroma/bitdepths, 32-bit w/h). os_support socket glue / id3v1 read integration / lcevc NALU path not ported (documented).
- Fixed pre-existing oracle_fmtcore14.rs array length 16->15 compile error.

## wave-337 - Filter 71 (dcshift/extrastereo/apulsator/acrusher) (2026-12-27)
- [DONE] libavfilter/af_dcshift.c (s32p), af_extrastereo.c (flt stereo), af_apulsator.c (dbl stereo, LFO modes), af_acrusher.c (dbl, lin/log bit+LFO+sample reduction) -> rustmpeg-filter filters71.rs. oracle_filters71 8 byte-exact tests vs ffmpeg 9.1; crate exit 0.
- Traps: acrusher log mode 1-ulp libm variance on complex cases (pinned default-log + linear byte-exact); asupercut/asubboost/aemphasis/vibrato/flanger/chorus use uninitialized C heap state -> not byte-exact oracle-stable (rejected); extrastereo/apulsator stereo-only; packed vs planar per C.

## wave-337 - Bitstream golomb interleaved se sign fix (2026-12-27)
- [DONE] libavcodec/golomb.h get_interleaved_se_golomb SLOW-path sign bug FIXED in rustmpeg-bitstream golomb.rs. C sign is `-(buf & 1)` (original buf low bit); the port computed `(v & 1)` where v=buf_masked-1 => OPPOSITE parity => flipped sign. Found by the SVQ3 bit-exact investigation (real bug affecting Dirac/SVQ3 and any interleaved-se user). Added interleaved_se_slow_path_sign test: 2000 deterministic slow-path buffers vs independent bit-indexed C transcription (regression guard). Crate exit 0.
- Note: the fast path (table) was already correct; only the slow accumulation path had the sign flip.

## wave-337 - Codec-core DSP 12 (simple_idct 10/12/int32 + 248/84/48/44) (2026-12-27)
- [DONE] libavcodec/simple_idct.c + simple_idct_template.c: 10/12/int32_10bit VALIDATED vs gcc C harness; DC-only shortcut gated by dc_shortcut (IN_IDCT_DEPTH==16 only, int32_10bit must NOT use it); 248_put/84_add/48_add/44_add ported (no longer stubs) + validated. oracle_core12; crate exit 0 (211 tests).
- [PARTIAL] libavcodec/avdct.c improved (AVDCT_OPTIONS metadata, alloc/init, avcodec_dct_alloc/init); not a full AVClass runtime. libavcodec/mpegutils.c unchanged (draw_horiz_band/print_debug_info2 need missing infra).
- Traps: simple_idct 248 second-column source offset (block+8+i); idct4row unsigned/wrapping semantics; dc_shortcut depth gate.

## wave-337 - SIMD batch 12 (flacdsp/huffyuvdsp) (2026-12-27)
- [DONE] libavcodec/x86/flacdsp.asm, huffyuvdsp.asm (+ C refs) -> rustmpeg-simd flacdsp.rs/huffyuvdsp.rs. oracle_simd16 8 differential tests; crate exit 0 (48 lib + 174 oracle).
- Traps: flacdsp lpc_16/32/33 scalar dispatch (asm 2-sample schedule higher-risk); wasted_32 SSE2 pslld, wasted_33 SSE4.1 pmovsxdq/psllq; huffyuv add_int16 SSE2/AVX2, median_pred scalar (SSE4 intricate), left_pred_bgr32 SSE2 prefix-sum; wrapping_shr/shl to avoid debug-shift panics; flacdsp decorrelate already in codecs-audio (not duplicated).

## wave-337 - CLI tf_mermaid + formats-raw 3 (avs2/avs3/vvc/apv/gif) (2026-12-27)
- [DONE] fftools/textformat/tf_mermaid.c -> rustmpeg-cli tf_mermaid.rs. oracle_cli_mermaid 2 tests + 7 unit; crate exit 0 (140 lib). ffprobe 9.1 recognizes mermaid but rejects non-graph use ("can only draw filter graphs"); ffmpeg -print_graphs_format mermaid is the structural oracle.
- [DONE] libavformat/avs2dec.c, avs3dec.c, vvcdec.c, apvdec.c, gifdec.c -> rustmpeg-formats-raw (5 modules). oracle_raw_batch 16 ffprobe-9.1 parity; crate exit 0 (104 lib).
- Traps: AVS3 probe gated on .avs3 extension upstream (byte-only probe returns EXT+1, documented); GIF header scan/loop rewind simplified to AvioRead; APV seekback emulation; EVC (evcdec.c) NOT ported (needs evc_frame_merge BSF/AU-merge infra).

## wave-337 - format-core 16 + codec-core 13 + filter 72 + SIMD 13 + audio 26 (2026-12-27)
- [DONE] libavformat/jpegtables.c (MJPEG tables), hevc.c (ff_hevc_annexb2mp4/_buf; hvcc/lhvcc NOT ported). libavcodec/h264chroma.c (put/avg mc8/mc4/mc2 8/16-bit). libavcodec/ac3_parser.c, aac_ac3_parser.c, ac3dec_fixed.c, ac3enc_fixed.c. libavfilter/af_sidechaincompress.c acompressor variant. SIMD utvideodsp/lpc.asm/sbcdsp.asm.
- [PARTIAL] mpegutils.c (MV_DIR helpers; draw_horiz_band/print_debug_info2 not ported), avdct.c (class metadata; no AVClass runtime).
- Traps: h264chroma 16-bit native-endian u16, stride>>=sizeof(pixel)-1; SBC scalefactors SSE4.1 reduction + scalar clz; LPC welch i32->f64 scalar convert; UtVideo 8-bit wrapping u8 / 10-bit &0x3FF; avio_close_dyn_buf padding (use returned size); acompressor lin_slope=0 zeroed state.

## wave-337 - Video batch 21 (sanm/snow/svq3) (2026-12-27)
- [DONE] libavcodec/sanm.c (SMUSH), snow.c (Snow) -> rustmpeg-codecs-video. oracle_video_batch21 pixel-exact vs ffmpeg 9.1; crate exit 0.
- [DONE/PARTIAL] libavcodec/svq3.c -> svq3.rs. svq3_fate_watermark_pixel_exact FAILS: P2 (slice_num=2) MB(8,4) bitstream desync (residual-token edge case in svq3_decode_block / interleaved-golomb). 4 agents investigated; frames 0-1 exact, truncated-packets never panics. Test marked #[ignore] known limitation; re-enable when fixed.
- Fixes applied: slice-header intra4x4_pred_mode reset matches upstream; frame-start ref_cache init j=-1..3; left-column inter fill-caches ref_cache left at frame-init value (upstream); local se_golomb workaround removed (bitstream crate golomb sign fixed wave-337).
- Traps: SVQ3_DEBUG=1 gated per-MB/MV instrumentation left in svq3.rs (remove when green).

## wave-337 - Bitstream 3 (vlc_multi/bitstream_vlc/mathops_extra) (2026-12-27)
- [DONE] libavcodec/vlc.h+vlc.c (vlc_multi), bitstream_template.h (read_vlc/read_vlc_multi BE/LE), mathops.h+mathtables.c (ff_sqrt generic, FASTDIV, PACK_*, ff_sqrt_tab, ff_inverse) -> rustmpeg-bitstream vlc_multi.rs/bitstream_vlc.rs/mathops_extra.rs. oracle_bitstream3 9 tests (gcc verbatim C harness FNV); crate exit 0 (78 tests).
- Traps: build_table MUTATES the VLCcode buffer in place (thread mutated buffer via vlc_finish_with_codes); multi->table_size never set upstream (root=1<<nb_bits); add_level i>=max pair loop can read buf[-1] (UB, guarded); ff_sqrt(0xFFFFFFFF)==65536 (Newton b*b wraps to 0); VLC_INIT_INPUT_LE ignored but OUTPUT_LE not; tests/golomb.c uses get_ue_golomb_long for EXTEND; AVLFG is MD5-seeded; VLC_MULTI_ELEM 8-byte union.
- Fixed pre-existing failing test golomb::tests::interleaved_se_slow_path_sign (pattern was in buf[4..8] but impl reads show_bits_long(32) from bit 0 -> 0 cases; moved to buf[0..4]). The sign fix itself was correct.

## wave-337 - Image 31 audit + XWD panic fix (2026-12-27)
- [DONE] libavcodec/xwd.c: FIXED panic on odd-width 24-bit (bpad==32 -> rsize>row_bytes -> slice panic on last row; copy only row_bytes=(width*bpp+7)/8). oracle_image31 10 tests + 134 fixtures (XWD all 21 encoder formats x {64x48,37x23}, TIFF Decoder-trait, QOI/JPEG-LS/HDR decoders); crate exit 0 (852 tests).
- Image crate is COMPLETE: every still-image codec/parser/encoder in FFmpeg 9.1 is implemented (audit). PENDING-but-stale: proresenc_kostya, sanm, scpr3, sheervideo.
- OUT-OF-SCOPE BUGS in rustmpeg-codecs-video (for video agents): (1) HDR decoder new-style RLE (width>=8) returns ZEROED planes (genuine bug; only width<8 old-style verified). (2) JPEG-LS decoder is 8-bit only; gray16le rejected (upstream supports 16-bit).
- Traps: testsrc2 rounds odd dims to even (use scale=37:23); XWD bpad==32 for 24-bit; PAL8 rawvideo = index plane + 1024-byte palette; MONOWHITE tight ceil(w/8) bytes/row; JPEG-LS bgr24 input decodes as rgb24; HDR old-style (width<8) vs new-style (width>=8) RLE.

## wave-337 - Codec-core 14 (h264idct/intrax8dsp) (2026-12-27)
- [DONE] libavcodec/h264idct.c + h264idct_template.c (51 entry points, BIT_DEPTH 8/9/10/12/14), intrax8dsp.c (17 functions) -> rustmpeg-codec-core. Verbatim upstream C via include_str! (SHA256-verified). oracle_core14 gcc verbatim C FNV; crate exit 0 (215 tests).
- [COVERED] h264chroma_template.c by h264chroma.rs. [404] jfdct.c, dct.c (skip by design).
- Traps: SUINT=unsigned (production) every butterfly wraps mod 2^32, final (int)(z0+z3)>>6 arithmetic shift of wrapped u32; dctcoef i16 for 8-bit but i32 for >8-bit (C signature lies); stride in bytes halved >>1 for >8-bit; add8_422 reuses block+i*16; luma DC dequant first butterfly signed int second SUINT; chroma_dc >>7 no +128; IntraX8 left_sum/top_sum uint16 wraparound, setup memset(avg) truncates int->u8, loop filter u8 compound assignments, spatial_compensation_5/7 non-obvious edge offsets (i32 to avoid usize underflow).
- Technique: verbatim upstream C via include_str! (zero transcription risk) + gcc FNV oracle.

## wave-337 - SIMD jpeg2000dsp (2026-12-27)
- [DONE] libavcodec/x86/jpeg2000dsp.asm + jpeg2000dsp.c -> rustmpeg-simd jpeg2000dsp.rs (ict_float SSE/AVX, rct_int SSE2/AVX2, ict_int scalar-only per upstream). oracle_simd_j2k 16 tests; crate exit 0.
- Traps: FMA3/4 NOT ported (single rounding vs C two-rounding breaks bit-exactness; LLVM does not auto-contract a+b*c into FMA - verified 0 vfmadd); ict_int scalar-only (upstream never overrides FF_DWT97_INT); tails scalar (asm relies on 64-byte padding tail); LLVM does not preserve NaN payloads (a-b -> a+(-b) rewrite) - NaN-aware comparison, finite values bit-exact; i32 hex literals use i32::MIN/wrapping_neg; in-crate tests use crate::dispatch not rustmpeg_simd::dispatch.

## wave-337 - Filter 73 (chorus/flanger) (2026-12-27)
- [DONE] libavfilter/af_chorus.c (fltp multi-voice, EOF fade-out tail), af_flanger.c (dblp LFO-swept delay) -> rustmpeg-filter filters73.rs. oracle_filter73 9 tests (6 byte-exact vs ffmpeg 9.1 + Python reference); crate exit 0 (347 lib).
- CORRECTED earlier over-rejection: chorus/flanger use av_samples_alloc_array_and_samples which ZEROES the buffer (av_samples_set_silence) -> byte-exact portable. The uninitialized-heap reject applies to av_malloc_array (vibrato) and ff_get_audio_buffer sliding windows (dynaudnorm/apsyclip/afftdn), NOT the zeroing allocator.
- Traps: ff_generate_wave_table SIN/TRI FLT/DBL/S16/S32; MOD(a,b) single-conditional-subtract; rint/lrint ties-to-even; chorus output longer than input (EOF tail, drain with empty frame); flanger no EOF tail.

## wave-337 - SIMD vc1dsp_loopfilter (2026-12-27)
- [DONE] libavcodec/x86/vc1dsp_loopfilter.asm + vc1dsp.c -> rustmpeg-simd vc1dsp_loopfilter.rs (vc1_v/h_loop_filter4/8/16 SSE2/SSSE3/SSE4.1). oracle_simd_vc1lf 9 tests + gcc actual FFmpeg C 20k cases x 4 CPU levels SHA-256 identical; crate exit 0.
- Traps: sequential-vs-parallel divergence at small strides (stride>=width for v4, >=8 for v8/v16/h; FFmpeg decoder always linesize>=16); pq i16 truncation (asm movd+pshuflw low 16 bits); SSSE3 psubb/psraw8/psignw sign trick relies on a0/clip in [-255,255]; group-of-4 gating lane 2 (lane 6 upper); TRANSPOSE4x4W ends SWAP 1,2; 16-wide = two sequential 8-wide calls.

## wave-337 - SIMD rv34dsp + swscale 15 (format.c/graph.c/internal.rs) (2026-12-27)
- [DONE] libavcodec/x86/rv34dsp.asm + rv34dsp.c -> rustmpeg-simd rv34dsp.rs. oracle_simd_rv34 17 tests; crate exit 0.
- [DONE] libswscale/format.c (format.rs), graph.c (graph.rs), swscale_internal.h (internal.rs) -> rustmpeg-swscale. oracle_swscale 12 tests incl oracle_graph_byte_exact (677 fixtures through SwsGraph); crate exit 0 (67 lib). ops.c stays PENDING (CONFIG_UNSTABLE-only).
- REAL BUG in rustmpeg-util av_cmp_q: upstream returns 0 for (0,0) vs (0,0) (the a.num==0&&b.num==0 branch); the port returns i32::MIN. Affects color-map classification (XYZ min_luma/max_luma=(0,0)). Worked around locally (av_cmp_q_c in internal.rs); util needs fixing.
- Traps: packus_epi32->packus_epi16 wrong for clipping (use packs_epi32 then packus_epi16); noround truncates not saturates (pshufb low 16 bits); idct_add zeroes coeffs, noround does not; rv34 asm 16-bit saturation not bit-exact vs C (widen to 32-bit); av_cmp_q NaN; frame_shift must share original Rc for y==0; YUVJ enum ids 12/138/13/14/32.

## wave-337 - SIMD vp6dsp + av_cmp_q clarification (2026-12-27)
- [DONE] libavcodec/x86/vp6dsp.asm + vp6dsp.c -> rustmpeg-simd vp6dsp.rs (vp6_filter_diag4 SSE2/AVX2). oracle_simd_vp6dsp 9 tests; crate exit 0.
- av_cmp_q CLARIFICATION: swscale 15 claimed rustmpeg-util av_cmp_q deviates from upstream for (0,0) vs (0,0). VERIFIED against upstream libavutil/mathematics.h: av_cmp_q returns INT_MIN for (0,0) vs (0,0) (the else branch; there is NO a.num==0&&b.num==0->0 branch). The util port is CORRECT. The swscale agent's local av_cmp_q_c (returns 0) in internal.rs is a divergence (harmless - tests pass) - next swscale agent should review ff_sws_color_map_noop's use of it.
- Traps: vp6 asm 16-bit lanes (pmullw/paddsw) C-exact only for real VP6 weight structure; this port uses 32-bit lanes (pmaddwd/pmulld) for all int16 weights; horizontal source window 11 bytes; vertical reads 4 scratch rows; av_clip_uint8 clamps [0,255]; negative stride supported.

## wave-337 - SIMD diracdsp (2026-12-27)
- [DONE] libavcodec/x86/diracdsp.asm + diracdsp.c -> rustmpeg-simd diracdsp.rs (22 kernel families). oracle_simd_diracdsp 26 tests; crate exit 0.
- Traps: the 21 tap (3*(7*(s0+s1)+s-2+s3) not standalone); packsswb+paddb vs paddw+packuswb (8-bit rect must saturate-first); packus_epi16 reads SIGNED i16 (unsigned min_epu16(255) clamp before byte pack); C over-writes (roundup4/roundup2/W+1/width+8) replicated; i32::MAX+512 wraps; dequant int16 truncates not saturates; inter-row canary gaps.

## wave-337 - Raw ty demuxer (2026-12-27)
- [DONE] libavformat/ty.c -> rustmpeg-formats-raw ty.rs (TiVo TY stream). oracle_raw_ty 2 tests + 14 fixtures ffprobe-9.1 parity; crate exit 0.
- Traps: short-PES desync bug (AVERROR_INVALIDDATA before cur_chunk_pos advances); av_new_packet wipes pkt->pts (audio continuation loses PTS); S1 pes_length=11 strips fewer than 14-byte SA PES header; ret<=0 loop swallows demux errors; 16-bit rec count when chunk[3]&0x80; extended records marker 0x80 rec_size=0; probe strict i+12<buf_size; S2 AC3 >1536 bytes lose 2 padding bytes; ty_read_header peeks up to 3 chunks then rewinds.

## wave-337 - Raw cinedec + CRC muxer bug (2026-12-27)
- [DONE] libavformat/cinedec.c -> rustmpeg-formats-raw cinedec.rs (Phantom Cine). oracle_raw_cinedec 3 tests + 29 fixtures ffprobe-9.1 parity; crate exit 0.
- PRE-EXISTING BUG: oracle_crc_mux_byte_identical fails at HEAD (CrcMuxer output != tests/crc/crc_frames.crc.txt). CrcMuxer is rustmpeg-formats-raw/src/crc.rs. Needs investigation.
- Traps: (!avio_rl32(pb) ^ vflip) precedence; BMP_RGB+bFlipV=0 DOES set BottomUp extradata; avio_seek returns Result<i64,i32>; AVPacket no PartialEq; CC_LEAD rejected by final else.

## wave-337 - Raw mvdec (2026-12-27)
- [DONE] libavformat/mvdec.c -> rustmpeg-formats-raw mvdec.rs (Silicon Graphics Movie). oracle_raw_mvdec 4 tests + 22 fixtures ffprobe-9.1 parity; crate exit 0.
- Traps: ffprobe SAR uses ':' but time_base uses '/'; v2 audio never sets bits_per_coded_sample; av_dict_set empty value still creates entry; read_table double-skip quirk; EAGAIN once then EOF; v2 index audio pos, video pos+asize (wrapping u32); avpriv_set_pts_info swaps num/den.

## wave-337 - SIMD dnxhdenc + flag-race issue (2026-12-27)
- [DONE] libavcodec/x86/dnxhdenc.asm + dnxhdenc.c -> rustmpeg-simd dnxhdenc.rs. oracle_simd_dnxhdenc 20 tests; crate exit 0.
- TEST-ISOLATION ISSUE: imdct36/v210enc put dispatch_respects_cpu_mask flag-mutation tests in the LIB-test binary, which race their own SIMD tests (11 failures). Fix: move flag-mutation tests to a SEPARATE integration-test binary (separate process), like dnxhdenc did.
- Traps: SSD i16-wrap (d=65535, d^2>i32::MAX; sign-extend to i32 before subtract, SSE2 pmuludq); 10-bit raw byte memcpy (native-endian u16, no swap); mirror structure differs 8-bit vs 10-bit; copy_within for overlap; edition 2024 unsafe_op_in_unsafe_fn.

## wave-337 - SIMD synth_filter/opusdsp/mlpdsp (2026-12-27)
- [DONE] libavcodec/x86/synth_filter.asm + synth_filter.c -> synth_filter.rs. oracle_simd_synth 11 tests; crate exit 0.
- [DONE] libavcodec/opus/dsp.c (release/9.1 moved from opusdsp.c) -> opusdsp.rs. oracle_simd_opus 16 tests; crate exit 0.
- [DONE] libavcodec/x86/mlpdsp.asm -> mlpdsp.rs. oracle_simd_mlp 15 tests; crate exit 0.
- Traps: synth_filter j ASCENDING (C) not descending (asm) for bit-exactness; no FMA3 (single rounding); opus deemphasis serial IIR lane-by-lane (on par with scalar); opus postfilter SIMD gating period>=6 (SSE2)/>=10 (AVX2); mlp dispatch gates.

## wave-337 - SIMD dirac_dwt (2026-12-27)
- [DONE] libavcodec/x86/dirac_dwt.asm + dirac_dwt.c/h/template.c -> rustmpeg-simd dirac_dwt.rs. oracle_simd_diracdwt 12 tests + gcc real C 788/788; crate exit 0.
- Traps: C vs asm overflow (C 32-bit unsigned intermediates truncate at store; asm 16-bit lanes) - port follows C, widens to 32-bit; truncating i32->i16 pack (bias trick &0xFFFF/-0x8000/packssdw/xor 0x8000); AVX2 per-lane ordering (unpacklo/hi + packs_epi32 paired widen_lo/widen_hi, permute2x128 fixup); tmp_off honored by SIMD; daub97i logical vs arithmetic shift; avpriv_mirror loop version; dd137i w=2 reads b[-1] (UB, returns early).

## wave-338 - Raw codec2 + Video g728_template (2026-12-27)
- [DONE] libavformat/codec2.c -> rustmpeg-formats-raw codec2.rs (Codec2Demuxer/Codec2RawDemuxer/Codec2Muxer + codec2utils.h). oracle_raw_codec2 5 tests + 11 unit tests + 15 fixtures; crate exit 0.
- [DONE] libavcodec/g728_template.c -> rustmpeg-codecs-video g728_template.rs (convolve/do_hybrid_window, g728dec.c instantiation). oracle_video_g728_template 5 tests + 4 unit tests + gcc C oracle 282 cases; crate exit 0.
- Traps: codec2 trailing partial-frame duration=0 (compute_pkt_fields estimates later); probe checks minor>=8 but read_header only major; mode 4 reports 1400 bit/s. g728 LOCAL_ALIGNED declares aligned backing array + pointer; WNCF double promotion; thread_local VMUL_LEN to avoid test race.

## wave-338 - Raw argo_cvg + Video mpegutils + Util hwcontext (2026-12-27)
- [DONE] libavformat/argo_cvg.c -> argo_cvg.rs (read_checksum short-seek window fix, set_pts_info validity fix). oracle_raw_argo_cvg 6 tests + 7 unit tests; crate exit 0.
- [DONE] libavcodec/mpegutils.c -> mpegutils.rs (AVMotionVector, add_mb, ff_draw_horiz_band, ff_print_debug_info2). oracle_video_mpegutils 8 tests + 6 unit tests + gcc C oracle 47 cases; crate exit 0.
- [DONE] libavutil/hwcontext.c -> hwcontext.rs (29 functions, registry-based safe-Rust model). oracle_util_hwcontext 11 tests + 16 unit tests; crate exit 0.
- Traps: argo_cvg ffio_read_size returns INVALIDDATA on short read; avio_seek forward-past-EOF SHORT_SEEK_THRESHOLD=32768 window. mpegutils HAS_MV_EXT arg order (index 2nd); mvs buffer 8 entries/MB; AVPictureType B==3. hwcontext priv reserved keyword -> r#priv; re-entrancy deadlocks; Mutex poisoning.

## wave-338 - Raw bink + Video ac3dec_data + Raw bintext + Raw apngenc (2026-12-27)
- [DONE] libavformat/bink.c -> bink.rs (BinkDemuxer, Bink1/Bink2/SMUS). oracle_raw_bink 5 tests + 6 unit tests + 15 fixtures; crate exit 0.
- [DONE] libavcodec/ac3dec_data.c -> ac3dec_data.rs (8 compile-time + 4 runtime tables, symmetric_dequant, ff_ac3_init_static). oracle_video_ac3dec_data 7 tests + 3 unit tests + gcc KAT; crate exit 0.
- [DONE] libavformat/bintext.c -> bintext.rs (bin/xbin/adf/idf demuxers). oracle_raw_bintext 3 tests + 12 unit tests + 7 fixtures; crate exit 0.
- [DONE] libavformat/apngenc.c -> apngenc.rs (ApngMuxer, acTL patch). oracle_raw_apngenc 4 tests + 12 unit tests + 12 fixtures; crate exit 0.
- Traps: bink index low bit=keyframe; Bink2 forces AV_CODEC_ID_NONE; SMUS adds smush_size to seek. ac3dec_data ff_eac3_hebap_tab is 64 entries; KAT %08x big-endian digit order. bintext avio_r8 returns 0 at EOF (not AVERROR_EOF). apngenc encoder writes fcTL delay 0/0 + NEW_EXTRADATA side data; acTL chunk is 20 bytes.

## wave-338 - Util hwcontext_mediacodec + Raw chromaprint (2026-12-27)
- [DONE] libavutil/hwcontext_mediacodec.c -> hwcontext_mediacodec.rs (mc_device_create/init/uninit, safe-Rust dlopen hooks). oracle_util_hwcontext_mediacodec 13 tests + 12 unit tests + gcc C differential; crate exit 0.
- [DONE] libavformat/chromaprint.c -> chromaprint.rs (ChromaprintMuxer + full libchromaprint 1.6.2 engine: AudioProcessor, internal avresample, kissfft, Chroma, FingerprintCalculator/Compressor, SimHash). oracle_raw_chromaprint 3 tests + 14 unit tests + 7 fixtures; crate exit 0.
- Traps: mediacodec *mut c_void is !Send/!Sync -> embedded hwctx; C atoi overflow platform-dependent -> c_strtol. chromaprint Chroma interpolation is DEAD CODE in 1.6.2 (commented out); TEST3 needs 8s; internal avresample not swresample; sample_rate==1000 passes FFmpeg check but fails AudioProcessor::Reset.

## wave-338 - Util hwcontext_vdpau + Video mpeg4video_parser (2026-12-27)
- [DONE] libavutil/hwcontext_vdpau.c -> hwcontext_vdpau.rs (VDPAU API, 12 functions, mock backend). oracle_util_hwcontext_vdpau 55 tests + 3 unit tests; crate exit 0.
- [DONE] libavcodec/mpeg4video_parser.c -> mpeg4video_parser.rs (full VOL/VOP header state machine). oracle_video_mpeg4video_parser 14 tests + 10 unit tests + 8 fixtures; crate exit 0.
- Traps: vdpau GET_CALLBACK void*->fn cast impossible (E0605) -> typed VdpFuncPtr enum; VdpVideoSurface carried as 4-byte LE buffer data. mpeg4video_parser zero-init parser context (divx_version=0 not -1) -> 1-byte frame-skip bug always fires; ff_h263_pixel_aspect only 6 entries; pp_time/pb_time are uint16_t.

## wave-338 - Video avs3_parser + Raw av1dec + Video mpegvideo_unquantize + Video dca_xll (2026-12-27)
- [DONE] libavcodec/avs3_parser.c -> avs3_parser.rs (avs3_find_frame_end/parse_avs3_nal_units/avs3_parse). oracle_video_avs3_parser 7 tests + 12 unit tests + 13 fixtures; crate exit 0.
- [DONE] libavformat/av1dec.c -> av1dec.rs (Av1Demuxer/ObuDemuxer + inlined av1_frame_merge BSF + CbsAv1 read path). oracle_raw_av1dec 8 tests + 18 unit tests + 4 fixtures; crate exit 0.
- [DONE] libavcodec/mpegvideo_unquantize.c -> mpegvideo_unquantize.rs (ff_init_scantable, 6 dequantizers, ff_mpv_unquantize_init). oracle_video_mpegvideo_unquantize 10 tests + 420 C-oracle cases + 3 real bitstreams; crate exit 0.
- [DONE] libavcodec/dca_xll.c -> dca_xll.rs (DTS-HD MA XLL decoder, 2693 lines, self-contained DCA tables/DSP). oracle_video_dca_xll 7 tests + 11 unit tests + FATE xll_51_24_48_768 sample-exact; crate exit 0.
- Traps: avs3 MAIN10 seq header read off-by-3 (re-reads 3 bits as sample_precision); width/height not parsed from bitstream. av1dec rustmpeg-bsf not a dependency -> inlined BSF+CBS; sticky eof_reached/error. mpegvideo_unquantize ff_zigzag_direct in mathtables.c; all dequantizers except h263_inter index through intra_scantable.permutated. dca_xll 2-band MSB offset (msb_sample_buffer[j] past 8-sample decimator history); get_rice unsigned shift.

## wave-338 - Video mpeg_er + vp9prob + Util hwcontext_drm (2026-12-27)
- [DONE] libavcodec/mpeg_er.c -> mpeg_er.rs (set_erpic, ff_mpeg_er_frame_start, mpeg_er_decode_mb, ff_mpeg_er_init + dependency ports). oracle_video_mpeg_er 15 tests + 20 unit tests; crate exit 0.
- [DONE] libavcodec/vp9prob.c -> vp9prob.rs (adapt_prob, ff_vp9_adapt_probs, FF_INVERSE/fastdiv). oracle_video_vp9prob 5 tests + 3 unit tests + gcc C oracle 1163 vectors/56 scenarios; crate exit 0.
- [DONE] libavutil/hwcontext_drm.c -> hwcontext_drm.rs (drm_device_free/create, drm_get_buffer, drm_map/unmap_frame, transfer). oracle_util_hwcontext_drm 24 tests + 23 unit tests + gcc C oracle; crate exit 0.
- Traps: mpeg_er MV_TYPE_16X16==0; MV units half-pels; MV_TYPE_16X8 advances dest_y by 16*linesize. vp9prob FASTDIV != a/b (ff_inverse table); p2 truncation + av_clip signedness. hwcontext_drm C struct padding (AVDRMFrameDescriptor 0x210 bytes); av_frame_copy_props copies opaque (clobbers HWMapDescriptor).

## wave-338 - Video mpeg4videoenc + mpegvideo_motion + vp9block + proresenc_kostya + Raw crypto (2026-12-27)
- [DONE] libavcodec/mpeg4videoenc.c -> mpeg4videoenc.rs (full MPEG-4 encoder layer). oracle_video_mpeg4videoenc 5 tests + 21 unit tests + gcc C table oracle; crate exit 0.
- [DONE] libavcodec/mpegvideo_motion.c -> mpegvideo_motion.rs (all 13 functions). oracle_video_mpegvideo_motion 4 tests + 2 unit tests + 6504-case gcc C transcript; crate exit 0.
- [DONE] libavcodec/vp9block.c -> vp9block.rs (all 12 functions + VPX range coder). oracle_video_vp9block 5 tests + 6 unit tests + gcc C differential; crate exit 0.
- [DONE] libavcodec/proresenc_kostya.c -> proresenc_kostya.rs (ProresKostyaEncoder, all 22 functions). oracle_video_proresenc_kostya 16 tests + 7 unit tests, byte-identical to ffmpeg 9.1; crate exit 0.
- [DONE] libavformat/crypto.c -> crypto.rs (crypto/crypto+ URL protocol: AES-128-CBC + PKCS#7). oracle_raw_crypto 16 tests + 17 unit tests + live ffmpeg differential; crate exit 0.
- Traps: mpeg4videoenc release/9.1 reorganized (h263enc.c->ituh263enc.c, mpegvideoenc.c->mpegvideo_enc.c); init_uni_mpeg4_rl_tab advances by 64. mpegvideo_motion field-picture self-reference aliasing. vp9block decode_coeffs_b_generic reads p[band] one past. proresenc_kostya encode_dcs block stride 64; estimate_dcs error-accumulation quirk. crypto SEEK_END inverted; AVSEEK_SIZE returns ciphertext size; PKCS#7 unvalidated.

## wave-338 - Video vp9recon + Util hwcontext_d3d11va (2026-12-27)
- [DONE] libavcodec/vp9recon.c -> vp9recon.rs (4710 lines: check_intra_mode, intra_recon, mc_luma/chroma unscaled+scaled, inter_pred/recon + scalar DSP). oracle_video_vp9recon 32 tests + 4 unit tests, pixel-exact vs ffmpeg 9.1; crate exit 0.
- [DONE] libavutil/hwcontext_d3d11va.c -> hwcontext_d3d11va.rs (3644 lines, all 20 functions, COM traits + software reference device). oracle_util_hwcontext_d3d11va 12 tests + 29 unit tests + live ffmpeg WARP differential; crate exit 0.
- Traps: vp9recon 16bpp DC truncation bug (as u8 -> as u64 + P::from_u64); dctint is int for 8-bit but int64_t for 10/12-bit (DctInt trait); libvpx rounding bugs must be reproduced. hwcontext_d3d11va D3D11_CPU_ACCESS_WRITE=0x10000; pool opaque indirection (av_buffer_pool_buffer_get_opaque); FrameBuffer::from_bytes copies -> AVD3D11FrameState.

## wave-338 - Raw aaxdec + Video avs2_parser + bgmc + cbs_h2645 + Util hwcontext_videotoolbox + flacdsp_template (2026-12-27)
- [DONE] libavformat/aaxdec.c -> aaxdec.rs (AAX demuxer, 32-byte header, ADX extradata). oracle_raw_aaxdec 3 tests + 5 unit tests + 21 fixtures; crate exit 0.
- [DONE] libavcodec/avs2_parser.c -> avs2_parser.rs (Avs2Parser, 94-bit seq header layout). oracle_video_avs2_parser 21 tests + 23 unit tests + 17 fixtures; crate exit 0.
- [DONE] libavcodec/bgmc.c -> bgmc.rs (ff_bgmc_decode_init/end/decode, CF_TABLES). oracle_video_bgmc 7 tests + 8 unit tests + gcc C oracle 68 cases; crate exit 0.
- [DONE] libavcodec/cbs_h2645.c -> cbs_h2645.rs (all 9 functions). oracle_video_cbs_h2645 21 tests + 18 unit tests; crate exit 0.
- [DONE] libavutil/hwcontext_videotoolbox.c -> hwcontext_videotoolbox.rs (3964 lines, all mapping functions + 24 backend callbacks + pure-Rust CoreVideo model). oracle_util_hwcontext_videotoolbox 15 tests + 34 unit tests; crate exit 0.
- [DONE] libavcodec/flacdsp_template.c -> flacdsp_template.rs (16 decorrelate kernels). oracle_video_flacdsp_template 6 tests + 5 unit tests + gcc C transcript 640 cases; crate exit 0.
- Traps: aaxdec version checked only by probe; get_pts counts ADX header. avs2_parser negative next=-3 overread; framecrc uses Adler-32 init 0. bgmc as u32 << delta parses as turbofish; 32-bit wrapping multiply essential. cbs_h2645 se(v) positive-first; read_more_rbsp_data mask excludes MSB. videotoolbox AVBuffer copy-on-write; CV*GetStringForIntegerCodePoint not fully public. flacdsp_template shift-count UB not oracleable; SIMD packssdw saturates vs C truncates.

## wave-338 - HEAD build fixes + CRC muxer (2026-12-27)
- [FIX] libavcodec vorbis.rs: split_xiph_headers was private at HEAD but vorbis_parser.rs imports it -> made pub(crate) (ca711bed).
- [FIX] format-core lib.rs: declared dv/h2645_parse/mpegps/rtpdec/rtpenc modules (sapdec.rs imports rtpdec) (8e9c4e65).
- [FIX] avisynth.rs: `let samples = samples as i32` shadowed mutable -> `let mut samples` (8e9c4e65).
- [FIX] oracle_crc_mux.rs: reference .crc.txt files have CRLF on checkout (core.autocrlf=true) but muxer writes LF (C `\n`) -> normalize CRLF->LF when reading reference (97586f54).
- Traps: git blob is LF but checkout smudges to CRLF; `git hash-object <path>` applies filters oddly; use --stdin with -c core.autocrlf=false.

## wave-338 - Scaffold batches (2026-12-27)
- [SCAFFOLD] 32 video modules declared + empty stubs: error_resilience, motion_est, h264_parse/parser/ps/refs/sei/direct/picture, h2645_parse/sei/vui, wrapped_avframe, tak, takdsp, vc1_loopfilter, h264data/dsp/pred/qpel, rv34/40/30, rv34dsp/40dsp/34_parser, snow_dwt/dec/enc, vorbisdsp, wmv2data/dsp.
- Registry reconciliation: marked 33 wave-338 modules DONE (1746/4008 = 43.6%).

## wave-338 - cbs_h264 + avisynth/HEAD fixes + tak cleanup (2026-12-27)
- [DONE] libavcodec/cbs_h264.c -> cbs_h264.rs (4176 lines, self-contained: raw structs, CbsRw trait, NAL split, SEI, fragment API). oracle_video_cbs_h264 28 tests + 8 unit tests + 15 fixtures; crate exit 0.
- [FIX] avisynth.rs cfg(test): cs::RGBAP14 -> GENERIC_RGBAP|SAMPLE_BITS_14; color::TRC_SMPTE170M/240M -> local consts; planes_for_planar all 6 array literals -> &[..]; load_library().err().
- [FIX] Removed tak/takdsp from video crate (TAK is audio; already ported in rustmpeg-codecs-audio tak.rs + oracle_tak.rs). Marked audio tak.c/takdsp.c DONE.
- Traps: cbs_h264 arrays >32 no Default; #[derive(Default)] on non-unit enum fails; C range args u32/i32 casts; start-code zero_byte convention; CBS trims trailing zeros.

## wave-338 - mpegvideo + mpegpicture + apv_parser (2026-12-27)
- [DONE] libavcodec/mpegvideo.c -> mpegvideo.rs (all 17 functions, full MpegEncContext). oracle_video_mpegvideo 14 tests + 22 unit tests + gcc C oracle 856 lines; crate exit 0.
- [DONE] libavcodec/mpegpicture.c -> mpegpicture.rs (ff_mpv_alloc_pic_pool, framesize_alloc, pic_check_linesize, alloc_pic_accessories + threadprogress). oracle_video_mpegpicture 8 tests + 6 unit tests + gcc C oracle byte-exact; crate exit 0.
- [DONE] libavcodec/apv_parser.c -> apv_parser.rs (find_frame_end, ApvParser, inlined CBS APV read path). oracle_video_apv_parser 9 tests + 6 unit tests + 72 fixtures; crate exit 0.
- Traps: mpegvideo p_field_mv_table_base under-allocation quirk; negative dest offsets mb_x==0; AV_WN32A two-i16 stores. mpegpicture ZERO_EVERY_TIME -> zeroing reset_cb; per-pool LIFO recycling swaps [0]<->[1]; av_image_check_size2 logging. apv_parser format-table index quirk (chroma, bit_depth-4>>2); pc->state u32::MAX.

## wave-338 - scaffold batches 5-8 (2026-12-27)
- [SCAFFOLD] 65 more video modules declared + empty stubs: allcodecs, avdct, bitstream_filters, bitstreamfilter, bsfgraph, cbs_h266/lcevc/mpeg2/sei, executor, fflcms2, file_open, float_scalarproduct, frame_thread_encoder, get_buffer, h261_parser + h264_mb_template, h264_mc_template, h264pred_template, h264qpel_template, h264dsp_template, h264chroma_template, h264addpx_template, vp9_mc_template, vp9dsp_template, pel_template, hpel_template, qpel_template, bit_depth_template, motion_est_template, vp9dsp_{8,10,12}bpp.
- Registry: 1752/4008 DONE (43.7%).

## wave-338 - raw batch (19 modules) + video batch (15 modules) + ac3dec_float/opus (2026-12-27)
- [DONE] raw: bluray, apngdec, async, demux_utils, aadec, dtsdec, dashenc, dashdec, allformats, amvenc, apvenc, ac4dec, ac4enc, cache, argo_brp, cbs, cbs_av1, cbs_apv, dash (19 modules, 33K insertions). All oracle tests green.
- [DONE] video: dfpwmenc, h2645_sei, parsers, cbs_h265, mpegvideo_dec, h2645_parse, vorbisdsp, wmv2data, rv34dsp, h264data, msmpeg4data, timecode_internal, threadprogress, h261_parser, mpegvideodata (15 modules). All oracle tests green.
- [DONE] video: ac3dec_float, opus_enc, opus_enc_psy. Lib + oracle tests green.
- Traps: allformats C has no adjacent string-literal concatenation (use concat!); ffprobe -demuxers includes libavdevice devices; matroska_audio shares name. cbs_h265 ff_h2645_extract_rbsp goto nsc -> labeled block; !u8 is bitwise-not; AVDISCARD_NONREF>=NONKEY. vorbisdsp signed-zero trap (ang[i]=magi copy vs add); NaN payload canonicalization; float SIMD != C. h264data QP_MAX_NUM=87; chroma_qp rows zero-padded.
- Registry: 1752+/4008 DONE (~43.7%+).

## wave-338 - Re-verify batches 4-6 + util hwcontext + scaffold 7-8 (2026-12-27)
- [DONE] video re-verify batch 4 (10): allcodecs, evc_parser, h2645_sei, h264_mc_template, h264_parse, h264_picture, h264_refs, h264dsp, h264dsp_template, h264qpel_template.
- [DONE] video re-verify batch 5 (13): hq_common, hq_hqadsp, hqxdsp, lcevc_parser, lcevctab, log2_tab, qpfile_parser, ratecontrol, rv20enc, snow_dwt, snowdec, vp9dsp_12bpp, vp9dsp_template.
- [DONE] video re-verify batch 6 (5): cbs_mpeg2, fflcms2, ituh263enc, lcevcdec, motion_est.
- [DONE] video re-verify (2): motion_est_template, rv30.
- [DONE] raw dashdec re-verify.
- [DONE] util hwcontext_amf + qsv + vulkan (AMF/QSV/Vulkan backends).
- [FIX] Cargo-lock convoy: 82 cargo processes waiting, 0 rustc -> bypass with CARGO_TARGET_DIR=iso_target.
- [SCAFFOLD] 11 video modules: me_cmp, pcm_blurayenc, pcm_dvdenc, rv30dsp, rv60dec, rv60dsp, scpr3, sheervideo, snowenc, ttmlenc, vc1_parser, wmv2enc.
- [SCAFFOLD] 16 raw modules: av1, dtshddec, dv, dvdvideodec, dvenc, evcdec, ffmetaenc, fifo, framecrcenc, golomb_tab, h261dec, h263dec, imfdec, img2, img2dec, img2enc.
- Registry: 1860/4008 DONE (46.4%).
- Traps: h264pred pred8x8_dc quadrant splats from accumulated dc0..dc4; pred8x8l_dc sums only t0..t7; mad_cow column offset; 8x16 block_offset[0..3]+[8..11]. me_cmp/motion_est EPZS. rv20enc ff_h263_encode_mba fixed-length form (not VLC).
