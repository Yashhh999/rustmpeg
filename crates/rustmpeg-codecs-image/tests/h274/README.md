# h274 oracle fixtures

* `base.hevc` - two 64x48 yuv420p frames encoded by ffmpeg 9.1 / libx265.
* `grain.hevc` - the same stream with a hand-written HEVC prefix SEI
  (payload type 19, film grain characteristics) inserted before the first
  slice: model_id 0, blending_mode_id 0, log2_scale_factor 0, one intensity
  interval [0,255] per component with model values y=64/5/5, u=48/3/3,
  v=40/4/2, persistence_flag 1. The SEI is followed by the RBSP trailing
  byte (excluded from payload_size), which `ff_h2645_extract_rbsp` strips.
* `clean.yuv` - ffmpeg 9.1 `-cpuflags 0` decode of `grain.hevc` with
  `-export_side_data film_grain` (SEI parameters exported, synthesis off).
* `grained.yuv` - ffmpeg 9.1 `-cpuflags 0` decode of `grain.hevc` with grain
  synthesis applied (H.274 model 0, yuv420p). Two frames, seeds 0 and 1.

`tests/oracle_img_batch25.rs::h274_matches_ffmpeg_film_grain` applies the port
to each clean frame and compares with the ffmpeg output pixel-exactly.
