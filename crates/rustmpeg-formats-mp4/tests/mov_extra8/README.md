# mov_extra8 fixtures

`PROGRESS.json` has no `PENDING` `mov*`/`isom*` entry (`libavformat/mov.c` and
`libavformat/movenc.c` are `DONE`). This wave ports the next documented gaps
listed in the wave-299 journal limits:

1. `mov_update_sample_durations()` and `mov_estimate_video_delay()` from
   `libavformat/mov.c` (FFmpeg release/9.1).
2. The "old uncompressed audio chunk demuxing" branch of `mov_build_index()`
   (PCM edit lists) plus the `stps`, `sbgp` (`rap `) and `sdtp` sample
   properties (`STPS`/`RAP` keyframe sources and `AV_PKT_FLAG_DISPOSABLE`).

Not ported: `pseudo_stream_id`/multiple `stsd` sample descriptions, and the
HEVC open-GOP key-point table (`build_open_gop_key_points`).

## Commands used to produce the fixtures (system FFmpeg 9.1)

```
ffmpeg -f lavfi -i "testsrc=size=64x64:rate=25:duration=0.8" -vf "settb=1/1000,setpts='if(lt(N,10),N*40,400+(N-10)*80)'" -fps_mode passthrough -c:v libx264 -pix_fmt yuv420p -bf 2 -g 5 -video_track_timescale 1000 vfr2.mp4

ffmpeg -f lavfi -i "sine=frequency=440:duration=0.2" -af "adelay=50" -c:a pcm_s16le pcm_adelay.mov
ffmpeg -itsoffset -0.05 -i pcm_adelay.mov -c:a copy pcm_neg.mov
ffmpeg -i pcm_neg.mov -c copy -fflags +bitexact pcm_neg_ref.mov

ffmpeg -itsoffset 0.05 -f lavfi -i "sine=frequency=440:duration=0.2" -c:a pcm_s16le pcm_itsoff.mov

ffmpeg -f lavfi -i "testsrc=size=64x64:rate=25:duration=1" -c:v mpeg2video -g 12 -bf 2 mpg2.mov

ffmpeg -f lavfi -i "testsrc=size=64x64:rate=25:duration=0.4" -c:v libx265 sdtp_libx265.mp4
ffmpeg -i sdtp_libx265.mp4 -c copy -fflags +bitexact sdtp_libx265_ref.mp4

ffmpeg -f lavfi -i "testsrc=size=32x32:rate=10:duration=1" -c:v libx264 -pix_fmt yuv420p -g 100 -bf 0 rap_src.mp4
python inject_sbgp.py rap_src.mp4 rap.mp4
```

`rap.mp4` is an ffmpeg 9.1 H.264 MP4 with an injected `sbgp` box in `stbl`
(grouping_type `rap `, entries `[(3,1),(2,0),(3,1),(2,0)]`) because the
FFmpeg mov muxer never writes RAP groups; FFmpeg 9.1's `mov_read_sbgp()` and
`mov_build_index()` (verified with `ffprobe -fflags +noparse`) are the oracle.

## Expectations

`.expected` files were generated from:

```
ffprobe -v error -fflags +noparse -show_streams -show_packets -of json <fixture>
```

`-fflags +noparse` is required for the keyframe assertions because FFmpeg's
H.264/MPEG-2 parsers otherwise rewrite `AV_PKT_FLAG_KEY` from picture type
(the demuxer's index flags are still visible in `ffmpeg -v trace` as
`AVIndex ... keyframe 1`). `stream.0.video_delay=1` in `vfr2.expected` comes
from the demuxer debug log of `ffmpeg -v debug -i vfr2.mp4 -c copy -f null -`:

```
[in#0 @ ...] Setting codecpar->delay to 1 for stream st: 0
```

(ffprobe's `has_b_frames` reports 2 for the same file because
`avformat_find_stream_info()` later overwrites `codecpar->video_delay` from
the opened H.264 decoder.)

## Behaviour demonstrations

* `vfr2.mp4`: raw `stts` is `[(12,40),(7,80),(1,40)]`; `mov_update_sample_durations`
  changes the decode-order durations of packets 10 and 11 from 40 to 80 using
  presentation order.
* `pcm_neg.mov`: edit `media_time = 2205`; legacy cursor used to emit 1-tick
  packet durations and no edit; now packets are `-2205,-1181,-157,...`,
  first two `KD_`, first `skip_samples=2205`, last duration 785, and a MOV
  remux is byte-identical to `pcm_neg_ref.mov`.
* `pcm_itsoff.mov`: empty edit gives `start_time = 2205`; last packet duration
  628 comes from demux.c `compute_frame_duration` (size 1256 / (16bit * mono)).
* `mpg2.mov`: `stss=[1]`, `stps=[11,23]`; KEY packets at index 0, 10, 22.
* `rap.mp4`: KEY pattern `K,K,K,_,_,K,K,K,_,_`.
* `sdtp_libx265.mp4`: `sdtp` byte 0x18 at samples 4,5,8,9,10 marks them
  disposable; the remuxed `sdtp` box is byte-identical to FFmpeg's remux.
