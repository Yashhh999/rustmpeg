# pcm_seek fixtures

Real AIFF/AIFF-C files produced by the system FFmpeg 9.1 (Gyan full build,
`ffmpeg version 9.1-full_build`), plus its `ffprobe` output. They exercise
`ff_pcm_read_seek()` (`libavformat/pcm.c`), the AIFF demuxer's `read_seek`
callback.

Generation commands (run from this directory):

```
ffmpeg -y -f lavfi -i sine=frequency=440:sample_rate=8000:duration=0.1  -c:a pcm_s16be -f aiff pcm_mono16.aiff
ffmpeg -y -f lavfi -i sine=frequency=440:sample_rate=44100:duration=0.2 -ac 2 -c:a pcm_s24be -f aiff pcm_stereo24.aiff
ffmpeg -y -f lavfi -i sine=frequency=440:sample_rate=8000:duration=0.1  -c:a adpcm_ima_qt -f aiff adpcm_ima_qt.aifc
ffmpeg -y -f lavfi -i sine=frequency=440:sample_rate=8000:duration=0.1  -ac 2 -c:a pcm_s16le -f aiff pcm_stereo16le.aifc
```

Per fixture:

* `<file>.packets.csv`  -- `ffprobe -show_entries packet=pts,duration,size,pos -of csv=p=0`
* `<file>.probe.txt`    -- `ffprobe -show_entries stream=codec_name,codec_tag_string,sample_rate,channels,bits_per_sample,block_align,bit_rate,duration_ts -of default=nw=1`

`pcm_mono16.aiff` and `pcm_stereo16le.aifc` are single-packet files;
`pcm_stereo24.aiff` (13 packets, non-block-duration PCM) and
`adpcm_ima_qt.aifc` (13 packets, `block_align = 34`, `block_duration = 64`,
`bit_rate = 34000`) exercise the multi-packet / bit-rate path of the seek.
