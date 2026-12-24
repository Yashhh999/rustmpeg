# TTA rate / channel / sample-depth oracle fixtures

Produced by system ffmpeg 9.1 (`ffmpeg version 9.1-full_build-www.gyan.dev`)
with lavfi inputs.  Every file is raw TTA audio (no tags).  All of them remux
byte-identically with `ffmpeg -i <in> -c copy -fflags +bitexact <out>`
(verified with sha256).

```
ffmpeg -y -f lavfi -i "sine=frequency=330:sample_rate=8000:duration=0.5"  -ac 1 -c:a tta -fflags +bitexact tta_8000_mono.tta
ffmpeg -y -f lavfi -i "sine=frequency=330:sample_rate=22050:duration=1.5" -ac 1 -c:a tta -fflags +bitexact tta_22050_mono.tta
ffmpeg -y -f lavfi -i "sine=frequency=440:sample_rate=32000:duration=0.5" -ac 2 -c:a tta -fflags +bitexact tta_32000_stereo.tta
ffmpeg -y -f lavfi -i "sine=frequency=440:sample_rate=96000:duration=0.5" -ac 6 -c:a tta -fflags +bitexact tta_96000_6ch.tta
ffmpeg -y -f lavfi -i "sine=frequency=330:sample_rate=44100:duration=0.3" -ac 1 -c:a pcm_u8 -f wav u8.wav
ffmpeg -y -i u8.wav -c:a tta -fflags +bitexact tta_u8_mono.tta
ffmpeg -y -f lavfi -i "sine=frequency=330:sample_rate=44100:duration=0.3" -ac 1 -sample_fmt s32 -c:a tta -fflags +bitexact tta_s32_mono.tta
```

`ffprobe -v error -show_entries format=format_name,format_long_name,duration,bit_rate,start_time:stream=index,codec_name,codec_long_name,codec_type,sample_fmt,sample_rate,channels,channel_layout,bits_per_sample,bits_per_raw_sample,duration_ts,duration,time_base -of default=noprint_wrappers=1`
and `ffprobe -v error -show_entries packet=pts,dts,duration,size,pos,flags -of csv=p=0`:

## `tta_8000_mono.tta`
sha256 `16308791d5946379391f81e36619de6679c4ee31d55340020c6d38a718326f81`, 2341 bytes
```
index=0
codec_name=tta
codec_long_name=TTA (True Audio)
codec_type=audio
sample_fmt=s16
sample_rate=8000
channels=1
channel_layout=unknown
bits_per_sample=0
time_base=1/8000
duration_ts=4000
duration=0.500000
bits_per_raw_sample=16
format_name=tta
format_long_name=TTA (True Audio)
start_time=0.000000
duration=0.500000
bit_rate=37456
packets:
0,0,4000,2311,30,K__
```

## `tta_22050_mono.tta`
sha256 `8b7ed45f4e9cb99de7857e8c2fa4fb048cff44ce170e71bf32ac7fb330f81fd9`, 13115 bytes
```
index=0
codec_name=tta
codec_long_name=TTA (True Audio)
codec_type=audio
sample_fmt=s16
sample_rate=22050
channels=1
channel_layout=unknown
bits_per_sample=0
time_base=1/22050
duration_ts=33075
duration=1.500000
bits_per_raw_sample=16
format_name=tta
format_long_name=TTA (True Audio)
start_time=0.000000
duration=1.500000
bit_rate=69946
packets:
0,0,23040,8997,34,K__
23040,23040,10035,4084,9031,K__
```

## `tta_32000_stereo.tta`
sha256 `554ab133799d80ed8aeb90c752ceb70511d753542a04a00d743f991d4b517509`, 8034 bytes
```
index=0
codec_name=tta
codec_long_name=TTA (True Audio)
codec_type=audio
sample_fmt=s16
sample_rate=32000
channels=2
channel_layout=stereo
bits_per_sample=0
time_base=1/32000
duration_ts=16000
duration=0.500000
bits_per_raw_sample=16
format_name=tta
format_long_name=TTA (True Audio)
start_time=0.000000
duration=0.500000
bit_rate=128544
packets:
0,0,16000,8004,30,K__
```

## `tta_96000_6ch.tta`
sha256 `b255ebdf065897c50e3a2cfe1d11eadd6098022ab318a39c1353fcdf9a05e6be`, 53323 bytes
```
index=0
codec_name=tta
codec_long_name=TTA (True Audio)
codec_type=audio
sample_fmt=s16
sample_rate=96000
channels=6
channel_layout=5.1
bits_per_sample=0
time_base=1/96000
duration_ts=48000
duration=0.500000
bits_per_raw_sample=16
format_name=tta
format_long_name=TTA (True Audio)
start_time=0.000000
duration=0.500000
bit_rate=853168
packets:
0,0,48000,53293,30,K__
```

## `tta_u8_mono.tta`
sha256 `1c3a18aa81b224074ac886ce3987e68e6b197361c4d7fd1a2cd97ab3ae45c270`, 2832 bytes
```
index=0
codec_name=tta
codec_long_name=TTA (True Audio)
codec_type=audio
sample_fmt=u8
sample_rate=44100
channels=1
channel_layout=unknown
bits_per_sample=0
time_base=1/44100
duration_ts=13230
duration=0.300000
bits_per_raw_sample=8
format_name=tta
format_long_name=TTA (True Audio)
start_time=0.000000
duration=0.300000
bit_rate=75520
packets:
0,0,13230,2802,30,K__
```

## `tta_s32_mono.tta`
sha256 `9ec0ad55c7e03d1f5a6711154022cb91d6fce45c8fc1707d31e435886498a41f`, 17571 bytes
```
index=0
codec_name=tta
codec_long_name=TTA (True Audio)
codec_type=audio
sample_fmt=s32
sample_rate=44100
channels=1
channel_layout=unknown
bits_per_sample=0
time_base=1/44100
duration_ts=13230
duration=0.300000
bits_per_raw_sample=24
format_name=tta
format_long_name=TTA (True Audio)
start_time=0.000000
duration=0.300000
bit_rate=468560
packets:
0,0,13230,17541,30,K__
```

`oracle_tta_rates.rs` checks every stream/format field above, the packet
metadata and payload bytes, `probe_bytes() == 80`, the full demux -> mux
roundtrip byte-for-byte, and `read_seek_flags()` with and without
`AVSEEK_FLAG_BACKWARD` at every frame timestamp.
