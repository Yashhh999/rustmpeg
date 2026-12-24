//! Oracle differential for the filters68 filters (bandpass, lowshelf,
//! highshelf, tiltshelf, biquad), all from `libavfilter/af_biquads.c`.
//!
//! Fixtures under `tests/fixtures/` (`f68_*.hex`) were generated with system
//! ffmpeg 9.1 in `C:\Users\gupta\AppData\Local\Temp\opencode\w325_filters68`
//! from one `aevalsrc` expression (44100 Hz stereo, 0.1 s = 4410 samples):
//!
//! ```text
//! aevalsrc=0.5*sin(2*PI*440*t)+0.3*sin(2*PI*1234*t)|0.4*cos(2*PI*777*t)+0.2*sin(2*PI*3100*t):s=44100:d=0.1
//! ```
//!
//! Inputs were written with `aformat=sample_fmts=<fltp|s16|s32|dbl>:
//! channel_layouts=stereo` as `f32le`/`s16le`/`s32le`/`f64le`:
//! - `f68_in_fltp.hex` (35280 bytes), `f68_in_s16.hex` (17640 bytes),
//!   `f68_in_s32.hex` (35280 bytes), `f68_in_f64.hex` (70560 bytes).
//!
//! Every output was produced with the following shape (one explicit filter
//! per run, `-cpuflags 0 -filter_threads 1 -fps_mode passthrough`):
//!
//! ```text
//! ffmpeg -y -hide_banner -loglevel error -cpuflags 0 -filter_threads 1 -f f32le -ar 44100 -ac 2 -i C:\Users\gupta\AppData\Local\Temp\opencode\w325_filters68\raw\in_fltp.raw -af bandpass -f f32le -fps_mode passthrough C:\Users\gupta\AppData\Local\Temp\opencode\w325_filters68\raw\bandpass_default.raw
//! ffmpeg -y -hide_banner -loglevel error -cpuflags 0 -filter_threads 1 -f f32le -ar 44100 -ac 2 -i C:\Users\gupta\AppData\Local\Temp\opencode\w325_filters68\raw\in_fltp.raw -af lowshelf -f f32le -fps_mode passthrough C:\Users\gupta\AppData\Local\Temp\opencode\w325_filters68\raw\lowshelf_default.raw
//! ffmpeg -y -hide_banner -loglevel error -cpuflags 0 -filter_threads 1 -f f32le -ar 44100 -ac 2 -i C:\Users\gupta\AppData\Local\Temp\opencode\w325_filters68\raw\in_fltp.raw -af highshelf -f f32le -fps_mode passthrough C:\Users\gupta\AppData\Local\Temp\opencode\w325_filters68\raw\highshelf_default.raw
//! ffmpeg -y -hide_banner -loglevel error -cpuflags 0 -filter_threads 1 -f f32le -ar 44100 -ac 2 -i C:\Users\gupta\AppData\Local\Temp\opencode\w325_filters68\raw\in_fltp.raw -af tiltshelf -f f32le -fps_mode passthrough C:\Users\gupta\AppData\Local\Temp\opencode\w325_filters68\raw\tiltshelf_default.raw
//! ffmpeg -y -hide_banner -loglevel error -cpuflags 0 -filter_threads 1 -f f32le -ar 44100 -ac 2 -i C:\Users\gupta\AppData\Local\Temp\opencode\w325_filters68\raw\in_fltp.raw -af biquad -f f32le -fps_mode passthrough C:\Users\gupta\AppData\Local\Temp\opencode\w325_filters68\raw\biquad_default.raw
//! ffmpeg -y -hide_banner -loglevel error -cpuflags 0 -filter_threads 1 -f f32le -ar 44100 -ac 2 -i C:\Users\gupta\AppData\Local\Temp\opencode\w325_filters68\raw\in_fltp.raw -af bandpass=frequency=1200:width_type=q:width=2:csg=1:mix=0.8:normalize=1 -f f32le -fps_mode passthrough C:\Users\gupta\AppData\Local\Temp\opencode\w325_filters68\raw\bp_csg.raw
//! ffmpeg -y -hide_banner -loglevel error -cpuflags 0 -filter_threads 1 -f f32le -ar 44100 -ac 2 -i C:\Users\gupta\AppData\Local\Temp\opencode\w325_filters68\raw\in_fltp.raw -af bandpass=frequency=800:width_type=h:width=500 -f f32le -fps_mode passthrough C:\Users\gupta\AppData\Local\Temp\opencode\w325_filters68\raw\bp_hertz.raw
//! ffmpeg -y -hide_banner -loglevel error -cpuflags 0 -filter_threads 1 -f f32le -ar 44100 -ac 2 -i C:\Users\gupta\AppData\Local\Temp\opencode\w325_filters68\raw\in_fltp.raw -af bandpass=frequency=1000:width_type=o:width=1.5:transform=dii -f f32le -fps_mode passthrough C:\Users\gupta\AppData\Local\Temp\opencode\w325_filters68\raw\bp_octave_dii.raw
//! ffmpeg -y -hide_banner -loglevel error -cpuflags 0 -filter_threads 1 -f f32le -ar 44100 -ac 2 -i C:\Users\gupta\AppData\Local\Temp\opencode\w325_filters68\raw\in_fltp.raw -af bandpass=frequency=2000:width_type=k:width=1:mix=0.5 -f f32le -fps_mode passthrough C:\Users\gupta\AppData\Local\Temp\opencode\w325_filters68\raw\bp_khz_mix.raw
//! ffmpeg -y -hide_banner -loglevel error -cpuflags 0 -filter_threads 1 -f f32le -ar 44100 -ac 2 -i C:\Users\gupta\AppData\Local\Temp\opencode\w325_filters68\raw\in_fltp.raw -af bandpass=frequency=1000:width_type=s:width=2:normalize=1 -f f32le -fps_mode passthrough C:\Users\gupta\AppData\Local\Temp\opencode\w325_filters68\raw\bp_slope.raw
//! ffmpeg -y -hide_banner -loglevel error -cpuflags 0 -filter_threads 1 -f s16le -ar 44100 -ac 2 -i C:\Users\gupta\AppData\Local\Temp\opencode\w325_filters68\raw\in_s16.raw -af bandpass=frequency=1000:width=1:precision=s16 -f s16le -fps_mode passthrough C:\Users\gupta\AppData\Local\Temp\opencode\w325_filters68\raw\bp_s16.raw
//! ffmpeg -y -hide_banner -loglevel error -cpuflags 0 -filter_threads 1 -f s32le -ar 44100 -ac 2 -i C:\Users\gupta\AppData\Local\Temp\opencode\w325_filters68\raw\in_s32.raw -af bandpass=frequency=1000:width=1:precision=s32 -f s32le -fps_mode passthrough C:\Users\gupta\AppData\Local\Temp\opencode\w325_filters68\raw\bp_s32.raw
//! ffmpeg -y -hide_banner -loglevel error -cpuflags 0 -filter_threads 1 -f f64le -ar 44100 -ac 2 -i C:\Users\gupta\AppData\Local\Temp\opencode\w325_filters68\raw\in_f64.raw -af bandpass=frequency=1000:width=1:precision=f64 -f f64le -fps_mode passthrough C:\Users\gupta\AppData\Local\Temp\opencode\w325_filters68\raw\bp_f64.raw
//! ffmpeg -y -hide_banner -loglevel error -cpuflags 0 -filter_threads 1 -f f32le -ar 44100 -ac 2 -i C:\Users\gupta\AppData\Local\Temp\opencode\w325_filters68\raw\in_fltp.raw -af bandpass=frequency=1000:width=1:transform=zdf -f f32le -fps_mode passthrough C:\Users\gupta\AppData\Local\Temp\opencode\w325_filters68\raw\bp_zdf.raw
//! ffmpeg -y -hide_banner -loglevel error -cpuflags 0 -filter_threads 1 -f f32le -ar 44100 -ac 2 -i C:\Users\gupta\AppData\Local\Temp\opencode\w325_filters68\raw\in_fltp.raw -af bandpass=frequency=1000:width=1:csg=1:transform=zdf -f f32le -fps_mode passthrough C:\Users\gupta\AppData\Local\Temp\opencode\w325_filters68\raw\bp_zdf_csg.raw
//! ffmpeg -y -hide_banner -loglevel error -cpuflags 0 -filter_threads 1 -f f32le -ar 44100 -ac 2 -i C:\Users\gupta\AppData\Local\Temp\opencode\w325_filters68\raw\in_fltp.raw -af bandpass=frequency=1000:width=1:transform=latt -f f32le -fps_mode passthrough C:\Users\gupta\AppData\Local\Temp\opencode\w325_filters68\raw\bp_latt.raw
//! ffmpeg -y -hide_banner -loglevel error -cpuflags 0 -filter_threads 1 -f f32le -ar 44100 -ac 2 -i C:\Users\gupta\AppData\Local\Temp\opencode\w325_filters68\raw\in_fltp.raw -af bandpass=frequency=1000:width=1:transform=svf -f f32le -fps_mode passthrough C:\Users\gupta\AppData\Local\Temp\opencode\w325_filters68\raw\bp_svf.raw
//! ffmpeg -y -hide_banner -loglevel error -cpuflags 0 -filter_threads 1 -f f32le -ar 44100 -ac 2 -i C:\Users\gupta\AppData\Local\Temp\opencode\w325_filters68\raw\in_fltp.raw -af bandpass=frequency=1200:channels=FL -f f32le -fps_mode passthrough C:\Users\gupta\AppData\Local\Temp\opencode\w325_filters68\raw\bp_channels_fl.raw
//! ffmpeg -y -hide_banner -loglevel error -cpuflags 0 -filter_threads 1 -f f32le -ar 44100 -ac 2 -i C:\Users\gupta\AppData\Local\Temp\opencode\w325_filters68\raw\in_fltp.raw -af bandpass=frequency=1000:width=1:blocksize=512 -f f32le -fps_mode passthrough C:\Users\gupta\AppData\Local\Temp\opencode\w325_filters68\raw\bp_blocksize.raw
//! ffmpeg -y -hide_banner -loglevel error -cpuflags 0 -filter_threads 1 -f f32le -ar 44100 -ac 2 -i C:\Users\gupta\AppData\Local\Temp\opencode\w325_filters68\raw\in_fltp.raw -af bandpass=frequency=0 -f f32le -fps_mode passthrough C:\Users\gupta\AppData\Local\Temp\opencode\w325_filters68\raw\bp_bypass.raw
//! ffmpeg -y -hide_banner -loglevel error -cpuflags 0 -filter_threads 1 -f f32le -ar 44100 -ac 2 -i C:\Users\gupta\AppData\Local\Temp\opencode\w325_filters68\raw\in_fltp.raw -af bandpass=frequency=0:blocksize=512 -f f32le -fps_mode passthrough C:\Users\gupta\AppData\Local\Temp\opencode\w325_filters68\raw\bp_bypass_block.raw
//! ffmpeg -y -hide_banner -loglevel error -cpuflags 0 -filter_threads 1 -f f32le -ar 44100 -ac 2 -i C:\Users\gupta\AppData\Local\Temp\opencode\w325_filters68\raw\in_fltp.raw -af bandpass=1000:h:200:1:0.7 -f f32le -fps_mode passthrough C:\Users\gupta\AppData\Local\Temp\opencode\w325_filters68\raw\bp_positional.raw
//! ffmpeg -y -hide_banner -loglevel error -cpuflags 0 -filter_threads 1 -f f32le -ar 44100 -ac 2 -i C:\Users\gupta\AppData\Local\Temp\opencode\w325_filters68\raw\in_fltp.raw -af lowshelf=frequency=150:width_type=o:width=1.5:gain=-9:mix=0.7:normalize=1 -f f32le -fps_mode passthrough C:\Users\gupta\AppData\Local\Temp\opencode\w325_filters68\raw\ls_custom.raw
//! ffmpeg -y -hide_banner -loglevel error -cpuflags 0 -filter_threads 1 -f f32le -ar 44100 -ac 2 -i C:\Users\gupta\AppData\Local\Temp\opencode\w325_filters68\raw\in_fltp.raw -af lowshelf=frequency=200:gain=6:poles=1:width_type=s:width=2 -f f32le -fps_mode passthrough C:\Users\gupta\AppData\Local\Temp\opencode\w325_filters68\raw\ls_poles1.raw
//! ffmpeg -y -hide_banner -loglevel error -cpuflags 0 -filter_threads 1 -f f32le -ar 44100 -ac 2 -i C:\Users\gupta\AppData\Local\Temp\opencode\w325_filters68\raw\in_fltp.raw -af lowshelf=frequency=200:gain=-9:transform=zdf -f f32le -fps_mode passthrough C:\Users\gupta\AppData\Local\Temp\opencode\w325_filters68\raw\ls_zdf.raw
//! ffmpeg -y -hide_banner -loglevel error -cpuflags 0 -filter_threads 1 -f f32le -ar 44100 -ac 2 -i C:\Users\gupta\AppData\Local\Temp\opencode\w325_filters68\raw\in_fltp.raw -af lowshelf=frequency=200:gain=6:poles=1:transform=zdf -f f32le -fps_mode passthrough C:\Users\gupta\AppData\Local\Temp\opencode\w325_filters68\raw\ls_zdf_poles1.raw
//! ffmpeg -y -hide_banner -loglevel error -cpuflags 0 -filter_threads 1 -f f32le -ar 44100 -ac 2 -i C:\Users\gupta\AppData\Local\Temp\opencode\w325_filters68\raw\in_fltp.raw -af lowshelf=frequency=120:gain=9:normalize=1 -f f32le -fps_mode passthrough C:\Users\gupta\AppData\Local\Temp\opencode\w325_filters68\raw\ls_normalize.raw
//! ffmpeg -y -hide_banner -loglevel error -cpuflags 0 -filter_threads 1 -f s16le -ar 44100 -ac 2 -i C:\Users\gupta\AppData\Local\Temp\opencode\w325_filters68\raw\in_s16.raw -af lowshelf=frequency=100:gain=6:precision=s16 -f s16le -fps_mode passthrough C:\Users\gupta\AppData\Local\Temp\opencode\w325_filters68\raw\ls_s16.raw
//! ffmpeg -y -hide_banner -loglevel error -cpuflags 0 -filter_threads 1 -f s32le -ar 44100 -ac 2 -i C:\Users\gupta\AppData\Local\Temp\opencode\w325_filters68\raw\in_s32.raw -af lowshelf=frequency=100:gain=-6:precision=s32 -f s32le -fps_mode passthrough C:\Users\gupta\AppData\Local\Temp\opencode\w325_filters68\raw\ls_s32.raw
//! ffmpeg -y -hide_banner -loglevel error -cpuflags 0 -filter_threads 1 -f f64le -ar 44100 -ac 2 -i C:\Users\gupta\AppData\Local\Temp\opencode\w325_filters68\raw\in_f64.raw -af lowshelf=frequency=100:gain=6:precision=f64 -f f64le -fps_mode passthrough C:\Users\gupta\AppData\Local\Temp\opencode\w325_filters68\raw\ls_f64.raw
//! ffmpeg -y -hide_banner -loglevel error -cpuflags 0 -filter_threads 1 -f f32le -ar 44100 -ac 2 -i C:\Users\gupta\AppData\Local\Temp\opencode\w325_filters68\raw\in_fltp.raw -af lowshelf=frequency=200:gain=6:transform=dii -f f32le -fps_mode passthrough C:\Users\gupta\AppData\Local\Temp\opencode\w325_filters68\raw\ls_dii.raw
//! ffmpeg -y -hide_banner -loglevel error -cpuflags 0 -filter_threads 1 -f f32le -ar 44100 -ac 2 -i C:\Users\gupta\AppData\Local\Temp\opencode\w325_filters68\raw\in_fltp.raw -af lowshelf=frequency=200:gain=6:transform=tdii -f f32le -fps_mode passthrough C:\Users\gupta\AppData\Local\Temp\opencode\w325_filters68\raw\ls_tdii.raw
//! ffmpeg -y -hide_banner -loglevel error -cpuflags 0 -filter_threads 1 -f f32le -ar 44100 -ac 2 -i C:\Users\gupta\AppData\Local\Temp\opencode\w325_filters68\raw\in_fltp.raw -af lowshelf=frequency=200:gain=6:transform=latt -f f32le -fps_mode passthrough C:\Users\gupta\AppData\Local\Temp\opencode\w325_filters68\raw\ls_latt.raw
//! ffmpeg -y -hide_banner -loglevel error -cpuflags 0 -filter_threads 1 -f f32le -ar 44100 -ac 2 -i C:\Users\gupta\AppData\Local\Temp\opencode\w325_filters68\raw\in_fltp.raw -af lowshelf=frequency=200:gain=6:transform=svf -f f32le -fps_mode passthrough C:\Users\gupta\AppData\Local\Temp\opencode\w325_filters68\raw\ls_svf.raw
//! ffmpeg -y -hide_banner -loglevel error -cpuflags 0 -filter_threads 1 -f f32le -ar 44100 -ac 2 -i C:\Users\gupta\AppData\Local\Temp\opencode\w325_filters68\raw\in_fltp.raw -af lowshelf=frequency=150:gain=9:channels=FR -f f32le -fps_mode passthrough C:\Users\gupta\AppData\Local\Temp\opencode\w325_filters68\raw\ls_channels_fr.raw
//! ffmpeg -y -hide_banner -loglevel error -cpuflags 0 -filter_threads 1 -f f32le -ar 44100 -ac 2 -i C:\Users\gupta\AppData\Local\Temp\opencode\w325_filters68\raw\in_fltp.raw -af lowshelf=frequency=150:gain=6:blocksize=500 -f f32le -fps_mode passthrough C:\Users\gupta\AppData\Local\Temp\opencode\w325_filters68\raw\ls_blocksize.raw
//! ffmpeg -y -hide_banner -loglevel error -cpuflags 0 -filter_threads 1 -f f32le -ar 44100 -ac 2 -i C:\Users\gupta\AppData\Local\Temp\opencode\w325_filters68\raw\in_fltp.raw -af lowshelf=frequency=150:gain=6:width=0 -f f32le -fps_mode passthrough C:\Users\gupta\AppData\Local\Temp\opencode\w325_filters68\raw\ls_bypass_width.raw
//! ffmpeg -y -hide_banner -loglevel error -cpuflags 0 -filter_threads 1 -f f32le -ar 44100 -ac 2 -i C:\Users\gupta\AppData\Local\Temp\opencode\w325_filters68\raw\in_fltp.raw -af lowshelf=150:q:2:6:1:0.5:all:1:di:f32:512 -f f32le -fps_mode passthrough C:\Users\gupta\AppData\Local\Temp\opencode\w325_filters68\raw\ls_positional.raw
//! ffmpeg -y -hide_banner -loglevel error -cpuflags 0 -filter_threads 1 -f f32le -ar 44100 -ac 2 -i C:\Users\gupta\AppData\Local\Temp\opencode\w325_filters68\raw\in_fltp.raw -af highshelf=frequency=2500:width_type=h:width=800:gain=6:poles=2:normalize=1 -f f32le -fps_mode passthrough C:\Users\gupta\AppData\Local\Temp\opencode\w325_filters68\raw\hs_custom.raw
//! ffmpeg -y -hide_banner -loglevel error -cpuflags 0 -filter_threads 1 -f f32le -ar 44100 -ac 2 -i C:\Users\gupta\AppData\Local\Temp\opencode\w325_filters68\raw\in_fltp.raw -af highshelf=frequency=3000:gain=-6:poles=1:mix=0.5 -f f32le -fps_mode passthrough C:\Users\gupta\AppData\Local\Temp\opencode\w325_filters68\raw\hs_poles1.raw
//! ffmpeg -y -hide_banner -loglevel error -cpuflags 0 -filter_threads 1 -f f32le -ar 44100 -ac 2 -i C:\Users\gupta\AppData\Local\Temp\opencode\w325_filters68\raw\in_fltp.raw -af highshelf=frequency=3000:gain=9:transform=zdf -f f32le -fps_mode passthrough C:\Users\gupta\AppData\Local\Temp\opencode\w325_filters68\raw\hs_zdf.raw
//! ffmpeg -y -hide_banner -loglevel error -cpuflags 0 -filter_threads 1 -f f32le -ar 44100 -ac 2 -i C:\Users\gupta\AppData\Local\Temp\opencode\w325_filters68\raw\in_fltp.raw -af highshelf=frequency=2000:gain=-6:poles=1:transform=zdf -f f32le -fps_mode passthrough C:\Users\gupta\AppData\Local\Temp\opencode\w325_filters68\raw\hs_zdf_poles1.raw
//! ffmpeg -y -hide_banner -loglevel error -cpuflags 0 -filter_threads 1 -f s16le -ar 44100 -ac 2 -i C:\Users\gupta\AppData\Local\Temp\opencode\w325_filters68\raw\in_s16.raw -af highshelf=frequency=3000:gain=6:precision=s16 -f s16le -fps_mode passthrough C:\Users\gupta\AppData\Local\Temp\opencode\w325_filters68\raw\hs_s16.raw
//! ffmpeg -y -hide_banner -loglevel error -cpuflags 0 -filter_threads 1 -f s32le -ar 44100 -ac 2 -i C:\Users\gupta\AppData\Local\Temp\opencode\w325_filters68\raw\in_s32.raw -af highshelf=frequency=3000:gain=-6:precision=s32 -f s32le -fps_mode passthrough C:\Users\gupta\AppData\Local\Temp\opencode\w325_filters68\raw\hs_s32.raw
//! ffmpeg -y -hide_banner -loglevel error -cpuflags 0 -filter_threads 1 -f f64le -ar 44100 -ac 2 -i C:\Users\gupta\AppData\Local\Temp\opencode\w325_filters68\raw\in_f64.raw -af highshelf=frequency=3000:gain=6:precision=f64 -f f64le -fps_mode passthrough C:\Users\gupta\AppData\Local\Temp\opencode\w325_filters68\raw\hs_f64.raw
//! ffmpeg -y -hide_banner -loglevel error -cpuflags 0 -filter_threads 1 -f f32le -ar 44100 -ac 2 -i C:\Users\gupta\AppData\Local\Temp\opencode\w325_filters68\raw\in_fltp.raw -af highshelf=frequency=3000:gain=6:transform=dii -f f32le -fps_mode passthrough C:\Users\gupta\AppData\Local\Temp\opencode\w325_filters68\raw\hs_dii.raw
//! ffmpeg -y -hide_banner -loglevel error -cpuflags 0 -filter_threads 1 -f f32le -ar 44100 -ac 2 -i C:\Users\gupta\AppData\Local\Temp\opencode\w325_filters68\raw\in_fltp.raw -af highshelf=frequency=3000:gain=6:transform=tdi -f f32le -fps_mode passthrough C:\Users\gupta\AppData\Local\Temp\opencode\w325_filters68\raw\hs_tdi.raw
//! ffmpeg -y -hide_banner -loglevel error -cpuflags 0 -filter_threads 1 -f f32le -ar 44100 -ac 2 -i C:\Users\gupta\AppData\Local\Temp\opencode\w325_filters68\raw\in_fltp.raw -af highshelf=frequency=3000:gain=6:transform=latt -f f32le -fps_mode passthrough C:\Users\gupta\AppData\Local\Temp\opencode\w325_filters68\raw\hs_latt.raw
//! ffmpeg -y -hide_banner -loglevel error -cpuflags 0 -filter_threads 1 -f f32le -ar 44100 -ac 2 -i C:\Users\gupta\AppData\Local\Temp\opencode\w325_filters68\raw\in_fltp.raw -af highshelf=frequency=3000:gain=6:transform=svf -f f32le -fps_mode passthrough C:\Users\gupta\AppData\Local\Temp\opencode\w325_filters68\raw\hs_svf.raw
//! ffmpeg -y -hide_banner -loglevel error -cpuflags 0 -filter_threads 1 -f f32le -ar 44100 -ac 2 -i C:\Users\gupta\AppData\Local\Temp\opencode\w325_filters68\raw\in_fltp.raw -af highshelf=frequency=3000:gain=6:channels=FL -f f32le -fps_mode passthrough C:\Users\gupta\AppData\Local\Temp\opencode\w325_filters68\raw\hs_channels_fl.raw
//! ffmpeg -y -hide_banner -loglevel error -cpuflags 0 -filter_threads 1 -f f32le -ar 44100 -ac 2 -i C:\Users\gupta\AppData\Local\Temp\opencode\w325_filters68\raw\in_fltp.raw -af highshelf=frequency=3000:gain=6:blocksize=630 -f f32le -fps_mode passthrough C:\Users\gupta\AppData\Local\Temp\opencode\w325_filters68\raw\hs_blocksize.raw
//! ffmpeg -y -hide_banner -loglevel error -cpuflags 0 -filter_threads 1 -f f32le -ar 44100 -ac 2 -i C:\Users\gupta\AppData\Local\Temp\opencode\w325_filters68\raw\in_fltp.raw -af highshelf=frequency=0:gain=6 -f f32le -fps_mode passthrough C:\Users\gupta\AppData\Local\Temp\opencode\w325_filters68\raw\hs_bypass.raw
//! ffmpeg -y -hide_banner -loglevel error -cpuflags 0 -filter_threads 1 -f f32le -ar 44100 -ac 2 -i C:\Users\gupta\AppData\Local\Temp\opencode\w325_filters68\raw\in_fltp.raw -af highshelf=3000:q:0.5:6:2:1:all:0:di:f32:512 -f f32le -fps_mode passthrough C:\Users\gupta\AppData\Local\Temp\opencode\w325_filters68\raw\hs_positional.raw
//! ffmpeg -y -hide_banner -loglevel error -cpuflags 0 -filter_threads 1 -f f32le -ar 44100 -ac 2 -i C:\Users\gupta\AppData\Local\Temp\opencode\w325_filters68\raw\in_fltp.raw -af tiltshelf=frequency=1000:width_type=q:width=2:gain=6:mix=0.8:normalize=1 -f f32le -fps_mode passthrough C:\Users\gupta\AppData\Local\Temp\opencode\w325_filters68\raw\ts_custom.raw
//! ffmpeg -y -hide_banner -loglevel error -cpuflags 0 -filter_threads 1 -f f32le -ar 44100 -ac 2 -i C:\Users\gupta\AppData\Local\Temp\opencode\w325_filters68\raw\in_fltp.raw -af tiltshelf=frequency=4000:gain=-9:width_type=o:width=1.5 -f f32le -fps_mode passthrough C:\Users\gupta\AppData\Local\Temp\opencode\w325_filters68\raw\ts_neg.raw
//! ffmpeg -y -hide_banner -loglevel error -cpuflags 0 -filter_threads 1 -f f32le -ar 44100 -ac 2 -i C:\Users\gupta\AppData\Local\Temp\opencode\w325_filters68\raw\in_fltp.raw -af tiltshelf=frequency=2000:gain=6:poles=1:width_type=s:width=2 -f f32le -fps_mode passthrough C:\Users\gupta\AppData\Local\Temp\opencode\w325_filters68\raw\ts_poles1.raw
//! ffmpeg -y -hide_banner -loglevel error -cpuflags 0 -filter_threads 1 -f f32le -ar 44100 -ac 2 -i C:\Users\gupta\AppData\Local\Temp\opencode\w325_filters68\raw\in_fltp.raw -af tiltshelf=frequency=1500:gain=6:transform=zdf -f f32le -fps_mode passthrough C:\Users\gupta\AppData\Local\Temp\opencode\w325_filters68\raw\ts_zdf.raw
//! ffmpeg -y -hide_banner -loglevel error -cpuflags 0 -filter_threads 1 -f f32le -ar 44100 -ac 2 -i C:\Users\gupta\AppData\Local\Temp\opencode\w325_filters68\raw\in_fltp.raw -af tiltshelf=frequency=1500:gain=-6:transform=zdf -f f32le -fps_mode passthrough C:\Users\gupta\AppData\Local\Temp\opencode\w325_filters68\raw\ts_zdf_neg.raw
//! ffmpeg -y -hide_banner -loglevel error -cpuflags 0 -filter_threads 1 -f f32le -ar 44100 -ac 2 -i C:\Users\gupta\AppData\Local\Temp\opencode\w325_filters68\raw\in_fltp.raw -af tiltshelf=frequency=1500:gain=6:width_type=s:width=2:transform=zdf -f f32le -fps_mode passthrough C:\Users\gupta\AppData\Local\Temp\opencode\w325_filters68\raw\ts_zdf_slope.raw
//! ffmpeg -y -hide_banner -loglevel error -cpuflags 0 -filter_threads 1 -f s16le -ar 44100 -ac 2 -i C:\Users\gupta\AppData\Local\Temp\opencode\w325_filters68\raw\in_s16.raw -af tiltshelf=frequency=3000:gain=6:precision=s16 -f s16le -fps_mode passthrough C:\Users\gupta\AppData\Local\Temp\opencode\w325_filters68\raw\ts_s16.raw
//! ffmpeg -y -hide_banner -loglevel error -cpuflags 0 -filter_threads 1 -f s32le -ar 44100 -ac 2 -i C:\Users\gupta\AppData\Local\Temp\opencode\w325_filters68\raw\in_s32.raw -af tiltshelf=frequency=3000:gain=-6:precision=s32 -f s32le -fps_mode passthrough C:\Users\gupta\AppData\Local\Temp\opencode\w325_filters68\raw\ts_s32.raw
//! ffmpeg -y -hide_banner -loglevel error -cpuflags 0 -filter_threads 1 -f f64le -ar 44100 -ac 2 -i C:\Users\gupta\AppData\Local\Temp\opencode\w325_filters68\raw\in_f64.raw -af tiltshelf=frequency=3000:gain=6:precision=f64 -f f64le -fps_mode passthrough C:\Users\gupta\AppData\Local\Temp\opencode\w325_filters68\raw\ts_f64.raw
//! ffmpeg -y -hide_banner -loglevel error -cpuflags 0 -filter_threads 1 -f f32le -ar 44100 -ac 2 -i C:\Users\gupta\AppData\Local\Temp\opencode\w325_filters68\raw\in_fltp.raw -af tiltshelf=frequency=1000:gain=6:transform=dii -f f32le -fps_mode passthrough C:\Users\gupta\AppData\Local\Temp\opencode\w325_filters68\raw\ts_dii.raw
//! ffmpeg -y -hide_banner -loglevel error -cpuflags 0 -filter_threads 1 -f f32le -ar 44100 -ac 2 -i C:\Users\gupta\AppData\Local\Temp\opencode\w325_filters68\raw\in_fltp.raw -af tiltshelf=frequency=1000:gain=6:transform=tdii -f f32le -fps_mode passthrough C:\Users\gupta\AppData\Local\Temp\opencode\w325_filters68\raw\ts_tdii.raw
//! ffmpeg -y -hide_banner -loglevel error -cpuflags 0 -filter_threads 1 -f f32le -ar 44100 -ac 2 -i C:\Users\gupta\AppData\Local\Temp\opencode\w325_filters68\raw\in_fltp.raw -af tiltshelf=frequency=1000:gain=6:transform=latt -f f32le -fps_mode passthrough C:\Users\gupta\AppData\Local\Temp\opencode\w325_filters68\raw\ts_latt.raw
//! ffmpeg -y -hide_banner -loglevel error -cpuflags 0 -filter_threads 1 -f f32le -ar 44100 -ac 2 -i C:\Users\gupta\AppData\Local\Temp\opencode\w325_filters68\raw\in_fltp.raw -af tiltshelf=frequency=1000:gain=6:transform=svf -f f32le -fps_mode passthrough C:\Users\gupta\AppData\Local\Temp\opencode\w325_filters68\raw\ts_svf.raw
//! ffmpeg -y -hide_banner -loglevel error -cpuflags 0 -filter_threads 1 -f f32le -ar 44100 -ac 2 -i C:\Users\gupta\AppData\Local\Temp\opencode\w325_filters68\raw\in_fltp.raw -af tiltshelf=frequency=1000:gain=9:channels=FR -f f32le -fps_mode passthrough C:\Users\gupta\AppData\Local\Temp\opencode\w325_filters68\raw\ts_channels_fr.raw
//! ffmpeg -y -hide_banner -loglevel error -cpuflags 0 -filter_threads 1 -f f32le -ar 44100 -ac 2 -i C:\Users\gupta\AppData\Local\Temp\opencode\w325_filters68\raw\in_fltp.raw -af tiltshelf=frequency=1000:gain=6:blocksize=400 -f f32le -fps_mode passthrough C:\Users\gupta\AppData\Local\Temp\opencode\w325_filters68\raw\ts_blocksize.raw
//! ffmpeg -y -hide_banner -loglevel error -cpuflags 0 -filter_threads 1 -f f32le -ar 44100 -ac 2 -i C:\Users\gupta\AppData\Local\Temp\opencode\w325_filters68\raw\in_fltp.raw -af tiltshelf=frequency=0:gain=6 -f f32le -fps_mode passthrough C:\Users\gupta\AppData\Local\Temp\opencode\w325_filters68\raw\ts_bypass.raw
//! ffmpeg -y -hide_banner -loglevel error -cpuflags 0 -filter_threads 1 -f f32le -ar 44100 -ac 2 -i C:\Users\gupta\AppData\Local\Temp\opencode\w325_filters68\raw\in_fltp.raw -af tiltshelf=1000:q:2:6:1:0.5:all:1:di:f32:512 -f f32le -fps_mode passthrough C:\Users\gupta\AppData\Local\Temp\opencode\w325_filters68\raw\ts_positional.raw
//! ffmpeg -y -hide_banner -loglevel error -cpuflags 0 -filter_threads 1 -f f32le -ar 44100 -ac 2 -i C:\Users\gupta\AppData\Local\Temp\opencode\w325_filters68\raw\in_fltp.raw -af biquad=a0=1.5:a1=-0.5:a2=0.1:b0=0.25:b1=0.5:b2=0.25 -f f32le -fps_mode passthrough C:\Users\gupta\AppData\Local\Temp\opencode\w325_filters68\raw\bq_custom.raw
//! ffmpeg -y -hide_banner -loglevel error -cpuflags 0 -filter_threads 1 -f f32le -ar 44100 -ac 2 -i C:\Users\gupta\AppData\Local\Temp\opencode\w325_filters68\raw\in_fltp.raw -af biquad=a0=1:a1=-0.6:a2=0.2:b0=1:b1=0.4:b2=0.1:mix=0.75 -f f32le -fps_mode passthrough C:\Users\gupta\AppData\Local\Temp\opencode\w325_filters68\raw\bq_custom_mix.raw
//! ffmpeg -y -hide_banner -loglevel error -cpuflags 0 -filter_threads 1 -f f32le -ar 44100 -ac 2 -i C:\Users\gupta\AppData\Local\Temp\opencode\w325_filters68\raw\in_fltp.raw -af biquad=a0=1:a1=-0.5:a2=0.25:b0=0.5:b1=0.2:b2=0.1:normalize=1 -f f32le -fps_mode passthrough C:\Users\gupta\AppData\Local\Temp\opencode\w325_filters68\raw\bq_normalize.raw
//! ffmpeg -y -hide_banner -loglevel error -cpuflags 0 -filter_threads 1 -f f32le -ar 44100 -ac 2 -i C:\Users\gupta\AppData\Local\Temp\opencode\w325_filters68\raw\in_fltp.raw -af biquad=a0=2:a1=-0.5:a2=0.1:b0=0.25:b1=0.5:b2=0.25:transform=zdf -f f32le -fps_mode passthrough C:\Users\gupta\AppData\Local\Temp\opencode\w325_filters68\raw\bq_zdf.raw
//! ffmpeg -y -hide_banner -loglevel error -cpuflags 0 -filter_threads 1 -f f32le -ar 44100 -ac 2 -i C:\Users\gupta\AppData\Local\Temp\opencode\w325_filters68\raw\in_fltp.raw -af biquad=a0=1:a1=-0.5:a2=0.1:b0=0.25:b1=0.5:b2=0.25:transform=dii -f f32le -fps_mode passthrough C:\Users\gupta\AppData\Local\Temp\opencode\w325_filters68\raw\bq_dii.raw
//! ffmpeg -y -hide_banner -loglevel error -cpuflags 0 -filter_threads 1 -f f32le -ar 44100 -ac 2 -i C:\Users\gupta\AppData\Local\Temp\opencode\w325_filters68\raw\in_fltp.raw -af biquad=a0=1:a1=-0.5:a2=0.1:b0=0.25:b1=0.5:b2=0.25:transform=tdi -f f32le -fps_mode passthrough C:\Users\gupta\AppData\Local\Temp\opencode\w325_filters68\raw\bq_tdi.raw
//! ffmpeg -y -hide_banner -loglevel error -cpuflags 0 -filter_threads 1 -f f32le -ar 44100 -ac 2 -i C:\Users\gupta\AppData\Local\Temp\opencode\w325_filters68\raw\in_fltp.raw -af biquad=a0=1:a1=-0.5:a2=0.1:b0=0.25:b1=0.5:b2=0.25:transform=tdii -f f32le -fps_mode passthrough C:\Users\gupta\AppData\Local\Temp\opencode\w325_filters68\raw\bq_tdii.raw
//! ffmpeg -y -hide_banner -loglevel error -cpuflags 0 -filter_threads 1 -f f32le -ar 44100 -ac 2 -i C:\Users\gupta\AppData\Local\Temp\opencode\w325_filters68\raw\in_fltp.raw -af biquad=a0=1:a1=-0.5:a2=0.1:b0=0.25:b1=0.5:b2=0.25:transform=latt -f f32le -fps_mode passthrough C:\Users\gupta\AppData\Local\Temp\opencode\w325_filters68\raw\bq_latt.raw
//! ffmpeg -y -hide_banner -loglevel error -cpuflags 0 -filter_threads 1 -f f32le -ar 44100 -ac 2 -i C:\Users\gupta\AppData\Local\Temp\opencode\w325_filters68\raw\in_fltp.raw -af biquad=a0=1:a1=-0.5:a2=0.1:b0=0.25:b1=0.5:b2=0.25:transform=svf -f f32le -fps_mode passthrough C:\Users\gupta\AppData\Local\Temp\opencode\w325_filters68\raw\bq_svf.raw
//! ffmpeg -y -hide_banner -loglevel error -cpuflags 0 -filter_threads 1 -f s16le -ar 44100 -ac 2 -i C:\Users\gupta\AppData\Local\Temp\opencode\w325_filters68\raw\in_s16.raw -af biquad=a0=1:a1=-0.5:a2=0.1:b0=0.25:b1=0.5:b2=0.25:precision=s16 -f s16le -fps_mode passthrough C:\Users\gupta\AppData\Local\Temp\opencode\w325_filters68\raw\bq_s16.raw
//! ffmpeg -y -hide_banner -loglevel error -cpuflags 0 -filter_threads 1 -f s32le -ar 44100 -ac 2 -i C:\Users\gupta\AppData\Local\Temp\opencode\w325_filters68\raw\in_s32.raw -af biquad=a0=1:a1=-0.5:a2=0.1:b0=0.25:b1=0.5:b2=0.25:precision=s32 -f s32le -fps_mode passthrough C:\Users\gupta\AppData\Local\Temp\opencode\w325_filters68\raw\bq_s32.raw
//! ffmpeg -y -hide_banner -loglevel error -cpuflags 0 -filter_threads 1 -f f64le -ar 44100 -ac 2 -i C:\Users\gupta\AppData\Local\Temp\opencode\w325_filters68\raw\in_f64.raw -af biquad=a0=1:a1=-0.5:a2=0.1:b0=0.25:b1=0.5:b2=0.25:precision=f64 -f f64le -fps_mode passthrough C:\Users\gupta\AppData\Local\Temp\opencode\w325_filters68\raw\bq_f64.raw
//! ffmpeg -y -hide_banner -loglevel error -cpuflags 0 -filter_threads 1 -f f32le -ar 44100 -ac 2 -i C:\Users\gupta\AppData\Local\Temp\opencode\w325_filters68\raw\in_fltp.raw -af biquad=a0=1:a1=-0.5:a2=0.1:b0=0.25:b1=0.5:b2=0.25:channels=FL -f f32le -fps_mode passthrough C:\Users\gupta\AppData\Local\Temp\opencode\w325_filters68\raw\bq_channels_fl.raw
//! ffmpeg -y -hide_banner -loglevel error -cpuflags 0 -filter_threads 1 -f f32le -ar 44100 -ac 2 -i C:\Users\gupta\AppData\Local\Temp\opencode\w325_filters68\raw\in_fltp.raw -af biquad=a0=1:a1=-0.5:a2=0.1:b0=0.25:b1=0.5:b2=0.25:channels=bogus -f f32le -fps_mode passthrough C:\Users\gupta\AppData\Local\Temp\opencode\w325_filters68\raw\bq_channels_bogus.raw
//! ffmpeg -y -hide_banner -loglevel error -cpuflags 0 -filter_threads 1 -f f32le -ar 44100 -ac 2 -i C:\Users\gupta\AppData\Local\Temp\opencode\w325_filters68\raw\in_fltp.raw -af biquad=a0=1:a1=-0.5:a2=0.1:b0=0.25:b1=0.5:b2=0.25:blocksize=512 -f f32le -fps_mode passthrough C:\Users\gupta\AppData\Local\Temp\opencode\w325_filters68\raw\bq_blocksize.raw
//! ffmpeg -y -hide_banner -loglevel error -cpuflags 0 -filter_threads 1 -f f32le -ar 44100 -ac 2 -i C:\Users\gupta\AppData\Local\Temp\opencode\w325_filters68\raw\in_fltp.raw -af biquad=1:-0.5:0.1:0.25:0.5:0.25:0.75:all:1:dii:f32:256 -f f32le -fps_mode passthrough C:\Users\gupta\AppData\Local\Temp\opencode\w325_filters68\raw\bq_positional.raw
//! ffmpeg -y -hide_banner -loglevel error -cpuflags 0 -filter_threads 1 -f s16le -ar 44100 -ac 2 -i C:\Users\gupta\AppData\Local\Temp\opencode\w325_filters68\raw\in_s16.raw -af biquad=a0=1:a1=-0.5:a2=0.1:b0=100:b1=0:b2=0:precision=s16 -f s16le -fps_mode passthrough C:\Users\gupta\AppData\Local\Temp\opencode\w325_filters68\raw\bq_clip_s16.raw
//! ```
//!
//! Every comparison is byte-exact over the full raw stream (planar audio is
//! packed back before comparing, like the raw muxer does; frame boundaries in
//! the Rust harness are 1024 samples, which does not change the byte stream
//! because the filter is sample-continuous and blocksize mode re-chunks).
//!
//! Log messages (`Invalid frequency and/or width!` and the per-channel
//! clipping warning) are checked in the unit tests in `filters68.rs`; the
//! oracle runs use `-loglevel error` and compare the raw streams.

#![allow(
    clippy::many_single_char_names,
    clippy::needless_range_loop,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::cast_possible_truncation,
    clippy::needless_borrow
)]

use rustmpeg_filter::filters68::{
    BandPassFilter, BiquadFilter, HighShelfFilter, LowShelfFilter, TiltShelfFilter,
};
use rustmpeg_filter::graph::{FilterInstance, Link, MEDIA_AUDIO};
use rustmpeg_util::samplefmt::*;
use rustmpeg_util::{AVBuffer, AVFrame, AVRational};

// ------------------------------------------------------------------ hex IO

fn unhex(s: &str) -> Vec<u8> {
    let mut out = Vec::with_capacity(s.len() / 2);
    let mut hi: Option<u8> = None;
    for c in s.bytes() {
        let v = match c {
            b'0'..=b'9' => c - b'0',
            b'a'..=b'f' => c - b'a' + 10,
            b'A'..=b'F' => c - b'A' + 10,
            _ => continue,
        };
        match hi {
            None => hi = Some(v),
            Some(h) => {
                out.push(h << 4 | v);
                hi = None;
            }
        }
    }
    out
}

/// Byte-exact comparison with a compact first-mismatch report.
fn assert_bytes_eq(name: &str, got: &[u8], want: &[u8]) {
    if got == want {
        return;
    }
    if got.len() != want.len() {
        let common = got.len().min(want.len());
        let i = got[..common]
            .iter()
            .zip(&want[..common])
            .position(|(a, b)| a != b);
        panic!(
            "{name}: length {} != {}; first common-prefix mismatch: {:?}",
            got.len(),
            want.len(),
            i
        );
    }
    let ndiff = got.iter().zip(want).filter(|(a, b)| a != b).count();
    let i = got.iter().zip(want).position(|(a, b)| a != b).unwrap();
    let lo = i.saturating_sub(8);
    let hi = (i + 8).min(got.len());
    panic!(
        "{name}: {ndiff} bytes differ; first at byte {i}: got {:?} want {:?}",
        &got[lo..hi],
        &want[lo..hi]
    );
}

macro_rules! fixture {
    ($name:ident, $file:literal) => {
        fn $name() -> Vec<u8> {
            unhex(include_str!(concat!("fixtures/", $file)))
        }
    };
}

// inputs
fixture!(in_fltp, "f68_in_fltp.hex");
fixture!(in_s16, "f68_in_s16.hex");
fixture!(in_s32, "f68_in_s32.hex");
fixture!(in_f64, "f68_in_f64.hex");

fixture!(bandpass_default, "f68_bandpass_default.hex");
fixture!(lowshelf_default, "f68_lowshelf_default.hex");
fixture!(highshelf_default, "f68_highshelf_default.hex");
fixture!(tiltshelf_default, "f68_tiltshelf_default.hex");
fixture!(biquad_default, "f68_biquad_default.hex");
fixture!(bp_csg, "f68_bp_csg.hex");
fixture!(bp_hertz, "f68_bp_hertz.hex");
fixture!(bp_octave_dii, "f68_bp_octave_dii.hex");
fixture!(bp_khz_mix, "f68_bp_khz_mix.hex");
fixture!(bp_slope, "f68_bp_slope.hex");
fixture!(bp_s16, "f68_bp_s16.hex");
fixture!(bp_s32, "f68_bp_s32.hex");
fixture!(bp_f64, "f68_bp_f64.hex");
fixture!(bp_zdf, "f68_bp_zdf.hex");
fixture!(bp_zdf_csg, "f68_bp_zdf_csg.hex");
fixture!(bp_latt, "f68_bp_latt.hex");
fixture!(bp_svf, "f68_bp_svf.hex");
fixture!(bp_channels_fl, "f68_bp_channels_fl.hex");
fixture!(bp_blocksize, "f68_bp_blocksize.hex");
fixture!(bp_bypass, "f68_bp_bypass.hex");
fixture!(bp_bypass_block, "f68_bp_bypass_block.hex");
fixture!(bp_positional, "f68_bp_positional.hex");
fixture!(ls_custom, "f68_ls_custom.hex");
fixture!(ls_poles1, "f68_ls_poles1.hex");
fixture!(ls_zdf, "f68_ls_zdf.hex");
fixture!(ls_zdf_poles1, "f68_ls_zdf_poles1.hex");
fixture!(ls_normalize, "f68_ls_normalize.hex");
fixture!(ls_s16, "f68_ls_s16.hex");
fixture!(ls_s32, "f68_ls_s32.hex");
fixture!(ls_f64, "f68_ls_f64.hex");
fixture!(ls_dii, "f68_ls_dii.hex");
fixture!(ls_tdii, "f68_ls_tdii.hex");
fixture!(ls_latt, "f68_ls_latt.hex");
fixture!(ls_svf, "f68_ls_svf.hex");
fixture!(ls_channels_fr, "f68_ls_channels_fr.hex");
fixture!(ls_blocksize, "f68_ls_blocksize.hex");
fixture!(ls_bypass_width, "f68_ls_bypass_width.hex");
fixture!(ls_positional, "f68_ls_positional.hex");
fixture!(hs_custom, "f68_hs_custom.hex");
fixture!(hs_poles1, "f68_hs_poles1.hex");
fixture!(hs_zdf, "f68_hs_zdf.hex");
fixture!(hs_zdf_poles1, "f68_hs_zdf_poles1.hex");
fixture!(hs_s16, "f68_hs_s16.hex");
fixture!(hs_s32, "f68_hs_s32.hex");
fixture!(hs_f64, "f68_hs_f64.hex");
fixture!(hs_dii, "f68_hs_dii.hex");
fixture!(hs_tdi, "f68_hs_tdi.hex");
fixture!(hs_latt, "f68_hs_latt.hex");
fixture!(hs_svf, "f68_hs_svf.hex");
fixture!(hs_channels_fl, "f68_hs_channels_fl.hex");
fixture!(hs_blocksize, "f68_hs_blocksize.hex");
fixture!(hs_bypass, "f68_hs_bypass.hex");
fixture!(hs_positional, "f68_hs_positional.hex");
fixture!(ts_custom, "f68_ts_custom.hex");
fixture!(ts_neg, "f68_ts_neg.hex");
fixture!(ts_poles1, "f68_ts_poles1.hex");
fixture!(ts_zdf, "f68_ts_zdf.hex");
fixture!(ts_zdf_neg, "f68_ts_zdf_neg.hex");
fixture!(ts_zdf_slope, "f68_ts_zdf_slope.hex");
fixture!(ts_s16, "f68_ts_s16.hex");
fixture!(ts_s32, "f68_ts_s32.hex");
fixture!(ts_f64, "f68_ts_f64.hex");
fixture!(ts_dii, "f68_ts_dii.hex");
fixture!(ts_tdii, "f68_ts_tdii.hex");
fixture!(ts_latt, "f68_ts_latt.hex");
fixture!(ts_svf, "f68_ts_svf.hex");
fixture!(ts_channels_fr, "f68_ts_channels_fr.hex");
fixture!(ts_blocksize, "f68_ts_blocksize.hex");
fixture!(ts_bypass, "f68_ts_bypass.hex");
fixture!(ts_positional, "f68_ts_positional.hex");
fixture!(bq_custom, "f68_bq_custom.hex");
fixture!(bq_custom_mix, "f68_bq_custom_mix.hex");
fixture!(bq_normalize, "f68_bq_normalize.hex");
fixture!(bq_zdf, "f68_bq_zdf.hex");
fixture!(bq_dii, "f68_bq_dii.hex");
fixture!(bq_tdi, "f68_bq_tdi.hex");
fixture!(bq_tdii, "f68_bq_tdii.hex");
fixture!(bq_latt, "f68_bq_latt.hex");
fixture!(bq_svf, "f68_bq_svf.hex");
fixture!(bq_s16, "f68_bq_s16.hex");
fixture!(bq_s32, "f68_bq_s32.hex");
fixture!(bq_f64, "f68_bq_f64.hex");
fixture!(bq_channels_fl, "f68_bq_channels_fl.hex");
fixture!(bq_channels_bogus, "f68_bq_channels_bogus.hex");
fixture!(bq_blocksize, "f68_bq_blocksize.hex");
fixture!(bq_positional, "f68_bq_positional.hex");
fixture!(bq_clip_s16, "f68_bq_clip_s16.hex");

// ------------------------------------------------------- frame plumbing

const SR: i32 = 44100;
const FRAME_NS: usize = 1024;
const STEREO: u64 = 3;
const MONO: u64 = 4;

fn audio_link(fmt: i32, ch: usize, layout: u64, rate: i32) -> Link {
    let mut l = Link::new(MEDIA_AUDIO);
    l.format = fmt;
    l.channels = ch as i32;
    l.sample_rate = rate;
    l.channel_layout = layout;
    l.time_base = AVRational::new(1, rate);
    l
}

/// Build a frame of `fmt` from packed (interleaved) little-endian samples,
/// de-interleaving when the target format is planar.
fn frame_from_packed(raw: &[u8], fmt: i32, ch: usize, ns: usize, pts: i64) -> AVFrame {
    let bps = av_get_bytes_per_sample(fmt).max(0) as usize;
    assert!(raw.len() >= ns * ch * bps, "short raw input");
    let mut f = AVFrame::new();
    f.format = fmt;
    f.channels = ch as i32;
    f.channel_layout = if ch == 1 { MONO } else { STEREO };
    f.ch_layout = rustmpeg_util::AVChannelLayout {
        order: rustmpeg_util::AV_CHANNEL_ORDER_NATIVE,
        nb_channels: ch as i32,
        mask: f.channel_layout,
        map: Vec::new(),
    };
    f.sample_rate = SR;
    f.time_base = AVRational::new(1, SR);
    f.nb_samples = ns as i32;
    f.pts = pts;
    if av_sample_fmt_is_planar(fmt) {
        for c in 0..ch {
            let mut buf = vec![0u8; ns * bps];
            for i in 0..ns {
                let so = (i * ch + c) * bps;
                buf[i * bps..(i + 1) * bps].copy_from_slice(&raw[so..so + bps]);
            }
            f.linesize[c] = buf.len() as i32;
            f.buf[c] = Some(AVBuffer::from_bytes(&buf));
        }
    } else {
        let buf = raw[..ns * ch * bps].to_vec();
        f.linesize[0] = buf.len() as i32;
        f.buf[0] = Some(AVBuffer::from_bytes(&buf));
    }
    f
}

/// Split a packed raw stream into frames of `ns` samples (last frame short).
fn split_frames(raw: &[u8], fmt: i32, ch: usize, ns: usize) -> Vec<AVFrame> {
    let bps = av_get_bytes_per_sample(fmt).max(0) as usize;
    let frame_bytes = ns * ch * bps;
    raw.chunks(frame_bytes)
        .enumerate()
        .map(|(i, chunk)| {
            let n = chunk.len() / (ch * bps);
            frame_from_packed(chunk, fmt, ch, n, (i * ns) as i64)
        })
        .collect()
}

/// Serialize an audio frame (planar or packed) back to packed little-endian
/// samples, using `nb_samples` (so short EOF frames are handled).
fn audio_frame_to_packed(f: &AVFrame) -> Vec<u8> {
    let fmt = f.format;
    let bps = av_get_bytes_per_sample(fmt).max(0) as usize;
    let ns = f.nb_samples.max(0) as usize;
    let ch = f.channels.max(1) as usize;
    if ns == 0 {
        return Vec::new();
    }
    if av_sample_fmt_is_planar(fmt) {
        let mut out = vec![0u8; ns * ch * bps];
        for c in 0..ch {
            let p = f.plane(c);
            for i in 0..ns {
                let dof = (i * ch + c) * bps;
                out[dof..dof + bps].copy_from_slice(&p[i * bps..(i + 1) * bps]);
            }
        }
        out
    } else {
        f.plane(0)[..ns * ch * bps].to_vec()
    }
}

macro_rules! run_case {
    ($ty:ident, $opts:expr, $raw:expr, $fmt:expr, $ch:expr) => {{
        let mut f = $ty::parse($opts).unwrap();
        let link = audio_link($fmt, $ch, if $ch == 1 { MONO } else { STEREO }, SR);
        f.configure(&link).unwrap();
        let mut out = Vec::new();
        for fr in split_frames($raw, $fmt, $ch, FRAME_NS) {
            match f.filter_frame(&link, fr) {
                Ok(o) => out.extend(audio_frame_to_packed(&o)),
                Err(-11) => {}
                Err(e) => panic!("filter error {e}"),
            }
            for o in f.take_pending() {
                out.extend(audio_frame_to_packed(&o));
            }
        }
        for o in f.drain() {
            out.extend(audio_frame_to_packed(&o));
        }
        out
    }};
}


#[test]
fn check_bandpass_default() {
    let got = run_case!(BandPassFilter, "", &in_fltp(), AV_SAMPLE_FMT_FLTP, 2);
    assert_bytes_eq("bandpass default", &got, &bandpass_default());
}

#[test]
fn check_lowshelf_default() {
    let got = run_case!(LowShelfFilter, "", &in_fltp(), AV_SAMPLE_FMT_FLTP, 2);
    assert_bytes_eq("lowshelf default", &got, &lowshelf_default());
}

#[test]
fn check_highshelf_default() {
    let got = run_case!(HighShelfFilter, "", &in_fltp(), AV_SAMPLE_FMT_FLTP, 2);
    assert_bytes_eq("highshelf default", &got, &highshelf_default());
}

#[test]
fn check_tiltshelf_default() {
    let got = run_case!(TiltShelfFilter, "", &in_fltp(), AV_SAMPLE_FMT_FLTP, 2);
    assert_bytes_eq("tiltshelf default", &got, &tiltshelf_default());
}

#[test]
fn check_biquad_default() {
    let got = run_case!(BiquadFilter, "", &in_fltp(), AV_SAMPLE_FMT_FLTP, 2);
    assert_bytes_eq("biquad default", &got, &biquad_default());
}

#[test]
fn check_bp_csg() {
    let got = run_case!(BandPassFilter, "frequency=1200:width_type=q:width=2:csg=1:mix=0.8:normalize=1", &in_fltp(), AV_SAMPLE_FMT_FLTP, 2);
    assert_bytes_eq("bp csg", &got, &bp_csg());
}

#[test]
fn check_bp_hertz() {
    let got = run_case!(BandPassFilter, "frequency=800:width_type=h:width=500", &in_fltp(), AV_SAMPLE_FMT_FLTP, 2);
    assert_bytes_eq("bp hertz", &got, &bp_hertz());
}

#[test]
fn check_bp_octave_dii() {
    let got = run_case!(BandPassFilter, "frequency=1000:width_type=o:width=1.5:transform=dii", &in_fltp(), AV_SAMPLE_FMT_FLTP, 2);
    assert_bytes_eq("bp octave dii", &got, &bp_octave_dii());
}

#[test]
fn check_bp_khz_mix() {
    let got = run_case!(BandPassFilter, "frequency=2000:width_type=k:width=1:mix=0.5", &in_fltp(), AV_SAMPLE_FMT_FLTP, 2);
    assert_bytes_eq("bp khz mix", &got, &bp_khz_mix());
}

#[test]
fn check_bp_slope() {
    let got = run_case!(BandPassFilter, "frequency=1000:width_type=s:width=2:normalize=1", &in_fltp(), AV_SAMPLE_FMT_FLTP, 2);
    assert_bytes_eq("bp slope", &got, &bp_slope());
}

#[test]
fn check_bp_s16() {
    let got = run_case!(BandPassFilter, "frequency=1000:width=1:precision=s16", &in_s16(), AV_SAMPLE_FMT_S16P, 2);
    assert_bytes_eq("bp s16", &got, &bp_s16());
}

#[test]
fn check_bp_s32() {
    let got = run_case!(BandPassFilter, "frequency=1000:width=1:precision=s32", &in_s32(), AV_SAMPLE_FMT_S32P, 2);
    assert_bytes_eq("bp s32", &got, &bp_s32());
}

#[test]
fn check_bp_f64() {
    let got = run_case!(BandPassFilter, "frequency=1000:width=1:precision=f64", &in_f64(), AV_SAMPLE_FMT_DBLP, 2);
    assert_bytes_eq("bp f64", &got, &bp_f64());
}

#[test]
fn check_bp_zdf() {
    let got = run_case!(BandPassFilter, "frequency=1000:width=1:transform=zdf", &in_fltp(), AV_SAMPLE_FMT_FLTP, 2);
    assert_bytes_eq("bp zdf", &got, &bp_zdf());
}

#[test]
fn check_bp_zdf_csg() {
    let got = run_case!(BandPassFilter, "frequency=1000:width=1:csg=1:transform=zdf", &in_fltp(), AV_SAMPLE_FMT_FLTP, 2);
    assert_bytes_eq("bp zdf csg", &got, &bp_zdf_csg());
}

#[test]
fn check_bp_latt() {
    let got = run_case!(BandPassFilter, "frequency=1000:width=1:transform=latt", &in_fltp(), AV_SAMPLE_FMT_FLTP, 2);
    assert_bytes_eq("bp latt", &got, &bp_latt());
}

#[test]
fn check_bp_svf() {
    let got = run_case!(BandPassFilter, "frequency=1000:width=1:transform=svf", &in_fltp(), AV_SAMPLE_FMT_FLTP, 2);
    assert_bytes_eq("bp svf", &got, &bp_svf());
}

#[test]
fn check_bp_channels_fl() {
    let got = run_case!(BandPassFilter, "frequency=1200:channels=FL", &in_fltp(), AV_SAMPLE_FMT_FLTP, 2);
    assert_bytes_eq("bp channels fl", &got, &bp_channels_fl());
}

#[test]
fn check_bp_blocksize() {
    let got = run_case!(BandPassFilter, "frequency=1000:width=1:blocksize=512", &in_fltp(), AV_SAMPLE_FMT_FLTP, 2);
    assert_bytes_eq("bp blocksize", &got, &bp_blocksize());
}

#[test]
fn check_bp_bypass() {
    let got = run_case!(BandPassFilter, "frequency=0", &in_fltp(), AV_SAMPLE_FMT_FLTP, 2);
    assert_bytes_eq("bp bypass", &got, &bp_bypass());
}

#[test]
fn check_bp_bypass_block() {
    let got = run_case!(BandPassFilter, "frequency=0:blocksize=512", &in_fltp(), AV_SAMPLE_FMT_FLTP, 2);
    assert_bytes_eq("bp bypass block", &got, &bp_bypass_block());
}

#[test]
fn check_bp_positional() {
    let got = run_case!(BandPassFilter, "1000:h:200:1:0.7", &in_fltp(), AV_SAMPLE_FMT_FLTP, 2);
    assert_bytes_eq("bp positional", &got, &bp_positional());
}

#[test]
fn check_ls_custom() {
    let got = run_case!(LowShelfFilter, "frequency=150:width_type=o:width=1.5:gain=-9:mix=0.7:normalize=1", &in_fltp(), AV_SAMPLE_FMT_FLTP, 2);
    assert_bytes_eq("ls custom", &got, &ls_custom());
}

#[test]
fn check_ls_poles1() {
    let got = run_case!(LowShelfFilter, "frequency=200:gain=6:poles=1:width_type=s:width=2", &in_fltp(), AV_SAMPLE_FMT_FLTP, 2);
    assert_bytes_eq("ls poles1", &got, &ls_poles1());
}

#[test]
fn check_ls_zdf() {
    let got = run_case!(LowShelfFilter, "frequency=200:gain=-9:transform=zdf", &in_fltp(), AV_SAMPLE_FMT_FLTP, 2);
    assert_bytes_eq("ls zdf", &got, &ls_zdf());
}

#[test]
fn check_ls_zdf_poles1() {
    let got = run_case!(LowShelfFilter, "frequency=200:gain=6:poles=1:transform=zdf", &in_fltp(), AV_SAMPLE_FMT_FLTP, 2);
    assert_bytes_eq("ls zdf poles1", &got, &ls_zdf_poles1());
}

#[test]
fn check_ls_normalize() {
    let got = run_case!(LowShelfFilter, "frequency=120:gain=9:normalize=1", &in_fltp(), AV_SAMPLE_FMT_FLTP, 2);
    assert_bytes_eq("ls normalize", &got, &ls_normalize());
}

#[test]
fn check_ls_s16() {
    let got = run_case!(LowShelfFilter, "frequency=100:gain=6:precision=s16", &in_s16(), AV_SAMPLE_FMT_S16P, 2);
    assert_bytes_eq("ls s16", &got, &ls_s16());
}

#[test]
fn check_ls_s32() {
    let got = run_case!(LowShelfFilter, "frequency=100:gain=-6:precision=s32", &in_s32(), AV_SAMPLE_FMT_S32P, 2);
    assert_bytes_eq("ls s32", &got, &ls_s32());
}

#[test]
fn check_ls_f64() {
    let got = run_case!(LowShelfFilter, "frequency=100:gain=6:precision=f64", &in_f64(), AV_SAMPLE_FMT_DBLP, 2);
    assert_bytes_eq("ls f64", &got, &ls_f64());
}

#[test]
fn check_ls_dii() {
    let got = run_case!(LowShelfFilter, "frequency=200:gain=6:transform=dii", &in_fltp(), AV_SAMPLE_FMT_FLTP, 2);
    assert_bytes_eq("ls dii", &got, &ls_dii());
}

#[test]
fn check_ls_tdii() {
    let got = run_case!(LowShelfFilter, "frequency=200:gain=6:transform=tdii", &in_fltp(), AV_SAMPLE_FMT_FLTP, 2);
    assert_bytes_eq("ls tdii", &got, &ls_tdii());
}

#[test]
fn check_ls_latt() {
    let got = run_case!(LowShelfFilter, "frequency=200:gain=6:transform=latt", &in_fltp(), AV_SAMPLE_FMT_FLTP, 2);
    assert_bytes_eq("ls latt", &got, &ls_latt());
}

#[test]
fn check_ls_svf() {
    let got = run_case!(LowShelfFilter, "frequency=200:gain=6:transform=svf", &in_fltp(), AV_SAMPLE_FMT_FLTP, 2);
    assert_bytes_eq("ls svf", &got, &ls_svf());
}

#[test]
fn check_ls_channels_fr() {
    let got = run_case!(LowShelfFilter, "frequency=150:gain=9:channels=FR", &in_fltp(), AV_SAMPLE_FMT_FLTP, 2);
    assert_bytes_eq("ls channels fr", &got, &ls_channels_fr());
}

#[test]
fn check_ls_blocksize() {
    let got = run_case!(LowShelfFilter, "frequency=150:gain=6:blocksize=500", &in_fltp(), AV_SAMPLE_FMT_FLTP, 2);
    assert_bytes_eq("ls blocksize", &got, &ls_blocksize());
}

#[test]
fn check_ls_bypass_width() {
    let got = run_case!(LowShelfFilter, "frequency=150:gain=6:width=0", &in_fltp(), AV_SAMPLE_FMT_FLTP, 2);
    assert_bytes_eq("ls bypass width", &got, &ls_bypass_width());
}

#[test]
fn check_ls_positional() {
    let got = run_case!(LowShelfFilter, "150:q:2:6:1:0.5:all:1:di:f32:512", &in_fltp(), AV_SAMPLE_FMT_FLTP, 2);
    assert_bytes_eq("ls positional", &got, &ls_positional());
}

#[test]
fn check_hs_custom() {
    let got = run_case!(HighShelfFilter, "frequency=2500:width_type=h:width=800:gain=6:poles=2:normalize=1", &in_fltp(), AV_SAMPLE_FMT_FLTP, 2);
    assert_bytes_eq("hs custom", &got, &hs_custom());
}

#[test]
fn check_hs_poles1() {
    let got = run_case!(HighShelfFilter, "frequency=3000:gain=-6:poles=1:mix=0.5", &in_fltp(), AV_SAMPLE_FMT_FLTP, 2);
    assert_bytes_eq("hs poles1", &got, &hs_poles1());
}

#[test]
fn check_hs_zdf() {
    let got = run_case!(HighShelfFilter, "frequency=3000:gain=9:transform=zdf", &in_fltp(), AV_SAMPLE_FMT_FLTP, 2);
    assert_bytes_eq("hs zdf", &got, &hs_zdf());
}

#[test]
fn check_hs_zdf_poles1() {
    let got = run_case!(HighShelfFilter, "frequency=2000:gain=-6:poles=1:transform=zdf", &in_fltp(), AV_SAMPLE_FMT_FLTP, 2);
    assert_bytes_eq("hs zdf poles1", &got, &hs_zdf_poles1());
}

#[test]
fn check_hs_s16() {
    let got = run_case!(HighShelfFilter, "frequency=3000:gain=6:precision=s16", &in_s16(), AV_SAMPLE_FMT_S16P, 2);
    assert_bytes_eq("hs s16", &got, &hs_s16());
}

#[test]
fn check_hs_s32() {
    let got = run_case!(HighShelfFilter, "frequency=3000:gain=-6:precision=s32", &in_s32(), AV_SAMPLE_FMT_S32P, 2);
    assert_bytes_eq("hs s32", &got, &hs_s32());
}

#[test]
fn check_hs_f64() {
    let got = run_case!(HighShelfFilter, "frequency=3000:gain=6:precision=f64", &in_f64(), AV_SAMPLE_FMT_DBLP, 2);
    assert_bytes_eq("hs f64", &got, &hs_f64());
}

#[test]
fn check_hs_dii() {
    let got = run_case!(HighShelfFilter, "frequency=3000:gain=6:transform=dii", &in_fltp(), AV_SAMPLE_FMT_FLTP, 2);
    assert_bytes_eq("hs dii", &got, &hs_dii());
}

#[test]
fn check_hs_tdi() {
    let got = run_case!(HighShelfFilter, "frequency=3000:gain=6:transform=tdi", &in_fltp(), AV_SAMPLE_FMT_FLTP, 2);
    assert_bytes_eq("hs tdi", &got, &hs_tdi());
}

#[test]
fn check_hs_latt() {
    let got = run_case!(HighShelfFilter, "frequency=3000:gain=6:transform=latt", &in_fltp(), AV_SAMPLE_FMT_FLTP, 2);
    assert_bytes_eq("hs latt", &got, &hs_latt());
}

#[test]
fn check_hs_svf() {
    let got = run_case!(HighShelfFilter, "frequency=3000:gain=6:transform=svf", &in_fltp(), AV_SAMPLE_FMT_FLTP, 2);
    assert_bytes_eq("hs svf", &got, &hs_svf());
}

#[test]
fn check_hs_channels_fl() {
    let got = run_case!(HighShelfFilter, "frequency=3000:gain=6:channels=FL", &in_fltp(), AV_SAMPLE_FMT_FLTP, 2);
    assert_bytes_eq("hs channels fl", &got, &hs_channels_fl());
}

#[test]
fn check_hs_blocksize() {
    let got = run_case!(HighShelfFilter, "frequency=3000:gain=6:blocksize=630", &in_fltp(), AV_SAMPLE_FMT_FLTP, 2);
    assert_bytes_eq("hs blocksize", &got, &hs_blocksize());
}

#[test]
fn check_hs_bypass() {
    let got = run_case!(HighShelfFilter, "frequency=0:gain=6", &in_fltp(), AV_SAMPLE_FMT_FLTP, 2);
    assert_bytes_eq("hs bypass", &got, &hs_bypass());
}

#[test]
fn check_hs_positional() {
    let got = run_case!(HighShelfFilter, "3000:q:0.5:6:2:1:all:0:di:f32:512", &in_fltp(), AV_SAMPLE_FMT_FLTP, 2);
    assert_bytes_eq("hs positional", &got, &hs_positional());
}

#[test]
fn check_ts_custom() {
    let got = run_case!(TiltShelfFilter, "frequency=1000:width_type=q:width=2:gain=6:mix=0.8:normalize=1", &in_fltp(), AV_SAMPLE_FMT_FLTP, 2);
    assert_bytes_eq("ts custom", &got, &ts_custom());
}

#[test]
fn check_ts_neg() {
    let got = run_case!(TiltShelfFilter, "frequency=4000:gain=-9:width_type=o:width=1.5", &in_fltp(), AV_SAMPLE_FMT_FLTP, 2);
    assert_bytes_eq("ts neg", &got, &ts_neg());
}

#[test]
fn check_ts_poles1() {
    let got = run_case!(TiltShelfFilter, "frequency=2000:gain=6:poles=1:width_type=s:width=2", &in_fltp(), AV_SAMPLE_FMT_FLTP, 2);
    assert_bytes_eq("ts poles1", &got, &ts_poles1());
}

#[test]
fn check_ts_zdf() {
    let got = run_case!(TiltShelfFilter, "frequency=1500:gain=6:transform=zdf", &in_fltp(), AV_SAMPLE_FMT_FLTP, 2);
    assert_bytes_eq("ts zdf", &got, &ts_zdf());
}

#[test]
fn check_ts_zdf_neg() {
    let got = run_case!(TiltShelfFilter, "frequency=1500:gain=-6:transform=zdf", &in_fltp(), AV_SAMPLE_FMT_FLTP, 2);
    assert_bytes_eq("ts zdf neg", &got, &ts_zdf_neg());
}

#[test]
fn check_ts_zdf_slope() {
    let got = run_case!(TiltShelfFilter, "frequency=1500:gain=6:width_type=s:width=2:transform=zdf", &in_fltp(), AV_SAMPLE_FMT_FLTP, 2);
    assert_bytes_eq("ts zdf slope", &got, &ts_zdf_slope());
}

#[test]
fn check_ts_s16() {
    let got = run_case!(TiltShelfFilter, "frequency=3000:gain=6:precision=s16", &in_s16(), AV_SAMPLE_FMT_S16P, 2);
    assert_bytes_eq("ts s16", &got, &ts_s16());
}

#[test]
fn check_ts_s32() {
    let got = run_case!(TiltShelfFilter, "frequency=3000:gain=-6:precision=s32", &in_s32(), AV_SAMPLE_FMT_S32P, 2);
    assert_bytes_eq("ts s32", &got, &ts_s32());
}

#[test]
fn check_ts_f64() {
    let got = run_case!(TiltShelfFilter, "frequency=3000:gain=6:precision=f64", &in_f64(), AV_SAMPLE_FMT_DBLP, 2);
    assert_bytes_eq("ts f64", &got, &ts_f64());
}

#[test]
fn check_ts_dii() {
    let got = run_case!(TiltShelfFilter, "frequency=1000:gain=6:transform=dii", &in_fltp(), AV_SAMPLE_FMT_FLTP, 2);
    assert_bytes_eq("ts dii", &got, &ts_dii());
}

#[test]
fn check_ts_tdii() {
    let got = run_case!(TiltShelfFilter, "frequency=1000:gain=6:transform=tdii", &in_fltp(), AV_SAMPLE_FMT_FLTP, 2);
    assert_bytes_eq("ts tdii", &got, &ts_tdii());
}

#[test]
fn check_ts_latt() {
    let got = run_case!(TiltShelfFilter, "frequency=1000:gain=6:transform=latt", &in_fltp(), AV_SAMPLE_FMT_FLTP, 2);
    assert_bytes_eq("ts latt", &got, &ts_latt());
}

#[test]
fn check_ts_svf() {
    let got = run_case!(TiltShelfFilter, "frequency=1000:gain=6:transform=svf", &in_fltp(), AV_SAMPLE_FMT_FLTP, 2);
    assert_bytes_eq("ts svf", &got, &ts_svf());
}

#[test]
fn check_ts_channels_fr() {
    let got = run_case!(TiltShelfFilter, "frequency=1000:gain=9:channels=FR", &in_fltp(), AV_SAMPLE_FMT_FLTP, 2);
    assert_bytes_eq("ts channels fr", &got, &ts_channels_fr());
}

#[test]
fn check_ts_blocksize() {
    let got = run_case!(TiltShelfFilter, "frequency=1000:gain=6:blocksize=400", &in_fltp(), AV_SAMPLE_FMT_FLTP, 2);
    assert_bytes_eq("ts blocksize", &got, &ts_blocksize());
}

#[test]
fn check_ts_bypass() {
    let got = run_case!(TiltShelfFilter, "frequency=0:gain=6", &in_fltp(), AV_SAMPLE_FMT_FLTP, 2);
    assert_bytes_eq("ts bypass", &got, &ts_bypass());
}

#[test]
fn check_ts_positional() {
    let got = run_case!(TiltShelfFilter, "1000:q:2:6:1:0.5:all:1:di:f32:512", &in_fltp(), AV_SAMPLE_FMT_FLTP, 2);
    assert_bytes_eq("ts positional", &got, &ts_positional());
}

#[test]
fn check_bq_custom() {
    let got = run_case!(BiquadFilter, "a0=1.5:a1=-0.5:a2=0.1:b0=0.25:b1=0.5:b2=0.25", &in_fltp(), AV_SAMPLE_FMT_FLTP, 2);
    assert_bytes_eq("bq custom", &got, &bq_custom());
}

#[test]
fn check_bq_custom_mix() {
    let got = run_case!(BiquadFilter, "a0=1:a1=-0.6:a2=0.2:b0=1:b1=0.4:b2=0.1:mix=0.75", &in_fltp(), AV_SAMPLE_FMT_FLTP, 2);
    assert_bytes_eq("bq custom mix", &got, &bq_custom_mix());
}

#[test]
fn check_bq_normalize() {
    let got = run_case!(BiquadFilter, "a0=1:a1=-0.5:a2=0.25:b0=0.5:b1=0.2:b2=0.1:normalize=1", &in_fltp(), AV_SAMPLE_FMT_FLTP, 2);
    assert_bytes_eq("bq normalize", &got, &bq_normalize());
}

#[test]
fn check_bq_zdf() {
    let got = run_case!(BiquadFilter, "a0=2:a1=-0.5:a2=0.1:b0=0.25:b1=0.5:b2=0.25:transform=zdf", &in_fltp(), AV_SAMPLE_FMT_FLTP, 2);
    assert_bytes_eq("bq zdf", &got, &bq_zdf());
}

#[test]
fn check_bq_dii() {
    let got = run_case!(BiquadFilter, "a0=1:a1=-0.5:a2=0.1:b0=0.25:b1=0.5:b2=0.25:transform=dii", &in_fltp(), AV_SAMPLE_FMT_FLTP, 2);
    assert_bytes_eq("bq dii", &got, &bq_dii());
}

#[test]
fn check_bq_tdi() {
    let got = run_case!(BiquadFilter, "a0=1:a1=-0.5:a2=0.1:b0=0.25:b1=0.5:b2=0.25:transform=tdi", &in_fltp(), AV_SAMPLE_FMT_FLTP, 2);
    assert_bytes_eq("bq tdi", &got, &bq_tdi());
}

#[test]
fn check_bq_tdii() {
    let got = run_case!(BiquadFilter, "a0=1:a1=-0.5:a2=0.1:b0=0.25:b1=0.5:b2=0.25:transform=tdii", &in_fltp(), AV_SAMPLE_FMT_FLTP, 2);
    assert_bytes_eq("bq tdii", &got, &bq_tdii());
}

#[test]
fn check_bq_latt() {
    let got = run_case!(BiquadFilter, "a0=1:a1=-0.5:a2=0.1:b0=0.25:b1=0.5:b2=0.25:transform=latt", &in_fltp(), AV_SAMPLE_FMT_FLTP, 2);
    assert_bytes_eq("bq latt", &got, &bq_latt());
}

#[test]
fn check_bq_svf() {
    let got = run_case!(BiquadFilter, "a0=1:a1=-0.5:a2=0.1:b0=0.25:b1=0.5:b2=0.25:transform=svf", &in_fltp(), AV_SAMPLE_FMT_FLTP, 2);
    assert_bytes_eq("bq svf", &got, &bq_svf());
}

#[test]
fn check_bq_s16() {
    let got = run_case!(BiquadFilter, "a0=1:a1=-0.5:a2=0.1:b0=0.25:b1=0.5:b2=0.25:precision=s16", &in_s16(), AV_SAMPLE_FMT_S16P, 2);
    assert_bytes_eq("bq s16", &got, &bq_s16());
}

#[test]
fn check_bq_s32() {
    let got = run_case!(BiquadFilter, "a0=1:a1=-0.5:a2=0.1:b0=0.25:b1=0.5:b2=0.25:precision=s32", &in_s32(), AV_SAMPLE_FMT_S32P, 2);
    assert_bytes_eq("bq s32", &got, &bq_s32());
}

#[test]
fn check_bq_f64() {
    let got = run_case!(BiquadFilter, "a0=1:a1=-0.5:a2=0.1:b0=0.25:b1=0.5:b2=0.25:precision=f64", &in_f64(), AV_SAMPLE_FMT_DBLP, 2);
    assert_bytes_eq("bq f64", &got, &bq_f64());
}

#[test]
fn check_bq_channels_fl() {
    let got = run_case!(BiquadFilter, "a0=1:a1=-0.5:a2=0.1:b0=0.25:b1=0.5:b2=0.25:channels=FL", &in_fltp(), AV_SAMPLE_FMT_FLTP, 2);
    assert_bytes_eq("bq channels fl", &got, &bq_channels_fl());
}

#[test]
fn check_bq_channels_bogus() {
    let got = run_case!(BiquadFilter, "a0=1:a1=-0.5:a2=0.1:b0=0.25:b1=0.5:b2=0.25:channels=bogus", &in_fltp(), AV_SAMPLE_FMT_FLTP, 2);
    assert_bytes_eq("bq channels bogus", &got, &bq_channels_bogus());
}

#[test]
fn check_bq_blocksize() {
    let got = run_case!(BiquadFilter, "a0=1:a1=-0.5:a2=0.1:b0=0.25:b1=0.5:b2=0.25:blocksize=512", &in_fltp(), AV_SAMPLE_FMT_FLTP, 2);
    assert_bytes_eq("bq blocksize", &got, &bq_blocksize());
}

#[test]
fn check_bq_positional() {
    let got = run_case!(BiquadFilter, "1:-0.5:0.1:0.25:0.5:0.25:0.75:all:1:dii:f32:256", &in_fltp(), AV_SAMPLE_FMT_FLTP, 2);
    assert_bytes_eq("bq positional", &got, &bq_positional());
}

#[test]
fn check_clipping_log_totals() {
    // Oracle (system ffmpeg 9.1, -loglevel warning) emits two frames
    // (4096 + 314 samples) with per-channel clipping totals 4372 and 4363:
    //   [Parsed_biquad_0 @ ...] Channel 0 clipping 4059 times. Please reduce gain.
    //   [Parsed_biquad_0 @ ...] Channel 1 clipping 4050 times. Please reduce gain.
    //   [Parsed_biquad_0 @ ...] Channel 0 clipping 313 times. Please reduce gain.
    //   [Parsed_biquad_0 @ ...] Channel 1 clipping 313 times. Please reduce gain.
    // Feeding the whole 4410-sample stream as one frame gives the same raw
    // stream and logs the summed counts.
    let raw = in_s16();
    let mut f = BiquadFilter::parse(
        "a0=1:a1=-0.5:a2=0.1:b0=100:b1=0:b2=0:precision=s16",
    )
    .unwrap();
    let link = audio_link(AV_SAMPLE_FMT_S16P, 2, STEREO, SR);
    f.configure(&link).unwrap();
    let fr = frame_from_packed(&raw, AV_SAMPLE_FMT_S16P, 2, 4410, 0);
    let out = f.filter_frame(&link, fr).unwrap();
    assert_bytes_eq("biquad clip s16 one frame", &audio_frame_to_packed(&out), &bq_clip_s16());
    assert_eq!(
        f.take_logs(),
        vec![
            "Channel 0 clipping 4372 times. Please reduce gain.\n".to_string(),
            "Channel 1 clipping 4363 times. Please reduce gain.\n".to_string(),
        ]
    );
}

#[test]
fn check_bq_clip_s16() {
    let got = run_case!(BiquadFilter, "a0=1:a1=-0.5:a2=0.1:b0=100:b1=0:b2=0:precision=s16", &in_s16(), AV_SAMPLE_FMT_S16P, 2);
    assert_bytes_eq("bq clip s16", &got, &bq_clip_s16());
}

