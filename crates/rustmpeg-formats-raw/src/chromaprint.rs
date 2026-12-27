//! Chromaprint fingerprinting muxer - port of `libavformat/chromaprint.c`
//! (`ff_chromaprint_muxer`, FFmpeg release/9.1) plus the self-contained
//! libchromaprint 1.6.2 engine it links against.
//!
//! The FFmpeg muxer is a thin wrapper: `init()` creates a chromaprint context
//! (`chromaprint_new`), optionally sets `silence_threshold`, validates the
//! first stream (<= 2 channels, sample rate >= 1000) and starts the engine
//! (`chromaprint_start`); `write_packet()` feeds raw native-endian s16
//! samples (`pkt->size / 2` of them); `write_trailer()` finishes the engine
//! and writes the fingerprint either as the raw `uint32_t` array (native
//! endian) or as the chromaprint-compressed byte string, optionally
//! base64-encoded with the URL-safe alphabet.
//!
//! Upstream muxer metadata (not modeled by the `OutputFormat` trait):
//! `audio_codec = PCM_S16LE` (native endian), `video_codec = NONE`,
//! `subtitle_codec = NONE`, `flags = AVFMT_NOTIMESTAMPS`,
//! `flags_internal = FF_OFMT_FLAG_MAX_ONE_OF_EACH | FF_OFMT_FLAG_ONLY_DEFAULT_CODECS`.
//!
//! # AVOptions
//!
//! | option | default | range |
//! |---|---|---|
//! | `silence_threshold` | -1 | -1..=32767 |
//! | `algorithm` | `CHROMAPRINT_ALGORITHM_DEFAULT` (= 1) | 0..=INT_MAX |
//! | `fp_format` | `FINGERPRINT_BASE64` (= 2) | 0..=2 (`raw`, `compressed`, `base64`) |
//!
//! # Engine (libchromaprint 1.6.2)
//!
//! The whole pipeline is ported bit-exactly:
//!
//! ```text
//! AudioProcessor (downmix, 32768-sample buffer, internal avresample
//!                 polyphase resampler to 11025 Hz)
//!   -> [SilenceRemover] (algorithm 3 only, 55-sample moving average)
//!   -> FFT (AudioSlicer 4096/2731, Hamming window, kissfft real FFT)
//!   -> Chroma (12 bands, 28..3520 Hz)
//!   -> ChromaFilter (5-tap [0.25, 0.75, 1.0, 0.75, 0.25])
//!   -> ChromaNormalizer (Euclidean norm, threshold 0.01)
//!   -> FingerprintCalculator (16 classifiers, rolling integral image)
//! ```
//!
//! The internal avresample (`src/avresample/resample2.c`, FILTER_SHIFT 15,
//! Kaiser window type 9, 16 taps, 256 phases, cutoff 0.8) is used whenever the
//! input sample rate differs from 11025 Hz, exactly like the upstream
//! library built with `USE_INTERNAL_AVRESAMPLE=ON` (the default).
//!
//! Port limits:
//! * `chromaprint_decode_fingerprint*`, the matcher API and the fpcalc tool
//!   are not part of the muxer and are not ported.
//! * `chromaprint_get_fingerprint` (base64 of the compressed fingerprint via
//!   the context API) is folded into [`encode_fingerprint`].
//! * The upstream `chromaprint_mutex` (AVMutex) only guards FFTW plan
//!   creation; with kissfft there is no shared state, so no lock is needed.
//! * `init()` runs on `write_header()` (the trait has no separate init
//!   callback); `deinit()` is the `Drop` of the context.
//! * Upstream quirk: `FingerprinterConfigurationTest3` calls
//!   `set_interpolate(true)`, but `Fingerprinter::Fingerprinter` has the
//!   corresponding `//m_chroma->set_interpolate(true);` commented out, so
//!   chroma interpolation is dead code in 1.6.2 and TEST3 behaves like TEST2
//!   with `frame_overlap = 0`. The port reproduces this exactly.

use rustmpeg_format_core::avio::AvioWrite;
use rustmpeg_format_core::context::{AVFormatContext, OutputFormat};
use rustmpeg_util::error::AVERROR_EXTERNAL;
use rustmpeg_util::AVPacket;

/// `AVERROR(EINVAL)`.
const AVERROR_EINVAL: i32 = -22;

/// `CHROMAPRINT_ALGORITHM_TEST1` (http://oxygene.sk/lukas/2010/07/introducing-chromaprint/).
pub const CHROMAPRINT_ALGORITHM_TEST1: i32 = 0;
/// `CHROMAPRINT_ALGORITHM_TEST2` (trained on 60k eMusic pairs).
pub const CHROMAPRINT_ALGORITHM_TEST2: i32 = 1;
/// `CHROMAPRINT_ALGORITHM_TEST3` (TEST2 + chroma interpolation).
pub const CHROMAPRINT_ALGORITHM_TEST3: i32 = 2;
/// `CHROMAPRINT_ALGORITHM_TEST4` (TEST2 + leading-silence removal).
pub const CHROMAPRINT_ALGORITHM_TEST4: i32 = 3;
/// `CHROMAPRINT_ALGORITHM_TEST5` (TEST2 with 2x more precise sampling).
pub const CHROMAPRINT_ALGORITHM_TEST5: i32 = 4;
/// `CHROMAPRINT_ALGORITHM_DEFAULT` (= `CHROMAPRINT_ALGORITHM_TEST2`).
pub const CHROMAPRINT_ALGORITHM_DEFAULT: i32 = CHROMAPRINT_ALGORITHM_TEST2;

/// `CHROMAPRINT_VERSION_MAJOR.MINOR.PATCH` of the ported engine.
pub const CHROMAPRINT_VERSION: &str = "1.6.2";

/// `enum FingerprintFormat` (the `fp_format` AVOption unit).
///
/// The AVOption default is `FINGERPRINT_BASE64`, so [`Default`] returns
/// [`FingerprintFormat::Base64`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FingerprintFormat {
    /// `FINGERPRINT_RAW` - binary raw fingerprint (`uint32_t` array).
    Raw = 0,
    /// `FINGERPRINT_COMPRESSED` - binary compressed fingerprint.
    Compressed = 1,
    /// `FINGERPRINT_BASE64` - base64 compressed fingerprint (default).
    Base64 = 2,
}

impl Default for FingerprintFormat {
    fn default() -> Self {
        Self::Base64
    }
}

// ---------------------------------------------------------------------------
// FFmpeg muxer (`libavformat/chromaprint.c`)
// ---------------------------------------------------------------------------

/// Chromaprint fingerprinting muxer (`ff_chromaprint_muxer`).
///
/// ```text
/// ChromaprintMuxContext {
///     silence_threshold: int = -1,
///     algorithm: int = CHROMAPRINT_ALGORITHM_DEFAULT,
///     fp_format: FingerprintFormat = FINGERPRINT_BASE64,
///     ctx: ChromaprintContext,
/// }
/// ```
#[derive(Debug)]
pub struct ChromaprintMuxer {
    silence_threshold: i32,
    algorithm: i32,
    fp_format: FingerprintFormat,
    ctx: Option<ChromaprintContext>,
}

impl Default for ChromaprintMuxer {
    fn default() -> Self {
        Self {
            silence_threshold: -1,
            algorithm: CHROMAPRINT_ALGORITHM_DEFAULT,
            fp_format: FingerprintFormat::Base64,
            ctx: None,
        }
    }
}

impl ChromaprintMuxer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// `silence_threshold` AVOption (default -1 = use the algorithm default).
    pub fn set_silence_threshold(&mut self, value: i32) {
        self.silence_threshold = value;
    }

    /// `algorithm` AVOption (default [`CHROMAPRINT_ALGORITHM_DEFAULT`]).
    pub fn set_algorithm(&mut self, value: i32) {
        self.algorithm = value;
    }

    /// `fp_format` AVOption (default [`FingerprintFormat::Base64`]).
    pub fn set_fp_format(&mut self, value: FingerprintFormat) {
        self.fp_format = value;
    }

    /// Current `silence_threshold` option.
    #[must_use]
    pub fn silence_threshold(&self) -> i32 {
        self.silence_threshold
    }

    /// Current `algorithm` option.
    #[must_use]
    pub fn algorithm(&self) -> i32 {
        self.algorithm
    }

    /// Current `fp_format` option.
    #[must_use]
    pub fn fp_format(&self) -> FingerprintFormat {
        self.fp_format
    }
}

impl OutputFormat for ChromaprintMuxer {
    fn name(&self) -> &'static str {
        "chromaprint"
    }

    fn long_name(&self) -> &'static str {
        "Chromaprint"
    }

    /// `init()`: create the engine, apply `silence_threshold`, validate the
    /// first stream and start the fingerprinter.
    fn write_header(
        &mut self,
        ctx: &mut AVFormatContext,
        _io: &mut dyn AvioWrite,
    ) -> Result<(), i32> {
        let mut cpr = ChromaprintContext::new(self.algorithm);

        if self.silence_threshold != -1 {
            // chromaprint_set_option() only succeeds when the algorithm has a
            // silence remover (algorithm 3 / TEST4).
            if !cpr.set_option("silence_threshold", self.silence_threshold) {
                return Err(AVERROR_EXTERNAL);
            }
        }

        let st = ctx.streams.first().ok_or(AVERROR_EINVAL)?;
        let num_channels = st.codecpar.ch_layout.nb_channels;
        let sample_rate = st.codecpar.sample_rate;

        if num_channels > 2 {
            return Err(AVERROR_EINVAL);
        }
        if sample_rate < 1000 {
            return Err(AVERROR_EINVAL);
        }
        if !cpr.start(sample_rate, num_channels) {
            return Err(AVERROR_EXTERNAL);
        }

        self.ctx = Some(cpr);
        ctx.format_name = "chromaprint".to_string();
        ctx.format_long_name = "Chromaprint".to_string();
        Ok(())
    }

    /// `write_packet()`: `chromaprint_feed(ctx, (int16_t *)pkt->data, pkt->size / 2)`.
    fn write_packet(
        &mut self,
        _ctx: &mut AVFormatContext,
        _io: &mut dyn AvioWrite,
        pkt: &AVPacket,
    ) -> Result<(), i32> {
        let cpr = self.ctx.as_mut().ok_or(AVERROR_EXTERNAL)?;
        let data = pkt.data();
        let n = pkt.size() / 2;
        let mut samples = Vec::with_capacity(n);
        for i in 0..n {
            // C casts pkt->data to const int16_t * (native byte order).
            samples.push(i16::from_ne_bytes([data[2 * i], data[2 * i + 1]]));
        }
        if !cpr.feed(&samples) {
            return Err(AVERROR_EINVAL);
        }
        Ok(())
    }

    /// `write_trailer()`: finish, fetch the raw fingerprint and write it in
    /// the selected format.
    fn write_trailer(
        &mut self,
        _ctx: &mut AVFormatContext,
        io: &mut dyn AvioWrite,
    ) -> Result<(), i32> {
        let cpr = self.ctx.as_mut().ok_or(AVERROR_EXTERNAL)?;
        cpr.finish();
        let fp = cpr.raw_fingerprint();
        match self.fp_format {
            FingerprintFormat::Raw => {
                // avio_write(pb, fp, size * 4) - native-endian uint32_t array.
                let mut bytes = Vec::with_capacity(fp.len() * 4);
                for v in fp {
                    bytes.extend_from_slice(&v.to_ne_bytes());
                }
                io.avio_write(&bytes)?;
            }
            FingerprintFormat::Compressed | FingerprintFormat::Base64 => {
                let enc = encode_fingerprint(&fp, self.algorithm, self.fp_format == FingerprintFormat::Base64)
                    .ok_or(AVERROR_EXTERNAL)?;
                io.avio_write(&enc)?;
            }
        }
        io.avio_flush()
    }
}

// ---------------------------------------------------------------------------
// libchromaprint engine
// ---------------------------------------------------------------------------

/// `ChromaprintContext` (the C API handle).
///
/// `chromaprint_new(algorithm)` keeps the algorithm for the compression
/// header; an unknown algorithm falls back to the TEST1 configuration
/// (`Fingerprinter::Fingerprinter` does `if (!config) config = new
/// FingerprinterConfigurationTest1()`), but `algorithm` itself is kept.
pub struct ChromaprintContext {
    algorithm: i32,
    fingerprinter: Fingerprinter,
}

impl std::fmt::Debug for ChromaprintContext {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ChromaprintContext")
            .field("algorithm", &self.algorithm)
            .finish_non_exhaustive()
    }
}

impl ChromaprintContext {
    /// `chromaprint_new(algorithm)`.
    #[must_use]
    pub fn new(algorithm: i32) -> Self {
        Self {
            algorithm,
            fingerprinter: Fingerprinter::new(AlgorithmConfig::from_algorithm(algorithm)),
        }
    }

    /// `chromaprint_get_algorithm()`.
    #[must_use]
    pub fn algorithm(&self) -> i32 {
        self.algorithm
    }

    /// `chromaprint_set_option(name, value)`: 1 on success, 0 on error.
    /// Only `silence_threshold` is supported, and only for algorithm 3.
    pub fn set_option(&mut self, name: &str, value: i32) -> bool {
        self.fingerprinter.set_option(name, value)
    }

    /// `chromaprint_start(sample_rate, num_channels)`: 1 on success.
    pub fn start(&mut self, sample_rate: i32, num_channels: i32) -> bool {
        self.fingerprinter.start(sample_rate, num_channels)
    }

    /// `chromaprint_feed(data, length)`: 1 on success.
    pub fn feed(&mut self, data: &[i16]) -> bool {
        self.fingerprinter.consume(data);
        true
    }

    /// `chromaprint_finish()`.
    pub fn finish(&mut self) {
        self.fingerprinter.finish();
    }

    /// `chromaprint_get_raw_fingerprint()`.
    #[must_use]
    pub fn raw_fingerprint(&self) -> Vec<u32> {
        self.fingerprinter.fingerprint().to_vec()
    }

    /// `chromaprint_clear_fingerprint()`.
    pub fn clear_fingerprint(&mut self) {
        self.fingerprinter.clear_fingerprint();
    }

    /// `chromaprint_get_fingerprint_hash()` (SimHash of the raw fingerprint).
    #[must_use]
    pub fn fingerprint_hash(&self) -> u32 {
        simhash(&self.fingerprinter.fingerprint())
    }
}

/// `chromaprint_encode_fingerprint(fp, size, algorithm, &enc, &size, base64)`.
///
/// Returns `None` when `fp.len() > 0xFFFFFF` (the 24-bit size header
/// overflows; upstream 1.6.2 returns 0).
#[must_use]
pub fn encode_fingerprint(fp: &[u32], algorithm: i32, base64: bool) -> Option<Vec<u8>> {
    if fp.len() > 0xFF_FF_FF {
        return None;
    }
    let encoded = compress_fingerprint(fp, algorithm);
    if base64 {
        Some(base64_encode(&encoded))
    } else {
        Some(encoded)
    }
}

/// `chromaprint_hash_fingerprint()` / `SimHash()`.
#[must_use]
pub fn simhash(data: &[u32]) -> u32 {
    let mut v = [0i32; 32];
    for &local_hash in data {
        for (j, slot) in v.iter_mut().enumerate() {
            *slot += ((local_hash >> j) & 1) as i32;
        }
    }
    let threshold = (data.len() / 2) as i32;
    let mut hash = 0u32;
    for (i, slot) in v.iter().enumerate() {
        let b = u32::from(*slot > threshold);
        hash |= b << i;
    }
    hash
}

// ---------------------------------------------------------------------------
// Classifier / Filter / Quantizer (`classifier.h`, `filter.h`, `quantizer.h`)
// ---------------------------------------------------------------------------

/// `Filter(type, y, height, width)`.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Filter {
    type_: i32,
    y: i32,
    height: i32,
    width: i32,
}

impl Filter {
    const fn new(type_: i32, y: i32, height: i32, width: i32) -> Self {
        Self {
            type_,
            y,
            height,
            width,
        }
    }
}

/// `Quantizer(t0, t1, t2)`.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Quantizer {
    t0: f64,
    t1: f64,
    t2: f64,
}

impl Quantizer {
    const fn new(t0: f64, t1: f64, t2: f64) -> Self {
        Self { t0, t1, t2 }
    }

    /// `Quantizer::Quantize`.
    #[must_use]
    fn quantize(&self, value: f64) -> i32 {
        if value < self.t1 {
            if value < self.t0 {
                0
            } else {
                1
            }
        } else if value < self.t2 {
            2
        } else {
            3
        }
    }
}

/// `Classifier(filter, quantizer)`.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Classifier {
    filter: Filter,
    quantizer: Quantizer,
}

impl Classifier {
    const fn new(filter: Filter, quantizer: Quantizer) -> Self {
        Self { filter, quantizer }
    }

    /// `Classifier::Classify`.
    fn classify(&self, image: &RollingIntegralImage, x: usize) -> i32 {
        let value = self.filter.apply(image, x);
        self.quantizer.quantize(value)
    }
}

impl Filter {
    /// `Filter::Apply` (always with `SubtractLog`).
    fn apply(&self, image: &RollingIntegralImage, x: usize) -> f64 {
        let y = self.y as usize;
        let w = self.width as usize;
        let h = self.height as usize;
        match self.type_ {
            0 => {
                let a = image.area(x, y, x + w, y + h);
                subtract_log(a, 0.0)
            }
            1 => {
                let h_2 = h / 2;
                let a = image.area(x, y + h_2, x + w, y + h);
                let b = image.area(x, y, x + w, y + h_2);
                subtract_log(a, b)
            }
            2 => {
                let w_2 = w / 2;
                let a = image.area(x + w_2, y, x + w, y + h);
                let b = image.area(x, y, x + w_2, y + h);
                subtract_log(a, b)
            }
            3 => {
                let w_2 = w / 2;
                let h_2 = h / 2;
                let a = image.area(x, y + h_2, x + w_2, y + h)
                    + image.area(x + w_2, y, x + w, y + h_2);
                let b = image.area(x, y, x + w_2, y + h_2)
                    + image.area(x + w_2, y + h_2, x + w, y + h);
                subtract_log(a, b)
            }
            4 => {
                let h_3 = h / 3;
                let a = image.area(x, y + h_3, x + w, y + 2 * h_3);
                let b = image.area(x, y, x + w, y + h_3)
                    + image.area(x, y + 2 * h_3, x + w, y + h);
                subtract_log(a, b)
            }
            5 => {
                let w_3 = w / 3;
                let a = image.area(x + w_3, y, x + 2 * w_3, y + h);
                let b = image.area(x, y, x + w_3, y + h)
                    + image.area(x + 2 * w_3, y, x + w, y + h);
                subtract_log(a, b)
            }
            _ => 0.0,
        }
    }
}

/// `SubtractLog(a, b) = log((1.0 + a) / (1.0 + b))`.
fn subtract_log(a: f64, b: f64) -> f64 {
    ((1.0 + a) / (1.0 + b)).ln()
}

/// `GrayCode(i)` - `CODES[] = { 0, 1, 3, 2 }`.
fn gray_code(i: i32) -> i32 {
    const CODES: [i32; 4] = [0, 1, 3, 2];
    CODES[i as usize]
}

// ---------------------------------------------------------------------------
// FingerprinterConfiguration (`fingerprinter_configuration.*`)
// ---------------------------------------------------------------------------

/// `DEFAULT_SAMPLE_RATE`.
const DEFAULT_SAMPLE_RATE: i32 = 11025;

/// `kDefaultFrameSize`.
const K_DEFAULT_FRAME_SIZE: usize = 4096;
/// `kDefaultFrameOverlap = kDefaultFrameSize - kDefaultFrameSize / 3`.
const K_DEFAULT_FRAME_OVERLAP: usize = K_DEFAULT_FRAME_SIZE - K_DEFAULT_FRAME_SIZE / 3;
/// `kChromaFilterSize`.
const K_CHROMA_FILTER_SIZE: usize = 5;
/// `kChromaFilterCoefficients`.
const K_CHROMA_FILTER_COEFFICIENTS: [f64; K_CHROMA_FILTER_SIZE] =
    [0.25, 0.75, 1.0, 0.75, 0.25];

/// `kClassifiersTest1[16]`.
const K_CLASSIFIERS_TEST1: [Classifier; 16] = [
    Classifier::new(Filter::new(0, 0, 3, 15), Quantizer::new(2.10543, 2.45354, 2.69414)),
    Classifier::new(Filter::new(1, 0, 4, 14), Quantizer::new(-0.345922, 0.0463746, 0.446251)),
    Classifier::new(Filter::new(1, 4, 4, 11), Quantizer::new(-0.392132, 0.0291077, 0.443391)),
    Classifier::new(Filter::new(3, 0, 4, 14), Quantizer::new(-0.192851, 0.00583535, 0.204053)),
    Classifier::new(Filter::new(2, 8, 2, 4), Quantizer::new(-0.0771619, -0.00991999, 0.0575406)),
    Classifier::new(Filter::new(5, 6, 2, 15), Quantizer::new(-0.710437, -0.518954, -0.330402)),
    Classifier::new(Filter::new(1, 9, 2, 16), Quantizer::new(-0.353724, -0.0189719, 0.289768)),
    Classifier::new(Filter::new(3, 4, 2, 10), Quantizer::new(-0.128418, -0.0285697, 0.0591791)),
    Classifier::new(Filter::new(3, 9, 2, 16), Quantizer::new(-0.139052, -0.0228468, 0.0879723)),
    Classifier::new(Filter::new(2, 1, 3, 6), Quantizer::new(-0.133562, 0.00669205, 0.155012)),
    Classifier::new(Filter::new(3, 3, 6, 2), Quantizer::new(-0.0267, 0.00804829, 0.0459773)),
    Classifier::new(Filter::new(2, 8, 1, 10), Quantizer::new(-0.0972417, 0.0152227, 0.129003)),
    Classifier::new(Filter::new(3, 4, 4, 14), Quantizer::new(-0.141434, 0.00374515, 0.149935)),
    Classifier::new(Filter::new(5, 4, 2, 15), Quantizer::new(-0.64035, -0.466999, -0.285493)),
    Classifier::new(Filter::new(5, 9, 2, 3), Quantizer::new(-0.322792, -0.254258, -0.174278)),
    Classifier::new(Filter::new(2, 1, 8, 4), Quantizer::new(-0.0741375, -0.00590933, 0.0600357)),
];

/// `kClassifiersTest2[16]` (also used by TEST3, TEST4 and TEST5).
const K_CLASSIFIERS_TEST2: [Classifier; 16] = [
    Classifier::new(Filter::new(0, 4, 3, 15), Quantizer::new(1.98215, 2.35817, 2.63523)),
    Classifier::new(Filter::new(4, 4, 6, 15), Quantizer::new(-1.03809, -0.651211, -0.282167)),
    Classifier::new(Filter::new(1, 0, 4, 16), Quantizer::new(-0.298702, 0.119262, 0.558497)),
    Classifier::new(Filter::new(3, 8, 2, 12), Quantizer::new(-0.105439, 0.0153946, 0.135898)),
    Classifier::new(Filter::new(3, 4, 4, 8), Quantizer::new(-0.142891, 0.0258736, 0.200632)),
    Classifier::new(Filter::new(4, 0, 3, 5), Quantizer::new(-0.826319, -0.590612, -0.368214)),
    Classifier::new(Filter::new(1, 2, 2, 9), Quantizer::new(-0.557409, -0.233035, 0.0534525)),
    Classifier::new(Filter::new(2, 7, 3, 4), Quantizer::new(-0.0646826, 0.00620476, 0.0784847)),
    Classifier::new(Filter::new(2, 6, 2, 16), Quantizer::new(-0.192387, -0.029699, 0.215855)),
    Classifier::new(Filter::new(2, 1, 3, 2), Quantizer::new(-0.0397818, -0.00568076, 0.0292026)),
    Classifier::new(Filter::new(5, 10, 1, 15), Quantizer::new(-0.53823, -0.369934, -0.190235)),
    Classifier::new(Filter::new(3, 6, 2, 10), Quantizer::new(-0.124877, 0.0296483, 0.139239)),
    Classifier::new(Filter::new(2, 1, 1, 14), Quantizer::new(-0.101475, 0.0225617, 0.231971)),
    Classifier::new(Filter::new(3, 5, 6, 4), Quantizer::new(-0.0799915, -0.00729616, 0.063262)),
    Classifier::new(Filter::new(1, 9, 2, 12), Quantizer::new(-0.272556, 0.019424, 0.302559)),
    Classifier::new(Filter::new(3, 4, 2, 14), Quantizer::new(-0.164292, -0.0321188, 0.0846339)),
];

/// `CreateFingerprinterConfiguration(algorithm)`; unknown algorithms fall
/// back to TEST1 like the upstream `Fingerprinter` constructor.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum AlgorithmConfig {
    Test1,
    Test2,
    Test3,
    Test4,
    Test5,
}

impl AlgorithmConfig {
    fn from_algorithm(algorithm: i32) -> Self {
        match algorithm {
            CHROMAPRINT_ALGORITHM_TEST1 => Self::Test1,
            CHROMAPRINT_ALGORITHM_TEST2 => Self::Test2,
            CHROMAPRINT_ALGORITHM_TEST3 => Self::Test3,
            CHROMAPRINT_ALGORITHM_TEST4 => Self::Test4,
            CHROMAPRINT_ALGORITHM_TEST5 => Self::Test5,
            _ => Self::Test1,
        }
    }

    fn classifiers(&self) -> &'static [Classifier] {
        match self {
            Self::Test1 => &K_CLASSIFIERS_TEST1,
            _ => &K_CLASSIFIERS_TEST2,
        }
    }

    fn filter_coefficients(&self) -> &'static [f64] {
        &K_CHROMA_FILTER_COEFFICIENTS
    }

    /// `set_interpolate(true)` is only called by TEST3, but the upstream
    /// `Fingerprinter` constructor never forwards it to `Chroma` (the
    /// `//m_chroma->set_interpolate(true);` line is commented out), so this
    /// flag is dead code in 1.6.2. Kept for API fidelity.
    #[allow(dead_code)]
    fn interpolate(&self) -> bool {
        matches!(self, Self::Test3)
    }

    fn frame_size(&self) -> usize {
        match self {
            Self::Test5 => K_DEFAULT_FRAME_SIZE / 2,
            _ => K_DEFAULT_FRAME_SIZE,
        }
    }

    fn frame_overlap(&self) -> usize {
        match self {
            Self::Test1 | Self::Test2 | Self::Test4 => K_DEFAULT_FRAME_OVERLAP,
            // Test3 never calls set_frame_overlap(); the base ctor leaves 0.
            Self::Test3 => 0,
            Self::Test5 => K_DEFAULT_FRAME_SIZE / 2 - K_DEFAULT_FRAME_SIZE / 4,
        }
    }

    fn remove_silence(&self) -> bool {
        matches!(self, Self::Test4)
    }

    fn silence_threshold(&self) -> i32 {
        if matches!(self, Self::Test4) {
            50
        } else {
            0
        }
    }
}

// ---------------------------------------------------------------------------
// RollingIntegralImage (`utils/rolling_integral_image.h`)
// ---------------------------------------------------------------------------

struct RollingIntegralImage {
    max_rows: usize,
    num_columns: usize,
    num_rows: usize,
    data: Vec<f64>,
}

impl RollingIntegralImage {
    fn new(max_rows: usize) -> Self {
        Self {
            max_rows: max_rows + 1,
            num_columns: 0,
            num_rows: 0,
            data: Vec::new(),
        }
    }

    fn reset(&mut self) {
        self.data.clear();
        self.num_rows = 0;
        self.num_columns = 0;
    }

    #[allow(dead_code)]
    fn num_columns(&self) -> usize {
        self.num_columns
    }

    fn num_rows(&self) -> usize {
        self.num_rows
    }

    fn get_row(&self, i: usize) -> usize {
        (i % self.max_rows) * self.num_columns
    }

    /// `Area(r1, c1, r2, c2)`.
    fn area(&self, r1: usize, c1: usize, r2: usize, c2: usize) -> f64 {
        if r1 == r2 || c1 == c2 {
            return 0.0;
        }
        if r1 == 0 {
            let row = self.get_row(r2 - 1);
            if c1 == 0 {
                self.data[row + c2 - 1]
            } else {
                self.data[row + c2 - 1] - self.data[row + c1 - 1]
            }
        } else {
            let row1 = self.get_row(r1 - 1);
            let row2 = self.get_row(r2 - 1);
            if c1 == 0 {
                self.data[row2 + c2 - 1] - self.data[row1 + c2 - 1]
            } else {
                self.data[row2 + c2 - 1]
                    - self.data[row1 + c2 - 1]
                    - self.data[row2 + c1 - 1]
                    + self.data[row1 + c1 - 1]
            }
        }
    }

    /// `AddRow(begin, end)` - prefix sum plus the previous row.
    fn add_row(&mut self, row: &[f64]) {
        let size = row.len();
        if self.num_columns == 0 {
            self.num_columns = size;
            self.data.resize(self.max_rows * self.num_columns, 0.0);
        }
        let current = self.get_row(self.num_rows);
        let mut sum = 0.0;
        for (i, &v) in row.iter().enumerate() {
            sum += v;
            self.data[current + i] = sum;
        }
        if self.num_rows > 0 {
            let last = self.get_row(self.num_rows - 1);
            for i in 0..self.num_columns {
                self.data[current + i] += self.data[last + i];
            }
        }
        self.num_rows += 1;
    }
}

// ---------------------------------------------------------------------------
// FingerprintCalculator (`fingerprint_calculator.*`)
// ---------------------------------------------------------------------------

struct FingerprintCalculator {
    classifiers: &'static [Classifier],
    max_filter_width: usize,
    image: RollingIntegralImage,
    fingerprint: Vec<u32>,
}

impl FingerprintCalculator {
    fn new(classifiers: &'static [Classifier]) -> Self {
        let max_filter_width = classifiers
            .iter()
            .map(|c| c.filter.width as usize)
            .max()
            .unwrap_or(0);
        Self {
            classifiers,
            max_filter_width,
            image: RollingIntegralImage::new(256),
            fingerprint: Vec::new(),
        }
    }

    fn reset(&mut self) {
        self.image.reset();
        self.fingerprint.clear();
    }

    fn clear_fingerprint(&mut self) {
        self.fingerprint.clear();
    }

    fn fingerprint(&self) -> &[u32] {
        &self.fingerprint
    }

    fn consume(&mut self, features: &[f64]) {
        self.image.add_row(features);
        if self.image.num_rows() >= self.max_filter_width {
            let offset = self.image.num_rows() - self.max_filter_width;
            let mut bits = 0u32;
            for c in self.classifiers {
                bits = (bits << 2) | gray_code(c.classify(&self.image, offset)) as u32;
            }
            self.fingerprint.push(bits);
        }
    }
}

// ---------------------------------------------------------------------------
// Chroma / ChromaFilter / ChromaNormalizer
// (`chroma.*`, `chroma_filter.*`, `chroma_normalizer.h`)
// ---------------------------------------------------------------------------

/// `NUM_BANDS`.
const NUM_BANDS: usize = 12;
/// `MIN_FREQ`.
const MIN_FREQ: i32 = 28;
/// `MAX_FREQ`.
const MAX_FREQ: i32 = 3520;

/// `FreqToOctave(freq, base = 440.0 / 16.0)`.
fn freq_to_octave(freq: f64) -> f64 {
    let base = 440.0 / 16.0;
    (freq / base).ln() / 2.0f64.ln()
}

/// `IndexToFreq(i, frame_size, sample_rate)`.
fn index_to_freq(i: i32, frame_size: usize, sample_rate: i32) -> f64 {
    i as f64 * sample_rate as f64 / frame_size as f64
}

/// `FreqToIndex(freq, frame_size, sample_rate)`.
fn freq_to_index(freq: f64, frame_size: usize, sample_rate: i32) -> i32 {
    (frame_size as f64 * freq / sample_rate as f64).round() as i32
}

struct Chroma {
    interpolate: bool,
    notes: Vec<i8>,
    notes_frac: Vec<f64>,
    min_index: i32,
    max_index: i32,
    features: Vec<f64>,
}

impl Chroma {
    fn new(frame_size: usize, sample_rate: i32, interpolate: bool) -> Self {
        let mut c = Self {
            interpolate,
            notes: vec![0i8; frame_size],
            notes_frac: vec![0.0f64; frame_size],
            min_index: 0,
            max_index: 0,
            features: vec![0.0f64; NUM_BANDS],
        };
        c.prepare_notes(frame_size, sample_rate);
        c
    }

    fn prepare_notes(&mut self, frame_size: usize, sample_rate: i32) {
        self.min_index = 1.max(freq_to_index(MIN_FREQ as f64, frame_size, sample_rate));
        self.max_index = (frame_size as i32 / 2)
            .min(freq_to_index(MAX_FREQ as f64, frame_size, sample_rate));
        for i in self.min_index..self.max_index {
            let freq = index_to_freq(i, frame_size, sample_rate);
            let octave = freq_to_octave(freq);
            let note = NUM_BANDS as f64 * (octave - octave.floor());
            self.notes[i as usize] = note as i8;
            self.notes_frac[i as usize] = note - self.notes[i as usize] as f64;
        }
    }

    fn reset(&mut self) {}

    fn consume<F: FnMut(&mut [f64])>(&mut self, frame: &[f64], mut consumer: F) {
        for f in &mut self.features {
            *f = 0.0;
        }
        for i in self.min_index..self.max_index {
            let note = self.notes[i as usize];
            let energy = frame[i as usize];
            if self.interpolate {
                let mut note2 = note;
                let mut a = 1.0;
                if self.notes_frac[i as usize] < 0.5 {
                    note2 = (note + NUM_BANDS as i8 - 1) % NUM_BANDS as i8;
                    a = 0.5 + self.notes_frac[i as usize];
                }
                if self.notes_frac[i as usize] > 0.5 {
                    note2 = (note + 1) % NUM_BANDS as i8;
                    a = 1.5 - self.notes_frac[i as usize];
                }
                self.features[note as usize] += energy * a;
                self.features[note2 as usize] += energy * (1.0 - a);
            } else {
                self.features[note as usize] += energy;
            }
        }
        consumer(&mut self.features);
    }
}

struct ChromaFilter {
    coefficients: &'static [f64],
    length: usize,
    buffer: Vec<Vec<f64>>,
    result: Vec<f64>,
    buffer_offset: usize,
    buffer_size: usize,
}

impl ChromaFilter {
    fn new(coefficients: &'static [f64]) -> Self {
        Self {
            coefficients,
            length: coefficients.len(),
            buffer: vec![vec![0.0f64; NUM_BANDS]; 8],
            result: vec![0.0f64; NUM_BANDS],
            buffer_offset: 0,
            buffer_size: 1,
        }
    }

    fn reset(&mut self) {
        self.buffer_size = 1;
        self.buffer_offset = 0;
    }

    fn consume<F: FnMut(&mut [f64])>(&mut self, features: &[f64], mut consumer: F) {
        self.buffer[self.buffer_offset].copy_from_slice(features);
        self.buffer_offset = (self.buffer_offset + 1) % 8;
        if self.buffer_size >= self.length {
            let offset = (self.buffer_offset + 8 - self.length) % 8;
            for v in &mut self.result {
                *v = 0.0;
            }
            for i in 0..NUM_BANDS {
                for j in 0..self.length {
                    self.result[i] += self.buffer[(offset + j) % 8][i] * self.coefficients[j];
                }
            }
            consumer(&mut self.result);
        } else {
            self.buffer_size += 1;
        }
    }
}

/// `ChromaNormalizer::Consume` - `NormalizeVector(features, EuclideanNorm, 0.01)`.
fn normalize_vector(features: &mut [f64]) {
    let mut squares = 0.0;
    for &x in features.iter() {
        squares += x * x;
    }
    let norm = if squares > 0.0 { squares.sqrt() } else { 0.0 };
    if norm < 0.01 {
        for x in features.iter_mut() {
            *x = 0.0;
        }
    } else {
        for x in features.iter_mut() {
            *x /= norm;
        }
    }
}

// ---------------------------------------------------------------------------
// AudioSlicer (`audio/audio_slicer.h`)
// ---------------------------------------------------------------------------

struct AudioSlicer {
    size: usize,
    increment: usize,
    buffer: Vec<i16>,
    buffer_begin: usize,
    buffer_end: usize,
}

impl AudioSlicer {
    fn new(size: usize, increment: usize) -> Self {
        debug_assert!(size >= increment);
        Self {
            size,
            increment,
            buffer: vec![0i16; size * 2],
            buffer_begin: 0,
            buffer_end: 0,
        }
    }

    fn reset(&mut self) {
        self.buffer_begin = 0;
        self.buffer_end = 0;
    }

    /// `Process(begin, end, consumer)`; the consumer receives the two
    /// segments (buffered, input) that form one frame.
    fn process<F: FnMut(&[i16], &[i16])>(&mut self, input: &[i16], mut consumer: F) {
        let mut size = input.len();
        let mut begin = 0usize;
        let mut buffer_size = self.buffer_end - self.buffer_begin;

        while buffer_size > 0 && buffer_size + size >= self.size {
            consumer(
                &self.buffer[self.buffer_begin..self.buffer_end],
                &input[begin..begin + self.size - buffer_size],
            );
            if buffer_size >= self.increment {
                self.buffer_begin += self.increment;
                buffer_size -= self.increment;
                let available_buffer_size = self.buffer.len() - self.buffer_end;
                if buffer_size + available_buffer_size < self.size {
                    let n = self.buffer_end - self.buffer_begin;
                    self.buffer.copy_within(self.buffer_begin..self.buffer_end, 0);
                    self.buffer_begin = 0;
                    self.buffer_end = n;
                }
            } else {
                self.buffer_begin = 0;
                self.buffer_end = 0;
                let adv = self.increment - buffer_size;
                begin += adv;
                size -= adv;
                buffer_size = 0;
            }
        }

        if buffer_size == 0 {
            while size >= self.size {
                consumer(&input[begin..begin + self.size], &input[input.len()..input.len()]);
                begin += self.increment;
                size -= self.increment;
            }
        }

        debug_assert!(buffer_size + size < self.size);
        let n = input.len() - begin;
        self.buffer[self.buffer_end..self.buffer_end + n].copy_from_slice(&input[begin..]);
        self.buffer_end += n;
    }
}

// ---------------------------------------------------------------------------
// kissfft (`3rdparty/kissfft`, float backend)
// ---------------------------------------------------------------------------

type Cpx = (f32, f32);

const MAXFACTORS: usize = 32;

#[inline]
fn cmul(a: Cpx, b: Cpx) -> Cpx {
    (a.0 * b.0 - a.1 * b.1, a.0 * b.1 + a.1 * b.0)
}

#[inline]
fn cadd(a: Cpx, b: Cpx) -> Cpx {
    (a.0 + b.0, a.1 + b.1)
}

#[inline]
fn csub(a: Cpx, b: Cpx) -> Cpx {
    (a.0 - b.0, a.1 - b.1)
}

/// `kf_cexp(x, phase)`.
fn kf_cexp(phase: f64) -> Cpx {
    (phase.cos() as f32, phase.sin() as f32)
}

/// `kf_factor(n, facbuf)`.
fn kf_factor(mut n: i32, facbuf: &mut [i32]) {
    let mut p = 4;
    let floor_sqrt = (n as f64).sqrt().floor();
    let mut idx = 0usize;
    loop {
        while n % p != 0 {
            p = match p {
                4 => 2,
                2 => 3,
                _ => p + 2,
            };
            if p as f64 > floor_sqrt {
                p = n;
            }
        }
        n /= p;
        facbuf[idx] = p;
        idx += 1;
        facbuf[idx] = n;
        idx += 1;
        if n <= 1 {
            break;
        }
    }
}

/// `kf_bfly2`.
fn kf_bfly2(fout: &mut [Cpx], fstride: usize, st: &KissFftState, m: usize) {
    let mut tw1 = 0usize;
    for i in 0..m {
        let a = fout[i];
        let b = fout[i + m];
        let t = cmul(b, st.twiddles[tw1]);
        tw1 += fstride;
        fout[i + m] = csub(a, t);
        fout[i] = cadd(a, t);
    }
}

/// `kf_bfly3`.
fn kf_bfly3(fout: &mut [Cpx], fstride: usize, st: &KissFftState, m: usize) {
    let m2 = 2 * m;
    let epi3 = st.twiddles[fstride * m];
    let mut tw1 = 0usize;
    let mut tw2 = 0usize;
    for i in 0..m {
        let f0 = fout[i];
        let s1 = cmul(fout[i + m], st.twiddles[tw1]);
        let s2 = cmul(fout[i + m2], st.twiddles[tw2]);
        tw1 += fstride;
        tw2 += fstride * 2;
        let s3 = cadd(s1, s2);
        let mut s0 = csub(s1, s2);
        let mut fm = (f0.0 - s3.0 * 0.5, f0.1 - s3.1 * 0.5);
        s0 = (s0.0 * epi3.1, s0.1 * epi3.1);
        let f0 = cadd(f0, s3);
        let fm2 = (fm.0 + s0.1, fm.1 - s0.0);
        fm = (fm.0 - s0.1, fm.1 + s0.0);
        fout[i] = f0;
        fout[i + m] = fm;
        fout[i + m2] = fm2;
    }
}

/// `kf_bfly4`.
fn kf_bfly4(fout: &mut [Cpx], fstride: usize, st: &KissFftState, m: usize) {
    let m2 = 2 * m;
    let m3 = 3 * m;
    let mut tw1 = 0usize;
    let mut tw2 = 0usize;
    let mut tw3 = 0usize;
    for i in 0..m {
        let f0 = fout[i];
        let s0 = cmul(fout[i + m], st.twiddles[tw1]);
        let s1 = cmul(fout[i + m2], st.twiddles[tw2]);
        let s2 = cmul(fout[i + m3], st.twiddles[tw3]);
        tw1 += fstride;
        tw2 += fstride * 2;
        tw3 += fstride * 3;
        let s5 = csub(f0, s1);
        let mut f0 = cadd(f0, s1);
        let s3 = cadd(s0, s2);
        let s4 = csub(s0, s2);
        fout[i + m2] = csub(f0, s3);
        f0 = cadd(f0, s3);
        fout[i] = f0;
        if st.inverse != 0 {
            fout[i + m] = (s5.0 - s4.1, s5.1 + s4.0);
            fout[i + m3] = (s5.0 + s4.1, s5.1 - s4.0);
        } else {
            fout[i + m] = (s5.0 + s4.1, s5.1 - s4.0);
            fout[i + m3] = (s5.0 - s4.1, s5.1 + s4.0);
        }
    }
}

/// `kf_bfly5`.
fn kf_bfly5(fout: &mut [Cpx], fstride: usize, st: &KissFftState, m: usize) {
    let ya = st.twiddles[fstride * m];
    let yb = st.twiddles[fstride * 2 * m];
    for u in 0..m {
        let s0 = fout[u];
        let s1 = cmul(fout[u + m], st.twiddles[u * fstride]);
        let s2 = cmul(fout[u + 2 * m], st.twiddles[2 * u * fstride]);
        let s3 = cmul(fout[u + 3 * m], st.twiddles[3 * u * fstride]);
        let s4 = cmul(fout[u + 4 * m], st.twiddles[4 * u * fstride]);

        let s7 = cadd(s1, s4);
        let s10 = csub(s1, s4);
        let s8 = cadd(s2, s3);
        let s9 = csub(s2, s3);

        let f0 = (s0.0 + s7.0 + s8.0, s0.1 + s7.1 + s8.1);
        let s5 = (
            s0.0 + s7.0 * ya.0 + s8.0 * yb.0,
            s0.1 + s7.1 * ya.0 + s8.1 * yb.0,
        );
        let s6 = (
            s10.1 * ya.1 + s9.1 * yb.1,
            -(s10.0 * ya.1) - s9.0 * yb.1,
        );
        fout[u + m] = csub(s5, s6);
        fout[u + 4 * m] = cadd(s5, s6);
        let s11 = (
            s0.0 + s7.0 * yb.0 + s8.0 * ya.0,
            s0.1 + s7.1 * yb.0 + s8.1 * ya.0,
        );
        let s12 = (
            -(s10.1 * yb.1) + s9.1 * ya.1,
            s10.0 * yb.1 - s9.0 * ya.1,
        );
        fout[u + 2 * m] = cadd(s11, s12);
        fout[u + 3 * m] = csub(s11, s12);
        fout[u] = f0;
    }
}

/// `kf_bfly_generic`.
fn kf_bfly_generic(fout: &mut [Cpx], fstride: usize, st: &KissFftState, m: usize, p: usize) {
    let norig = st.nfft as usize;
    let mut scratch = vec![(0.0f32, 0.0f32); p];
    for u in 0..m {
        let mut k = u;
        for q1 in 0..p {
            scratch[q1] = fout[k];
            k += m;
        }
        k = u;
        for _q1 in 0..p {
            let mut twidx = 0usize;
            fout[k] = scratch[0];
            for q in 1..p {
                twidx += fstride * k;
                if twidx >= norig {
                    twidx -= norig;
                }
                let t = cmul(scratch[q], st.twiddles[twidx]);
                fout[k] = cadd(fout[k], t);
            }
            k += m;
        }
    }
}

/// `kf_work`.
fn kf_work(
    fout: &mut [Cpx],
    fin: &[Cpx],
    fin_off: usize,
    fstride: usize,
    in_stride: usize,
    factors: &[i32],
    st: &KissFftState,
) {
    let p = factors[0] as usize;
    let m = factors[1] as usize;
    let fout_end = p * m;

    if m == 1 {
        let mut fout_idx = 0usize;
        let mut f_idx = fin_off;
        loop {
            fout[fout_idx] = fin[f_idx];
            f_idx += fstride * in_stride;
            fout_idx += 1;
            if fout_idx == fout_end {
                break;
            }
        }
    } else {
        let mut fout_idx = 0usize;
        let mut f_idx = fin_off;
        loop {
            kf_work(
                &mut fout[fout_idx..fout_idx + m],
                fin,
                f_idx,
                fstride * p,
                in_stride,
                &factors[2..],
                st,
            );
            f_idx += fstride * in_stride;
            fout_idx += m;
            if fout_idx == fout_end {
                break;
            }
        }
    }

    match p {
        2 => kf_bfly2(fout, fstride, st, m),
        3 => kf_bfly3(fout, fstride, st, m),
        4 => kf_bfly4(fout, fstride, st, m),
        5 => kf_bfly5(fout, fstride, st, m),
        _ => kf_bfly_generic(fout, fstride, st, m, p),
    }
}

/// `struct kiss_fft_state`.
struct KissFftState {
    nfft: i32,
    inverse: i32,
    factors: [i32; 2 * MAXFACTORS],
    twiddles: Vec<Cpx>,
}

impl KissFftState {
    /// `kiss_fft_alloc(nfft, inverse_fft, NULL, NULL)`.
    fn alloc(nfft: i32, inverse: i32) -> Self {
        let mut twiddles = vec![(0.0f32, 0.0f32); nfft as usize];
        for i in 0..nfft {
            let pi = 3.141592653589793238462643383279502884197169399375105820974944;
            let mut phase = -2.0 * pi * i as f64 / nfft as f64;
            if inverse != 0 {
                phase *= -1.0;
            }
            twiddles[i as usize] = kf_cexp(phase);
        }
        let mut factors = [0i32; 2 * MAXFACTORS];
        kf_factor(nfft, &mut factors);
        Self {
            nfft,
            inverse,
            factors,
            twiddles,
        }
    }

    /// `kiss_fft` (out-of-place).
    fn kiss_fft(&self, fin: &[Cpx], fout: &mut [Cpx]) {
        kf_work(fout, fin, 0, 1, 1, &self.factors, self);
    }
}

/// `struct kiss_fftr_state`.
struct KissFftrCfg {
    substate: KissFftState,
    tmpbuf: Vec<Cpx>,
    super_twiddles: Vec<Cpx>,
}

impl KissFftrCfg {
    /// `kiss_fftr_alloc(nfft, inverse_fft, NULL, NULL)`.
    fn alloc(nfft: i32, inverse: i32) -> Self {
        let sub_nfft = nfft >> 1;
        let substate = KissFftState::alloc(sub_nfft, inverse);
        let tmpbuf = vec![(0.0f32, 0.0f32); sub_nfft as usize];
        let mut super_twiddles = vec![(0.0f32, 0.0f32); (sub_nfft / 2) as usize];
        for i in 0..sub_nfft / 2 {
            // double phase = -pi * ((double)(i+1) / nfft + .5);
            let mut phase = -3.14159265358979323846264338327
                * ((i as f64 + 1.0) / sub_nfft as f64 + 0.5);
            if inverse != 0 {
                phase *= -1.0;
            }
            super_twiddles[i as usize] = kf_cexp(phase);
        }
        Self {
            substate,
            tmpbuf,
            super_twiddles,
        }
    }

    /// `kiss_fftr`.
    fn kiss_fftr(&mut self, timedata: &[f32], freqdata: &mut [Cpx], fin: &mut [Cpx]) {
        let ncfft = self.substate.nfft as usize;
        for i in 0..ncfft {
            fin[i] = (timedata[2 * i], timedata[2 * i + 1]);
        }
        self.substate.kiss_fft(fin, &mut self.tmpbuf);

        let tdc = self.tmpbuf[0];
        freqdata[0].0 = tdc.0 + tdc.1;
        freqdata[ncfft].0 = tdc.0 - tdc.1;
        freqdata[ncfft].1 = 0.0;
        freqdata[0].1 = 0.0;

        for k in 1..=ncfft / 2 {
            let fpk = self.tmpbuf[k];
            let fpnk = (self.tmpbuf[ncfft - k].0, -self.tmpbuf[ncfft - k].1);
            let f1k = cadd(fpk, fpnk);
            let f2k = csub(fpk, fpnk);
            let tw = cmul(f2k, self.super_twiddles[k - 1]);
            freqdata[k].0 = (f1k.0 + tw.0) * 0.5;
            freqdata[k].1 = (f1k.1 + tw.1) * 0.5;
            freqdata[ncfft - k].0 = (f1k.0 - tw.0) * 0.5;
            freqdata[ncfft - k].1 = (tw.1 - f1k.1) * 0.5;
        }
    }
}

/// `PrepareHammingWindow(first, last, scale)`.
fn prepare_hamming_window(window: &mut [f32], scale: f64) {
    let size = window.len();
    for (i, slot) in window.iter_mut().enumerate() {
        *slot = (scale
            * (0.54
                - 0.46
                    * (i as f64 * 2.0 * std::f64::consts::PI / (size as f64 - 1.0)).cos()))
            as f32;
    }
}

/// `FFTLib` (`fft_lib_kissfft.cpp`).
struct KissFft {
    frame_size: usize,
    window: Vec<f32>,
    input: Vec<f32>,
    output: Vec<Cpx>,
    fin: Vec<Cpx>,
    cfg: KissFftrCfg,
}

impl KissFft {
    fn new(frame_size: usize) -> Self {
        let mut window = vec![0.0f32; frame_size];
        prepare_hamming_window(&mut window, 1.0 / i16::MAX as f64);
        let input = vec![0.0f32; frame_size];
        let output = vec![(0.0f32, 0.0f32); frame_size];
        let fin = vec![(0.0f32, 0.0f32); frame_size / 2];
        let cfg = KissFftrCfg::alloc(frame_size as i32, 0);
        Self {
            frame_size,
            window,
            input,
            output,
            fin,
            cfg,
        }
    }

    /// `Load(b1, e1, b2, e2)` - windowed concat of the two segments.
    fn load(&mut self, b1: &[i16], b2: &[i16]) {
        let n1 = b1.len();
        let n2 = b2.len();
        for i in 0..n1 {
            self.input[i] = b1[i] as f32 * self.window[i];
        }
        for i in 0..n2 {
            self.input[n1 + i] = b2[i] as f32 * self.window[n1 + i];
        }
    }

    /// `Compute(frame)`.
    fn compute(&mut self, frame: &mut [f64]) {
        self.cfg.kiss_fftr(&self.input, &mut self.output, &mut self.fin);
        for i in 0..=self.frame_size / 2 {
            let o = self.output[i];
            frame[i] = (o.0 * o.0 + o.1 * o.1) as f64;
        }
    }
}

/// `FFT` (`fft.cpp`).
struct FFTEngine {
    frame: Vec<f64>,
    slicer: AudioSlicer,
    lib: KissFft,
}

impl FFTEngine {
    fn new(frame_size: usize, overlap: usize) -> Self {
        Self {
            frame: vec![0.0f64; 1 + frame_size / 2],
            slicer: AudioSlicer::new(frame_size, frame_size - overlap),
            lib: KissFft::new(frame_size),
        }
    }

    fn reset(&mut self) {
        self.slicer.reset();
    }

    fn consume<F: FnMut(&[f64])>(&mut self, samples: &[i16], mut consumer: F) {
        let Self {
            slicer,
            lib,
            frame,
            ..
        } = self;
        slicer.process(samples, &mut |b1: &[i16], b2: &[i16]| {
            lib.load(b1, b2);
            lib.compute(frame);
            consumer(frame);
        });
    }
}

// ---------------------------------------------------------------------------
// avresample (`avresample/resample2.c`, FILTER_SHIFT 15 / WINDOW_TYPE 9)
// ---------------------------------------------------------------------------

/// `FILTER_SHIFT` (CONFIG_RESAMPLE_HP off).
const FILTER_SHIFT: i32 = 15;
/// `WINDOW_TYPE` (Kaiser, beta = 9).
const WINDOW_TYPE: f64 = 9.0;
/// `FELEM_MAX` (INT16_MAX).
const FELEM_MAX: i32 = i16::MAX as i32;
/// `FELEM_MIN` (INT16_MIN).
const FELEM_MIN: i32 = i16::MIN as i32;

/// `bessel(x)` - 0th order modified Bessel function of the first kind.
fn bessel(mut x: f64) -> f64 {
    let mut v = 1.0;
    let mut lastv = 0.0;
    let mut t = 1.0;
    let mut i = 1i32;
    x = x * x / 4.0;
    while v != lastv {
        lastv = v;
        t *= x / (i * i) as f64;
        v += t;
        i += 1;
    }
    v
}

/// `build_filter(filter, factor, tap_count, phase_count, scale, type)`.
fn build_filter(
    filter: &mut [i16],
    mut factor: f64,
    tap_count: usize,
    phase_count: usize,
    scale: f64,
    type_: f64,
) {
    let center = (tap_count - 1) / 2;
    let mut tab = vec![0.0f64; tap_count];

    // if upsampling, only need to interpolate, no filter
    if factor > 1.0 {
        factor = 1.0;
    }

    for ph in 0..phase_count {
        let mut norm = 0.0;
        for i in 0..tap_count {
            let x = std::f64::consts::PI
                * ((i as f64 - center as f64) - ph as f64 / phase_count as f64)
                * factor;
            let mut y = if x == 0.0 { 1.0 } else { x.sin() / x };
            match type_ as i32 {
                0 => {
                    // first order derivative = -0.5
                    let d = -0.5f64;
                    let xa = ((i as f64 - center as f64) - ph as f64 / phase_count as f64)
                        * factor
                        .abs();
                    y = if xa < 1.0 {
                        1.0 - 3.0 * xa * xa + 2.0 * xa * xa * xa
                            + d * (-xa * xa + xa * xa * xa)
                    } else {
                        d * (-4.0 + 8.0 * xa - 5.0 * xa * xa + xa * xa * xa)
                    };
                }
                1 => {
                    let w = 2.0 * x / (factor * tap_count as f64) + std::f64::consts::PI;
                    y *= 0.3635819
                        - 0.4891775 * w.cos()
                        + 0.1365995 * (2.0 * w).cos()
                        - 0.0106411 * (3.0 * w).cos();
                }
                _ => {
                    // Kaiser window (WINDOW_TYPE 9 for the internal avresample).
                    let w = 2.0 * x / (factor * tap_count as f64 * std::f64::consts::PI);
                    y *= bessel(type_ * (1.0 - w * w).max(0.0).sqrt());
                }
            }
            tab[i] = y;
            norm += y;
        }
        for i in 0..tap_count {
            // av_clip(lrintf(tab[i] * scale / norm), FELEM_MIN, FELEM_MAX)
            let v = (tab[i] * scale / norm) as f32;
            let l = v.round_ties_even() as i64;
            filter[ph * tap_count + i] = l.clamp(FELEM_MIN as i64, FELEM_MAX as i64) as i16;
        }
    }
}

/// `AVResampleContext`.
struct AvResampleContext {
    filter_bank: Vec<i16>,
    filter_length: i32,
    ideal_dst_incr: i32,
    dst_incr: i32,
    index: i32,
    frac: i32,
    src_incr: i32,
    compensation_distance: i32,
    phase_shift: i32,
    phase_mask: i32,
    linear: i32,
}

impl AvResampleContext {
    /// `av_resample_init(out_rate, in_rate, filter_size, phase_shift, linear, cutoff)`.
    fn new(out_rate: i32, in_rate: i32, filter_size: i32, phase_shift: i32, linear: i32, cutoff: f64) -> Self {
        let factor = (out_rate as f64 * cutoff / in_rate as f64).min(1.0);
        let phase_count = 1i32 << phase_shift;
        let filter_length = ((filter_size as f64 / factor).ceil() as i32).max(1);
        let mut filter_bank = vec![0i16; (filter_length * (phase_count + 1)) as usize];
        build_filter(
            &mut filter_bank,
            factor,
            filter_length as usize,
            phase_count as usize,
            (1i32 << FILTER_SHIFT) as f64,
            WINDOW_TYPE,
        );
        // memcpy(&filter_bank[filter_length*phase_count+1], filter_bank, (filter_length-1)*2)
        filter_bank.copy_within(
            0..(filter_length - 1) as usize,
            (filter_length * phase_count + 1) as usize,
        );
        filter_bank[(filter_length * phase_count) as usize] =
            filter_bank[(filter_length - 1) as usize];

        Self {
            filter_bank,
            filter_length,
            ideal_dst_incr: in_rate * phase_count,
            dst_incr: in_rate * phase_count,
            index: -phase_count * ((filter_length - 1) / 2),
            frac: 0,
            src_incr: out_rate,
            compensation_distance: 0,
            phase_shift,
            phase_mask: phase_count - 1,
            linear,
        }
    }

    /// `av_resample(c, dst, src, consumed, src_size, dst_size, update_ctx)`.
    #[allow(clippy::too_many_arguments)]
    fn av_resample(
        &mut self,
        dst: &mut [i16],
        src: &[i16],
        consumed: &mut i32,
        src_size: i32,
        dst_size: i32,
        update_ctx: i32,
    ) -> i32 {
        let mut dst_index = 0i32;
        let mut index = self.index;
        let mut frac = self.frac;
        let mut dst_incr_frac = self.dst_incr % self.src_incr;
        let mut dst_incr = self.dst_incr / self.src_incr;
        let mut compensation_distance = self.compensation_distance;

        if compensation_distance == 0 && self.filter_length == 1 && self.phase_shift == 0 {
            let mut index2 = (index as i64) << 32;
            let incr = (1i64 << 32) * self.dst_incr as i64 / self.src_incr as i64;
            let mut dst_size = dst_size;
            let max_dst = (src_size - 1 - index) as i64 * self.src_incr as i64 / self.dst_incr as i64;
            if (dst_size as i64) > max_dst {
                dst_size = max_dst as i32;
            }
            while dst_index < dst_size {
                dst[dst_index as usize] = src[(index2 >> 32) as usize];
                index2 += incr;
                dst_index += 1;
            }
            frac += dst_index * dst_incr_frac;
            index += dst_index * dst_incr;
            index += frac / self.src_incr;
            frac %= self.src_incr;
        } else {
            while dst_index < dst_size {
                let filter_off =
                    (self.filter_length * (index & self.phase_mask)) as usize;
                let sample_index = index >> self.phase_shift;
                let mut val = 0i32;

                if sample_index < 0 {
                    for i in 0..self.filter_length as usize {
                        let idx = (sample_index + i as i32).wrapping_abs() % src_size;
                        val = val.wrapping_add(
                            src[idx as usize] as i32 * self.filter_bank[filter_off + i] as i32,
                        );
                    }
                } else if sample_index + self.filter_length > src_size {
                    break;
                } else if self.linear != 0 {
                    let mut v2 = 0i32;
                    for i in 0..self.filter_length as usize {
                        let s = src[(sample_index + i as i32) as usize] as i32;
                        val = val.wrapping_add(s * self.filter_bank[filter_off + i] as i32);
                        v2 = v2.wrapping_add(
                            s * self.filter_bank[filter_off + i + self.filter_length as usize] as i32,
                        );
                    }
                    // val += (v2 - val) * (int64_t)frac / src_incr
                    let delta =
                        (v2.wrapping_sub(val)) as i64 * frac as i64 / self.src_incr as i64;
                    val = val.wrapping_add(delta as i32);
                } else {
                    for i in 0..self.filter_length as usize {
                        val = val.wrapping_add(
                            src[(sample_index + i as i32) as usize] as i32
                                * self.filter_bank[filter_off + i] as i32,
                        );
                    }
                }

                val = val.wrapping_add(1 << (FILTER_SHIFT - 1)) >> FILTER_SHIFT;
                dst[dst_index as usize] = if (val.wrapping_add(32768) as u32) > 65535 {
                    ((val >> 31) ^ 32767) as i16
                } else {
                    val as i16
                };

                frac += dst_incr_frac;
                index += dst_incr;
                if frac >= self.src_incr {
                    frac -= self.src_incr;
                    index += 1;
                }

                if dst_index + 1 == compensation_distance {
                    compensation_distance = 0;
                    dst_incr_frac = self.ideal_dst_incr % self.src_incr;
                    dst_incr = self.ideal_dst_incr / self.src_incr;
                }
                dst_index += 1;
            }
        }

        *consumed = index.max(0) >> self.phase_shift;
        if index >= 0 {
            index &= self.phase_mask;
        }

        if compensation_distance != 0 {
            compensation_distance -= dst_index;
        }

        if update_ctx != 0 {
            self.frac = frac;
            self.index = index;
            self.dst_incr = dst_incr_frac + self.src_incr * dst_incr;
            self.compensation_distance = compensation_distance;
        }

        dst_index
    }
}

// ---------------------------------------------------------------------------
// MovingAverage / SilenceRemover (`moving_average.h`, `silence_remover.*`)
// ---------------------------------------------------------------------------

/// `MovingAverage<int16_t>` (window 55 = 5 ms at 11025 Hz).
struct MovingAverage {
    buffer: Vec<i16>,
    size: i32,
    offset: i32,
    sum: i32,
    count: i32,
}

impl MovingAverage {
    fn new(size: i32) -> Self {
        Self {
            buffer: vec![0i16; size as usize],
            size,
            offset: 0,
            sum: 0,
            count: 0,
        }
    }

    fn add_value(&mut self, x: i16) {
        self.sum = self.sum.wrapping_add(x as i32);
        self.sum = self.sum.wrapping_sub(self.buffer[self.offset as usize] as i32);
        if self.count < self.size {
            self.count += 1;
        }
        self.buffer[self.offset as usize] = x;
        self.offset = (self.offset + 1) % self.size;
    }

    fn get_average(&self) -> i16 {
        if self.count == 0 {
            0
        } else {
            (self.sum / self.count) as i16
        }
    }
}

/// `kSilenceWindow`.
const K_SILENCE_WINDOW: i32 = 55;

struct SilenceRemover {
    start: bool,
    threshold: i32,
    average: MovingAverage,
}

impl SilenceRemover {
    fn new() -> Self {
        Self {
            start: true,
            threshold: 0,
            average: MovingAverage::new(K_SILENCE_WINDOW),
        }
    }

    fn set_threshold(&mut self, value: i32) {
        self.threshold = value;
    }

    /// `Consume(input, length)`; returns the number of leading samples that
    /// were skipped (the consumer receives the suffix).
    fn consume(&mut self, input: &[i16]) -> usize {
        let mut start = 0usize;
        if self.start {
            while start < input.len() {
                self.average
                    .add_value(input[start].wrapping_abs());
                if i32::from(self.average.get_average()) > self.threshold {
                    self.start = false;
                    break;
                }
                start += 1;
            }
        }
        start
    }
}

// ---------------------------------------------------------------------------
// AudioProcessor (`audio_processor.*`)
// ---------------------------------------------------------------------------

/// `kMinSampleRate`.
const K_MIN_SAMPLE_RATE: i32 = 1000;
/// `kMaxBufferSize`.
const K_MAX_BUFFER_SIZE: usize = 1024 * 32;

/// `AudioProcessor` (no swresample; internal avresample when needed).
struct AudioProcessor {
    buffer: Vec<i16>,
    buffer_offset: usize,
    resample_buffer: Vec<i16>,
    target_sample_rate: i32,
    num_channels: i32,
    leftover: Vec<i16>,
    resample_ctx: Option<AvResampleContext>,
}

impl AudioProcessor {
    fn new(sample_rate: i32) -> Self {
        Self {
            buffer: vec![0i16; K_MAX_BUFFER_SIZE],
            buffer_offset: 0,
            resample_buffer: vec![0i16; K_MAX_BUFFER_SIZE],
            target_sample_rate: sample_rate,
            num_channels: 0,
            leftover: Vec::new(),
            resample_ctx: None,
        }
    }

    /// `Reset(sample_rate, num_channels)`.
    fn reset(&mut self, sample_rate: i32, num_channels: i32) -> bool {
        if num_channels <= 0 {
            return false;
        }
        if sample_rate <= K_MIN_SAMPLE_RATE {
            return false;
        }
        self.buffer_offset = 0;
        self.leftover.clear();
        self.resample_ctx = None;
        if sample_rate != self.target_sample_rate {
            // av_resample_init(11025, sample_rate, 16, 8, 0, 0.8)
            self.resample_ctx = Some(AvResampleContext::new(
                self.target_sample_rate,
                sample_rate,
                16,
                8,
                0,
                0.8,
            ));
        }
        self.num_channels = num_channels;
        true
    }

    /// `Load(input, length)`.
    fn load(&mut self, input: &[i16], length: usize) -> usize {
        let length = length.min(self.buffer.len() - self.buffer_offset);
        match self.num_channels {
            1 => {
                self.buffer[self.buffer_offset..self.buffer_offset + length]
                    .copy_from_slice(&input[..length]);
            }
            2 => {
                for i in 0..length {
                    let a = input[2 * i] as i32;
                    let b = input[2 * i + 1] as i32;
                    self.buffer[self.buffer_offset + i] = ((a + b) / 2) as i16;
                }
            }
            _ => {
                for i in 0..length {
                    let mut sum = 0i32;
                    for c in 0..self.num_channels as usize {
                        sum += input[i * self.num_channels as usize + c] as i32;
                    }
                    self.buffer[self.buffer_offset + i] = (sum / self.num_channels) as i16;
                }
            }
        }
        self.buffer_offset += length;
        length
    }

    /// `Resample()`.
    fn resample<F: FnMut(&[i16])>(&mut self, sink: &mut F) {
        if let Some(ctx) = &mut self.resample_ctx {
            let mut consumed = 0i32;
            let mut length = ctx.av_resample(
                &mut self.resample_buffer,
                &self.buffer,
                &mut consumed,
                self.buffer_offset as i32,
                K_MAX_BUFFER_SIZE as i32,
                1,
            );
            if length > K_MAX_BUFFER_SIZE as i32 {
                length = K_MAX_BUFFER_SIZE as i32;
            }
            sink(&self.resample_buffer[..length as usize]);
            let remaining = self.buffer_offset as i64 - consumed as i64;
            if remaining > 0 {
                self.buffer.copy_within(consumed as usize..self.buffer_offset, 0);
            }
            self.buffer_offset = remaining.max(0) as usize;
        } else {
            sink(&self.buffer[..self.buffer_offset]);
            self.buffer_offset = 0;
        }
    }

    /// `ConsumeAligned(input, length)`.
    fn consume_aligned<F: FnMut(&[i16])>(&mut self, mut input: &[i16], mut length: usize, sink: &mut F) {
        length /= self.num_channels as usize;
        while length > 0 {
            let consumed = self.load(input, length);
            input = &input[consumed * self.num_channels as usize..];
            length -= consumed;
            if self.buffer.len() == self.buffer_offset {
                self.resample(sink);
                if self.buffer.len() == self.buffer_offset {
                    return;
                }
            }
        }
    }

    /// `Consume(input, length)`.
    fn consume<F: FnMut(&[i16])>(&mut self, mut input: &[i16], sink: &mut F) {
        // C would divide by zero (SIGFPE) when feed() is called before
        // start(); degrade to a no-op instead of panicking.
        if self.num_channels <= 0 {
            return;
        }
        if !self.leftover.is_empty() {
            while !input.is_empty() && self.leftover.len() < self.num_channels as usize {
                self.leftover.push(input[0]);
                input = &input[1..];
            }
            if self.leftover.len() < self.num_channels as usize {
                return;
            }
            let leftover = std::mem::take(&mut self.leftover);
            self.consume_aligned(&leftover, self.num_channels as usize, sink);
        }
        let remainder = input.len() % self.num_channels as usize;
        self.consume_aligned(&input[..input.len() - remainder], input.len() - remainder, sink);
        if remainder > 0 {
            self.leftover = input[input.len() - remainder..].to_vec();
        }
    }

    /// `Flush()`.
    fn flush<F: FnMut(&[i16])>(&mut self, sink: &mut F) {
        if self.buffer_offset != 0 {
            self.resample(sink);
        }
    }
}

// ---------------------------------------------------------------------------
// Fingerprinter (`fingerprinter.*`)
// ---------------------------------------------------------------------------

struct Fingerprinter {
    fingerprint_calculator: FingerprintCalculator,
    chroma: Chroma,
    chroma_filter: ChromaFilter,
    fft: FFTEngine,
    silence_remover: Option<SilenceRemover>,
    audio_processor: AudioProcessor,
}

impl Fingerprinter {
    fn new(config: AlgorithmConfig) -> Self {
        let mut fp = Self {
            fingerprint_calculator: FingerprintCalculator::new(config.classifiers()),
            // Upstream `Fingerprinter::Fingerprinter` has the interpolation
            // wiring commented out (`//m_chroma->set_interpolate(true);`), so
            // `Chroma::m_interpolate` stays false for EVERY algorithm, including
            // TEST3. TEST3 therefore differs from TEST2 only by frame_overlap 0.
            chroma: Chroma::new(config.frame_size(), DEFAULT_SAMPLE_RATE, false),
            chroma_filter: ChromaFilter::new(config.filter_coefficients()),
            fft: FFTEngine::new(config.frame_size(), config.frame_overlap()),
            silence_remover: if config.remove_silence() {
                Some(SilenceRemover::new())
            } else {
                None
            },
            audio_processor: AudioProcessor::new(DEFAULT_SAMPLE_RATE),
        };
        if let Some(sr) = &mut fp.silence_remover {
            sr.set_threshold(config.silence_threshold());
        }
        fp
    }

    /// `SetOption(name, value)`.
    fn set_option(&mut self, name: &str, value: i32) -> bool {
        if name == "silence_threshold" {
            if let Some(sr) = &mut self.silence_remover {
                sr.set_threshold(value);
                return true;
            }
        }
        false
    }

    /// `Start(sample_rate, num_channels)`.
    fn start(&mut self, sample_rate: i32, num_channels: i32) -> bool {
        if !self.audio_processor.reset(sample_rate, num_channels) {
            return false;
        }
        self.fft.reset();
        self.chroma.reset();
        self.chroma_filter.reset();
        // ChromaNormalizer::Reset() is a no-op.
        self.fingerprint_calculator.reset();
        true
    }

    /// `Consume(samples, length)`.
    fn consume(&mut self, samples: &[i16]) {
        let Self {
            audio_processor,
            silence_remover,
            fft,
            chroma,
            chroma_filter,
            fingerprint_calculator,
            ..
        } = self;
        audio_processor.consume(samples, &mut |chunk| {
            process_chunk(
                silence_remover, fft, chroma, chroma_filter, fingerprint_calculator, chunk,
            );
        });
    }

    /// `Finish()`.
    fn finish(&mut self) {
        let Self {
            audio_processor,
            silence_remover,
            fft,
            chroma,
            chroma_filter,
            fingerprint_calculator,
            ..
        } = self;
        audio_processor.flush(&mut |chunk| {
            process_chunk(
                silence_remover, fft, chroma, chroma_filter, fingerprint_calculator, chunk,
            );
        });
    }

    fn fingerprint(&self) -> &[u32] {
        self.fingerprint_calculator.fingerprint()
    }

    fn clear_fingerprint(&mut self) {
        self.fingerprint_calculator.clear_fingerprint();
    }
}

/// The fixed consumer chain: `[SilenceRemover] -> FFT -> Chroma ->
/// ChromaFilter -> ChromaNormalizer -> FingerprintCalculator`.
#[allow(clippy::too_many_arguments)]
fn process_chunk(
    silence_remover: &mut Option<SilenceRemover>,
    fft: &mut FFTEngine,
    chroma: &mut Chroma,
    chroma_filter: &mut ChromaFilter,
    fingerprint_calculator: &mut FingerprintCalculator,
    chunk: &[i16],
) {
    let start = match silence_remover {
        Some(sr) => sr.consume(chunk),
        None => 0,
    };
    let chunk = &chunk[start..];
    fft.consume(chunk, &mut |frame: &[f64]| {
        chroma.consume(frame, &mut |features: &mut [f64]| {
            chroma_filter.consume(features, &mut |filtered: &mut [f64]| {
                normalize_vector(filtered);
                fingerprint_calculator.consume(filtered);
            });
        });
    });
}

// ---------------------------------------------------------------------------
// FingerprintCompressor (`fingerprint_compressor.*`, `utils/pack_*_array.h`)
// ---------------------------------------------------------------------------

/// `kNormalBits`.
const K_NORMAL_BITS: i32 = 3;
/// `kMaxNormalValue`.
const K_MAX_NORMAL_VALUE: i32 = (1 << K_NORMAL_BITS) - 1;

/// `ProcessSubfingerprint(x)`.
fn process_subfingerprint(mut x: u32, normal_bits: &mut Vec<u8>, exceptional_bits: &mut Vec<u8>) {
    let mut bit = 1i32;
    let mut last_bit = 0i32;
    while x != 0 {
        if x & 1 != 0 {
            let value = bit - last_bit;
            if value >= K_MAX_NORMAL_VALUE {
                normal_bits.push(K_MAX_NORMAL_VALUE as u8);
                exceptional_bits.push((value - K_MAX_NORMAL_VALUE) as u8);
            } else {
                normal_bits.push(value as u8);
            }
            last_bit = bit;
        }
        x >>= 1;
        bit += 1;
    }
    normal_bits.push(0);
}

/// `GetPackedInt3ArraySize(size)`.
fn get_packed_int3_array_size(size: usize) -> usize {
    (size * 3 + 7) / 8
}

/// `GetPackedInt5ArraySize(size)`.
fn get_packed_int5_array_size(size: usize) -> usize {
    (size * 5 + 7) / 8
}

/// `PackInt3Array` - LSB-first 3-bit packing (byte-identical to the
/// generated `pack_int3_array.h`).
fn pack_int3_array(values: &[u8], out: &mut [u8], pos: usize) -> usize {
    let mut bitpos = 0usize;
    for &v in values {
        let v = (v & 0x07) as u32;
        let byte = pos + bitpos / 8;
        let shift = bitpos % 8;
        out[byte] |= ((v << shift) & 0xFF) as u8;
        if shift + 3 > 8 {
            out[byte + 1] |= (v >> (8 - shift)) as u8;
        }
        bitpos += 3;
    }
    pos + (bitpos + 7) / 8
}

/// `PackInt5Array` - LSB-first 5-bit packing (byte-identical to the
/// generated `pack_int5_array.h`).
fn pack_int5_array(values: &[u8], out: &mut [u8], pos: usize) -> usize {
    let mut bitpos = 0usize;
    for &v in values {
        let v = (v & 0x1F) as u32;
        let byte = pos + bitpos / 8;
        let shift = bitpos % 8;
        out[byte] |= ((v << shift) & 0xFF) as u8;
        if shift + 5 > 8 {
            out[byte + 1] |= (v >> (8 - shift)) as u8;
        }
        bitpos += 5;
    }
    pos + (bitpos + 7) / 8
}

/// `FingerprintCompressor::Compress(data, algorithm, output)`.
fn compress_fingerprint(data: &[u32], algorithm: i32) -> Vec<u8> {
    let size = data.len();
    let mut normal_bits: Vec<u8> = Vec::new();
    let mut exceptional_bits: Vec<u8> = Vec::new();

    if size > 0 {
        normal_bits.reserve(size * 8);
        exceptional_bits.reserve(size * 2);
        process_subfingerprint(data[0], &mut normal_bits, &mut exceptional_bits);
        for i in 1..size {
            process_subfingerprint(
                data[i] ^ data[i - 1],
                &mut normal_bits,
                &mut exceptional_bits,
            );
        }
    }

    let mut output = vec![
        0u8;
        4 + get_packed_int3_array_size(normal_bits.len())
            + get_packed_int5_array_size(exceptional_bits.len())
    ];
    output[0] = (algorithm & 255) as u8;
    output[1] = ((size >> 16) & 255) as u8;
    output[2] = ((size >> 8) & 255) as u8;
    output[3] = (size & 255) as u8;

    let mut ptr = 4;
    ptr = pack_int3_array(&normal_bits, &mut output, ptr);
    ptr = pack_int5_array(&exceptional_bits, &mut output, ptr);
    debug_assert_eq!(ptr, output.len());
    output
}

// ---------------------------------------------------------------------------
// base64 (`utils/base64.h`, URL-safe alphabet, no padding)
// ---------------------------------------------------------------------------

/// `kBase64Chars`.
const BASE64_CHARS: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_";

/// `GetBase64EncodedSize(size)`.
fn get_base64_encoded_size(size: usize) -> usize {
    (size * 4 + 2) / 3
}

/// `Base64Encode(first, last, dest)` (no terminator).
fn base64_encode(data: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(get_base64_encoded_size(data.len()));
    let mut i = 0usize;
    while i + 3 <= data.len() {
        let s0 = data[i] as u32;
        let s1 = data[i + 1] as u32;
        let s2 = data[i + 2] as u32;
        out.push(BASE64_CHARS[((s0 >> 2) & 63) as usize]);
        out.push(BASE64_CHARS[(((s0 << 4) | (s1 >> 4)) & 63) as usize]);
        out.push(BASE64_CHARS[(((s1 << 2) | (s2 >> 6)) & 63) as usize]);
        out.push(BASE64_CHARS[(s2 & 63) as usize]);
        i += 3;
    }
    match data.len() - i {
        2 => {
            let s0 = data[i] as u32;
            let s1 = data[i + 1] as u32;
            out.push(BASE64_CHARS[((s0 >> 2) & 63) as usize]);
            out.push(BASE64_CHARS[(((s0 << 4) | (s1 >> 4)) & 63) as usize]);
            out.push(BASE64_CHARS[((s1 << 2) & 63) as usize]);
        }
        1 => {
            let s0 = data[i] as u32;
            out.push(BASE64_CHARS[((s0 >> 2) & 63) as usize]);
            out.push(BASE64_CHARS[((s0 << 4) & 63) as usize]);
        }
        _ => {}
    }
    out
}

// ---------------------------------------------------------------------------
// Unit tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use rustmpeg_format_core::avio::MemoryIo;
    use rustmpeg_format_core::context::{AVFormatContext, OutputFormat};
    use rustmpeg_util::AVPacket;

    #[test]
    fn gray_code_and_quantizer() {
        assert_eq!([gray_code(0), gray_code(1), gray_code(2), gray_code(3)], [0, 1, 3, 2]);
        let q = Quantizer::new(2.10543, 2.45354, 2.69414);
        assert_eq!(q.quantize(0.0), 0);
        assert_eq!(q.quantize(2.10543), 1);
        assert_eq!(q.quantize(2.45354), 2);
        assert_eq!(q.quantize(2.69414), 3);
        assert_eq!(q.quantize(100.0), 3);
    }

    #[test]
    fn base64_url_safe_no_padding() {
        // C++ Base64Encode: (size * 4 + 2) / 3 chars, URL-safe alphabet.
        assert_eq!(base64_encode(b""), b"");
        assert_eq!(base64_encode(b"f"), b"Zg");
        assert_eq!(base64_encode(b"fo"), b"Zm8");
        assert_eq!(base64_encode(b"foo"), b"Zm9v");
        assert_eq!(base64_encode(b"foob"), b"Zm9vYg");
        assert_eq!(base64_encode(b"fooba"), b"Zm9vYmE");
        assert_eq!(base64_encode(b"foobar"), b"Zm9vYmFy");
        // URL-safe alphabet: 0xff 0xff 0xff -> "____", 0x00 0x00 0x00 -> "AAAA".
        assert_eq!(base64_encode(&[0xff, 0xff, 0xff]), b"____");
        assert_eq!(base64_encode(&[0x00, 0x00, 0x00]), b"AAAA");
    }

    #[test]
    fn simhash_known() {
        // SimHash of [0xAAAAAAAA, 0x55555555]: each bit has one 1 -> threshold 1,
        // v[i] == 1 is not > 1 -> all zero.
        assert_eq!(simhash(&[0xAAAA_AAAA, 0x5555_5555]), 0);
        // SimHash of [0xFFFFFFFF]: all bits set.
        assert_eq!(simhash(&[0xFFFF_FFFF]), 0xFFFF_FFFF);
        assert_eq!(simhash(&[]), 0);
    }

    #[test]
    fn compressor_known_vector() {
        // One all-zero subfingerprint: header [algo=1, size=1] + int3 pack of
        // the single 0 bit + empty int5 pack.
        let enc = encode_fingerprint(&[0], 1, false).unwrap();
        assert_eq!(enc, vec![0x01, 0x00, 0x00, 0x01, 0x00]);
        assert_eq!(encode_fingerprint(&[0], 1, true).unwrap(), b"AQAAAQA");
        // Empty fingerprint: header only.
        assert_eq!(encode_fingerprint(&[], 1, false).unwrap(), vec![0x01, 0x00, 0x00, 0x00]);
        assert_eq!(encode_fingerprint(&[], 1, true).unwrap(), b"AQAAAA");
        // 24-bit size overflow is rejected.
        assert!(encode_fingerprint(&[0u32; 0x100_0000], 1, false).is_none());
    }

    #[test]
    fn compressor_xor_delta() {
        // Two identical subfingerprints: second is 0 after XOR.
        let enc = encode_fingerprint(&[0x1, 0x1], 2, false).unwrap();
        // header [2,0,0,2]; first fp 0x1 -> bits {1} -> normal [1,0];
        // second fp 0 -> normal [0]; int3 pack of [1,0,0] = 2 bytes.
        assert_eq!(enc[..4], [0x02, 0x00, 0x00, 0x02]);
        assert_eq!(enc.len(), 4 + 2);
        // [1,0,0] 3-bit LSB-first: byte0 = 1 | 0<<3 | 0<<6 = 1, byte1 = 0.
        assert_eq!(enc[4..], [0x01, 0x00]);
    }

    #[test]
    fn muxer_defaults_and_options() {
        let m = ChromaprintMuxer::new();
        assert_eq!(m.name(), "chromaprint");
        assert_eq!(m.long_name(), "Chromaprint");
        assert_eq!(m.silence_threshold(), -1);
        assert_eq!(m.algorithm(), CHROMAPRINT_ALGORITHM_DEFAULT);
        assert_eq!(m.fp_format(), FingerprintFormat::Base64);
        assert_eq!(CHROMAPRINT_VERSION, "1.6.2");
    }

    fn make_ctx(sample_rate: i32, channels: i32) -> AVFormatContext {
        let mut ctx = AVFormatContext::new("chromaprint");
        let st = ctx.new_stream();
        st.codecpar.sample_rate = sample_rate;
        st.codecpar.ch_layout.nb_channels = channels;
        ctx
    }

    #[test]
    fn muxer_header_errors() {
        // No streams.
        let mut ctx = AVFormatContext::new("empty");
        let mut io = MemoryIo::new_writable();
        assert_eq!(
            ChromaprintMuxer::new().write_header(&mut ctx, &mut io),
            Err(AVERROR_EINVAL)
        );

        // > 2 channels.
        let mut ctx = make_ctx(11025, 3);
        let mut io = MemoryIo::new_writable();
        assert_eq!(
            ChromaprintMuxer::new().write_header(&mut ctx, &mut io),
            Err(AVERROR_EINVAL)
        );

        // sample rate < 1000.
        let mut ctx = make_ctx(999, 1);
        let mut io = MemoryIo::new_writable();
        assert_eq!(
            ChromaprintMuxer::new().write_header(&mut ctx, &mut io),
            Err(AVERROR_EINVAL)
        );

        // sample rate == 1000 passes the FFmpeg check but chromaprint_start
        // rejects it (AudioProcessor::Reset requires > 1000).
        let mut ctx = make_ctx(1000, 1);
        let mut io = MemoryIo::new_writable();
        assert_eq!(
            ChromaprintMuxer::new().write_header(&mut ctx, &mut io),
            Err(AVERROR_EXTERNAL)
        );

        // 0 channels: chromaprint_start rejects it.
        let mut ctx = make_ctx(11025, 0);
        let mut io = MemoryIo::new_writable();
        assert_eq!(
            ChromaprintMuxer::new().write_header(&mut ctx, &mut io),
            Err(AVERROR_EXTERNAL)
        );

        // silence_threshold on a non-TEST4 algorithm: chromaprint_set_option
        // returns 0 -> AVERROR_EXTERNAL.
        let mut ctx = make_ctx(11025, 1);
        let mut io = MemoryIo::new_writable();
        let mut mux = ChromaprintMuxer::new();
        mux.set_silence_threshold(50);
        assert_eq!(mux.write_header(&mut ctx, &mut io), Err(AVERROR_EXTERNAL));

        // silence_threshold on TEST4: OK.
        let mut ctx = make_ctx(11025, 1);
        let mut io = MemoryIo::new_writable();
        let mut mux = ChromaprintMuxer::new();
        mux.set_algorithm(CHROMAPRINT_ALGORITHM_TEST4);
        mux.set_silence_threshold(50);
        mux.write_header(&mut ctx, &mut io).unwrap();
        assert_eq!(ctx.format_name, "chromaprint");
        assert_eq!(ctx.format_long_name, "Chromaprint");
    }

    #[test]
    fn muxer_trailer_without_header() {
        let mut ctx = make_ctx(11025, 1);
        let mut io = MemoryIo::new_writable();
        let mut mux = ChromaprintMuxer::new();
        assert_eq!(
            mux.write_trailer(&mut ctx, &mut io),
            Err(AVERROR_EXTERNAL)
        );
    }

    #[test]
    fn engine_smoke_test() {
        // 3 s of a 440 Hz sine at 11025 Hz: enough to overcome the
        // (4 + 15) * 1365 + 2731 = 28666-sample pipeline delay.
        let mut ctx = ChromaprintContext::new(CHROMAPRINT_ALGORITHM_DEFAULT);
        assert!(ctx.start(11025, 1));
        let n = 11025 * 3;
        let samples: Vec<i16> = (0..n)
            .map(|i| {
                let t = i as f64 / 11025.0;
                (32767.0 * (2.0 * std::f64::consts::PI * 440.0 * t).sin()) as i16
            })
            .collect();
        assert!(ctx.feed(&samples));
        ctx.finish();
        let fp = ctx.raw_fingerprint();
        assert!(!fp.is_empty(), "fingerprint must not be empty");
        // The same samples fed in odd-sized chunks must give the same result
        // (AudioProcessor leftover handling).
        let mut ctx2 = ChromaprintContext::new(CHROMAPRINT_ALGORITHM_DEFAULT);
        assert!(ctx2.start(11025, 1));
        let mut off = 0usize;
        let mut step = 1usize;
        while off < samples.len() {
            let end = (off + step).min(samples.len());
            assert!(ctx2.feed(&samples[off..end]));
            off = end;
            step = (step * 7 + 3) % 4096 + 1;
        }
        ctx2.finish();
        assert_eq!(ctx2.raw_fingerprint(), fp);
        // Unknown algorithm falls back to TEST1 but keeps the algorithm id.
        let ctx3 = ChromaprintContext::new(12345);
        assert_eq!(ctx3.algorithm(), 12345);
        // SimHash of the fingerprint is stable.
        let _ = ctx.fingerprint_hash();
        let mut ctx4 = ChromaprintContext::new(CHROMAPRINT_ALGORITHM_DEFAULT);
        assert!(ctx4.start(11025, 1));
        ctx4.feed(&samples);
        ctx4.finish();
        let fp4 = ctx4.raw_fingerprint();
        ctx4.clear_fingerprint();
        assert!(ctx4.raw_fingerprint().is_empty());
        assert!(!fp4.is_empty());
    }

    #[test]
    fn engine_resample_roundtrip() {
        // 8000 Hz -> 11025 Hz upsampling path (internal avresample).
        let mut ctx = ChromaprintContext::new(CHROMAPRINT_ALGORITHM_DEFAULT);
        assert!(ctx.start(8000, 1));
        let n = 8000 * 3;
        let samples: Vec<i16> = (0..n)
            .map(|i| {
                let t = i as f64 / 8000.0;
                (32767.0 * (2.0 * std::f64::consts::PI * 440.0 * t).sin()) as i16
            })
            .collect();
        assert!(ctx.feed(&samples));
        ctx.finish();
        assert!(!ctx.raw_fingerprint().is_empty());
    }

    #[test]
    fn engine_stereo_downmix() {
        let mut mono = ChromaprintContext::new(CHROMAPRINT_ALGORITHM_DEFAULT);
        let mut stereo = ChromaprintContext::new(CHROMAPRINT_ALGORITHM_DEFAULT);
        assert!(mono.start(11025, 1));
        assert!(stereo.start(11025, 2));
        let n = 11025 * 3;
        let mut m = Vec::with_capacity(n);
        let mut s = Vec::with_capacity(2 * n);
        for i in 0..n {
            let t = i as f64 / 11025.0;
            let v = (32767.0 * (2.0 * std::f64::consts::PI * 440.0 * t).sin()) as i16;
            m.push(v);
            s.push(v);
            s.push(v);
        }
        mono.feed(&m);
        stereo.feed(&s);
        mono.finish();
        stereo.finish();
        assert_eq!(mono.raw_fingerprint(), stereo.raw_fingerprint());
    }

    #[test]
    fn engine_algorithm3_silence() {
        let mut ctx = ChromaprintContext::new(CHROMAPRINT_ALGORITHM_TEST4);
        assert!(ctx.set_option("silence_threshold", 100));
        assert!(!ctx.set_option("unknown_option", 1));
        assert!(ctx.start(11025, 1));
        let n = 11025 * 4;
        let samples: Vec<i16> = (0..n)
            .map(|i| {
                if i < 11025 {
                    0
                } else {
                    let t = (i - 11025) as f64 / 11025.0;
                    (32767.0 * (2.0 * std::f64::consts::PI * 440.0 * t).sin()) as i16
                }
            })
            .collect();
        assert!(ctx.feed(&samples));
        ctx.finish();
        assert!(!ctx.raw_fingerprint().is_empty());
    }

    #[test]
    fn engine_empty_fingerprint() {
        // 1 s is shorter than the 28666-sample delay: empty fingerprint.
        let mut ctx = ChromaprintContext::new(CHROMAPRINT_ALGORITHM_DEFAULT);
        assert!(ctx.start(11025, 1));
        let samples = vec![0i16; 11025];
        assert!(ctx.feed(&samples));
        ctx.finish();
        assert!(ctx.raw_fingerprint().is_empty());
        assert_eq!(encode_fingerprint(&[], 1, true).unwrap(), b"AQAAAA");
    }

    #[test]
    fn muxer_end_to_end_raw_and_base64() {
        // Feed a 3 s sine through the muxer in both raw and base64 modes and
        // check the outputs are self-consistent (the byte-exact oracle lives
        // in tests/oracle_raw_chromaprint.rs).
        let n = 11025 * 3;
        let mut pcm = Vec::with_capacity(n * 2);
        for i in 0..n {
            let t = i as f64 / 11025.0;
            let v = (32767.0 * (2.0 * std::f64::consts::PI * 440.0 * t).sin()) as i16;
            pcm.extend_from_slice(&v.to_ne_bytes());
        }

        let raw_out = {
            let mut ctx = make_ctx(11025, 1);
            let mut io = MemoryIo::new_writable();
            let mut mux = ChromaprintMuxer::new();
            mux.set_fp_format(FingerprintFormat::Raw);
            mux.write_header(&mut ctx, &mut io).unwrap();
            for chunk in pcm.chunks(4096) {
                let pkt = AVPacket::new(chunk);
                mux.write_packet(&mut ctx, &mut io, &pkt).unwrap();
            }
            mux.write_trailer(&mut ctx, &mut io).unwrap();
            io.into_bytes()
        };
        assert_eq!(raw_out.len() % 4, 0);
        assert!(!raw_out.is_empty());

        let b64_out = {
            let mut ctx = make_ctx(11025, 1);
            let mut io = MemoryIo::new_writable();
            let mut mux = ChromaprintMuxer::new();
            mux.set_fp_format(FingerprintFormat::Base64);
            mux.write_header(&mut ctx, &mut io).unwrap();
            for chunk in pcm.chunks(4096) {
                let pkt = AVPacket::new(chunk);
                mux.write_packet(&mut ctx, &mut io, &pkt).unwrap();
            }
            mux.write_trailer(&mut ctx, &mut io).unwrap();
            io.into_bytes()
        };
        let fp: Vec<u32> = raw_out
            .chunks_exact(4)
            .map(|c| u32::from_ne_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        let expected = encode_fingerprint(&fp, CHROMAPRINT_ALGORITHM_DEFAULT, true).unwrap();
        assert_eq!(b64_out, expected);
    }
}
