use rustmpeg_format_core::id3v1::{self, FF_ID3V1_GENRE_STR, ID3V1_GENRE_MAX};
use rustmpeg_format_core::lcevc::{ff_lcvec_parse_config_record, LCEVCDecoderConfigurationRecord};
use rustmpeg_format_core::os_support::ff_gai_strerror;
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};

static CTR: AtomicUsize = AtomicUsize::new(0);

fn tmpdir() -> std::path::PathBuf {
    std::env::temp_dir().join("opencode").join("w337_fmtcore3")
}

fn gcc() -> String {
    // Prefer msys2 ucrt64 gcc as discovered.
    let p = r"C:\msys64\ucrt64\bin\gcc.exe";
    if std::path::Path::new(p).exists() {
        return p.to_string();
    }
    "gcc".to_string()
}

fn compile_and_run_c(src: &str) -> String {
    let dir = tmpdir();
    std::fs::create_dir_all(&dir).unwrap();
    let n = CTR.fetch_add(1, Ordering::Relaxed);
    let srcp = dir.join(format!("h{n}.c"));
    let exep = dir.join(format!("h{n}.exe"));
    std::fs::write(&srcp, src).unwrap();
    let out = Command::new(gcc())
        .arg("-O2")
        .arg("-Wall")
        .arg("-Wextra")
        .arg("-o")
        .arg(&exep)
        .arg(&srcp)
        .output()
        .expect("run gcc");
    assert!(
        out.status.success(),
        "gcc failed\nstdout:{}\nstderr:{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    let run = Command::new(&exep).output().expect("run harness");
    assert!(
        run.status.success(),
        "harness failed\nstdout:{}\nstderr:{}",
        String::from_utf8_lossy(&run.stdout),
        String::from_utf8_lossy(&run.stderr)
    );
    String::from_utf8_lossy(&run.stdout).replace("\r\n", "\n")
}

#[test]
fn id3v1_genre_table_matches_c() {
    // Verbatim table from libavformat/id3v1.c (FFmpeg release/9.1).
    let c = r#"
#include <stdio.h>
#include <string.h>
#define ID3v1_GENRE_MAX 191
static const char * const ff_id3v1_genre_str[ID3v1_GENRE_MAX + 1] = {
      [0] = "Blues",
      [1] = "Classic Rock",
      [2] = "Country",
      [3] = "Dance",
      [4] = "Disco",
      [5] = "Funk",
      [6] = "Grunge",
      [7] = "Hip-Hop",
      [8] = "Jazz",
      [9] = "Metal",
     [10] = "New Age",
     [11] = "Oldies",
     [12] = "Other",
     [13] = "Pop",
     [14] = "R&B",
     [15] = "Rap",
     [16] = "Reggae",
     [17] = "Rock",
     [18] = "Techno",
     [19] = "Industrial",
     [20] = "Alternative",
     [21] = "Ska",
     [22] = "Death Metal",
     [23] = "Pranks",
     [24] = "Soundtrack",
     [25] = "Euro-Techno",
     [26] = "Ambient",
     [27] = "Trip-Hop",
     [28] = "Vocal",
     [29] = "Jazz+Funk",
     [30] = "Fusion",
     [31] = "Trance",
     [32] = "Classical",
     [33] = "Instrumental",
     [34] = "Acid",
     [35] = "House",
     [36] = "Game",
     [37] = "Sound Clip",
     [38] = "Gospel",
     [39] = "Noise",
     [40] = "AlternRock",
     [41] = "Bass",
     [42] = "Soul",
     [43] = "Punk",
     [44] = "Space",
     [45] = "Meditative",
     [46] = "Instrumental Pop",
     [47] = "Instrumental Rock",
     [48] = "Ethnic",
     [49] = "Gothic",
     [50] = "Darkwave",
     [51] = "Techno-Industrial",
     [52] = "Electronic",
     [53] = "Pop-Folk",
     [54] = "Eurodance",
     [55] = "Dream",
     [56] = "Southern Rock",
     [57] = "Comedy",
     [58] = "Cult",
     [59] = "Gangsta",
     [60] = "Top 40",
     [61] = "Christian Rap",
     [62] = "Pop/Funk",
     [63] = "Jungle",
     [64] = "Native American",
     [65] = "Cabaret",
     [66] = "New Wave",
     [67] = "Psychedelic",
     [68] = "Rave",
     [69] = "Showtunes",
     [70] = "Trailer",
     [71] = "Lo-Fi",
     [72] = "Tribal",
     [73] = "Acid Punk",
     [74] = "Acid Jazz",
     [75] = "Polka",
     [76] = "Retro",
     [77] = "Musical",
     [78] = "Rock & Roll",
     [79] = "Hard Rock",
     [80] = "Folk",
     [81] = "Folk-Rock",
     [82] = "National Folk",
     [83] = "Swing",
     [84] = "Fast Fusion",
     [85] = "Bebop",
     [86] = "Latin",
     [87] = "Revival",
     [88] = "Celtic",
     [89] = "Bluegrass",
     [90] = "Avantgarde",
     [91] = "Gothic Rock",
     [92] = "Progressive Rock",
     [93] = "Psychedelic Rock",
     [94] = "Symphonic Rock",
     [95] = "Slow Rock",
     [96] = "Big Band",
     [97] = "Chorus",
     [98] = "Easy Listening",
     [99] = "Acoustic",
    [100] = "Humour",
    [101] = "Speech",
    [102] = "Chanson",
    [103] = "Opera",
    [104] = "Chamber Music",
    [105] = "Sonata",
    [106] = "Symphony",
    [107] = "Booty Bass",
    [108] = "Primus",
    [109] = "Porn Groove",
    [110] = "Satire",
    [111] = "Slow Jam",
    [112] = "Club",
    [113] = "Tango",
    [114] = "Samba",
    [115] = "Folklore",
    [116] = "Ballad",
    [117] = "Power Ballad",
    [118] = "Rhythmic Soul",
    [119] = "Freestyle",
    [120] = "Duet",
    [121] = "Punk Rock",
    [122] = "Drum Solo",
    [123] = "A Cappella",
    [124] = "Euro-House",
    [125] = "Dance Hall",
    [126] = "Goa",
    [127] = "Drum & Bass",
    [128] = "Club-House",
    [129] = "Hardcore Techno",
    [130] = "Terror",
    [131] = "Indie",
    [132] = "BritPop",
    [133] = "Negerpunk",
    [134] = "Polsk Punk",
    [135] = "Beat",
    [136] = "Christian Gangsta Rap",
    [137] = "Heavy Metal",
    [138] = "Black Metal",
    [139] = "Crossover",
    [140] = "Contemporary Christian",
    [141] = "Christian Rock",
    [142] = "Merengue",
    [143] = "Salsa",
    [144] = "Thrash Metal",
    [145] = "Anime",
    [146] = "Jpop",
    [147] = "Synthpop",
    [148] = "Abstract",
    [149] = "Art Rock",
    [150] = "Baroque",
    [151] = "Bhangra",
    [152] = "Big Beat",
    [153] = "Breakbeat",
    [154] = "Chillout",
    [155] = "Downtempo",
    [156] = "Dub",
    [157] = "EBM",
    [158] = "Eclectic",
    [159] = "Electro",
    [160] = "Electroclash",
    [161] = "Emo",
    [162] = "Experimental",
    [163] = "Garage",
    [164] = "Global",
    [165] = "IDM",
    [166] = "Illbient",
    [167] = "Industro-Goth",
    [168] = "Jam Band",
    [169] = "Krautrock",
    [170] = "Leftfield",
    [171] = "Lounge",
    [172] = "Math Rock",
    [173] = "New Romantic",
    [174] = "Nu-Breakz",
    [175] = "Post-Punk",
    [176] = "Post-Rock",
    [177] = "Psytrance",
    [178] = "Shoegaze",
    [179] = "Space Rock",
    [180] = "Trop Rock",
    [181] = "World Music",
    [182] = "Neoclassical",
    [183] = "Audiobook",
    [184] = "Audio Theatre",
    [185] = "Neue Deutsche Welle",
    [186] = "Podcast",
    [187] = "Indie Rock",
    [188] = "G-Funk",
    [189] = "Dubstep",
    [190] = "Garage Rock",
    [191] = "Psybient"
};
int main(void){
    for(int i=0;i<=ID3v1_GENRE_MAX;i++) printf("%d\t%s\n", i, ff_id3v1_genre_str[i]);
    return 0;
}
"#;
    let expected = compile_and_run_c(c);
    let mut actual = String::new();
    for i in 0..=ID3V1_GENRE_MAX {
        actual.push_str(&format!("{}\t{}\n", i, FF_ID3V1_GENRE_STR[i]));
    }
    assert_eq!(actual, expected);
}

#[test]
fn id3v1_parse_tag_matches_c() {
    // Verbatim logic from libavformat/id3v1.c (get_string + parse_tag) in a
    // standalone harness. Outputs key=value lines for deterministic comparison.
    let c = r##"
#include <stdio.h>
#include <stdint.h>
#include <string.h>
#define ID3v1_TAG_SIZE 128
#define ID3v1_GENRE_MAX 191
static const char * const ff_id3v1_genre_str[ID3v1_GENRE_MAX + 1] = {
      [0] = "Blues",[1] = "Classic Rock",[2] = "Country",[3] = "Dance",[4] = "Disco",
      [5] = "Funk",[6] = "Grunge",[7] = "Hip-Hop",[8] = "Jazz",[9] = "Metal",
     [10] = "New Age",[11] = "Oldies",[12] = "Other",[13] = "Pop",[14] = "R&B",
     [15] = "Rap",[16] = "Reggae",[17] = "Rock",[18] = "Techno",[19] = "Industrial",
     [20] = "Alternative",[21] = "Ska",[22] = "Death Metal",[23] = "Pranks",[24] = "Soundtrack",
     [25] = "Euro-Techno",[26] = "Ambient",[27] = "Trip-Hop",[28] = "Vocal",[29] = "Jazz+Funk",
     [30] = "Fusion",[31] = "Trance",[32] = "Classical",[33] = "Instrumental",[34] = "Acid",
     [35] = "House",[36] = "Game",[37] = "Sound Clip",[38] = "Gospel",[39] = "Noise",
     [40] = "AlternRock",[41] = "Bass",[42] = "Soul",[43] = "Punk",[44] = "Space",
     [45] = "Meditative",[46] = "Instrumental Pop",[47] = "Instrumental Rock",[48] = "Ethnic",[49] = "Gothic",
     [50] = "Darkwave",[51] = "Techno-Industrial",[52] = "Electronic",[53] = "Pop-Folk",[54] = "Eurodance",
     [55] = "Dream",[56] = "Southern Rock",[57] = "Comedy",[58] = "Cult",[59] = "Gangsta",
     [60] = "Top 40",[61] = "Christian Rap",[62] = "Pop/Funk",[63] = "Jungle",[64] = "Native American",
     [65] = "Cabaret",[66] = "New Wave",[67] = "Psychedelic",[68] = "Rave",[69] = "Showtunes",
     [70] = "Trailer",[71] = "Lo-Fi",[72] = "Tribal",[73] = "Acid Punk",[74] = "Acid Jazz",
     [75] = "Polka",[76] = "Retro",[77] = "Musical",[78] = "Rock & Roll",[79] = "Hard Rock",
     [80] = "Folk",[81] = "Folk-Rock",[82] = "National Folk",[83] = "Swing",[84] = "Fast Fusion",
     [85] = "Bebop",[86] = "Latin",[87] = "Revival",[88] = "Celtic",[89] = "Bluegrass",
     [90] = "Avantgarde",[91] = "Gothic Rock",[92] = "Progressive Rock",[93] = "Psychedelic Rock",[94] = "Symphonic Rock",
     [95] = "Slow Rock",[96] = "Big Band",[97] = "Chorus",[98] = "Easy Listening",[99] = "Acoustic",
    [100] = "Humour",[101] = "Speech",[102] = "Chanson",[103] = "Opera",[104] = "Chamber Music",
    [105] = "Sonata",[106] = "Symphony",[107] = "Booty Bass",[108] = "Primus",[109] = "Porn Groove",
    [110] = "Satire",[111] = "Slow Jam",[112] = "Club",[113] = "Tango",[114] = "Samba",
    [115] = "Folklore",[116] = "Ballad",[117] = "Power Ballad",[118] = "Rhythmic Soul",[119] = "Freestyle",
    [120] = "Duet",[121] = "Punk Rock",[122] = "Drum Solo",[123] = "A Cappella",[124] = "Euro-House",
    [125] = "Dance Hall",[126] = "Goa",[127] = "Drum & Bass",[128] = "Club-House",[129] = "Hardcore Techno",
    [130] = "Terror",[131] = "Indie",[132] = "BritPop",[133] = "Negerpunk",[134] = "Polsk Punk",
    [135] = "Beat",[136] = "Christian Gangsta Rap",[137] = "Heavy Metal",[138] = "Black Metal",[139] = "Crossover",
    [140] = "Contemporary Christian",[141] = "Christian Rock",[142] = "Merengue",[143] = "Salsa",[144] = "Thrash Metal",
    [145] = "Anime",[146] = "Jpop",[147] = "Synthpop",[148] = "Abstract",[149] = "Art Rock",
    [150] = "Baroque",[151] = "Bhangra",[152] = "Big Beat",[153] = "Breakbeat",[154] = "Chillout",
    [155] = "Downtempo",[156] = "Dub",[157] = "EBM",[158] = "Eclectic",[159] = "Electro",
    [160] = "Electroclash",[161] = "Emo",[162] = "Experimental",[163] = "Garage",[164] = "Global",
    [165] = "IDM",[166] = "Illbient",[167] = "Industro-Goth",[168] = "Jam Band",[169] = "Krautrock",
    [170] = "Leftfield",[171] = "Lounge",[172] = "Math Rock",[173] = "New Romantic",[174] = "Nu-Breakz",
    [175] = "Post-Punk",[176] = "Post-Rock",[177] = "Psytrance",[178] = "Shoegaze",[179] = "Space Rock",
    [180] = "Trop Rock",[181] = "World Music",[182] = "Neoclassical",[183] = "Audiobook",[184] = "Audio Theatre",
    [185] = "Neue Deutsche Welle",[186] = "Podcast",[187] = "Indie Rock",[188] = "G-Funk",[189] = "Dubstep",
    [190] = "Garage Rock",[191] = "Psybient"
};
static void get_string(char *out, const uint8_t *buf, int buf_size)
{
    int i, c;
    char *q, str[512], *first_free_space = NULL;
    q = str;
    for(i = 0; i < buf_size; i++) {
        c = buf[i];
        if (c == '\0')
            break;
        if ((q - str) >= (int)sizeof(str) - 1)
            break;
        if (c == ' ') {
            if (!first_free_space)
                first_free_space = q;
        } else {
            first_free_space = NULL;
        }
        *q++ = c;
    }
    *q = '\0';
    if (first_free_space)
        *first_free_space = '\0';
    strcpy(out, str);
}
static void dump(const uint8_t *buf){
    char tmp[512];
    if (!(buf[0]=='T'&&buf[1]=='A'&&buf[2]=='G')) { printf("NOTAG\n"); return; }
    printf("TAG\n");
    get_string(tmp, buf+3,30);  printf("title=%s\n", tmp);
    get_string(tmp, buf+33,30); printf("artist=%s\n", tmp);
    get_string(tmp, buf+63,30); printf("album=%s\n", tmp);
    get_string(tmp, buf+93,4);  printf("date=%s\n", tmp);
    get_string(tmp, buf+97,30); printf("comment=%s\n", tmp);
    if (buf[125] == 0 && buf[126] != 0) printf("track=%u\n", (unsigned)buf[126]); else printf("track=\n");
    int genre = buf[127];
    if (genre <= ID3v1_GENRE_MAX) printf("genre=%s\n", ff_id3v1_genre_str[genre]); else printf("genre=\n");
}
static void emit(const uint8_t *buf){ dump(buf); printf("--\n"); }
int main(void){
    uint8_t b[128];
    memset(b, ' ', sizeof(b));
    memcpy(b, "TAG", 3);
    memcpy(b+3, "My Title", 8);
    memcpy(b+33, "Artist Name", 11);
    memcpy(b+63, "Album", 5);
    memcpy(b+93, "1999", 4);
    memcpy(b+97, "Comment here", 12);
    b[125]=0; b[126]=7; b[127]=17; /* Rock */
    emit(b);

    memset(b, 0, sizeof(b));
    memcpy(b, "TAG", 3);
    memcpy(b+3, "Spaces   ", 9);
    memcpy(b+33, "A B  C   ", 9);
    memcpy(b+97, "NoTrackHere                   ", 30);
    b[125]='x'; b[126]=5; b[127]=255; /* unknown genre */
    emit(b);

    memset(b, 0, sizeof(b));
    memcpy(b, "TAG", 3);
    /* empty strings, genre 0 */
    b[127]=0;
    emit(b);

    memset(b, 0, sizeof(b));
    memcpy(b, "NOPE", 4);
    emit(b);
    return 0;
}
"##;
    let expected = compile_and_run_c(c);

    let mut actual = String::new();
    let mut emit = |buf: &[u8; 128]| {
        if let Some(tag) = id3v1::parse_id3v1_tag(buf) {
            actual.push_str("TAG\n");
            actual.push_str(&format!("title={}\n", tag.title.unwrap_or_default()));
            actual.push_str(&format!("artist={}\n", tag.artist.unwrap_or_default()));
            actual.push_str(&format!("album={}\n", tag.album.unwrap_or_default()));
            actual.push_str(&format!("date={}\n", tag.date.unwrap_or_default()));
            actual.push_str(&format!("comment={}\n", tag.comment.unwrap_or_default()));
            match tag.track { Some(t) => actual.push_str(&format!("track={t}\n")), None => actual.push_str("track=\n") }
            match tag.genre { Some(g) => actual.push_str(&format!("genre={g}\n")), None => actual.push_str("genre=\n") }
        } else {
            actual.push_str("NOTAG\n");
        }
        actual.push_str("--\n");
    };

    let mut b = [b' '; 128];
    b[0..3].copy_from_slice(b"TAG");
    b[3..11].copy_from_slice(b"My Title");
    b[33..44].copy_from_slice(b"Artist Name");
    b[63..68].copy_from_slice(b"Album");
    b[93..97].copy_from_slice(b"1999");
    b[97..109].copy_from_slice(b"Comment here");
    b[125]=0; b[126]=7; b[127]=17;
    emit(&b);

    let mut b = [0u8; 128];
    b[0..3].copy_from_slice(b"TAG");
    b[3..12].copy_from_slice(b"Spaces   ");
    b[33..42].copy_from_slice(b"A B  C   ");
    b[97..127].copy_from_slice(b"NoTrackHere                   ");
    b[125]=b'x'; b[126]=5; b[127]=255;
    emit(&b);

    let mut b = [0u8; 128];
    b[0..3].copy_from_slice(b"TAG");
    b[127]=0;
    emit(&b);

    let mut b = [0u8; 128];
    b[0..4].copy_from_slice(b"NOPE");
    emit(&b);

    assert_eq!(actual, expected);
}

#[test]
fn os_support_gai_strerror_matches_c() {
    // Verbatim ff_gai_strerror() from libavformat/os_support.c.
    let c = r##"
#include <stdio.h>
#include <string.h>
#ifdef _WIN32
#include <winsock2.h>
#include <ws2tcpip.h>
#else
#include <netdb.h>
#include <sys/socket.h>
#endif
/* verbatim from libavformat/os_support.c */
static const char *ff_gai_strerror(int ecode)
{
    switch (ecode) {
    case EAI_AGAIN:
        return "Temporary failure in name resolution";
    case EAI_BADFLAGS:
        return "Invalid flags for ai_flags";
    case EAI_FAIL:
        return "A non-recoverable error occurred";
    case EAI_FAMILY:
        return "The address family was not recognized or the address "
               "length was invalid for the specified family";
    case EAI_MEMORY:
        return "Memory allocation failure";
#if EAI_NODATA != EAI_NONAME
    case EAI_NODATA:
        return "No address associated with hostname";
#endif /* EAI_NODATA != EAI_NONAME */
    case EAI_NONAME:
        return "The name does not resolve for the supplied parameters";
    case EAI_SERVICE:
        return "servname not supported for ai_socktype";
    case EAI_SOCKTYPE:
        return "ai_socktype not supported";
    }
    return "Unknown error";
}
static void p(int code){ printf("%d\t%s\n", code, ff_gai_strerror(code)); }
int main(void){
    p(EAI_AGAIN);
    p(EAI_BADFLAGS);
    p(EAI_FAIL);
    p(EAI_FAMILY);
    p(EAI_MEMORY);
#if EAI_NODATA != EAI_NONAME
    p(EAI_NODATA);
#endif
    p(EAI_NONAME);
    p(EAI_SERVICE);
    p(EAI_SOCKTYPE);
    p(0);
    p(99999);
    p(-12345);
    return 0;
}
"##;
    let expected = compile_and_run_c(c);

    // Reconstruct by parsing the codes the C harness emitted.
    let mut actual = String::new();
    for line in expected.lines() {
        if line.is_empty() { continue; }
        let mut it = line.splitn(2, '\t');
        let code: i32 = it.next().unwrap().parse().unwrap();
        let _cstr = it.next().unwrap();
        actual.push_str(&format!("{}\t{}\n", code, ff_gai_strerror(code)));
    }
    assert_eq!(actual, expected);
}

#[test]
fn lcevc_parse_config_record_v1_matches_c() {
    // Verbatim logic for the buf[0]==1 branch of ff_lcvec_parse_config_record()
    // from libavformat/lcevc.c.
    let c = r##"
#include <stdio.h>
#include <stdint.h>
#include <string.h>

typedef struct LCEVCDecoderConfigurationRecord {
    uint8_t  profile_idc;
    uint8_t  level_idc;
    uint8_t  sublevel_idc;
    uint8_t  chroma_format_idc;
    uint8_t  bit_depth_luma_minus8;
    uint8_t  bit_depth_chroma_minus8;
    uint32_t pic_width_in_luma_samples;
    uint32_t pic_height_in_luma_samples;
    uint8_t  processed_planes_type_flag;
    uint8_t  picture_type_bit_flag;
    uint8_t  field_type_bit_flag;
} LCEVCDecoderConfigurationRecord;

static uint32_t get_bits(const uint8_t *buf, int *bitpos, int n){
    uint32_t v = 0;
    for(int i=0;i<n;i++){
        int p = *bitpos; (*bitpos)++;
        int byte = p>>3; int bit = 7 - (p & 7);
        v = (v<<1) | ((buf[byte]>>bit)&1);
    }
    return v;
}
static void skip_bits(int *bitpos, int n){ *bitpos += n; }

static int parse(const uint8_t *buf, int size, LCEVCDecoderConfigurationRecord *lvcc){
    if (size <= 0) return -1094995529; /* AVERROR_INVALIDDATA */
    if (buf[0] == 1) {
        if (size < 13) return -1094995529;
        int bitpos = 0;
        skip_bits(&bitpos, 8);
        memset(lvcc, 0, sizeof(*lvcc));
        lvcc->profile_idc = (uint8_t)get_bits(buf,&bitpos,8);
        lvcc->level_idc = (uint8_t)get_bits(buf,&bitpos,8);
        lvcc->chroma_format_idc = (uint8_t)get_bits(buf,&bitpos,2);
        lvcc->bit_depth_luma_minus8 = (uint8_t)get_bits(buf,&bitpos,3);
        lvcc->bit_depth_chroma_minus8 = (uint8_t)get_bits(buf,&bitpos,3);
        skip_bits(&bitpos,8);
        lvcc->pic_width_in_luma_samples = get_bits(buf,&bitpos,32);
        lvcc->pic_height_in_luma_samples = get_bits(buf,&bitpos,32);
        return 0;
    }
    return -1163346256; /* AVERROR_PATCHWELCOME */
}

static void emit(const uint8_t *buf, int size){
    LCEVCDecoderConfigurationRecord lvcc; memset(&lvcc,0,sizeof(lvcc));
    int r = parse(buf,size,&lvcc);
    printf("r=%d p=%u l=%u s=%u c=%u bd_l=%u bd_c=%u w=%u h=%u\n", r,
        (unsigned)lvcc.profile_idc,(unsigned)lvcc.level_idc,(unsigned)lvcc.sublevel_idc,
        (unsigned)lvcc.chroma_format_idc,(unsigned)lvcc.bit_depth_luma_minus8,(unsigned)lvcc.bit_depth_chroma_minus8,
        (unsigned)lvcc.pic_width_in_luma_samples,(unsigned)lvcc.pic_height_in_luma_samples);
}

int main(void){
    /* version 1, profile 2, level 3, chroma 1, bd_l 2, bd_c 4, reserved 0xAA, w=1920,h=1080 */
    uint8_t b[13] = {1, 2, 3, 0x00, 0x00, 0x00, 0x00, 0x00, 0,0,0,0,0};
    /* pack bits after version(8): profile(8)=2, level(8)=3, chroma(2)=1, bd_l(3)=2, bd_c(3)=4, skip(8)=0xAA, w(32)=1920, h(32)=1080 */
    int bp=0; memset(b,0,sizeof(b));
    /* version */
    b[0]=1; bp=8;
    /* manual pack */
    /* profile 2 */
    b[1]=2; /* bits 8..15 */
    /* level 3 */
    b[2]=3; /* bits 16..23 */
    /* chroma 1 (2 bits) bd_l 2 (3 bits) bd_c 4 (3 bits) => 01 010 100 = 0x54 */
    b[3]=0x54;
    /* reserved 8 bits */
    b[4]=0xAA;
    /* width 1920 = 0x00000780 */
    b[5]=0x00; b[6]=0x00; b[7]=0x07; b[8]=0x80;
    /* height 1080 = 0x00000438 */
    b[9]=0x00; b[10]=0x00; b[11]=0x04; b[12]=0x38;
    emit(b, 13);

    /* another case */
    memset(b,0,sizeof(b));
    b[0]=1; b[1]=0xFF; b[2]=0x10; b[3]=0xFF; b[4]=0x5A; b[5]=0x80; b[6]=0x00; b[7]=0x00; b[8]=0x01; b[9]=0x00; b[10]=0x00; b[11]=0x00; b[12]=0x02;
    emit(b, 13);

    /* too small */
    uint8_t s[5] = {1,2,3,4,5};
    emit(s, 5);

    /* non-v1 => patchwelcome */
    uint8_t n[4] = {0,0,0,1};
    emit(n, 4);

    /* empty */
    emit(b, 0);
    return 0;
}
"##;
    let expected = compile_and_run_c(c);

    let mut actual = String::new();
    let emit = |buf: &[u8], actual: &mut String| {
        let mut lvcc = LCEVCDecoderConfigurationRecord::default();
        let r = ff_lcvec_parse_config_record(&mut lvcc, buf);
        actual.push_str(&format!(
            "r={r} p={} l={} s={} c={} bd_l={} bd_c={} w={} h={}\n",
            lvcc.profile_idc,
            lvcc.level_idc,
            lvcc.sublevel_idc,
            lvcc.chroma_format_idc,
            lvcc.bit_depth_luma_minus8,
            lvcc.bit_depth_chroma_minus8,
            lvcc.pic_width_in_luma_samples,
            lvcc.pic_height_in_luma_samples
        ));
    };

    let mut b = [0u8; 13];
    b[0] = 1; b[1] = 2; b[2] = 3; b[3] = 0x54; b[4] = 0xAA;
    b[5]=0x00; b[6]=0x00; b[7]=0x07; b[8]=0x80;
    b[9]=0x00; b[10]=0x00; b[11]=0x04; b[12]=0x38;
    emit(&b, &mut actual);

    let mut b = [0u8; 13];
    b[0]=1; b[1]=0xFF; b[2]=0x10; b[3]=0xFF; b[4]=0x5A; b[5]=0x80; b[6]=0x00; b[7]=0x00; b[8]=0x01; b[9]=0x00; b[10]=0x00; b[11]=0x00; b[12]=0x02;
    emit(&b, &mut actual);

    let s = [1u8,2,3,4,5];
    emit(&s, &mut actual);

    let n = [0u8,0,0,1];
    emit(&n, &mut actual);

    let empty: [u8; 0] = [];
    emit(&empty, &mut actual);

    assert_eq!(actual, expected);
}
