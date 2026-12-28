/* Oracle harness for libavfilter/version.c (FFmpeg release/9.1, git 08fe207).
 * #includes the VERBATIM upstream version.c (same sha256 as the GitHub
 * release/9.1 fetch and the configured /home/vscode/ffmpeg9 tree) together
 * with the real generated headers (config.h, libavutil/ffversion.h,
 * libavfilter/version.h + version_major.h).  No library is linked: the four
 * symbols are defined right here.  Dumps the same deterministic transcript
 * as harness_link.c.
 */
#include <stdio.h>
#include <string.h>

#include "version_verbatim.c"

static void dump_hex(const char *label, const char *s)
{
    size_t i, n = strlen(s);
    printf("%s_hex=", label);
    for (i = 0; i < n; i++)
        printf("%02x", (unsigned char)s[i]);
    printf("\n");
}

int main(void)
{
    const char *ffv   = av_filter_ffversion;
    const char *conf  = avfilter_configuration();
    const char *lic   = avfilter_license();

    printf("LIBAVFILTER_VERSION_ORACLE 9.1\n");
    printf("av_filter_ffversion=%s\n", ffv);
    printf("avfilter_version=%u\n", avfilter_version());
    printf("avfilter_configuration=%s\n", conf);
    printf("avfilter_license=%s\n", lic);
    printf("ffversion_len=%zu\n", strlen(ffv));
    printf("configuration_len=%zu\n", strlen(conf));
    printf("license_len=%zu\n", strlen(lic));
    dump_hex("ffversion", ffv);
    dump_hex("configuration", conf);
    dump_hex("license", lic);
    printf("license_has_prefix=%d\n", strncmp(lic, "libavfilter license: ", 21) == 0);
    printf("version_major=%u\n", avfilter_version() >> 16);
    printf("version_minor=%u\n", (avfilter_version() >> 8) & 0xff);
    printf("version_micro=%u\n", avfilter_version() & 0xff);
    return 0;
}
