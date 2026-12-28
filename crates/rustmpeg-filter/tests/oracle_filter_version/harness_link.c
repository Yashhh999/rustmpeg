/* Oracle harness for libavfilter/version.c (FFmpeg release/9.1, git 08fe207).
 * Links against the real static build at /home/vscode/ffmpeg9-inst.
 * Dumps a deterministic transcript of the four version symbols.
 */
#include <stdio.h>
#include <string.h>

#include <libavfilter/avfilter.h>

/* private symbol exported by libavfilter/version.c (not in a public header) */
extern const char av_filter_ffversion[];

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
    /* LICENSE_PREFIX trick: the returned pointer must be FFMPEG_LICENSE
     * itself, i.e. it must NOT start with "libavfilter license: ". */
    printf("license_has_prefix=%d\n", strncmp(lic, "libavfilter license: ", 21) == 0);
    printf("version_major=%u\n", avfilter_version() >> 16);
    printf("version_minor=%u\n", (avfilter_version() >> 8) & 0xff);
    printf("version_micro=%u\n", avfilter_version() & 0xff);
    return 0;
}
