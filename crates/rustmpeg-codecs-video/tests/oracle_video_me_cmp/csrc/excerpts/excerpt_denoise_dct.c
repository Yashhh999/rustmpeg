/* Verbatim excerpt: libavcodec/mpegvideo_enc.c lines 3925-3933 (release/9.1).
 * denoise_dct. SHA256 of full source:
9970362ca780b4398b26d931d16ed3b3b6ca8ac972dd11abbce934a4e9b94762
 */
static inline void denoise_dct(MPVEncContext *const s, int16_t block[])
{
    if (!s->dct_error_sum)
        return;

    const int intra = s->c.mb_intra;
    s->dct_count[intra]++;
    s->mpvencdsp.denoise_dct(block, s->dct_error_sum[intra], s->dct_offset[intra]);
}
