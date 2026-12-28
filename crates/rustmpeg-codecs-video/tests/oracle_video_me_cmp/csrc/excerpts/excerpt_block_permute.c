/* Verbatim excerpt: libavcodec/mpegvideo_enc.c lines 4594-4617 (release/9.1).
 * ff_block_permute. SHA256 of full source:
9970362ca780b4398b26d931d16ed3b3b6ca8ac972dd11abbce934a4e9b94762
 */
void ff_block_permute(int16_t *block, const uint8_t *permutation,
                      const uint8_t *scantable, int last)
{
    int i;
    int16_t temp[64];

    if (last <= 0)
        return;
    //FIXME it is ok but not clean and might fail for some permutations
    // if (permutation[1] == 1)
    // return;

    for (i = 0; i <= last; i++) {
        const int j = scantable[i];
        temp[j] = block[j];
        block[j] = 0;
    }

    for (i = 0; i <= last; i++) {
        const int j = scantable[i];
        const int perm_j = permutation[j];
        block[perm_j] = temp[j];
    }
}
