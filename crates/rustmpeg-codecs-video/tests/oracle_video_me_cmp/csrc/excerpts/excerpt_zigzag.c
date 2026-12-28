/* Verbatim excerpt: libavcodec/mathtables.c lines 137-146 (release/9.1).
 * ff_zigzag_direct. SHA256 of full source:
bcf0b4ef2eabd71959a46e44c86c2b45b65da055dc7b79bcb9e55355f7e397ea
 */
const uint8_t ff_zigzag_direct[64] = {
    0,   1,  8, 16,  9,  2,  3, 10,
    17, 24, 32, 25, 18, 11,  4,  5,
    12, 19, 26, 33, 40, 48, 41, 34,
    27, 20, 13,  6,  7, 14, 21, 28,
    35, 42, 49, 56, 57, 50, 43, 36,
    29, 22, 15, 23, 30, 37, 44, 51,
    58, 59, 52, 45, 38, 31, 39, 46,
    53, 60, 61, 54, 47, 55, 62, 63
};
