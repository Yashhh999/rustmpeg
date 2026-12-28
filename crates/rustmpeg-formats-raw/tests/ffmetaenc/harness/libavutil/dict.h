/* Minimal stub of libavutil/dict.h for the ffmetaenc.c oracle harness.
 * AVDictionary is the real dict.c layout (elems array + count); entries are
 * built directly by the harness in insertion order, which is exactly what
 * av_dict_set() produces for distinct keys. */
#ifndef AVUTIL_DICT_H_STUB
#define AVUTIL_DICT_H_STUB

typedef struct AVDictionaryEntry {
    char *key;
    char *value;
} AVDictionaryEntry;

typedef struct AVDictionary {
    AVDictionaryEntry *elems;
    int count;
} AVDictionary;

const AVDictionaryEntry *av_dict_iterate(const AVDictionary *m,
                                         const AVDictionaryEntry *prev);

#endif
