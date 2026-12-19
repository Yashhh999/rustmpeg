# AES triplet oracle fixtures

Both files are 30265 bytes so every partition, index-table and essence offset
stays valid when essence KLVs are replaced by encrypted triplets.

- `aes_base.mxf` - 2 frames of `testsrc2=320x240@25` MPEG-2 in an OP1a MXF:
  `ffmpeg -f lavfi -i testsrc2=size=320x240:rate=25 -frames:v 2 -c:v mpeg2video
  -q:v 2 -fflags +bitexact -flags +bitexact -f mxf aes_base.mxf`
- `aes_encrypted.mxf` - the same file with both essence element KLVs replaced
  by SMPTE 429-6 encrypted-triplet KLVs of exactly the original total length
  (the leftover bytes become a KLV fill item).

Triplet construction for each essence KLV of length `L`:

- key `rustmpeg-mxf-key` (`727573746d7065672d6d78662d6b6579`), AES-128-CBC,
  16-byte IV `00 01 .. 0f`, check value `"CHUK" * 4`.
- value fields: crypto-context KLV (skipped by the demuxer), plaintext offset
  (`P`), source essence KLV key (16 bytes), source size (`C`), enc-code KLV =
  IV + encrypted check block + ciphertext.
- `C` is chosen (multiple of 16) so the triplet plus fill fits in `L`;
  `P = C % 16`. The check block is CBC-encrypted first; its ciphertext is the
  IV of the essence CBC chain. The plaintext is the first `C` bytes of the
  original essence element value: `P` plaintext bytes followed by
  `C - P` CBC-encrypted bytes. `orig_size = C`, so the demuxer returns the
  plaintext prefix of the original packet.

Oracle (ffprobe 9.1, `-fflags +noparse+nofillin -show_packets -show_data_hash md5`):

| invocation | packet MD5s |
|---|---|
| `-cryptokey 727573746d7065672d6d78662d6b6579` | `94ff9bc80e8cf994371efde1dfba9c4f`, `dd6abb4b3d347b57ed19e1cbc0ad835d` |
| no key | `58ed215e8b31c51370a19c8ebc5fde66`, `7a6cd726105b7cd5cab3f6f78dc5c0cd` |

Without a key the demuxer returns the ciphertext (upstream behavior); the
"probably incorrect decryption key" message is only a log line when the check
block does not match.
