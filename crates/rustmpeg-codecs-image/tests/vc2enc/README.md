# vc2enc oracle fixtures

Oracle: system `ffmpeg` 9.1 (Gyan build, `ffmpeg version 9.1-full_build-www.gyan.dev`).
All `.ref` files are raw packets produced with `-f rawvideo` (no container), one
or more frames, with `-cpuflags` irrelevant (the encoder is pure scalar C).

Commands used to generate each `.ref` (input `.in` is tight planar rawvideo):

```
ffmpeg -hide_banner -loglevel error -f rawvideo -pix_fmt yuv420p -s 64x48 -r 25 \
  -i yuv420p_2f.in -c:v vc2 -b:v 200000 -flags +bitexact -f rawvideo yuv420p_2f.ref

ffmpeg -hide_banner -loglevel error -f rawvideo -pix_fmt yuv422p10le -s 64x48 -r 25 \
  -i yuv422p10_1f.in -c:v vc2 -b:v 300000 -flags +bitexact \
  -wavelet_type 5_3 -wavelet_depth 3 -qm color -tolerance 10 \
  -f rawvideo yuv422p10_1f.ref

ffmpeg -hide_banner -loglevel error -f rawvideo -pix_fmt yuv444p -s 64x48 -r 25 \
  -i yuv444p_1f.in -c:v vc2 -b:v 250000 -flags +bitexact \
  -wavelet_type haar -wavelet_depth 2 -qm flat -f rawvideo yuv444p_1f.ref

ffmpeg -hide_banner -loglevel error -f rawvideo -pix_fmt yuv420p12le -s 64x48 -r 25 \
  -i yuv420p12_1f.in -c:v vc2 -b:v 300000 -flags +bitexact \
  -wavelet_type haar_noshift -wavelet_depth 1 -f rawvideo yuv420p12_1f.ref

ffmpeg -hide_banner -loglevel error -f rawvideo -pix_fmt yuv420p -s 176x144 -r 25/2 \
  -i qcif_2f.in -c:v vc2 -b:v 500000 -flags +bitexact -f rawvideo qcif_2f.ref

ffmpeg -hide_banner -loglevel error -f rawvideo -pix_fmt yuv420p -s 64x48 -r 25 \
  -i yuv420p_2f_nobitexact.in -c:v vc2 -b:v 200000 -f rawvideo yuv420p_2f_nobitexact.ref

ffmpeg -hide_banner -loglevel error -f rawvideo -pix_fmt yuv420p -s 64x48 -r 25 \
  -color_range pc -i yuv420p_1f_pc.in -c:v vc2 -b:v 200000 -flags +bitexact \
  -f rawvideo yuv420p_1f_pc.ref

ffmpeg -hide_banner -loglevel error -f rawvideo -pix_fmt yuv420p -s 64x48 -r 25 \
  -color_primaries bt470bg -color_trc linear -colorspace bt470bg \
  -i yuv420p_1f_color.in -c:v vc2 -b:v 200000 -flags +bitexact \
  -f rawvideo yuv420p_1f_color.ref

ffmpeg -hide_banner -loglevel error -f rawvideo -pix_fmt yuv420p -s 64x48 -r 25 \
  -field_order tt -i yuv420p_1f_interlaced.in -c:v vc2 -b:v 200000 -flags +bitexact \
  -f rawvideo yuv420p_1f_interlaced.ref
```

`tests/oracle_img_batch27.rs` asserts that `Vc2Encoder` produces
BYTE-IDENTICAL packets to these `.ref` files.
