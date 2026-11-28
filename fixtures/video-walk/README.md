# Synthetic walk (a video to scan)

`walk.mp4` is a simulated walk through a small town, not a recording of any real place or person. It is
rendered by `eval/videoscan/town.py` (Blender's path tracer, on the processor): 20 s at 5 frames a
second, 640 x 360, no sound, re-encoded with

```
ffmpeg -an -c:v libx264 -preset veryfast -crf 30 -pix_fmt yuv420p
```

The container's creation time is 2026-10-21T19:00:00Z, so a scan of it lands on 2026-10-21 in
America/Toronto. 597,329 bytes, SHA-256 `bc447dd9ec689879...`.

`daycube scan-video` on 2 processor cores makes 16 keyframes, 13 fused depth maps and a mesh of 281,650
triangles from it. The installed Windows app is tested with it: the CI step
`Scan a dropped video in the installed app` drops it on the app's window
([apps/desktop](../../apps/desktop/README.md#the-dropped-video-test)).

Free to use under the repository's licence.
