"""A plain video as a scan: what a LiDAR phone's scanner app would have written, made by a model.

The scan pipeline (``ingest.splat``) reads a Stray Scanner capture: a video, a pose and the camera's
intrinsics per frame, a depth map and a confidence per frame. Depth Anything 3 gives every keyframe
of an ordinary video those, so the same pipeline makes the same 3D from it:

- ``keyframes``: which frames to use, spaced by how far the picture moved, not by time;
- ``join``: windows of keyframes through the pose model, each laid on the one before into one frame;
- ``settle``: metres from a metric model, up from the cameras and the surfaces, each depth map
  settled against its neighbours, with a confidence that says which pixels another view confirms;
- ``capture``: the capture's files; ``run``: the whole conversion, then the same import, preview
  and mesh as for a LiDAR scan (``daycube scan-video``);
- ``warm``: the two models kept loaded in their own process; ``live``: what the viewer draws while the
  scan runs (the video's first picture, then every keyframe so far).

Everything here is numpy; the models run in their own environment (``ingest.items.poses``).
"""
