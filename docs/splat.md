# Scans in 3D (Gaussian splats)

A LiDAR scan (Stray Scanner, [phone.md](phone.md)) becomes a 3D scene you can walk through in the
viewer. There are two stages, and the viewer shows the best one available:

1. **LiDAR preview** (minutes, no GPU): the LiDAR's own returns as coloured dots, plus ARKit's
   estimates past the LiDAR's range as larger ones.
2. **Trained splat** (tens of minutes on the GPU): 3D Gaussian splats trained from the video's
   frames, the way the walk looked.

    uv run daycube splat --date 2026-10-24              # every scan of the day: preview, then training
    uv run daycube splat --date 2026-10-24 --no-train   # the preview only
    uv run daycube splat --date 2026-10-24 --moment mo_scan_20261024_202749 --steps 30000 --frames 1260
    uv run daycube scan-video walk.mp4                  # a plain video as a scan, with its 3D (below)

A plain video, with no LiDAR, becomes a scan too: depth models give it the poses and depth
([a plain video as a scan](#a-plain-video-as-a-scan)).

## The training set (`ingest/splat/dataset.py`)

No structure from motion is run. ARKit already knows where the camera was for every frame
(`odometry.csv`: metres, gravity aligned, y up).

- **Poses.** Stray Scanner writes them in the OpenCV camera convention: x right, y down, looking
  along +z. On 2026-10-24 the +z axis pointed along the walk (cosine 0.93) and -z against it.
  nerfstudio and Brush read OpenGL's convention (y up, looking along -z), so the camera's y and z
  axes are flipped when the file is read. The same fix corrected the scan's heading on the map,
  which had been 180 degrees off.
- **Frames.** The video is decoded once at 480 px to score sharpness (variance of the Laplacian).
  The sharpest frame of each of 1,260 equal windows is kept (one every 13 cm on 2026-10-24), skipping the first half second, before
  ARKit's tracking settles (on 2026-10-24 the first pose looked 34 degrees down, a second later 8).
  Each kept frame is written at 1440 px with its own intrinsics into `transforms.json`.
- **Starting points.**
  - Within 5.5 m, each kept frame's depth map (256 x 192, millimetres) is back-projected where
    confidence is medium or high. The points are coloured from the frame and merged on a voxel
    grid that coarsens until at most 1.2 M points remain (3.8 cm on 2026-10-24).
  - From 5.5 m to 15 m, a quarter of the depth pixels, at any confidence, are merged on a 10 cm grid.
    They seed the trees and walls the LiDAR cannot reach.
  - Brush starts from these points instead of random splats, which is what lets a forward walk,
    with little parallax, train.
- **Sky shell.**
  - Brush renders on a black background and starts only from these points. Without anything past
    15 m, the sky between the trees had to be learned from nothing.
  - On 2026-10-24, with 420 frames, held-out PSNR fell from 14.7 to 13.5 dB while the training views
    were fitted.
  - Points on a sphere three times the walk's reach from its middle (239 m), above −10°, are now
    added. Each is coloured from the kept frame that looks most directly at it (128,000 points).
- **Check, before any GPU time.** Depth pixels of one kept frame are carried into a frame about
  0.9 s later.
  - Their predicted depth must match the LiDAR's there to within 3%.
  - Their colours must match that frame clearly better than with the poses read in the mirrored
    convention (under 85% of its colour error). Over flat ground, geometry alone cannot tell walking
    forward from walking backward; the picture can.

  On 2026-10-24:

  | Reading | Depth error | Colour error | Wrong-pose error | Mirrored colour error |
  | --- | --- | --- | --- | --- |
  | OpenGL, as converted | 1.8% | 29 | 12.8% | 41 |
  | Stray's poses read as already OpenGL | 23% | 41 | | 26 |

  The second reading fails both tests.
- **Masks: a place without people.** A capture with movers (a depth model's, [What moves](#what-moves-ingestvideoscanmoverspy))
  gives each training picture that has one a mask, `train/masks/<stem>.png` beside `train/images/<stem>.jpg`: its movers grown by
  `MASK_GROW` (6 px at 256 columns: the masks miss lower legs and shoes; 0.10 m at 3 m with a phone's 69 degree lens) at the picture's
  size, 0 where Brush is not to learn and 255 where it is (`dataset.training_mask`, `write_mask`, `write_masks`). The trained splat is
  then the place with no person in it, at none of the places they stood. Brush 0.3.0's rule, read in its source at the tag `v0.3.0`
  (file and line in `dataset.py`'s docstring):
  - **Lookup.** The mask of `<dir>/<stem>.<ext>` is the file with that stem in `<dir>/../masks/` (`find_mask_path`), looked for frame by
    frame: a picture without one is trained on whole, so a set may mix the two, and a picture with no mover has no mask file.
  - **Polarity.** The mask's grey value becomes the picture's alpha, and the loss is multiplied by it: 0 is not learned from.
    The mask is paired with the picture pixel by pixel, so it is written at the picture's own size.
  - **The held-out score is not masked.** Brush's evaluation (`eval.rs`) compares every pixel's colour for the PSNR and the SSIM, so
    the people in the held-out pictures count as error against a splat trained without them: a masked scan's held-out PSNR is lower
    than the same scan's unmasked, and that drop is not the place getting worse. Nothing here scores the masked pixels apart.

  `dataset.json` has `masks: {pictures, share}` (None without movers). On the simulated walk with walkers the masks leave in 44.0% of
  the walking people's pixels and throw out 5.3% of the rest, with the free-space test's movers alone (the sweep and why:
  [live.md, "A people-free place"](live.md#a-people-free-place)).

### The video's own frames in the training set (`ingest/splat/dense.py`)

The capture of a video scan holds its keyframes alone: 16 of the 20 s simulated walk, 57 of a real 23 s one. The scenes that the
3D Gaussian splatting papers are scored on have 100 pictures and more (Mip-NeRF 360: "between 100 and 330 images in each scene",
arXiv 2111.12077). The track (`moments/<id>/track/`, [live.md](live.md)) has a camera, a depth map and a mask of what moves for ten
pictures a second and is made before the training, so where a moment has one (`run.has_track`: finished, its video kept, some
frame's camera put right), `dense.add` puts its frames into the set `dataset.build` wrote. Without one the set is `build`'s, byte for byte (a test).

- **Which.** The video is cut into 5 windows a second, 100 at least and 200 at most (`dense.wanted`). A window with a keyframe has its
  picture; each other one gives its sharpest track frame (`dense.pick`). Windows that have none to give, beside a held-out keyframe or
  where several keyframes share one, are made up for from the frames that are left, the farthest in time from every picture of the
  set first and the sharper of two as far, until the set has its number or no frame is left. A picture that repeats the one before
  it (a track at 10 a second of a video of 5) is not taken. On a real walk of 23.5 s with 58 keyframes the set grew from 68 trained
  pictures to 112 by this; the simulated walk's stays as it was, since its video has 5 pictures a second and all 69 that may be taken are in.
- **Pictures** are the kept video's (`original.*`), at the training set's size, taken at exactly the track's times by the filter
  the track was made with (`keyframes.at_rate`), as `images/track_NNNNN.jpg`; the track's own JPEGs are 640 px, for the viewer.
- **Cameras.** The pose model gives every picture of the track a focal length of its own (419 to 543 px on the simulated walk, filmed
  with one lens of 462 px), and lays them so that the true surfaces of one frame land a median 18 px (of 640) from their place in
  another up to a second away. Trained on together, such cameras blur. So a frame is taken only where its camera was matched to
  keyframes whose cameras were adjusted together (`refined` in `frames.json`, `videoscan/track.py`;
  [A plain video as a scan](#a-plain-video-as-a-scan)), each frame by itself: a scan that is right in part gives the frames of that part.
  On the simulated walk all 200 were: 0.3 px from the keyframes and from each other in the median, 0.6 px at worst from the keyframes. A
  frame whose depth is further from the nearest keyframe's than the capture's own bound (10%) is left out too.
  Where that keyframe has too little trusted depth to compare (a close crowd: half the keyframes of the real walk), the frame is taken
  on its camera's matches alone. Checked there without any depth, by SIFT matches to other keyframes: of 36 such frames 33 could be
  matched, a median 1.1 px from the epipolar line, as the keyframes are from each other (1.0 px). Of the 36 whose depth does
  disagree 6 were over 2 px off, up to 56 px.
  Where no frame was put right the keyframes alone are trained on, as without a track. Laying the frames on the pictures of such
  keyframes instead (direct image alignment, tried and not kept) does not help: keyframes that are 15 px from each other leave the frames
  12 px from them and from each other, and none of 84 frames passed that method's own test, where right keyframes gave 0.2 px.
  Trained on as they were laid, such frames still scored better than the keyframes alone ([Is it better?](#is-it-better-evalvideoscanheldoutpy)).
- **Half a pixel.** Brush draws a pixel at its index + 0.5 (`rasterize.wgsl:63`), so its principal point counts from the picture's
  corner; `build` writes the keyframes' from a pixel's centre, half a pixel less. In a set with track frames the keyframes are moved by
  that half pixel so that all agree; a set without is left as it was.
- **Masks**: the track's movers and people, grown as the keyframes' (`dataset.training_mask`), as `masks/track_NNNNN.png`.
- **Held out**: the same keyframes as without the track, written to `transforms_val.json` (Brush then holds out exactly those: below).
  No track frame within `HELD_GAP_S` (0.5 s) of one is trained on, or the score would be a neighbour's: on the simulated walk the
  next picture, as it is, predicts a frame to 17.1 dB at 0.2 s, 16.3 at 0.4, 15.4 at 0.6, 14.6 at 1 and 12.4 at 10 s. The keyframes
  beside a held-out one stay, as before.
- **Starting points** (`dense.fuse`): the depth of every picture trained on, each point only where one of the four nearest keyframes
  measured the same surface and none of them looks through it, away from silhouettes and movers. The keyframes' depth was settled among
  them, a track frame's was not: on the simulated walk what lies far off in it was up to a quarter too near. There 4% of the
  starting points (a 5 cm cell each) hang in the air by this rule and 65% of the surfaces that the pictures show have one; 33% and 71% where any
  two pictures half a second away may agree; 0.4% and 49% where two keyframes have to; 3% and 59% by `build`'s rule, a keyframe's
  own word. The sky shell stays; the held-out pictures give no points.
- **When it cannot be used** (a file missing, no picture left, a set Brush fails on before its first evaluation) the training goes on
  with `build`'s own set (`dense.drop`) and says so.

### Painted views in the training set

**Off by default** (`run.TRAIN_ON_IMAGINED`): on the simulated walk the painter's pixels are 9.58 dB from the truth where the video's own sky
colour over its nearest ground colour is 14.21 dB (LPIPS 0.674 against 0.657), so training on them teaches the place worse
colours than no model has. What follows is what a training that is told to does.

A video scan's painting ([imagined-server.md](imagined-server.md)) runs before its training and keeps the frames it painted,
each with its mask and camera (`moments/<id>/imagined/views/`). The training takes them where they are there
(`run.has_views`; `dataset.add_imagined`, after `build`) and where some real frame of the set has a depth map
(`export.measured`): without one no splat can be told real ([below](#which-splats-are-imagined-ingestsplatexportpy)), and
nothing imagined may sit in `scene.splat` without the badge, so the set is then trained without them and the log says why.

- **Pictures.** `train/images/imagined_NNNNN.jpg`, each with the request's own intrinsics (`fl_x`, `fl_y`, `cx`, `cy`, `w`, `h`
  from C1's `K` and `size`: pixel centres at half pixels, Brush's own), `"imagined": true` and its pose in the set's OpenGL
  convention. C1's `cameras.convention` must be the token `"opencv"` (x right, y down, looking along +z), whose y and z axes are
  flipped as Stray Scanner's poses are; anything else adds nothing, and the log says what it found
  (`dataset.imagined_cameras`). Brush 0.3.0 reads each
  frame's own `w`, `h`, focal lengths and principal point (`crates/brush-dataset/src/formats/nerfstudio.rs:146-179`), so the
  painted pictures may be of another size than the real ones.
- **Masks.** `train/masks/imagined_NNNNN.png`: the view's mask, 255 where the model painted and 0 where the pixel is real, so
  Brush learns the painted pixels alone (the lookup and polarity above). The real pixels of a painted frame are the mesh drawn
  from the frames; the real frames teach those. Real frames keep their mover masks.
- **How many.** At most `IMAGINED_PER_REAL` (1) painted view for each real frame trained on, evenly through the clip. Brush
  takes the training views in shuffled passes, one a step (`crates/brush-dataset/src/scene_loader.rs:81-100`), so the share of
  the views that are painted is the share of the steps spent on them: at one for one the real frames keep at least half of
  the steps, where a clip's 81 painted frames beside a 23 s walk's 57 keyframes would take 59% of them. Chosen, not measured.
- **Starting points.** The painted points (`imagined/points.bin`: on the mesh and placed by the depth models) are added to
  `init.ply`.
- **Held out: real frames alone.** Brush 0.3.0 holds out the frames of `transforms.json` whose index is a multiple of
  `--eval-split-every` only when the set has no `transforms_val.json`; with one, it holds out exactly that file's frames and
  trains on every frame of `transforms.json` (`nerfstudio.rs:233-272`: `if i % eval_period == 0 && val_views.is_none()`). So the
  real frames that `--eval-split-every` would hold out of the set without painted views are written to `transforms_val.json`,
  and the rest, with the painted views, to `transforms.json`. The held-out frames are the same real frames as without painted
  views, and none is painted: the held-out PSNR and SSIM keep their meaning (on real frames, every pixel, people included, as
  above). The flag is still passed; with the file it splits nothing. A set with the track's frames has that file already, and it
  stays as it is.
- **Kept.** The set's own `transforms.json`, `init.ply` and `transforms_val.json` (where it had one) stay beside them with `.real` after their names (Brush
  reads only `.json` and `.ply`) for `drop_imagined`: where Brush fails on the set before its first evaluation, it is trained once
  more without its masks and without the painted views (`run.people_free`), since a painted view without its mask would teach
  the mesh's colours as the model's.

`scene.json`'s `splat.training.imagined_views` is how many were trained on: 0 without them, and on a training whose painting
failed, was not queued (no pack, no GPU) or kept no views (painted before they were kept).

## The mesh (`ingest/splat/mesh.py`)

`daycube mesh --date <day>` (with the `mesh` extra: `uv sync --extra mesh`), or the receiver's
`scan_mesh` job (Open3D is one of the receiver's dependencies):

- **Fusion.** Every third depth map (medium or high confidence, within 5 m) is fused into a
  truncated signed distance field at ARKit's poses, using Open3D's tensor `VoxelBlockGrid` with
  4 cm voxels. Its legacy `ScalableTSDFVolume` fused nothing in the 0.20 wheel. Colours come from
  the video at the depth maps' size.
- **Cleanup.** Islands under 400 triangles are dropped, and the mesh is simplified to at most
  600,000 triangles.
- **Output.** `moments/<id>/mesh/scene.glb`, with a `mesh` entry in `scene.json`.
- **Frames.** Beside the mesh, `mesh/frames/` holds the video frames that saw it, as JPEGs (at most
  960 px on the long side, never larger than the video), with an `index.json` of each one's time,
  camera (position, forward and up in world metres, y up, as in `cameras.json`) and intrinsics as
  fractions of the picture. The viewer colours every pixel of the mesh from the frames that looked at
  that spot, in place of its 4 cm vertex colours. Measured offline on two real captures with frames
  held out, that gave 15.9 and 13.8 dB, against 12.2 and 11.6 for the point preview; Open3D's baked
  atlas gave 12.5 dB in 338 s, so nothing is baked. A depth model's capture writes every usable
  keyframe, a scanner's about one a second (the sharpest of each stretch, as for the training set),
  at most 120. The `mesh` entry's `frames` (`index`, `count`, `size`, `bytes`) says what was written;
  if the frames cannot be written the mesh is kept without it, and the reason is in the log. A scan
  meshed before this has no frames until `daycube mesh` is run again, which replaces the folder.
- **Check.** LiDAR points of depth maps that were not fused are measured against the mesh. On
  2026-10-24:
  - 600,000 triangles, from 958,625
  - median distance 1.6 cm, 90th percentile 4.3 cm
  - 75 s on two CPU cores
- **In the viewer.** **Mesh** sits beside Splat and LiDAR. It is drawn unlit in the video's colours,
  and it follows the walk the same way. With frames, each spot is coloured from the frames that saw
  it, in these parts:
  - **Which frames.** Eight at once: a picture and a depth map each, the 16 texture units that a
    fragment shader is sure to have. A graphics card with fewer keeps the mesh in its vertex
    colours. The eight are chosen by what the view shows, and not only by where the viewer stands:
    the view is read as a coarse depth image (32 texels on its long side), and frames are picked
    greedily, each the one whose picture holds the most of those points that no earlier pick holds.
    Slots left over go to the frames that looked most as the viewer does. A camera behind or above
    the phone sees ground the phone's own frames never filmed, which is why the choice is not by the
    viewer's own direction and distance alone.
  - **Borders.** A picture fades out over its outer tenth, where its pose and lens are least
    trusted, so a picture does not end in a line. Inside that, its colour is not mixed with the
    vertex colour.
  - **Shadows.** A frame colours a spot only if the spot is not behind another surface as that frame
    saw it (a depth map of the mesh from the frame's camera, drawn once when the frame is chosen).
    The test is soft: the share of the spot the frame sees falls over a 4 cm band, so a shadow's
    edge fades and does not step. A floor along a frame's line of sight gets slack in proportion to
    how shallow that angle is, or it would shadow itself.
  - **The mix.** A frame's weight at a spot is its cover (from the border and the shadow) times how
    much its view of the spot is like the viewer's: the cosine of the angle between the two, to the
    16th power. Each frame counts by its weight over the largest weight there, raised to the
    sharpness, 4 (`MIX_SHARPNESS` in `frameTexturing.ts`; the dev viewer's
    `window.__mesh.sharp(value)` changes it while running). At 1 that is the weighted mean. Higher,
    the best frame wins and the others count only where their weight comes near it. Frames' pictures
    agree only as far as their poses and the mesh do, so a mean of frames with comparable weights
    draws a surface twice, a little apart; far from every frame all of them look at a spot much
    alike, so that is where it shows. Measured on held-out frames with runs of neighbours removed, 4
    is the lowest value tried that gets back the detail the mean loses there, before the hard seams
    between frames show again, as they do at 16 (the figures are in the constant's comment). The
    vertex colour is mixed in by the share of the spot that no frame covers.
  - **Stands.** Three buttons choose where the view stands as it follows the walk. **Camera** is on
    the phone, as the video was taken. **Behind** is back and above it, looking ahead; **Above** is
    high over it, looking down ahead. Their distances come from the scan's size: the unit is the
    mesh's longest side over 8, kept between 0.6 m and 4 m, so a room does not put the camera in its
    wall and a street does not make the phone a speck. Behind stands 1.5 units back and 0.75 up,
    looking at a point 2 units ahead; Above stands 0.2 back and 2 up, looking 0.8 ahead. Both face
    the phone's heading averaged over 1 s either side of the video's time, so a hand's shake does
    not shake the view; the stand's place is the phone's own. A marker shows the phone, and a line
    where it has been.

## Training (`ingest/splat/brush.py`)

[Brush](https://github.com/ArthurBrussee/brush) 0.3.0 (Apache-2.0) trains the splats. It is a Rust
trainer that reaches the GPU through WebGPU (DX12 or Vulkan). That means the RTX 5070 (Blackwell,
sm_120) needs no CUDA toolkit and no compiler. gsplat's prebuilt Windows wheels stop at PyTorch 2.4
with CUDA 12.4, which cannot run on sm_120.

The release is pinned by version and SHA-256. It is downloaded once into `%LOCALAPPDATA%\DayCube\tools`
(override with `DAYCUBE_TOOLS`), or set `DAYCUBE_BRUSH` to point at your own Brush. Brush runs
headless with these settings:

- 30,000 steps
- 1440 px frames
- spherical harmonics of degree 3
- at most 4 M splats
- every 25th frame held out to measure the fit (PSNR)

On 2026-10-24 (165 m, a forest track, RTX 5070, 30,000 steps, 4 M splats):

| Run | Frames | Sky shell | Held-out PSNR (start → end) | SSIM (end) | Minutes |
| --- | --- | --- | --- | --- | --- |
| 1 | 420 | no | 14.7 → 13.5 dB, falling from step 3,000 | 0.17 | 38 |
| 2 | 1,260 | yes | 15.5 → 15.3 dB, highest 15.6 at step 9,000 | 0.20 | 36 |

- **Reference points.** Copying the neighbouring frame, 0.4 m away, scores 10.2 dB; a black frame
  scores 6.1 dB.
- **Why it is low.** Thin foliage seen from a forward walk is the hard case for Gaussian splats, and
  Brush 0.3.0 cannot use the LiDAR's depth as a loss.
- **Default.** More frames per metre held the overfitting back, so 1,260 frames is now the
  default.

Its log goes to `vault/derived/splat/<date>/<moment>/brush.log`. Progress is printed every few
seconds, with steps, splats, minutes and PSNR.

### A dropped video's splat, trained in the background

After a scan of a dropped video, where the depth models run on a GPU and Brush is installed (`brush.allowed()`: a scan never
downloads it; the "3D from video" pack's `poses.py --fetch` does, with its SHA-256 check), the API queues a `kind: "splat"` job for
the moment (`api/videos.py: splat_later`, `splat/run.py: train_video`). It waits behind every scan, every track and every painting,
so the order is scan, track (with its things), painting, splat: the training trains on what the painting made
([painted views](#painted-views-in-the-training-set)), and without it where the painting failed or was not queued. On a processor no job is queued and one log line
says why; `POST /moment/{id}/splat?date=` queues it again (404 no such moment, 409 with the reason for a scan that is not a video's
world, one already trained, no GPU or no trainer, and the same job id while one is queued or running). A failed training is never
queued again by itself.

- **Steps.** The job's message is "Preparing the pictures for training", then "Training the photographic 3D, step k of N" with
  Brush's steps. A video that is dropped ends Brush (`brush.Stopped`), and the job starts again after that scan, from the frames:
  Brush 0.3.0's `--start-iter` only offsets the step counter, so there is nothing to go on from. The Training page shows the stopped
  run as failed.
- **Settings** (`splat/run.py`, each a named constant with its reason there; flags are Brush 0.3.0's own, listed in `brush.py`):

  | Setting | LiDAR scan | Video scan | Why |
  | --- | --- | --- | --- |
  | `--total-steps` | 30,000 | 125 for each picture trained on, 15,000 at least, 30,000 at most | 15,000 is 125 to 260 passes over 57 to 120 keyframes, as the 3DGS reference scenes get (90 to 300); with the track's frames as many: 200 pictures, 25,000. The forest run's held-out PSNR peaked at step 9,000 |
  | `--growth-stop-iter` | 15,000 (default) | half of the steps | the same half of the run |
  | `--max-resolution` | 1440 | 960 | a portrait phone video's long side; 0.44 of the pixels |
  | `--sh-degree` | 3 | 1 | the `.splat` keeps the base colour only; 57 views fit little more, and the track's frames are more pictures from the same places |
  | `--max-splats` | 4 M | 2 M | about 0.75 GB at degree 1, inside the 9 GB the depth models leave of 12; 20 to 70 pixels a splat. More pictures cost no card memory: Brush keeps them in the PC's, one at a time on the card |
  | `--eval-save-to-disk` | no | yes | its renders of the held-out pictures, for the score without the people |
  | `--eval-split-every` | 25 | `max(5, keyframes // 5)` | 57 keyframes: every 11th, 6 held out (the first among them); 120: every 24th, 5; of the keyframes, whatever the track adds |

  These are not measured against others on a video scan (held-out PSNR at every tenth of the steps is in `brush.log`).
- **Time.** On the RTX 5070 one training of 15,000 steps took 483 s in the app, with the depth models on the card, and 5 to 6 minutes in the
  benchmark below; at the first rate 25,000 take 805 s. The estimate before them: 15,000 steps take 730 s at the 20.5 steps a second of the forest run's first 1,800 steps, and 1,119 s at its
  13.4 average (36 to 38 min for 30,000). The test script waits `SPLAT_WAIT_S` = 1,500 s.
- **Result.** `scene.json`'s `splat` gets `trained`, `splats`, `psnr_db` (the held-out frames' mean at the last step), `seconds`
  (of Brush's run) and `training` (trainer, steps, minutes, ssim, `held_out_frames`, `eval_every`, resolution, SH degree, splat cap,
  `masked` and `masked_share`: whether the movers were masked out and the mean share of the training pictures' pixels that were, `false`
  and 0 without movers; absent on a splat trained before request 78; `imagined_views`, the painted views trained on, 0 without, absent
  on a splat trained before request 79; `track_frames`, the track's frames trained on beside the keyframes, 0 without, and `track_tried`,
  whether there was a track; `heldout_gap_s`, the time around a held-out picture without a track frame, null without them;
  `heldout_nearest_s`, the median time from a held-out picture to the nearest trained one; `psnr_people_free_db`, the held-out PSNR over
  the pixels no mask leaves out, where `psnr_db` counts the people as error: `dataset.people_free_psnr`, from Brush's own renders, null
  where the masks were given up) and, where painted views were trained on, `imagined` ([below](#which-splats-are-imagined-ingestsplatexportpy));
  `logs/scans.jsonl` gets a second line, `kind: "splat"`, with `status`, `preempted`, `device`, `psnr_db`, `seconds`, `splats`,
  `steps`. The viewer reads `splat.trained` and `splat.training.minutes/psnr_db`, so a video scan opens on the trained splat as soon
  as it is there.

- **Trained again.** At the API's start a trained scan is trained once more, behind every other job, where its splat holds its people
  (`run.stale`), or was trained on the keyframes alone and its track is there now (`run.sparse`: no `track_tried`). The old splat is
  shown until the new one is written.

### Is it better? (`eval/videoscan/heldout.py`)

`heldout.py SETS RESULTS --sim SIM --live REQUEST` scores trained splats of the simulated walk without a GPU: it draws them on the
processor (`raster.c`, Brush 0.3.0's own drawing rule in C, checked against a plain loop over that rule) at the held-out pictures'
cameras and at the 81 cameras of the Live stand, against what the simulator truly shows there, the people left out (PSNR, SSIM; the
pictures for LPIPS with `--pictures`). `--support N` scores each splat again without the splats that fewer than N training pictures
show.

The simulated walk (20 s, 16 keyframes, 4 of them held out), 15,000 steps each on an RTX 5070 (5.5 minutes), 2026-12-23, once each. The scans
were made that day before the pose model's own steps were held tighter between stretches (`bundle.STEP_SD`, 20% then, 7% now). The held-out
columns leave the people out; "Live" is the 81 views of the Live stand, over the pixels that real frames had filled:

| Trained on | Cameras | PSNR | SSIM, whole picture | LPIPS | Live PSNR |
|---|---|---|---|---|---|
| 12 keyframes + 69 track frames | put right | 21.3 dB | 0.70 | 0.130 | 16.2 dB |
| 12 keyframes + 68 track frames | as laid | 15.9 dB | 0.36 | 0.345 | 13.2 dB |
| 12 keyframes | put right | 13.4 dB | 0.55 | 0.258 | 8.7 dB |
| 12 keyframes | as laid | 12.7 dB | 0.30 | 0.386 | 8.6 dB |

- Neither more pictures nor right cameras is enough alone. With both, the photographs' textured patches lie where they should in
  the held-out views (0 px in the median; about 10 px with the cameras as laid).
- The people count for 6 dB: the same splat scores 15.3 dB over the whole picture, since a place trained without them cannot show them.
- What is left is mostly unseen, not wrong: in the two worst views about 80% of the error is on ground that no training picture shows.
- Frames as they were laid beat the keyframes alone by 3.2 dB, but blurrier: LPIPS is worse in two of the four views. The app does
  not train on them today.
- Leaving out the splats that fewer than 2 training pictures show made all four worse (1.0 dB for the best): the export keeps them.

A real walk of 23.5 s through a crowd: 19.4 dB and LPIPS 0.34 with 60 track frames beside 52 keyframes, 17.5 dB and
0.40 with the keyframes alone and cameras as laid. The second half stays a blur: its keyframes were put right in separate stretches, and matches between two
stretches are a median 5 px and more from the epipolar line, against 1 px inside one.

### Which splats are imagined (`ingest/splat/export.py`)

A training with painted views learns places no real frame saw, so its splats are written as two files
(`export.splat_from_gaussians`' `imagined`, `export.real`):

- **Real.** A splat is real when its centre lies inside some real frame of the set, trained on or held out (both are real
  views of the place; `export.measured`: those with a depth map; and the track's frames, by the track's depth: `dense.seen_by`), in front of it (nearer than `NEAR_M`, 5 cm, is not:
  `dataset.project`'s limit), outside what that frame's mask left out (the movers grown as the training's masks were,
  `dataset.training_mask`, where the training was masked), and
  - **within the capture's reach** (`dataset.reach`: a depth model's `reach_m`, the 98th percentile of the depths it trusts, 13.5
    m on a real 23.5 s walk; 15 m, `FAR_DEPTH_M`, for a capture with none): only at that frame's trusted depth (confidence above
    0) within the capture's own depth bound (`dataset.read_source(capture).depth_bound`: 10% for a depth model's capture,
    `MODEL_DEPTH_BOUND`, 3% for a LiDAR's). That bound is the depth error the scan's own pose check allows between two real
    frames that see one surface (a depth model's depth is good to 0.3% indoors and 2.9% outdoors on that check, a wrong pose
    gave 49% and 60%), so a surface two real frames agree on is within it. An untrusted depth there (silhouettes, a view's
    least sure pixels: a median 31% of a real walk's pixels) says nothing: a centre behind it was not seen by that frame.
  - **beyond the reach**, where the frame's depth is not trusted and lies beyond the reach too, or is none (the sky and far
    haze): when the centre is beyond the reach and not nearer than that depth by more than the bound, since the frame saw
    the ray but not how far, and what it looks through is not a surface it saw. The sky shell, coloured from the frames and
    beyond every depth they have, is real so. No painted starting point lies there: the lift stops at the same reach
    ([imagined-server.md](imagined-server.md#written-back-ingestimaginedliftpy)).

  On the real walk (a review's copy, 57 keyframes, 6 held out, its point preview standing in for a trained splat whose every
  splat a real frame saw; 204,000 probe points put 50% behind a surface a trained frame saw), measured with the review's
  scripts: the stand-in is 3.72% imagined with the movers masked (all of it on the grown mover masks) and 0.005% unmasked,
  where the first rule (an untrusted depth taken as a ray seen to its end everywhere, held-out frames not asked) gave 4.56%;
  of the probe points 34.4% come out real (the first rule 85.5%; every depth held to the bound 33.4% with the trained frames
  alone, 35.3% with the held-out ones), the rest of them seen at their place by another frame.
- **Imagined.** Every other splat: no real frame saw a surface where it is. They go to `moments/<id>/splat/imagined.splat` (the
  same 32-byte records, most visible first), written before `scene.splat`, which holds the real ones. A splat on the walked
  path is left out of both (`covering`), and each file is capped as `scene.splat` is.
- **The entry.** `scene.json`'s `splat.imagined` is `{file: "splat/imagined.splat", splats, share, views, painter: {sampler,
  steps}}`: `share` the painted share of the clip (`imagined.json`'s `painted_share`), `views` the painted views trained on and
  the painter's settings as its `run.json` gave them. Absent, and no file, without painted views or where no splat came out
  imagined; a training without them removes the last one's file. Served by the vault's route (`/vault/{date}/moments/{id}/splat/imagined.splat`); `GET /moment/{id}` returns it in
  `scene` as the rest of the entry. A training again carries the last entry until its own is written, as it does `trained`.
- **Cost.** Each real frame tests the splats no frame before it has found real: a matrix product, a projection and a
  look-up per splat. Measured on the cloud box (2 cores, numpy; a script outside the repository, synthetic frames, 378 x 504
  maps as a portrait walk's): 2 M splats and 300 frames took 27.7 s where no splat is real (each tested against every frame,
  all behind the cameras) and 42.6 s where none is real and all are inside every frame's picture (the dearest: every look-up
  is made), 14.0 s where half are real in the first frames, at 0.66 GB at most; reading 300 depth and confidence maps of that
  size took 2.0 s more. A video scan has at most 120 keyframes, so at most 40% of that, beside a training of 12 to 19
  minutes; the real walk's 1.16 M stand-in splats and 57 frames took 0.86 s.
- **A training without painted views** exports as before: one file, no entry.

## A plain video as a scan

    uv run daycube scan-video walk.mp4                   # the capture, its point preview and its mesh
    uv run daycube scan-video walk.mp4 --train           # and the trained splat
    uv run daycube scan-video walk.mp4 --model depth-anything/DA3-LARGE-1.1   # a larger model: read its licence first
    uv run daycube scan-video a.mp4 b.mp4 --frames 80    # at most 80 keyframes each (default 120)

A video in which the camera moves (a walk, a pan) becomes a scan with no LiDAR
(`ingest/videoscan`). Two Depth Anything 3 models give its keyframes poses and depth, and the
result is written as the capture a LiDAR phone's scanner app would have written, so the scan
pipeline above runs on it with the differences below. The scan is filed on the day the video was
recorded (its creation time; a file with none, the time it was last written), titled "Video scan",
and its depth is recorded as estimated by the model.

A video can also be dropped on the viewer's window, on any page: the viewer sends the file to the API
(`POST /videos`), follows the scan in a chip that names the step it is at (Reading the video, Starting the depth models
while the first window loads them (not told when the models were loaded and ready before the drop: the first window is then
Measuring depth 0 of N like the rest), Measuring depth with the windows done, Lining up the cameras, Setting the scale, Finding what moves, Filing it, Making the preview,
Building the world), and opens the new world
on its place when it is done (it takes the first video of a drop, and later drops wait, one scan at a time). The copy is kept in `vault/inbox/videos` only
while its job runs and is deleted when the job ends, whichever way it ends (the file you dropped is not touched; a
process stopped mid-scan leaves its copy behind); the moment keeps its own copy as `original.<ext>` ([live](live.md#the-track)). It needs the depth model's environment, as the command does
(`uv sync --project services/poses`, below; in the Windows app, the **3D from video** pack, [desktop](desktop.md#gpu-packs)).
The scan is also a row of the Worlds page ([worlds](world.md#viewer)).

In the order `ingest/videoscan/run.py` does it:

1. **Keyframes, by motion** (`keyframes.py`).
   - The video is decoded at 10 frames a second (its own rate, if lower) as gray pictures 160 px on
     the long side. Each is cut into 3 x 3 tiles; each tile's shift from the previous picture is the
     peak of its phase correlation (numpy's FFT, no optical flow library); the picture's motion is the
     median of the nine shifts, as a fraction of its diagonal. The median leaves out a person
     crossing the view.
   - Keyframes stand at equal steps of accumulated motion, 0.12 of the diagonal, at most 120. Each is
     the sharpest frame (variance of the Laplacian) of those within a quarter step of the motion its
     step falls at. They are decoded again at 640 px on the long side.
2. **Windows through Depth Anything 3** (`join.py`). `DA3-BASE` (`--model`) sees 6 keyframes at once; each
   window shares its first 2 with the last 2 of the one before. For each keyframe it answers a camera
   (world to camera), intrinsics, a depth map and a confidence, in a frame and a unit of the
   window's own.
3. **Joined by the shared keyframes** (`join.py`). Each window is laid on what is done. The frame and
   the unit are the first window's.
   - Scale: the median, over the pixels of the shared keyframes (confidence above the window's
     median, away from silhouettes), of the ratio of the two depths the windows give the same pixel.
     A ratio per pixel weighs near and far alike.
   - Rotation and place: the rotation nearest all the shared cameras' relative rotations, then the
     mean offset of their centres.
4. **Cameras put right by the pictures** (`bundle.py`). A window's cameras agree with each other to a degree or two, and with
   the next window's by the two keyframes they share: nothing made them agree with what the pictures show.
   - ALIKED finds keypoints in every keyframe (none on a person the person model found), LightGlue matches them between each keyframe
     and the 3 after it, and 4 more of those whose cameras look at the same surfaces, spread over the walk (that is where a
     walk that comes back is tied to its beginning). A pair keeps the matches that one motion of the camera explains.
   - Matches that chain through several keyframes are one point of the scene, which starts where the depth maps put it. A bundle
     adjustment (`bundle.adjust`, numpy) then moves every camera, one focal length for the whole video and the points until the
     points land on their keypoints, in four rounds that hear only the points landing within 32, 8, 4 and 2 px as they begin.
   - **One size.** Matches keep every angle and say nothing of how large what they tie together is. The pose model's windows are joined end to end by depth,
     and a small error at each join adds up: on a real walk its unit was 1.9 times as many metres after 21 s as at the start. The metric model (step
     5) sees each picture alone and does not drift (2.5% from look to look on the simulated walks), so before anything is matched each keyframe's depth, and the way to
     the next, are made larger by what it says of the 8 keyframes it looks at, away from people, straight between them (`settle.sizes`, `sized`; `size` in
     `refined`). The depth holds a view's size to 5% in the adjustment. The model's step lengths do not hold it: beside a man who keeps pace they
     were a quarter of what was walked, so a step far from what the matches say is listened to less and less (`STEP_LOSS`).
   - What the matches do not say, the pose model still does, each word with the error it was measured to have: how deep each point
     lies in each view (up to one scale a view), and how each camera stands to the one before it. In a crowd, a blur or before a plain
     floor a keyframe has few matches or none; it goes with its neighbours and does not keep the others from being put right.
     COLMAP's own adjustment takes no such words, and is why this one was written (below). COLMAP (pycolmap) still says which of a
     pair's matches one motion of the camera explains.
   - Each keyframe's depth map is multiplied by a smooth ratio: a grid of 8 x 5 values over the picture, bent as little as the points
     allow. All the keyframes' grids are fitted at once: to what each point says where a keyframe shows it (its depth in the new camera over
     the map's; points whose rays meet at 1.5 degrees or more), and to each other, so that two keyframes that see the same surface put it in the
     same place. The model gets the scale of a view wrong, and its near against its far as well; a keyframe with few points of its own takes
     its depth from the ones beside it.
   - Where a walk falls apart (the camera whips round, a floor without marks), the frames of the video between the two keyframes carry the matches over
     (`bundle.Between`): the parts that share no points are told (`bundle.parts`, `part` for each keyframe and `stretches` in `refined`), the frames read between them are
     fetched, their people found, and all is adjusted once more with those frames as cameras of their own, which nothing is made of
     afterwards. That answer is taken if it leaves fewer gaps. Two keyframes speak of each other only by 30 matches or more: rows of equal
     lamps fake up to 22. What stays apart, a head that fills the lens and another view after it, stays two parts, and `part` says so.
   - A tenth of every pair's matches is kept back from all this, to judge it. The new cameras are used only if those matches
     lie nearer to where the cameras say they can than before, at least 40% of the keyframes hold 20 points each, and no camera moved by
     more than 15% of the walk or turned by more than 15 degrees against the one before it. Otherwise, and where the models
     cannot be run (an older pack, no weights), the scan goes on with the cameras it had and says so in a line. `capture.json`'s
     `refined` has the outcome, and in `loose` the keyframes that had too few matches of their own.
   - It runs in the child that has the depth models loaded (`poses.py --serve`, the request `refine`). The live view shows the
     windows as they were joined; the finished world has the cameras put right.
5. **Metres, from the metric model** (`settle.metres`). `DA3METRIC-LARGE` looks at 8 keyframes spread
   through the capture, one at a time. Its depth, times the keyframe's focal length over 300 px, is in
   metres; it also gives a sky mask. Each keyframe gives the median, over its pixels outside the sky,
   of the log of the metric depth over the joined depth; the capture's metres per unit is the median
   of those, so one odd keyframe cannot move it. The capture has one scale. The median share of sky in
   those keyframes is kept as `sky`: the importer files a scan with none indoors.
6. **Up, from level surfaces** (`settle.up_axis`, `surface_up`, `level`). People hold a camera level,
   so up starts as the direction the cameras' sideways axes are square to (on a straight walk, which
   leaves a choice, the one nearest the cameras' own average up). Floors, tables and ground refine
   it: of the directions the flat, confident surfaces face within 0.5 radian of it, the one most of
   them share, the cone narrowing over 6 rounds. It stays as it was when too little of the picture is
   level ground (under 2% of the surfaces within the cone). The scene is then in metres, y up, the
   first camera over the origin looking along -z.
7. **Depth settled between neighbouring views** (`settle.settle`). Each view's depth is checked
   against its 6 nearest views that look the same way. A view that sees the same surface (within 3
   times that pair's own spread of disagreement) pulls the depth toward its own, in proportion to its
   confidence. The confidence written for each pixel is:
   - **2** where another view confirmed it;
   - **1** where only this view is sure of it;
   - **0** otherwise: the least confident 15% of a view's pixels, silhouettes (depth changing by more
     than 6% of itself from one pixel to the next), pixels that more neighbours look through than
     agree with, and sky.
8. **Written as a capture** (`capture.py`), in Stray Scanner's layout, then imported as a scan
   moment (by `import-phone`'s importer), given its point preview (`splat_moment`), its mesh when
   Open3D is installed (`mesh_moment`), and with `--train` its trained splat:
   - `rgb.mp4`: the keyframes alone, each shown at its own time (variable frame rate), at the
     video's size (at most 1920 px on the long side), without sound. A keyframe's picture, here and in what the models were
     shown, is the frame on screen at its time (`keyframes.at_rate`; before request 78 the frame half a scan interval later,
     one frame of a 30 fps video: [live.md, "A frame's time"](live.md#a-frames-time)).
   - `odometry.csv`: per keyframe, the time, the camera's position (metres, y up), its orientation
     (a quaternion, OpenCV axes) and its intrinsics at the video's size; `camera_matrix.csv` has
     their median.
   - `depth/NNNNNN.png` (16-bit, millimetres) and `confidence/NNNNNN.png` (0, 1, 2), at the size the
     model worked at.
   - `capture.json`: `by` (`depth model`), the video's name, the two models, the keyframe count,
     the duration, the video's and the maps' sizes, `metres_per_unit`, `reach_m` (the 98th percentile
     of the depths it trusts), `sky`, `refined` (step 4: `status`, `matches`, `points`, `tied`, `loose`, `stretches`,
     `size` (how much larger the 8 keyframes were made), `reprojection_px` and `kept_back_px` before and after, `seconds`, the models' names) and the seconds taken.

**What the scan pipeline does differently for it.** `capture.json` saying `"by": "depth model"` is
what makes the difference (`dataset.read_source`):

- **Map size.** Depth maps of any size are read (Stray Scanner's are 256 x 192) when their aspect is
  the video's to within 2%. A capture whose maps are not is refused (`SplatError`: running it again
  cannot fix it). The video can be any aspect and hold keyframes only.
- **Reach.** Depth is trusted to `reach_m` in place of 5.5 m, and there are no far points: the
  quarter of the pixels between 5.5 and 15 m that seeds a scanner's trees and walls. The sky shell is
  made as before.
- **No settling.** A scanner's first half second is left out for ARKit's tracking to settle; a model's
  first poses are as good as any.
- **The pose check.** Every kept frame with a depth map starts a pair (a scanner's, every third),
  because the check needs 5 pairs and a capture of keyframes has few frames. Its depth error must be
  under 10%, not 3%: a model's depth is an estimate. The colour test is unchanged.
- **The mesh.** Depth is fused to `reach_m`, in voxels as many across it as 4 cm is across the
  LiDAR's 5 m (4 cm at the finest). One map seeing a surface is enough to keep it, where a scanner's
  maps need 3 to agree. About 10 maps a second are fused (every third of a scanner's 30); a capture
  with under 15 a second, too few to skip any, fuses all but every fifth, which it holds back to
  check the mesh against.
- **The ground.** A model sees the ground at grazing angles from few keyframes whose depths do not
  confirm each other, so the fusion drops much of it: a hole that hardly shows from the camera's own
  place and is the largest in the picture from behind or above. After the cleanup the mesh is given a
  level plane there (`ingest/splat/ground.py`), at the height most of its upward-facing area below
  every camera lies at, in square cells 4 voxels wide (16 cm at 4 cm voxels). A cell is kept when some
  fused frame vouches for it and the mesh lacks ground somewhere in it: a ray straight down from 3
  voxels over the plane meets nothing within 6 at the cell's middle or near one of its four corners
  (a quarter voxel in from it). A cell that the mesh's floor only half covers is kept, so that no
  sliver is left open along the floor's edge (the two layers lie within a few centimetres and carry
  the same pictures); a cell it covers whole gets no second layer. A frame vouches when the cell is
  in its picture and within `reach_m`, the frame looks at it at a sine of at least 0.1 to the plane,
  its own depth there is not zero and agrees with the plane's within the 10% depth bound, and
  nothing of the mesh stands between it and the cell. Confidence is not asked for, since unconfirmed
  ground is what the plane is for; a box standing on the ground puts its own, nearer depth where the
  plane would be and is not paved over. A cell takes its colour from the vouching frame that looks at it most steeply, a corner
  the mean of its cells'. The plane is a prior, not a measurement: `mesh.ground` in `scene.json`
  (`height`, `cells`, `area_m2`, `texture`; null when nothing was added) says what it is, and a scanner's mesh,
  whose ground is measured, gets none. On a simulated walk with true views from behind and above (38
  each; `eval/videoscan/town.py` renders it and `eval/videoscan/behind.py` scores it) it took the
  drawn share of the picture from 44.3% to 59.7% behind and from 36.4% to 59.6% above, with PSNR on
  the drawn pixels from 16.83 to 17.38 dB and from 18.15 to 18.67 dB; 97.5% and 98.5% of the plane's
  pixels were truly ground. The sine 0.1 is the pick of a sweep (behind: at 0,
  78.8% of the plane's pixels were ground, at 0.05 83.3%, at 0.15 98.3% for 8.6 points of picture where
  0.1 gave 15.5). On two real video scans with held-out frames at their recorded poses nothing got
  worse: the same PSNR, 1 to 2% more drawn.
- **The ground's texture** (`ingest/splat/groundtex.py`, numpy and Pillow). The plane's cells are coloured one frame a
  cell; the frames saw more. After `ground` adds its plane, every texel of it (one picture pixel across at the median ground
  distance, weighted by area: 1.6 cm on a real walk's capture, 2.3 cm on the simulated walk; at most 4,096 a side) is projected into
  every fused keyframe. A frame vouches when the texel is inside its picture (not within `ground.EDGE` of the edge), within
  `reach_m`, looked at at a sine of at least `ground.GROUND_GRAZE`, the pixel is not a mover (`capture/movers/`) and not on a
  depth edge (`join.EDGE`), the frame's pixel resolves the texel (`MAX_STRETCH` 16 texels along the look), and the frame's own
  depth there is within the source's depth bound of the plane's distance (a wall or a person in front does not paint the floor).
  The colour is the mean, in linear light, of the best 8 frames weighted `sine / distance**2` (the picture pixels the frame
  spends on the texel; `WEIGHT_POWER` 1). With 4 or more frames, a frame farther than `AGREE_TOLERANCE` (0.5) from the per-channel median, in the
  square root of linear light, is left out (S19f's rule for the viewer's mesh colours; the nearest to the median always
  stays). A texel no frame vouches for is transparent: nothing is filled in. Written to `mesh/ground.jpg` (colour, 4:4:4,
  quality 90, padded 8 texels past the seen ground under alpha 0) and `mesh/ground_alpha.png`, 8-bit grey: a confidence, the
  evidence (the weights of the frames that count, summed, so few frames, far frames and a long look along the plane all lower
  it) over `FULL_VIEWS` (4) frames' worth at the median distance and a 30 degree look (`REFERENCE_SINE` 0.5), at most 255; 0
  where no frame saw. The viewer multiplies the quad's opacity by alpha / 255.
  `mesh.ground.texture` in `scene.json`: `colour`, `alpha` (paths from the moment), `origin` (world metres: the near corner
  of texel (0, 0), on the plane, in the frame of `splat/cameras.json`, +Y up), `u` = [1, 0, 0] and `v` = [0, 0, 1] (unit
  steps along a row's columns and the rows), `texel_m`, `width`, `height`. Texel (c, r) is the square at
  `origin + c * texel_m * u + r * texel_m * v`; row 0 is the picture's top, and seen from above (+X right) +Z is down, so it
  is not mirrored. The quad's corners are `origin`, `+ width * texel_m * u`, `+ height * texel_m * v`. Only when `ground` added a
  plane; a failed texture leaves the mesh and no `texture` key.
  - **Measured** (`eval/videoscan/groundtex.py`). Simulated walk, 16 keyframes (13 fused), true views from behind and above
    (38 each), the texture's quad drawn 2 cm over the plane, ground pixels from the truth: the share covered goes from 67.7%
    to 72.5% behind and 62.7% to 68.8% above; dB on the drawn ground pixels 19.30 to 20.16 and 19.18 to 20.07; the texture's
    own pixels 21.84 and 21.68 dB; 2.2% and 1.5% of its pixels are not ground in the truth (it shows through a hole in
    something). The alpha as a confidence (a pixel counts as drawn at 50% opacity or more; the numbers above are the old
    0/255 alpha's): `FULL_VIEWS` 4 gives 71.4%/67.3% covered, 20.14/20.06 dB on the drawn ground, the texture's own pixels
    21.87/21.74 dB, and 1.6%/1.2% of its pixels off the ground (0.017/0.012 of its opacity); 8 gives 20.08/19.98 dB and
    1.4%/0.9%; 16 gives 20.03/19.92 dB and 0.5%/0.4%; 0.5 to 2 change nothing. Sweep (behind dB; detail = the render's image
    gradient over the truth's): power of the weight 0.5/1/2/4/8/best frame alone: 20.19/20.16/20.08/19.98/19.91/19.89 dB, detail
    0.33/0.36/0.43/0.50/0.55/0.57 (the dB rewards blur; 1 kept); nearest instead of bilinear 20.08; 4 or 16 slots 20.16; median
    off 20.17, tolerance 0.1/0.3/0.5/0.7: 20.13/20.14/20.16/20.17; stretch 2/4/8/16 limit: 19.50/19.70/19.99/20.16 (coverage
    68.4/69.4/70.6/72.5%); the same to 0.1 dB for any texel 1 to 4 cm.
  - **A real walk's capture** (46 fused of 57 keyframes, 26% of pixels movers): 184 m2 seen of the 1,011 x 1,365 picture at 1.6 cm; 170 kB
    JPEG and 14 kB PNG. Where walkers stood in some frame (61.5 m2), the mesh has ground at 61% and the texture sees 70%; of the
    24.0 m2 where the mesh has none, the texture paints 28%: most of the walkers' holes stay open, no other frame saw that
    ground. Alpha there: 68% of the seen texels are fully opaque, 16% under half. A top-down picture of it
    shows the radial streaks as ramps that fade out along the look, with flat steps where one frame
    alone saw a strip and hard edges where a frame's picture ends (alpha does not fall toward a picture's border). The median against walkers the masks miss (masks not given; walker-hidden texels that
    differ by 16 levels or more from the masked texture): median off 4.2%, tolerance 1.0 4.2%, 0.7 3.5%, 0.5 3.0%, 0.3 3.1%, 0.2
    4.1%; it drops 0.24% of the frames where the masks are right at 0.5 (0.3: 2.3%, 0.1: 24%).
  - **Cost**: 2.0 s for the real walk's 46 keyframes (of 57; texture only, 0.4 s more for the files), alone on the box (load under 1), where
    it was 2.4 s before: each frame is sampled only in the 128-texel blocks that hold ground it saw (`BLOCK`), not in its box.
    More than the 1 s target.
- **The cameras.** `cameras.json` keeps every keyframe's camera; a capture of 10 frames a second or
  more keeps every third.
- **The entries.** `splat` and `mesh` in `scene.json` carry `"depth_by": "model"`, which the viewer
  reads: **Depth-model points** in place of **LiDAR points** (the day stage's caption, the capture
  panel), **Points** in place of the **LiDAR** tab, and the mesh's check "from the depth-model
  points". A LiDAR scan's wording is unchanged.

**Models.** Both run through `ingest/items/poses.py --serve`, in one child process that has both loaded
(about 3 GB together; [below](#the-live-world-the-warm-models-and-the-timeline)). `--model` names the
first, the one that gives each window's cameras, intrinsics, depth and confidence. `DA3METRIC-LARGE` gives depth in metres and a sky
mask; it is Apache-2.0 on its Hugging Face card and in the Depth-Anything-3 README's table.

| `--model depth-anything/…` | Hugging Face card | README's table | Path error after the scale fit | Rotation (median) | Metres scale error | Depth error | Seconds |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `DA3-SMALL` | Apache-2.0 | Apache 2.0 | 23.0 cm (1.07%) | 4.11° | -9.5% | 12.2% | 147 |
| `DA3-BASE` (the default) | Apache-2.0 | Apache 2.0 | 14.2 cm (0.66%) | 2.74° | -5.2% | 6.4% | 584 |
| `DA3-LARGE-1.1` | Apache-2.0 | CC BY-NC 4.0 | 8.3 cm (0.38%) † | 1.74° † | -4.3% † | 5.8% † | not measured |

Measured on the TUM recording of the table below (21.5 m of path; `eval/videoscan/tum.py`), with
`DA3METRIC-LARGE` as the metric model throughout, on 2 CPU cores. † The `DA3-LARGE-1.1` row is from a
capture made with the prototype this code was ported from (the same maths, with the keyframes chosen
by OpenCV's optical flow: 95 of them), scored by the same script.

`--model depth-anything/DA3-LARGE-1.1` is more accurate, and its licence must be read first: its
Hugging Face card says Apache-2.0 and the Depth-Anything-3 README's table says CC BY-NC 4.0 (both
read on 2026-11-27). The default is the largest any-view model that both call Apache-2.0. The items
pipeline ([items.md](items.md)) keeps to DA3-SMALL. The first use downloads about 1.9 GB from Hugging
Face (`DA3-BASE` 0.54 GB, `DA3METRIC-LARGE` 1.34 GB; `DA3-LARGE-1.1` is 1.64 GB).

**What it needs.**

- **The poses environment**: `uv sync --project services/poses`. Without it `scan-video` stops and
  says so. Everything else in the conversion is numpy and ffmpeg; the core imports no GPU package.
- **A GPU is used when there is one**: the child process loads the models on CUDA when PyTorch sees
  them, else on the CPU. The environment's PyTorch is the CUDA 12.8 build on Windows and the CPU build
  elsewhere.
- **Open3D** for the mesh (`uv sync --extra mesh`); without it the scan has its point preview only.

**Its limits.**

- **Estimated depth, not measured.** Every distance is a model's reading of pictures. The moment says
  its depth is "estimated by" the model, it is titled "Video scan" rather than "LiDAR scan", and the
  viewer says "depth-model points".
- **Metres are good to about 10%.** The capture has one scale, read by the metric model from 8
  keyframes.
- **A walk that comes back is closed only where its cameras already say so.** Two keyframes far apart in time are matched when the pose
  model's own cameras and depth have them looking at the same surfaces (`bundle.pairs`). After a drift so long that they do not, the
  place is not found again. Where the cameras are not put right (`capture.json`'s `refined`), nothing ties the last window to the
  first at all.
- **Moving things are left out of the memory layer, not removed from the pictures.** See "What moves" below. The mesh's frames are
  whole pictures, each with its mover mask where it has one; the viewer must use it, else a walker is projected onto the wall behind them.
- **A camera that does not move enough is refused.** Under 6 keyframes stops with a message, before
  a model runs: the camera has to move (a walk, a pan). A video with more motion than 120 steps gets
  keyframes further apart than a step.

**Measured.** With the default models (`DA3-BASE` and `DA3METRIC-LARGE`), on 2 CPU cores and no GPU,
by `eval/videoscan/tum.py` (TUM) and `eval/videoscan/colmap.py` (Truck); each script's docstring says
how to make its video and run it.

| Recording | Keyframes | Path error (% of path) | Rotation | Metres scale error | Depth error | Pipeline check | Preview points | Mesh triangles / held-out median |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| TUM fr3 long office household (87 s, 640 x 480, indoor, motion capture and Kinect) | 93 | 0.66% (14.2 cm of 21.5 m) | median 2.74° | -5.2% | 6.4% (bias -1.7%; 52.7% of pixels within 5%) | ok: 92 pairs, depth 0.27%, colour 17.7 against 63.8 mirrored | 305,557 | 44,472 / 1.9 cm |
| Tanks and Temples Truck (251 photos at 10 a second: 25 s, 978 x 546, outdoor, COLMAP) | 87 | 0.24% (worst camera 0.57%) | mean 1.65°, worst 3.04° | none to compare | none to compare | ok: 84 pairs, depth 4.5%, colour 39.3 against 64.8 | 1,159,097 | 70,358 / 4.8 cm |

- **Keyframes**: `keyframes` in `capture.json`; **Preview points**: `splat.points` in the moment's
  `scene.json`.
- **Path error**: the RMS distance of the keyframes' cameras from the reference's after a similarity
  fit, as a percentage of the length of the reference's path (TUM: `ate_rmse_m_scale_fitted` over
  `path_m`; Truck: `ate_rmse_pct_of_path`).
- **Rotation**: the angle between a camera's orientation and the reference's, after the fit's
  rotation (TUM: `rot_median_deg`; Truck: `rotation_error_deg_mean` and `_max`).
- **Metres scale error**: how much longer (+) or shorter (-) a distance in the capture is than the
  reference's, by the fit's scale (`metres_scale_error_pct`). COLMAP has no metres.
- **Depth error**: the mean absolute relative difference of the capture's depth from the
  reference's, in metres, where both have depth and the capture trusts it (`depth_absrel_pct`).
  COLMAP's reconstruction has no depth maps to compare.
- **Pipeline check**: the scan pipeline's pose check on the capture (`check` in `dataset.json`): the
  pairs, the depth error against the 10% bound, and the colour error against the mirrored convention's.
- **Mesh**: the mesh's triangles, and the median distance from the held-out depth maps' points to it
  (`mesh.check.median_m`).
- **Also measured.** TUM: in the capture's own metres, with a rotation and a shift only, the path is
  off by 17.4 cm (worst camera 49 cm); up is 1.2° off the motion capture's; the focal length is
  537.8 px (true 535.4); the conversion took 584 s. Truck: the focal length is 583.2 px (COLMAP's
  581.3); the depth trusted reaches 17.9 m; the share of sky is 0.0044; the conversion took 331 s.

- **A masked set Brush cannot train.** Where Brush fails on a set with masks before its first held-out evaluation (by then it has
  read every training picture with its mask; the first evaluation is at step 1,000 at the earliest), the masks are taken away and it
  is trained once more without them: `masked: false`, a warning in the API's log and a line in the job's, and Brush's first log kept as
  `brush-masked.log`. A scan is never left without a splat because of its masks. A failure after an evaluation, or of a set without
  masks, is a failed training as before (`run.people_free`, `brush.Failed`).
- **The old splat stays until the new one is complete.** Brush exports into `export.next/`, which takes the place of `export/` only when
  it has finished, and `splat/scene.splat` (and `lidar.splat`) are written to a temporary file and renamed over the old one
  (`export.swap`): a viewer reads the old splat or the new one, never a part. Windows refuses to rename over a file a viewer is
  downloading (`PermissionError`), so the rename is tried again every `SWAP_POLL_S` (0.25 s) for up to `SWAP_WAIT_S` (60 s: a
  `.splat` is at most 96 MB; chosen, not measured); a refusal past that is a failed training, the old splat kept. A training that fails leaves the last splat and
  its PLY as they were; the scan's status is `failed`, and `trained` still names the file the viewer shows.
- **Trained again: a place without its people, and with what was imagined.** At the API's start (`api/__init__.py`'s lifespan, a
  thread of its own), every depth model's scan whose splat is trained (`status: trained`) and either has no `training.masked` and a
  capture with movers (`capture.json`'s `movers_share` over 0: `run.stale`) or has no `training.imagined_views` and a moment with
  painted views (`imagined/views/cameras.json`: `run.unimagined`) is queued for training again (`api/videos.py: retrain_later`,
  `splat/run.py: train_again`). A layer painted before the views were kept has none and does not count: training again would
  only repeat the training. It is the same
  `kind: "splat"` job: it gives way to a dropped video and starts again after it, it is the one job of its moment, and it waits behind
  every other job, a new video's own training and paintings included (`jobs.AGAIN`). The start waits for the depth models to load (up
  to 300 s) and queues nothing where they do not run on a GPU or the trainer is not installed (each said in the log, as for a first
  training); where the API keeps no models it looks at nothing. Once: a training again that succeeds stamps `masked` and
  `imagined_views` (0 where it had none), one that fails
  leaves the scan `failed`, not trained, and neither is queued again at the next start (a person can still ask, `POST
  /moment/{id}/splat`). That holds for a failure before anything is written too (the capture refused, the poses disagreeing with
  the depth, another process at work on the scan: `Busy`): the try is recorded as `failed` with its reason, the last splat still
  named and shown (`run.tried`). The receiver's scheduler still leaves depth models' scans alone. `GET /moment/{id}` says `splat_stale` (the
  splat shown holds the people: trained, no `masked`, movers) for the viewer's words.

**What putting the cameras right is worth** (step 4). The simulated walk with its five people and two parked cars (`eval/videoscan/town.py`:
20 s, 24.2 m, 16 keyframes, every camera known), scored by `eval/videoscan/poses.py` and `behind.py`. "Before" is the code without
step 4, on the same answers of the depth models.

| | Before | After |
| --- | --- | --- |
| Cameras' places, RMS and worst | 21.4 cm, 50.1 cm | 1.4 cm, 3.5 cm |
| Focal length | +5.8% | +0.2% |
| Cameras' turn, median and worst (through the fit on the surfaces) | 0.91°, 2.29° | 0.21°, 0.24° |
| Depth after one scale for the whole scan, median error | 3.8% | 2.0% |
| **The Live stand** (81 views, 832 x 480): how far a drawn pixel lies from where its place belongs, median, 75%, 90% | 10.9, 18.2, 30.8 px | 3.0, 6.1, 11.3 px |
| Drawn from behind and from above (38 views each) | 13.41 and 13.93 dB | 14.41 and 14.22 dB |
| Mesh: triangles, and how far keyframes it was not made of lie from it (median, 90%) | 202,029; 2.7 cm, 35 cm | 198,750; 1.8 cm, 12 cm |
| Matches kept back: how far from where the cameras say they can lie, median and 90% (640 px pictures) | 2.5, 6.4 px | 0.2, 1.5 px |

- **The stand's error misses the 3 px it was meant to come under, by less than one walk can tell.** 3.02 px here, and 3.9 px (13.9 before) on the same walk
  through the empty square, where fitting the depth maps together made the 90% worse (13.7 to 21.5 px) while the depth itself got
  better (2.5% to 1.6%). Differences of half a pixel are not more than the noise of one short walk. What is left is the depth maps', not
  the cameras': with the simulator's own depth in place of the model's the same mesh is 1.1 to 1.5 px off.
- **One number got worse: the metre.** The depth in the capture's own metres was 4.1% out in the median and is 9.1% out. The metric model's depth is
  for a given focal length, so a focal length that was 5.8% too long hid a part of that model's own error on this drawn scene. On
  real recordings see the table above.
- **A real walk through a crowd** (23 s, held upright, 58 keyframes; people on a quarter of the picture, plain floors, fast turns). Nothing there
  is known, so matches kept back from the adjustment judge it: they lay 4.3 px from where the cameras said they could and lie 0.6 px from it
  now (90%: 16.8 and 2.4 px). 48 of the 58 keyframes were put right by matches of their own; the other 10, where a head fills the
  lens or the camera whips round and the picture is blurred, went with their neighbours. 183 of its 236 track frames were put right. The mesh lies 6.0 cm from the keyframes
  it was not made of in the median, against 7.0 before, but 45 cm against 30 at 90%: the worst are in the fast turns.
  By another kind of matches (SIFT, those of each pair of near keyframes that some motion of the camera explains: 62 pairs, 4,620 matches) the keyframes
  lie 0.4 px from each other's lines, 1.6 px at 90%. One of them, blurred, is 3 px off; rows of equal lamps give SIFT false matches there, so matches taken without
  that test say far more.
  COLMAP's bundle adjustment, used here first, tied 23 of the 58 and nothing could be used.
- **A fast, dark clip is left as it was** (9 keyframes metres apart): the adjustment brought the matches kept back from 6.1 to 1.6 px, but
  their 90% only from 21 to 12, and moved a camera by 27% of the way, which the guard does not allow. That scan is then refused by the check of its poses
  (`dataset.check`): the depth agrees (0.9%), but the test on the colours has nothing to go by in dark, even pictures (8.7 levels off, 9.9 mirrored).
- **Where the matches fall into pieces, the frames between two keyframes join most of them** (`bundle.Between`). On the real walk above the 11 stretches
  became 3 parts with 37 frames, 52 keyframes put right by matches of their own in place of 48. Judged by the matches of pairs across the old stretches (those of
  the 2,048 strongest keypoints that some motion of the camera explains): with all of these pairs kept from the adjustment, the 40
  pairs of 40 matches or more lie 2.8 px from their lines in place of 10.9; in the finished scans, the 34 pairs of which neither adjustment was given any lie 6.4 px
  off in place of 12.9, and pairs that both were given are no better than they were. Within a stretch nothing changes (0.5 px).
- **Size over time.** Against the metric model's own metres (its 8 looks, straight between them) 13 of the 53 keyframes that no head fills were within 10% as the
  pose model joined them (0.60 to 1.16 of it), 10 with the cameras put right by matches alone, and 42 with each view's size held (51 within 20%). The
  walker goes 0.7 to 1.2 m a second all along, where it was 0.3 to 1.5. The track's frames between keyframes had been at 0.45 to 0.65 of the keyframes beside
  them from 11 to 15 s, for two reasons: their depth was fitted to points that hang on a step of half a metre between two keyframes, and their
  windows were laid on what two views agreed on, which there was the man beside. They are now fitted to the two keyframes' own depth and laid on what
  stands: 2% of them are more than 10% off it, in place of 56%. The mesh lies 3.2 cm (90%: 17) from the keyframes it was not made of, in place of 6.6 (44).
  The joins are as they were (4.9 and 5.0 px for the pairs of 30 matches or more that no adjustment was given). On the simulated walk of the table the path is 1.0 cm out
  in place of 1.4 and the stand 3.05 px in place of 3.02; through the empty square the stand is 3.3 px (90%: 12.8) in place of 3.9 (21.6).
- **One gap of that walk stays.** A head fills the lens for a second and the camera looks another way afterwards: of 90 pairs from 2 to 5 s apart
  across it 20 had 15 to 22 matches that one motion explains, but no two of those motions agreed. What lies after it stands to what lies
  before as the pose model has it, and `part` in `capture.json`'s `refined` tells the two apart, for whoever trains on them.
- **The simulated walk with the matches of some of its 16 keyframes, and of the frames beside them, taken away or thinned to a few percent**, 60 ways: 54 were put right,
  3 of them to a path worse than without step 4. The places were 14.9 cm out in the median (RMS) against 21 without step 4 (16.6 without the
  sizes held): 10 cm where all pictures had lost most of their matches, and no better for the frames between where
  a keyframe had lost all of its own, since the frames beside it had lost most of theirs. With every match it is 1.0 cm.
- **What the two halves of the depth fit are worth** (step 4's grids; the drawn points alone, without a mesh, at the stand of the same walk and of the one
  without people): one ratio a view 5.1 and 2.6 px, each view's grid by itself 3.1 and 2.0 px, all grids fitted together 2.3 and 2.0 px.
  On the real walk neighbouring views disagreed by 7.1% with each view's grid by itself and by 1.2% with all fitted together, and places kept
  back lie as near to their depth in both (6.0%; 8.6% as the model gave it).
- **Tried and left out**: the 2,048 strongest keypoints a picture in place of those over ALIKED's own threshold (on the real walk 56 keyframes put
  right in place of 49, by matches of eight times the cost, and cameras no better), and matching the real walk at its full 720 x 960.
- **Time**, 2 CPU cores with nothing else on them: 1.9 s to load the two models, 0.39 s a picture for the keypoints, 0.17 s for each pair (42 for the
  16 keyframes, 212 for the 58), 2 to 4 s for the adjustment of 16 keyframes and about 17 s for that of 58, 2 s for the depth. The matching runs on the GPU where there
  is one, the adjustment always on the processor. Not measured on a GPU. An estimate for the matching of 60 keyframes on an RTX 5070, from
  the authors' figures for these models on older cards: 6 to 9 s. The longest scan has 120 keyframes: a made-up one took 52 s for the adjustment and 35 s for
  the depth on two cores that were busy with something else. The track asks for a small refinement in every window: 3.1 s each on the real walk
  (72 windows) and 4.9 s on the simulated one (55), on the processor.

The share of track frames put right is of scans made with `bundle.STEP_SD` at 20%. The matches taken away 60 ways and the SIFT matches were
measured with scripts that are not in the repository.

Not measured: the refinement on a GPU, and a video longer than 87 s. Nor, with the masks: whether 6 px is the right growth for the person
model's masks (the eval has the free-space test's alone). Trained splats from such captures: [Is it better?](#is-it-better-evalvideoscanheldoutpy)

### What moves (`ingest/videoscan/movers.py`)

A pixel is a mover when views at least `MOVER_GAP_S` (1.0 s: a walker at about 1.4 m/s moves more than their 0.45 m
shoulders) away look straight through the place it puts in the world; `settle.consensus` counts the same (`ahead` against `hit`)
over the nearest views, which are near in time, so a slow walker agrees with them and survives. At least `MOVER_SHARE` (0.5, a
majority) of the views that see the place, and at least `MOVER_MIN_VIEWS` (2, so that one view with a flying pixel cannot
do it), look through it by a margin (`MOVER_BEHIND`, `MOVER_BEHIND_M`), for places nearer than `MOVER_REACH_M`; the mask is opened (`MOVER_OPEN`) and grown by `MOVER_GROW` (2 px at 256 columns, `join.edges`' band). A person who stays the whole
clip is not a mover. The masks are written as `capture/movers/NNNNNN.png` (255 = mover) and `movers_share` in `capture.json` and the scan's
line. Where the folder is missing (a phone's scanner capture, a capture made before) there are no movers and nothing changes.

- `dataset.py`: `lidar.ply`, `far.ply` and the pose check leave out mover pixels; `far.ply` (any capture's) also leaves out depth
  edges (`join.edges >= join.EDGE`), the flying pixels seen as dark streaks.
- `mesh.py`: fusion and the ground's views leave out mover pixels, and so does the held-out check.
- `dataset.py`: the training set masks them out of what Brush learns from (`train/masks/`, [Masks](#the-training-set-ingestsplatdatasetpy)).
- `frames.py`: a picture of `mesh/frames` that saw a mover has `NNNNNN.mover.png` beside it (8-bit grey, 255 = mover, at the size of
  the capture's mover map) and `"mover": "NNNNNN.mover.png"` in its `index.json` entry, for the viewer to leave that frame's colour out
  where the mask is set. No mover pixel, or a capture without `movers/`: neither the file nor the field.

### The live world, the warm models and the timeline

A dropped video shows as a 3D world within seconds and the world grows from there; the viewer's side
is [live](live.md). Three parts make that, and the scan's files and answer are what they were.

**The depth models stay loaded** (`videoscan/warm.py`). A scan used to start a process and load
`DA3-BASE`, then `DA3METRIC-LARGE`: 9.9 s and 19.8 s cold on an RTX 5070. Now
`python ingest/items/poses.py --serve <folder>` loads both once and keeps them, on CUDA where there is
one (about 3 GB together; the card has 12). When both are in it runs each shape of `--warm` once
(below), then prints `ready <device name> <seconds to load> <seconds to warm up>` and answers each line
`<video|metric> <name>`: the pictures in `<folder>/<name>.npy` in, `<folder>/<name>.npz` out
(`poses.answer`, as before), the name back or `error <name> <message>` for a request that fails, which
does not end the server.

**Warm-up.** The first call after a load is the slow one (6.1 s for 6 pictures on the RTX 5070, request
72), and that would be the first frame of the first drop. `--serve <folder> [video model] [--warm
<shapes>]` takes `<shapes>` as `kind:count:WxH` items joined by commas, for example
`video:1:640x360,video:6:640x360,metric:1:640x360` (`poses.shapes`; no spaces, so it needs no quoting on
Windows); each is one inference on `count` blank RGB pictures (`uint8`, zeros) of `W` x `H`, in the order
given, before `ready`. Without `--warm` nothing is run and `warm_s` is 0.0. `poses.py` does not import
`ingest`, so `warm.Depth` passes the shapes it wants (`warm.WARM_SHAPES`): the video model with 1 picture
(the live view's first frame) and with `WINDOW` = 6 (a window of the join), and the metric model with 1.
The size is `SIDE` = 640 on the long side at 16:9, 640 x 360, because that is what `keyframes.grab` hands
the models for a 1080p or 4K video, a screen recording or a phone held across. A 4:3 or an upright video
arrives at a shape that is not warmed here; how much of a first call's cost depends on the shape is not
measured. A warm-up that fails ends the server before it says `ready`, and the client reports state
`failed` as it does for a failed load. `load_s` is the load alone; `warm_s` the warm-up alone.

- `warm.Depth` is its client: `start()` begins loading without waiting; `video(pictures)` and
  `metric(pictures)` wait for ready and answer one request at a time; a child that died is started again
  by the next call; `status()` is `{state: loading|ready|failed|off, device, load_s, warm_s, error}`;
  `last_call_s` is the last call's seconds (not the load it waited for); `close()` ends it.
- The API starts one when it starts (the poses environment must exist) and closes it at shutdown; every
  video job uses it. Where the environment appears later, the desktop app's "3D from video" pack installed while the API
  runs, the API makes it then (`DepthHolder`, once, under a lock: at the next look of a waiting video, or at the next
  video) and a video that waited runs with it; its first frame cannot come before the models are loaded, and its
  clocks start when it is let go ([desktop](desktop.md#gpu-packs)). `GET /health` reports its `status()` as `depth`. `DAYCUBE_DEPTH_WARM=0` keeps the
  API from holding the models: each scan then loads its own, as the command does (while the video is
  read) and lets them go at its end. The command's `--model` is the video model of that child.
- Not measured: a warm call, and the warm-up itself. Once loaded, 6 pictures took 6.1 s on the first,
  warming-up call; no call after it has been timed, and no real model was run for this change (the tests
  use stand-ins). `warm_s` of `/health` is where the warm-up's number will come from, and each scan's
  `model_call_s` (below) the calls after it.

**The first frame, then every window** (`videoscan/live.py`, `convert(..., live=)`). Without `live`
`convert` does exactly what it did. With it:

1. Right after the video's header is read, before it is scanned for motion, frame 0 goes to the video
   model alone and is published as stage `first`: its camera is the identity, its intrinsics and depth
   the model's.
2. After each window of the join, every keyframe so far is published as stage `windows`, in the one
   frame the windows are joined in (the first window's frame and unit), and the first frame's entry
   is dropped. A window never moves a keyframe laid before it, so a keyframe's files are written once.

The files are in `inbox/videos/<id>/live/` beside the uploaded copy and go with it when the job ends:
`<key>.jpg` (the picture the models saw, `SIDE` = 640 px on the long side, JPEG at quality 85: FFmpeg's `-q:v 4`, which quantises as libjpeg's 85 does, a mean luma step of 16.4 against 17.3),
`<key>.f16` (depth along the camera's z, little-endian float16, row-major, 0 where unknown) and
`frames.json`, replaced atomically with a `version` that grows by one on each write. Depth is halved,
every other pixel, while wider than `LIVE_DEPTH_W` = 256: the viewer draws a grid of at most that many
columns. Depth is in the first window's unit, not metres. The routes are in [api](api.md#local-api).

Timing, with the stand-ins (so only the decode and the file writes are real): the first frame is
published 0.25 s after `convert` began on the tests' 8 s walk (256 x 192) and 0.35 s on a 30 s 1080p
clip at 30 fps (median of 7 runs on 2 CPU cores; the video's header, frame 0 decoded and scaled, one
FFmpeg for the JPEG). The upload, the model's call on one picture and any model load come on top.

**The timeline** (`api/jobs.py`, `api/videos.py`, `api/live.py`). A video job's `timeline`, at
`GET /jobs/{id}`, is milliseconds since the POST arrived (the server's `time.monotonic`), a mark once:

| Field | When |
| --- | --- |
| `received_ms` | the body is all on disk |
| `first_live_ms` | frame 0 is published |
| `first_window_ms` | the first window's keyframes are published |
| `complete_ms` | the job is complete (the world filed and the day's search records updated); not set when it fails |
| `first_3d_ms` | the viewer's own measure, from the drop to the first 3D frame drawn (`POST /jobs/{id}/seen`) |
| `device`, `model_call_s` | of the API's models: where they run, and the seconds of the first frame's call |

When the scan ends, whichever way, one line goes to `vault/logs/scans.jsonl`: `at`, `name` (the
upload's safe name), `video_s` (seconds of video) and `keyframes` (null for a scan that failed),
`timeline`, `device` and `status` (`complete` or `failed`). A `first_3d_ms` that arrives after that line
is written is a line of its own: `at`, `job`, `first_3d_ms`.

## What is written

| Path | What |
| --- | --- |
| `vault/derived/splat/<date>/<moment>/train/` | `transforms.json`, `init.ply`, `lidar.ply`, `far.ply`, `masks/` (a capture with movers, painted views); with the track's frames `images/track_*.jpg`, `masks/track_*.png`, `transforms_val.json` (the held-out keyframes) and `build`'s own `transforms.json.keyframes`, `init.ply.keyframes`; with painted views `images/imagined_*.jpg`, `masks/imagined_*.png`, `transforms_val.json` and the set's own files with `.real` after their names; frames removed after training |
| `.../dataset.json` | frames, size, path length, extent, starting points, the check, `masks`; `track`: what `dense.add` put in |
| `.../export/splat.ply` | the trained splat, with view-dependent colour; `export.next/` while Brush writes the next one |
| `.../export/eval_<steps>/` | Brush's renders of the held-out pictures at the last evaluation (a video scan's) |
| `.../brush.log`, `brush-masked.log`, `brush-track.log` | Brush's log; the first try's, where a set was trained again without its masks, or without the track's frames |
| `moments/<id>/splat/lidar.splat` | the preview (32-byte `.splat` records, most visible first) |
| `moments/<id>/splat/scene.splat` | the trained splat for the viewer (without the higher spherical harmonics, and without splats that reach the walked path: the phone passed through that space, and a renderer draws a splat around the camera across the whole view; 5,578 of 3 M on 2026-10-24) |
| `moments/<id>/splat/imagined.splat` | of a training with painted views: the splats no real frame saw ([which](#which-splats-are-imagined-ingestsplatexportpy)); `scene.splat` then holds the rest |
| `moments/<id>/splat/cameras.json` | where the camera was every 3 frames, for following the walk |
| `moments/<id>/mesh/frames/` | the frames that saw the mesh (`000000.jpg`, ... in time order) and their `index.json`, for colouring the mesh in the viewer |
| `moments/<id>/imagined/` | what a model painted where the video saw nothing: `points.bin`, `chase.mp4`, `imagined.json`, `views/` (the painted frames, their masks and cameras, which the training learns from); `scene.json` `imagined` ([imagined-server.md](imagined-server.md)) |
| `moments/<id>/scene.json` `splat` | `status` (`lidar`, `training`, `trained`, `failed`), files, counts, bounds, training figures, error; `depth_by` (`model` for a video scan, absent for a LiDAR scan's) |

- **Importer.** Since 2026-10-25 the importer keeps each scan's `depth/`, `confidence/`,
  `odometry.csv` and `camera_matrix.csv` in `moments/<id>/capture/`, so a scan can be trained
  without its original folder. An older scan's capture is found in `vault/inbox/phone/imported/`,
  matched by the video's name and size, or can be given with `--capture`.
- **Re-import.** Importing the same capture again keeps `splat/` and the `splat` entry.

**Imagined views.** After a video scan, where the painter pack is installed and the depth models run on a GPU, a background job paints what the video never saw and writes `moments/<id>/imagined/` (`points.bin`, `chase.mp4`, `imagined.json`) and the `imagined` entry of `scene.json`. It is kept apart from the world above: [imagined-server.md](imagined-server.md).

## Without a command ([jobs.md](jobs.md))

The capture receiver (`.\capture`) makes the 3D itself, as two jobs:

- **`splat_preview` (CPU).** A scan with its depth and no 3D yet gets its LiDAR preview within a
  minute or two of being imported.
- **`splat_train` (GPU).** The preview leads to training, one scan at a time, while the PC is free:
  no keyboard or mouse input for 10 minutes, or between 01:00 and 07:00.
  - Training waits until Brush is installed (the first `daycube splat` installs it) or
    `DAYCUBE_SPLAT_TRAIN=1` is set. The receiver never downloads a trainer on its own.
  - A depth model's scan (a dropped video: `splat.run.wanted`) is not queued here, nor trained again when its splat holds its
    people: the API's job ([below](#a-dropped-videos-splat-trained-in-the-background)) trains it with the video's settings and gives
    way to a new drop, which this scheduler cannot. Its mesh, items and preview stages run as for any scan. Any other
    caller of `splat_moment` (`daycube scan-video --train`, `daycube splat`) trains a depth model's capture with the same
    settings when it gives none; a LiDAR capture keeps `steps` and Brush's defaults.
  - A failed training is tried once more, then waits for `daycube jobs retry --stage splat_train`.
    The reason is in the moment's `scene.json` and in doctor.

## In the viewer

**On the day's stage.** A visit with a scan shows the scan itself in Place view, in place of the
diorama drawn for every place of its kind (`components/diorama/ScanStage.tsx`):

- **The scene.** The trained splat; else the mesh; else the LiDAR's points. A scan with none of
  them (no depth folder) leaves the visit its diorama.
- **The time.** The camera walks where the phone walked at the timeline's time. Playing or
  scrubbing the day plays the walk. Before the scan it stands at the walk's start, after it at
  the end, and the caption says the timeline is outside the scan.
- **Switching.** **3D scan** and **Diorama**, top left. **Video and scenes** opens the scan's own
  view below. The scan's card in the side panel says **Open in 3D**.
- **One scene at a time.** While the scan's own view is open, the stage lets its scene go, so two
  copies of a 3 M splat scene are never on the GPU at once.

**The scan's own view.** Double-click a scan, or **Open in 3D** on its card:

- **Opening.** With a scene, the scan opens in **3D**, and the recorded video plays in a corner.
- **Following.** The camera follows the walk at the video's time. It stands where the phone was,
  looks where it looked, and stays level whichever way the phone was held.
- **Looking around.** Dragging or scrolling switches to free looking. **Follow the walk** goes back.
- **Choosing a scene.** **Splat** and **LiDAR** switch between the trained scene and the preview
  (**Points**, for a video scan).
  **Video** shows the video full size again.
- **Capture panel.** It says what the scene is, for example "1,391,603 LiDAR points; not trained
  yet", or the splat count, the training minutes and the PSNR on frames it never saw.

**The renderer** is [Spark](https://sparkjs.dev) 2.3 (World Labs, MIT) on the viewer's three.js
0.186. It loads only when a scan opens in 3D.

- **Why not GaussianSplats3D.** GaussianSplats3D 0.4.7 lagged on the 3 M-splat trail. It sorted
  every splat on the CPU each frame without shared memory, and its README says it is no longer in
  active development and recommends Spark.
- **Level of detail.** Spark builds a splat tree in a worker as a scene loads, and draws part of
  it, the nearest finest: at most 2 M splats a frame (`LOD_SPLATS`), fewer on a slower GPU (below).
  Scenes under 500,000 splats are drawn whole: Spark 2.3's tree builder fails on some tiny ones,
  and if it fails on a large one the view draws every splat instead.
- **Centres in float32** (`extSplats`). In float16, centres 100 m from the origin fall on a grid of
  6–12 cm.
- **Fill rate.** No MSAA, and at most 1.25 device pixels per CSS pixel (fewer on a slower GPU).
- **The camera every frame.** Following, the view reads the time each frame: the video's
  `currentTime` in the scan's own view, and on the day's stage the playhead carried on between the
  app's 10 Hz ticks, as the diorama's walker does. Before, the camera moved only when the time
  arrived: 10 times a second with the day playing, about 4 with the video (`timeupdate`).
- **The walk at its own speed.** While the stage shows a scan, playback crosses the scan's span at
  real time × the speed (1×, 4×, 12×), and stops at its start rather than jumping over it. At the
  day's pace the 10 s test scan went by in two frames.
- **At rest when still.** Frames are drawn only for 600 ms after the camera, the time, the size or
  Spark's sort and detail last changed, and every frame while the scene loads.
- **Fewer splats on a slower GPU** (`lib/splatBudget.ts`). On 2026-10-26 Edge on the PC drew the
  3 M-splat trail with the Ryzen's integrated Radeon, not the NVIDIA GPU: on a laptop with two GPUs,
  Windows gives a browser the integrated one unless its graphics setting says High performance.
  - **The start.** The view reads the GPU's name from WebGL. A discrete GPU starts at 2 M splats
    and 1.25 device pixels per CSS pixel; an unknown one at 1 M and 1.25; an integrated one at
    500,000 and 1; software rendering at 300,000 and 1. The pixels stay as they start: changing
    them reallocates every render target, which took 7.8 s of the main thread when an earlier
    version changed them as it went.
  - **The frame time.** Each drawn frame's GPU time comes from a timer query
    (`EXT_disjoint_timer_query_webgl2`) where the browser has one, else from the interval between
    frames drawn back to back. Every half second the median proposes a budget:
    - **Cut** over 8.75 ms (timed) or 40 ms (intervals): toward the share that fits, at most by
      half, to no fewer than 200,000 splats.
    - **Raise** under 4.2 ms (timed) or 20 ms (intervals): by a fifth, by timer up to 2 M, by
      interval only as far as the start.
    - **Taken** only when the next half second proposes the same direction. Each change has Spark
      choose its splats again and upload their indices: 8 MB at 2 M splats.
    - **No drawing.** A change does not draw a frame itself, so the view still rests when still.
    - **Only splats move**, and only for a scene drawn through a splat tree.
  - **Stalls, without a timer.** A GPU far behind blocks the page in WebGL calls for seconds at a
    time, so that hardly two frames are drawn back to back. A long task over 100 ms within a second
    of a drawn frame cuts the budget at once. With a timer the timer decides: a long task can also
    be Spark uploading, which the GPU's frame time does not show.
  - **The corner** says what draws, unless it is a discrete GPU at the full budget: for example
    "Integrated GPU · 0.50 M splats a frame". Its tooltip names the GPU and says where Windows sets
    a browser to High performance.
  - **The splat count.** It comes from the splat tree. Once the tree is built, Spark empties the
    base set, which then reads 0.

### Measuring on the GPU

The end-to-end tests draw in software (about 8 frames a second), so they check behaviour, not
speed. `check-3d.cmd` on the PC runs `scripts/profile-splat.mjs` twice:

- with the NVIDIA GPU: Edge started with `--force_high_performance_gpu`, Chromium's switch for
  the discrete GPU on a laptop with two (the same as `edge://flags/#force-high-performance-gpu`)
- with the GPU Windows gives Edge by default, as a browser opened by hand gets it
  (`--gpu default --label splat-igpu`)

Each run starts its own viewer on port 3100 (and its own API on 7711 when none answers on 7701)
and opens the day's scan in headed Edge. Frames come at the display's refresh, as in a browser
opened by hand, and the refresh is measured first (rAF for a second before the scan opens). It
measures:

- **Following.** 10 s of the day playing over the scan at 4×:
  - each drawn frame's GPU time (or interval)
  - frames drawn per second
  - the rAF intervals, and the share later than 1.5 refreshes
  - the camera's step each frame
- **Orbiting.** 5 s of dragging. Each move waits for the page, so a stalled one gets fewer.
- **At rest.** Frames drawn in the second after 1.5 s of stillness (Spark still settling), and in
  the second after 3 s (the check).
- **The budget.** Where it stood when the scene was ready, and where each phase left it.
- **The main thread.** Its CPU profile and the functions with the most self time. "(program)" is
  native code: a page waiting on the GPU spends its stalls there. Buttons get click events, and
  every wait allows 3 minutes, so a GPU that stalls for seconds still gets measured.

It writes `vault/logs/splat-perf-<label>.json` and `vault/logs/splat-cpu-<label>.cpuprofile`
(DevTools › Performance › Load profile). It passes when:

- the browser drew with the NVIDIA GPU (with `--gpu high`)
- following, each drawn frame's GPU time has p95 ≤ 8.3 ms (where the browser has no GPU timer,
  the interval between frames drawn back to back)
- following, the rAF intervals have p95 ≤ 1.5 refreshes and p99 ≤ 3 refreshes
- there is no long task over 50 ms
- no frames are drawn in the second after 3 s of stillness

`--unthrottled` (`--disable-frame-rate-limit --disable-gpu-vsync`) lets rAF run ahead of the GPU
instead. The first two measurements used it, and it measured the queue, not drawing.

**Measurements on 2026-10-26, all unthrottled:**

- **Run 1** (6ecac86, before the budget):
  - Edge drew with `AMD Radeon(TM) Graphics (0x13C0)`.
  - Following and orbiting, the page stalled for 1.5–3.4 s, and once for 87 s.
  - It rested when still.
- **Run 2, RTX 5070** (17580e9, `--force_high_performance_gpu`):
  - 2 M splats took 1.9 ms of GPU time a frame.
  - The page still stalled for 1.7 s and 11.7 s.
  - Main-thread self time:
    - 13.4 s in `texSubImage2D`, from Spark's `updateLodInstances → updateLodIndices`: the splat
      indices uploaded whole each time the splat tree's choice changes.
    - 7.8 s in `setSize`, from that version's budget changing the pixel ratio.
  - Its budget fell to 200,000 and never rested (3,625 frames a second). Each cut or raise caused
    more uploads and more frames.
- **Run 2, integrated Radeon:** 47.9 s to load, then a 99.6 s wait inside one WebGL call
  (`uniformMatrix3fv`). Orbiting had queued 5,572 frames a second, so the GPU process fell that far
  behind.

**What changed after run 2:**

- the pixels stay as they start
- a budget change does not draw
- with a timer, long tasks no longer cut
- a change waits for two measurements that agree
- frames come at the refresh

**Run 3** (53b1e57, 13:08, at the display refresh):

| | RTX 5070 (forced) | Integrated Radeon (Windows' default) |
| --- | --- | --- |
| Refresh | 5.0 ms (200 Hz) | 3.6 ms |
| Load | 7 s | 7 s |
| Budget | 2 M splats, 1.25 px, held | 500,000 → 200,000, 1 px |
| Following: drawn fps | 218 | 29 |
| Following: GPU ms p50 / p95 | 2.31 / 2.55 | 33.6 / 39.7 |
| Following: rAF ms p95 / p99 | 5.2 / 5.4 | 42.9 / 75 |
| Following: frames late | 0% | 97% |
| Orbiting: drawn fps, GPU ms p95 | 219, 2.22 | 32, 47.6 |
| Long tasks | none | none |
| Frames in the second after 1.5 s still | 35 | 0 |
| Camera's largest step / median | 2.93 | 2.43 |

- **The RTX 5070 passes every check** except rest at 1.5 s. Spark was still settling then, so the
  check now counts the second after 3 s.
- **The integrated GPU has no stalls now**, but at 200,000 splats a frame still takes 34 ms of GPU
  time: about 30 frames a second is all it gives.
- The browser therefore has to draw with the NVIDIA GPU, which is the browser's Windows graphics
  setting (High performance) or `edge://flags/#force-high-performance-gpu`.

In software rendering here, a frame of the 600,000-splat test scene takes about 8 s even at the
floor.

## Tests

- `services/ingest/tests/test_splat.py` uses a scan ray-cast from a textured ground and a recessed
  wall. It checks:
  - the training set, with OpenGL poses and the points on the surfaces they came from
  - that the check refuses the mirrored convention
  - the heading
  - the `.splat` records
  - the whole run on a moment with a stand-in for Brush (preview, then trained; survives
    re-import; a failed training keeps the preview and says why)
  - reading Brush's log
  - the masks: a picture with movers has one, named by the picture's stem in `masks/`, the movers grown by `MASK_GROW`, 0 where they
    are; a picture without has none, nor a capture without movers; the PNG reads back through FFmpeg
- `services/ingest/tests/test_splat_job.py` (the API's training, Brush a stand-in script) also checks: the stamp (`masked`,
  `masked_share`, the masks Brush was given); a stand-in that fails on a masked set before its first evaluation, trained again without
  the masks (`masked: false`, the warning, `brush-masked.log`) and one that fails after it, not tried again; a training again that
  fails leaves the last `scene.splat` and `export/splat.ply` byte for byte; at the start, only the stale scan is queued again, after the
  models load, once, behind a painting and another scan's first training, and nothing without models or on a processor; `splat_stale`
  on the moment; the lifespan starting it; a training again refused before it writes the scene (its capture, `Busy`) recorded as
  failed, not queued at the next start and still possible to ask for; the swap tried again while a fake `os.replace` refuses it,
  given up after its wait with the old file intact, and a training whose swap is refused throughout ending `failed`; the order
  scan, track, painting, training, and a training again behind every job
- `services/ingest/tests/test_splat_dense.py` (the track's frames; a synthetic hall whose pictures carry their own number, Brush a
  stand-in that keeps the set it is given) checks: how many and which frames; each picture is the video's at exactly the track's time,
  at the training's size; cameras against the true ones; the same keyframes held out and no track frame within the gap; masks; starting
  points on the hall's surfaces and none where one view alone measured something; a badly laid frame left out; the set without a
  track, and after `drop`, byte for byte `build`'s; the scene's fields and the score without the people; a set Brush fails on, and a
  track that cannot be read, trained on the keyframes alone; the training again, once
- `services/ingest/tests/test_eval_heldout.py`: the scorer's drawing against a splat worked out by hand and a plain loop over Brush's
  rule, its SSIM against the number in Brush's own test, the split and the masks
- `services/ingest/tests/test_imagined_training.py` (painted views, with `TRAIN_ON_IMAGINED` on; Brush a stand-in that places its splats where the test asks and
  keeps the set it was given) checks: the painted views in the set with their own intrinsics and poses, their masks and pictures,
  one for each real frame trained on, spread through the clip, their points in `init.ply`; Brush's split, written in the test as its
  source has it, holding out exactly the real frames it holds out without them; `drop_imagined` giving back `build`'s set byte for
  byte; the token `"opencv"` turned, and anything else refused with what it found, and none added for it or a layer without
  views; `export.real` on a frame and a wall (at its trusted depth within the bound; behind it, in front of it, behind the
  camera, out of the picture; the sky's untrusted pixels past the reach, beyond and before their depth; behind a silhouette and
  where there is no depth, within the reach and past it; a mover left out; a second frame); the two files, and no imagined file
  where none is imagined; a whole training with a layer (the held-out frames real and asked, the entry, `imagined_views`, the
  ground ahead, the ground only a held-out frame sees and the sky real and the one behind the start imagined, `GET /moment/{id}`
  and the vault's route serving it), then without the layer (one file, the last `imagined.splat` gone); a training whose splats
  are all real (no entry, the last file gone) and one with no real frame's depth map (no painted views, said); a set
  Brush fails on early trained without masks or painted views; the training again of a splat trained before the views were kept,
  once; a painting that gives way to a video still before its moment's training
- `services/ingest/tests/test_ground.py` walks the same scene as a depth model's capture and checks
  the ground plane (`ingest/splat/ground.py`):
  - the level: a noisy floor's height, with a table above the lowest camera, a ceiling and a steep
    slope left out
  - a floor the model is unsure of over a stretch of the walk: the fusion has the hole, the plane
    fills it (and a cell more at each end), nowhere the frames saw is left open, and no cell lies
    whole over the floor the mesh has
  - not added: a box standing in that stretch (confirmed or not), ground the model gave no depth for,
    ground behind a surface the mesh has, ground seen only from far away
  - a scanner's mesh gets no plane; `mesh.ground` in the entry and the log line
- `apps/viewer/e2e/phone.spec.ts` checks:
  - on the day: a visit with a scan shows it on the stage, the camera at the walk's start before
    the scan and at its end after it, switching to the diorama and back; a scan with no scene
    keeps the diorama
  - the 3D view opens by default
  - the camera stands where the phone was at the video's time
  - dragging switches to looking around, and following resumes
  - the tests' software rendering is named in the view's corner
- `apps/viewer/e2e/splat-budget.spec.ts` checks `lib/splatBudget.ts`:
  - the GPU's kind from ten renderer strings: Radeon integrated and RX, GeForce, Arc, UHD,
    SwiftShader, Apple
  - the budget's walk down on the integrated Radeon: splats to 200,000 at most halving a step,
    then no further; pixels never change
  - a discrete GPU cut to 1.15 M at 12 ms, held at 6, raised at 3
  - frame intervals:
    - at 8 fps on a scene drawn whole: nothing changes
    - a 60 Hz refresh: nothing changes
    - on a splat tree: cut when slow, raised only as far as the start
  - a scene smaller than the budget cut from what is drawn
- `apps/viewer/e2e/scene-lifecycle.spec.ts` (the PC session's): a failed or closed load releases
  its renderer once and draws nothing more, with the GPU timer and long-task observer in the same
  `SceneResources`
- `services/ingest/tests/test_videoscan.py` converts a walk through a procedural hall, with stand-ins
  for the two models that answer with the true cameras and depth, window by window, each in a frame
  and a unit of its own. It checks:
  - the capture against the truth: the path in metres after a rigid fit with no scale, up, and
    depth where the capture trusts it; sky is not trusted
  - that the scan pipeline's pose check passes on it, and what `capture.json` says
  - a video held upright, a camera that does not move (refused before a model runs), and keyframes
    spaced by motion
  - the steps told, in order, with the depth windows done out of all of them, and without `Starting the depth
    models` for models that were ready before the scan began
  - the two models loaded once for a scan and let go after it, or the loaded ones it is given left loaded, and
    the moment the scan becomes ("Video scan", its depth "estimated by" the model, `depth_by` in its `splat`
    and `mesh` entries)
  - `poses.py --serve` with stand-ins for the Depth Anything 3 package and torch, run as `__main__`: the
    `ready` line (a GPU's name, or `cpu`, the seconds to load and to warm up), both models answering by
    their key, an error line for a request that fails, the video model the command names, the warm-up's
    inferences (video 1, video 6, metric 1, blank `uint8` pictures of the size asked) arriving in order and
    before `ready`, none without `--warm`, a warm-up that fails and an argument that is not a shape
  - the live view: the first frame published before the video is scanned for motion, each window's keyframes
    after it (versions growing by one, the first frame's entry gone, files written once), the depth files'
    size and type, a depth wider than the grid halved, and a write that fails tried again by the next
- `services/ingest/tests/test_warm.py` runs `warm.Depth` against a stand-in server script: start does not
  wait, calls do, one request at a time, a killed child started again, a failed request and a failed load
  said, close, the command line the child gets (the shapes it is to warm up on) and `warm_s` in `status()`
- `services/ingest/tests/test_api_videos.py` drops videos on `POST /videos` with a stand-in for the scan (no
  model runs). It checks:
  - the job's messages (the step the scan is at, and no line meant for a terminal), its `pct` only for a
    step with a count, its result, the bytes and modified time the scan was handed, the day's search
    records brought up to date, and the copy gone afterwards
  - the live routes while the scan runs (the frames, a picture, a depth map, no name `frames.json` does not
    list), the timeline's fields growing in order, `seen` before and after the scan's end, the line in
    `logs/scans.jsonl` and the second one, `/health`'s `depth`, and the models started and closed with a warm API
  - a scan that fails: its own sentence when it is meant for people, else a plain one with the error logged,
    and the copy gone
  - names that try to leave the inbox, no token, an upload over the limit, a full job registry
  - a second video waits as `queued` until the first ends, and they run in the order dropped
- `apps/viewer/e2e/video-drop.spec.ts` answers the API itself and checks the window's drop:
  - the overlay while a file (not a dragged sentence) is over the window, and a file that is no video let go
  - the upload (the file as the body, its name and time) and the chip following the job's messages
  - on completion the day opens on the scan's place with its world on the stage; a failure keeps its chip
    until dismissed; a drop that cannot be sent says why
- `services/ingest/tests/test_eval_behind.py` checks the scorer of the simulated walk
  (`eval/videoscan/behind.py` and `ingest/splat/anyview.py`) on what runs without Blender or a depth model:
  - the similarity fitted on what the cameras saw: a known scale, turn and shift, recovered through
    outliers
  - a keyframe matched to the walk's picture it was cut from, in order, and to the capture's depth map
    at its camera
  - a pixel drawn where the truth is sky counts as wrong
  - the scan drawn from a floor and one frame: the frame's own pose gives its picture back, and a view
    from above draws nothing the frame did not see
- `scripts/scan-wording.test.mjs` (`npm run test:viewer:unit`) checks the viewer's wording for a scan
  point preview: a LiDAR scan's, character for character, and a depth model's ("depth-model points",
  the **Points** tab).
