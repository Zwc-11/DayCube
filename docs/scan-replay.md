# The replay of a scan's track

Near the phone's place, a scan's **Live** ([live.md](live.md)) draws the video's own photographs from the camera you hold: a step to the side, up or back, and the place and the people in it are still
the video's pixels at the playing time. Farther off, or without it, Live is the track's sheet or its splats, as it is described there.

It is image-based rendering, not a model: a photograph, its depth and its camera are drawn from another camera, and the ones beside it in time fill what it hides. Nothing is made up, so what no
photograph near the time saw stays open, and the memory layer shows there. The idea and the first numbers (three photographs a side, the votes and their tolerances) are an earlier experiment's.

It was measured and tested in a browser that draws on the processor. It has not run on a graphics card yet.

## What the server makes

`services/ingest/ingest/splat/replay.py`, as the last step of a scan's track job ("Making its photographs ready k of N"). numpy and FFmpeg, no model. It runs after the scan is usable, gives way to a dropped video between two
frames (the job then goes on with the replay alone, the track being made), and is worked on 128 frames at a time, so that a long video takes no more memory than a short one. If it fails, the log says so in one line, Live is what it is
without, and `scene.json` keeps `{"track": ..., "failed": true}`: it is not tried again for that track. A new track makes the old replay void. The old folder goes once `scene.json` names the new one.

Only a track whose cameras were put right between the keyframes has one (`refined` frames in `track/frames.json`), as it was measured with those. An older scan stays as it is. A scan whose track could have a replay and has none is given it when
the viewer opens it (`POST /moment/{id}/replay`, [api.md](api.md)), and shows it the next time it is opened, so that nothing changes under a person who looks.

`scene.json` gets an entry, `replay`, and the moment a folder named by its content:

| File | What it is |
| --- | --- |
| `replay/<revision>/gridNNN.png` | Pages of tiles, `columns` frames to a row and at most `rows` rows. A frame has two tiles of `width` x `height` samples side by side: the still world, and to its right the pieces. Red and green are the depth along the camera's axis in millimetres (red the high byte), blue the flags |
| `replay/<revision>/matte/NNNNNN.png` | One grey picture a photograph, at its size: how much of each pixel is a piece's |

The entry has `version`, `track` (the hash of the `track/frames.json` it was made from), `width`, `height`, `columns`, `rows`, `frames`, `pages`, `mattes`, `bytes` and `seconds`. The photographs and their
cameras are the track's own and are not copied.

The still world's flags are 1 measured (the track's own depth), 2 confirmed, 4 moves and has no plane, 8 behind a piece.

- **Far depth.** The track leaves out what is past the scan's reach. The two nearest keyframes have it, and their depth is carried into the frame's camera. What is still unknown takes its surroundings'.
- **Votes.** A sample is confirmed when more of its four neighbours in time agree with it, in depth and in colour, than see through it.
- **Pieces** (`splat/pieces.py`). A depth model tears a person near the lens: an arm, a coat and the gap between them are steps, and from the side they come apart. So each thing that moves lies on one
  plane, the one that fits its depth: a named one (`track/objects.json`) is one piece, and of the rest each connected part, in two where its depth has a gap. The scan's mask is coarse and drawn wider than the
  person, so a guided filter (He, Sun and Tang, *Guided Image Filtering*, ECCV 2010) lays its edge on the photograph's own. Behind a piece the still world's depth goes on from its surroundings.
- **Steady.** The depth model's distance of somebody near the lens jumps from picture to picture, and from the side they would jump out of the view and back. Each piece is followed through the pictures by what
  it covers, and put where the line through its distances one second before and after says. On the real walk 33 of the large pieces' 207 steps from picture to picture jumped by more than a quarter, and 8 do after it (76 and 16 of 220 on a scan of it whose size was not held over time).

## What the viewer draws

`lib/replay.ts` says which photographs a time takes; `components/live/ReplayLayer.tsx` draws them, in the mesh view and over a trained splat.

- Three photographs on each side of the time, none farther than 0.35 s. Each side is drawn into a target of its own, the nearest in time first and the others in its holes, and only where they are confirmed. Where
  both sides have a confirmed surface and agree, one fades into the other, so the still world does not step.
- **The present stays the present.** What moves is taken from the photograph nearest in time alone, so nobody is drawn at two times. With **Figures** on, no photograph shows a person.
- A triangle over a depth step is left out where the camera sees it wider than the photograph did (`STREAK`): that is a streak from a thing to what is behind it. Where the depth of the finished picture
  steps, a pixel is mixed with its neighbours over half a sample of the grid, so that an edge is not a stair.
- At most ten photographs, their mattes and three pages are in memory.
- **Photos**, beside **Figures**, turns it off and on, and is remembered. Off is Live as it was. So is a scan whose files are missing or are another track's, and a view whose graphics card refuses the
  replay's programs or targets: the track's sheet leaves the present to the replay only once a frame of it was drawn.
- With **History** above 0 the sheets of the frames before the present are drawn too, and the present is the replay's alone, so that nobody is drawn by both.

**Where Live opens.** A scan with a replay opens Live at the stand **Phone**: half a metre behind the phone, on its path without the shake of the hand (`lib/meshStand.ts`). **Camera**, **Behind** and
**Above** are as they were, one click away, and the stand last picked in such a scan is the one the next opens at (`lib/useStand.ts`). A scan without a replay opens Behind, as before.

**How far.** Over the mesh the replay is shown up to `REACH_M`, 8.1 m from the phone's place at the time, the farthest place measured. Beyond it Live is the track's sheet: a cut, not a fade, or a person would be seen twice.

**Over a trained splat** the replay is drawn at the stands Phone and Camera, up to `SPLAT_REACH_M`, 2 m from the phone's place, the farthest from the path that people were scored there. What moves is the photographs', since the splat is trained without it, and so is
what the splat leaves open: their still world is drawn behind the splats too. The still place itself is the photographs' on the phone's path (`STILL_FULL_M`, 0.6 m) and the splat's from 1 m on (`STILL_GONE_M`). Behind and Above, Live is the present's
splats over the place, as without a replay ([live.md](live.md), "Present splats"). The measurements behind that are below, and they are few: six pictures of one walk, and one simulated walk.

## Measured

2026-12-23, in the viewer itself (Chromium, software rendering). "Today" is Live's mesh view before the replay, on the cameras that scans had then; "today, new cameras" the same view on the cameras
the replay was scored with, so the difference to the last column is the replay's own. Holes count as black. LPIPS is AlexNet's, lower is better.

**On the path of a real walk** (23.5 s, portrait, indoors, many people): 23 track pictures, each left out of the track with the ones 0.1 s to either side, drawn from the others. Means:

| | Covered | PSNR | LPIPS | PSNR, people | LPIPS, people | PSNR, still | LPIPS, still |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Today | 86.4 % | 13.6 dB | 0.444 | 12.0 | 0.509 | 14.3 | 0.392 |
| Today, new cameras | 89.3 % | 14.2 dB | 0.406 | 12.0 | 0.491 | 15.7 | 0.333 |
| Replay | 97.6 % | 17.8 dB | 0.313 | 14.2 | 0.412 | 20.6 | 0.239 |

The new cameras are those of a scan whose size is held over time ([splat.md](splat.md), "One size"). In each of the 23 pictures the replay has a lower LPIPS than today and does not cover less; its PSNR is lower in 2. Against today's view on the
new cameras its LPIPS is worse in 1, its PSNR in 1, and it covers less in 1 (by under a hundredth). On a scan before that one, whose cameras were in fewer parts but whose size was not held, the replay had 17.8 dB and 0.321, and 0.1 dB more on people.

What the pieces do was measured on an earlier scan still, the same pictures: without them 17.6 dB and LPIPS 0.336, people 0.454; with them 17.6 and 0.325, people 0.426. They cost 0.5 dB on still pixels: a person taken from a picture 0.2 s
away is whole, and stands whole in the wrong place.

**Beside the path of the simulated walk** (20 s, 640 x 360), against what the simulator truly shows there, 8 moments at each place:

| Camera, from the phone's place | Covered: today / new cameras / replay | LPIPS: today / new cameras / replay |
| --- | --- | --- |
| On it | 84 / 91 / 99 % | 0.445 / 0.303 / 0.202 |
| 0.3 m to the side | 84 / 90 / 98 % | 0.452 / 0.319 / 0.244 |
| 0.6 m to the side | 83 / 89 / 96 % | 0.465 / 0.350 / 0.294 |
| 1 m to the side | 81 / 87 / 94 % | 0.490 / 0.399 / 0.351 |
| 2 m to the side | 73 / 80 / 87 % | 0.580 / 0.511 / 0.481 |
| 0.3 m up | 80 / 87 / 96 % | 0.486 / 0.349 / 0.273 |
| 1 m up | 71 / 80 / 89 % | 0.554 / 0.445 / 0.395 |
| 0.5 m back | 83 / 90 / 99 % | 0.446 / 0.305 / 0.184 |
| 1 m back | 82 / 89 / 97 % | 0.466 / 0.350 / 0.250 |
| 2 m back | 78 / 85 / 92 % | 0.513 / 0.420 / 0.355 |
| Behind, 3.4 m off (a scan 16 m long) | 70 / 76 / 82 % | 0.566 / 0.485 / 0.450 |
| Above, 4 m off (the same) | 79 / 83 / 83 % | 0.598 / 0.551 / 0.542 |
| Behind, 6.7 m off (this scan's own) | 53 / 61 / 67 % | 0.663 / 0.594 / 0.570 |
| Above, 8 m off (this scan's own) | 66 / 69 / 70 % | 0.688 / 0.637 / 0.634 |

Up to 2 m and Behind the replay is better than either in every one of the views, on both numbers. From Above it is better on the mean alone, in 13 of 16 views, and by little.

**Against a trained splat**, still pixels alone, the replay laid over the splat so that its holes are the splat's:

| | Splat: PSNR, LPIPS | Replay over it: PSNR, LPIPS |
| --- | --- | --- |
| Real walk, on the path (6 pictures that the training and the replay both left out; an earlier scan of it) | 19.2 dB, 0.327 | 18.2 dB, 0.305 |
| Simulated walk, on the path | 25.2 dB, 0.054 | 20.8 dB, 0.093 |
| ... 1 m to the side | 20.2 dB, 0.153 | 17.2 dB, 0.192 |
| ... 2 m back | 19.8 dB, 0.158 | 18.6 dB, 0.191 |
| ... Behind, 6.7 m off | 15.6 dB, 0.373 | 15.0 dB, 0.403 |

On the simulated walk the splat's still place is better at each of these. On the real one each is better by one number; the photographs are taken there because a splat's floaters show in motion, which is a choice and not a measurement. The people are not in
the splat: over them the replay has LPIPS 0.16 to 0.52 against its 0.58 to 0.67 up to 2 m off, and 0.51 against 0.63 on the real pictures. What was not measured: Live's own splats of the present
([live.md](live.md), "Present splats"), which the replay takes the place of on the path.

**Cost.** To make, on two processor cores, no GPU: 40 s, 20 MB on disk and 390 MB of memory for the 236 frames of the real walk; 153 s, 80 MB and 470 MB for that walk four times over (944 frames). To draw, in software rendering
on the small test track: a median frame of 46.2 ms with it and 28.9 ms without. On a graphics card it was not measured.

## What it does not do

- What nothing filmed stays open: beside somebody near the lens there is a gap the shape of what they hid, filled by the memory layer or the soft backdrop behind it, and a person cut by the picture's edge is cut there.
- A person is flat. From more than a step aside that shows.
- What moves but is not in the scan's mask is not a piece, and can still tear.

## The experiment before it

A replay of a prepared scan was made first on the world branch (November and December 2026, `git show c7ac624:docs/scan-replay.md`): at most 80 photographs a scan, from the keyframes alone, made by hand with
`daycube replay`. The votes above, their tolerances and the two-sided drawing are its. This replay took its place, so that there is one, and its code is in the history alone (`splat/replay.py`, `ReplayView.tsx`,
`lib/replayPolicy.ts` and `eval/benchmark_scan_replay.py` at `c7ac624`).

It measured, on one real walk of 58 photographs in 23.5 s: 12 of them left out and drawn from the other 46, medians, missing pixels black, 432 x 576:

| Method | Covered | Mean absolute error, of 255 | PSNR |
| --- | --- | --- | --- |
| The photograph nearest in time, copied | 100 % | 40.4 | 12.63 dB |
| The same, reprojected | 73.4 % | 43.8 | 11.49 dB |
| That replay | 89.3 % | 32.5 | 13.27 dB |

Those pictures lie farther from their neighbours than this page's (0.4 s and not 0.1), so the two tables cannot be compared.

Two things it had and this one does not: a camera that rose only as far as the depth held (1.4 cm in the median on that walk, 24 cm at most; the stands Behind and Above are fixed instead), and a drawing from the
photographs before the time alone, or with half a second after it, to try what a live view could show. The live world has the second for itself ([live-preview](live-preview.md), **Buffered**).
