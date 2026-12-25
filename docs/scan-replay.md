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

Only a track whose frames say whether their cameras were put right (`refined` in `track/frames.json`, true or false) has one: every track since there are replays, also where the cameras could not be put right
(measured below). A track of before says neither, and that scan stays as it is. A scan whose track could have a replay and has none is given it when the viewer opens it (`POST /moment/{id}/replay`, [api.md](api.md)), and shows it the next time it is opened, so that nothing changes under a person who looks.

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
- **From any time.** The place stands still. The holes those photographs leave in it are filled by up to six others of the scan, whatever their time (`lib/fillers.ts`): first the one from a second or more before the time and
  the one from after it whose look is most like this view's, since somebody who hides a thing has mostly gone on by then, and after them each that adds the most to what is seen. Only what does not move is taken from
  them, only what other photographs confirm or what is past the track's reach and far (a far wall, the sky), and nothing that would be drawn more than ten times wider, in area, than in the photograph: that is a blur or a row of splinters.
  They are chosen again after 15 cm, 5 degrees or half a second, and a new choice is drawn once all of it is on the card. Where they have nothing the mesh shows, and where that has nothing, the backdrop. Not over a
  trained splat: it has the place itself.
- Of each photograph the card is given its picture, its matte and its own tiles, cut from a page that is decoded once: a quarter of a megabyte and not a page's sixteen. At most 22 photographs and six decoded pages
  are in memory.
- **Photos**, beside **Figures**, turns it off and on, and is remembered. Off is Live as it was. So is a scan whose files are missing or are another track's, and a view whose graphics card refuses the
  replay's programs or targets: the track's sheet leaves the present to the replay only once a frame of it was drawn.
- With **History** above 0 the sheets of the frames before the present are drawn too, and the present is the replay's alone, so that nobody is drawn by both.

**Where Live opens.** A scan with a replay opens Live at the stand **Phone**: half a metre behind the phone, on its path without the shake of the hand (`lib/meshStand.ts`). At this stand the view is no wider, up and down, than the photographs (`standLens`): the view's own field, 80
degrees, is wider than a video held level (55 to 67), and showed over and under it what the phone never filmed while it stood still. **Camera**, **Behind** and
**Above** are as they were, one click away, and the stand last picked in such a scan is the one the next opens at (`lib/useStand.ts`). A scan without a replay opens Behind, as before.

**How far.** Over the mesh the replay is shown up to `REACH_M`, 8.1 m from the phone's place at the time, the farthest place measured. Beyond it Live is the track's sheet: a cut, not a fade, or a person would be seen twice.

**Over a trained splat** the replay is drawn at the stands Phone and Camera, up to `SPLAT_REACH_M`, 2 m from the phone's place, the farthest from the path that people were scored there. What moves is the photographs', since the splat is trained without it, and so is
what the splat leaves open: their still world is drawn behind the splats too. The still place itself is the photographs' on the phone's path (`STILL_FULL_M`, 0.6 m) and the splat's from 1 m on (`STILL_GONE_M`). Behind and Above, Live is the present's
splats over the place, as without a replay ([live.md](live.md), "Present splats"). The measurements behind that are below, and they are few: six pictures of one walk, and one simulated walk.

## Walk

**Walk**, beside the stands in the dialog of a scan with a replay (not on the day's stage, whose time is the day's), puts a person in it: W, A, S and D or the arrows go over the ground at 1.4 m/s, a comfortable walk, and with Shift at 2.5, as fast as people walk (the means of
230 adults: Bohannon, *Age and Ageing* 26:15, 1997, [doi:10.1093/ageing/26.1.15](https://doi.org/10.1093/ageing/26.1.15)). The mouse turns the look: the page holds it (pointer lock), and where a browser does not let it, a drag does. On a screen that is
touched one finger looks and a stick walks. The space bar stops the time and starts it. Escape, or the button, leaves, and the camera is back at the stand it came from. `components/live/WalkLayer.tsx` reads all of that,
`lib/walk.ts` has the steps.
A walk begins without the figures, among the people as they were filmed; **Figures** brings them for that walk alone, and the stands keep theirs.

- **Time** is the video's. It goes on wherever the person is, and round and round; when they leave, the video is paused if it was.
- **The eye** is as high over the scan's ground (`mesh.ground`) as the phone was held, in the median. The ground is one level plane, so where the phone's path climbs or falls by more than a hand does (0.25 m), the
  eye does too, there and beside it.
- **Walls.** The mesh stops the walker at half a person's width, and is walked along. A cell of 10 cm stands in the way where the mesh is at three or more levels of 15 cm between 35 cm over the ground and the eye
  (`lib/solid.ts`): a wall, and not a kerb, a table's edge or a speck. Where the phone went is free. What the scan did not see does not stop anybody.
- **What is drawn.** Within a metre of the phone's place at the time it is what Live shows there. Farther off the place is the photographs of any time that look the walker's way, and what moves is the one's at the
  time, on its planes. The rest is the mesh and the backdrop.
- **How far.** `reach(position, heading)` (`lib/reach.ts`) says from 0 to 1 how well the picture holds: whole to 1 m from the nearest photograph's place, where it still scores better than Live did on the path before
  there were replays (below), none at 6.7 m, where a third of it is missing, and by the share of the view's width that a photograph looked at. On the way out the pace falls with it, to nothing at 6.7 m; on the way back
  it is whole. Under 0.35 the view says that little was filmed there. Views that a model painted count as photographs.
- **Keys.** The walk's are read before the page's own (Escape closes a dialog, the space bar plays the day), and not while a person types, holds Ctrl, Alt or Cmd (Ctrl K asks, Ctrl Alt P pauses the capture), or has another dialog over the scan's.
  A slider or a player that has the focus keeps the arrows and the space bar.

## Painted pages

`scene.json`'s `replay` may have `painted`: views of the place that a model painted where nothing was filmed. Nothing makes them yet; the viewer draws them if they are there. The entry has the replay's `version`, `width`,
`height`, `columns`, `rows`, `frames` and `pages`, `mattes` if something painted moves, and two of its own:

| Field | What it is |
| --- | --- |
| `model` | The model that painted them |
| `views` | `replay/painted/.../views.json`: the painted views in the pages' order, in the form of `track/frames.json` (`frames`, each with `key`, `t`, `K`, `c2w` and `image`), their pictures beside it |

All its files are under `replay/painted/`. The pages' flags mean what the replay's do: of a view that is not the first choice only samples flagged confirmed, or not measured at all, are drawn. While somebody walks the
entry is read again every three seconds: views may be added, and a file or a `key` once listed must not change (a page that was not full is written anew under another name). A new track makes them void with the replay.

They are drawn in a walk alone, up to six, chosen as the photographs from any time are, and over the backdrop but under the mesh and the photographs (`components/live/PaintedLayer.tsx`): what was filmed is there wherever there is any. The **Imagined** switch, off
until a person asks for it, shows them, with its badge while any is drawn; until then their pictures are not asked for. The card is given one a frame.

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

**On cameras that were not put right.** 2026-12-24, eight walks of ten to twenty-four seconds, indoors and outdoors, by day and at night, seven held level: every tenth picture of the track left out with the ones beside it, and drawn. Covered,
PSNR and LPIPS, holes black:

| Walk | Live before there were replays | Replay, cameras as the pose model gave them | Replay, cameras put right |
| --- | --- | --- | --- |
| 1 (23 pictures) | 84 %, 11.6 dB, 0.318 | 99 %, 19.5 dB, 0.191 | 21.8 dB, 0.165 |
| 2 (21 pictures) | 80 %, 11.4 dB, 0.403 | 98 %, 16.3 dB, 0.225 | 18.5 dB, 0.199 |
| 3 (23 pictures) | 80 %, 11.0 dB, 0.378 | 99 %, 21.2 dB, 0.191 | 23.8 dB, 0.172 |
| 4 (13 pictures) | 67 %, 10.2 dB, 0.543 | 96 %, 15.5 dB, 0.348 | could not be |
| 5 (9 pictures) | 82 %, 12.9 dB, 0.337 | 98 %, 17.1 dB, 0.215 | 19.1 dB, 0.184 |
| 6 (19 pictures) | 74 %, 13.5 dB, 0.388 | 99 %, 20.8 dB, 0.167 | 23.3 dB, 0.150 |
| 7 (22 pictures) | 92 %, 14.7 dB, 0.245 | 100 %, 20.0 dB, 0.144 | 23.7 dB, 0.097 |
| 8 (19 pictures) | 79 %, 14.7 dB, 0.391 | 100 %, 21.9 dB, 0.198 | 24.5 dB, 0.175 |

The replay is better on every one of the eight, on all three numbers, whatever its cameras. So each track made since there are replays gets one.

**Photographs of any time.** 2026-12-24.

What is open of the picture, neither photograph nor mesh, so that the backdrop shows, at the stand Phone in the scan's dialog (896 x 664 pixels), every 1.2 s of two walks on which the phone stands still or goes slowly. It was measured before the
last changes to which of the photographs fill first and where (the two paragraphs under the next table), and not again after them:

| Walk | Without them, the view's own lens | With them, and the photographs' lens at this stand |
| --- | --- | --- |
| Held level (19 views) | 36.9 % of the picture, 55 % at the most | 3.2 %, 8 % at the most |
| Held upright (12 views) | 43.6 %, 51 % at the most | 30.7 %, 49 % at the most |

Two things had made the edge. The view was wider than the photographs: of the walk held level the time's own photographs cover 49 % of the picture at the old lens and 94 % at the new (their grids, splatted into the view). And what they leave open was the mesh's, which has nothing past the scan's
reach. What is still open of the walk held upright is mostly what nobody filmed: a tall picture in a wide window has little to either side.

The pictures left out of the track, drawn as above, on eight walks: six of those in the table before (2 and 8 were not drawn again) and two more. Covered, PSNR and LPIPS:

| Walk | Without | With |
| --- | --- | --- |
| 1 (23 pictures) | 99.2 %, 21.81 dB, 0.1654 | 99.4 %, 22.00 dB, 0.1642 |
| 3 (23 pictures) | 99.5 %, 23.82 dB, 0.1719 | 99.8 %, 23.84 dB, 0.1709 |
| 4 (13 pictures) | 96.2 %, 15.88 dB, 0.3390 | 96.5 %, 15.95 dB, 0.3378 |
| 5 (9 pictures) | 98.2 %, 19.10 dB, 0.1841 | 98.5 %, 19.27 dB, 0.1816 |
| 6 (19 pictures) | 98.3 %, 23.33 dB, 0.1500 | 98.6 %, 23.44 dB, 0.1433 |
| 7 (22 pictures) | 99.7 %, 23.70 dB, 0.0970 | 99.8 %, 23.71 dB, 0.0968 |
| 9 (13 pictures) | 98.6 %, 19.15 dB, 0.2027 | 98.7 %, 19.21 dB, 0.2026 |
| 10 (25 pictures) | 99.2 %, 23.22 dB, 0.2081 | 99.2 %, 23.24 dB, 0.2080 |

In the mean of its pictures no walk is worse on any of the three numbers, and none is better by much: at the phone's own place there is little to fill. What it is for is the edge of the view, and the walk.

Which photographs fill: with those that add to what is seen alone, two walks' pictures were the same as without, to the pixel, because the small holes behind people were not asked for. So the two from a second or more before and after come first.
Where they fill: mixed in at the photographs' borders and in place of their depth steps too, the photographs of other times made the same pictures worse (23.8 to 23.6 dB on one walk, 23.7 to 23.4 on another): they are drawn in holes alone.

**Walking.** The simulated walk again, at the thirteen places on and beside the path of the table above, 8 moments each, but the time shown is 9.5 s on: the phone is 10 to 13 m away, as it is for somebody who stays behind. Still pixels alone, covered, PSNR and
LPIPS. "Without" is Live as it was, the mesh and the time's sheet:

| Camera, from the phone's place 9.5 s before | Without | In the walk |
| --- | --- | --- |
| On it | 78 %, 9.6 dB, 0.486 | 98 %, 17.6 dB, 0.202 |
| 0.3 m to the side | 78 %, 9.6 dB, 0.491 | 97 %, 16.6 dB, 0.216 |
| 1 m to the side | 76 %, 9.1 dB, 0.518 | 95 %, 14.1 dB, 0.311 |
| 2 m to the side | 70 %, 8.1 dB, 0.565 | 88 %, 11.6 dB, 0.417 |
| 1 m up | 68 %, 8.2 dB, 0.550 | 90 %, 13.0 dB, 0.367 |
| 2 m back | 76 %, 9.1 dB, 0.508 | 94 %, 13.2 dB, 0.320 |

It is better in each of the 104 views, on both numbers. All of these look the way the phone looked. Somebody who turns round sees what the scan has there, which is often nothing. The walk was drawn and tried in a browser that draws on the
processor, never on a graphics card, and its feel under a hand was not tried at all.

The tables before this section are of the replay without photographs of other times; Behind and Above were not drawn again with them, nor were the places beside the path at the phone's own time.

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
