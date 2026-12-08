# @daycube/viewer

The React app. Notes on what is not obvious from the code.

## Figures: the things found in a video, drawn as 3D objects

A scan's track (`track/frames.json`) can name an objects file (`"objects": "objects.json"`, written by the track job: `docs/live.md`, "Things as objects").
In Live, the scan's views (Points and Mesh) draw each object at the video's time as a figure, over the memory layer and in the same pass as the live sheet
(`components/live/ObjectLayer.tsx`; depth-tested among themselves and against the sheet):

- a **person** is a low-poly humanoid scaled to the measured height, coloured by the upper and lower colours found in the video, that walks when the track says it
  walks and stands under `WALKING_MPS`; a **car, bus or truck** is a box of the measured size on four wheels; a **bicycle or motorcycle** a simple bike; anything else a box;
- a thing the tracker only predicted (not seen in that frame) is drawn at `PREDICTED_OPACITY`;
- the camera holder (`ego`) is a person standing where the camera was, in place of the phone's orange marker (the walked path stays); it is not drawn while the camera
  is within `NEAR_CAMERA_M` of it (the Camera stand puts the lens where its eyes were);
- while figures are drawn, the live sheet leaves out the pixels the track's mask marks as moved (people), so nobody is drawn twice. The **Figures** toggle in the Live
  controls (on whenever the track has objects) turns the figures off and brings those pixels back. A track without an objects file has no toggle and draws as before.

The figures are **stand-ins that mark where things were, in about the size measured; they are not reconstructions** (no face, no clothes' cut, no car's make). The badge says so
while they are on. Made by our own code from numbers with their sources in `lib/figure.ts` (proportions: Drillis and Contini 1966 as in Winter 2009; step 0.413 x stature, the
swing of the thigh derived from it so that no foot slides); no third-party model.

| File | Does |
| --- | --- |
| `lib/objectTracks.ts` | checks the file; an object's state at time `t`: foot (linear), heading (turned the short way in the ground plane), speed, seen or predicted; the walk phase from the distance walked |
| `lib/figure.ts` | the parts of a person (a pose from the phase), a vehicle, a bike, a box; a part's matrix in the world |
| `components/live/figureMeshes.ts` | the instanced shapes, lights and shadows (a few draw calls for any number of things) |
| `components/live/ObjectLayer.tsx` | keeps them as the video clock says; `window.__objects` (`{count, drawn, ego, t}`, development and test builds) |
| `lib/useObjectTracks.ts` | fetches and checks the objects file |

Tests: `scripts/object-tracks.test.mjs` (unit), `e2e/objects.spec.ts` (with `e2e/fixtures/objects.ts`; `OBJECTS_SHOTS=<folder>` writes the canvas at the moments it looks at).

## Detailed people and vehicles, the ground's picture and the sun

Over the figures: the nearest `MAX_CHARACTERS` (12) people are drawn as animated characters (`public/models/characters`, Quaternius Universal Base Characters, Superhero proportions, with the
Universal Animation Library's Idle and Walk), the vehicles as Kenney models (`public/models/vehicles`), all CC0 and credited in `public/models/CREDITS.md`. Everything else, and anything whose
file did not load (warned of once by name), stays the figure. A character is scaled to `height_m`; the upper body is tinted by `colours.upper`, the legs by `colours.lower` (one material,
split by the bones that move each vertex: `lib/characters.ts` `clothesWeights`); Walk plays by the distance walked over the clip's stride, Idle under `WALKING_MPS`, cross-faded.
`scene.mesh.ground.texture` is drawn as one quad (`GroundLayer.tsx`), `GROUND_LIFT_M` (2 cm) over the plane, blended by its grey confidence mask, in Memory and Live, in the Mesh and Points views;
a scan without it draws nothing there. One sun (`shadowRig.ts`: a directional light with a PCF soft shadow map fitted each frame to the things drawn, plus the hemisphere fill) shadows the
models and figures onto the memory mesh, the live sheets and the ground picture. Development and test builds publish `window.__objects`, `__ground` and `__objectSwitches` (`shadows`, `models`,
`characters`) for `e2e/objects.spec.ts`, which also measures the frame cost of each setting.

## The photographic splat's training job

A video's scan is trained as a splat by a background job on the server (`splat_possible` on the moment, `POST /moment/{id}/splat`, `GET /jobs?kind=splat`). Over the 3D view, after the track's line, `SplatJobLine`
follows it (`lib/useSplatJob.ts`, every `SPLAT_POLL_MS`; the choice of line is the pure `lib/splatLine.ts`): the job's message and a bar while it trains, `Photographic 3D` with `Make it` where there is no job and the moment says
it is possible, a failed job's message with `Make it`, a 409's reason alone. A scan that is not a depth model's world (LiDAR) is asked nothing. When the job completes the moment's splat is read again and the Splat tab appears; the scene
the person is on is kept. `e2e/splat-job.spec.ts` covers it.
