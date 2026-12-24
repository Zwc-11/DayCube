# Local API

The routes live in `services/ingest/ingest/api/`, one module per area (days, search, notes, review,
forget, scenes, recall, jobs, videos, live, system); `create_app` in its `__init__.py` puts them together.

Run `npm run api`, then open <http://127.0.0.1:7701/docs>. FastAPI publishes the live OpenAPI
contract at <http://127.0.0.1:7701/openapi.json>. Use its Authorize button with `vault/.token`
for actions. Do not paste external provider keys there.

| Method | Route | Current behavior |
| --- | --- | --- |
| GET | `/health` | Health and honest capability flags; `depth` is the video scan's models (`state` `loading`, `ready`, `failed` or `off`, the `device`, `load_s`, `warm_s`, `error`; [splat](splat.md#the-live-world-the-warm-models-and-the-timeline)) |
| GET | `/days` | Day summaries, newest first: `date`, `stats`, place `kinds` in visit order, `capture` (has computer capture; a day with no places has only that), `records` once indexed |
| GET | `/day/{date}` | Validated-file data with derived `layers[]`; `ETag`, `304` on `If-None-Match` |
| GET | `/day/{date}/events?t0=...&t1=...&type=...` | Event slice; both offset timestamps or neither |
| GET | `/day/{date}/skeleton` | GeoJSON fixes |
| GET | `/day/{date}/graph` | Evidence graph |
| GET | `/graph?since=&until=&kinds=&limit=` | Knowledge graph across the vault: most mentioned entities in the window and the links among them |
| GET | `/entity/{id}` | One entity: its records (newest first) and neighbours |
| GET | `/data` | Data center: source files by stream (vault days, each capture log, notes, calibration) and the database built from them (rows per table, kinds, sizes) |
| GET | `/notes` | The notes folder as read into the database |
| GET | `/notes/graph` | Every note (path, kind) and every `[[link]]` between them, links to notes not written yet as their own nodes (`missing`); edges `[from, to, count]`. Writes the daily note of a recorded day that has none first. ETag: an empty 304 while the folder is unchanged |
| GET | `/day/{date}/notes` | A day's knowledge base: daily note (written or refreshed first), the notes it links to and that link to it, local graph with each node's note |
| GET | `/note?path=&date=` | One note: Markdown, links with the note each opens, backlinks; paths confined to `vault/notes`. `date`, for a day's own daily note: written again first if the day's records changed (400 for another day's note) |
| GET | `/search?q=&date=` | Search as you type: the `/ask` answer and evidence without the token, each result with its `note` and the words to mark (`match`), and `took_ms` |
| POST | `/notes/{date}` | Write or refresh a day's linked notes in `vault/notes` |
| GET | `/day/{date}/review` | The review day's end-of-day review (`review`, null until written), its timeline (`segments`, written now if the day has none, without any model), the `categories` to relabel with, who words it (`writers`), its `window` and whether it is under way (`current`); docs/review.md |
| POST | `/day/{date}/review` | Write the review now (a draft while the day is under way) and its daily note; the same view with `result: {written, why}` |
| POST | `/labels` | `{date, key, category?, project?, clear?}`: correct what a window, page, app or site is (`key`: `page:<url>`, `app:<program>\|<title>`, `site:<domain>`, `app:<program>`; `project: null` is none; `clear` goes back to the rules); that day's timeline and review follow; the same view |
| GET | `/training` | Training runs on this PC (`vault/training`), newest first: the `training` contract plus the `last` line logged and whether it `stalled` (still running, files unchanged for 15 min); docs/training.md |
| GET | `/training/{id}` | One run and its measurements as columns: `steps`, and per metric its `values` (null where a step did not log it) |
| GET | `/moment/{id}?date=YYYY-MM-DD` | Metadata, scene availability and transcript; for a scan, `imagined`: what a model painted where the video saw nothing, `{points, count, voxel_m, chase, painted_share, made}` (`points` and `chase` are names in the moment's folder, served by `/vault/{date}/{path}`; `points` is `count` records of 16 bytes, little-endian: x, y, z float32, r, g, b uint8, a pad byte), or `null` ([imagined-server](imagined-server.md)); `track`: the video playing in the scan's 3D, `{frames, fps, count, movers_share, seconds, device, video}` (names in the moment's folder, served by `/vault/{date}/{path}`, which serves `.f16`, `.u8`, `.id8` (a frame's object ids, [live](live.md#object-ids)), the index `track/frames.json` and the kept video in byte ranges), or `null` ([live](live.md#the-track)); `track_possible`: `true` when the scan has what a track is made from, a depth model's capture and the video kept beside it (`trackjob.wanted`), whether or not its track is made (so it may be true or false when `track` is present), else `false`: the viewer offers to make the track where it is true and `track` is null; it costs a few `stat`s and the read of `capture/capture.json` (a few hundred bytes; a failed open for a recording) per request; `splat_possible`: `true` exactly when `POST /moment/{id}/splat` would be accepted (202): the scan is a depth model's with its preview made, is not trained, the depth models are loaded on a GPU and the trainer (Brush) is installed; it reads the depth models' present state and starts or loads nothing, so models not loaded read `false`; the viewer offers the training where it is true, as the jobs are in the API's memory and nothing queues the training again at a start, but for one case: `splat_stale`: `true` when the scan's trained splat holds the people its capture has movers for (trained before request 78: its `training` has no `masked`), which the API's start queues for training again, once, behind every other job ([splat](splat.md#a-dropped-videos-splat-trained-in-the-background)); for the viewer's words only; one read of `scene.json`, and for a trained scan up to three more small JSON reads |
| GET | `/vault/{date}/{asset}` | Allowlisted media only, with path confinement |
| POST | `/ask` | `{date?, question}` → extractive answer, citations, location; no `date` searches every day |
| POST | `/ask?stream=1` | SSE `location`, `answer`, `done` events |
| POST | `/events` | `{date, events:[canonical Event]}` → accepted count |
| POST | `/ingest/{date}` | `{steps:["index"]}` → process-local job id |
| POST | `/videos?name=&modified=` | A video to scan into a world: its bytes are the body (at most 8 GB; `name` is the file's name, of which a safe base name is kept, and `modified` its `lastModified` in ms), kept in `vault/inbox/videos` until the job ends → 202 `{job_id}`; one scan runs at a time, the others wait as `queued` ([splat](splat.md#a-plain-video-as-a-scan)) |
| GET | `/packs/{name}` | The GPU pack `poses` ("3D from video", 7 GB) or `painter` ("Imagined views", 30 GB) of the desktop app; 404 for any other name; no token: `{name, installed, installing, updating, failed, log, size_gb, label, can_install, checkout}`. `installed` is that its interpreter is there and no install is running or has failed; `updating` is that the install that runs is the app bringing an installed pack up to its own lock (the state file's `"updating": true`, only while `installing`), which asks nothing of the person; where the pack is `poses` and is there to use, a look at it also starts the depth models the API keeps (`DepthHolder.ensure`, once: asking again starts nothing), which is what the app asks for when an install or an update of the pack has ended; `failed` is why an install did not finish (or null); `log` is the install log's last lines (`LOG_LINES`, split on `\r` as on `\n`); `can_install` is whether this API runs inside the desktop app (`DAYCUBE_DESKTOP`) with the app's file (`DAYCUBE_APP_EXE`), and `checkout` the command to run where it is not ([desktop](desktop.md#gpu-packs)) |
| POST | `/packs/{name}/install` | Asks the desktop app to install the pack (it runs `DayCube.exe --install-pack <name>`, with no shell and no window) → 202 at once, without waiting for the install; 200 where the pack is already installed and 202 with nothing started where an install is already running; 409 outside the app, whose message is the command to run; needs the token |
| POST | `/jobs/{id}/cancel` | Ends a dropped video's job that has not begun, one that waits for its pack or for its turn: it is `failed` ("Cancelled") and its upload is removed → the job; 409 for one that is running, has ended, or is not a video's; needs the token |
| GET | `/jobs/{id}` | Job snapshot (`status`, `stage`, `message`, `pct`). A video that waits for its pack (the desktop app, no "3D from video" pack yet) is `queued` with `waiting: "poses"` and a message that says so; the key is gone once it is let go. A video scan's `message` is the step it is at ("Measuring depth 2 of 16"); `pct` is how far that step is when `total` is over 0 and is left as it was by a step with no count; its `result` is its `day` and `moment`; its `timeline` is the milliseconds since the POST arrived at which each stage was reached (`received_ms`, `first_live_ms`, `first_window_ms`, `complete_ms`, `first_3d_ms`) with the `device` and `model_call_s`; a video that waited for its pack also has `pack_install_s` (the install's seconds, from the app's state file) and `admitted_ms` (when it was let go: its own times are the marks less this) ([splat](splat.md#the-live-world-the-warm-models-and-the-timeline)) |
| GET | `/jobs/{id}?stream=1` | SSE `progress` events |
| GET | `/jobs?kind=track&moment=ID` | The same for a `track` job: its `message` is "Making it play with the video k of N", and last "Making its photographs ready k of N" ([scan-replay](scan-replay.md)); `result` has `count`, `fps`, `movers_share`, `seconds`, `device` ([live](live.md#the-track)) |
| POST | `/moment/{id}/track?date=YYYY-MM-DD` | Queues the track of a scan whose track is not made, as when it was scanned (`track_later`): behind every scan waiting and before any painting; the job already queued or running for the moment, if there is one, so that two askers follow one job → 202 `{job_id}`, which `GET /jobs/{id}` follows. The moment is found as `GET /moment/{id}` does, by its `date`. 404 `No such moment` for no such moment or day; 409 `This scan has no video to play with` for a scan with no capture of a depth model or no kept video; 409 `The track is already made` when `scene.json` has a `track` whose index is there; 429 when the registry holds too many active jobs; needs the token. A track that failed (the depth models stopped, say) is never made again by a start or by a failure, which would spend the card at every start where the models cannot run: it is made again only when this is asked, and goes on from the frames it kept when it runs at the same rate. The jobs are in the API's memory: after a restart a scan that has no track has no job either, and the viewer offers `Make it` for a moment whose `track_possible` is true, which is this route; nothing queues a track by itself ([live](live.md#the-track)) |
| POST | `/moment/{id}/backdrop?date=YYYY-MM-DD` | Makes the soft sky and ground behind a video's scan that was scanned before scans were given one, while the caller waits (seconds, no model), or answers the one it has → `{backdrop}`: the entry `scene.json` has from then on, `null` where the video saw neither sky nor ground or it could not be made. 404 for no such moment, 409 for a scan that is not a video's world; needs the token ([live](live.md#the-backdrop)) |
| POST | `/moment/{id}/replay?date=YYYY-MM-DD` | Makes the replay of a scan's track that could have one and was not given it, while the caller waits (no model; 40 s for 24 s of video on two processor cores), or answers the one it has → `{replay}`: the entry `scene.json` has from then on, `null` where it could not be made. 404 for no such moment, 409 for one without a track that is replayed (one whose frames have `refined`, true or false) and where a dropped video goes first; needs the token ([scan-replay](scan-replay.md)) |
| GET | `/jobs?kind=imagine&moment=ID` | The newest job of that kind for the scan moment, or `null`: an `imagine` job is a job like any other, with `kind`, `moment` and `preempted` (how many times it gave way to a dropped video); its `message` is "Imagining what the video did not see, step 12 of 30" ([imagined-server](imagined-server.md)) |
| GET | `/jobs/{id}/live` | What a video scan has seen so far: `{version, stage, frames}`, `stage` `none` (version 0, no frames, before the first), `first` (the video's first picture) or `windows` (every keyframe so far); `version` grows by one on each write. A frame is `{key, index, t, K, c2w, image, depth}`: `key` is unique and stable, `index` the keyframe's order (0 for the first frame), `t` seconds into the video, `K` 3 x 3 at the JPEG's size, `c2w` 4 x 4 camera to world (OpenCV axes: x right, y down, z forward), `image` and `depth` `{name, w, h}`. 404 for an unknown job, one that is not a video's, and once the job has ended |
| GET | `/jobs/{id}/live/{name}` | A file `frames.json` lists, nothing else (404): `image/jpeg`, or `application/octet-stream` for a `.f16` depth map (little-endian float16, row-major, `w` x `h`, depth along the camera's z in the live frame's unit, 0 where unknown) |
| POST | `/jobs/{id}/seen` | `{first_3d_ms}` (a number of milliseconds, 0 or more): the viewer's own measure from the drop to the first 3D frame drawn → 204; it goes in the job's `timeline`, or, after the job's line in `vault/logs/scans.jsonl` is written, is a line of its own |
| POST | `/places/rename` | `{place_id,name}` → global name override |
| POST | `/speakers/confirm` | `{date,moment_id,diar_label,person_id}` (`person:<letters, digits, -, _>`) → the speaker map saved, and the name spread to every recording of the same voice (docs/speech.md) |
| POST | `/pause`, `/resume` | Forward to receiver; 503 if absent |
| DELETE | `/day/{date}/hours` | `{t0, t1, reason?}` (times with their offset, within the day) → the span deleted from the vault and what was made from it ([capture](capture.md#deleting-a-span)); the deletion with what went, per kind, and `left`, the files that a program held open and that are still there, where there are any |
| DELETE | `/recent?minutes=60` | The last minutes up to now, a day at a time (the tray's Delete the last hour) |
| GET | `/day/{date}/deletions` | The spans deleted from the day |
| GET | `/morning` | Yesterday's final review as the desktop app's morning notification shows it (`{date, title, text}`), from `DAYCUBE_PUSH_AT`; `date` null before then; under its headline, how many recall questions wait |
| GET | `/day/{date}/seen` | What was on screen, page by page: when each page or app was in front, and what was read, stared at, looked at, copied, clicked, played and searched on it (`ingest/seen.py`; the viewer's What I saw, `?date=…&view=seen`) |
| GET | `/day/{date}/episodes` | The review day's episodes, each with its signals and its strength now (`stability_days`, `left`, `recalls`); `written` false when they were made for this reply ([recall](recall.md)) |
| GET | `/recall/today` | Today's three recall questions (chosen at the first request of the review day, then kept), the `answers` given, and up to three cue `cards` |
| POST | `/recall/answer` | `{question, outcome}` (`remembered`, `partly`, `forgot`): the person's verdict after trying; the first one counts; the same view |
| POST | `/recall/opened` | `{date, episode}`: an episode opened from a card, logged as a recall that asked nothing |
| GET | `/recall` | Recalls by outcome, the share of graded questions that came back, the curve's weights and whether they were fitted |
| POST | `/feeling` | `{energy, mood, note?, t?}` (1 to 5) → the report with the `evidence` recorded in the ten minutes before ([feeling](feeling.md)) |
| GET | `/day/{date}/feeling` | The calendar day's reports with their evidence |
| GET | `/feeling/model` | The personal model's standing: reports so far, and from 100 its error beside the person's own average, `kept` or `dropped` |
| GET | `/memories` | Memories, newest first: size, focal length, distances, source, `caption`, and the scan's world for a photo from a scan ([memories](memories.md)) |
| GET | `/memories/{date}/{id}/{file}` | `photo.jpg`, `memory.splat`, and a kept film (`film-portrait.mp4`, `film-landscape.mp4`) |
| PATCH | `/memories/{date}/{id}` | `{caption}` (at most 280 characters; empty removes it) → `{caption}` |
| PUT | `/memories/{date}/{id}/film-portrait.mp4` or `film-landscape.mp4` | The MP4 body (at most 512 MB), kept beside the memory; 422 for anything not an MP4 |
| GET | `/worlds`, `/worlds/{date}/{id}`, `/worlds/{date}/{id}/{file}` | Worlds made from videos: the list (with the scans that have a world to show), one world, and an island's splat ([worlds](world.md)) |
| GET | `/items`, `/items/{date}/{id}`, `/items/{date}/{id}/crops/{file}` | The things found in a scan or video: every set, one set (each item's name, place in 3D, size, sightings), and an item's picture ([items](items.md)) |
| GET | `/items/find?q=&top=` | Items by name, then by the caption and writing of a frame that shows them, over the whole vault: where and when each was seen |
| GET | `/maps/buildings?lat=&lon=&radius_m=` | OpenStreetMap footprints with heights, fetched once and kept in the vault |
| GET | `/maps/config` | The Google Maps key for the viewer's 3D tiles (token required) |
| GET | `/gaze/learning` | The eye tracker's learning from clicks: live error per click, each fit, each update; `ETag` |

All POST, PUT, PATCH and DELETE routes require `Authorization: Bearer <vault-token>`. Event ingestion is separate
from port 7700's raw browser metadata receiver. The two payloads are intentionally different.
Moment lookup requires a date so two days can safely both contain `mo_001`.

`/day/{date}` is serialized once per change of its input files. It carries an `ETag` and
`Cache-Control: no-cache`, so a client sending `If-None-Match` with the current tag gets an empty
`304`. In `layers[].path`, each visit's fixes are reduced to the fields the viewer reads and
simplified so the interpolated position at every fix time is within 10 cm of the fix.
`/day/{date}/skeleton` still returns every fix with every field.

`/ask` searches the vault database (`vault/daycube.sqlite`, see [search.md](search.md)) with
keywords and, when the vector extra is installed, meaning, merged by rank. It answers with the
best record verbatim; query rewriting, generated answers and verification are still to come.
Each evidence record carries its `day` and `matched` (`keyword`, `meaning` or both), and the
answer carries the `day` of its best record. `/health` reports `vector_search`. An unknown
question returns empty `sentences` and `evidence`, null location fields and an explanatory
message. Unknown x/y/floor values remain null.
`t` in ask results and `tod` on event pins are seconds since local midnight; `iso_time` is the
unambiguous source instant. API metadata uses snake_case; viewer layer shapes use camelCase.

Speaker confirmation currently updates the transcript map only. It does not regenerate quote
events or the graph. Unsupported ingest stages return 501 instead of reporting success.

`packages/api-client` provides `DaycubeClient` to the frontend bridge. Its base URL defaults
to `/api`, which Vite proxies to loopback port 7701. It validates day/event/moment/search payloads
using shared contracts. A token callback keeps token acquisition in the caller's UI.

The frontend's Settings › Vault connection page binds the token in memory, reloads the day and runs index jobs.
`apps/viewer/src/lib/backendBridge.ts` converts seconds to renderer hours and polls job completion.
Live empty search results stay empty; they do not substitute prototype evidence.
