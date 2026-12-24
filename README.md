# DayCube

Your days as a world you can walk back into, search and ask about. DayCube records what you do on
your PC and phone (the places you went, what you read line by line, what was said) and keeps it as
plain files you own: a 3D day you can replay, linked Markdown notes Obsidian opens, and answers
that cite the records they came from. It runs on your own computer; nothing leaves it unless you
turn on an option that sends it (a language model, the morning summary pushed to your phone).

**[Walk through the sample day in 3D](https://zwc-11.github.io/DayCube/)**, the product page ([source](site)).

![DayCube: a day replayed in 3D, the character walks into Engineering Hall and climbs to floor 2; a question answered with its sources; the day's notes and summary; the Training page](docs/media/daycube-demo.gif)

▶ [Watch the demo (MP4, 22 s)](docs/media/daycube-demo.mp4)

| A day in 3D, with its summary | Ask, with numbered sources |
| --- | --- |
| ![The sample day in 3D: Home in the evening, the day's summary and itinerary, the timeline](docs/media/day-3d.jpg) | ![A question answered from the vault: the place and time, the quote and six sources](docs/media/ask.jpg) |
| **The day's notes, beside the graph** | **A phone day: walk, floors, a voice memo** |
| ![The notes graph with a day's note: its summary card, what was on screen and what was read](docs/media/notes.jpg) | ![A day imported from the phone: the walk, the floor reached and a voice memo](docs/media/phone-day.jpg) |
| **The eye tracker learning from clicks** | **Models trained on this PC** |
| ![Eye tracking: live error, calibration alone, the loss ratio and the error per click](docs/media/eye-tracking.jpg) | ![The Training page: runs and a chart per metric](docs/media/training.jpg) |

Every image above comes from the fictional sample data in [`fixtures/`](fixtures) (the app labels it
*Sample data* and *Illustrative*); the eye-tracking clicks and training curves are sample data
too. `npm run build && npm run media` makes them again.

## What it does

- **Days in 3D.** Each place you went becomes a scene, and a character walks your route through
  it: up the stairs to the floor the barometer measured, to the desk, out the door. LiDAR scans
  from the phone become Gaussian splats trained on your GPU, and so can a plain video, with depth
  models in place of the LiDAR ([splat](docs/splat.md)).
- **Notes and the day's summary.** What you read line by line, the pages and apps in front, your
  searches, places and conversations become linked Markdown in `vault/notes`, a folder Obsidian
  opens ([notes](docs/notes.md)). At the end of the day a summary with footnoted sources is written
  from the [day timeline](docs/timeline.md) ([review](docs/review.md)).
- **What I saw.** The day's pages and apps in the order they came to the front, a strip of when
  each was on screen, and what was read, stared at, copied and searched on each.
- **Search and Ask.** Keyword (SQLite FTS5) and meaning search (bge-small vectors) across every
  day; answers are quoted from your records with their place and time ([search](docs/search.md)).
- **Capture on Windows.** A browser extension, a webcam eye tracker that works out which line you
  are reading, reading of other apps' windows with Windows' own OCR, and counts of typing and
  mouse use with no key identities ([capture](docs/capture.md)). The eye tracker keeps learning
  from your clicks, and shows whether that helps. Any span can be deleted, from the vault and
  everything made from it ([deleting a span](docs/capture.md#deleting-a-span)).
- **Phone.** Sensor Logger (visits, walks, floors), voice memos, a recorder's files and Stray
  Scanner LiDAR captures, dropped into the vault's inbox ([phone](docs/phone.md)). Speech becomes transcripts with who
  spoke and how, in English and Mandarin, on the GPU ([speech](docs/speech.md)).
- **Recall.** Each stretch of a day gets a strength that fades as memory does, starts higher when
  it held attention or mattered, and grows when recalled. Three questions each morning and a few
  cue cards bring back what is fading, each leading back to where and when it happened; your
  answers fit the curve to you ([recall](docs/recall.md)).
  How you felt is what you report, kept beside what was recorded ([feeling](docs/feeling.md)).
- **Memories.** One photo becomes a small 3D scene you can step into ([memories](docs/memories.md)).
  Each also plays as a film: the photo opens into its points, its subject floats, the scanned
  place grows around it, and the points stream back into the photo with its date and caption,
  exported as a 16:9 or 9:16 MP4 ([film](docs/memories.md#film)).
- **Worlds.** A shot of a video becomes an island of 3D, stood on the map where it was filmed, with
  the passers-by taken out. Around it stand OpenStreetMap's buildings, and, with your own Google
  Maps key, Google's live 3D city: streamed behind your footage, never stored. What was filled in
  is labelled imagined ([worlds](docs/world.md)).
- **Your memory for AI agents.** `daycube mcp` lets Claude, Cursor and other MCP clients search
  your days, read a day's review, timeline and notes, read-only and on your computer; a policy
  file says what they may see ([mcp](docs/mcp.md)).
- **Live world.** From the repository, a phone's camera or a driving video becomes a street in 3D as it
  plays: depth, the road users and where they are heading, from a camera you move. An experiment, run
  on its own (`live-preview.cmd`) and not part of the app ([live preview](docs/live-preview.md)).
- **Items.** The things in a scan or a video are found, named and placed in 3D, shown where they
  were and found by name, so you can ask where something was and when you last saw it
  ([items](docs/items.md)).
- **Training.** Models trained on this PC, each metric charted against the step
  ([training](docs/training.md)).

## The Windows app

One install with all of the above: the viewer in its own window, the vault API, capture and the
eye tracker, run from the tray and started at sign-in. No repository, Node or Python is needed on
the PC. The speech and 3D GPU packs install from the app when wanted.

Until there are releases, the installer is built by CI: open the latest run of
[DayCube for Windows](https://github.com/Zwc-11/DayCube/actions/workflows/desktop.yml) (signed in
to GitHub) and download `daycube-windows`. Every build is installed on a Windows runner and runs its
self-test there. See [the desktop app](docs/desktop.md).

## Start from source

Prerequisites: Node 20.19+ and [uv](https://docs.astral.sh/uv/) (it selects Python 3.11).

```powershell
npm run setup
npm run demo:seed      # the fictional sample vault
npm run demo           # API on 127.0.0.1:7701, viewer on http://127.0.0.1:3000
```

Actions that change the vault need its token: in the viewer, the gear icon › **Vault
connection**, paste `vault\.token` (`Get-Content -Raw .\vault\.token | Set-Clipboard`) and
**Connect**. The Windows app does this for you. Capture on your own PC:
[capture](docs/capture.md) and [the runbook](docs/runbook.md).

## Repository

```text
apps/viewer/            The interface: React, three.js (days in 3D, notes graph, Ask, settings)
apps/live-preview/      The live world's page (services/recon/live_preview.py serves it)
apps/desktop/           The Windows app: Tauri 2 shell, bundled Python, installer (docs/desktop.md)
packages/schemas/       Fifteen JSON Schema contracts; generated TypeScript types and validators
packages/api-client/    Typed client for the API, responses validated
services/ingest/        Vault, API (FastAPI), search, notes, timeline and review, phone import, 3D jobs
services/capture-win/   Capture receiver: browser and screen records, gaze, input counts, jobs
services/gaze/          Webcam eye tracker (EyeTrax), its own environment
services/speech/        Transcripts, speakers and emotion on the GPU, its own environment
services/recon/         Photo and scan to 3D (SHARP, COLMAP) and the live world, its own environment
services/poses/         A video's camera poses (Depth Anything 3), its own environment
extensions/chrome/      DayCube Capture extension (Opera, Chrome, Edge)
fixtures/               Fictional sample day, phone day and capture morning
site/                   The product page (GitHub Pages), its own dependencies
eval/                   Simulations, benchmarks and their recorded results
docs/                   Every part in detail; start with architecture.md
```

## Status and limits

- Built and used on Windows; capture and the app are Windows-first.
- Ask quotes your records; it does not generate free-form answers. The end-of-day summary is
  written by a template unless you turn on a model (`DAYCUBE_SUMMARY_LLM`).
- Memories use Apple's SHARP, whose research licence allows evaluation only.
- Speech and 3D need an NVIDIA GPU (an RTX 5070 here).

## Commands

```powershell
npm run check                  # lint, Python and contract tests, eye tracker, extension, build
npm run format                 # Ruff: fix and format the Python
npm run test:e2e:viewer        # the interface in a real browser, on the sample vault
npm run schemas                # regenerate the contracts after changing a schema
uv run daycube index --all     # rebuild the search database from the vault's files
uv run daycube doctor          # check the vault
uv run daycube scan-video walk.mp4   # a plain video as a scan, with its 3D (needs services/poses: docs/splat.md)
uv run daycube mcp --print-config   # the lines an MCP client needs to reach your memory
.\capture doctor               # check capture on this PC
npm run media                  # remake the README's screenshots and video (after npm run build)
```

## Contributing and licence

[CONTRIBUTING.md](CONTRIBUTING.md) has the checks and the code rules; measured numbers and how to
reproduce them are in [performance](docs/performance.md). DayCube is licensed under
[Apache-2.0](LICENSE); the models and libraries it uses keep their own licences
([dependencies](docs/dependencies.md)).
