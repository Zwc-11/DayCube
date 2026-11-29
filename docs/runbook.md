# Local runbook

From the repository root on Windows:

```powershell
uv sync --locked --python 3.11
npm ci
npm run schemas:check
uv run daycube init
npm run demo
```

To customize configuration, copy `.env.example` to `.env` if you have not already created a
local `.env`. Defaults work without it. Files in `vault/`, including `.token`, are private local
runtime data; do not commit them. Setup generates a token and retains it on later runs.
The demo never overwrites an existing day. To regenerate fixture source files for development,
run `uv run python scripts/build-fixture.py`; this changes only checked-in fictional fixture files.

The viewer opens on a calendar of recorded days; `/?date=YYYY-MM-DD` opens one day directly.
Run API and viewer separately with `npm run api` and `npm run dev`. Ports are 7701 and 3000;
both bind to `127.0.0.1`. A port conflict is an error, not a silent move to another port.
The raw browser receiver is a separate explicit command, paused by default; see its README.

## Verification

```powershell
npm run test:api
npm run lint:api
npx playwright install chromium
npm run test:e2e:api
npm run test:e2e:viewer
npm run test:e2e:pack
uv run daycube doctor
uv run python eval/score_retrieval.py
```

Browser tests create `.daycube-e2e-vault`, use only its generated token and do not record traces
or screenshots. They run the API on port 17701 without starting or changing the frontend draft.
Viewer integration tests additionally start a viewer on port 13000, proxying to the isolated API.
`test:e2e:pack` (a video dropped where the 3D from video pack is not installed) has an API, a vault and a packs folder of
its own (port 17702, `.daycube-e2e-pack`; stand-ins for the desktop app and the pack, `apps/viewer/e2e/fixtures/pack`) and a
viewer on port 13001.
The four-question evaluation tests fictional evidence retrieval only, not general recall quality.

## Sync the frontend

Open port 3000, open **Settings › Vault connection** (gear icon, top right) and paste the token
from `vault/.token`. **Connect** binds it and re-reads the day; **Check again** re-reads file
changes; **Rebuild search index** runs the index job.
The token is in page memory, so repeat binding after a reload. The API reads the existing day;
this does not start phone imports, screenshots, gaze or GPU processing. Frontend code edits hot
reload automatically. API code edits hot reload when started with `npm run api`.

## Recovery

- API is offline: start `npm run api`; check `/health` and `/docs`.
- No days listed: run `npm run demo:seed`. Existing days are preserved. `uv run daycube seed --capture`
  also writes a scripted morning of computer capture (2026-10-22) to try the notes view on.
- Invalid vault: run `uv run daycube validate --date YYYY-MM-DD` for the exact contract failure.
- Invalid/stale index: run `uv run daycube index --date YYYY-MM-DD` (or `--all`); the vault database
  is rebuilt from files. Deleting `vault/daycube.sqlite*` is also safe: the next search rebuilds it.
- Meaning search off (`vector_search: false` in `/health`): install it with `uv sync --extra vector`;
  the first search downloads bge-small (about 130 MB). `DAYCUBE_VECTOR_SEARCH=false` turns it off.
- Disk filling up: `uv run daycube compact` compresses the large logs of every day before today.
  Reads stay transparent, and the next append to a compacted log expands it again.
- Ask is unauthorized: use the current local `vault/.token`; provider API keys are unrelated.
- Capture forwarding returns 503: the optional receiver is not running.
- An ingest step returns 501: that stage is planned, not a failed background process.
- A media helper cannot find ffmpeg: install FFmpeg/ffprobe and put its bin directory on PATH.

No deletion command is provided until all raw records, media, events, summaries, graph edges
and index rows can be purged consistently. Keep development on synthetic/test data for now.
