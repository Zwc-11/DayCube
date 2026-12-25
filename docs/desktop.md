# DayCube for Windows (the desktop app)

`apps/desktop` is one Windows app with everything the website has (the days in 3D, the notes graph,
search, Settings, eye tracking), plus capture: it starts the vault API, the capture receiver and its
eye tracker, shows the viewer in its own window and sits in the tray. It needs no repository, git,
Node or Python on the PC. Built with Tauri 2 (Rust, Edge WebView2).

## Install and first run

1. Run `DayCube_<version>_x64-setup.exe` (per user, no administrator rights). CI builds it when
   its workflow is started by hand (**DayCube for Windows**, artifact `daycube-windows`); a push starts nothing.
2. The first start asks for the vault. An existing vault (`C:\DAYCUBE\vault`, ...) is found and used
   as it is; otherwise one is created in `Documents\DayCube\vault`. The `.env` beside the vault
   (`C:\DAYCUBE\.env`) is read as before.
3. The app replaces the `DayCube capture` sign-in entry that `capture.cmd install-autostart` wrote,
   and stops a receiver started from the checkout, so one receiver runs on 127.0.0.1:7700. To go back
   to the checkout: tools window, untick **Run capture** and **Start at sign-in**, then
   `.\capture install-autostart` in the checkout.
4. Opera extension: tools window › **Opera extension** shows the folder to load unpacked. Its token is
   the vault's, as before.

Closing the window keeps DayCube and recording running in the tray. **Quit DayCube** in the tray
stops everything until the next sign-in.

## Tray and tools

| Tray item | What it does |
|---|---|
| Status line | Recording, paused, or why the eye tracker is off (from the receiver's `/status`) |
| Open DayCube | The viewer window |
| Search | The viewer window with Ask open (on a day) or the search box (on the notes); also **Alt+Shift+F** from any app |
| Pause / Resume recording | `POST /pause` or `/resume` on the receiver, with the vault token |
| Delete the last hour… | After a confirmation, `DELETE /api/recent?minutes=60`: the last hour leaves the vault and everything made from it ([capture](capture.md#deleting-a-span)) |
| Calibrate the eye tracker | `python -m gaze calibrate` with the bundled eye-tracker runtime |
| Doctor and GPU packs… | The tools window |
| Start at sign-in | The shared `DayCube capture` Run value, pointing at `DayCube.exe --background` |
| Yesterday's review each morning | A Windows notification with yesterday's final review, once, from `DAYCUBE_PUSH_AT` (08:00) local time (`GET /api/morning`); nothing leaves the PC |

The tools window (`DayCube.exe --tools` opens it directly) runs `capture doctor`, installs the GPU
packs, and opens the vault, logs and extension folders.

## Which GPU draws the window

On a PC with a processor's integrated graphics and a discrete card, the windows' WebView2 can draw on the integrated one (the
viewer's corner then reads "Integrated GPU · 0.20 M splats a frame"). Every window
is made with the browser argument `--force_high_performance_gpu` (`browser_args` in `lib.rs`), Chromium's switch that makes
its GPU process use the high-performance adapter when there are two. Setting `additional_browser_args` replaces what Tauri
(wry) passes by default, so `browser_args` repeats it (`--disable-features=msWebOOUI,msPdfOOUI,msSmartScreenProtection`
and `--autoplay-policy=no-user-gesture-required`), and all three windows (startup, tools, viewer) take the same arguments:
WebView2 refuses a window whose arguments differ from those of the others in the same user-data folder. A unit test holds
the string.

**What the self-test reports.** `DayCube.exe --self-test` runs a probe inside the viewer window (`PROBE` in `selftest.rs`), which
posts to `/__desktop/probe` with the vault's token (the API keeps the last report and answers it as `probe` in `/__selftest`,
which exists only in this mode). The self-test's report (`selftest.json`) then has:

| Field | What it is |
|---|---|
| `webgl_renderer` | The GPU WebGL draws with in the window: `UNMASKED_RENDERER_WEBGL` (else `RENDERER`) of a context asked for with `powerPreference: 'high-performance'` on a canvas that is not in the page, as the viewer's renderers ask. `null` where there is no WebGL. The context is given up straight after. |
| `frame_ms_median`, `frame_ms_p95` | The median and the 95th percentile (nearest rank) of the milliseconds between the window's `requestAnimationFrame` callbacks over 2 s (`PROBE_FRAMES_S`). About 16.7 ms on a 60 Hz display. |
| `frames` | The callbacks counted (the intervals are one fewer): about 120 in 2 s at 60 Hz. |

None of them decides `pass`: a CI runner has no GPU, so it reports a software renderer. A window that is hidden or minimised
gets no animation frames from WebView2: the probe then reports 2 s (`PROBE_GRACE_S`) after the frames' time is over, with the
two intervals `null` and `frames` 0, and the renderer all the same. The run waits for the report a few seconds
(`PROBE_REPORT_WAIT`) after everything else has passed, and goes on without it if it does not come. `--self-test` shows the window unless `--background` is also given, and the probe neither shows nor focuses it. The frames
are those of the page as it is, the viewer on its first view, not of a 3D scene.

`apps/desktop/scripts/video-test.ps1` (with `-NoDrag` it never touches the mouse and captures no screen) copies the four
fields into `video-test.json` as `window_gpu`, with the renderer's class, and prints one line:

```
window GPU: ANGLE (NVIDIA, NVIDIA GeForce RTX ... Direct3D11 ...) (discrete); frames median 16.7 ms, p95 17.1 ms (119)
```

The class is the viewer's own (`classifyGpu` in `splatBudget.ts`, whose three patterns the script repeats): `discrete`,
`integrated`, `software` or `unknown`. On a PC with two GPUs, `integrated` means the switch did not take. It is never a failure of
the script. It has not been run on a Windows PC yet; what a real window reports is the open question.

**A reported side effect, not measured here.** Two reports from others, neither measured by us. A thread on the Construct forum
("Issue regarding WV2 and discrete GPU", construct.net) reports subtle jank at about 55–56 frames a second where 60 are expected,
and gives as its workaround setting `msedgewebview2.exe` to high performance in the NVIDIA settings. WebView2Feedback issue 5072,
a feature request to force the high-power GPU, states (as its author's statement) that a WebGL request for "high-performance"
still uses the integrated GPU on Windows, because Chromium does not composite content from different GPUs there. The median and
the 95th percentile above are where such jank would show: a discrete renderer with a median or a 95th percentile well above
16.7 ms on a 60 Hz display. If it does, the same per-app choice can be made in Windows itself, without the switch: Windows
Settings › System › Display › Graphics › add `msedgewebview2.exe` (the WebView2 runtime's program) › Options › High performance.

## GPU packs

Speech (transcripts, speakers, emotion), 3D memories (SHARP, recon), 3D from video (poses) and Imagined views
(painter) are CUDA PyTorch environments of 3–7 GB each. NSIS installers and GitHub release files are limited to 2 GB, so they
are not in the installer: **Install** in the tools window runs the bundled `uv sync --locked` on each
service's own `pyproject.toml` and `uv.lock` into `%LOCALAPPDATA%\app.daycube.desktop\packs\<name>`, then
restarts the receiver, which finds them. uv's output is in `packs\<name>.log`, and the tools window shows its
end. The 3D pack pulls SHARP from GitHub, so it needs git on the PATH. Models download on first use to
`%LOCALAPPDATA%\app.daycube.desktop\cache` (`HF_HOME`, `FASTEMBED_CACHE_PATH`), not the install folder.

**3D from video** (`poses`, `services/poses`) is Depth Anything 3 in an environment of its own (numpy 1 and
OpenCV 4; the rest of DayCube has numpy 2 and OpenCV 5). It scans a video dropped on the viewer into a world
([splat](splat.md)) and gives the items their camera poses ([items](items.md)). It is about 7 GB: the
environment about 5 GB (PyTorch for CUDA 12.8; `torch\lib` alone is 4.2 GB), the two models a scan runs
(DA3-BASE and DA3METRIC-LARGE) 1.8 GB, measured on an RTX 5070, and the person model (RF-DETR-Seg Medium) 136 MiB
(`PEOPLE_BYTES` in `poses.py`, the size Roboflow's server lists), and the matching models that put a scan's cameras right (ALIKED and LightGlue, 50 MB; `MATCHING`). Its `--fetch` also installs the trainer, Brush (the version pinned in `splat/brush.py`), so a scan is trained without a download; a failed trainer download leaves the pack installed and its scans untrained.
- **The models are fetched at install time.** After the sync, the app runs the pack's interpreter on
  `src\services\ingest\ingest\items\poses.py --fetch`, which loads each of the app's depth models once
  (`MODELS` in that file: DA3-SMALL for the items, DA3-BASE and DA3METRIC-LARGE for scans) and so downloads
  them into the cache above: no GPU, no inference, and the first scan waits for no download. Its lines
  (`<model>: ready (<seconds> s)`) are added to the same `packs\poses.log`. If it fails, the install fails:
  `the depth models could not be fetched; see <log>`. It then fetches the person model's weights into `rfdetr\` in
  the same cache folder (`rf_home` in `poses.py`, beside Hugging Face's `hub`; Apache-2.0, with its licence notice
  `NOTICE.txt` written beside them). That one cannot fail the install: without the weights a scan masks what moves with
  the free-space test alone, and says so in its log ([live](live.md#people-are-movers)). A scan never downloads them.
- **It is found without a restart.** The app always sets `DAYCUBE_POSES_PYTHON` to where the pack's
  interpreter will be (`packs\poses\Scripts\python.exe`), installed or not. The API runs the scans and is
  not restarted by an install; it looks for the file at each scan, so a pack installed while the app runs is
  used by the next scan.
- **A dropped video without it waits for it** (S17). The video is accepted and its job stays `queued` with
  `waiting: "poses"`; the viewer's chip says "3D from video needs its pack · about 7 GB, downloaded once" with
  **Install** and **Cancel**. Install is `POST /api/packs/poses/install` (the vault token): the API starts
  `DayCube.exe --install-pack poses` (the file in `DAYCUBE_APP_EXE`, no shell, no window), which the running app takes
  as its tools window's button does. The chip follows the install by polling `GET /api/packs/poses` (`installed`,
  `installing`, `failed`, the log's last lines), showing the time it has taken and the log's last line; a failure shows
  its reason and the log's last lines with **Try again**. When the pack is in, the API makes its depth models without
  a restart (`DepthHolder`) and the waiting video runs through the usual steps ("Starting the depth models", then the live
  view), its clock starting then; the install's seconds are in the job's timeline as `pack_install_s`. **Cancel** ends
  a job that waits (`POST /api/jobs/{id}/cancel`): it is `failed` with "Cancelled" and its upload is gone. The API
  checks for the pack every second (`WAIT_POLL_S`); a waiting video does not hold up other jobs. Outside the
  desktop app (a checkout) a video without the pack fails at once with `uv sync --project services/poses`, as it did.
- **The install's state is a file** the API reads, `packs\<name>.state`: JSON, written to a temporary file and renamed,
  `{"state":"installing","at":<unix s>}`, then `{"state":"installed","at":…,"lock":"<sha256>"}` or `{"state":"failed",
  "why":"<the tools window's text>","at":…}`. An `installing` file left by an app that quit mid-install is rewritten as
  `failed` ("the app quit during the install") when the next app starts (not by the `--install-pack`-only process). The
  pack counts as installed for the API only when its interpreter exists **and** the state says neither `installing` nor
  `failed`: uv makes the interpreter when the install starts, long before it is complete. `lock`, `updating` and
  `update_failed` are the app's own ([below](#an-installed-pack-follows-the-apps-lock)); the API ignores them, and a file
  without them reads as it always did.

**Imagined views** (`painter`, `services/painter`) is Wan 2.1 VACE 1.3B (diffusers, PyTorch for CUDA 12.8) in an
environment of its own, which paints what a dropped video never saw. **No scan asks for it at present**: its paintings were
farther from the truth than the video's own sky and ground colours, so it is off until a setting of it beats them
([imagined-server](imagined-server.md)), and there is no need to install it. It is about 30 GB: the environment 4.85 GB installed on Windows (7.35 GB on
Linux; computed from the wheels, not installed here) and the model 19.04 GB.
- **The model is fetched at install time**, as the poses pack's are: after the sync the app runs the pack's interpreter
  on `src\services\painter\paint.py --fetch Wan-AI/Wan2.1-VACE-1.3B-diffusers`, into the same cache and the same
  `packs\painter.log`. If it fails, the install fails: `the painting model could not be fetched; see <log>`.
- **It is found without a restart**, as the poses pack is: the app always sets `DAYCUBE_PAINTER_PYTHON`. Without it nothing
  fails: a scan is what it is with it.

`DayCube.exe --install-pack <speech|recon|poses|painter>` installs a pack with the code of the tools window's button
and the fetch above. It opens no window and starts no service, prints the end of the pack's log and the
outcome on stdout, and exits 0 when the pack is installed and 1 when it is not (also for an unknown name or a
build without the bundled uv). It works with no other DayCube running. With one running, the running app starts
the install, as its tools window does, and the new process ends at once.

### An installed pack follows the app's lock

The app counts a pack as installed when its interpreter exists, so a new app that changes a pack's `uv.lock` used to leave
the pack as it was (the person model, `rfdetr`, was added to the poses lock this way and never reached a PC whose pack
was already there: every scan ran with no people mask, silently). Now the app brings an installed pack up to its own lock:
- **The lock is recorded.** When an install or an update succeeds, `<name>.state` gets `"lock"`: the sha256 (lower-case
  hexadecimal, from the `sha2` crate: MIT or Apache-2.0, already in the build through Tauri) of `src\services\<name>\uv.lock`
  in the app's resources, the bytes as shipped, which the sync was made from.
- **Order: decided before the services start, run after the window is up.** Windows cannot replace a DLL (or a `.pyd`) that
  a process has loaded, and the API's depth models and the receiver's workers run from the packs' interpreters from the moment
  they start. So at start, before the API and the receiver are started, the app compares each installed pack (a few hashes
  and a state file, milliseconds) and writes `installing` (with `"updating": true`) for each one that is stale
  (`Packs::stage_updates`). Then the API and the receiver start, and **nothing that starts runs from a pack that is
  being updated** (below). The syncs themselves run in the background once the window is up (`Packs::run_staged`), one pack
  at a time (speech, recon, poses, painter), so the start is not held up by them.
- **What is compared.** A pack whose recorded lock differs from the shipped one, or has none (every pack installed
  before the lock was recorded, with a state file or without), is updated. Each installed pack has one line in
  `logs\desktop.log`: `pack poses: lock 1a2b3c4d5e6f: up to date`, or `pack poses: lock none -> 1a2b3c4d5e6f: updating` (the
  first 12 digits of the old and the new lock), and one for the end (`pack poses: updated in 41 s`). A pack that is not
  installed has none. One whose last install failed or is running is left as it is (`left as it is, its state is
  failed`): that install is the person's to retry. A pack whose shipped lock cannot be read is not compared, and says so.
- **The update is the install**: `Packs::install`'s path with the kind `Update`: the same `uv sync --locked` into the same
  folder and then the models' fetch, which skips what is in the cache already. While it is decided and while it runs, the
  state reads `installing` (with `"updating": true` and the lock it began from); the tools window says "updating…" in the
  pack's row, and the viewer's chip "Updating the 3D from video pack" (below).
- **What does not start from a pack while it is being updated.**
  - *The API's depth models* (`DepthHolder`, `api/__init__.py`): the poses pack counts as there only when its interpreter exists
    **and** its state is not `installing` or `failed` (`Status.installed`, `api/packs.py`), the same test that a waiting video
    uses. So an API that starts during the update keeps no models. A video dropped meanwhile is kept and waits for the pack
    as it does for an install, and its chip does not ask for anything: it says "Updating the 3D from video pack" with the
    time and the log's last line, and has no Install and no Cancel (`GET /api/packs/poses` has `updating: true`, which is
    the state file's `"updating": true` while it says `installing`; the job's own words, until the chip has looked, are
    "3D from video pack is updating"). When the update ends the wait that polls for the pack (`wait_for`) starts the
    models, once, and the video runs.
  - *The models are warm when the update ends, not when the next video is dropped.* When an install or an update of the poses
    pack has ended, the app asks the API for the pack once (`GET /api/packs/poses`; `ask_api_for_pack` in `lib.rs`, from the
    update thread and from the install's end), and the route starts the depth models the API keeps
    (`DepthHolder.ensure`) where the pack is there to use. `ensure` is idempotent: it makes the models once and returns
    the same ones to every later caller, so the viewer's chip, which polls the route every second, a waiting video and the
    app asking again start nothing more. The next video then finds the models loaded (no "Starting the depth models" step),
    not loading while it waits. A failed install is looked at too and starts nothing: the API decides whether the pack is
    there. If the API does not answer (the app says so in `desktop.log`), the models start with the next video.
  - *The receiver's workers*: the speech worker, the eye tracker (which runs on the speech environment) and the memory maker
    (recon) are started from `DAYCUBE_SPEECH_PYTHON` and `DAYCUBE_RECON_PYTHON`. The app starts the receiver without the
    variable of a pack that is being updated (`Packs::withhold_busy`), which the receiver reads as "not installed", and
    starts it again when that pack's update is over (as it does after an install). This is in the app, not in `capture-win`: the
    receiver's lookup (`environment_python`) is shared and knows nothing of a pack's state.
- **A failed update does not take the pack away.** If the sync or the fetch fails (offline, disk), the state goes back to
  `installed` with the old `lock` kept (or none, for a pack that had none) and `"update_failed": "<why>"`; the reason is also
  in `desktop.log` (`pack poses: update failed, the pack stays as it was: ...`) and the pack's own log, and the next start tries
  again. An update that a quit cut short is told the same way (`"update_failed": "the app quit during the update"`), not
  `failed` as an install is.
- **What `uv sync` leaves when it fails** (read in its behaviour, not its documentation, which does not promise atomicity;
  tried with uv 0.11.32 on Linux, in a scratch project): it downloads and unpacks every wheel it needs into the cache first, and
  only then removes the packages that change and installs the new ones. A failure of the network, before or partway through
  a download (an unreachable index; a connection cut after half of a file, with the other wheels already in the cache),
  stops it before anything in the environment is touched: the environment was byte for byte as it was, and the retry worked.
  A failure *after* it has begun to remove (a file that cannot be deleted; on Windows a library that a running process has
  open: "Access is denied") leaves the environment half changed: the package's metadata (`dist-info`) was gone while its
  module stayed, and the next `uv sync` repaired it. Nothing in the app copies the 5 GB environment to swap it in, so
  that case is left to the retry at the next start. The ordering above is what keeps our own processes from causing it.
- **What is still open.** The API starts other processes from the packs' interpreters while a job runs (the items' pose job,
  the 3D memory's recon, a painting) and still has `DAYCUBE_RECON_PYTHON`: nothing stops a person from starting one while an
  update runs. They run for seconds to minutes on a person's request, and an update that meets one fails at the removal and is
  retried at the next start (the case above). A person who drops a video during an update waits for it, as for an install.
- **Test**: `pack-update-test.ps1` (Windows PowerShell 5.1, a step after the video test in `desktop.yml`): with the pack the video
  test installed it rewrites the state's `lock` to a wrong value, removes the person model's weights (`-RemoveWeights`, CI
  only), starts the installed app in the self-test mode, sees the state go `installing` (with `updating`, the API's depth
  models not started and `/api/packs/poses` saying `updating`) and then `installed` with the shipped lock, sees the API's
  depth models start by themselves after it (`/api/health` leaves `off`, with no video dropped), and checks the log's lines,
  the weights and their notice, and that the app ends with nothing left running. It never touches the mouse or the screen. Its JSON and summary have the
  update's seconds.

## How it fits together

```
DayCube.exe (Tauri) ── tray, settings.json, job objects (children die with the app)
 ├─ viewer window ── http://127.0.0.1:<port>/  (token injected before the page's scripts, this origin only)
 ├─ runtime\core\python -m uvicorn ingest.desktop:create_desktop_app --factory
 │    /      the built viewer (index.html for its routes, hashed assets cached for a year)
 │    /api   the vault API, unchanged (its lifespan is run by the parent app)
 └─ runtime\core\python -m capture run --receive --gaze   (127.0.0.1:7700)
      ├─ runtime\gaze\pythonw -m gaze track
      └─ packs\speech, packs\recon, packs\poses, packs\painter (when installed)
```

- One origin: the viewer already calls `/api/...` (the Vite dev server proxies that prefix), so
  serving both from one loopback port needs no path, proxy or CORS change. The API port is 7701, or
  another free port when 7701 is taken (a running `viewer.cmd`).
- Token: the app reads `vault\.token` and runs a script in the viewer window, before the page, that
  sets `window.__DAYCUBE_DESKTOP__` only when the page's origin is the app's. `backendBridge.ts`
  starts with it, so Ask, notes, rename and reindex work without **Vault connection**. Links to other
  sites open in the default browser; the viewer window never navigates away from its origin and has
  no IPC. Only the app's local pages (startup, tools) can call its commands.
- Loopback only: the server answers requests addressed to `127.0.0.1` or `localhost` and refuses
  any other `Host`, so a web page that rebinds its own name to 127.0.0.1 (DNS rebinding) cannot
  read the vault's GET endpoints, which need no token.
- Python: uv's managed CPython 3.11 builds (python-build-standalone), copied as folders; packages
  installed by hash from `uv export --locked` of `services/capture-win` (with the `desktop` extra,
  which adds meaning search) and of `services/gaze`. The sources stay plain files found through a
  relative `daycube.pth`, so `PROJECT_ROOT` is the install's `src` folder.
- What the bundle leaves out (`Environment` in `bundle-runtimes.py`, each checked by importing and
  running what the app uses once the environment is assembled): COLMAP, which only the 3D pack runs;
  Open3D's notebook and web viewers (Plotly, Dash, Flask, Jupyter widgets) and renderer assets; the
  second copy of OpenCV; test suites, type stubs, headers, pip and setuptools. The standard library
  and third-party packages are shipped as bytecode alone, as Python's embeddable distribution ships
  its standard library; tracebacks inside them show the file and line without its text. DayCube's
  own sources stay sources.
- Two more, in the installed layout only (a checkout has no packs folder and no app file to start): `DAYCUBE_APP_EXE`
  (the running `DayCube.exe`, what the API starts to install a pack) and `DAYCUBE_PACKS` (the `packs` folder, where it
  reads the install's state and log).
- Variables the app sets for every Python child: `DAYCUBE_VAULT_ROOT`, `DAYCUBE_ENV_FILE`,
  `DAYCUBE_AUTO_RESTART=false` (code changes only with an app update), `DAYCUBE_GAZE_PYTHON`,
  `DAYCUBE_SPEECH_PYTHON`, `DAYCUBE_RECON_PYTHON`, `DAYCUBE_POSES_PYTHON`, `HF_HOME`, `FASTEMBED_CACHE_PATH`,
  `PYTHONNOUSERSITE=1`; `PYTHONHOME` and `PYTHONPATH` are removed.
- Logs, in `vault\logs`: `desktop.log` (what the app did), `desktop-api.log`,
  `desktop-receiver.log`, plus the receiver's own `capture.log` and `gaze.log` as before.

## Build

On Windows, from the repository:

```powershell
npm ci
npm run build                                                   # the viewer
uv run --no-project --python 3.11 python apps/desktop/scripts/bundle-runtimes.py
npm run build --workspace @daycube/desktop                      # NSIS installer in src-tauri\target\release\bundle\nsis
```

Development against a checkout's own environments: `DAYCUBE_DEV_ROOT=C:\DAYCUBE` then
`npm run tauri dev --workspace @daycube/desktop`. `DAYCUBE_RESOURCES=<folder>` runs a bundle made by
`bundle-runtimes.py` without installing it.

## Verification

- `cargo test` in `apps/desktop/src-tauri`: process trees end with their parent (job objects on
  Windows), restart and back-off, loopback HTTP, ports, the install layout and the variables passed to
  Python, settings and vault choice, the sign-in entry (Windows), the token script and navigation
  guard, packs (the poses pack's model fetch and its log, the `--install-pack` outcome), the self-test's
  judgement, the probe's GPU and frame-interval report read from `/__selftest` (present, absent, malformed) and the run waiting
  for it, the tray's status text.
- `services/ingest/tests/test_desktop.py`: one origin, route fallback, cache headers and 304s, loopback
  `Host` only, token rules under `/api`, the API's lifespan when mounted, the token probe, the request record, the GPU probe's
  report (`POST /__desktop/probe`: 204, 401 without the token, 400 for a body of another shape, answered back as `probe`).
- `apps/viewer/e2e/desktop.spec.ts`: an injected token is bound at load and authorizes Ask.
- `DayCube.exe --self-test --vault <dir> --report <file>`: starts as usual, then checks that the API
  answers, the window loaded the viewer and read its data, the injected token is on the page and
  accepted (a probe the app runs inside the window), and the receiver answers. A watchdog ends a
  stalled run with a report naming the last step. Exit code 0 only when all hold. The report says the API's
  `port` (0 where the app stopped before it chose one), and, not judged, the GPU the window draws with and its frame
  intervals ([above](#which-gpu-draws-the-window)).
- CI (`.github/workflows/desktop.yml`): builds the installer on `windows-latest`, installs it silently,
  seeds a vault with the installed Python, starts a receiver the way the checkout does, runs the
  self-test, checks the app took over that receiver, screenshots the window, and checks that no
  process from the install is left running after it exits.
  It then runs `apps/desktop/scripts/video-test.ps1`: with the `poses` pack not installed, it drops
  `fixtures/video-walk/walk.mp4` on the installed app's window with a real OLE drag and drop, checks that the job waits
  for the pack, asks for the install as the viewer's button does (`POST /api/packs/poses/install`), and checks the
  world once the job has run (it asks `GET /api/worlds` again every second for up to 60 s, and where the scan is never listed, `worlds-evidence.json` says why); the evidence is in the `daycube-windows` artifact under `smoke/video` (details: [the app's README](../apps/desktop/README.md)).

## Updates

Install a newer build over the old one: settings, the vault and installed packs are kept. The installer
closes a running DayCube first; its Python processes end with it (job objects). An in-app updater needs signed
releases (a signing key stored as a repository secret and a release workflow); it is not built in
until those exist, so the app carries no code that cannot run.
