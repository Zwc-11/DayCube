# DayCube for Windows

The Windows app: the interface (`apps/viewer`) in its own window, with the vault API, capture and
the eye tracker run from the tray. A Tauri 2 shell (`src-tauri/`), its own startup and tools pages
(`ui/`), and relocatable Python runtimes bundled from the repository's lockfiles
(`scripts/bundle-runtimes.py`). How it works, what it changes on the PC and how it is verified:
[docs/desktop.md](../../docs/desktop.md).

```powershell
npm ci; npm run build                                            # the interface
uv run --no-project --python 3.11 python apps/desktop/scripts/bundle-runtimes.py
npm run build --workspace @daycube/desktop                       # src-tauri\target\release\bundle\nsis
```

| Path | Does |
| --- | --- |
| `src-tauri/src/lib.rs` | Startup, the windows, the token handed to the viewer, commands for the app's own pages |
| `src-tauri/src/services.rs`, `process.rs` | Python services kept running; Windows job objects, so nothing outlives the app |
| `src-tauri/src/tray.rs`, `autostart.rs` | The tray; start at sign-in (the `DayCube capture` Run value) |
| `src-tauri/src/packs.rs` | Speech and 3D GPU packs, installed with the bundled uv from their lockfiles |
| `src-tauri/src/selftest.rs` | `DayCube.exe --self-test`: proof the install works, for CI |
| `scripts/smoke-test.ps1` | CI: silent install, self-test, screenshot, nothing left running |
| `scripts/video-test.ps1`, `scripts/DropFile.cs` | CI: the installed app scans a video dropped on its window ([below](#the-dropped-video-test)) |

## The dropped-video test

After the smoke test, the workflow step **Scan a dropped video in the installed app** runs
`scripts/video-test.ps1` on the same runner, with `fixtures/video-walk/walk.mp4` (a synthetic 20 s walk,
[its README](../../fixtures/video-walk/README.md)). It runs in Windows PowerShell 5.1 (`shell: powershell`), because its C# is compiled by the .NET Framework's compiler against `System.dll` and `System.Windows.Forms.dll`; pwsh 7's Roslyn compile does not see all the WinForms types by name. It proves the whole path a user takes:

1. `DayCube.exe --install-pack poses` installs the pose models' pack with the app's own code (the
   bundled uv, the locked environment, the depth models), and the app's `--self-test` starts on a new vault.
2. `DropFile.cs` drops the video on the app's window through OLE (`DoDragDrop`), as Explorer does, which
   only reaches the page if the window lets WebView2 take file drops (`.disable_drag_drop_handler()`).
   The API's record of the window's requests (`/__selftest`) must show the window's own
   `POST /api/videos` with its token, answered 202. A control window in the same script is dropped on first:
   where the runner cannot do an OLE drop at all, the result says `os_drop: not testable on this runner`
   (an environment limit, not the app's failure) and the script POSTs the video as the page would.
3. The scan must end in a moment under 2026-10-21 whose `scene.json` has a mesh with triangles and its
   frames, an empty `inbox\videos`, and a `scan` in `GET /api/worlds`; then the window is photographed.
4. The depth models must be ready (`/api/health`) before the drop. The scan's latency is read from
   `vault\logs\scans.jsonl`: on a GPU the first 3D frame must be drawn within 3 s of the drop (the owner's
   number; from the viewer's own report after a window drop, else `first_live_ms` where the script POSTs);
   on a CPU it is only recorded.
5. A normal close, then force; no process from the install or from `packs\` may be left.

Evidence is in the `daycube-windows` artifact, under `smoke/video`: `video-test.json` (every number: the
pack's and the models' size and install time, seconds from the drop to the world, triangles, fused frames,
keyframes, the depth models' load and warm-up, the scan's latency from `logs\scans.jsonl`, and where the script POSTs the video, the job's messages with their seconds), `world.png`, `selftest.json`, `window-requests.json`,
`install-pack.txt`, `poses.log` and `vault-logs`.
