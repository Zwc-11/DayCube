//! GPU packs: the speech worker's, the 3D/memories (recon), the 3D from video (poses) and the imagined views
//! (painter) environments. Each is CUDA PyTorch, 3–7 GB, over the 2 GB that an installer or a release file may hold, so the app
//! installs them on request with its bundled uv, from the same pyproject.toml and uv.lock the repository
//! uses (``uv sync --locked``), into ``%LOCALAPPDATA%\app.daycube.desktop\packs\<name>``. A pack may have a
//! step after that (``after_sync``). Their output goes to ``packs\<name>.log``; the tools page shows its end.

use serde::Serialize;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::{Arc, Mutex};

use crate::layout::{Layout, PACKS, PAINTER, POSES};
use crate::process::Tree;
use crate::services::{now, tail};

#[derive(Clone, Debug, Default, Serialize)]
pub struct PackState {
    pub installed: bool,
    pub installing: bool,
    pub failed: Option<String>,
    pub log: String,
}

#[derive(Clone, PartialEq)]
enum Install {
    Running,
    Done,
    Failed(String),
}

/// Each pack's install in this run of the app.
#[derive(Default)]
pub struct Packs(Arc<Mutex<HashMap<String, Install>>>);

/// What ``packs/<name>.state`` says of the pack's install, as the vault API reads it (``ingest/api/packs.py``): it
/// lives beyond this run of the app, which its in-memory ``Install`` does not.
const INSTALLING: &str = "installing";
const INSTALLED: &str = "installed";
const FAILED: &str = "failed";
/// What an install that the app did not see to its end is rewritten as when the app next starts.
pub const INTERRUPTED: &str = "the app quit during the install";
/// A reader that has the state file open (Python on Windows opens without ``FILE_SHARE_DELETE``) makes the rename over
/// it fail for as long as it reads: a few bytes, so a few tries a few milliseconds apart.
const RENAME_TRIES: u32 = 10;
const RENAME_WAIT: std::time::Duration = std::time::Duration::from_millis(20);

/// The uv command that installs ``name``: the pack's own project, locked, into the packs folder,
/// on the app's own Python (no download of another one).
pub fn sync_command(layout: &Layout, uv: &Path, name: &str) -> Command {
    let mut command = Command::new(uv);
    command
        .args(["sync", "--locked", "--no-dev", "--project"])
        .arg(layout.src.join("services").join(name))
        .arg("--python")
        .arg(&layout.core)
        .env("UV_PROJECT_ENVIRONMENT", layout.packs.join(name))
        .env("UV_CACHE_DIR", layout.packs.join(".uv-cache"))
        .env("UV_PYTHON_DOWNLOADS", "never")
        .env("UV_LINK_MODE", "copy")
        .env("NO_COLOR", "1")
        .env_remove("VIRTUAL_ENV")
        .stdin(Stdio::null());
    command
}

/// The model the painter pack downloads, and the one ``ingest.imagined.job`` asks ``paint.py`` for (Apache-2.0,
/// 19.04 GB). A test in the ingest service reads this line, so that the two cannot drift apart.
pub const PAINTER_MODEL: &str = "Wan-AI/Wan2.1-VACE-1.3B-diffusers";

/// What a failed ``after_sync`` says: it fetches the pack's models.
fn fetch_failed(name: &str) -> &'static str {
    if name == PAINTER {
        "the painting model could not be fetched"
    } else {
        "the depth models could not be fetched"
    }
}

/// The command that runs once ``uv sync`` has built the pack ``name``, with the same log; None for a pack with
/// nothing more to do. ``poses`` downloads its models now (``poses.py --fetch``, into the model cache, 1.8 GB), so
/// that the first scan of a dropped video does not wait for them; ``painter`` downloads the painting model
/// (``paint.py --fetch``, 19 GB), so that the first painting does not.
pub fn after_sync(layout: &Layout, name: &str) -> Option<Command> {
    let services = layout.src.join("services");
    let (script, args): (PathBuf, Vec<&str>) = match name {
        POSES => (services.join("ingest").join("ingest").join("items").join("poses.py"), vec!["--fetch"]),
        PAINTER => (services.join("painter").join("paint.py"), vec!["--fetch", PAINTER_MODEL]),
        _ => return None,
    };
    let mut command = Command::new(layout.pack_interpreter(name));
    command
        .arg(script)
        .args(args)
        .envs(layout.model_cache())
        .env("PYTHONNOUSERSITE", "1")
        .env("PYTHONUTF8", "1")
        .env("NO_COLOR", "1")
        .env("HF_HUB_DISABLE_PROGRESS_BARS", "1") // the log's end is shown on the tools page: lines, not progress updates
        .env_remove("VIRTUAL_ENV")
        .stdin(Stdio::null());
    Some(command)
}

fn log_path(layout: &Layout, name: &str) -> PathBuf {
    layout.packs.join(format!("{name}.log"))
}

pub fn state_path(packs: &Path, name: &str) -> PathBuf {
    packs.join(format!("{name}.state"))
}

/// ``packs/<name>.state``: ``{"state": "installing", "at": <unix s>}`` when an install starts, ``{"state": "installed",
/// "at": ..}`` or ``{"state": "failed", "why": <``PackState::failed``>, "at": ..}`` when it ends. Written to a file beside
/// it and renamed over it, so that a reader never sees half of one. A failure to write is the log's and the caller's
/// to ignore: the install goes on, and the API sees no state.
fn write_state(packs: &Path, name: &str, state: &str, why: Option<&str>) -> std::io::Result<()> {
    std::fs::create_dir_all(packs)?;
    let mut body = serde_json::json!({ "state": state, "at": now() });
    if let Some(why) = why {
        body["why"] = serde_json::Value::from(why);
    }
    let (path, temp) = (state_path(packs, name), packs.join(format!("{name}.state.tmp")));
    std::fs::write(&temp, body.to_string())?;
    let mut tries = 0;
    loop {
        tries += 1;
        match std::fs::rename(&temp, &path) {
            Ok(()) => return Ok(()),
            Err(e) if tries >= RENAME_TRIES => {
                let _ = std::fs::remove_file(&temp);
                return Err(e);
            }
            Err(_) => std::thread::sleep(RENAME_WAIT),
        }
    }
}

fn note_state(packs: &Path, name: &str, state: &str, why: Option<&str>) {
    if let Err(e) = write_state(packs, name, state, why) {
        eprintln!("DayCube: could not write {}: {e}", state_path(packs, name).display());
    }
}

/// The ``state`` of ``packs/<name>.state``, None where the file is missing or not what ``write_state`` writes.
fn read_state(packs: &Path, name: &str) -> Option<String> {
    let text = std::fs::read_to_string(state_path(packs, name)).ok()?;
    let value: serde_json::Value = serde_json::from_str(&text).ok()?;
    value.get("state")?.as_str().map(str::to_string)
}

impl Packs {
    pub fn state(&self, layout: &Layout, name: &str) -> PackState {
        let last = self.0.lock().unwrap().get(name).cloned();
        PackState {
            installed: layout.pack_python(name, false).is_some(),
            installing: last == Some(Install::Running),
            failed: match last {
                Some(Install::Failed(why)) => Some(why),
                _ => None,
            },
            log: tail(&log_path(layout, name), 4000),
        }
    }

    /// Start installing ``name`` in the background (``uv sync``, then its ``after_sync``); ``done`` runs after a success.
    pub fn install(&self, layout: &Layout, name: &str, done: impl FnOnce() + Send + 'static) -> Result<(), String> {
        if !PACKS.contains(&name) {
            return Err(format!("no pack named {name}"));
        }
        let uv = layout
            .uv
            .clone()
            .ok_or("this build has no bundled uv; in a checkout, run uv sync --project services/<name>")?;
        if self.0.lock().unwrap().insert(name.to_string(), Install::Running) == Some(Install::Running) {
            return Err(format!("{name} is already installing"));
        }
        let (log, mut command) = (log_path(layout, name), sync_command(layout, &uv, name));
        let then = after_sync(layout, name);
        let (jobs, name, packs) = (self.0.clone(), name.to_string(), layout.packs.clone());
        note_state(&packs, &name, INSTALLING, None);
        std::thread::spawn(move || {
            let outcome = run(&mut command, &log, false).and_then(|()| match then {
                Some(mut then) => {
                    run(&mut then, &log, true).map_err(|_| format!("{}; see {}", fetch_failed(&name), log.display()))
                }
                None => Ok(()),
            });
            let ok = outcome.is_ok();
            match &outcome {
                Ok(()) => note_state(&packs, &name, INSTALLED, None),
                Err(why) => note_state(&packs, &name, FAILED, Some(why)),
            }
            jobs.lock().unwrap().insert(name, outcome.map_or_else(Install::Failed, |()| Install::Done));
            if ok {
                done();
            }
        });
        Ok(())
    }

    /// At the app's start: an ``installing`` state file belongs to an app that quit before the install ended (this run
    /// has begun none), so it is rewritten as ``failed``, for the API to say so; every other file is left as it is.
    /// The names of the packs it did that for.
    pub fn reset_interrupted(&self, layout: &Layout) -> Vec<String> {
        let running = self.0.lock().unwrap();
        let mut reset = Vec::new();
        for name in PACKS {
            if running.get(name) != Some(&Install::Running)
                && read_state(&layout.packs, name).as_deref() == Some(INSTALLING)
            {
                note_state(&layout.packs, name, FAILED, Some(INTERRUPTED));
                reset.push(name.to_string());
            }
        }
        reset
    }

    /// ``DayCube.exe --install-pack``: the install above, waited for. What to print (the log's end, then the
    /// outcome) and whether it worked; an unknown pack, or a build with no uv, is a failure with its reason.
    pub fn install_and_wait(&self, layout: &Layout, name: &str) -> (String, bool) {
        if let Err(why) = self.install(layout, name, || {}) {
            return (why, false);
        }
        while self.state(layout, name).installing {
            std::thread::sleep(std::time::Duration::from_millis(200));
        }
        let state = self.state(layout, name);
        match state.failed {
            Some(why) => (format!("{}\n{why}", state.log), false),
            None => (format!("{}\n{name}: installed", state.log), true),
        }
    }
}

/// Run ``command`` to its end with its output in ``log``: replacing what was there, or (``append``) after it.
fn run(command: &mut Command, log: &Path, append: bool) -> Result<(), String> {
    if let Some(dir) = log.parent() {
        std::fs::create_dir_all(dir).map_err(|e| e.to_string())?;
    }
    let mut options = std::fs::OpenOptions::new();
    options.create(true);
    let file = if append { options.append(true) } else { options.write(true).truncate(true) }
        .open(log)
        .map_err(|e| e.to_string())?;
    command.stdout(file.try_clone().map_err(|e| e.to_string())?).stderr(file);
    let program = Path::new(command.get_program()).file_stem().unwrap_or_default().to_string_lossy().into_owned();
    let mut tree = Tree::spawn(command).map_err(|e| format!("could not start {program}: {e}"))?;
    loop {
        match tree.try_wait() {
            Ok(Some(status)) if status.success() => return Ok(()),
            Ok(Some(status)) => return Err(format!("{program} failed ({status}); see {}", log.display())),
            Ok(None) => std::thread::sleep(std::time::Duration::from_millis(200)),
            Err(e) => return Err(e.to_string()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ffi::{OsStr, OsString};
    #[cfg(unix)]
    use std::sync::atomic::{AtomicBool, Ordering};

    #[test]
    fn sync_command_is_locked_and_kept_out_of_the_install_folder() {
        let layout = Layout::installed(Path::new("/app/res"), PathBuf::from("/data/packs"));
        let command = sync_command(&layout, Path::new("/app/res/runtime/uv"), "speech");
        let args: Vec<_> = command.get_args().collect();
        assert_eq!(&args[..3], ["sync", "--locked", "--no-dev"]);
        // Paths compare by component: Windows joins with `\`.
        let project = Path::new("/app/res").join("src").join("services").join("speech");
        assert!(args.iter().any(|a| Path::new(a) == project), "{args:?}");
        let envs: HashMap<_, _> = command.get_envs().filter_map(|(k, v)| Some((k.to_os_string(), v?))).collect();
        assert_eq!(Path::new(envs[&OsString::from("UV_PROJECT_ENVIRONMENT")]), Path::new("/data/packs").join("speech"));
        assert_eq!(envs[&OsString::from("UV_PYTHON_DOWNLOADS")], "never");
    }

    #[test]
    fn only_the_poses_and_painter_packs_have_a_step_after_their_sync_and_it_fetches_the_models_into_the_cache() {
        let layout = Layout::installed(Path::new("/app/res"), PathBuf::from("/data/packs"));
        assert!(after_sync(&layout, "speech").is_none() && after_sync(&layout, "recon").is_none());
        let fetch = after_sync(&layout, "poses").unwrap();
        assert_eq!(Path::new(fetch.get_program()), layout.pack_interpreter("poses"));
        let args: Vec<_> = fetch.get_args().collect();
        let script = Path::new("/app/res").join("src").join("services").join("ingest").join("ingest");
        assert_eq!(args.len(), 2);
        assert_eq!(Path::new(args[0]), script.join("items").join("poses.py"));
        assert_eq!(args[1], "--fetch");
        let envs: HashMap<_, _> = fetch.get_envs().collect();
        let var = |name: &str| envs[OsStr::new(name)].map(Path::new);
        let cache = Path::new("/data").join("cache");
        assert_eq!(var("HF_HOME"), Some(cache.join("huggingface").as_path()));
        assert_eq!(var("FASTEMBED_CACHE_PATH"), Some(cache.join("fastembed").as_path()));
        for name in ["PYTHONNOUSERSITE", "PYTHONUTF8", "NO_COLOR", "HF_HUB_DISABLE_PROGRESS_BARS"] {
            assert_eq!(var(name), Some(Path::new("1")), "{name}");
        }
        assert_eq!(var("VIRTUAL_ENV"), None, "removed, not inherited");
    }

    #[test]
    fn the_painter_pack_downloads_the_painting_model_with_its_own_script_into_the_same_cache() {
        let layout = Layout::installed(Path::new("/app/res"), PathBuf::from("/data/packs"));
        let fetch = after_sync(&layout, "painter").unwrap();
        assert_eq!(Path::new(fetch.get_program()), layout.pack_interpreter("painter"));
        let args: Vec<_> = fetch.get_args().collect();
        assert_eq!(args.len(), 3);
        // The file is the pack's own (``services/painter/paint.py``, which imports nothing of the core's), not poses.py.
        let script = Path::new("/app/res").join("src").join("services").join("painter").join("paint.py");
        assert_eq!(Path::new(args[0]), script);
        assert_eq!([args[1], args[2]], [OsStr::new("--fetch"), OsStr::new("Wan-AI/Wan2.1-VACE-1.3B-diffusers")]);
        assert_eq!(PAINTER_MODEL, "Wan-AI/Wan2.1-VACE-1.3B-diffusers");
        let envs: HashMap<_, _> = fetch.get_envs().collect();
        let cache = Path::new("/data").join("cache").join("huggingface");
        assert_eq!(envs[OsStr::new("HF_HOME")].map(Path::new), Some(cache.as_path()), "where a painting looks for it");
        assert_eq!(envs[OsStr::new("HF_HUB_DISABLE_PROGRESS_BARS")], Some(OsStr::new("1")));
        assert_eq!(envs[OsStr::new("VIRTUAL_ENV")], None, "removed, not inherited");
    }

    #[test]
    fn a_pack_installs_from_its_own_project_and_the_painters_is_the_painters() {
        let layout = Layout::installed(Path::new("/app/res"), PathBuf::from("/data/packs"));
        let command = sync_command(&layout, Path::new("/app/res/runtime/uv"), "painter");
        let project = Path::new("/app/res").join("src").join("services").join("painter");
        assert!(command.get_args().any(|a| Path::new(a) == project), "{:?}", command.get_args().collect::<Vec<_>>());
        let envs: HashMap<_, _> = command.get_envs().filter_map(|(k, v)| Some((k.to_os_string(), v?))).collect();
        assert_eq!(
            Path::new(envs[&OsString::from("UV_PROJECT_ENVIRONMENT")]),
            Path::new("/data/packs").join("painter")
        );
        assert_eq!(
            envs[&OsString::from("UV_LINK_MODE")],
            "copy",
            "files are copied into the pack, never linked to the cache"
        );
    }

    #[test]
    fn a_failed_fetch_names_the_models_it_was_for() {
        assert_eq!(fetch_failed("poses"), "the depth models could not be fetched");
        assert_eq!(fetch_failed("painter"), "the painting model could not be fetched");
    }

    #[test]
    fn unknown_pack_and_missing_uv_are_refused() {
        let layout = Layout::installed(Path::new("/nonexistent"), PathBuf::from("/nonexistent/packs"));
        let packs = Packs::default();
        assert!(packs.install(&layout, "bitcoin", || {}).unwrap_err().contains("no pack"));
        assert!(packs.install(&layout, "speech", || {}).unwrap_err().contains("uv"));
        assert!(!packs.state(&layout, "speech").installed);
        // The same words, on the command line, with a failing exit code's reason.
        assert_eq!(packs.install_and_wait(&layout, "bitcoin"), ("no pack named bitcoin".to_string(), false));
    }

    fn temp(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("daycube-pack-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    /// A stand-in program: a shell script.
    #[cfg(unix)]
    fn script(path: &Path, body: &str) {
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(path, format!("#!/bin/sh\n{body}\n")).unwrap();
        std::fs::set_permissions(path, std::os::unix::fs::PermissionsExt::from_mode(0o755)).unwrap();
    }

    #[cfg(unix)]
    fn wait(packs: &Packs, layout: &Layout, name: &str) -> PackState {
        let start = std::time::Instant::now();
        while packs.state(layout, name).installing {
            assert!(start.elapsed() < std::time::Duration::from_secs(10));
            std::thread::sleep(std::time::Duration::from_millis(50));
        }
        packs.state(layout, name)
    }

    #[cfg(unix)]
    #[test]
    fn a_failed_install_is_reported_with_its_log() {
        let dir = temp("fail");
        // A stand-in uv that prints to both streams and fails.
        script(&dir.join("uv"), "echo resolving\necho 'error: no network' >&2\nexit 2");
        let mut layout = Layout::installed(&dir, dir.join("packs"));
        layout.uv = Some(dir.join("uv"));
        let packs = Packs::default();
        packs.install(&layout, "speech", || panic!("must not run after a failure")).unwrap();
        assert!(packs.install(&layout, "speech", || {}).unwrap_err().contains("already"));
        let state = wait(&packs, &layout, "speech");
        assert!(state.failed.unwrap().contains("uv failed"));
        assert!(state.log.contains("resolving") && state.log.contains("error: no network"), "{}", state.log);
    }

    #[cfg(unix)]
    #[test]
    fn the_log_is_replaced_by_the_first_command_and_added_to_by_the_next() {
        let dir = temp("log");
        let log = dir.join("poses.log");
        let sh = |echo: &str| {
            let mut command = Command::new("sh");
            command.args(["-c", &format!("echo {echo}; echo {echo}-err >&2")]);
            command
        };
        std::fs::write(&log, "last run\n").unwrap();
        run(&mut sh("sync"), &log, false).unwrap();
        assert_eq!(std::fs::read_to_string(&log).unwrap(), "sync\nsync-err\n");
        run(&mut sh("fetch"), &log, true).unwrap();
        assert_eq!(std::fs::read_to_string(&log).unwrap(), "sync\nsync-err\nfetch\nfetch-err\n");
        let mut failing = Command::new("sh");
        failing.args(["-c", "exit 3"]);
        let failed = run(&mut failing, &log, true).unwrap_err();
        assert!(failed.contains("sh failed") && failed.contains("poses.log"), "{failed}");
    }

    /// A layout whose uv and pack ``name``'s interpreter are stand-ins: uv succeeds, the interpreter runs ``fetch``.
    #[cfg(unix)]
    fn pack_layout(dir: &Path, name: &str, fetch: &str) -> Layout {
        script(&dir.join("uv"), "echo \"synced $UV_PROJECT_ENVIRONMENT\"");
        let mut layout = Layout::installed(dir, dir.join("packs"));
        layout.uv = Some(dir.join("uv"));
        script(&layout.pack_interpreter(name), fetch);
        layout
    }

    #[cfg(unix)]
    fn poses_layout(dir: &Path, fetch: &str) -> Layout {
        pack_layout(dir, "poses", fetch)
    }

    #[cfg(unix)]
    #[test]
    fn the_poses_pack_fetches_its_models_after_the_sync_into_the_same_log() {
        let dir = temp("fetch");
        let layout = poses_layout(&dir, "echo \"fetching $2 into $HF_HOME\"");
        let packs = Packs::default();
        let done = std::sync::Arc::new(AtomicBool::new(false));
        let after = done.clone();
        packs.install(&layout, "poses", move || after.store(true, Ordering::SeqCst)).unwrap();
        let state = wait(&packs, &layout, "poses");
        assert!(state.failed.is_none() && state.installed, "{state:?}");
        // uv's lines, then the fetch's, in the one log.
        let synced = state.log.find("synced").expect(&state.log);
        let cache = dir.join("cache").join("huggingface");
        let fetched = state.log.find(&format!("fetching --fetch into {}", cache.display())).expect(&state.log);
        assert!(synced < fetched);
        assert!(done.load(Ordering::SeqCst), "what follows an install (the receiver's restart) ran");
    }

    #[cfg(unix)]
    #[test]
    fn the_painter_pack_fetches_its_model_after_the_sync_into_the_same_log() {
        let dir = temp("painter");
        // The stand-in interpreter says what it was asked: the script, the flag and the model (``$1``, ``$2``, ``$3``).
        let layout = pack_layout(&dir, "painter", "echo \"$(basename $1) $2 $3 into $HF_HOME\"");
        let packs = Packs::default();
        let done = std::sync::Arc::new(AtomicBool::new(false));
        let after = done.clone();
        packs.install(&layout, "painter", move || after.store(true, Ordering::SeqCst)).unwrap();
        let state = wait(&packs, &layout, "painter");
        assert!(state.failed.is_none() && state.installed, "{state:?}");
        let synced = state.log.find("synced").expect(&state.log);
        let cache = dir.join("cache").join("huggingface");
        let asked = format!("paint.py --fetch {PAINTER_MODEL} into {}", cache.display());
        let fetched = state.log.find(&asked).expect(&state.log);
        assert!(synced < fetched);
        assert!(done.load(Ordering::SeqCst), "what follows an install (the receiver's restart) ran");
        // The pack's state is its own: the poses pack is not installed by it.
        assert!(!packs.state(&layout, "poses").installed);
    }

    #[cfg(unix)]
    #[test]
    fn a_painting_model_that_cannot_be_fetched_fails_the_install_and_names_the_log() {
        let dir = temp("nopaint");
        let layout = pack_layout(&dir, "painter", "echo 'paint: no route to the hub' >&2\nexit 1");
        let packs = Packs::default();
        packs.install(&layout, "painter", || panic!("must not run after a failure")).unwrap();
        let why = wait(&packs, &layout, "painter").failed.unwrap();
        assert_eq!(
            why,
            format!("the painting model could not be fetched; see {}", dir.join("packs").join("painter.log").display())
        );
    }

    #[cfg(unix)]
    #[test]
    fn models_that_cannot_be_fetched_fail_the_install_and_name_the_log() {
        let dir = temp("nofetch");
        let layout = poses_layout(&dir, "echo 'poses: no route to the hub' >&2\nexit 1");
        let packs = Packs::default();
        packs.install(&layout, "poses", || panic!("must not run after a failure")).unwrap();
        let state = wait(&packs, &layout, "poses");
        let why = state.failed.unwrap();
        assert_eq!(
            why,
            format!("the depth models could not be fetched; see {}", dir.join("packs").join("poses.log").display())
        );
        assert!(state.log.contains("synced") && state.log.contains("no route to the hub"), "{}", state.log);
    }

    /// The state file's content, parsed: what the API reads.
    fn state_file(packs: &Path, name: &str) -> serde_json::Value {
        let text = std::fs::read_to_string(state_path(packs, name)).expect("a state file");
        serde_json::from_str(&text).expect(&text)
    }

    #[cfg(unix)]
    #[test]
    fn the_state_file_says_installing_while_the_install_runs_and_installed_when_it_worked() {
        let dir = temp("state-ok");
        let go = dir.join("go");
        // A uv that waits for the test to say go, so that the state in the middle of the install can be read.
        script(&dir.join("uv"), &format!("while [ ! -e '{}' ]; do sleep 0.05; done\necho synced", go.display()));
        let mut layout = Layout::installed(&dir, dir.join("packs"));
        layout.uv = Some(dir.join("uv"));
        script(&layout.pack_interpreter("poses"), "echo fetched");
        let (packs, before) = (Packs::default(), now());
        packs.install(&layout, "poses", || {}).unwrap();
        let running = state_file(&layout.packs, "poses");
        assert_eq!(running["state"], "installing");
        assert!(running["at"].as_u64().unwrap() >= before, "{running}");
        assert!(running.get("why").is_none());
        std::fs::write(&go, "").unwrap();
        wait(&packs, &layout, "poses");
        let done = state_file(&layout.packs, "poses");
        assert_eq!(done["state"], "installed");
        assert!(done["at"].as_u64().unwrap() >= running["at"].as_u64().unwrap());
        assert!(done.get("why").is_none());
        assert!(!layout.packs.join("poses.state.tmp").exists(), "renamed over the file, not left beside it");
        assert!(!state_path(&layout.packs, "speech").exists(), "a pack that was not installed has no file");
    }

    #[cfg(unix)]
    #[test]
    fn the_state_file_of_a_failed_install_has_the_reason_the_app_reports() {
        // uv fails.
        let dir = temp("state-uv");
        script(&dir.join("uv"), "echo resolving\necho 'error: no network' >&2\nexit 2");
        let mut layout = Layout::installed(&dir, dir.join("packs"));
        layout.uv = Some(dir.join("uv"));
        let packs = Packs::default();
        packs.install(&layout, "speech", || {}).unwrap();
        let why = wait(&packs, &layout, "speech").failed.unwrap();
        let file = state_file(&layout.packs, "speech");
        assert_eq!((file["state"].as_str(), file["why"].as_str()), (Some("failed"), Some(why.as_str())));
        assert!(why.contains("uv failed") && file["at"].as_u64().unwrap() > 0, "{file}");

        // The models cannot be fetched: the reason is the one the tools page shows, with the log's path.
        let dir = temp("state-fetch");
        let layout = poses_layout(&dir, "echo 'poses: no route to the hub' >&2\nexit 1");
        let packs = Packs::default();
        packs.install(&layout, "poses", || {}).unwrap();
        let why = wait(&packs, &layout, "poses").failed.unwrap();
        let file = state_file(&layout.packs, "poses");
        assert_eq!((file["state"].as_str(), file["why"].as_str()), (Some("failed"), Some(why.as_str())));
        assert!(why.starts_with("the depth models could not be fetched"), "{why}");

        // A second install over a failed one starts again: installing, then installed.
        let layout = poses_layout(&dir, "echo fetched");
        packs.install(&layout, "poses", || {}).unwrap();
        wait(&packs, &layout, "poses");
        let file = state_file(&layout.packs, "poses");
        assert_eq!(file["state"], "installed");
        assert!(file.get("why").is_none(), "the old reason is gone: {file}");
    }

    #[test]
    fn a_state_file_is_replaced_whole_and_nothing_is_left_beside_it() {
        let dir = temp("state-write");
        write_state(&dir, "poses", INSTALLING, None).unwrap();
        write_state(&dir, "poses", FAILED, Some("a reason, with \"quotes\" and a path C:\\x\\y")).unwrap();
        let file = state_file(&dir, "poses");
        assert_eq!(file["state"], "failed");
        assert_eq!(file["why"], "a reason, with \"quotes\" and a path C:\\x\\y");
        let names: Vec<_> = std::fs::read_dir(&dir).unwrap().map(|e| e.unwrap().file_name()).collect();
        assert_eq!(names, [OsString::from("poses.state")]);
    }

    #[test]
    fn an_install_that_a_quit_app_left_installing_is_failed_at_the_next_start_and_no_other_state_is_touched() {
        let dir = temp("state-reset");
        let layout = Layout::installed(&dir, dir.join("packs"));
        write_state(&layout.packs, "poses", INSTALLING, None).unwrap();
        write_state(&layout.packs, "painter", INSTALLED, None).unwrap();
        write_state(&layout.packs, "speech", FAILED, Some("uv failed")).unwrap();
        std::fs::write(state_path(&layout.packs, "recon"), "not json at all").unwrap();
        let (painter, speech) = (state_file(&layout.packs, "painter"), state_file(&layout.packs, "speech"));
        let packs = Packs::default();
        assert_eq!(packs.reset_interrupted(&layout), ["poses"]);
        let poses = state_file(&layout.packs, "poses");
        assert_eq!((poses["state"].as_str(), poses["why"].as_str()), (Some("failed"), Some(INTERRUPTED)));
        assert_eq!(INTERRUPTED, "the app quit during the install");
        assert_eq!(state_file(&layout.packs, "painter"), painter, "an install that ended is not touched");
        assert_eq!(state_file(&layout.packs, "speech"), speech);
        assert_eq!(std::fs::read_to_string(state_path(&layout.packs, "recon")).unwrap(), "not json at all");
        assert!(packs.reset_interrupted(&layout).is_empty(), "failed is not installing: once is enough");
        // No file at all (an app that never installed a pack, or one from before the files) is no state.
        assert!(Packs::default().reset_interrupted(&Layout::installed(&dir, dir.join("none"))).is_empty());
    }

    #[cfg(unix)]
    #[test]
    fn the_command_line_install_waits_and_reports_the_log_and_the_outcome() {
        let dir = temp("cli");
        let packs = Packs::default();
        let layout = poses_layout(&dir, "echo fetched");
        let (printed, ok) = packs.install_and_wait(&layout, "poses");
        assert!(ok && printed.contains("fetched") && printed.ends_with("poses: installed"), "{printed}");
        let layout = poses_layout(&temp("cli-bad"), "echo nope >&2\nexit 1");
        let (printed, ok) = Packs::default().install_and_wait(&layout, "poses");
        assert!(!ok && printed.contains("nope") && printed.contains("could not be fetched"), "{printed}");
    }
}
