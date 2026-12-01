//! GPU packs: the speech worker's, the 3D/memories (recon), the 3D from video (poses) and the imagined views
//! (painter) environments. Each is CUDA PyTorch, 3–7 GB, over the 2 GB that an installer or a release file may hold, so the app
//! installs them on request with its bundled uv, from the same pyproject.toml and uv.lock the repository
//! uses (``uv sync --locked``), into ``%LOCALAPPDATA%\app.daycube.desktop\packs\<name>``. A pack may have a
//! step after that (``after_sync``). Their output goes to ``packs\<name>.log``; the tools page shows its end.
//!
//! An installed pack follows the app: ``packs\<name>.state`` records the sha256 of the ``uv.lock`` the pack was synced
//! to, and when the app starts and ships another one (or the file has none: a pack installed before it was recorded),
//! ``stage_updates`` and ``run_staged`` run the same install again in the background, as an *update* (``Kind::Update``): the
//! pack stays usable if that fails, and nothing runs from it meanwhile.

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::ffi::OsString;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use crate::layout::{Layout, PACKS, PAINTER, POSES};
use crate::process::Tree;
use crate::services::{now, tail};

#[derive(Clone, Debug, Default, Serialize)]
pub struct PackState {
    pub installed: bool,
    pub installing: bool,
    /// The install that is running is an update of the installed pack to the app's lock (the tools window says "updating").
    pub updating: bool,
    pub failed: Option<String>,
    pub log: String,
}

#[derive(Clone, PartialEq)]
enum Install {
    Running,
    /// An update of an installed pack to the app's lock (``Kind::Update``) is running.
    Updating,
    Done,
    Failed(String),
}

impl Install {
    fn running(&self) -> bool {
        matches!(self, Install::Running | Install::Updating)
    }
}

/// What an install is for. An update (a pack that is installed and whose lock is not the app's: ``stage_updates``) is the
/// same sync and fetch into the same folder, through the same path, so ``<name>.state`` reads ``installing`` while it runs;
/// but a pack that was installed is still installed when it fails (``installed`` with the lock it had and why the update
/// failed), and is tried again at the next start.
#[derive(Clone, Copy, PartialEq)]
enum Kind {
    Install,
    Update,
}

/// Each pack's install in this run of the app, and the updates it has decided on and not yet run (``stage_updates``).
#[derive(Default)]
pub struct Packs {
    jobs: Arc<Mutex<HashMap<String, Install>>>,
    /// ``stage_updates`` has looked at the packs: it does so once in a run of the app.
    looked: AtomicBool,
    staged: Mutex<Vec<Begun>>,
}

/// An install or update that has been decided on and marked (in memory, and ``installing`` in ``<name>.state``) and whose
/// commands are not running yet.
struct Begun {
    name: String,
    kind: Kind,
    log: PathBuf,
    packs: PathBuf,
    sync: Command,
    then: Option<Command>,
    /// The lock this run syncs to, and (for an update) the one the pack was synced to before it, which a failed update leaves.
    shipped: Option<String>,
    before: Option<String>,
}

/// What ``packs/<name>.state`` says of the pack's install, as the vault API reads it (``ingest/api/packs.py``): it
/// lives beyond this run of the app, which its in-memory ``Install`` does not.
const INSTALLING: &str = "installing";
const INSTALLED: &str = "installed";
const FAILED: &str = "failed";
/// What an install that the app did not see to its end is rewritten as when the app next starts.
pub const INTERRUPTED: &str = "the app quit during the install";
/// ...and an *update* that it did not see to its end: the pack was usable before the update began, and stays installed.
pub const INTERRUPTED_UPDATE: &str = "the app quit during the update";
/// A reader that has the state file open (Python on Windows opens without ``FILE_SHARE_DELETE``) makes the rename over
/// it fail for as long as it reads: a few bytes, so a few tries a few milliseconds apart.
const RENAME_TRIES: u32 = 10;
const RENAME_WAIT: Duration = Duration::from_millis(20);
/// How often an install or an update that is waited for is looked at: a state change is seen well inside a second, and
/// the look is a lock on a map.
const POLL: Duration = Duration::from_millis(200);
/// How much of a lock's sha256 a log line shows: enough to tell two locks apart on sight, and what the person who asked for
/// the line wanted (12 hexadecimal digits are 48 bits: two locks collide with one chance in 2.8e14).
const SHOWN_HASH: usize = 12;
/// The packs the receiver runs workers from, and the variable that names each interpreter (``Layout::python_env``): its speech
/// worker and the eye tracker's PyTorch (``capture.supervise``) from ``speech``, its memory maker (``capture.memories``) from ``recon``.
pub const RECEIVER_VARS: [(&str, &str); 2] = [("speech", "DAYCUBE_SPEECH_PYTHON"), ("recon", "DAYCUBE_RECON_PYTHON")];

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

/// ``packs/<name>.state``, which the vault API reads (``ingest/api/packs.py``: ``state``, ``why`` and ``at``) and this app
/// reads at its start (the rest). JSON, ``{"state": "installing", "at": <unix s>}`` when an install starts,
/// ``{"state": "installed", "at": .., "lock": <sha256>}`` or ``{"state": "failed", "why": <``PackState::failed``>, "at": ..}``
/// when it ends. A file from before a field was added has none of it, and still reads.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
struct StateFile {
    state: String,
    #[serde(default)]
    at: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    why: Option<String>,
    /// The sha256 (lower-case hexadecimal) of the ``uv.lock`` the pack was last synced to, as the app ships it
    /// (``shipped_lock``). Missing from a pack that was installed before it was recorded. An update that is running keeps the
    /// one it began from here; an update that failed keeps it too, which is what makes the next start try again.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    lock: Option<String>,
    /// On ``installing``: this is an update of an installed pack, not an install (so that a quit app's leftover is
    /// ``installed`` again, not ``failed``: ``Packs::reset_interrupted``).
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    updating: bool,
    /// On ``installed``: why the last update to the app's lock failed. The pack is as it was before the update.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    update_failed: Option<String>,
}

impl StateFile {
    fn of(state: &str) -> Self {
        Self { state: state.to_string(), at: now(), ..Self::default() }
    }

    fn failed(why: &str) -> Self {
        Self { why: Some(why.to_string()), ..Self::of(FAILED) }
    }
}

/// Written to a file beside it and renamed over it, so that a reader never sees half of one. A failure to write is the
/// log's and the caller's to ignore: the install goes on, and the API sees no state.
fn write_state(packs: &Path, name: &str, file: &StateFile) -> std::io::Result<()> {
    std::fs::create_dir_all(packs)?;
    let body = serde_json::to_string(file).map_err(std::io::Error::other)?;
    let (path, temp) = (state_path(packs, name), packs.join(format!("{name}.state.tmp")));
    std::fs::write(&temp, body)?;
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

fn note_state(packs: &Path, name: &str, file: &StateFile) {
    if let Err(e) = write_state(packs, name, file) {
        eprintln!("DayCube: could not write {}: {e}", state_path(packs, name).display());
    }
}

/// ``packs/<name>.state`` as ``write_state`` writes it, None where the file is missing or is not that (not JSON, no ``state``).
fn read_state(packs: &Path, name: &str) -> Option<StateFile> {
    let text = std::fs::read_to_string(state_path(packs, name)).ok()?;
    serde_json::from_str(text.trim_start_matches('\u{feff}')).ok() // a byte order mark: what an editor or Windows PowerShell 5.1 may add
}

/// The sha256 of ``data`` as 64 lower-case hexadecimal digits: how a pack's lock is told from another.
fn sha256_hex(data: &[u8]) -> String {
    format!("{:x}", Sha256::digest(data))
}

/// The pack's lock as the app ships it, in its resources: the file ``uv sync --locked`` reads (``sync_command``).
fn lock_path(layout: &Layout, name: &str) -> PathBuf {
    layout.src.join("services").join(name).join("uv.lock")
}

/// The sha256 of that file's bytes, as shipped (nothing normalised: the same bytes give the same hash on any PC).
fn shipped_lock(layout: &Layout, name: &str) -> Result<String, String> {
    let path = lock_path(layout, name);
    std::fs::read(&path).map(|bytes| sha256_hex(&bytes)).map_err(|e| format!("cannot read {}: {e}", path.display()))
}

/// A hash as a log line shows it.
fn shown(hash: &str) -> String {
    hash.chars().take(SHOWN_HASH).collect()
}

/// What the app's lock says of a pack (``Packs::check``).
#[derive(Debug, PartialEq)]
pub enum Check {
    /// The pack is not installed (no interpreter): nothing to bring up to date, nothing to say.
    NotInstalled,
    /// The pack has an interpreter, but its install is running or did not end (state ``installing`` or ``failed``): that is
    /// the install's to finish or the person's to retry, not an update's.
    Unsettled(String),
    /// The app ships no lock to compare with (``uv sync --locked`` could not run either).
    NoLock(String),
    /// The lock the pack was synced to is the one the app ships (its sha256).
    Current(String),
    /// It is not: the recorded one (None where the state file has none) and the shipped one.
    Stale { recorded: Option<String>, shipped: String },
}

impl Packs {
    pub fn state(&self, layout: &Layout, name: &str) -> PackState {
        let last = self.jobs.lock().unwrap().get(name).cloned();
        PackState {
            installed: layout.pack_python(name, false).is_some(),
            installing: last.as_ref().is_some_and(Install::running),
            updating: last == Some(Install::Updating),
            failed: match last {
                Some(Install::Failed(why)) => Some(why),
                _ => None,
            },
            log: tail(&log_path(layout, name), 4000),
        }
    }

    fn running(&self, name: &str) -> bool {
        self.jobs.lock().unwrap().get(name).is_some_and(Install::running)
    }

    /// Start installing ``name`` in the background (``uv sync``, then its ``after_sync``); ``done`` runs after a success.
    pub fn install(&self, layout: &Layout, name: &str, done: impl FnOnce() + Send + 'static) -> Result<(), String> {
        self.start(layout, name, Kind::Install, done)
    }

    fn start(
        &self,
        layout: &Layout,
        name: &str,
        kind: Kind,
        done: impl FnOnce() + Send + 'static,
    ) -> Result<(), String> {
        let begun = self.begin(layout, name, kind)?;
        self.launch(begun, done);
        Ok(())
    }

    /// Mark ``name`` as installing (or updating), in memory and in ``<name>.state``, and have its commands ready: nothing is
    /// run. An update that is only begun already reads ``installing`` to the API and the viewer (a video job waits for it)
    /// and to the receiver's environment (``withhold_busy``), which is the point of beginning before the services start.
    fn begin(&self, layout: &Layout, name: &str, kind: Kind) -> Result<Begun, String> {
        if !PACKS.contains(&name) {
            return Err(format!("no pack named {name}"));
        }
        let uv = layout
            .uv
            .clone()
            .ok_or("this build has no bundled uv; in a checkout, run uv sync --project services/<name>")?;
        {
            let mut jobs = self.jobs.lock().unwrap();
            if jobs.get(name).is_some_and(Install::running) {
                return Err(format!("{name} is already installing"));
            }
            jobs.insert(name.to_string(), if kind == Kind::Update { Install::Updating } else { Install::Running });
        }
        let packs = layout.packs.clone();
        let (shipped, before) = (shipped_lock(layout, name).ok(), read_state(&packs, name).and_then(|file| file.lock));
        let starting = match kind {
            Kind::Install => StateFile::of(INSTALLING),
            Kind::Update => StateFile { updating: true, lock: before.clone(), ..StateFile::of(INSTALLING) },
        };
        note_state(&packs, name, &starting);
        Ok(Begun {
            name: name.to_string(),
            kind,
            log: log_path(layout, name),
            packs,
            sync: sync_command(layout, &uv, name),
            then: after_sync(layout, name),
            shipped,
            before,
        })
    }

    /// Run what ``begin`` made ready, in the background (``uv sync``, then its ``after_sync``); ``done`` runs after a success.
    fn launch(&self, begun: Begun, done: impl FnOnce() + Send + 'static) {
        let jobs = self.jobs.clone();
        std::thread::spawn(move || {
            let Begun { name, kind, log, packs, mut sync, then, shipped, before } = begun;
            let outcome = run(&mut sync, &log, false).and_then(|()| match then {
                Some(mut then) => {
                    run(&mut then, &log, true).map_err(|_| format!("{}; see {}", fetch_failed(&name), log.display()))
                }
                None => Ok(()),
            });
            let ok = outcome.is_ok();
            let (file, last) = match (&outcome, kind) {
                (Ok(()), _) => (StateFile { lock: shipped, ..StateFile::of(INSTALLED) }, Install::Done),
                (Err(why), Kind::Install) => (StateFile::failed(why), Install::Failed(why.clone())),
                (Err(why), Kind::Update) => (
                    StateFile { lock: before, update_failed: Some(why.clone()), ..StateFile::of(INSTALLED) },
                    Install::Done,
                ),
            };
            note_state(&packs, &name, &file);
            jobs.lock().unwrap().insert(name, last);
            if ok {
                done();
            }
        });
    }

    /// What the app's lock says of the installed pack ``name``: the sha256 of the ``uv.lock`` in the app's resources against
    /// the one ``<name>.state`` recorded when the pack was synced. A pack installed before the lock was recorded (no state
    /// file, or none with a ``lock``) is stale: it may well be current, which the sync finds out in seconds.
    pub fn check(&self, layout: &Layout, name: &str) -> Check {
        if layout.pack_python(name, false).is_none() {
            return Check::NotInstalled;
        }
        if self.running(name) {
            return Check::Unsettled("an install is running".into());
        }
        let state = read_state(&layout.packs, name);
        if let Some(file) = state.as_ref().filter(|file| file.state != INSTALLED) {
            return Check::Unsettled(format!("its state is {}", file.state));
        }
        let shipped = match shipped_lock(layout, name) {
            Ok(shipped) => shipped,
            Err(why) => return Check::NoLock(why),
        };
        let recorded = state.and_then(|file| file.lock);
        match recorded {
            Some(ref lock) if lock.eq_ignore_ascii_case(&shipped) => Check::Current(shipped),
            _ => Check::Stale { recorded, shipped },
        }
    }

    /// At the app's start, **before anything is started that runs from a pack's interpreter** (the API's depth models, the
    /// receiver's workers): one line to ``note`` for each installed pack (up to date, or the first ``SHOWN_HASH`` digits of the
    /// old and the new lock and "updating"), and each pack that is not up to date is begun as an update, which is cheap (a few
    /// hashes and a state file each) and settles what the services will see: ``installing`` in ``<name>.state``, which the
    /// API reads, and "running" here, which ``withhold_busy`` reads. Nothing is synced yet: ``run_staged`` does that, once the
    /// window is up. Windows cannot replace a DLL that a process has loaded, so an update runs while nothing runs from the
    /// pack, and that is only so if nothing starts from it in the meantime. Once for each run of the app.
    pub fn stage_updates(&self, layout: &Layout, note: &dyn Fn(&str)) {
        if self.looked.swap(true, Ordering::SeqCst) {
            return;
        }
        for name in PACKS {
            match self.check(layout, name) {
                Check::NotInstalled => {}
                Check::Unsettled(why) => note(&format!("pack {name}: left as it is, {why}")),
                Check::NoLock(why) => note(&format!("pack {name}: not compared with the app's lock, {why}")),
                Check::Current(lock) => note(&format!("pack {name}: lock {}: up to date", shown(&lock))),
                Check::Stale { recorded, shipped } => {
                    let old = recorded.as_deref().map_or("none".to_string(), shown);
                    note(&format!("pack {name}: lock {old} -> {}: updating", shown(&shipped)));
                    match self.begin(layout, name, Kind::Update) {
                        Ok(begun) => self.staged.lock().unwrap().push(begun),
                        Err(why) => note(&format!("pack {name}: update not started, {why}")),
                    }
                }
            }
        }
    }

    /// Run the updates ``stage_updates`` began, one at a time, in ``PACKS`` order, each to its end, and say how each ended: a
    /// line to ``note`` (``updated in N s``, or the reason it failed and that the pack stays as it was: ``<name>.state`` is
    /// then ``installed`` with its old lock and ``update_failed``). ``after`` is told each pack's name once its update is over,
    /// whatever the outcome, so that what runs from the pack can be started again.
    pub fn run_staged(&self, note: &dyn Fn(&str), after: &dyn Fn(&str)) {
        let plan = std::mem::take(&mut *self.staged.lock().unwrap());
        for begun in plan {
            let (name, packs, began) = (begun.name.clone(), begun.packs.clone(), Instant::now());
            self.launch(begun, || {});
            while self.running(&name) {
                std::thread::sleep(POLL);
            }
            match read_state(&packs, &name).and_then(|file| file.update_failed) {
                Some(why) => note(&format!("pack {name}: update failed, the pack stays as it was: {why}")),
                None => note(&format!("pack {name}: updated in {:.0} s", began.elapsed().as_secs_f64())),
            }
            after(&name);
        }
    }

    /// ``env`` (what a Python child of the app is started with) without the variables that name the interpreter of a pack
    /// that is being installed or updated now (``RECEIVER_VARS``): the receiver is started without the worker that would run from
    /// it, and is started again when the pack's update is over (``run_staged``'s ``after``).
    pub fn withhold_busy(&self, env: &mut Vec<(String, OsString)>) {
        env.retain(|(key, _)| !RECEIVER_VARS.iter().any(|(pack, var)| var == key && self.running(pack)));
    }

    /// At the app's start: an ``installing`` state file belongs to an app that quit before the install ended (this run
    /// has begun none), so it is rewritten for the API to say so: as ``failed`` for an install, and for an update as
    /// ``installed`` again (with the lock it began from and ``update_failed``), since the pack was usable before it began.
    /// Every other file is left as it is. A line for each pack it did that for.
    pub fn reset_interrupted(&self, layout: &Layout) -> Vec<String> {
        let mut reset = Vec::new();
        for name in PACKS {
            if self.running(name) {
                continue;
            }
            let Some(file) = read_state(&layout.packs, name).filter(|file| file.state == INSTALLING) else {
                continue;
            };
            if file.updating {
                let left = StateFile {
                    lock: file.lock,
                    update_failed: Some(INTERRUPTED_UPDATE.into()),
                    ..StateFile::of(INSTALLED)
                };
                note_state(&layout.packs, name, &left);
                reset.push(format!(
                    "the {name} pack's update was cut short by the last quit: it stays installed, and is tried again"
                ));
            } else {
                note_state(&layout.packs, name, &StateFile::failed(INTERRUPTED));
                reset.push(format!("the {name} pack's install was cut short by the last quit: marked failed"));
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
            std::thread::sleep(POLL);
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
            Ok(None) => std::thread::sleep(POLL),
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
        write_state(&dir, "poses", &StateFile::of(INSTALLING)).unwrap();
        write_state(&dir, "poses", &StateFile::failed("a reason, with \"quotes\" and a path C:\\x\\y")).unwrap();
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
        write_state(&layout.packs, "poses", &StateFile::of(INSTALLING)).unwrap();
        write_state(&layout.packs, "painter", &StateFile::of(INSTALLED)).unwrap();
        write_state(&layout.packs, "speech", &StateFile::failed("uv failed")).unwrap();
        std::fs::write(state_path(&layout.packs, "recon"), "not json at all").unwrap();
        let (painter, speech) = (state_file(&layout.packs, "painter"), state_file(&layout.packs, "speech"));
        let packs = Packs::default();
        assert_eq!(
            packs.reset_interrupted(&layout),
            ["the poses pack's install was cut short by the last quit: marked failed"]
        );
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

    // ---- An installed pack follows the app's lock ----

    /// What the app does at its start (``lib.rs``): the updates decided on, then run to their ends; the lines it noted, and the
    /// names ``run_staged`` told its ``after``. ``packs`` is one run of the app's: a second start is a new ``Packs``.
    fn at_start(packs: &Packs, layout: &Layout) -> (Vec<String>, Vec<String>) {
        let (lines, told) = (std::sync::Mutex::new(Vec::<String>::new()), std::sync::Mutex::new(Vec::<String>::new()));
        packs.stage_updates(layout, &|line| lines.lock().unwrap().push(line.to_string()));
        packs.run_staged(&|line| lines.lock().unwrap().push(line.to_string()), &|name| {
            told.lock().unwrap().push(name.to_string())
        });
        (lines.into_inner().unwrap(), told.into_inner().unwrap())
    }

    #[test]
    fn a_locks_hash_is_64_lower_case_digits_whatever_the_crates_output_type() {
        // The crate is the standard's (its own tests have the vectors); what is ours is the form the state file holds and the
        // log line cuts: lower-case hexadecimal, 64 digits, the same for the same bytes and not for another.
        assert_eq!(sha256_hex(b"abc"), "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
        assert_eq!(sha256_hex(b""), "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
        let hash = sha256_hex(&vec![b'a'; 100_000]);
        assert!(hash.len() == 64 && hash.bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b)), "{hash}");
        assert_eq!(hash, sha256_hex(&vec![b'a'; 100_000]));
        assert_ne!(hash, sha256_hex(&vec![b'a'; 100_001]));
    }

    /// An installed layout in ``dir`` whose packs ``names`` have an interpreter (an empty file: nothing runs it) and a
    /// ``uv.lock`` in the resources whose text is ``lock of <name>``.
    fn installed(dir: &Path, names: &[&str]) -> Layout {
        let layout = Layout::installed(dir, dir.join("packs"));
        for name in names {
            let python = layout.pack_interpreter(name);
            std::fs::create_dir_all(python.parent().unwrap()).unwrap();
            std::fs::write(&python, b"").unwrap();
            let lock = lock_path(&layout, name);
            std::fs::create_dir_all(lock.parent().unwrap()).unwrap();
            std::fs::write(lock, format!("lock of {name}")).unwrap();
        }
        layout
    }

    fn lock_of(name: &str) -> String {
        sha256_hex(format!("lock of {name}").as_bytes())
    }

    /// ``<name>.state`` as the pack's own install left it, with ``lock``.
    fn installed_with(layout: &Layout, name: &str, lock: Option<String>) {
        write_state(&layout.packs, name, &StateFile { lock, ..StateFile::of(INSTALLED) }).unwrap();
    }

    #[test]
    fn the_shipped_lock_is_the_hash_of_the_files_bytes_and_a_missing_file_says_so() {
        let dir = temp("lock-hash");
        let layout = installed(&dir, &["poses"]);
        assert_eq!(shipped_lock(&layout, "poses").unwrap(), lock_of("poses"));
        assert_eq!(lock_path(&layout, "poses"), dir.join("src").join("services").join("poses").join("uv.lock"));
        // Bytes as shipped: a file with Windows line ends is another lock to this check, as it is to a byte comparison anywhere.
        std::fs::write(lock_path(&layout, "poses"), "a\r\nb\r\n").unwrap();
        assert_eq!(shipped_lock(&layout, "poses").unwrap(), sha256_hex(b"a\r\nb\r\n"));
        assert_ne!(shipped_lock(&layout, "poses").unwrap(), sha256_hex(b"a\nb\n"));
        let why = shipped_lock(&layout, "painter").unwrap_err();
        assert!(why.starts_with("cannot read ") && why.contains("uv.lock"), "{why}");
        assert_eq!(shown(&lock_of("poses")).len(), SHOWN_HASH);
        assert_eq!(shown("abc"), "abc");
        assert_eq!(
            shown("é".repeat(40).as_str()).chars().count(),
            SHOWN_HASH,
            "by characters: a damaged file cannot split one"
        );
    }

    #[test]
    fn the_state_file_round_trips_with_its_new_fields_and_an_old_one_without_them_still_reads() {
        let dir = temp("state-fields");
        let full = StateFile {
            state: INSTALLING.into(),
            at: 1_700_000_000,
            why: Some("a reason".into()),
            lock: Some(lock_of("poses")),
            updating: true,
            update_failed: Some("uv failed (exit code: 2); see the log".into()),
        };
        write_state(&dir, "poses", &full).unwrap();
        assert_eq!(read_state(&dir, "poses"), Some(full.clone()));
        let json = state_file(&dir, "poses");
        assert_eq!(json["lock"], lock_of("poses"));
        assert_eq!(
            (json["updating"].as_bool(), json["state"].as_str(), json["at"].as_u64()),
            (Some(true), Some("installing"), Some(1_700_000_000))
        );
        // What the API reads is still there, as it read it: ``state``, ``why`` (failed only) and an integer ``at``.
        assert!(json["at"].is_u64() && json["why"] == "a reason");

        // A file with none of the new fields (every pack installed before this change), and the first one's fields alone.
        for (text, expected) in [
            (
                r#"{"state":"installed","at":123}"#,
                StateFile { state: "installed".into(), at: 123, ..StateFile::default() },
            ),
            (
                r#"{"state":"failed","why":"uv failed","at":9}"#,
                StateFile { state: "failed".into(), at: 9, why: Some("uv failed".into()), ..StateFile::default() },
            ),
            (r#"{"state":"installed"}"#, StateFile { state: "installed".into(), ..StateFile::default() }),
            (
                r#"{"state":"installed","at":5,"lock":"ab","a_later_field":[1,2]}"#,
                StateFile { state: "installed".into(), at: 5, lock: Some("ab".into()), ..StateFile::default() },
            ),
            (
                "\u{feff}{\"state\":\"installed\",\"at\":6}",
                StateFile { state: "installed".into(), at: 6, ..StateFile::default() },
            ),
        ] {
            std::fs::write(state_path(&dir, "poses"), text).unwrap();
            assert_eq!(read_state(&dir, "poses"), Some(expected), "{text}");
        }
        // Not what ``write_state`` writes: no state at all.
        for text in ["not json at all", "[]", r#"{"at":1}"#, r#"{"state":7}"#, ""] {
            std::fs::write(state_path(&dir, "poses"), text).unwrap();
            assert_eq!(read_state(&dir, "poses"), None, "{text:?}");
        }
        assert_eq!(read_state(&dir, "speech"), None, "no file");
        // A plain state has none of the new fields in it at all: the API's file is as small as it was.
        write_state(&dir, "painter", &StateFile::of(INSTALLED)).unwrap();
        let plain = state_file(&dir, "painter");
        assert_eq!(plain.as_object().unwrap().keys().collect::<Vec<_>>(), ["at", "state"]);
    }

    #[test]
    fn the_decision_is_nothing_for_the_same_hash_and_an_update_for_a_different_or_missing_one() {
        let dir = temp("check");
        let layout = installed(&dir, &["speech", "poses", "painter"]);
        let packs = Packs::default();
        let shipped = |name: &str| lock_of(name);
        // The same hash: nothing (also when the file's digits are in capitals, as PowerShell's Get-FileHash writes them).
        installed_with(&layout, "speech", Some(shipped("speech")));
        assert_eq!(packs.check(&layout, "speech"), Check::Current(shipped("speech")));
        installed_with(&layout, "speech", Some(shipped("speech").to_uppercase()));
        assert_eq!(packs.check(&layout, "speech"), Check::Current(shipped("speech")));
        // A different one: update.
        installed_with(&layout, "poses", Some("0".repeat(64)));
        assert_eq!(
            packs.check(&layout, "poses"),
            Check::Stale { recorded: Some("0".repeat(64)), shipped: shipped("poses") }
        );
        // A missing one (an install from before the lock was recorded: a state file with no ``lock``, or no file at all): update.
        installed_with(&layout, "poses", None);
        assert_eq!(packs.check(&layout, "poses"), Check::Stale { recorded: None, shipped: shipped("poses") });
        assert!(!state_path(&layout.packs, "painter").exists());
        assert_eq!(packs.check(&layout, "painter"), Check::Stale { recorded: None, shipped: shipped("painter") });
        // Not installed (no interpreter), whatever its state file says: nothing.
        let none = installed(&dir, &[]);
        installed_with(&none, "recon", Some("0".repeat(64)));
        assert_eq!(packs.check(&none, "recon"), Check::NotInstalled);
        assert_eq!(packs.check(&none, "bitcoin"), Check::NotInstalled);
        // An interpreter whose install did not end well, or is running, is not this check's to touch.
        write_state(&layout.packs, "poses", &StateFile::failed("uv failed")).unwrap();
        assert_eq!(packs.check(&layout, "poses"), Check::Unsettled("its state is failed".into()));
        write_state(&layout.packs, "poses", &StateFile::of(INSTALLING)).unwrap();
        assert_eq!(packs.check(&layout, "poses"), Check::Unsettled("its state is installing".into()));
        // No lock shipped: nothing to compare with.
        installed_with(&layout, "poses", None);
        std::fs::remove_file(lock_path(&layout, "poses")).unwrap();
        assert!(matches!(packs.check(&layout, "poses"), Check::NoLock(why) if why.contains("uv.lock")));
        // A checkout has no installed pack at all (``Layout::pack_python``).
        let checkout = Layout::checkout(&dir, dir.join("packs"));
        assert_eq!(packs.check(&checkout, "poses"), Check::NotInstalled);
    }

    #[test]
    fn a_pack_with_nothing_to_update_with_starts_nothing_and_says_why() {
        let dir = temp("no-uv");
        let layout = installed(&dir, &["poses"]); // installed, but a build with no bundled uv
        assert!(layout.uv.is_none());
        let (lines, told) = at_start(&Packs::default(), &layout);
        assert!(told.is_empty(), "nothing was updated: {told:?}");
        let new = shown(&lock_of("poses"));
        assert_eq!(lines.len(), 2, "{lines:?}");
        assert_eq!(lines[0], format!("pack poses: lock none -> {new}: updating"));
        assert!(lines[1].starts_with("pack poses: update not started, this build has no bundled uv"), "{lines:?}");
        assert!(!state_path(&layout.packs, "poses").exists(), "nothing was started, so nothing was written");
    }

    #[cfg(unix)]
    #[test]
    fn an_update_is_an_install_that_reads_installing_while_it_runs_and_ends_with_the_apps_lock() {
        let dir = temp("update-ok");
        let go = dir.join("go");
        script(
            &dir.join("uv"),
            &format!("while [ ! -e '{}' ]; do sleep 0.05; done\necho \"synced $UV_PROJECT_ENVIRONMENT\"", go.display()),
        );
        let mut layout = installed(&dir, &["poses"]);
        layout.uv = Some(dir.join("uv"));
        script(&layout.pack_interpreter("poses"), "echo \"fetched $2\"");
        let old = "1".repeat(64);
        installed_with(&layout, "poses", Some(old.clone()));
        let packs = Packs::default();
        let (before, done) = (now(), std::sync::Arc::new(AtomicBool::new(false)));
        let after = done.clone();
        packs.start(&layout, "poses", Kind::Update, move || after.store(true, Ordering::SeqCst)).unwrap();

        // In the middle: installing (what the API and the viewer show, and a video job waits for), marked as an update,
        // with the lock it began from kept; the tools window is told it is updating.
        let running = state_file(&layout.packs, "poses");
        assert_eq!((running["state"].as_str(), running["updating"].as_bool()), (Some("installing"), Some(true)));
        assert_eq!(running["lock"], old);
        assert!(running["at"].as_u64().unwrap() >= before);
        let state = packs.state(&layout, "poses");
        assert!(state.installing && state.updating && state.installed, "{state:?}");
        assert_eq!(serde_json::to_value(&state).unwrap()["updating"], true);
        // One at a time, and nothing else is started on it meanwhile.
        assert!(packs.start(&layout, "poses", Kind::Update, || {}).unwrap_err().contains("already"));
        assert!(packs.install(&layout, "poses", || {}).unwrap_err().contains("already"));
        assert_eq!(packs.check(&layout, "poses"), Check::Unsettled("an install is running".into()));

        std::fs::write(&go, "").unwrap();
        let state = wait(&packs, &layout, "poses");
        assert!(state.installed && !state.installing && !state.updating && state.failed.is_none(), "{state:?}");
        let ended = state_file(&layout.packs, "poses");
        assert_eq!(
            (ended["state"].as_str(), ended["lock"].as_str()),
            (Some("installed"), Some(lock_of("poses").as_str()))
        );
        assert!(
            ended.get("updating").is_none() && ended.get("update_failed").is_none() && ended.get("why").is_none(),
            "{ended}"
        );
        assert!(done.load(Ordering::SeqCst));
        // The same uv command, into the same folder, and the models' fetch after it, into the same log.
        assert!(state.log.contains("synced") && state.log.contains("fetched --fetch"), "{}", state.log);
        assert!(state.log.contains(&format!("synced {}", layout.packs.join("poses").display())), "{}", state.log);
        assert_eq!(packs.check(&layout, "poses"), Check::Current(lock_of("poses")));
        assert!(!layout.packs.join("poses.state.tmp").exists());
    }

    #[cfg(unix)]
    #[test]
    fn a_failed_update_leaves_the_pack_installed_with_its_old_lock_and_says_why() {
        let old = "2".repeat(64);
        for (case, uv, fetch, why) in [
            ("sync", "echo 'error: no network' >&2\nexit 2", "echo fetched", "uv failed"),
            (
                "fetch",
                "echo synced",
                "echo 'poses: no route to the hub' >&2\nexit 1",
                "the depth models could not be fetched",
            ),
        ] {
            let dir = temp(&format!("update-failed-{case}"));
            script(&dir.join("uv"), uv);
            let mut layout = installed(&dir, &["poses"]);
            layout.uv = Some(dir.join("uv"));
            script(&layout.pack_interpreter("poses"), fetch);
            installed_with(&layout, "poses", Some(old.clone()));
            let packs = Packs::default();
            packs.start(&layout, "poses", Kind::Update, || panic!("what follows a success must not run")).unwrap();
            let state = wait(&packs, &layout, "poses");
            // As usable as before: the app's own view, and the API's (``installed``, not ``failed``, no ``installing``).
            assert!(
                state.installed && !state.installing && !state.updating && state.failed.is_none(),
                "{case}: {state:?}"
            );
            let file = state_file(&layout.packs, "poses");
            assert_eq!(
                (file["state"].as_str(), file["lock"].as_str()),
                (Some("installed"), Some(old.as_str())),
                "{case}: {file}"
            );
            let reason = file["update_failed"].as_str().expect("the reason, in the state");
            assert!(reason.contains(why) && reason.contains("poses.log"), "{case}: {reason}");
            assert!(file.get("why").is_none() && file.get("updating").is_none(), "{case}: {file}");
            assert!(
                state.log.contains("no network") || state.log.contains("no route"),
                "{case}: the reason is in the log: {}",
                state.log
            );
            // ...and tried again at the next start: the old hash still differs.
            assert_eq!(
                packs.check(&layout, "poses"),
                Check::Stale { recorded: Some(old.clone()), shipped: lock_of("poses") },
                "{case}"
            );
        }
        // A pack that never had a lock recorded keeps having none (no file at all stays a state file that says installed).
        let dir = temp("update-failed-legacy");
        script(&dir.join("uv"), "exit 2");
        let mut layout = installed(&dir, &["poses"]);
        layout.uv = Some(dir.join("uv"));
        let packs = Packs::default();
        packs.start(&layout, "poses", Kind::Update, || {}).unwrap();
        wait(&packs, &layout, "poses");
        let file = state_file(&layout.packs, "poses");
        assert_eq!(file["state"], "installed");
        assert!(file.get("lock").is_none() && file["update_failed"].as_str().unwrap().contains("uv failed"), "{file}");
        // The next update that works clears the reason and records the lock.
        script(&dir.join("uv"), "echo synced");
        script(&layout.pack_interpreter("poses"), "echo fetched");
        packs.start(&layout, "poses", Kind::Update, || {}).unwrap();
        wait(&packs, &layout, "poses");
        let file = state_file(&layout.packs, "poses");
        assert_eq!(
            (file["state"].as_str(), file["lock"].as_str()),
            (Some("installed"), Some(lock_of("poses").as_str()))
        );
        assert!(file.get("update_failed").is_none(), "{file}");
    }

    #[cfg(unix)]
    #[test]
    fn a_failed_install_of_an_installed_pack_is_still_failed_and_a_good_one_records_its_lock() {
        // ``install`` (the tools window's button, ``--install-pack``) is the person's own ask: a failure is shown as one.
        let dir = temp("install-lock");
        script(&dir.join("uv"), "exit 2");
        let mut layout = installed(&dir, &["poses"]);
        layout.uv = Some(dir.join("uv"));
        installed_with(&layout, "poses", Some("3".repeat(64)));
        let packs = Packs::default();
        packs.install(&layout, "poses", || {}).unwrap();
        let state = wait(&packs, &layout, "poses");
        assert!(state.failed.is_some());
        let file = state_file(&layout.packs, "poses");
        assert_eq!(file["state"], "failed");
        assert!(
            file.get("lock").is_none() && file.get("update_failed").is_none() && file.get("updating").is_none(),
            "{file}"
        );
        // A good one: the lock the sync was made from.
        script(&dir.join("uv"), "echo synced");
        script(&layout.pack_interpreter("poses"), "echo fetched");
        packs.install(&layout, "poses", || {}).unwrap();
        wait(&packs, &layout, "poses");
        let file = state_file(&layout.packs, "poses");
        assert_eq!(
            (file["state"].as_str(), file["lock"].as_str()),
            (Some("installed"), Some(lock_of("poses").as_str()))
        );
        assert_eq!(packs.check(&layout, "poses"), Check::Current(lock_of("poses")));
    }

    #[cfg(unix)]
    #[test]
    fn at_the_apps_start_each_installed_pack_gets_a_line_and_only_the_stale_ones_are_updated_one_at_a_time() {
        let dir = temp("update-all");
        let ran = dir.join("ran.txt");
        // A uv that records which environment it was asked for, and says if another run of it was still going.
        script(
            &dir.join("uv"),
            &format!(
                "[ ! -e '{busy}' ] || echo overlapped >> '{ran}'\ntouch '{busy}'\necho \"$UV_PROJECT_ENVIRONMENT\" >> '{ran}'\nsleep 0.2\nrm '{busy}'",
                busy = dir.join("busy").display(),
                ran = ran.display()
            ),
        );
        let mut layout = installed(&dir, &["speech", "recon", "poses", "painter"]);
        layout.uv = Some(dir.join("uv"));
        for name in ["poses", "painter"] {
            script(&layout.pack_interpreter(name), "echo fetched");
        }
        installed_with(&layout, "speech", Some(lock_of("speech"))); // current
        write_state(&layout.packs, "recon", &StateFile::failed("uv failed")).unwrap(); // its install did not end
        installed_with(&layout, "poses", Some("4".repeat(64))); // stale
        installed_with(&layout, "painter", None); // installed before the lock was recorded
        let speech_before = std::fs::read_to_string(state_path(&layout.packs, "speech")).unwrap();
        let (lines, told) = at_start(&Packs::default(), &layout);
        assert_eq!(told, ["poses", "painter"], "told as each update ended, in order, and of no other pack");
        let (speech, poses, painter) =
            (shown(&lock_of("speech")), shown(&lock_of("poses")), shown(&lock_of("painter")));
        assert_eq!(lines.len(), 6, "{lines:?}");
        assert_eq!(lines[0], format!("pack speech: lock {speech}: up to date"));
        assert_eq!(lines[1], "pack recon: left as it is, its state is failed");
        // Every pack is looked at, and the stale ones begun, before the first of them runs: the lines of the syncs follow.
        assert_eq!(lines[2], format!("pack poses: lock {} -> {poses}: updating", "4".repeat(SHOWN_HASH)));
        assert_eq!(lines[3], format!("pack painter: lock none -> {painter}: updating"));
        assert!(lines[4].starts_with("pack poses: updated in "), "{lines:?}");
        assert!(lines[5].starts_with("pack painter: updated in "), "{lines:?}");
        // The stale packs were synced, one after the other and in order; the others' state files are as they were.
        let synced = [layout.packs.join("poses"), layout.packs.join("painter")].map(|p| p.display().to_string());
        assert_eq!(std::fs::read_to_string(&ran).unwrap().lines().collect::<Vec<_>>(), synced);
        assert_eq!(std::fs::read_to_string(state_path(&layout.packs, "speech")).unwrap(), speech_before);
        assert_eq!(state_file(&layout.packs, "recon")["why"], "uv failed");
        for name in ["poses", "painter"] {
            assert_eq!(state_file(&layout.packs, name)["lock"], lock_of(name));
        }
        // A second start finds everything as it should be: a line for each, and nothing started. A pack that is not installed
        // (here recon, whose interpreter is taken away) has no line at all.
        std::fs::remove_file(layout.pack_interpreter("recon")).unwrap();
        let (again, told) = at_start(&Packs::default(), &layout); // a new run of the app
        assert!(told.is_empty());
        assert_eq!(again.len(), 3, "{again:?}");
        assert_eq!(again[1], format!("pack poses: lock {poses}: up to date"));
        assert!(again.iter().all(|line| !line.contains("recon")), "{again:?}");
        assert_eq!(std::fs::read_to_string(&ran).unwrap().lines().count(), 2, "uv was not run again");
        assert_eq!(state_file(&layout.packs, "recon")["why"], "uv failed", "and its state file was left alone");

        // A failed one is a line with its reason, and the next pack is still looked after.
        script(&dir.join("uv"), "echo 'error: disk full' >&2\nexit 2");
        installed_with(&layout, "speech", Some("5".repeat(64)));
        let (failing, told) = at_start(&Packs::default(), &layout);
        assert_eq!(told, ["speech"], "told when the update was over, though it failed");
        assert!(
            failing.last().unwrap().starts_with("pack speech: update failed, the pack stays as it was: uv failed"),
            "{failing:?}"
        );
        assert_eq!(state_file(&layout.packs, "speech")["lock"], "5".repeat(64));
        assert!(
            failing.iter().any(|line| line.starts_with("pack poses: lock ") && line.ends_with(": up to date")),
            "{failing:?}"
        );
    }

    /// ``installed``'s layout with a bundled uv that is named and never run: what staging needs and no more.
    fn staged_layout(dir: &Path, names: &[&str]) -> Layout {
        let mut layout = installed(dir, names);
        layout.uv = Some(dir.join("uv-that-is-never-run"));
        layout
    }

    #[test]
    fn the_updates_are_decided_before_anything_runs_and_what_would_run_from_a_pack_in_the_meantime_is_held_back() {
        let dir = temp("staged");
        let layout = staged_layout(&dir, &["speech", "recon", "poses"]);
        installed_with(&layout, "speech", Some("7".repeat(64))); // stale
        installed_with(&layout, "recon", Some(lock_of("recon"))); // current
        installed_with(&layout, "poses", None); // stale
        let packs = Packs::default();
        let lines = std::sync::Mutex::new(Vec::<String>::new());
        let note = |line: &str| lines.lock().unwrap().push(line.to_string());
        packs.stage_updates(&layout, &note);
        // At once, with nothing synced (the uv named is not even a file): a line for each, and ``installing`` where it is stale.
        let lines = lines.into_inner().unwrap();
        assert_eq!(lines.len(), 3, "{lines:?}");
        assert!(
            lines[0].starts_with("pack speech: lock 777777777777 -> ") && lines[0].ends_with(": updating"),
            "{lines:?}"
        );
        assert_eq!(lines[1], format!("pack recon: lock {}: up to date", shown(&lock_of("recon"))));
        assert_eq!(lines[2], format!("pack poses: lock none -> {}: updating", shown(&lock_of("poses"))));
        for (name, old) in [("speech", Some("7".repeat(64))), ("poses", None)] {
            let file = read_state(&layout.packs, name).unwrap();
            assert_eq!((file.state.as_str(), file.updating, file.lock), (INSTALLING, true, old), "{name}");
            let state = packs.state(&layout, name);
            assert!(state.installed && state.installing && state.updating, "{name}: {state:?}");
        }
        assert_eq!(read_state(&layout.packs, "recon").unwrap().state, INSTALLED, "a current pack is not touched");
        assert!(!packs.state(&layout, "recon").installing);
        // What the receiver would run from a pack that is being updated is held back; the pack that is not being updated keeps its own.
        let env = || {
            vec![
                ("DAYCUBE_SPEECH_PYTHON".to_string(), OsString::from("speech-python")),
                ("DAYCUBE_RECON_PYTHON".to_string(), OsString::from("recon-python")),
                ("DAYCUBE_POSES_PYTHON".to_string(), OsString::from("poses-python")),
                ("HF_HOME".to_string(), OsString::from("cache")),
            ]
        };
        let mut held = env();
        packs.withhold_busy(&mut held);
        let kept: Vec<&str> = held.iter().map(|(key, _)| key.as_str()).collect();
        assert_eq!(kept, ["DAYCUBE_RECON_PYTHON", "DAYCUBE_POSES_PYTHON", "HF_HOME"], "{kept:?}");
        // Once for a run of the app: a second look begins nothing again and says nothing.
        let again = std::sync::Mutex::new(Vec::<String>::new());
        packs.stage_updates(&layout, &|line| again.lock().unwrap().push(line.to_string()));
        assert!(again.into_inner().unwrap().is_empty());
        // And a pack that is being installed has no say in it: the person's own install is not in the way of the update's.
        assert_eq!(packs.check(&layout, "speech"), Check::Unsettled("an install is running".into()));
        assert!(packs.install(&layout, "speech", || {}).unwrap_err().contains("already"));
        // An app that quit now (the state says installing, updating) leaves the pack installed with its old lock.
        let next = Packs::default();
        let reset = next.reset_interrupted(&layout);
        assert_eq!(reset.len(), 2, "{reset:?}");
        assert_eq!(read_state(&layout.packs, "speech").unwrap().update_failed.as_deref(), Some(INTERRUPTED_UPDATE));
        assert_eq!(read_state(&layout.packs, "speech").unwrap().lock, Some("7".repeat(64)));
        let mut after = env();
        next.withhold_busy(&mut after);
        assert_eq!(after.len(), 4, "a new run of the app holds nothing back");
    }

    #[cfg(unix)]
    #[test]
    fn the_staged_updates_run_after_the_window_one_at_a_time_and_the_receiver_is_told_when_each_is_over() {
        let dir = temp("staged-run");
        let ran = dir.join("ran.txt");
        script(&dir.join("uv"), &format!("echo \"$UV_PROJECT_ENVIRONMENT\" >> '{}'", ran.display()));
        let mut layout = installed(&dir, &["speech", "poses"]);
        layout.uv = Some(dir.join("uv"));
        script(&layout.pack_interpreter("poses"), "echo fetched");
        installed_with(&layout, "speech", Some("8".repeat(64)));
        installed_with(&layout, "poses", Some("9".repeat(64)));
        let packs = Packs::default();
        packs.stage_updates(&layout, &|_| {});
        assert!(!ran.exists(), "staging runs nothing");
        // The speech pack's sync fails this time (the stand-in uv exits 2 for its environment); the poses pack's works.
        script(
            &dir.join("uv"),
            &format!(
                "echo \"$UV_PROJECT_ENVIRONMENT\" >> '{}'\ncase \"$UV_PROJECT_ENVIRONMENT\" in *speech) exit 2;; esac",
                ran.display()
            ),
        );
        let (lines, told) = (std::sync::Mutex::new(Vec::<String>::new()), std::sync::Mutex::new(Vec::<String>::new()));
        let over = std::sync::Mutex::new(Vec::<bool>::new());
        packs.run_staged(&|line| lines.lock().unwrap().push(line.to_string()), &|name| {
            // By the time the receiver is told, the pack's update is over: what runs from it may start, nothing is held back.
            let mut env = vec![("DAYCUBE_SPEECH_PYTHON".to_string(), OsString::from("x"))];
            packs.withhold_busy(&mut env);
            over.lock().unwrap().push(!packs.running(name) && env.len() == 1);
            told.lock().unwrap().push(name.to_string());
        });
        assert_eq!(
            *told.lock().unwrap(),
            ["speech", "poses"],
            "in PACKS order, each when its update was over, failed or not"
        );
        assert_eq!(*over.lock().unwrap(), [true, true]);
        let lines = lines.into_inner().unwrap();
        assert!(lines[0].starts_with("pack speech: update failed, the pack stays as it was: uv failed"), "{lines:?}");
        assert!(lines[1].starts_with("pack poses: updated in "), "{lines:?}");
        let synced = [layout.packs.join("speech"), layout.packs.join("poses")].map(|p| p.display().to_string());
        assert_eq!(std::fs::read_to_string(&ran).unwrap().lines().collect::<Vec<_>>(), synced, "one after the other");
        assert_eq!(
            read_state(&layout.packs, "speech").unwrap().lock,
            Some("8".repeat(64)),
            "the failed one keeps its lock"
        );
        assert_eq!(read_state(&layout.packs, "poses").unwrap().lock, Some(lock_of("poses")));
        // They are run once: another call has nothing left.
        packs.run_staged(&|_| panic!("nothing is left to run"), &|_| panic!("nothing is left to run"));
    }

    #[test]
    fn an_update_that_a_quit_app_left_running_is_installed_again_with_its_old_lock_and_an_install_is_failed() {
        let dir = temp("update-reset");
        let layout = Layout::installed(&dir, dir.join("packs"));
        let old = "6".repeat(64);
        write_state(
            &layout.packs,
            "poses",
            &StateFile { updating: true, lock: Some(old.clone()), ..StateFile::of(INSTALLING) },
        )
        .unwrap();
        write_state(&layout.packs, "painter", &StateFile::of(INSTALLING)).unwrap(); // an install, not an update
        let packs = Packs::default();
        let lines = packs.reset_interrupted(&layout);
        assert_eq!(
            lines,
            [
                "the poses pack's update was cut short by the last quit: it stays installed, and is tried again",
                "the painter pack's install was cut short by the last quit: marked failed",
            ]
        );
        let poses = state_file(&layout.packs, "poses");
        assert_eq!((poses["state"].as_str(), poses["lock"].as_str()), (Some("installed"), Some(old.as_str())));
        assert_eq!(poses["update_failed"], INTERRUPTED_UPDATE);
        assert_eq!(INTERRUPTED_UPDATE, "the app quit during the update");
        assert!(poses.get("updating").is_none() && poses.get("why").is_none(), "{poses}");
        let painter = state_file(&layout.packs, "painter");
        assert_eq!((painter["state"].as_str(), painter["why"].as_str()), (Some("failed"), Some(INTERRUPTED)));
        assert!(packs.reset_interrupted(&layout).is_empty(), "once is enough");
        // The pack is checked against the lock it still has, so the update is tried again.
        let layout = installed(&dir, &["poses"]);
        assert_eq!(packs.check(&layout, "poses"), Check::Stale { recorded: Some(old), shipped: lock_of("poses") });
    }
}
