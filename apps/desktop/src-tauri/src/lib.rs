//! DayCube for Windows: one app that runs the vault API (with the viewer on the same loopback
//! origin), the capture receiver and its eye tracker, shows the viewer in a window, and sits in the
//! tray. See docs/desktop.md.

mod autostart;
mod config;
mod http;
mod layout;
mod morning;
mod packs;
mod process;
mod selftest;
mod services;
mod tray;

use serde::Serialize;
use std::ffi::OsString;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU16, Ordering};
use std::sync::Mutex;
use std::time::Duration;
use tauri::webview::NewWindowResponse;
use tauri::{AppHandle, Manager, RunEvent, Url, WebviewUrl, WebviewWindowBuilder, WindowEvent};
use tauri_plugin_global_shortcut::{GlobalShortcutExt, ShortcutState};
use tauri_plugin_opener::OpenerExt;

use config::Config;
use layout::Layout;
use packs::{PackState, Packs};
use services::{Service, Spec};

pub const RECEIVER_PORT: u16 = 7700; // the Opera extension's host permission names this port
const API_PORT: u16 = 7701; // the port viewer.cmd uses; another is chosen when it is taken
const MAIN: &str = "main";
const STARTUP: &str = "startup";
const TOOLS: &str = "tools";

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Args {
    pub background: bool,
    pub self_test: bool,
    pub report: Option<PathBuf>,
    pub vault: Option<PathBuf>,
    pub hold_s: u64,
    pub no_capture: bool,
    pub tools: bool,
    /// ``--install-pack <name>``: install that GPU pack, with no window and no service, and exit.
    pub install_pack: Option<String>,
}

pub fn parse_args(argv: impl IntoIterator<Item = String>) -> Args {
    let mut args = Args::default();
    let mut it = argv.into_iter();
    while let Some(arg) = it.next() {
        match arg.as_str() {
            autostart::BACKGROUND => args.background = true,
            "--self-test" => args.self_test = true,
            "--no-capture" => args.no_capture = true,
            "--tools" => args.tools = true,
            "--install-pack" => args.install_pack = it.next(),
            "--report" => args.report = it.next().map(PathBuf::from),
            "--vault" => args.vault = it.next().map(PathBuf::from),
            "--hold" => args.hold_s = it.next().and_then(|s| s.parse().ok()).unwrap_or(0),
            _ => {}
        }
    }
    args
}

/// What the startup page shows.
#[derive(Clone, Debug, Serialize)]
#[serde(tag = "phase", rename_all = "snake_case")]
pub enum Phase {
    Starting { step: String },
    NeedsVault { suggested: Option<String>, new_default: String, error: Option<String> },
    Failed { message: String, log: String },
    Ready { url: String },
}

pub struct Shell {
    layout: Layout,
    exe: PathBuf,
    args: Args,
    config_path: PathBuf,
    config: Mutex<Config>,
    phase: Mutex<Phase>,
    token: Mutex<Option<String>>,
    api: Mutex<Option<Service>>,
    receiver: Mutex<Option<Service>>,
    packs: Packs,
    calibration: Mutex<Option<std::process::Child>>,
    starting: AtomicBool,
    /// The API's port once it is chosen, else 0: the self-test's report says it on every path.
    api_port: AtomicU16,
}

impl Shell {
    fn vault(&self) -> Option<PathBuf> {
        self.args.vault.clone().or_else(|| self.config.lock().unwrap().vault.clone())
    }

    fn logs(&self) -> Option<PathBuf> {
        self.vault().map(|v| v.join("logs"))
    }

    fn set_phase(&self, phase: Phase) {
        self.note(&format!("{phase:?}"));
        *self.phase.lock().unwrap() = phase;
    }

    /// A line in vault/logs/desktop.log (and stderr): what the app itself did, for diagnosis.
    fn note(&self, line: &str) {
        eprintln!("DayCube: {line}");
        if let Some(logs) = self.logs() {
            use std::io::Write;
            let _ = std::fs::create_dir_all(&logs);
            if let Ok(mut file) = std::fs::OpenOptions::new().create(true).append(true).open(logs.join("desktop.log")) {
                let _ = writeln!(file, "[{}] {line}", services::now());
            }
        }
    }

    fn api_port(&self) -> u16 {
        self.api_port.load(Ordering::SeqCst)
    }

    fn capture_wanted(&self) -> bool {
        self.config.lock().unwrap().capture && !self.args.no_capture
    }

    fn python_spec(&self, name: &'static str, args: &[&str], vault: &Path, log: &str) -> Spec {
        Spec {
            name,
            program: self.layout.core.clone(),
            args: args.iter().map(OsString::from).collect(),
            env: self.layout.python_env(vault, &self.exe),
            cwd: self.layout.src.clone(),
            log: vault.join("logs").join(log),
        }
    }

    fn receiver_spec(&self, vault: &Path) -> Spec {
        let mut spec = self.python_spec(
            "capture receiver",
            &["-m", "capture", "run", "--receive", "--gaze"],
            vault,
            "desktop-receiver.log",
        );
        // Nothing runs from a pack while it is updated (Windows cannot replace a DLL a process has loaded): without the
        // variable the receiver finds no speech or memory worker to start, and is started again when the update is over.
        self.packs.withhold_busy(&mut spec.env);
        spec
    }

    /// End every service the app started.
    fn shutdown(&self) {
        stop(&self.receiver);
        stop(&self.api);
        let calibration = self.calibration.lock().unwrap().take();
        if let Some(mut child) = calibration {
            let _ = child.kill();
        }
    }
}

/// Stop the service in ``slot``, if any, after releasing the lock: holding it through the shutdown
/// would block the tray's refresh and the tools page for its whole length.
fn stop(slot: &Mutex<Option<Service>>) {
    let service = slot.lock().unwrap().take();
    if let Some(mut service) = service {
        service.stop();
    }
}

/// What wry (0.57.1, `webview2/mod.rs`, `create_environment`) passes to WebView2 when `additional_browser_args` is not set:
/// no "mini menu" or PDF overlays and no SmartScreen check. Setting the arguments *replaces* these, so they are kept here.
const WRY_DISABLE_FEATURES: &str = "--disable-features=msWebOOUI,msPdfOOUI,msSmartScreenProtection";

/// ...and, since wry's `autoplay` attribute is on by default and Tauri leaves it so, this one: a video the viewer plays
/// (the moment's inset, the imagined fly-through) starts without a click in the page first.
const WRY_AUTOPLAY: &str = "--autoplay-policy=no-user-gesture-required";

/// Chromium's switch for the GPU process to use the high-performance adapter, the discrete card where the PC has two. It
/// is the name of a GPU workaround (`force_high_performance_gpu`, gpu/config/gpu_workaround_list.txt); the browser process
/// copies it to the GPU process (`GpuProcessHost`), whose start-up (`SetupGLDisplayManagerEGL` in gpu_init.cc) then makes the
/// high-performance adapter the default one on Windows when there is more than one. WebView2's own default is the adapter
/// Windows names as the system's, the integrated one on the owner's PC (the viewer's corner read "Integrated GPU"). Chromium
/// also has `--force-high-performance-gpu` (hyphens, `kForceHighPerformanceGPU` in gpu_switches.cc), which `GpuProcessHost`
/// turns into this one; this spelling is in every Chromium that was checked (120, 139, main, and the 157 of the e2e tests),
/// the other only from 139.
const HIGH_PERFORMANCE_GPU: &str = "--force_high_performance_gpu";

/// The browser arguments of every window's WebView2. WebView2 shares a browser process and a user-data folder between the
/// app's windows, and refuses a window whose arguments differ from the first's, so the startup, tools and viewer windows all
/// take these.
pub fn browser_args() -> String {
    [WRY_DISABLE_FEATURES, WRY_AUTOPLAY, HIGH_PERFORMANCE_GPU].join(" ")
}

/// The script the viewer window runs before the page's own: the vault token, on our origin only.
pub fn bootstrap(origin: &str, token: &str, version: &str) -> String {
    let json = |s: &str| serde_json::to_string(s).unwrap();
    format!(
        "(function(){{if(window.location.origin!=={o})return;\
         Object.defineProperty(window,'__DAYCUBE_DESKTOP__',{{value:Object.freeze({{token:{t},version:{v}}}),writable:false,configurable:false}});}})();",
        o = json(origin),
        t = json(token),
        v = json(version)
    )
}

pub fn same_origin(url: &Url, origin: &str) -> bool {
    url.origin().ascii_serialization() == origin
}

fn open_external(app: &AppHandle, url: &Url) {
    if matches!(url.scheme(), "http" | "https" | "mailto") {
        let _ = app.opener().open_url(url.as_str(), None::<&str>);
    }
}

fn show_window(app: &AppHandle, label: &str, page: &str, title: &str, size: (f64, f64)) {
    if let Some(window) = app.get_webview_window(label) {
        let _ = window.unminimize();
        let _ = window.show();
        let _ = window.set_focus();
        return;
    }
    let built = WebviewWindowBuilder::new(app, label, WebviewUrl::App(page.into()))
        .additional_browser_args(&browser_args())
        .title(title)
        .inner_size(size.0, size.1)
        .min_inner_size(480.0, 360.0)
        .center()
        .build();
    if let Err(error) = built {
        eprintln!("DayCube: could not open the {label} window: {error}");
    }
}

pub fn show_startup(app: &AppHandle) {
    show_window(app, STARTUP, "index.html", "DayCube", (620.0, 460.0));
}

pub fn show_tools(app: &AppHandle) {
    show_window(app, TOOLS, "tools.html", "DayCube tools", (760.0, 720.0));
}

/// The viewer, or the startup page while the viewer is not ready.
pub fn show_main(app: &AppHandle) {
    match app.get_webview_window(MAIN) {
        Some(window) => {
            let _ = window.unminimize();
            let _ = window.show();
            let _ = window.set_focus();
        }
        None => show_startup(app),
    }
}

/// What the viewer takes as "/": Ask on a day, the search box on the notes (apps/viewer/e2e/desktop.spec.ts).
pub const SEARCH_KEY: &str = "document.dispatchEvent(new KeyboardEvent('keydown',{key:'/',bubbles:true}))";

/// DayCube to the front with its search open.
pub fn open_search(app: &AppHandle) {
    show_main(app);
    if let Some(window) = app.get_webview_window(MAIN) {
        let _ = window.eval(SEARCH_KEY);
    }
}

fn open_main(app: &AppHandle, port: u16, token: &str, visible: bool) -> tauri::Result<()> {
    if let Some(old) = app.get_webview_window(MAIN) {
        old.destroy()?; // its script carries the old port and token
    }
    let origin = format!("http://127.0.0.1:{port}");
    let url: Url = format!("{origin}/").parse().expect("loopback URL");
    let (nav_app, nav_origin) = (app.clone(), origin.clone());
    let (new_app, new_origin) = (app.clone(), origin.clone());
    WebviewWindowBuilder::new(app, MAIN, WebviewUrl::External(url))
        .additional_browser_args(&browser_args())
        .title("DayCube")
        .inner_size(1440.0, 900.0)
        .min_inner_size(900.0, 600.0)
        .center()
        .visible(visible)
        // On Windows the webview hands file drops to Tauri, and the page's own `drop` never fires: the
        // viewer scans a video dropped on its window (docs/splat.md). The config's `dragDropEnabled`.
        .disable_drag_drop_handler()
        .initialization_script(bootstrap(&origin, token, env!("CARGO_PKG_VERSION")))
        .on_navigation(move |url| {
            if same_origin(url, &nav_origin) || url.as_str() == "about:blank" {
                return true;
            }
            open_external(&nav_app, url);
            false
        })
        .on_new_window(move |url, _| {
            if same_origin(&url, &new_origin) {
                if let Some(main) = new_app.get_webview_window(MAIN) {
                    let _ = main.navigate(url);
                }
            } else {
                open_external(&new_app, &url);
            }
            NewWindowResponse::Deny
        })
        .build()?;
    Ok(())
}

/// Start (or restart) everything, off the main thread. The startup page follows ``Shell::phase``.
pub fn start(app: &AppHandle) {
    let shell = app.state::<Shell>();
    if shell.starting.swap(true, Ordering::SeqCst) {
        return;
    }
    let app = app.clone();
    std::thread::spawn(move || {
        let shell = app.state::<Shell>();
        let outcome = startup(&app, &shell);
        shell.starting.store(false, Ordering::SeqCst);
        if let Err(message) = outcome {
            let log = shell.logs().map(|l| services::tail(&l.join("desktop-api.log"), 6000)).unwrap_or_default();
            shell.set_phase(Phase::Failed { message: message.clone(), log });
            if shell.args.self_test {
                let report = selftest::Report { port: shell.api_port(), problems: vec![message], ..Default::default() };
                finish_self_test(&app, &shell, report);
            } else {
                show_startup(&app);
            }
        }
    });
}

fn startup(app: &AppHandle, shell: &Shell) -> Result<(), String> {
    let Some(vault) = shell.vault() else {
        let candidates = config::vault_candidates();
        shell.set_phase(Phase::NeedsVault {
            suggested: config::existing_vault(&candidates).map(|p| p.display().to_string()),
            new_default: config::default_new_vault().display().to_string(),
            error: None,
        });
        show_startup(app);
        return Ok(());
    };
    let problems = shell.layout.problems();
    if !problems.is_empty() {
        return Err(format!("This DayCube install is incomplete: {}. Reinstall DayCube.", problems.join("; ")));
    }
    std::fs::create_dir_all(vault.join("logs"))
        .map_err(|e| format!("cannot use the vault folder {}: {e}", vault.display()))?;

    // 0. Which installed packs follow the app's lock to a new one, decided before the API and the receiver start (a few
    // hashes and a state file each, no waiting): a pack that is to be updated reads `installing` from here on, so nothing
    // that starts below runs from its interpreter, which Windows could not then replace. The syncs follow once the window is up.
    shell.packs.stage_updates(&shell.layout, &|line| shell.note(line));

    // 1. The API, which also serves the viewer. Restarting means starting it again.
    shell.set_phase(Phase::Starting { step: "Opening your vault".into() });
    stop(&shell.api);
    let preferred = shell.config.lock().unwrap().port.unwrap_or(0);
    let port = http::choose_port(&[preferred, API_PORT]).map_err(|e| format!("no free loopback port: {e}"))?;
    shell.api_port.store(port, Ordering::SeqCst);
    let port_arg = port.to_string();
    let mut spec = shell.python_spec(
        "vault API",
        &[
            "-m",
            "uvicorn",
            "ingest.desktop:create_desktop_app",
            "--factory",
            "--host",
            "127.0.0.1",
            "--port",
            &port_arg,
            "--log-level",
            "warning",
            "--no-access-log",
        ],
        &vault,
        "desktop-api.log",
    );
    spec.env.push(("DAYCUBE_VIEWER_DIST".into(), shell.layout.viewer.clone().into()));
    if shell.args.self_test {
        spec.env.push(("DAYCUBE_DESKTOP_SELFTEST".into(), "1".into()));
    }
    let api = Service::start(spec);
    let ready = services::wait_ready(&api, Duration::from_secs(180), 3, || {
        http::get(port, "/api/health", Duration::from_secs(2)).is_ok_and(|r| r.status == 200)
    });
    *shell.api.lock().unwrap() = Some(api);
    ready?;
    {
        let mut config = shell.config.lock().unwrap();
        if config.port != Some(port) && !shell.args.self_test {
            config.port = Some(port);
            let _ = config.save(&shell.config_path);
        }
    }
    let token = std::fs::read_to_string(vault.join(".token"))
        .map(|t| t.trim().to_string())
        .map_err(|e| format!("the vault has no token ({e})"))?;
    *shell.token.lock().unwrap() = Some(token.clone());

    // 2. Capture: the receiver, which starts the eye tracker and the GPU workers it finds.
    if shell.capture_wanted() {
        shell.set_phase(Phase::Starting { step: "Starting capture".into() });
        start_receiver(shell, &vault);
    }

    // 3. Start at sign-in, the same entry a checkout's install-autostart writes.
    if !shell.layout.checkout && !shell.args.self_test {
        let wanted = shell.config.lock().unwrap().autostart;
        if let Err(error) = autostart::apply(wanted, &shell.exe) {
            eprintln!("DayCube: could not update the sign-in entry: {error}");
        }
    }

    // 4. The viewer.
    shell.set_phase(Phase::Starting { step: "Opening the viewer".into() });
    open_main(app, port, &token, !shell.args.background)
        .map_err(|e| format!("could not open the viewer window: {e}"))?;
    shell.note("viewer window built");
    shell.set_phase(Phase::Ready { url: format!("http://127.0.0.1:{port}/") });
    if let Some(window) = app.get_webview_window(STARTUP) {
        let _ = window.close();
    }
    // 5. The updates decided on at 0: with the window up, in the background, so that none of it delays the start.
    run_pack_updates(app);
    if shell.args.self_test {
        let (app, receiver_required) = (app.clone(), shell.capture_wanted());
        std::thread::spawn(move || {
            let probe_app = app.clone();
            let probe = move || {
                if let Some(window) = probe_app.get_webview_window(MAIN) {
                    let _ = window.eval(selftest::probe_script());
                }
            };
            let report = selftest::run(port, receiver_required, Duration::from_secs(240), probe);
            app.state::<Shell>().note(&format!("self-test finished: pass={}", report.pass));
            finish_self_test(&app, &app.state::<Shell>(), report);
        });
    }
    Ok(())
}

/// Whether this run of the app has begun its pack updates: ``start`` runs again for a retry or a new vault, and the updates
/// are run once (``Packs::run_staged`` takes them).
static PACK_UPDATES_STARTED: AtomicBool = AtomicBool::new(false);

/// Run the pack updates that ``Packs::stage_updates`` began before the services started: one at a time, off every other
/// thread, after the window is up. An app update that changes a pack's ``uv.lock`` (a model added, a package raised)
/// otherwise reaches the app and not the pack, which counts as installed while its interpreter is there. Each pack's lines (up
/// to date, or the old and the new lock, and how the update ended) are in ``desktop.log``. When the update of a pack that the
/// receiver runs workers from is over, the receiver is started again to run them; when the poses pack's is, the API is asked
/// for the pack, which starts the depth models it kept back while the update ran (``ask_api_for_pack``).
fn run_pack_updates(app: &AppHandle) {
    if PACK_UPDATES_STARTED.swap(true, Ordering::SeqCst) {
        return;
    }
    let app = app.clone();
    std::thread::spawn(move || {
        let shell = app.state::<Shell>();
        shell.packs.run_staged(&|line| shell.note(line), &|name| {
            look_at_pack(&app, name);
            if packs::RECEIVER_VARS.iter().any(|(pack, _)| *pack == name) {
                restart_receiver(&app);
            }
        });
    });
}

/// Stop any receiver on 127.0.0.1:7700 (a checkout's, or ours), then start the app's.
fn start_receiver(shell: &Shell, vault: &Path) {
    stop(&shell.receiver);
    if http::get(RECEIVER_PORT, "/status", Duration::from_secs(2)).is_ok() {
        // Started outside the app (capture.cmd, a checkout's sign-in entry): the app takes over.
        shell.note("a receiver started outside the app answers on 127.0.0.1:7700: stopping it");
        let stopper = shell.python_spec("receiver stop", &["-m", "capture", "stop"], vault, "desktop-stop.log");
        let outcome = run_to_end(&stopper, Duration::from_secs(90));
        shell.note(&format!("capture stop: {}", outcome.unwrap_or_else(|e| e).trim()));
    }
    *shell.receiver.lock().unwrap() = Some(Service::start(shell.receiver_spec(vault)));
}

static SELF_TEST_DONE: AtomicBool = AtomicBool::new(false);

/// A self-test must end with a report. If the app stalls anywhere, this ends it after
/// ``limit`` with a report naming the last step reached (exit code 2).
fn self_test_watchdog(app: AppHandle, limit: Duration) {
    std::thread::spawn(move || {
        std::thread::sleep(limit);
        if SELF_TEST_DONE.swap(true, Ordering::SeqCst) {
            return;
        }
        let shell = app.state::<Shell>();
        let phase = format!("{:?}", shell.phase.lock().unwrap());
        let report = selftest::Report {
            port: shell.api_port(),
            problems: vec![format!("stalled after {} s at: {phase}", limit.as_secs())],
            ..Default::default()
        };
        shell.note(&report.problems[0]);
        write_report(&shell, &report);
        shell.shutdown();
        std::process::exit(2);
    });
}

fn write_report(shell: &Shell, report: &selftest::Report) {
    let path = shell.args.report.clone().or_else(|| shell.logs().map(|l| l.join("selftest.json")));
    if let Some(path) = path {
        let _ = std::fs::write(&path, serde_json::to_vec_pretty(report).unwrap_or_default());
    }
    println!("{}", serde_json::to_string(report).unwrap_or_default());
}

fn finish_self_test(app: &AppHandle, shell: &Shell, report: selftest::Report) {
    if SELF_TEST_DONE.swap(true, Ordering::SeqCst) {
        return; // the watchdog already reported
    }
    write_report(shell, &report);
    std::thread::sleep(Duration::from_secs(shell.args.hold_s));
    shell.shutdown();
    app.exit(if report.pass { 0 } else { 1 });
}

/// Run a Python command to the end (or ``limit``) and return what it printed (doctor, receiver
/// stop). Its output goes to ``spec.log``, replaced each run, which keeps the last run for diagnosis.
fn run_to_end(spec: &Spec, limit: Duration) -> Result<String, String> {
    let fail = |e: std::io::Error| format!("{}: {e}", spec.log.display());
    let log = std::fs::File::create(&spec.log).map_err(fail)?;
    let mut command = spec.command();
    command.stdin(std::process::Stdio::null()).stdout(log.try_clone().map_err(fail)?).stderr(log);
    let mut tree =
        process::Tree::spawn(&mut command).map_err(|e| format!("could not start {}: {e}", spec.program.display()))?;
    let until = std::time::Instant::now() + limit;
    while matches!(tree.try_wait(), Ok(None)) && std::time::Instant::now() < until {
        std::thread::sleep(Duration::from_millis(100));
    }
    tree.kill(); // anything it left running, or itself after the limit
    std::fs::read_to_string(&spec.log).map_err(fail)
}

// ---- Commands for the app's own pages (startup, tools). The viewer window has no IPC. ----

#[tauri::command]
fn startup_state(shell: tauri::State<Shell>) -> Phase {
    shell.phase.lock().unwrap().clone()
}

#[tauri::command]
fn use_vault(app: AppHandle, shell: tauri::State<Shell>, path: String) -> Result<(), String> {
    let path = PathBuf::from(path.trim());
    config::usable_vault(&path)?;
    std::fs::create_dir_all(&path).map_err(|e| format!("cannot create {}: {e}", path.display()))?;
    {
        let mut config = shell.config.lock().unwrap();
        config.vault = Some(path);
        config.save(&shell.config_path).map_err(|e| format!("cannot save the app's settings: {e}"))?;
    }
    start(&app);
    Ok(())
}

#[tauri::command]
async fn pick_folder(app: AppHandle) -> Option<String> {
    use tauri_plugin_dialog::DialogExt;
    tauri::async_runtime::spawn_blocking(move || {
        app.dialog().file().set_title("Your DayCube vault").blocking_pick_folder()
    })
    .await
    .ok()
    .flatten()
    .and_then(|p| p.into_path().ok())
    .map(|p| p.display().to_string())
}

#[tauri::command]
fn retry(app: AppHandle) {
    start(&app);
}

#[tauri::command]
fn open_viewer(app: AppHandle) {
    show_main(&app);
}

#[tauri::command]
fn open_tools(app: AppHandle) {
    show_tools(&app);
}

#[derive(Serialize)]
struct ToolsState {
    version: &'static str,
    vault: Option<String>,
    capture: bool,
    autostart: bool,
    checkout: bool,
    extension: String,
    receiver: Option<services::State>,
    speech: PackState,
    recon: PackState,
    poses: PackState,
    painter: PackState,
    calibrating: bool,
    gaze_installed: bool,
}

#[tauri::command]
fn tools_state(shell: tauri::State<Shell>) -> ToolsState {
    let config = shell.config.lock().unwrap().clone();
    let calibrating = shell.calibration.lock().unwrap().as_mut().is_some_and(|c| matches!(c.try_wait(), Ok(None)));
    ToolsState {
        version: env!("CARGO_PKG_VERSION"),
        vault: shell.vault().map(|v| v.display().to_string()),
        capture: config.capture,
        autostart: config.autostart,
        checkout: shell.layout.checkout,
        extension: shell.layout.extension.display().to_string(),
        receiver: shell.receiver.lock().unwrap().as_ref().map(Service::state),
        speech: shell.packs.state(&shell.layout, "speech"),
        recon: shell.packs.state(&shell.layout, "recon"),
        poses: shell.packs.state(&shell.layout, layout::POSES),
        painter: shell.packs.state(&shell.layout, layout::PAINTER),
        calibrating,
        gaze_installed: shell.layout.gaze.is_some(),
    }
}

#[tauri::command]
async fn run_doctor(app: AppHandle) -> Result<String, String> {
    tauri::async_runtime::spawn_blocking(move || {
        let shell = app.state::<Shell>();
        let vault = shell.vault().ok_or("choose a vault first")?;
        let spec = shell.python_spec("doctor", &["-m", "capture", "doctor"], &vault, "desktop-doctor.log");
        run_to_end(&spec, Duration::from_secs(180))
    })
    .await
    .map_err(|e| e.to_string())?
}

#[tauri::command]
fn calibrate(shell: tauri::State<Shell>) -> Result<(), String> {
    let vault = shell.vault().ok_or("choose a vault first")?;
    let gaze = shell.layout.gaze.clone().ok_or("the eye tracker is not installed")?;
    let mut running = shell.calibration.lock().unwrap();
    if running.as_mut().is_some_and(|c| matches!(c.try_wait(), Ok(None))) {
        return Err("calibration is already open".into());
    }
    let log = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(vault.join("logs").join("calibrate.log"))
        .map_err(|e| e.to_string())?;
    let spec = Spec {
        name: "calibration",
        program: gaze,
        args: ["-m", "gaze", "calibrate", "--vault"].iter().map(OsString::from).chain([vault.clone().into()]).collect(),
        env: shell.layout.python_env(&vault, &shell.exe),
        cwd: shell.layout.src.clone(),
        log: vault.join("logs").join("calibrate.log"),
    };
    let child = spec
        .command()
        .stdin(std::process::Stdio::null())
        .stdout(log.try_clone().map_err(|e| e.to_string())?)
        .stderr(log)
        .spawn()
        .map_err(|e| format!("could not start calibration: {e}"))?;
    *running = Some(child);
    Ok(())
}

fn restart_receiver(app: &AppHandle) {
    let shell = app.state::<Shell>();
    if shell.args.install_pack.is_some() {
        return; // `--install-pack` starts no service
    }
    if let (true, Some(vault)) = (shell.capture_wanted(), shell.vault()) {
        start_receiver(&shell, &vault);
    }
}

/// Start installing the GPU pack ``name`` in the background: the tools window's button, and ``--install-pack``
/// given to an app that is already running.
fn start_install(app: &AppHandle, name: &str) -> Result<(), String> {
    let shell = app.state::<Shell>();
    let after = app.clone();
    let pack = name.to_string();
    // The receiver looks for the packs when it starts: restart it once one is in. The API looks at the poses pack, which has
    // it start the depth models it keeps, so that the next video finds them warm.
    shell.packs.install(&shell.layout, name, move || {
        std::thread::spawn(move || {
            look_at_pack(&after, &pack);
            restart_receiver(&after);
        });
    })
}

/// How long the app waits for the API's answer to its look at a pack that has just been installed or updated. The API answers
/// from a state file and starts the depth models in a process of its own without waiting for them to load: well under a second;
/// this is the time after which the app gives up on an API that does not answer, whose models then start with the next video.
const PACK_LOOK_TIMEOUT: Duration = Duration::from_secs(5);

/// Ask the API how the pack ``name`` is (``GET /api/packs/<name>``) on ``port``, once its install or update has ended. For the
/// poses pack that is what has the API start the depth models it keeps (``DepthHolder.ensure``: once, and asking again starts
/// nothing), so that the next video is scanned by models that are loaded, and not by models that load while it waits. Without
/// it they would start when a video is dropped. Any other pack, no API (port 0: a process that only installs a pack), or an
/// API that does not answer is left as it is, and the answer is false. The API decides whether the pack is there to use: a
/// failed install is looked at and starts nothing.
fn ask_api_for_pack(port: u16, name: &str) -> bool {
    name == layout::POSES
        && port != 0
        && http::get(port, &format!("/api/packs/{name}"), PACK_LOOK_TIMEOUT).is_ok_and(|reply| reply.status == 200)
}

/// ``ask_api_for_pack`` on the API this app runs.
fn look_at_pack(app: &AppHandle, name: &str) {
    let shell = app.state::<Shell>();
    if !ask_api_for_pack(shell.api_port(), name) && name == layout::POSES {
        shell.note("the API did not answer the look at the poses pack: its depth models start with the next video");
    }
}

#[tauri::command]
fn install_pack(app: AppHandle, name: String) -> Result<(), String> {
    start_install(&app, &name)
}

#[tauri::command]
fn set_capture(app: AppHandle, shell: tauri::State<Shell>, on: bool) -> Result<(), String> {
    {
        let mut config = shell.config.lock().unwrap();
        config.capture = on;
        config.save(&shell.config_path).map_err(|e| e.to_string())?;
    }
    // Off the UI thread: starting and stopping take seconds.
    std::thread::spawn(move || if on { restart_receiver(&app) } else { stop(&app.state::<Shell>().receiver) });
    Ok(())
}

#[tauri::command]
fn set_autostart(app: AppHandle, on: bool) -> Result<(), String> {
    apply_autostart(&app, on)
}

pub fn apply_autostart(app: &AppHandle, on: bool) -> Result<(), String> {
    let shell = app.state::<Shell>();
    {
        let mut config = shell.config.lock().unwrap();
        config.autostart = on;
        config.save(&shell.config_path).map_err(|e| e.to_string())?;
    }
    if !shell.layout.checkout {
        autostart::apply(on, &shell.exe).map_err(|e| e.to_string())?;
    }
    Ok(()) // the tray's check mark follows on its next refresh; a click on it toggles it at once
}

#[tauri::command]
fn open_folder(app: AppHandle, shell: tauri::State<Shell>, which: String) -> Result<(), String> {
    let path = match which.as_str() {
        "logs" => shell.logs(),
        "vault" => shell.vault(),
        "extension" => Some(shell.layout.extension.clone()),
        "packs" => Some(shell.layout.packs.clone()),
        _ => None,
    }
    .ok_or("nothing to open")?;
    let _ = std::fs::create_dir_all(&path);
    app.opener().open_path(path.display().to_string(), None::<&str>).map_err(|e| e.to_string())
}

/// ``DayCube.exe --install-pack <name>``: the install the tools window starts, to its end, off the main thread
/// (which keeps the single-instance plugin answering). Prints the log's end and the outcome; the exit code is 0
/// for an install that worked, else 1.
fn install_pack_and_exit(app: AppHandle, name: String) {
    std::thread::spawn(move || {
        let shell = app.state::<Shell>();
        let (report, ok) = shell.packs.install_and_wait(&shell.layout, &name);
        println!("{report}");
        std::process::exit(if ok { 0 } else { 1 }); // nothing is running to shut down; stdout is flushed on exit
    });
}

pub fn run() {
    let app = tauri::Builder::default()
        .plugin(tauri_plugin_single_instance::init(|app, argv, _| {
            let args = parse_args(argv.into_iter().skip(1));
            let shell = app.state::<Shell>();
            if let Some(name) = args.install_pack {
                if let Err(why) = start_install(app, &name) {
                    shell.note(&format!("--install-pack {name}: {why}"));
                }
            } else if shell.args.install_pack.is_some() {
                // This process only installs a pack (`install_pack_and_exit`): another launch gets no window here.
            } else if args.tools {
                show_tools(app);
            } else if !args.background {
                show_main(app);
            }
        }))
        .plugin(tauri_plugin_dialog::init())
        .plugin(tauri_plugin_opener::init())
        .plugin(tauri_plugin_notification::init())
        .plugin(
            tauri_plugin_global_shortcut::Builder::new()
                .with_handler(|app, _, event| {
                    if event.state == ShortcutState::Pressed {
                        open_search(app);
                    }
                })
                .build(),
        )
        .setup(|app| {
            let args = parse_args(std::env::args().skip(1));
            let data = app.path().app_local_data_dir()?;
            // DAYCUBE_DEV_ROOT: a repository checkout's environments. DAYCUBE_RESOURCES: a bundle
            // assembled by scripts/bundle-runtimes.py, run without installing (tests).
            let layout = match (std::env::var_os("DAYCUBE_DEV_ROOT"), std::env::var_os("DAYCUBE_RESOURCES")) {
                (Some(root), _) => Layout::checkout(Path::new(&root), data.join("packs")),
                (None, Some(resources)) => Layout::installed(Path::new(&resources), data.join("packs")),
                (None, None) => Layout::installed(&app.path().resource_dir()?, data.join("packs")),
            };
            let config_path = app.path().app_config_dir()?.join("settings.json");
            let config = Config::load(&config_path);
            let (background, tools) = (args.background, args.tools);
            app.manage(Shell {
                layout,
                exe: std::env::current_exe()?,
                args,
                config_path,
                config: Mutex::new(config),
                phase: Mutex::new(Phase::Starting { step: "Starting".into() }),
                token: Mutex::new(None),
                api: Mutex::new(None),
                receiver: Mutex::new(None),
                packs: Packs::default(),
                calibration: Mutex::new(None),
                starting: AtomicBool::new(false),
                api_port: AtomicU16::new(0),
            });
            if let Some(name) = app.state::<Shell>().args.install_pack.clone() {
                install_pack_and_exit(app.handle().clone(), name);
                return Ok(()); // no tray, no window, no service
            }
            // An install that a quit app left as `installing` is over: the API says so to whoever waits for it (an update is
            // `installed` again, as it was before).
            {
                let shell = app.state::<Shell>();
                for line in shell.packs.reset_interrupted(&shell.layout) {
                    shell.note(&line);
                }
            }
            tray::build(app.handle())?;
            if let Err(error) = app.global_shortcut().register(morning::SEARCH) {
                app.state::<Shell>().note(&format!("{} is taken by another app: {error}", morning::SEARCH));
            }
            morning::watch(app.handle().clone());
            if app.state::<Shell>().args.self_test {
                self_test_watchdog(app.handle().clone(), Duration::from_secs(420));
            }
            if !background {
                show_startup(app.handle());
            }
            if tools {
                show_tools(app.handle());
            }
            start(app.handle());
            Ok(())
        })
        .on_window_event(|window, event| {
            // Closing the viewer keeps DayCube (and recording) running in the tray.
            if let WindowEvent::CloseRequested { api, .. } = event {
                if window.label() == MAIN {
                    api.prevent_close();
                    let _ = window.hide();
                }
            }
        })
        .invoke_handler(tauri::generate_handler![
            startup_state,
            use_vault,
            pick_folder,
            retry,
            open_viewer,
            open_tools,
            tools_state,
            run_doctor,
            calibrate,
            install_pack,
            set_capture,
            set_autostart,
            open_folder
        ])
        .build(tauri::generate_context!())
        .expect("DayCube could not start");
    app.run(|app, event| match event {
        // The last window closing does not quit: DayCube lives in the tray. Quit (code set) does.
        RunEvent::ExitRequested { api, code: None, .. } => api.prevent_exit(),
        RunEvent::Exit => app.state::<Shell>().shutdown(),
        _ => {}
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn arguments() {
        let a = parse_args(
            ["--self-test", "--vault", "C:\\v", "--report", "r.json", "--hold", "15", "--no-capture"].map(String::from),
        );
        assert!(a.self_test && a.no_capture && !a.background);
        assert_eq!(a.vault, Some(PathBuf::from("C:\\v")));
        assert_eq!(a.report, Some(PathBuf::from("r.json")));
        assert_eq!(a.hold_s, 15);
        assert!(parse_args(["--background".to_string()]).background);
        assert_eq!(parse_args(["--hold".to_string()]).hold_s, 0);
        assert_eq!(a.install_pack, None);
        let install = parse_args(["--install-pack", "poses", "--no-capture"].map(String::from));
        assert_eq!(install.install_pack.as_deref(), Some("poses"));
        assert!(install.no_capture && !install.tools);
        assert_eq!(parse_args(["--install-pack".to_string()]).install_pack, None);
    }

    #[test]
    fn token_script_is_bound_to_our_origin() {
        let script = bootstrap("http://127.0.0.1:7701", "tok\"en</script>", "0.1.0");
        assert!(script.contains("window.location.origin!==\"http://127.0.0.1:7701\""));
        // JSON-escaped: a token cannot end the string or the statement.
        assert!(script.contains(r#"token:"tok\"en</script>""#));
        assert!(script.contains("configurable:false"));
    }

    #[test]
    fn webview_arguments_keep_wrys_defaults_and_ask_for_the_high_performance_gpu() {
        let args = browser_args();
        assert_eq!(
            args,
            "--disable-features=msWebOOUI,msPdfOOUI,msSmartScreenProtection \
             --autoplay-policy=no-user-gesture-required --force_high_performance_gpu"
        );
        let each: Vec<&str> = args.split(' ').collect();
        // What setting the arguments would otherwise drop, and the switch itself, each once.
        for wanted in [WRY_DISABLE_FEATURES, WRY_AUTOPLAY, "--force_high_performance_gpu"] {
            assert_eq!(each.iter().filter(|a| **a == wanted).count(), 1, "{wanted} in {args}");
        }
        // Every argument is a switch of its own, with no stray space or quote that WebView2 would read as another.
        assert!(each.iter().all(|a| a.starts_with("--") && !a.contains('"')), "{args}");
    }

    /// A loopback server that answers ``reply`` to each request it is given and keeps the first line of each: what the app asked.
    fn answering(reply: &'static str, requests: usize) -> (u16, std::thread::JoinHandle<Vec<String>>) {
        use std::io::{BufRead, BufReader, Write};
        let listener = std::net::TcpListener::bind((std::net::Ipv4Addr::LOCALHOST, 0)).unwrap();
        let port = listener.local_addr().unwrap().port();
        let handle = std::thread::spawn(move || {
            let mut asked = Vec::new();
            for _ in 0..requests {
                let (mut stream, _) = listener.accept().unwrap();
                // The whole head is read before the answer: a socket closed with a request unread resets the connection, and the
                // answer with it.
                let mut lines = BufReader::new(stream.try_clone().unwrap()).lines().map(Result::unwrap);
                asked.push(lines.next().unwrap());
                while lines.next().is_some_and(|line| !line.is_empty()) {}
                stream.write_all(reply.as_bytes()).unwrap();
            }
            asked
        });
        (port, handle)
    }

    #[test]
    fn the_api_is_asked_for_the_poses_pack_once_it_is_installed_or_updated_and_for_nothing_else() {
        let (port, server) = answering("HTTP/1.0 200 OK\r\n\r\n{}", 2);
        assert!(ask_api_for_pack(port, "poses"));
        assert!(ask_api_for_pack(port, "poses")); // asking again is the API's to answer: it starts nothing the second time
        assert_eq!(server.join().unwrap(), vec!["GET /api/packs/poses HTTP/1.0"; 2]);
        // No other pack makes the API start anything, so none is asked for; and an app with no API (port 0: the process that
        // only installs a pack) asks nobody.
        let listener = std::net::TcpListener::bind((std::net::Ipv4Addr::LOCALHOST, 0)).unwrap();
        listener.set_nonblocking(true).unwrap();
        let port = listener.local_addr().unwrap().port();
        for name in ["speech", "recon", "painter", "nothing"] {
            assert!(!ask_api_for_pack(port, name), "{name}");
        }
        assert!(!ask_api_for_pack(0, "poses"));
        assert_eq!(listener.accept().unwrap_err().kind(), std::io::ErrorKind::WouldBlock, "nothing connected");
    }

    #[test]
    fn an_api_that_does_not_answer_the_look_at_the_pack_is_not_waited_for_and_is_told_so() {
        let (port, server) = answering("HTTP/1.0 500 Internal Server Error\r\n\r\n", 1);
        assert!(!ask_api_for_pack(port, "poses"), "an answer that is not 200 is not a look");
        assert_eq!(server.join().unwrap(), vec!["GET /api/packs/poses HTTP/1.0"]);
        let free = http::choose_port(&[0]).unwrap(); // nothing listens there now
        assert!(!ask_api_for_pack(free, "poses"));
    }

    #[test]
    fn navigation_stays_on_the_loopback_origin() {
        let origin = "http://127.0.0.1:7701";
        assert!(same_origin(&"http://127.0.0.1:7701/2026-10-20?x=1".parse().unwrap(), origin));
        assert!(!same_origin(&"http://127.0.0.1:7702/".parse().unwrap(), origin));
        assert!(!same_origin(&"http://localhost:7701/".parse().unwrap(), origin));
        assert!(!same_origin(&"https://evil.example/".parse().unwrap(), origin));
    }
}
