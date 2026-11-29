//! Where the app's parts are: an installed app's resources, or a repository checkout when
//! ``DAYCUBE_DEV_ROOT`` names one (development builds use the checkout's own environments).

use std::ffi::OsString;
use std::path::{Path, PathBuf};

#[derive(Clone, Debug)]
pub struct Layout {
    /// The folder the Python code calls PROJECT_ROOT (``services/...`` lives under it).
    pub src: PathBuf,
    /// The core environment's console interpreter: API, receiver, doctor (started without a window).
    pub core: PathBuf,
    /// The eye tracker's interpreter, windowless.
    pub gaze: Option<PathBuf>,
    pub viewer: PathBuf,
    pub extension: PathBuf,
    pub uv: Option<PathBuf>,
    /// Where GPU packs (``PACKS``) are installed: outside the install folder, so updates keep them.
    pub packs: PathBuf,
    pub checkout: bool,
}

/// The pack for scans of dropped videos and the items' camera poses: Depth Anything 3 in its own environment
/// (``services/poses``), and its models, downloaded once the environment is built (``packs::after_sync``).
pub const POSES: &str = "poses";
/// The pack for imagined views: Wan 2.1 VACE 1.3B in its own environment (``services/painter``), which paints what a
/// dropped video never saw, and the model (19 GB), downloaded once the environment is built (``packs::after_sync``).
pub const PAINTER: &str = "painter";
pub const PACKS: [&str; 4] = ["speech", "recon", POSES, PAINTER];

fn exe(name: &str) -> String {
    if cfg!(windows) {
        format!("{name}.exe")
    } else {
        name.to_string()
    }
}

/// A virtual environment's interpreter: ``Scripts\<name>.exe`` on Windows, ``bin/python`` elsewhere.
pub fn venv_python(venv: &Path, windowless: bool) -> Option<PathBuf> {
    let names: &[&str] = if windowless { &["pythonw", "python"] } else { &["python"] };
    names
        .iter()
        .map(|n| venv.join("Scripts").join(format!("{n}.exe")))
        .chain([venv.join("bin").join("python")])
        .find(|p| p.is_file())
}

impl Layout {
    pub fn installed(resources: &Path, packs: PathBuf) -> Self {
        let runtime = resources.join("runtime");
        let python = |env: &str, name: &str| {
            let dir = runtime.join(env);
            [dir.join(exe(name)), dir.join("bin").join("python3")].into_iter().find(|p| p.is_file())
        };
        Self {
            src: resources.join("src"),
            core: python("core", "python").unwrap_or_else(|| runtime.join("core").join(exe("python"))),
            gaze: python("gaze", "pythonw").or_else(|| python("gaze", "python")),
            viewer: resources.join("viewer"),
            extension: resources.join("extension"),
            uv: Some(runtime.join(exe("uv"))).filter(|p| p.is_file()),
            packs,
            checkout: false,
        }
    }

    pub fn checkout(root: &Path, packs: PathBuf) -> Self {
        let services = root.join("services");
        Self {
            src: root.to_path_buf(),
            core: venv_python(&services.join("capture-win").join(".venv"), false)
                .unwrap_or_else(|| services.join("capture-win").join(".venv").join("bin").join("python")),
            gaze: venv_python(&services.join("gaze").join(".venv"), true),
            viewer: root.join("apps").join("viewer").join("dist"),
            extension: root.join("extensions").join("chrome"),
            uv: None,
            packs,
            checkout: true,
        }
    }

    /// The interpreter pack ``name`` has once it is installed (``Scripts\python.exe`` on Windows,
    /// ``bin/python`` elsewhere), whether or not it exists yet.
    pub fn pack_interpreter(&self, name: &str) -> PathBuf {
        let venv = self.packs.join(name);
        if cfg!(windows) {
            venv.join("Scripts").join("python.exe")
        } else {
            venv.join("bin").join("python")
        }
    }

    /// An installed GPU pack's interpreter (None in a checkout: the receiver finds its own .venv), or the
    /// one without a console window where the pack has it (``windowless``: ``pythonw.exe``).
    pub fn pack_python(&self, name: &str, windowless: bool) -> Option<PathBuf> {
        if self.checkout {
            return None;
        }
        let python = self.pack_interpreter(name);
        let quiet = python.with_file_name("pythonw.exe");
        [quiet].into_iter().filter(|_| windowless).chain([python]).find(|p| p.is_file())
    }

    /// Where downloaded models live (``HF_HOME``, ``FASTEMBED_CACHE_PATH``): beside the packs, not in the
    /// install folder (an update replaces it) and not in the system temp folder (cleaned up). Every Python
    /// child gets it (``python_env``), and so does the fetch of a pack's models (``packs::after_sync``).
    pub fn model_cache(&self) -> Vec<(String, OsString)> {
        let Some(data) = self.packs.parent() else {
            return Vec::new();
        };
        vec![
            ("HF_HOME".into(), data.join("cache").join("huggingface").into()),
            ("FASTEMBED_CACHE_PATH".into(), data.join("cache").join("fastembed").into()),
        ]
    }

    /// What is missing for the app to run at all, in words.
    pub fn problems(&self) -> Vec<String> {
        let mut out = Vec::new();
        if !self.core.is_file() {
            out.push(format!("the Python runtime is missing ({})", self.core.display()));
        }
        if !self.viewer.join("index.html").is_file() {
            out.push(format!("the viewer is missing ({})", self.viewer.display()));
        }
        if !self.src.join("services").join("ingest").is_dir() {
            out.push(format!("the DayCube sources are missing ({})", self.src.display()));
        }
        out
    }

    /// The environment every Python child gets: the vault, the .env beside it, the other
    /// environments' interpreters, and isolation from a Python installed on the PC. ``exe`` is the running app.
    pub fn python_env(&self, vault: &Path, exe: &Path) -> Vec<(String, OsString)> {
        let mut env: Vec<(String, OsString)> = vec![
            ("DAYCUBE_VAULT_ROOT".into(), vault.into()),
            ("DAYCUBE_AUTO_RESTART".into(), "false".into()),
            ("DAYCUBE_DESKTOP".into(), "1".into()),
            ("PYTHONUTF8".into(), "1".into()),
            ("PYTHONIOENCODING".into(), "utf-8".into()),
            ("PYTHONUNBUFFERED".into(), "1".into()),
            ("PYTHONNOUSERSITE".into(), "1".into()),
        ];
        if let Some(parent) = vault.parent() {
            env.push(("DAYCUBE_ENV_FILE".into(), parent.join(".env").into()));
        }
        if !self.checkout {
            env.extend(self.model_cache());
            if let Some(gaze) = &self.gaze {
                env.push(("DAYCUBE_GAZE_PYTHON".into(), gaze.into()));
            }
            if let Some(speech) = self.pack_python("speech", true) {
                env.push(("DAYCUBE_SPEECH_PYTHON".into(), speech.into()));
            }
            if let Some(recon) = self.pack_python("recon", false) {
                env.push(("DAYCUBE_RECON_PYTHON".into(), recon.into()));
            }
            // Always, where the interpreter will be once the pack is installed: the API, which runs the scans, is
            // not restarted by an install, and ``environment_python`` (ingest/config.py) looks for the file at each
            // call, so a pack installed while the app runs is used by the next scan.
            env.push(("DAYCUBE_POSES_PYTHON".into(), self.pack_interpreter(POSES).into()));
            // The same for the painter: a painting is queued after a scan only where the file exists
            // (``ingest.imagined.job.wanted``), so installing the pack turns paintings on without a restart.
            env.push(("DAYCUBE_PAINTER_PYTHON".into(), self.pack_interpreter(PAINTER).into()));
            // What the API needs to offer a pack's install to the person who dropped a video (``ingest/api/packs.py``):
            // the app, which it starts as ``<exe> --install-pack <name>`` (the running app does the install, ``start_install``),
            // and the packs folder, where it reads each install's ``<name>.state`` and ``<name>.log`` (``packs.rs``).
            env.push(("DAYCUBE_APP_EXE".into(), exe.into()));
            env.push(("DAYCUBE_PACKS".into(), self.packs.clone().into()));
        }
        env
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn touch(path: &Path) {
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(path, b"").unwrap();
    }

    #[test]
    fn installed_layout_and_env() {
        let root = std::env::temp_dir().join(format!("daycube-layout-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let resources = root.join("res");
        touch(&resources.join("runtime/core").join(exe("python")));
        touch(&resources.join("runtime/gaze").join(exe("pythonw")));
        touch(&resources.join("viewer/index.html"));
        std::fs::create_dir_all(resources.join("src/services/ingest")).unwrap();
        let packs = root.join("packs");
        let speech = if cfg!(windows) {
            packs.join("speech").join("Scripts").join("pythonw.exe")
        } else {
            packs.join("speech").join("bin").join("python")
        };
        touch(&speech);

        let layout = Layout::installed(&resources, packs);
        assert!(layout.problems().is_empty(), "{:?}", layout.problems());
        assert!(layout.gaze.is_some());
        assert!(layout.pack_python("recon", false).is_none());

        let vault = root.join("DAYCUBE").join("vault");
        let app = root.join("app").join(exe("DayCube"));
        let env: std::collections::HashMap<_, _> = layout.python_env(&vault, &app).into_iter().collect();
        assert_eq!(env["DAYCUBE_VAULT_ROOT"], OsString::from(&vault));
        assert_eq!(env["DAYCUBE_ENV_FILE"], OsString::from(root.join("DAYCUBE").join(".env")));
        assert_eq!(env["DAYCUBE_AUTO_RESTART"], OsString::from("false"));
        assert_eq!(env["DAYCUBE_SPEECH_PYTHON"], OsString::from(&speech));
        assert!(env.contains_key("DAYCUBE_GAZE_PYTHON"));
        assert!(!env.contains_key("DAYCUBE_RECON_PYTHON"));
        assert_eq!(env["HF_HOME"], OsString::from(root.join("cache").join("huggingface")));
        assert_eq!(env["FASTEMBED_CACHE_PATH"], OsString::from(root.join("cache").join("fastembed")));
        assert_eq!(layout.model_cache().len(), 2, "the models' folders are named in one place");
        // The API starts the app to install a pack, and reads the install's state and log in the packs folder.
        assert_eq!(env["DAYCUBE_APP_EXE"], OsString::from(&app));
        assert_eq!(env["DAYCUBE_PACKS"], OsString::from(root.join("packs")));

        // The poses pack is named before it exists, so one installed while the app runs is found by the next scan.
        let poses = if cfg!(windows) {
            root.join("packs").join("poses").join("Scripts").join("python.exe")
        } else {
            root.join("packs").join("poses").join("bin").join("python")
        };
        assert!(!poses.exists() && layout.pack_python("poses", false).is_none());
        assert_eq!(env["DAYCUBE_POSES_PYTHON"], OsString::from(&poses));
        assert_eq!(layout.pack_interpreter("poses"), poses);
        touch(&poses);
        assert_eq!(layout.pack_python("poses", false), Some(poses.clone()));
        let later: std::collections::HashMap<_, _> = layout.python_env(&vault, &app).into_iter().collect();
        assert_eq!(later["DAYCUBE_POSES_PYTHON"], OsString::from(&poses));

        // So is the painter's, for the same reason: one installed while the app runs paints the next scan.
        let painter = if cfg!(windows) {
            root.join("packs").join("painter").join("Scripts").join("python.exe")
        } else {
            root.join("packs").join("painter").join("bin").join("python")
        };
        assert!(!painter.exists() && layout.pack_python(PAINTER, false).is_none());
        assert_eq!(env["DAYCUBE_PAINTER_PYTHON"], OsString::from(&painter));
        assert_eq!(layout.pack_interpreter(PAINTER), painter);
        touch(&painter);
        assert_eq!(layout.pack_python(PAINTER, false), Some(painter.clone()));
        let after: std::collections::HashMap<_, _> = layout.python_env(&vault, &app).into_iter().collect();
        assert_eq!(after["DAYCUBE_PAINTER_PYTHON"], OsString::from(&painter));
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn the_poses_and_painter_packs_are_packs_and_a_windowless_interpreter_is_preferred_where_there_is_one() {
        assert_eq!(PACKS, ["speech", "recon", "poses", "painter"]);
        assert_eq!((POSES, PAINTER), ("poses", "painter"), "the folder names services/<name> and tools.html use");
        let root = std::env::temp_dir().join(format!("daycube-layout-quiet-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let layout = Layout::installed(&root.join("res"), root.join("packs"));
        let python = layout.pack_interpreter("speech");
        let quiet = python.with_file_name("pythonw.exe");
        touch(&python);
        assert_eq!(layout.pack_python("speech", true), Some(python.clone()));
        touch(&quiet);
        assert_eq!(layout.pack_python("speech", true), Some(quiet));
        assert_eq!(layout.pack_python("speech", false), Some(python));
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn missing_parts_are_named() {
        let layout = Layout::installed(Path::new("/nonexistent/daycube"), PathBuf::from("/nonexistent/packs"));
        let problems = layout.problems().join("; ");
        assert!(problems.contains("Python runtime"));
        assert!(problems.contains("viewer"));
        assert!(problems.contains("sources"));
    }

    #[test]
    fn checkout_leaves_environment_discovery_to_the_receiver() {
        let layout = Layout::checkout(Path::new("/repo"), PathBuf::from("/packs"));
        let app = Path::new("/repo/DayCube");
        let env: std::collections::HashMap<_, _> =
            layout.python_env(Path::new("/repo/vault"), app).into_iter().collect();
        assert!(!env.contains_key("DAYCUBE_GAZE_PYTHON"));
        assert!(!env.contains_key("DAYCUBE_POSES_PYTHON") && !env.contains_key("HF_HOME"));
        assert!(!env.contains_key("DAYCUBE_PAINTER_PYTHON"), "a checkout's painter is services/painter/.venv");
        // A checkout installs no pack and has no app to start one: the API says so (409) and gives the command.
        assert!(!env.contains_key("DAYCUBE_APP_EXE") && !env.contains_key("DAYCUBE_PACKS"));
        assert_eq!(env["DAYCUBE_DESKTOP"], OsString::from("1"), "the app sets this one in a checkout too");
        assert_eq!(layout.viewer, PathBuf::from("/repo/apps/viewer/dist"));
    }
}
