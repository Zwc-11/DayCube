//! ``DayCube.exe --self-test``: the installed app proves itself without a person watching. It starts
//! as usual, then checks that the API answers, that the receiver answers on 127.0.0.1:7700, and,
//! from the API's request record (``/__selftest``, on only in this mode), that the window loaded the
//! viewer's page, scripts and data, and that the token the app injected is on the page and accepted
//! (a probe the app runs inside the window calls ``/__desktop/token`` with it). The same probe says which GPU the window's
//! WebGL draws with and how long its frames take (``/__desktop/probe``, answered back in ``/__selftest``): the check that
//! ``--force_high_performance_gpu`` (``lib.rs``, ``browser_args``) moved the window to the discrete GPU. Both are reported
//! and neither is judged: a CI runner has no GPU, and a hidden window draws no frames.

use serde::Serialize;
use serde_json::Value;
use std::time::{Duration, Instant};

use crate::http;

#[derive(Debug, Default, Serialize)]
pub struct Report {
    pub pass: bool,
    /// The API's port (the production test reads it to drive the app); 0 where the app stopped before it chose one.
    pub port: u16,
    pub api_health: bool,
    pub page_loaded: bool,
    pub scripts_loaded: usize,
    pub api_reads: usize,
    pub token_accepted: bool,
    pub refused_api_calls: Vec<String>,
    pub receiver: Option<Value>,
    pub receiver_required: bool,
    /// The GPU WebGL draws with in the window (``UNMASKED_RENDERER_WEBGL``, else ``RENDERER``), as the probe read it. None
    /// where the probe did not report (or sent something else) or the window has no WebGL. Not judged.
    pub webgl_renderer: Option<String>,
    /// The median of the milliseconds between the window's animation frames, and the 95th percentile of them. None where
    /// the probe saw fewer than two frames: a hidden or minimised WebView2 stops ``requestAnimationFrame``. Not judged.
    pub frame_ms_median: Option<f64>,
    pub frame_ms_p95: Option<f64>,
    /// How many ``requestAnimationFrame`` callbacks the probe counted (the intervals above are one fewer). 0 where the
    /// window drew none. Not judged.
    pub frames: Option<u32>,
    pub seconds: f64,
    pub problems: Vec<String>,
}

/// Judge the window's requests as the API recorded them.
pub fn judge(requests: &[Value], report: &mut Report) {
    let ok = |r: &Value| r["status"].as_u64().is_some_and(|s| (200..400).contains(&s));
    let path = |r: &Value| r["path"].as_str().unwrap_or("").to_string();
    report.page_loaded = requests.iter().any(|r| path(r) == "/" && ok(r));
    report.scripts_loaded =
        requests.iter().filter(|r| path(r).starts_with("/assets/") && path(r).ends_with(".js") && ok(r)).count();
    // The app's own health checks also call /api/health: count the viewer's data reads.
    let api: Vec<&Value> =
        requests.iter().filter(|r| path(r).starts_with("/api/") && path(r) != "/api/health").collect();
    report.api_reads = api.iter().filter(|r| ok(r)).count();
    report.refused_api_calls = api.iter().filter(|r| r["status"].as_u64() == Some(401)).map(|r| path(r)).collect();
    report.token_accepted = requests.iter().any(|r| path(r) == "/__desktop/token" && r["status"].as_u64() == Some(204));
}

fn complete(report: &Report) -> bool {
    report.api_health
        && report.page_loaded
        && report.api_reads > 0
        && report.token_accepted
        && report.refused_api_calls.is_empty()
        && (!report.receiver_required || report.receiver.is_some())
}

/// Seconds the probe counts animation frames for: about 120 intervals at 60 Hz, enough for a median and a 95th percentile that
/// one slow frame does not move, and short enough that the self-test is no more than this much longer.
pub const PROBE_FRAMES_S: u64 = 2;

/// Seconds past the frames' end after which the probe reports without them. A hidden or minimised WebView2 stops
/// ``requestAnimationFrame``, and the report (the renderer, and no frame times) must come all the same. A window just shown
/// draws its first frame within a fraction of a second, so frames still missing two seconds after their time are not coming.
pub const PROBE_GRACE_S: u64 = 2;

/// A page that is not shown runs its timers once a second at most, so the give-up above can be this much late.
const PROBE_TIMER_LATE_S: u64 = 1;

/// The poll's own 500 ms round and the post to the API, in whole seconds.
const PROBE_POST_S: u64 = 1;

/// How long ``run`` waits for the probe's report after it first ran the probe, once everything else has passed: the frames, the
/// give-up, a timer's lateness and the post. A report that has not come by then is not coming (a window that never ran the
/// script), and the run ends without it: the report is not what decides the pass.
const PROBE_REPORT_WAIT: Duration =
    Duration::from_secs(PROBE_FRAMES_S + PROBE_GRACE_S + PROBE_TIMER_LATE_S + PROBE_POST_S);

/// Characters of the renderer string the probe sends: WebGL's strings run to about 100 ("ANGLE (NVIDIA, NVIDIA GeForce RTX
/// 5070 (0x00002F04) Direct3D11 vs_5_0 ps_5_0, D3D11-32.0.15.7602)"). It is ``PROBE_RENDERER_MAX`` of ``ingest/desktop.py``,
/// which refuses a longer one.
pub const PROBE_RENDERER_CHARS: usize = 256;

/// The probe run inside the viewer window (``PROBE`` with its numbers put in: ``probe_script``). Its first statement is
/// the token check, as it always was: the injected token against ``/__desktop/token``. The rest, once per page (the check
/// is run again each round until the token is accepted):
/// - asks WebGL for a context with ``powerPreference: 'high-performance'`` on a canvas that is not in the page, as the
///   viewer's renderers do (``webgl2``, else ``webgl``), reads ``UNMASKED_RENDERER_WEBGL`` (else ``RENDERER``) and gives the
///   context up (``WEBGL_lose_context``);
/// - counts ``requestAnimationFrame`` callbacks for ``PROBE_FRAMES_S`` seconds, and takes the median and the 95th percentile
///   (nearest rank) of the milliseconds between them, to 0.01 ms (finer than the animation timestamps resolve);
/// - posts ``{renderer, frame_ms_median, frame_ms_p95, frames}`` to ``/__desktop/probe`` with the token. Where the window is
///   hidden or minimised and the frames never come, it posts ``PROBE_GRACE_S`` seconds later with the intervals ``null`` and
///   ``frames`` 0; where WebGL is missing, ``renderer`` is ``null``.
///
/// The window is shown by ``--self-test`` unless ``--background`` was also given (``open_main``): it is neither shown nor
/// focused for the probe. The frames are those of the page as it is, the viewer on its first view.
const PROBE: &str = r#"fetch('/__desktop/token',{cache:'no-store',headers:{Authorization:'Bearer '+(((window.__DAYCUBE_DESKTOP__||{}).token)||'')}});
(function(){
if(window.__daycubeProbe)return;
window.__daycubeProbe=true;
var FRAMES_MS=@FRAMES_MS@,GRACE_MS=@GRACE_MS@,RENDERER_CHARS=@RENDERER_CHARS@,TAIL=0.95,DIGITS=2;
var token=((window.__DAYCUBE_DESKTOP__||{}).token)||'';
var renderer=null;
function context(){
var kinds=['webgl2','webgl'];
for(var i=0;i<kinds.length;i++){
var gl=document.createElement('canvas').getContext(kinds[i],{powerPreference:'high-performance'});
if(gl)return gl;
}
return null;
}
try{
var gl=context();
if(gl){
var info=gl.getExtension('WEBGL_debug_renderer_info');
var name=info?gl.getParameter(info.UNMASKED_RENDERER_WEBGL):gl.getParameter(gl.RENDERER);
if(typeof name==='string')renderer=name.slice(0,RENDERER_CHARS);
var lose=gl.getExtension('WEBGL_lose_context');
if(lose)lose.loseContext();
}
}catch(e){}
var stamps=[],done=false,timer=0;
function round(x){return Number(x.toFixed(DIGITS));}
function finish(){
if(done)return;
done=true;
clearTimeout(timer);
var gaps=[];
for(var i=1;i<stamps.length;i++)gaps.push(stamps[i]-stamps[i-1]);
gaps.sort(function(a,b){return a-b;});
var n=gaps.length,median=null,tail=null;
if(n){
median=round(n%2?gaps[(n-1)/2]:(gaps[n/2-1]+gaps[n/2])/2);
tail=round(gaps[Math.max(0,Math.ceil(TAIL*n)-1)]);
}
fetch('/__desktop/probe',{method:'POST',cache:'no-store',headers:{Authorization:'Bearer '+token,'Content-Type':'application/json'},body:JSON.stringify({renderer:renderer,frame_ms_median:median,frame_ms_p95:tail,frames:stamps.length})}).catch(function(){});
}
function tick(now){
if(done)return;
stamps.push(now);
if(now-stamps[0]>=FRAMES_MS)finish();else requestAnimationFrame(tick);
}
requestAnimationFrame(tick);
timer=setTimeout(finish,FRAMES_MS+GRACE_MS);
})();
"#;

/// ``PROBE`` with its three numbers put in, in milliseconds and characters.
pub fn probe_script() -> String {
    PROBE
        .replace("@FRAMES_MS@", &Duration::from_secs(PROBE_FRAMES_S).as_millis().to_string())
        .replace("@GRACE_MS@", &Duration::from_secs(PROBE_GRACE_S).as_millis().to_string())
        .replace("@RENDERER_CHARS@", &PROBE_RENDERER_CHARS.to_string())
}

/// Read the window's probe report from the body of ``/__selftest`` into ``report``. True where the body has one (any
/// value but null); the fields it does not carry in the right type stay None, so a report of the wrong shape says nothing
/// rather than something wrong. Where the body has none (the window's probe has not reported yet) ``report`` is left as it is.
pub fn read_probe(body: &Value, report: &mut Report) -> bool {
    let Some(probe) = body.get("probe").filter(|p| !p.is_null()) else {
        return false;
    };
    report.webgl_renderer = probe["renderer"].as_str().map(str::to_string);
    report.frame_ms_median = probe["frame_ms_median"].as_f64();
    report.frame_ms_p95 = probe["frame_ms_p95"].as_f64();
    report.frames = probe["frames"].as_u64().and_then(|n| u32::try_from(n).ok());
    true
}

pub fn run(port: u16, receiver_required: bool, limit: Duration, probe: impl Fn()) -> Report {
    run_waiting(port, receiver_required, limit, PROBE_REPORT_WAIT, probe)
}

/// ``run`` with the time it waits for the probe's report given (the tests shorten it).
fn run_waiting(port: u16, receiver_required: bool, limit: Duration, probe_wait: Duration, probe: impl Fn()) -> Report {
    let started = Instant::now();
    let mut report = Report { port, receiver_required, ..Report::default() };
    let short = Duration::from_secs(3);
    let mut probe_ran: Option<Instant> = None;
    let mut probe_reported = false;
    while started.elapsed() < limit {
        report.api_health = http::get(port, "/api/health", short).is_ok_and(|r| r.status == 200);
        if let Ok(reply) = http::get(port, "/__selftest", short) {
            if let Ok(body @ Value::Object(_)) = serde_json::from_str::<Value>(&reply.body) {
                if let Some(Value::Array(requests)) = body.get("requests") {
                    judge(requests, &mut report);
                }
                probe_reported = read_probe(&body, &mut report);
                // Data reads come from the viewer's scripts (from the network or the webview's cache).
                if report.page_loaded && report.api_reads > 0 && !report.token_accepted {
                    probe_ran.get_or_insert_with(Instant::now);
                    probe(); // again each round until accepted: the page may still be loading
                }
            }
        }
        if receiver_required && report.receiver.is_none() {
            report.receiver = http::get(crate::RECEIVER_PORT, "/status", short)
                .ok()
                .filter(|r| r.status == 200)
                .and_then(|r| serde_json::from_str(&r.body).ok());
        }
        // The probe's report comes a few seconds after the token's check: wait for it, up to ``probe_wait``.
        let probe_pending = !probe_reported && probe_ran.is_some_and(|at| at.elapsed() < probe_wait);
        if complete(&report) && !probe_pending {
            break;
        }
        std::thread::sleep(Duration::from_millis(500));
    }
    report.pass = complete(&report);
    if !report.pass {
        let checks = [
            (report.api_health, "the API did not answer /api/health"),
            (report.page_loaded, "the window did not load the viewer's page"),
            (report.api_reads > 0, "the viewer's scripts read no data from the API"),
            (report.token_accepted, "the token injected into the window was missing or refused"),
            (report.refused_api_calls.is_empty(), "the API refused the window's token"),
            (!report.receiver_required || report.receiver.is_some(), "the receiver did not answer on 127.0.0.1:7700"),
        ];
        report.problems = checks.iter().filter(|(ok, _)| !ok).map(|(_, why)| why.to_string()).collect();
    }
    report.seconds = started.elapsed().as_secs_f64();
    report
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use std::io::{Read, Write};
    use std::net::{Ipv4Addr, TcpListener};
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::{Arc, Mutex};
    use std::thread::JoinHandle;

    #[test]
    fn a_rendered_viewer_with_the_token_passes() {
        let requests = vec![
            json!({"path": "/", "status": 200, "bearer": false}),
            json!({"path": "/assets/index-a1.js", "status": 200, "bearer": false}),
            json!({"path": "/assets/index-a1.css", "status": 200, "bearer": false}),
            json!({"path": "/api/health", "status": 200, "bearer": false}),
            json!({"path": "/api/day/2026-10-20", "status": 304, "bearer": false}),
            json!({"path": "/__desktop/token", "status": 204, "bearer": true}),
        ];
        let mut report = Report { api_health: true, ..Report::default() };
        judge(&requests, &mut report);
        assert!(report.page_loaded);
        assert_eq!(report.scripts_loaded, 1);
        assert_eq!(report.api_reads, 1, "health checks are the app's, not the viewer's");
        assert!(report.token_accepted);
        assert!(complete(&report));
    }

    #[test]
    fn the_report_says_the_apis_port_and_zero_where_it_is_not_known() {
        let report = |port| serde_json::to_value(Report { port, ..Report::default() }).unwrap();
        assert_eq!(report(7701)["port"], 7701);
        assert_eq!(report(Report::default().port)["port"], 0);
    }

    #[test]
    fn missing_token_or_receiver_fails() {
        let requests = vec![
            json!({"path": "/", "status": 200, "bearer": false}),
            json!({"path": "/assets/index-a1.js", "status": 200, "bearer": false}),
            json!({"path": "/api/days", "status": 200, "bearer": false}),
            json!({"path": "/api/ask", "status": 401, "bearer": false}),
            json!({"path": "/__desktop/token", "status": 401, "bearer": true}),
        ];
        let mut report = Report { api_health: true, ..Report::default() };
        judge(&requests, &mut report);
        assert!(!report.token_accepted);
        assert_eq!(report.refused_api_calls, ["/api/ask"]);
        assert!(!complete(&report));

        let mut with_token = Report { api_health: true, receiver_required: true, ..Report::default() };
        judge(
            &[
                json!({"path": "/", "status": 200}),
                json!({"path": "/assets/x.js", "status": 200}),
                json!({"path": "/api/days", "status": 200}),
                json!({"path": "/__desktop/token", "status": 204, "bearer": true}),
            ],
            &mut with_token,
        );
        assert!(!complete(&with_token), "the receiver is required");
        with_token.receiver = Some(json!({"paused": false}));
        assert!(complete(&with_token));
    }

    const RTX: &str =
        "ANGLE (NVIDIA, NVIDIA GeForce RTX 5070 (0x00002F04) Direct3D11 vs_5_0 ps_5_0, D3D11-32.0.15.7602)";

    #[test]
    fn the_probe_report_is_read_from_the_selftest_body() {
        let body = json!({
            "requests": [],
            "probe": {"renderer": RTX, "frame_ms_median": 16.7, "frame_ms_p95": 17.1, "frames": 119},
        });
        let mut report = Report::default();
        assert!(read_probe(&body, &mut report));
        assert_eq!(report.webgl_renderer.as_deref(), Some(RTX));
        assert_eq!(report.frame_ms_median, Some(16.7));
        assert_eq!(report.frame_ms_p95, Some(17.1));
        assert_eq!(report.frames, Some(119));
    }

    #[test]
    fn a_window_that_drew_no_frames_or_has_no_webgl_reports_what_it_has() {
        // A hidden WebView2 stops requestAnimationFrame: the renderer is there, the intervals are null, the count is 0.
        let hidden = json!({"probe": {"renderer": RTX, "frame_ms_median": null, "frame_ms_p95": null, "frames": 0}});
        let mut report = Report::default();
        assert!(read_probe(&hidden, &mut report));
        assert_eq!(report.webgl_renderer.as_deref(), Some(RTX));
        assert_eq!((report.frame_ms_median, report.frame_ms_p95, report.frames), (None, None, Some(0)));
        // No WebGL: the intervals are there, the renderer is not.
        let no_gl = json!({"probe": {"renderer": null, "frame_ms_median": 16.7, "frame_ms_p95": 33.4, "frames": 120}});
        let mut report = Report::default();
        assert!(read_probe(&no_gl, &mut report));
        assert_eq!(
            (report.webgl_renderer, report.frame_ms_median, report.frame_ms_p95),
            (None, Some(16.7), Some(33.4))
        );
    }

    #[test]
    fn a_body_without_the_report_leaves_the_fields_alone() {
        let had = || Report { webgl_renderer: Some("kept".into()), frames: Some(5), ..Report::default() };
        for body in [json!({"requests": []}), json!({"requests": [], "probe": null}), json!([1, 2]), json!("probe")] {
            let mut report = had();
            assert!(!read_probe(&body, &mut report), "{body}");
            assert_eq!((report.webgl_renderer.as_deref(), report.frames), (Some("kept"), Some(5)), "{body}");
            assert_eq!((report.frame_ms_median, report.frame_ms_p95), (None, None), "{body}");
        }
    }

    #[test]
    fn a_malformed_report_says_nothing_rather_than_something_wrong() {
        let wrong = [
            json!({"probe": "NVIDIA"}),
            json!({"probe": [RTX, 16.7]}),
            json!({"probe": {}}),
            json!({"probe": {"renderer": 5, "frame_ms_median": "16.7", "frame_ms_p95": [17.1], "frames": -1}}),
            json!({"probe": {"renderer": ["a"], "frame_ms_median": true, "frame_ms_p95": {}, "frames": 119.5}}),
            json!({"probe": {"renderer": null, "frame_ms_median": null, "frame_ms_p95": null, "frames": 4294967296u64}}),
        ];
        for body in wrong {
            let mut report = Report { webgl_renderer: Some("old".into()), frames: Some(1), ..Report::default() };
            assert!(read_probe(&body, &mut report), "a value that is not null is a report, if a wrong one: {body}");
            assert_eq!(report.webgl_renderer, None, "{body}");
            assert_eq!((report.frame_ms_median, report.frame_ms_p95, report.frames), (None, None, None), "{body}");
        }
        // The count is a u32: the largest one is kept.
        let mut report = Report::default();
        read_probe(&json!({"probe": {"frames": 4294967295u64}}), &mut report);
        assert_eq!(report.frames, Some(u32::MAX));
    }

    #[test]
    fn the_gpu_fields_are_in_the_report_and_do_not_decide_the_pass() {
        let requests = vec![
            json!({"path": "/", "status": 200}),
            json!({"path": "/assets/index-a1.js", "status": 200}),
            json!({"path": "/api/days", "status": 200}),
            json!({"path": "/__desktop/token", "status": 204, "bearer": true}),
        ];
        let mut report = Report { api_health: true, ..Report::default() };
        judge(&requests, &mut report);
        assert!(complete(&report), "a CI runner has no GPU: no renderer, no frames, still a pass");
        read_probe(
            &json!({"probe": {"renderer": "Microsoft Basic Render Driver", "frame_ms_median": 500.0, "frame_ms_p95": 900.0, "frames": 3}}),
            &mut report,
        );
        assert!(complete(&report), "a software renderer and slow frames are reported, not judged");
        let written = serde_json::to_value(&report).unwrap();
        assert_eq!(written["webgl_renderer"], "Microsoft Basic Render Driver");
        assert_eq!((written["frame_ms_median"].as_f64(), written["frame_ms_p95"].as_f64()), (Some(500.0), Some(900.0)));
        assert_eq!(written["frames"], 3);
        // Without a report the keys are still there, null: video-test.ps1 reads them from selftest.json.
        let none = serde_json::to_value(Report::default()).unwrap();
        for key in ["webgl_renderer", "frame_ms_median", "frame_ms_p95", "frames"] {
            assert!(none.get(key).is_some_and(Value::is_null), "{key} in {none}");
        }
    }

    #[test]
    fn the_probe_keeps_the_token_check_and_has_its_numbers_put_in() {
        let script = probe_script();
        // The token check is the first statement, as it always was.
        assert!(script.starts_with(
            "fetch('/__desktop/token',{cache:'no-store',headers:{Authorization:'Bearer '+(((window.__DAYCUBE_DESKTOP__||{}).token)||'')}});\n"
        ));
        assert!(!script.contains('@'), "every placeholder is replaced: {script}");
        assert!(script.contains("FRAMES_MS=2000,GRACE_MS=2000,RENDERER_CHARS=256,"), "{script}");
        for wanted in [
            "powerPreference:'high-performance'",
            "'webgl2','webgl'",
            "WEBGL_debug_renderer_info",
            "UNMASKED_RENDERER_WEBGL",
            "gl.getParameter(gl.RENDERER)",
            "WEBGL_lose_context",
            "requestAnimationFrame",
            "'/__desktop/probe'",
            "frame_ms_median",
            "frame_ms_p95",
        ] {
            assert!(script.contains(wanted), "{wanted}");
        }
        // A window that shows no frames still reports, and the run waits for it longer than that.
        assert!(PROBE_REPORT_WAIT > Duration::from_secs(PROBE_FRAMES_S + PROBE_GRACE_S));
    }

    /// A stand-in for the desktop API: ``/api/health`` answers, and ``/__selftest`` answers ``record``, which the test changes
    /// as the window's requests and probe report would.
    struct FakeApi {
        port: u16,
        record: Arc<Mutex<Value>>,
        stop: Arc<AtomicBool>,
        thread: Option<JoinHandle<()>>,
    }

    impl FakeApi {
        fn start(record: Value) -> FakeApi {
            let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).unwrap();
            listener.set_nonblocking(true).unwrap();
            let port = listener.local_addr().unwrap().port();
            let (record, stop) = (Arc::new(Mutex::new(record)), Arc::new(AtomicBool::new(false)));
            let (served, halt) = (record.clone(), stop.clone());
            let thread = std::thread::spawn(move || {
                while !halt.load(Ordering::SeqCst) {
                    let Ok((mut stream, _)) = listener.accept() else {
                        std::thread::sleep(Duration::from_millis(5));
                        continue;
                    };
                    stream.set_nonblocking(false).unwrap();
                    stream.set_read_timeout(Some(Duration::from_secs(2))).unwrap();
                    let mut head = Vec::new();
                    let mut buf = [0u8; 512];
                    while !head.windows(4).any(|w| w == b"\r\n\r\n") {
                        match stream.read(&mut buf) {
                            Ok(n) if n > 0 => head.extend_from_slice(&buf[..n]),
                            _ => break,
                        }
                    }
                    let head = String::from_utf8_lossy(&head).into_owned();
                    let path = head.split_whitespace().nth(1).unwrap_or("");
                    let (status, body) = match path {
                        "/api/health" => ("200 OK", "{}".to_string()),
                        "/__selftest" => ("200 OK", served.lock().unwrap().to_string()),
                        _ => ("404 Not Found", String::new()),
                    };
                    let _ = write!(stream, "HTTP/1.0 {status}\r\n\r\n{body}");
                }
            });
            FakeApi { port, record, stop, thread: Some(thread) }
        }

        fn viewer_loaded() -> FakeApi {
            FakeApi::start(json!({
                "requests": [
                    {"path": "/", "status": 200, "bearer": false},
                    {"path": "/assets/index-a1.js", "status": 200, "bearer": false},
                    {"path": "/api/days", "status": 200, "bearer": true},
                ],
                "probe": null,
            }))
        }
    }

    impl Drop for FakeApi {
        fn drop(&mut self) {
            self.stop.store(true, Ordering::SeqCst);
            if let Some(thread) = self.thread.take() {
                let _ = thread.join();
            }
        }
    }

    /// The window's probe as the app runs it: the token is accepted at once; ``report`` (if any) is posted ``after`` later.
    fn window_probe(record: Arc<Mutex<Value>>, report: Option<Value>, after: Duration) -> impl Fn() {
        let ran = Arc::new(AtomicBool::new(false));
        move || {
            if ran.swap(true, Ordering::SeqCst) {
                return;
            }
            let token = json!({"path": "/__desktop/token", "status": 204, "bearer": true});
            record.lock().unwrap()["requests"].as_array_mut().unwrap().push(token);
            if let Some(report) = report.clone() {
                let record = record.clone();
                std::thread::spawn(move || {
                    std::thread::sleep(after);
                    record.lock().unwrap()["probe"] = report;
                });
            }
        }
    }

    #[test]
    fn the_run_waits_for_the_probes_report_after_the_token_is_accepted() {
        let api = FakeApi::viewer_loaded();
        let report = json!({"renderer": RTX, "frame_ms_median": 16.7, "frame_ms_p95": 17.1, "frames": 119});
        let probe = window_probe(api.record.clone(), Some(report), Duration::from_millis(1500));
        let done = run_waiting(api.port, false, Duration::from_secs(30), Duration::from_secs(20), probe);
        assert!(done.pass && done.token_accepted, "{:?}", done.problems);
        assert_eq!(done.webgl_renderer.as_deref(), Some(RTX));
        assert_eq!((done.frame_ms_median, done.frame_ms_p95, done.frames), (Some(16.7), Some(17.1), Some(119)));
        assert!(done.seconds >= 1.5, "the run ended after {} s, before the report was posted", done.seconds);
    }

    #[test]
    fn a_probe_that_never_reports_is_waited_for_a_while_and_then_passes_without_it() {
        let api = FakeApi::viewer_loaded();
        let probe = window_probe(api.record.clone(), None, Duration::ZERO);
        let wait = Duration::from_millis(1500);
        let done = run_waiting(api.port, false, Duration::from_secs(30), wait, probe);
        assert!(done.pass, "the report is not what decides the pass: {:?}", done.problems);
        assert_eq!(
            (done.webgl_renderer, done.frame_ms_median, done.frame_ms_p95, done.frames),
            (None, None, None, None)
        );
        assert!(done.seconds >= wait.as_secs_f64(), "it did not wait: {} s", done.seconds);
        assert!(done.seconds < 10.0, "it waited past the limit it was given: {} s", done.seconds);
    }

    #[test]
    fn a_run_that_fails_is_not_held_up_by_the_probe() {
        // No token is accepted: the wait for the probe's report only matters once everything else has passed, so a failing run
        // ends at its limit and no later.
        let api = FakeApi::viewer_loaded();
        let done = run_waiting(api.port, false, Duration::from_millis(1200), Duration::from_secs(20), || {});
        assert!(!done.pass);
        assert!(done.problems.iter().any(|p| p.contains("token")), "{:?}", done.problems);
        assert!(done.seconds < 5.0, "{} s", done.seconds);
    }
}
