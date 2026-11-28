"""``python -m capture``: the receiver, its autostart entry, a health check and the Opera history import."""

from __future__ import annotations

import argparse
import logging
import os
import shlex
import sys
from datetime import date
from logging.handlers import RotatingFileHandler
from pathlib import Path
from zoneinfo import ZoneInfo

import httpx
from ingest.config import Settings

PORT = 7700  # the extension's host permission names this port


def _logging(vault_root: Path) -> None:
    # Under pythonw (autostart) there is no console: stdout and stderr are None, which breaks
    # libraries that print. Everything goes to vault/logs/capture.log instead.
    for name in ("stdout", "stderr"):
        if getattr(sys, name) is None:
            setattr(sys, name, open(os.devnull, "w", encoding="utf-8"))  # noqa: SIM115
    (vault_root / "logs").mkdir(parents=True, exist_ok=True)
    handlers: list[logging.Handler] = [
        RotatingFileHandler(vault_root / "logs" / "capture.log", maxBytes=2_000_000, backupCount=3, encoding="utf-8")
    ]
    if sys.stderr.isatty():
        handlers.append(logging.StreamHandler())
    logging.basicConfig(level=logging.INFO, handlers=handlers, format="%(asctime)s %(name)s %(levelname)s %(message)s")


def _split(command: str | None) -> list[str] | None:
    """A command line as arguments. Windows paths keep their backslashes; quotes only group."""
    if not command:
        return None
    if os.name != "nt":
        return shlex.split(command)
    return [p[1:-1] if len(p) > 1 and p[0] == p[-1] == '"' else p for p in shlex.split(command, posix=False)]


def run(args: argparse.Namespace) -> None:
    import uvicorn

    from .api import create_capture_app
    from .attention import Attention
    from .supervise import GazeSupervisor, gaze_python

    settings = Settings()
    _logging(settings.vault_root)
    log = logging.getLogger("capture")
    attention = Attention(threshold_s=args.dwell_seconds, factor=args.dwell_factor)
    app = create_capture_app(settings, receive=args.receive, attention=attention, on_dwell=_split(args.on_dwell))
    supervisor = None
    if args.gaze:
        python = gaze_python()
        if python is None:
            log.warning("eye tracker not installed: run `uv sync --project services/gaze`")
        else:
            supervisor = GazeSupervisor(python, settings.vault_root, f"http://127.0.0.1:{args.port}")
    log.info(
        "receiver starting on 127.0.0.1:%s (%s)", args.port, "paused" if app.state.receiver.paused else "receiving"
    )
    if supervisor is not None:
        supervisor.start()
    librarian = None
    if args.receive and not args.no_notes:
        from ingest.integrations.models import language_model
        from ingest.review.labels import llm_labeler

        from .librarian import Librarian

        labeler, llm = llm_labeler(settings.category_llm)
        writer, words = language_model(settings.summary_llm, "DAYCUBE_SUMMARY_LLM")
        log.info("category labels from a language model: %s; the day's review worded by: %s", llm,
                 words if writer else f"the template ({words})")  # fmt: skip
        if settings.summary_push:
            log.info("yesterday's review is pushed by %s after %s", settings.summary_push, settings.push_at)
        librarian = Librarian(settings.vault_root, settings.timezone, labeler=labeler, writer=writer, settings=settings)
        librarian.start()
    from .inbox import PhoneInbox

    inbox = PhoneInbox(settings.vault_root)  # phone exports dropped into vault/inbox/phone
    inbox.start()
    from .memories import MemoryMaker, recon_python

    maker = None
    if (recon := recon_python()) is not None:
        maker = MemoryMaker(settings.vault_root, recon)  # photos in vault/inbox/memories, with SHARP
        maker.start()
    else:
        log.info("memories not made: run `uv sync --project services/recon` (docs/memories.md)")
    from .jobs import JobRunner
    from .supervise import WorkerSupervisor, speech_python

    speech = None
    if args.receive and (python := speech_python()) is not None:
        # Speech jobs run in their own environment (services/speech), on the GPU, leased over HTTP.
        speech = WorkerSupervisor("speech worker", [str(python), "-m", "speech", "serve", "--vault",
                                                    str(settings.vault_root), "--receiver", f"http://127.0.0.1:{args.port}"])  # fmt: skip
        speech.start()

    # The vault's jobs (a scan's 3D, ...): CPU stages at once, GPU stages while the PC is free.
    runners = [JobRunner(settings.vault_root, needs) for needs in ("cpu", "gpu")]
    for runner in runners:
        runner.start()
    receiver = app.state.receiver
    if args.no_screen:
        receiver.screen_problem = "started with --no-screen"
    else:
        from .screen import start as read_screen

        receiver.screen, receiver.screen_problem = read_screen(receiver, screen_file(settings.vault_root))
        if receiver.screen is None:
            log.warning("not reading the screen: %s", receiver.screen_problem)
    if args.no_inputs:
        receiver.inputs_problem = "started with --no-inputs"
    elif args.receive:
        from .inputs import start as count_inputs

        receiver.inputs, receiver.inputs_problem = count_inputs(receiver)  # after the screen reader: its exclusions
        if receiver.inputs is None:
            log.warning("not counting typing and mouse input: %s", receiver.inputs_problem)
    doing = None
    if args.receive and not args.no_inputs:
        from .doingnow import start as doing_box

        doing, problem = doing_box(receiver)
        if doing is None:
            log.warning("no Alt+Shift+N box: %s", problem)
    if args.receive and not args.no_inputs:
        from .buddy import start as buddy_box

        _box, problem = buddy_box(receiver)
        if problem:
            log.warning("no Alt+Shift+A buddy box: %s", problem)
    microphone = None
    if args.receive and not args.no_microphone:
        from .microphone import start as listen

        receiver.microphone = microphone = listen(receiver, settings.vault_root)  # only while switched on
    updater = None
    if args.receive and settings.auto_restart:
        from .api import CODE
        from .update import start as watch_code

        updater = watch_code(receiver, settings.vault_root, CODE)
    try:
        uvicorn.run(app, host="127.0.0.1", port=args.port, log_config=None, access_log=False)
    finally:
        if updater is not None:
            updater.stop()
        if supervisor is not None:
            supervisor.stop()
        if librarian is not None:
            librarian.stop()
        inbox.stop()
        if maker is not None:
            maker.stop()
        for runner in runners:
            runner.stop()
        if speech is not None:
            speech.stop()
        if receiver.screen is not None:
            receiver.screen.stop()
        if microphone is not None:
            microphone.stop()
            microphone.join(30)  # an open recording is closed and kept
        log.info("receiver stopped")


def import_phone(args: argparse.Namespace) -> None:
    from ingest.phone.importer import import_phone as run_import
    from ingest.vault import Vault

    vault = Vault(Settings().vault_root)
    vault.initialize()
    result = run_import(vault, args.paths, transcribe=not args.no_transcribe)
    for day, written in result["days"].items():
        print(f"{day}: {written['places']} visits, {written['transits']} trips, {len(written['moments'])} moments")
    for item in result["skipped"]:
        print(f"left out {', '.join(Path(p).name for p in item['paths'])}: {item['reason']}")


def screen_file(vault_root: Path) -> Path:
    return vault_root / "capture" / "screen.json"


def microphone(args: argparse.Namespace) -> None:
    """Switch the desk microphone on or off, or pick its device; a running receiver picks the
    change up within seconds. Without a state, print the setting and the input devices."""
    import json

    from ingest.vault import atomic_text

    from .microphone import SETTINGS
    from .microphone import settings as current_settings

    vault_root = Settings().vault_root
    current = current_settings(vault_root)
    if args.state is not None:
        current["enabled"] = args.state == "on"
    if args.device is not None:
        current["device"] = args.device or None
    if args.state is not None or args.device is not None:
        (vault_root / SETTINGS).parent.mkdir(parents=True, exist_ok=True)
        atomic_text(vault_root / SETTINGS, json.dumps(current) + "\n")
    on = "on" if current.get("enabled") else "off"
    device = current.get("device") or "Windows' default input"
    print(f"Desk microphone: {on}, device: {device}.")
    try:
        import sounddevice as sd  # type: ignore[import-not-found]

        default = sd.default.device[0]
        for index, device in enumerate(sd.query_devices()):
            if device["max_input_channels"] > 0:
                print(f"  {'*' if index == default else ' '} {device['name']}")
    except Exception as error:  # noqa: BLE001 - the setting is written either way
        print(f"  input devices not listed: {error}")


def screen(args: argparse.Namespace) -> None:
    """Turn reading the window under the gaze (any app) on or off, or exclude an app from it. A
    running receiver picks the change up within a second."""
    import json

    settings = Settings()
    if args.state == "check":
        check_screen()
        return
    path = screen_file(settings.vault_root)
    try:
        current = json.loads(path.read_text(encoding="utf-8"))
        current = current if isinstance(current, dict) else {}
    except (OSError, ValueError):
        current = {}
    excluded = [str(app).casefold() for app in current.get("exclude_apps", []) if isinstance(app, str)]
    if args.state in ("on", "off"):
        current["enabled"] = args.state == "on"
    for app in args.exclude or []:
        app = app.casefold() if app.casefold().endswith(".exe") else app.casefold() + ".exe"
        excluded = sorted({*excluded, app})
    for app in args.include or []:
        app = app.casefold() if app.casefold().endswith(".exe") else app.casefold() + ".exe"
        excluded = [a for a in excluded if a != app]
    current["exclude_apps"] = excluded
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(current, indent=1) + "\n", encoding="utf-8")
    state = "on" if current.get("enabled", True) else "off"
    print(
        f"Reading the window under your gaze: {state}." + (f" Never read: {', '.join(excluded)}." if excluded else "")
    )


def check_screen() -> None:
    """Read the window in front once, as the receiver would, and print what was found."""
    import time

    from .screen import Win32System, blocks_of, engine, why_not

    system = Win32System()
    print("Reading the window in front in 3 seconds: bring the one to read to the front.")
    time.sleep(3)
    window = system.foreground()
    if window is None:
        raise SystemExit("No window in front.")
    print(f"{window.app}: {window.title!r}, {window.rect[2]}x{window.rect[3]} at {window.rect[0]},{window.rect[1]}")
    reason = why_not(window)
    if reason is not None:
        print(f"The receiver never reads this window ({reason}); reading it anyway for this check.")
    ocr = engine()
    if getattr(ocr, "languages", None):
        print(f"OCR languages installed in Windows: {', '.join(ocr.languages)}")
    started = time.perf_counter()
    try:
        lines = ocr.read(system.capture(window.rect, window), "check")
    finally:
        system.close()
    took = (time.perf_counter() - started) * 1000
    blocks = blocks_of(lines)
    language = getattr(ocr, "language", "")
    mode = getattr(getattr(ocr, "scripts", None), "modes", {}).get("check", ("",))[0]
    print(
        f"{ocr.name} OCR {language}" + (f" (this window: {mode} text)" if mode else "")
        + f": {len(lines)} lines in {len(blocks)} paragraphs, {took:.0f} ms"
    )  # fmt: skip
    for block in blocks[:12]:
        print(f"  [{block['tag']}] {block['text'][:110]}")


def _status(timeout: float = 2.0) -> dict | None:
    """The running receiver's /status, or None when nothing answers on the port."""
    try:
        # trust_env=False: a system proxy (Windows takes it from the registry) must not see localhost.
        response = httpx.get(f"http://127.0.0.1:{PORT}/status", timeout=timeout, trust_env=False)
        return response.json()
    except (httpx.HTTPError, ValueError):
        return None


def _restart(command: list[str] | str) -> None:
    from . import autostart
    from .restart import code_stamp, restart

    stopped, status = restart(command, _status, autostart.start_detached)
    print(f"Stopped {len(stopped)} receiver and eye tracker processes; started the receiver again.")
    if status is None:
        raise SystemExit("It has not answered on 127.0.0.1:7700 within 45 s: see vault/logs/capture.log.")
    if status.get("code") != code_stamp():
        raise SystemExit(
            "Something older still answers on 127.0.0.1:7700 and was not stopped: end the python processes "
            "in Task Manager, then run python -m capture restart."
        )
    screen = status.get("screen") or {}
    reading = "on" if screen.get("running") else f"not running ({screen.get('reason') or screen.get('error')})"
    print(
        f"Running this checkout's code. Gaze ring over every window: {'on' if (status.get('display') or {}).get('gaze_ring') else 'off (python -m capture ring on)'}. Reading other apps: {reading}."
    )
    print("The eye tracker starts within a few seconds; python -m capture doctor checks everything.")


def restart_receiver(args: argparse.Namespace) -> None:
    """Stop the running receiver and eye tracker and start them again on this checkout's code."""
    from . import autostart

    if args.unattended:
        from .update import noted_command

        _restart_unattended(noted_command(Settings().vault_root) or autostart.current()
                            or autostart.launch_command(gaze=True))  # fmt: skip
    else:
        _restart(autostart.current() or autostart.launch_command(gaze=True))


def _restart_unattended(command: list[str] | str) -> None:
    """The restart the receiver asks for when its checkout's code changed (update.py): no console,
    so the outcome goes to vault/logs/capture.log."""
    from . import autostart
    from .restart import code_stamp, restart

    _logging(Settings().vault_root)
    log = logging.getLogger("capture.update")
    try:
        stopped, status = restart(command, _status, autostart.start_detached)
    except Exception:  # noqa: BLE001 - nobody is watching: the log says it
        log.exception("the restart on this checkout's code failed")
        return
    if status is None:
        log.error("stopped %d receiver and eye tracker processes, but the receiver started again has not "
                  "answered on 127.0.0.1:%s within 45 s", len(stopped), PORT)  # fmt: skip
    elif status.get("code") != code_stamp():
        log.error("restarted, but a receiver on older code still answers on 127.0.0.1:%s", PORT)
    else:
        log.info("restarted on this checkout's code (%s): %d processes stopped", status.get("code"), len(stopped))


def stop_receiver(_: argparse.Namespace) -> None:
    """Stop every receiver and supervised eye tracker on this computer, wherever it was started
    from (the desktop app runs this before it starts its own receiver on 127.0.0.1:7700)."""
    from .restart import ours, processes, stop

    pids = ours(processes(), os.getpid())
    stop(pids)
    print(f"Stopped {len(pids)} receiver and eye tracker processes.")


def install_autostart(args: argparse.Namespace) -> None:
    from . import autostart
    from .restart import code_stamp

    command = autostart.launch_command(gaze=not args.no_gaze, on_dwell=args.on_dwell)
    print(f"Starts at every sign-in:\n  {autostart.install(command)}")
    status = _status()
    if status is None:
        autostart.start_detached(command)
        print("Started it now. Logs: vault/logs/capture.log")
    elif status.get("code") != code_stamp():
        print("The running receiver is older than this checkout: restarting it.")
        _restart(command)
    else:
        print("The receiver is already running this checkout's code.")


def uninstall_autostart(_: argparse.Namespace) -> None:
    from . import autostart

    print("Removed the sign-in entry." if autostart.uninstall() else "There was no sign-in entry.")
    print("A receiver that is running keeps running until you sign out or stop it in Task Manager.")


def autostart_status(_: argparse.Namespace) -> None:
    from . import autostart

    line = autostart.current()
    print(f"Starts at sign-in:\n  {line}" if line else "Not set to start at sign-in.")


def doctor(_: argparse.Namespace) -> None:
    from .doctor import main as check

    settings = Settings()
    raise SystemExit(check(settings.vault_root, settings.timezone, PORT))


def doing(args: argparse.Namespace) -> None:
    """``python -m capture doing "reading CS 341 notes"``: what you are doing now, to a running receiver."""
    import json
    from urllib.error import HTTPError, URLError
    from urllib.request import ProxyHandler, Request, build_opener

    from ingest.vault import Vault

    vault = Vault(Settings().vault_root)
    vault.initialize()
    request = Request(
        f"http://127.0.0.1:{PORT}/doing",
        data=json.dumps({"text": " ".join(args.text), "source": "cli"}).encode(),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {vault.token}"},
        method="POST",
    )
    try:
        with build_opener(ProxyHandler({})).open(request, timeout=3) as response:
            record = json.loads(response.read())
        print(f"Noted at {record['t'][11:16]}: {record['text']}")
    except HTTPError as error:
        raise SystemExit(f"Not noted: {error.code} {error.read(200).decode('utf-8', 'replace')}") from error
    except (URLError, OSError) as error:
        raise SystemExit("Not noted: the receiver is not running (python -m capture restart)") from error


def inputs(args: argparse.Namespace) -> None:
    from .inputs import demo

    raise SystemExit(demo(args.seconds))


def ring(args: argparse.Namespace) -> None:
    """Show or hide the gaze ring over every window: tells a running receiver, else remembers it
    for the next start."""
    import json
    from urllib.error import URLError
    from urllib.request import ProxyHandler, Request, build_opener

    from ingest.vault import Vault

    settings = Settings()
    vault = Vault(settings.vault_root)
    vault.initialize()
    on = args.state == "on"
    request = Request(
        f"http://127.0.0.1:{PORT}/display",
        data=json.dumps({"gaze_ring": on}).encode(),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {vault.token}"},
        method="POST",
    )
    try:
        with build_opener(ProxyHandler({})).open(request, timeout=3) as response:
            response.read()
        print(f"Gaze ring {args.state}.")
    except (URLError, OSError):
        path = vault.root / "capture" / "display.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        try:
            current = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            current = {}
        path.write_text(json.dumps({**current, "gaze_ring": on}) + "\n", encoding="utf-8")
        print(f"The receiver is not running; the gaze ring will be {args.state} when it starts.")


def import_history(args: argparse.Namespace) -> None:
    from ingest.vault import Vault

    from .history import Exclusions, import_history, opera_histories

    settings = Settings()
    sources = [args.profile] if args.profile else opera_histories()
    if not sources:
        raise SystemExit(
            "No Opera History file found under %APPDATA%\\Opera Software; pass --profile <path to History>."
        )
    vault = Vault(settings.vault_root)
    vault.initialize()
    exclusions = Exclusions.for_vault(vault, args.exclude or ())
    since = date.fromisoformat(args.since) if args.since else None
    days = import_history(vault, ZoneInfo(settings.timezone), sources, since=since, exclusions=exclusions)
    print(f"From {', '.join(map(str, sources))}:")
    print(f"  {sum(days.values())} visits on {sum(1 for n in days.values() if n)} days", end="")
    removed = [day for day, n in days.items() if not n]
    print(f"; removed {len(removed)} days with no visits left" if removed else "")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m capture", description="DayCube capture on this computer")
    commands = parser.add_subparsers(dest="command", required=True)

    start = commands.add_parser("run", help="Start the receiver (the default command)")
    start.add_argument("--receive", action="store_true", help="Receive from the start unless a pause is remembered")
    start.add_argument("--gaze", action="store_true", help="Also run the eye tracker from services/gaze")
    start.add_argument(
        "--no-notes", action="store_true", help="Do not keep the day's search index and linked notes current"
    )
    start.add_argument("--dwell-seconds", type=float, default=8.0, help="Shortest fixation time that counts as a dwell")
    start.add_argument(
        "--dwell-factor", type=float, default=2.0, help="A dwell also needs this many times the text's reading time"
    )
    start.add_argument("--on-dwell", help="Command run on each dwell, with the dwell record as JSON on stdin")
    start.add_argument(
        "--no-screen", action="store_true", help="Do not read the window under the gaze in apps other than the browser"
    )
    start.add_argument(
        "--no-inputs", action="store_true",
        help="Do not count typing and mouse input, and no Alt+Shift+N doing-now box",
    )  # fmt: skip
    start.add_argument(
        "--no-microphone", action="store_true", help="Do not listen to the desk microphone, even when switched on"
    )
    start.add_argument("--port", type=int, default=PORT, help=argparse.SUPPRESS)
    start.set_defaults(handler=run)

    auto = commands.add_parser("install-autostart", help="Start receiver and eye tracker at every Windows sign-in")
    auto.add_argument("--no-gaze", action="store_true", help="Leave the eye tracker out")
    auto.add_argument("--on-dwell", help="Command run on each dwell (see run --on-dwell)")
    auto.set_defaults(handler=install_autostart)
    again = commands.add_parser(
        "restart", help="Stop the receiver and eye tracker and start them again on this checkout's code"
    )
    # update.py: no console, the outcome in capture.log, the command line from vault/logs/update.json
    again.add_argument("--unattended", action="store_true", help=argparse.SUPPRESS)
    again.set_defaults(handler=restart_receiver)
    commands.add_parser("uninstall-autostart", help="Remove the sign-in entry").set_defaults(
        handler=uninstall_autostart
    )
    commands.add_parser("stop", help="Stop the running receiver and eye tracker").set_defaults(handler=stop_receiver)
    commands.add_parser("autostart-status", help="Show the sign-in entry").set_defaults(handler=autostart_status)

    commands.add_parser(
        "doctor", help="Check capture from what it recorded: receiver, extension, eye tracker, accuracy, autostart"
    ).set_defaults(handler=doctor)

    show = commands.add_parser("ring", help="Show or hide the gaze ring drawn over every window")
    show.add_argument("state", choices=["on", "off"])
    show.set_defaults(handler=ring)

    note = commands.add_parser("doing", help="Note what you are doing now (as the Alt+Shift+N box does)")
    note.add_argument("text", nargs="+")
    note.set_defaults(handler=doing)

    count = commands.add_parser("inputs", help="Print typing and mouse counts for a while (Windows), to check them")
    count.add_argument("--seconds", type=float, default=30.0)
    count.set_defaults(handler=inputs)

    mic = commands.add_parser(
        "mic", help="Turn the desk microphone on or off (it listens only while you are at the computer)"
    )
    mic.add_argument("state", nargs="?", choices=["on", "off"])
    mic.add_argument("--device", help="Listen to the input device whose name holds this (default: Windows' default)")
    mic.set_defaults(handler=microphone)

    read = commands.add_parser(
        "screen", help="Turn reading the window under your gaze (any app) on or off, or never read an app"
    )
    read.add_argument(
        "state", nargs="?", choices=["on", "off", "check"], help="check: read the window in front once and print it"
    )
    read.add_argument("--exclude", action="append", metavar="APP", help="Never read this program (slack.exe)")
    read.add_argument("--include", action="append", metavar="APP", help="Read this program again")
    read.set_defaults(handler=screen)

    history = commands.add_parser("import-history", help="Copy Opera's history into vault/capture/<date>/history.jsonl")
    history.add_argument("--profile", type=Path, help="A Chromium History file (default: Opera's)")
    history.add_argument("--since", help="First day to import, YYYY-MM-DD (default: all that Opera kept)")
    history.add_argument("--exclude", action="append", help="Leave out a domain and its subdomains (repeatable)")
    history.set_defaults(handler=import_history)

    phone = commands.add_parser(
        "import-phone",
        help="Import phone recordings (Sensor Logger, voice memos, Stray Scanner) into their day; "
        "or drop them into vault/inbox/phone while the receiver runs",
    )
    phone.add_argument("paths", nargs="+", type=Path)
    phone.add_argument("--no-transcribe", action="store_true", help="Keep voice memos without transcribing them")
    phone.set_defaults(handler=import_phone)

    argv = sys.argv[1:] if argv is None else argv
    if not argv or argv[0].startswith("-") and argv[0] not in ("-h", "--help"):
        argv = ["run", *argv]  # `python -m capture --receive` as before
    args = parser.parse_args(argv)
    args.handler(args)


if __name__ == "__main__":
    main()
