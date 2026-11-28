"""Alt+Shift+A: ask the buddy about what is in front of you; the answer appears where you are.

The receiver knows what is on screen (the page or window the eyes were last placed on, with its
paragraphs and the one being read: ``capture.attention``) and the vault knows the days before;
``ingest.buddy`` answers from both. This module is the hotkey and the box:

- The hotkey is registered as the doing-now box's is (``RegisterHotKey`` on its own thread, no
  keyboard hook). Only one box is open at a time.
- The box is an always-on-top Tk window in a process of its own (``python -m capture.buddy box``),
  opened near where the eyes last were. It speaks one JSON line each way on its pipes: it sends
  the question; the receiver answers with the answer and what it cites; the box shows it until
  Escape, a click elsewhere, or three minutes. Asking again in the same box asks again.
- What is on screen is taken when the hotkey is pressed, before the box covers anything.
- Paused recording answers nothing and keeps nothing.
"""

from __future__ import annotations

import contextlib
import json
import logging
import subprocess
import sys
from collections.abc import Callable
from typing import Any

from .doingnow import DoingBox

log = logging.getLogger("capture.buddy")

HOTKEY_ID = 0x0DC2
VK_A = 0x41
ASK_S = 120.0  # the box waits this long for a question
SHOW_S = 180.0  # and shows an answer this long
PROMPT = "Ask about what's in front of you"


def box_tk(read: Callable[[], str | None], write: Callable[[str], None], at: tuple[float, float] | None) -> None:
    """The box: a line to ask, then the answer under it, opened under where the eyes were (``at``:
    fractions of the screen). ``write`` sends a question as a JSON line; ``read`` waits for the
    answer's line (None: no answer)."""
    import tkinter as tk

    root = tk.Tk()
    root.title("DayCube buddy")
    root.attributes("-topmost", True)
    root.resizable(False, False)
    frame = tk.Frame(root, padx=14, pady=12)
    frame.pack()
    tk.Label(frame, text=PROMPT, anchor="w").pack(fill="x")
    entry = tk.Entry(frame, width=60)
    entry.pack(pady=(6, 0))
    shown = tk.Label(frame, text="", justify="left", anchor="w", wraplength=460)
    shown.pack(fill="x", pady=(8, 0))
    sources = tk.Label(frame, text="", justify="left", anchor="w", wraplength=460, fg="#666")
    sources.pack(fill="x")
    closing: list[str] = []

    def close(_event: object = None) -> None:
        if not closing:
            closing.append("closed")
            root.destroy()

    def ask(_event: object = None) -> None:
        question = entry.get().strip()
        if not question:
            return
        shown.configure(text="…")
        root.update_idletasks()
        write(json.dumps({"question": question}, ensure_ascii=False))
        line = read()
        reply = json.loads(line) if line else {}
        shown.configure(text=reply.get("answer") or "No answer.")
        cited = [c.get("text") or c.get("id") for c in reply.get("cites") or []][:3]
        label = "from your vault" if reply.get("mode") == "extractive" else f"by {reply.get('model') or 'the model'}"
        if reply.get("mode") == "model" and not reply.get("grounded"):
            label += ", not from your records"
        sources.configure(text=f"{label}" + (": " + " · ".join(str(c)[:80] for c in cited) if cited else ""))
        entry.select_range(0, "end")
        root.after(int(SHOW_S * 1000), close)

    entry.bind("<Return>", ask)
    root.bind("<Escape>", close)
    root.protocol("WM_DELETE_WINDOW", close)
    root.after(int(ASK_S * 1000), lambda: None if shown.cget("text") else close())
    root.update_idletasks()
    width, height = root.winfo_width(), root.winfo_height()
    if at is not None:
        px, py = at[0] * root.winfo_screenwidth(), at[1] * root.winfo_screenheight()
        x = min(max(int(px) - width // 2, 0), root.winfo_screenwidth() - width)
        y = min(max(int(py) + 40, 0), root.winfo_screenheight() - height - 40)
    else:
        x, y = (root.winfo_screenwidth() - width) // 2, root.winfo_screenheight() // 3 - height // 2
    root.geometry(f"+{x}+{y}")
    root.after(30, lambda: (root.lift(), root.focus_force(), entry.focus_set()))
    root.mainloop()


def converse(process: Any, answer: Callable[[str], dict], timeout_s: float = ASK_S) -> int:
    """Answer the box's questions until it closes; how many were answered. ``process`` has text
    pipes (the box's); ``answer`` gets a question and returns the reply to show."""
    answered = 0
    for line in process.stdout:
        try:
            question = str(json.loads(line).get("question") or "").strip()
        except (ValueError, AttributeError):
            continue
        if not question:
            continue
        try:
            reply = answer(question)
        except Exception as error:  # noqa: BLE001 - the box must get an answer whatever went wrong
            log.exception("the buddy could not answer")
            reply = {"answer": f"Could not answer: {type(error).__name__}", "mode": "error", "cites": []}
        try:
            process.stdin.write(json.dumps(reply, ensure_ascii=False) + "\n")
            process.stdin.flush()
        except OSError:
            break
        answered += 1
    return answered


def open_box(at: tuple[float, float] | None) -> Any:
    flags = 0x08000000 if sys.platform == "win32" else 0  # CREATE_NO_WINDOW
    command = [sys.executable, "-m", "capture.buddy", "box"] + ([f"{at[0]:.4f}", f"{at[1]:.4f}"] if at else [])
    return subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                            text=True, encoding="utf-8", creationflags=flags)  # fmt: skip


class BuddyBox(DoingBox):
    """Waits for Alt+Shift+A; takes what is on screen, opens the box, answers its questions."""

    hotkey_id, key, hotkey, title = HOTKEY_ID, VK_A, "Alt+Shift+A", "buddy box"

    def __init__(self, receiver: Any, opener: Callable[[tuple[float, float] | None], Any] = open_box) -> None:
        super().__init__(save=lambda _: None, ask=self._session)
        self.receiver, self.opener = receiver, opener
        self.asked = 0

    def _session(self) -> str | None:
        screen, at = self.receiver.buddy_screen()  # now, before the box covers it
        process = self.opener(at)
        try:
            self.asked += converse(process, lambda q: self.receiver.buddy_ask(q, screen))
        finally:
            for pipe in (process.stdin, process.stdout):
                with contextlib.suppress(OSError):
                    pipe.close()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
        return None

    def state(self) -> dict:
        return {"running": self.is_alive() and self.error is None, "error": self.error, "opened": self.opened,
                "asked": self.asked}  # fmt: skip


def start(receiver: Any) -> tuple[BuddyBox | None, str | None]:
    """The hotkey's thread, running, or None and why not."""
    if sys.platform != "win32":
        return None, "the hotkey needs Windows"
    box = BuddyBox(receiver)
    box.start()
    box.ready.wait(5)
    if box.error:
        return None, box.error
    receiver.buddy = box
    return box, None


def _box_main(args: list[str]) -> None:
    at = (float(args[0]), float(args[1])) if len(args) == 2 else None

    def read() -> str | None:
        line = sys.stdin.readline()
        return line or None

    def write(line: str) -> None:
        sys.stdout.write(line + "\n")
        sys.stdout.flush()

    box_tk(read, write, at)


if __name__ == "__main__":
    if sys.argv[1:2] == ["box"]:
        sys.stdin.reconfigure(encoding="utf-8")  # type: ignore[union-attr]
        sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[union-attr]
        _box_main(sys.argv[2:])
