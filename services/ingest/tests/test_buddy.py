"""The buddy (ingest/buddy.py, capture/buddy.py): an answer from what is on screen and the vault,
citing only what it was given; without a model, the vault's own words; asked through the receiver,
kept as the buddy's and nothing while paused; the box's conversation over its pipes."""

from __future__ import annotations

import io
import json
import uuid
from datetime import UTC, datetime

from capture.api import create_capture_app
from capture.buddy import BuddyBox, converse
from fastapi.testclient import TestClient
from ingest.ask.retrieve import retrieve
from ingest.buddy import Screen, answer, record
from ingest.config import Settings
from ingest.store import LifeStore
from ingest.vault import Vault

QUESTION = "what order did we decide for the demo"


class Model:
    name = "stand-in"

    def __init__(self, reply: str) -> None:
        self.reply, self.calls = reply, []

    def complete(self, system: str, user: str, max_tokens: int) -> str:
        self.calls.append(user)
        return self.reply


def test_the_screen_keeps_the_paragraphs_nearest_the_one_being_read() -> None:
    around = [f"paragraph {k} " + "x" * 90 for k in range(10)]
    screen = Screen("A page", "https://example.com", around[6], around)
    text = screen.text(limit=320)
    assert around[6] in text and around[5] in text and around[7] in text and around[0] not in text
    assert text.index(around[5]) < text.index(around[6]) < text.index(around[7])  # in page order


def test_without_a_model_the_answer_is_the_vaults_own_words(vault: Vault, store: LifeStore) -> None:
    reply = answer(QUESTION, Screen(), store, None)
    assert reply["mode"] == "extractive" and "demo order" in reply["answer"]
    assert reply["cites"] and reply["cites"][0]["day"] == "2026-10-20"
    assert answer("zzqx unfindable", Screen(), store, None)["grounded"] is False


def test_a_models_answer_cites_only_what_it_was_given_and_sends_are_logged(vault: Vault, store: LifeStore) -> None:
    model = Model(
        json.dumps({"answer": "Open the cube, ask, then enter the moment [E1] [E9].", "cites": ["E1", "E9", "S"]})
    )
    sends = []
    screen = Screen("Notes", "app://obsidian.exe/Notes", "Demo checklist", ["Demo checklist", "Other"])
    reply = answer(QUESTION, screen, store, model, log_send=sends.append)
    assert reply["mode"] == "model" and reply["grounded"]
    assert "[E9]" not in reply["answer"] and "[E1]" in reply["answer"]
    assert [c["id"] for c in reply["cites"]][1:] == ["S"] and reply["cites"][0]["day"] == "2026-10-20"
    assert "[S] On screen now: Notes" in model.calls[0] and "Demo checklist" in model.calls[0]
    assert sends and sends[0]["screen_chars"] == len(screen.text()) and "Demo checklist" not in json.dumps(sends)
    kept = record(datetime(2026, 11, 21, tzinfo=UTC), reply)
    assert kept["by"] == "buddy" and kept["cites"][1] == "S"

    broken = answer(QUESTION, Screen(), store, Model("no json here"))
    assert broken["mode"] == "extractive" and "model_error" in broken
    ungrounded = answer(
        QUESTION, Screen(), store, Model(json.dumps({"answer": "From general knowledge.", "cites": []}))
    )
    assert ungrounded["mode"] == "model" and not ungrounded["grounded"]


def test_asked_through_the_receiver_the_answer_is_kept_as_the_buddys(vault: Vault, auth: dict[str, str]) -> None:
    settings = Settings(vault_root=vault.root, _env_file=None)
    page = {"tab": 7, "window": 1, "url": "https://example.com/plan", "title": "The plan"}
    geometry = {"vx": 0.0, "vy": 100.0, "scale": 1.0, "inner_w": 1920.0, "inner_h": 980.0, "screen_w": 1920.0,
                "screen_h": 1080.0, "primary": True, "exact": True, "scroll_y": 0.0, "scroll_h": 4000.0}  # fmt: skip
    blocks = [{"id": "b1", "tag": "p", "text": "Ship the buddy first.", "rect": [100, 200, 800, 40]}]
    with TestClient(create_capture_app(settings, receive=True)) as client:
        events = [
            {"id": uuid.uuid4().hex, "t": datetime.now(UTC).isoformat(), "kind": "focus", "tab": 7, "window": 1},
            {"id": uuid.uuid4().hex, "t": datetime.now(UTC).isoformat(), "kind": "blocks", "doc": "doc-1",
             "geometry": geometry, "blocks": blocks, **page},
        ]  # fmt: skip
        posted = client.post("/events", json=events, headers=auth).json()
        assert posted["accepted"] == 2, posted
        receiver = client.app.state.receiver
        screen, _ = receiver.buddy_screen()
        assert screen.title == "The plan" and screen.around == ["Ship the buddy first."]
        reply = client.post("/buddy/ask", json={"question": QUESTION}, headers=auth).json()
        assert reply["mode"] == "extractive" and reply["screen"]["url"] == "https://example.com/plan"
        assert client.post("/buddy/ask", json={"question": ""}, headers=auth).status_code == 422
        kept = [json.loads(line) for p in sorted((vault.root / "capture").glob("*/buddy.jsonl")) for line in p.open()]
        assert len(kept) == 1 and kept[0]["by"] == "buddy" and kept[0]["question"] == QUESTION
        client.post("/pause", headers=auth)
        assert client.post("/buddy/ask", json={"question": QUESTION}, headers=auth).status_code == 409
        assert receiver.buddy_screen()[0].title == ""
    again = [json.loads(line) for p in sorted((vault.root / "capture").glob("*/buddy.jsonl")) for line in p.open()]
    assert len(again) == 1  # nothing kept while paused

    # What was asked is found again later, as a question to the buddy (not as something read).
    found = retrieve(LifeStore(vault), "what did I ask the buddy about the demo")
    assert found and found[0]["type"] == "buddy.ask" and QUESTION in found[0]["text"]
    assert all(r["type"] != "buddy.ask" for r in retrieve(LifeStore(vault), "what did I read about the demo order"))


class Process:
    """The box's pipes: questions on its stdout, answers written to its stdin."""

    def __init__(self, questions: list[str]) -> None:
        self.stdout = io.StringIO("".join(json.dumps({"question": q}) + "\n" for q in questions) + "not json\n")
        self.stdin = io.StringIO()

    def wait(self, timeout: float | None = None) -> int:
        return 0

    def kill(self) -> None:
        pass


def test_the_box_is_answered_question_by_question() -> None:
    process = Process(["first?", "  ", "second?"])
    asked = []
    count = converse(process, lambda q: asked.append(q) or {"answer": q.upper(), "cites": []})
    assert count == 2 and asked == ["first?", "second?"]
    assert [json.loads(line)["answer"] for line in process.stdin.getvalue().splitlines()] == ["FIRST?", "SECOND?"]

    class Receiver:
        def buddy_screen(self) -> tuple[Screen, tuple[float, float]]:
            return Screen("On screen"), (0.5, 0.25)

        def buddy_ask(self, question: str, screen: Screen) -> dict:
            return {"answer": f"{screen.title}: {question}", "cites": []}

    opened = []
    box = BuddyBox(Receiver(), opener=lambda at: opened.append(at) or Process(["why?"]))
    box.on_hotkey().join(5)
    assert opened == [(0.5, 0.25)] and box.asked == 1 and box.state()["opened"] == 1
