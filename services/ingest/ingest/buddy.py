"""The buddy: ask about what is in front of you, from anywhere, and get the answer there.

A question comes with what is on screen when it is asked (``Screen``: the page or window the eyes
were last placed on, its title and address, and its paragraphs around the one being read) and is
answered from that and from the vault (``retrieve``: what you read, watched, searched and said on
earlier days). With a language model (``buddy_llm``: ``anthropic`` or ``local``; off by default)
the answer is written by the model from those sources only, citing them; a citation of anything
it was not given is removed, and an answer that cites nothing it was given and is not about the
screen is shown as the model's, not as the vault's. Without one, the answer is the best evidence,
word for word (``mode: extractive``).

What leaves the PC with a cloud model: the question, the screen's title, address and at most
``SCREEN_CHARS`` of its text, and at most ``EVIDENCE`` records of at most ``RECORD_CHARS`` each.
Each send is logged (sizes and sources, not the text) in ``vault/capture/buddy-sends.jsonl``.
Private windows and excluded apps never reach the screen context: the screen reader and the
extension leave them out before anything here sees them.

Each question and answer is kept in ``capture/<date>/buddy.jsonl``, marked as the buddy's: the
answer is not what you read or wrote.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from .ask.retrieve import retrieve
from .integrations.models import LanguageModel, json_answer
from .store import LifeStore

SCREEN_CHARS = 4000
EVIDENCE = 8
RECORD_CHARS = 300
ANSWER_TOKENS = 400
SYSTEM = (
    "You are DayCube's buddy beside a person at their computer. Answer their question in at most four short "
    "sentences, from the screen text and their own records given, which are all you know about them. Cite what "
    "you used by its id in square brackets: [S] for the screen, [E1], [E2] for records. If neither answers it, "
    "say so in one sentence and answer from general knowledge only if the question is general, saying that you "
    'did. Reply with JSON only: {"answer": "...", "cites": ["S", "E1"]}.'
)


@dataclass
class Screen:
    """What is on screen when the question is asked."""

    title: str = ""
    url: str = ""  # a page's address, or app://<program>/<title> for a window read from the screen
    focus: str = ""  # the paragraph being read, or the one the eyes were last placed on
    around: list[str] = field(default_factory=list)  # the page's paragraphs in order, focus included

    def text(self, limit: int = SCREEN_CHARS) -> str:
        """The paragraphs nearest the focus first, then in page order, within ``limit``."""
        if not self.around:
            return self.focus[:limit]
        at = self.around.index(self.focus) if self.focus in self.around else 0
        order = sorted(range(len(self.around)), key=lambda i: abs(i - at))
        kept, used = set(), 0
        for i in order:
            size = len(self.around[i]) + 1
            if used + size > limit:
                break
            kept.add(i)
            used += size
        return "\n".join(self.around[i] for i in sorted(kept))

    def to_json(self) -> dict:
        return {"title": self.title[:200], "url": self.url[:500]}


def answer(
    question: str,
    screen: Screen,
    store: LifeStore,
    model: LanguageModel | None,
    *,
    now: datetime | None = None,
    log_send: Any = None,
) -> dict:
    """The buddy's answer: ``answer``, ``mode`` (``model`` or ``extractive``), ``cites`` (each
    ``{"id", "text", "day", "t"}``; ``S`` for the screen), ``screen`` and ``model``."""
    question = " ".join(question.split())[:500]
    evidence = retrieve(store, question, limit=EVIDENCE, now=now) if question else []
    records = {f"E{n}": record for n, record in enumerate(evidence, 1)}
    screen_text = screen.text()
    out = {"question": question, "screen": screen.to_json(), "model": None}
    if model is None or not question:
        return out | extractive(screen, evidence)
    user = _prompt(question, screen, screen_text, records)
    if log_send is not None:
        log_send({"model": model.name, "question_chars": len(question), "screen_chars": len(screen_text),
                  "screen": screen.to_json(), "records": [r.get("id") for r in records.values()],
                  "chars": len(SYSTEM) + len(user)})  # fmt: skip
    try:
        reply = json_answer(model.complete(SYSTEM, user, ANSWER_TOKENS))
        text = " ".join(str(reply.get("answer") or "").split())
    except (ValueError, RuntimeError, OSError) as error:
        return out | extractive(screen, evidence) | {"model_error": str(error)[:200]}
    if not text:
        return out | extractive(screen, evidence)
    given = {"S"} | set(records) if screen_text else set(records)
    cites = [c for c in dict.fromkeys(str(c) for c in reply.get("cites") or []) if c in given]
    text = _strip_unknown(text, given)
    return out | {
        "answer": text,
        "mode": "model",
        "model": model.name,
        "cites": [_cite(c, records, screen) for c in cites],
        "grounded": bool(cites),
    }


def extractive(screen: Screen, evidence: list[dict]) -> dict:
    """Without a model: the best records, word for word (or the line being read, when none)."""
    if evidence:
        best = evidence[:3]
        return {
            "answer": "\n".join(_clip(r.get("text") or "", RECORD_CHARS) for r in best),
            "mode": "extractive",
            "cites": [_record(r) for r in best],
            "grounded": True,
        }
    return {"answer": "Nothing in your vault matches that.", "mode": "extractive", "cites": [], "grounded": False}


def record(asked: datetime, reply: dict) -> dict:
    """The line kept in ``capture/<date>/buddy.jsonl``."""
    import uuid

    return {
        "t": asked.isoformat(),
        "id": uuid.uuid4().hex[:12],
        "type": "buddy.ask",
        "by": "buddy",  # the answer is the buddy's, not something read or written
        "question": reply.get("question"),
        "answer": reply.get("answer"),
        "mode": reply.get("mode"),
        "model": reply.get("model"),
        "grounded": reply.get("grounded"),
        "cites": [c.get("id") for c in reply.get("cites") or []],
        "screen": reply.get("screen"),
    }


def _prompt(question: str, screen: Screen, screen_text: str, records: dict[str, dict]) -> str:
    parts = [f"Question: {question}", ""]
    if screen_text:
        parts += [f"[S] On screen now: {screen.title} ({screen.url})", screen_text, ""]
    for key, item in records.items():
        when = " ".join(str(item.get(k) or "") for k in ("day", "t")).strip() or "a note"
        parts.append(f"[{key}] {item.get('type')}, {when}: {_clip(item.get('text') or '', RECORD_CHARS)}")
    return "\n".join(parts)


def _strip_unknown(text: str, given: set[str]) -> str:
    import re

    return re.sub(r"\[([SE]\d*)\]", lambda m: m[0] if m[1] in given else "", text).strip()


def _cite(key: str, records: dict[str, dict], screen: Screen) -> dict:
    if key == "S":
        return {"id": "S", "text": screen.title, "url": screen.url}
    return _record(records[key])


def _record(item: dict) -> dict:
    return {"id": item.get("id"), "text": _clip(item.get("text") or "", RECORD_CHARS), "day": item.get("day"),
            "t": item.get("t"), "type": item.get("type")}  # fmt: skip


def _clip(text: str, limit: int) -> str:
    text = " ".join(text.split())
    return text if len(text) <= limit else text[: limit - 1] + "…"


def dumps(value: dict) -> str:
    return json.dumps(value, ensure_ascii=False)
