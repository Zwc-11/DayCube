"""A day's knowledge base as the viewer reads it: days with only computer capture, the day's
notes with links and backlinks, one note, and search as you type."""

import pytest
from conftest import CAPTURE_DAY, DAY, capture_session
from fastapi.testclient import TestClient
from ingest.api import create_app
from ingest.config import Settings
from ingest.store import LifeStore
from ingest.vault import Vault


def client_for(vault: Vault) -> TestClient:
    return TestClient(create_app(Settings(vault_root=vault.root, vector_search=False, _env_file=None)))


def test_days_with_only_computer_capture_are_listed(vault: Vault) -> None:
    capture_session(vault)
    with client_for(vault) as client:
        days = {d["date"]: d for d in client.get("/days").json()}
        assert list(days) == [CAPTURE_DAY, DAY]  # newest first
        assert days[CAPTURE_DAY]["capture"] is True and days[CAPTURE_DAY]["kinds"] == []
        assert days[CAPTURE_DAY]["stats"]["places"] == 0
        assert days[DAY]["capture"] is False and days[DAY]["kinds"]
        client.get(f"/day/{CAPTURE_DAY}/notes")  # indexes the day
        days = {d["date"]: d for d in client.get("/days").json()}
        assert days[CAPTURE_DAY]["records"] > 0


def test_a_day_opens_as_its_notes_with_links_backlinks_and_graph(vault: Vault) -> None:
    capture_session(vault)
    own = vault.root / "notes" / "Ideas" / "Plan.md"
    own.parent.mkdir(parents=True)
    own.write_text("Revisit [[Daily/2026-10-22]] and [[Courses/CS 136|the course]]; also [[Not yet]].\n")
    with client_for(vault) as client:
        day = client.get(f"/day/{CAPTURE_DAY}/notes").json()  # writes the notes on first read
        assert day["daily"] == "Daily/2026-10-22.md" and day["places"] is False
        listed = {n["path"]: (n["kind"], n["role"]) for n in day["notes"]}
        assert listed["Daily/2026-10-22.md"] == ("daily", "daily")
        assert listed["Sources/Hash table - Wikipedia.md"] == ("source", "linked")
        assert listed["Courses/CS 136.md"] == ("course", "linked")
        assert listed["Ideas/Plan.md"] == ("note", "backlink")
        later = vault.root / "notes" / "Later.md"
        later.write_text("Back to [[Daily/2026-10-22]].\n")  # written after the day was opened
        again = {n["path"] for n in client.get(f"/day/{CAPTURE_DAY}/notes").json()["notes"]}
        assert "Later.md" in again
        assert day["kinds"]["web.read"] == 1 and day["records"] == sum(day["kinds"].values())
        course = next(n for n in day["graph"]["nodes"] if n["kind"] == "course")
        assert course["note"] == "Courses/CS 136.md"

        note = client.get("/note", params={"path": "Courses/CS 136.md"}).json()
        assert note["kind"] == "course" and "## Due" in note["markdown"]
        assert {b["path"] for b in note["backlinks"]} >= {"Ideas/Plan.md", "Daily/2026-10-22.md"}
        plan = client.get("/note", params={"path": "Ideas/Plan.md"}).json()
        targets = {link["target"]: link["path"] for link in plan["links"]}
        assert targets == {
            "Daily/2026-10-22": "Daily/2026-10-22.md",
            "Courses/CS 136": "Courses/CS 136.md",
            "Not yet": None,
        }
        for bad in ("../.token", "/etc/passwd", ".obsidian/app.md", "Daily/../../.token", "Daily\\x.md", "notes.txt"):
            assert client.get("/note", params={"path": bad}).status_code == 400, bad
        assert client.get("/note", params={"path": "Missing.md"}).status_code == 404
        assert client.get("/day/2026-01-01/notes").status_code == 404


def test_new_capture_refreshes_the_days_notes_on_the_next_read(vault: Vault) -> None:
    import json

    capture_session(vault)
    with client_for(vault) as client:
        client.get(f"/day/{CAPTURE_DAY}/notes")
        with (vault.root / "capture" / CAPTURE_DAY / "browser.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps({"id": "s9-0000001", "t": f"{CAPTURE_DAY}T10:00:00-04:00", "kind": "search",
                                     "tab": 3, "window": 1, "url": "https://www.google.com/search?q=cuckoo+hashing",
                                     "title": "cuckoo hashing - Google Search", "engine": "google",
                                     "query": "cuckoo hashing"}) + "\n")  # fmt: skip
        client.get(f"/day/{CAPTURE_DAY}/notes")
        daily = client.get("/note", params={"path": "Daily/2026-10-22.md"}).json()["markdown"]
        assert "“cuckoo hashing”" in daily


def test_reading_a_daily_note_refreshes_it_without_building_a_day_view(
    vault: Vault, monkeypatch: pytest.MonkeyPatch
) -> None:
    capture_session(vault)
    with client_for(vault) as client:
        client.get("/notes/graph")
        vault.append_lines(vault.root / "capture" / CAPTURE_DAY / "browser.jsonl", [{"id": "new-search", "kind": "search",
                           "t": f"{CAPTURE_DAY}T12:00:00-04:00", "query": "cobalt", "engine": "test"}])  # fmt: skip

        def unused_graph(*args: object, **kwargs: object) -> None:
            raise AssertionError("reading one note must not build the day's graph")

        monkeypatch.setattr(LifeStore, "graph", unused_graph)
        response = client.get("/note", params={"path": f"Daily/{CAPTURE_DAY}.md", "date": CAPTURE_DAY})
        assert response.status_code == 200 and "cobalt" in response.json()["markdown"]
        assert client.get("/note", params={"path": f"Daily/{CAPTURE_DAY}.md", "date": DAY}).status_code == 400


def test_loading_an_existing_note_graph_does_not_reindex_live_capture(
    vault: Vault, monkeypatch: pytest.MonkeyPatch
) -> None:
    capture_session(vault)
    with client_for(vault) as client:
        response = client.get("/notes/graph")
        assert response.status_code == 200
        vault.append_lines(vault.root / "capture" / CAPTURE_DAY / "blocks.jsonl", [{"doc": "new", "blocks": []}])

        def unused_update(*args: object, **kwargs: object) -> None:
            raise AssertionError("an existing graph reads notes without reindexing capture")

        monkeypatch.setattr(LifeStore, "update", unused_update)
        assert client.get("/notes/graph", headers={"If-None-Match": response.headers["ETag"]}).status_code == 304


def test_search_as_you_type_points_each_result_at_its_note(vault: Vault) -> None:
    capture_session(vault)
    with client_for(vault) as client:
        client.get(f"/day/{CAPTURE_DAY}/notes")
        found = client.get("/search", params={"q": "open addressing", "date": CAPTURE_DAY}).json()
        best = found["evidence"][0]
        assert best["type"] == "web.read" and best["note"] == "Sources/CS 136 Assignment 3 - Hash tables.md"
        assert best["match"].startswith("Open addressing stores every key")
        assert found["took_ms"] >= 0 and found["sentences"]
        everywhere = client.get("/search", params={"q": "what did I search"}).json()  # no token needed
        assert everywhere["evidence"][0]["type"] == "web.search"
        assert everywhere["evidence"][0]["note"] == "Daily/2026-10-22.md"  # a search has no page note
        assert client.get("/search", params={"q": ""}).status_code == 422


def test_the_vault_graph_has_every_note_and_link_and_writes_days_not_yet_written(vault: Vault) -> None:
    capture_session(vault)
    own = vault.root / "notes" / "Ideas" / "Plan.md"
    own.parent.mkdir(parents=True)
    own.write_text("See [[Daily/2026-10-22]], [[2026-10-22]] again, [[Not yet]], [[not yet.md]] and [[Plan]].\n")
    with client_for(vault) as client:
        first = client.get("/notes/graph")  # no day opened yet: both days get their daily notes
        assert first.status_code == 200
        graph = first.json()
        paths = [n["path"] for n in graph["notes"]]
        assert paths == sorted(paths)
        kinds = {n["path"]: n["kind"] for n in graph["notes"]}
        assert kinds["Daily/2026-10-22.md"] == "daily" and kinds[f"Daily/{DAY}.md"] == "daily"
        assert kinds["Courses/CS 136.md"] == "course" and kinds["Sources/Hash table - Wikipedia.md"] == "source"
        assert kinds["Ideas/Plan.md"] == "note"
        assert graph["missing"] == ["Not yet"]  # one node however it is spelled
        edges = {(paths[a] if a < len(paths) else graph["missing"][a - len(paths)], paths[b] if b < len(paths)
                  else graph["missing"][b - len(paths)]): n for a, b, n in graph["edges"]}  # fmt: skip
        assert edges[("Ideas/Plan.md", "Daily/2026-10-22.md")] == 2  # a path and a bare name, one note
        assert edges[("Ideas/Plan.md", "Not yet")] == 2
        assert ("Ideas/Plan.md", "Ideas/Plan.md") not in edges  # a note linking to itself
        assert edges[("Daily/2026-10-22.md", "Sources/Hash table - Wikipedia.md")] >= 1
        assert edges[("Daily/2026-10-22.md", "Courses/CS 136.md")] >= 1
        assert all(a != b and n >= 1 for a, b, n in graph["edges"])

        etag = first.headers["ETag"]
        assert client.get("/notes/graph", headers={"If-None-Match": etag}).status_code == 304
        (vault.root / "notes" / "Later.md").write_text("Back to [[Ideas/Plan]].\n")
        changed = client.get("/notes/graph", headers={"If-None-Match": etag})
        assert changed.status_code == 200 and changed.headers["ETag"] != etag
        later = changed.json()
        at = [n["path"] for n in later["notes"]]
        assert [at[a] for a, b, _ in later["edges"] if b == at.index("Ideas/Plan.md")] == ["Later.md"]
