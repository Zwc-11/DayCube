"""A concurrent rewrite must not crash retrieval or return deleted evidence."""

import json
import os
import sqlite3
from contextlib import closing

import pytest
from conftest import CAPTURE_DAY, DAY, WordEmbedder, capture_session
from fastapi.testclient import TestClient
from ingest.api import create_app
from ingest.ask.query import Query
from ingest.ask.retrieve import retrieve
from ingest.config import Settings
from ingest.store import EmbeddingModelChanged, LifeStore, vectors
from ingest.store.vectors import _rescore
from ingest.vault import Vault, atomic_bytes


def append_search(vault: Vault, name: str) -> None:
    vault.append_lines(
        vault.root / "capture" / CAPTURE_DAY / "browser.jsonl",
        [
            {
                "id": name,
                "kind": "search",
                "t": f"{CAPTURE_DAY}T10:00:00-04:00",
                "query": name,
                "engine": "google",
                "url": "https://google.com/search?q=" + name,
                "tab": 1,
                "window": 1,
            }
        ],
    )


@pytest.mark.parametrize("scoped", [False, True])
def test_search_succeeds_while_capture_appends_during_every_embedding(
    vault: Vault, monkeypatch: pytest.MonkeyPatch, scoped: bool
) -> None:
    capture_session(vault)
    append_search(vault, "Leetcode")
    embedder = WordEmbedder()
    embed = embedder.passages
    calls: list[int] = []

    def capture_while_embedding(texts: list[str]) -> list[bytes]:
        calls.append(len(texts))
        append_search(vault, f"arrival{len(calls)}")
        return embed(texts)

    monkeypatch.setattr(embedder, "passages", capture_while_embedding)
    app = create_app(Settings(vault_root=vault.root, _env_file=None), embedder=embedder)
    with TestClient(app) as client:
        params = {"q": "Leetcode"} | ({"date": CAPTURE_DAY} if scoped else {})
        response = client.get("/search", params=params)
        assert response.status_code == 200
        hit = next(e for e in response.json()["evidence"] if e["id"] == "capture:search:Leetcode")
        assert hit["iso_time"] == f"{CAPTURE_DAY}T10:00:00-04:00"
        assert hit["confidence"] == 1.0 and hit["fidelity"] == "known"
        assert len(calls) == (1 if scoped else 2)
        store = app.state.store
        with store.connect() as db:
            stamp = db.execute("SELECT stamp FROM days WHERE day = ?", (CAPTURE_DAY,)).fetchone()[0]
        assert json.loads(stamp) != json.loads(store._stamp(CAPTURE_DAY))
        assert store.fresh.get(CAPTURE_DAY) != store._key(CAPTURE_DAY)
        assert client.get("/search", params={"q": "arrival1", "date": CAPTURE_DAY}).status_code == 200
        assert store.keyword('"arrival1"', day=CAPTURE_DAY, k=10)


def test_capture_arriving_before_read_is_left_for_the_next_snapshot(
    vault: Vault, monkeypatch: pytest.MonkeyPatch
) -> None:
    import ingest.store.db as store_db

    capture_session(vault)
    store = LifeStore(vault)
    read = store_db.read_capture

    def append_before_read(*args: object, **kwargs: object) -> object:
        append_search(vault, "Cobalt")
        return read(*args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(store_db, "read_capture", append_before_read)
        store.update(CAPTURE_DAY)
    assert not store.keyword('"Cobalt"', day=CAPTURE_DAY, k=10)
    assert retrieve(store, "Cobalt", day=CAPTURE_DAY)[0]["id"] == "capture:search:Cobalt"


def test_older_capture_snapshot_cannot_overwrite_a_newer_writer(vault: Vault, monkeypatch: pytest.MonkeyPatch) -> None:
    capture_session(vault)
    reader = LifeStore(vault, WordEmbedder())
    writer = LifeStore(Vault(vault.root), WordEmbedder())
    embed = reader.embedder.passages

    def publish_newer_snapshot(texts: list[str]) -> list[bytes]:
        result = embed(texts)
        append_search(vault, "Cobalt")
        writer.update(CAPTURE_DAY)
        return result

    with monkeypatch.context() as patch:
        patch.setattr(reader.embedder, "passages", publish_newer_snapshot)
        reader.update(CAPTURE_DAY)
    assert reader.keyword('"Cobalt"', day=CAPTURE_DAY, k=10)


@pytest.mark.parametrize("change", ["replace", "truncate", "edit", "compact"])
def test_capture_rewrites_during_embedding_retry_with_the_new_sources(
    vault: Vault, monkeypatch: pytest.MonkeyPatch, change: str
) -> None:
    import zstandard

    capture_session(vault)
    append_search(vault, "Leetcode")
    store = LifeStore(vault, WordEmbedder())
    embed = store.embedder.passages
    path = vault.root / "capture" / CAPTURE_DAY / "browser.jsonl"
    rewritten = False

    def rewrite_once(texts: list[str]) -> list[bytes]:
        nonlocal rewritten
        result = embed(texts)
        if not rewritten:
            rewritten = True
            data = path.read_bytes()
            if change == "compact":
                path.with_suffix(".jsonl.zst").write_bytes(zstandard.ZstdCompressor().compress(data))
                path.unlink()
            elif change == "edit":
                stat = path.stat()
                with path.open("r+b") as stream:
                    stream.write(data.replace(b"Leetcode", b"Cobaltox"))
                os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000_000))
            else:
                data = b"".join(line for line in data.splitlines(keepends=True) if b'"Leetcode"' not in line)
                if change == "replace":
                    atomic_bytes(path, data)
                else:
                    with path.open("wb") as stream:
                        stream.write(data)
        return result

    with monkeypatch.context() as patch:
        patch.setattr(store.embedder, "passages", rewrite_once)
        store.update(CAPTURE_DAY)
    assert bool(store.keyword('"Leetcode"', day=CAPTURE_DAY, k=10)) == (change == "compact")
    if change == "edit":
        assert store.keyword('"Cobaltox"', day=CAPTURE_DAY, k=10)
    assert store.fresh.get(CAPTURE_DAY) == store._key(CAPTURE_DAY)


def test_new_plain_log_shadowing_a_compacted_snapshot_requires_a_retry(
    vault: Vault, monkeypatch: pytest.MonkeyPatch
) -> None:
    import ingest.store.db as store_db
    import zstandard

    capture_session(vault)
    path = vault.root / "capture" / CAPTURE_DAY / "browser.jsonl"
    data = path.read_bytes()
    path.with_suffix(".jsonl.zst").write_bytes(zstandard.ZstdCompressor().compress(data))
    path.unlink()
    store = LifeStore(vault)
    read = store_db.read_capture

    def create_plain_before_read(*args: object, **kwargs: object) -> object:
        if not path.exists():
            path.write_bytes(data)
            append_search(vault, "Cobalt")
        return read(*args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(store_db, "read_capture", create_plain_before_read)
        store.update(CAPTURE_DAY)
    assert store.keyword('"Cobalt"', day=CAPTURE_DAY, k=10)


def test_keyword_ids_deleted_before_rows_are_loaded(store: LifeStore, monkeypatch: pytest.MonkeyPatch) -> None:
    store.ensure([DAY])
    monkeypatch.setattr(store, "rows", lambda ids, **kwargs: {})
    assert retrieve(store, "hinge inference", day=DAY) == []


@pytest.mark.parametrize("boundary", ["keyword", "nearest", "listing"])
def test_retrieval_keeps_its_rows_when_another_writer_replaces_the_day(
    vector_store: LifeStore, monkeypatch: pytest.MonkeyPatch, boundary: str
) -> None:
    reader = vector_store
    query = Query(text="", since=0) if boundary == "listing" else None
    expected = retrieve(reader, "hinge inference", day=DAY, query=query)
    assert expected
    writer = LifeStore(Vault(reader.vault.root), WordEmbedder())
    original = getattr(reader, boundary)

    def replacing(*args: object, **kwargs: object) -> list:
        hits = original(*args, **kwargs)
        writer.update(DAY)
        return hits

    with monkeypatch.context() as patch:
        patch.setattr(reader, boundary, replacing)
        assert retrieve(reader, "hinge inference", day=DAY, query=query) == expected
    assert reader.rows([hit["unit_id"] for hit in expected]) == {}
    assert [hit["id"] for hit in retrieve(reader, "hinge inference", day=DAY, query=query)] == [
        hit["id"] for hit in expected
    ]


@pytest.mark.parametrize("model, dim", [("test/words-v2", 64), ("test/words-v2", 32), ("test/words-v1", 32)])
def test_a_running_store_rejects_an_external_embedding_model_change(
    vector_store: LifeStore, model: str, dim: int
) -> None:
    reader = vector_store
    reader.ensure([DAY])
    assert reader.nearest("citation panel", day=DAY, k=3)
    writer = LifeStore(Vault(reader.vault.root), WordEmbedder(model, dim=dim))
    writer.ensure([DAY])
    expected = writer.nearest("citation panel", day=DAY, k=3)
    assert expected
    for _ in range(2):
        with pytest.raises(EmbeddingModelChanged, match="Restart the API"):
            reader.nearest("citation panel", day=DAY, k=3)
    with pytest.raises(EmbeddingModelChanged):
        reader.update(DAY)
    assert writer.nearest("citation panel", day=DAY, k=3) == expected


def test_a_model_change_during_rescoring_finishes_the_existing_snapshot(
    vector_store: LifeStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    reader = vector_store
    reader.ensure([DAY])
    before = reader.nearest("citation panel", day=DAY, k=3)
    writer = LifeStore(Vault(reader.vault.root), WordEmbedder("test/words-v2", dim=32))
    rescore = vectors._rescore

    def change_model(db: sqlite3.Connection, query: bytes, candidates: list[int], k: int) -> list:
        writer.ensure([DAY])
        return rescore(db, query, candidates, k)

    monkeypatch.setattr(vectors, "_rescore", change_model)
    assert reader.nearest("citation panel", day=DAY, k=3) == before
    with pytest.raises(EmbeddingModelChanged):
        reader.nearest("citation panel", day=DAY, k=3)


def test_an_old_writer_cannot_publish_after_a_model_switch_during_embedding(
    vector_store: LifeStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    reader = vector_store
    reader.ensure([DAY])
    reader.vault.append_events(
        DAY, [dict(reader.vault.events(DAY)[0], id="ev_model_switch", label="Nebula receptor", text="Nebula receptor")]
    )
    writer = LifeStore(Vault(reader.vault.root), WordEmbedder("test/words-v2", dim=32))
    embed = reader.embedder.passages

    def switch_after_embedding(texts: list[str]) -> list[bytes]:
        result = embed(texts)
        writer.ensure([DAY])
        return result

    monkeypatch.setattr(reader.embedder, "passages", switch_after_embedding)
    with pytest.raises(EmbeddingModelChanged):
        reader.update(DAY)
    assert writer.nearest("Nebula receptor", day=DAY, k=1)
    with writer.connect() as db:
        assert {row[0] for row in db.execute("SELECT length(embedding) FROM vectors")} == {32}


@pytest.mark.parametrize("suffix", ["", "?stream=1"])
def test_model_mismatch_is_an_explicit_unavailable_response(vault: Vault, auth: dict[str, str], suffix: str) -> None:
    app = create_app(Settings(vault_root=vault.root, _env_file=None), embedder=WordEmbedder())
    with TestClient(app) as client:
        app.state.store.ensure([DAY])
        writer = LifeStore(Vault(vault.root), WordEmbedder("test/words-v2", dim=32))
        writer.ensure([DAY])
        response = client.post("/ask" + suffix, json={"date": DAY, "question": "citation panel"}, headers=auth)
        assert response.status_code == 503
        assert "database embedding model changed" in response.json()["detail"]


def test_rescore_handles_candidates_deleted_by_another_writer() -> None:
    with closing(sqlite3.connect(":memory:")) as db:
        db.execute("CREATE TABLE vectors (id INTEGER PRIMARY KEY, embedding BLOB)")
        assert _rescore(db, bytes([1, 2]), [7], 1) == []


def test_vector_generation_and_rescore_share_one_snapshot(
    vector_store: LifeStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    reader = vector_store
    reader.ensure([DAY])
    before = reader.nearest("citation panel", day=DAY, k=3)
    assert before
    writer = LifeStore(Vault(reader.vault.root), WordEmbedder())
    rescore = vectors._rescore

    def replace_before_rescore(db: sqlite3.Connection, query: bytes, candidates: list[int], k: int) -> list:
        writer.update(DAY)  # commits new unit ids while the reader holds the old sign-bit block
        return rescore(db, query, candidates, k)

    monkeypatch.setattr(vectors, "_rescore", replace_before_rescore)
    assert reader.nearest("citation panel", day=DAY, k=3) == before
    monkeypatch.setattr(vectors, "_rescore", rescore)
    after = reader.nearest("citation panel", day=DAY, k=3)
    assert after and {i for i, _ in before}.isdisjoint(i for i, _ in after)


def test_note_rewrite_drops_stale_chunks_even_with_a_coarse_clock(vault: Vault) -> None:
    store = LifeStore(vault)
    store.notes_root.mkdir()
    path = store.notes_root / "Recipe.md"
    path.write_text("Cobalt recipe.\n", encoding="utf-8")
    store.sync_notes()
    ids = store.note_keyword('"Cobalt"', k=10)
    assert ids
    old = path.stat()
    path.write_text("A navy recipe with different ingredients.\n", encoding="utf-8")
    os.utime(path, ns=(old.st_atime_ns, old.st_mtime_ns))
    assert store.note_rows(ids) == {}
    assert retrieve(store, "navy recipe")[0]["type"] == "note.text"


def test_note_changed_during_a_read_snapshot_is_not_returned(vault: Vault, monkeypatch: pytest.MonkeyPatch) -> None:
    store = LifeStore(vault)
    store.notes_root.mkdir()
    path = store.notes_root / "Recipe.md"
    path.write_text("Cobalt recipe.\n", encoding="utf-8")
    store.ensure()
    keyword = store.note_keyword

    def edit_after_keyword(*args: object, **kwargs: object) -> list[int]:
        ids = keyword(*args, **kwargs)
        assert ids
        path.write_text("A navy recipe with different ingredients.\n", encoding="utf-8")
        return ids

    with monkeypatch.context() as patch:
        patch.setattr(store, "note_keyword", edit_after_keyword)
        assert retrieve(store, "Cobalt") == []
    assert retrieve(store, "navy recipe")[0]["type"] == "note.text"
