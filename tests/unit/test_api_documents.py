"""
File: tests/unit/test_api_documents.py

Description:
    Unit tests for the Knowledge base routes (GET, POST and DELETE /documents and POST
    /ingest) and the Services methods behind them. The real Services class is used with the
    fake encoder, fake re-ranker and fake LLM patched in, so a whole add, rebuild, ask and
    delete cycle runs in a second without any model.

Flow:
    pytest -> client fixture (create_app + Services over temporary folders)
           -> POST /documents -> POST /ingest -> POST /ask cites the new file
           -> DELETE /documents/{name} -> POST /ingest -> the file is no longer cited
           -> admin token, busy lock, too many files, size cap, error mapping

Libraries used:
    threading - standard library; holds the library lock from another thread
    pytest - third party; fixtures and monkeypatch
    fastapi.testclient - third party; TestClient for the routes
    api.main - project; create_app
    api.services - project; Services
    tests.conftest - project; FakeEncoder, FakeReranker and FakeLLM

Created by: Srikar Gupta
Created date: 2026-12-08
Updated by: Srikar Gupta
Updated date: 2026-12-08

Change log:
    2026-12-08  Srikar Gupta  First version.
"""

from __future__ import annotations

import threading

import pytest
from fastapi.testclient import TestClient

from api.main import create_app
from api.services import Services
from tests.conftest import FakeEncoder, FakeLLM, FakeReranker

SAMPLE = "# Kova Fees\n\nEveryday Checking has a monthly fee of 8 dollars.\n"
TRAVEL = (
    "# Kova Travel Cover\n\n## Price\n\n"
    "The minimum premium for Kova Travel Cover is 19 dollars per traveller.\n"
)
QUESTION = "What is the minimum premium for Kova Travel Cover per traveller?"


@pytest.fixture
def app_parts(settings, monkeypatch):
    """
    Function name: app_parts
    Purpose: Fixture with a test client over the real Services, a sample folder holding one
        document, and the fake encoder, re-ranker and LLM patched in where the index build
        and the pipeline load them.
    Parameters:
        settings (Settings): Test settings fixture.
        monkeypatch (MonkeyPatch): pytest patching helper.
    Returns:
        tuple[TestClient, Services, Path]: the client, the services and the uploads folder.
    """
    import rag.llm
    import retrieval.embeddings
    import retrieval.rerank

    encoder = FakeEncoder()
    monkeypatch.setattr(retrieval.embeddings, "get_encoder", lambda s: encoder)
    monkeypatch.setattr(retrieval.rerank, "get_reranker", lambda s: FakeReranker())
    monkeypatch.setattr(
        rag.llm, "build_llm", lambda cfg: FakeLLM("The minimum premium is 19 dollars [1].")
    )
    samples = settings.paths.resolve(settings.paths.docs_dir)
    samples.mkdir(parents=True)
    (samples / "fees.md").write_text(SAMPLE, encoding="utf-8")
    svc = Services(settings)
    client = TestClient(create_app(settings=settings, services=svc))
    return client, svc, settings.paths.resolve(settings.paths.uploads_dir)


def upload(client, files, replace=False, headers=None):
    """
    Function name: upload
    Purpose: Post files to /documents as the web page does.
    Parameters:
        client (TestClient): test client
        files (list[tuple[str, bytes]]): (name, content) pairs
        replace (bool): the replace form field
        headers (dict | None): extra headers
    Returns:
        Response: the HTTP response
    """
    return client.post(
        "/documents",
        files=[("files", (name, data, "application/octet-stream")) for name, data in files],
        data={"replace": "true" if replace else "false"},
        headers=headers or {},
    )


def test_add_rebuild_ask_delete_cycle(app_parts):
    """
    Function name: test_add_rebuild_ask_delete_cycle
    Purpose: The main promise of the feature: after a document is uploaded and the index is
        rebuilt, a question about it is answered with a citation of that file; after it is
        deleted and the index is rebuilt, it is no longer cited and the list no longer shows
        it.
    Parameters:
        app_parts (tuple): Client fixture.
    Returns:
        None: The test passes or fails through assertions.
    """
    client, _, uploads = app_parts
    assert client.post("/ingest").status_code == 200
    before = client.post("/ask", json={"question": QUESTION, "rewrite": "never"}).json()
    assert all(c["source"] != "travel.md" for c in before["citations"])

    r = upload(client, [("travel.md", TRAVEL.encode())])
    assert r.status_code == 200
    first = r.json()["results"][0]
    assert (first["name"], first["ok"], first["chunks"]) == ("travel.md", True, 1)
    listing = client.get("/documents").json()
    assert {d["name"]: d["status"] for d in listing["documents"]}["travel.md"] == "new"
    assert listing["needs_rebuild"] is True

    built = client.post("/ingest").json()["manifest"]
    assert built["sources"] == ["fees.md", "travel.md"]
    after = client.post("/ask", json={"question": QUESTION, "rewrite": "never"}).json()
    assert after["found"] is True
    assert after["citations"][0]["source"] == "travel.md"
    assert after["passages"][0]["source"] == "travel.md"

    assert client.delete("/documents/travel.md").json()["deleted"] == "travel.md"
    listing = client.get("/documents").json()
    assert {d["name"]: d["status"] for d in listing["documents"]}["travel.md"] == "removed"
    client.post("/ingest")
    gone = client.post("/ask", json={"question": QUESTION, "rewrite": "never"}).json()
    assert all(c["source"] != "travel.md" for c in gone["citations"])
    assert all(p["source"] != "travel.md" for p in gone["passages"])
    names = [d["name"] for d in client.get("/documents").json()["documents"]]
    assert names == ["fees.md"]


def test_upload_reports_each_file_separately(app_parts):
    """
    Function name: test_upload_reports_each_file_separately
    Purpose: Check that one bad file does not stop the good ones, that a repeated name asks
        for replace and that replace=true replaces it.
    Parameters:
        app_parts (tuple): Client fixture.
    Returns:
        None: The test passes or fails through assertions.
    """
    client, _, uploads = app_parts
    r = upload(client, [("travel.md", TRAVEL.encode()), ("photo.png", b"x"), ("e.txt", b"")])
    got = [(x["name"], x["ok"], x["code"]) for x in r.json()["results"]]
    assert got == [
        ("travel.md", True, "saved"),
        ("photo.png", False, "type"),
        ("e.txt", False, "empty"),
    ]
    again = upload(client, [("travel.md", TRAVEL.encode())]).json()["results"][0]
    assert again["code"] == "exists" and "Replace" in again["message"]
    replaced = upload(client, [("travel.md", TRAVEL.encode())], replace=True).json()["results"]
    assert replaced[0]["ok"] and replaced[0]["replaced"]
    assert sorted(p.name for p in uploads.iterdir()) == ["travel.md"]


def test_upload_limits_and_validation(app_parts):
    """
    Function name: test_upload_limits_and_validation
    Purpose: Check the request-level limits: more files than max_files_per_upload is a 400,
        a request with no files is a 422, and a file over the size cap is refused without
        being saved.
    Parameters:
        app_parts (tuple): Client fixture.
    Returns:
        None: The test passes or fails through assertions.
    """
    client, svc, uploads = app_parts
    svc.settings.api.max_files_per_upload = 2
    svc.settings.api.max_document_mb = 1
    r = upload(client, [(f"f{i}.md", TRAVEL.encode()) for i in range(3)])
    assert r.status_code == 400 and "at most 2" in r.json()["detail"]
    assert client.post("/documents", data={"replace": "false"}).status_code == 422
    big = upload(client, [("big.txt", b"word " * (300 * 1024))]).json()["results"][0]
    assert big["code"] == "too_large"
    assert not uploads.exists() or list(uploads.iterdir()) == []


def test_delete_errors_map_to_http_status(app_parts):
    """
    Function name: test_delete_errors_map_to_http_status
    Purpose: Check that deleting a sample is 403, a missing file is 404 and an encoded path
        is refused without touching the sample folder.
    Parameters:
        app_parts (tuple): Client fixture.
    Returns:
        None: The test passes or fails through assertions.
    """
    client, svc, _ = app_parts
    assert client.delete("/documents/fees.md").status_code == 403
    assert client.delete("/documents/nothing.md").status_code == 404
    r = client.delete("/documents/..%5Cdocs%5Cfees.md")
    assert r.status_code in (400, 404)
    assert (svc.settings.paths.resolve(svc.settings.paths.docs_dir) / "fees.md").exists()


def test_rebuild_with_no_documents_is_409(app_parts):
    """
    Function name: test_rebuild_with_no_documents_is_409
    Purpose: Check that a rebuild with nothing to index answers 409 with the reason.
    Parameters:
        app_parts (tuple): Client fixture.
    Returns:
        None: The test passes or fails through assertions.
    """
    client, svc, _ = app_parts
    (svc.settings.paths.resolve(svc.settings.paths.docs_dir) / "fees.md").unlink()
    r = client.post("/ingest")
    assert r.status_code == 409 and "no .pdf/.md/.txt files" in r.json()["detail"]


def test_busy_library_refuses_second_change(app_parts, monkeypatch):
    """
    Function name: test_busy_library_refuses_second_change
    Purpose: While another change holds the library lock, a rebuild is refused at once with
        409 and an upload or delete gives up after the wait with 409; the list reports the
        rebuild as running, and everything works again once the lock is free.
    Parameters:
        app_parts (tuple): Client fixture.
        monkeypatch (MonkeyPatch): pytest patching helper.
    Returns:
        None: The test passes or fails through assertions.
    """
    import api.services

    client, svc, _ = app_parts
    monkeypatch.setattr(api.services, "LIBRARY_WAIT_S", 0.05)
    held, release = threading.Event(), threading.Event()

    def hold():
        """
        Function name: hold
        Purpose: Hold the library lock until released.
        Parameters:
            None
        Returns:
            None
        """
        with svc._library(0):
            held.set()
            release.wait(5)

    t = threading.Thread(target=hold)
    t.start()
    held.wait(5)
    try:
        assert client.post("/ingest").status_code == 409
        r = upload(client, [("travel.md", TRAVEL.encode())])
        assert r.status_code == 409 and "being rebuilt" in r.json()["detail"]
        assert client.delete("/documents/travel.md").status_code == 409
        assert client.get("/documents").json()["rebuild_running"] is True
        assert client.get("/health").json()["rebuild_running"] is True
    finally:
        release.set()
        t.join(5)
    assert client.post("/ingest").status_code == 200
    assert client.get("/documents").json()["rebuild_running"] is False


def test_admin_token_guards_changes_only(app_parts):
    """
    Function name: test_admin_token_guards_changes_only
    Purpose: With api.admin_token set, upload, delete and rebuild need the X-Admin-Token
        header (a wrong token is 401), while listing documents and asking questions do not.
    Parameters:
        app_parts (tuple): Client fixture.
    Returns:
        None: The test passes or fails through assertions.
    """
    from pydantic import SecretStr

    client, svc, _ = app_parts
    svc.settings.api.admin_token = SecretStr("s3cret")
    good = {"X-Admin-Token": "s3cret"}
    assert client.post("/ingest").status_code == 401
    assert client.post("/ingest", headers={"X-Admin-Token": "wrong"}).status_code == 401
    assert upload(client, [("travel.md", TRAVEL.encode())]).status_code == 401
    assert client.delete("/documents/travel.md").status_code == 401
    assert client.get("/documents").status_code == 200
    assert client.post("/ingest", headers=good).status_code == 200
    assert upload(client, [("travel.md", TRAVEL.encode())], headers=good).status_code == 200
    assert client.delete("/documents/travel.md", headers=good).status_code == 200
    svc.settings.api.admin_token = SecretStr("")  # an empty token means no token
    assert client.post("/ingest").status_code == 200


def test_failed_rebuild_keeps_answering_from_old_index(app_parts, monkeypatch):
    """
    Function name: test_failed_rebuild_keeps_answering_from_old_index
    Purpose: Check that when a rebuild fails, the loaded pipeline is kept and questions are
        still answered from the previous index.
    Parameters:
        app_parts (tuple): Client fixture.
        monkeypatch (MonkeyPatch): pytest patching helper.
    Returns:
        None: The test passes or fails through assertions.
    """
    import ingest.build

    client, svc, _ = app_parts
    client.post("/ingest")
    pipeline = svc.pipeline()

    def boom(*args, **kwargs):
        """
        Function name: boom
        Purpose: Fail like an encoder crash.
        Parameters:
            args (tuple): ignored
            kwargs (dict): ignored
        Returns:
            None: never returns
        """
        raise RuntimeError("encoder crashed")

    monkeypatch.setattr(ingest.build, "chunk_documents", boom)
    with pytest.raises(RuntimeError):
        svc.ingest()
    assert svc._pipeline is pipeline and not svc.rebuild_running
    ok = client.post("/ask", json={"question": "monthly fee Everyday Checking", "rewrite": "never"})
    assert ok.status_code == 200 and ok.json()["citations"][0]["source"] == "fees.md"


# ---------------------------------------------------------------- review fixes


def test_other_websites_cannot_change_documents(app_parts):
    """
    Function name: test_other_websites_cannot_change_documents
    Purpose: A page on another website (Origin of another host) cannot upload, delete or
        rebuild, even with no admin token set; the app's own page and clients that send no
        Origin (scripts) still can, and reading the list is not affected.
    Parameters:
        app_parts (tuple): Client fixture.
    Returns:
        None: The test passes or fails through assertions.
    """
    client, svc, uploads = app_parts
    evil = {"Origin": "https://evil.example"}
    own = {"Origin": "http://testserver"}
    assert client.post("/ingest", headers=evil).status_code == 403
    assert upload(client, [("travel.md", TRAVEL.encode())], headers=evil).status_code == 403
    assert client.delete("/documents/travel.md", headers=evil).status_code == 403
    assert not uploads.exists()
    assert client.get("/documents", headers=evil).status_code == 200
    assert upload(client, [("travel.md", TRAVEL.encode())], headers=own).status_code == 200
    assert client.post("/ingest", headers=own).status_code == 200
    svc.settings.api.cors_origins = ["https://partner.example"]
    partner = {"Origin": "https://partner.example"}
    assert client.post("/ingest", headers=partner).status_code == 200


def test_refused_upload_is_never_read(app_parts, monkeypatch):
    """
    Function name: test_refused_upload_is_never_read
    Purpose: With an admin token set, an upload without the token is refused before its body
        is parsed (no file part is stored), and an upload larger than the total limit is
        refused with 413 before it is read; a request with no size is refused with 411.
    Parameters:
        app_parts (tuple): Client fixture.
        monkeypatch (MonkeyPatch): pytest patching helper.
    Returns:
        None: The test passes or fails through assertions.
    """
    from pydantic import SecretStr
    from starlette.datastructures import UploadFile

    client, svc, _ = app_parts
    written = []
    real_write = UploadFile.write

    async def spy_write(self, data):
        """
        Function name: spy_write
        Purpose: Count the bytes the form parser stores for file parts.
        Parameters:
            data (bytes): a piece of an uploaded file
        Returns:
            None
        """
        written.append(len(data))
        await real_write(self, data)

    monkeypatch.setattr(UploadFile, "write", spy_write)
    svc.settings.api.admin_token = SecretStr("s3cret")
    r = upload(client, [("big.txt", b"x" * (2 * 1024 * 1024))])
    assert r.status_code == 401 and written == []

    svc.settings.api.max_files_per_upload = 1
    svc.settings.api.max_document_mb = 1
    token = {"X-Admin-Token": "s3cret"}
    r = upload(client, [("big.txt", b"x" * (3 * 1024 * 1024))], headers=token)
    assert r.status_code == 413 and written == []

    def body():
        """
        Function name: body
        Purpose: Stream a body without a Content-Length header.
        Parameters:
            None
        Returns:
            Iterator[bytes]: the body pieces
        """
        yield b"--b\r\n"

    r = client.post(
        "/documents",
        content=body(),
        headers={**token, "Content-Type": "multipart/form-data; boundary=b"},
    )
    assert r.status_code == 411


def test_websocket_loads_pipeline_off_the_event_loop(app_parts, monkeypatch):
    """
    Function name: test_websocket_loads_pipeline_off_the_event_loop
    Purpose: After a rebuild the next voice question loads the pipeline again; it must do so
        in a worker thread, not on the event loop that serves every other request.
    Parameters:
        app_parts (tuple): Client fixture.
        monkeypatch (MonkeyPatch): pytest patching helper.
    Returns:
        None: The test passes or fails through assertions.
    """
    import asyncio
    import json

    client, svc, _ = app_parts
    client.post("/ingest")
    real_pipeline = svc.pipeline
    on_loop = []

    def spy_pipeline():
        """
        Function name: spy_pipeline
        Purpose: Record whether an event loop runs in this thread, then build the pipeline.
        Parameters:
            None
        Returns:
            AnswerPipeline: the pipeline
        """
        try:
            asyncio.get_running_loop()
            on_loop.append(True)
        except RuntimeError:
            on_loop.append(False)
        return real_pipeline()

    monkeypatch.setattr(svc, "pipeline", spy_pipeline)
    with client.websocket_connect("/ws/voice") as ws:
        ws.send_text(json.dumps({"question": QUESTION}))
        while True:
            msg = ws.receive()
            if msg.get("text") and json.loads(msg["text"]).get("type") in ("result", "error"):
                break
    assert on_loop == [False]


# ---------------------------------------------------------------- other machines


def test_other_machines_need_an_admin_token(app_parts):
    """
    Function name: test_other_machines_need_an_admin_token
    Purpose: With no admin token set, upload, delete and rebuild are refused (403) for a
        client on another machine and for any request passed on by a proxy, and nothing is
        stored; reading the list still works. With a token set, another machine can change
        documents when it sends the token.
    Parameters:
        app_parts (tuple): Client fixture.
    Returns:
        None: The test passes or fails through assertions.
    """
    from pydantic import SecretStr

    client, svc, uploads = app_parts
    remote = TestClient(client.app, client=("192.168.1.20", 40000))
    for c, headers in ((remote, {}), (client, {"X-Forwarded-For": "203.0.113.9"})):
        r = upload(c, [("travel.md", TRAVEL.encode())], headers=headers)
        assert r.status_code == 403 and "VRA_API__ADMIN_TOKEN" in r.json()["detail"]
        assert c.post("/ingest", headers=headers).status_code == 403
        assert c.delete("/documents/travel.md", headers=headers).status_code == 403
    assert not uploads.exists()
    assert remote.get("/documents").status_code == 200

    svc.settings.api.admin_token = SecretStr("s3cret")
    assert upload(remote, [("travel.md", TRAVEL.encode())]).status_code == 401
    r = upload(remote, [("travel.md", TRAVEL.encode())], headers={"X-Admin-Token": "s3cret"})
    assert r.status_code == 200 and r.json()["results"][0]["ok"] is True


def test_this_computer_needs_no_token(app_parts):
    """
    Function name: test_this_computer_needs_no_token
    Purpose: A direct request from this computer (IPv4 or IPv6 loopback) can change
        documents when no admin token is set.
    Parameters:
        app_parts (tuple): Client fixture.
    Returns:
        None: The test passes or fails through assertions.
    """
    client, _, _ = app_parts
    for host in ("127.0.0.1", "::1"):
        local = TestClient(client.app, client=(host, 40000))
        assert local.post("/ingest").status_code == 200
