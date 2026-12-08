"""
File: tests/unit/test_documents.py

Description:
    Unit tests for the document library (ingest.documents), the loader changes that support
    it (ingest.loader), the index build with an uploads folder (ingest.build) and the vector
    store delete step (retrieval.vectorstore). No real model is loaded: the build uses the
    hashed bag-of-words FakeEncoder.

Flow:
    pytest -> safe_filename cases -> save_upload checks -> delete_upload checks
           -> list_documents statuses (new, indexed, changed, removed, skipped)
           -> build_index with uploads, duplicates, bad files, staging and publish restore
           -> loader skip list, BOM, password-protected PDF -> Pinecone stale-id delete

Libraries used:
    io - standard library; in-memory PDF bytes
    json - standard library; reads the manifest
    os - standard library; patches os.replace to simulate a failed publish
    unittest.mock - standard library; MagicMock for the Pinecone client
    pytest - third party; fixtures, parametrize and raises
    fpdf - third party; makes small test PDFs (fpdf2, a dev dependency)
    pypdf - third party; encrypts a test PDF
    ingest.build - project; build_index, _publish, source_files
    ingest.documents - project; the functions under test
    ingest.loader - project; load_documents, load_file, list_source_files
    retrieval.retriever - project; read_chunks and the manifest file name
    retrieval.vectorstore - project; FaissStore and PineconeStore

Created by: Srikar Gupta
Created date: 2026-12-08
Updated by: Srikar Gupta
Updated date: 2026-12-08

Change log:
    2026-12-08  Srikar Gupta  First version.
"""

from __future__ import annotations

import io
import json
import os
from unittest.mock import MagicMock

import pytest
from fpdf import FPDF
from pypdf import PdfReader, PdfWriter

import ingest.build as build_mod
from ingest.build import build_index, source_files
from ingest.documents import (
    DocumentError,
    delete_upload,
    list_documents,
    read_manifest,
    safe_filename,
    save_upload,
)
from ingest.loader import list_source_files, load_documents, load_file
from retrieval.retriever import MANIFEST_FILE, read_chunks
from retrieval.vectorstore import FaissStore, PineconeStore

SAMPLE = "# Fees\n\nEveryday Checking has a monthly fee of 8 dollars.\n"
TRAVEL = (
    "# Kova Travel Cover\n\nA single-trip plan.\n\n## Price\n\n"
    "The minimum premium is 19 dollars per traveller.\n"
)


def make_pdf(pages: list[str]) -> bytes:
    """
    Function name: make_pdf
    Purpose: Build a small PDF with one page per text; an empty text gives a blank page.
    Parameters:
        pages (list[str]): text of each page
    Returns:
        bytes: the PDF file
    """
    pdf = FPDF()
    pdf.set_font("Helvetica", size=12)
    for text in pages:
        pdf.add_page()
        if text:
            pdf.multi_cell(0, 8, text)
    return bytes(pdf.output())


def encrypt(data: bytes, user_password: str) -> bytes:
    """
    Function name: encrypt
    Purpose: Encrypt a PDF with RC4-128; an empty user password still opens without asking.
    Parameters:
        data (bytes): the PDF to encrypt
        user_password (str): password needed to open it
    Returns:
        bytes: the encrypted PDF
    """
    w = PdfWriter(clone_from=PdfReader(io.BytesIO(data)))
    w.encrypt(user_password=user_password, owner_password="owner", algorithm="RC4-128")
    out = io.BytesIO()
    w.write(out)
    return out.getvalue()


@pytest.fixture
def lib(settings):
    """
    Function name: lib
    Purpose: Fixture with a sample folder holding one Markdown file and an empty uploads
        folder, both from the test settings.
    Parameters:
        settings (Settings): Test settings fixture.
    Returns:
        tuple[Settings, Path, Path]: settings, sample folder and uploads folder.
    """
    samples = settings.paths.resolve(settings.paths.docs_dir)
    uploads = settings.paths.resolve(settings.paths.uploads_dir)
    samples.mkdir(parents=True)
    (samples / "faq.md").write_text(SAMPLE, encoding="utf-8")
    return settings, samples, uploads


def statuses(settings) -> dict[str, str]:
    """
    Function name: statuses
    Purpose: Map each listed document name to its status.
    Parameters:
        settings (Settings): settings with the folders to list
    Returns:
        dict[str, str]: name to status
    """
    return {d["name"]: d["status"] for d in list_documents(settings)["documents"]}


# ---------------------------------------------------------------- safe_filename


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("../../etc/notes.md", "notes.md"),
        ("C:\\Users\\me\\Policy.PDF", "Policy.pdf"),
        ("a b (1).txt", "a b (1).txt"),
        ("<script>.md", "_script_.md"),
        ("con.txt", "con_file.txt"),
        ("LPT1.md", "LPT1_file.md"),
        ("trailing dots...md", "trailing dots.md"),  # Windows drops trailing dots itself
        ("\u0928\u093f\u092f\u092e.pdf", "\u0928\u093f\u092f\u092e.pdf"),
        ("r\u00e9sum\u00e9.md", "r\u00e9sum\u00e9.md"),
        ("a\u202eb.md", "a_b.md"),
        ("tab\there.txt", "tab_here.txt"),
        ("notes.MARKDOWN", "notes.markdown"),
    ],
)
def test_safe_filename_cleans_names(raw, expected):
    """
    Function name: test_safe_filename_cleans_names
    Purpose: Check that folder parts, unsafe characters, control and direction characters
        and Windows device names are cleaned, letters of any script are kept and the
        extension is lower-cased.
    Parameters:
        raw (str): name sent by the browser
        expected (str): cleaned name
    Returns:
        None: The test passes or fails through assertions.
    """
    assert safe_filename(raw) == expected


@pytest.mark.parametrize("raw", [None, "", "   ", ".pdf", "...md", "noext", "x.exe", "a.pdf.exe"])
def test_safe_filename_refuses_bad_names(raw):
    """
    Function name: test_safe_filename_refuses_bad_names
    Purpose: Check that empty names, names with no stem or no extension and unsupported
        extensions are refused with status 400.
    Parameters:
        raw (str | None): name sent by the browser
    Returns:
        None: The test passes or fails through assertions.
    """
    with pytest.raises(DocumentError) as e:
        safe_filename(raw)
    assert e.value.status == 400


def test_safe_filename_shortens_long_names():
    """
    Function name: test_safe_filename_shortens_long_names
    Purpose: Check that a very long name is cut to 120 characters and keeps its extension.
    Parameters:
        None
    Returns:
        None: The test passes or fails through assertions.
    """
    name = safe_filename("x" * 400 + ".md")
    assert len(name) == 120 and name.endswith(".md")


# ---------------------------------------------------------------- save_upload


def test_save_markdown_upload(lib):
    """
    Function name: test_save_markdown_upload
    Purpose: Check that a valid Markdown upload is saved with its chunk count, that no
        temporary file is left and that it is listed as new (not yet indexed).
    Parameters:
        lib (tuple): Library fixture.
    Returns:
        None: The test passes or fails through assertions.
    """
    settings, _, uploads = lib
    r = save_upload(settings, "travel.md", TRAVEL.encode(), replace=False)
    assert r == {
        "name": "travel.md",
        "bytes": len(TRAVEL),
        "pages": None,
        "chunks": 2,
        "replaced": False,
    }
    assert [p.name for p in uploads.iterdir()] == ["travel.md"]
    assert statuses(settings)["travel.md"] == "new"


def test_save_pdf_upload_counts_pages(lib):
    """
    Function name: test_save_pdf_upload_counts_pages
    Purpose: Check that a PDF upload is parsed and reports its page count.
    Parameters:
        lib (tuple): Library fixture.
    Returns:
        None: The test passes or fails through assertions.
    """
    settings, _, uploads = lib
    data = make_pdf(["Bicycle theft is covered.", "The bicycle excess is 75 dollars."])
    r = save_upload(settings, "bike.pdf", data, replace=False)
    assert r["pages"] == 2 and r["chunks"] == 2
    assert (uploads / "bike.pdf").read_bytes() == data


def test_owner_only_encrypted_pdf_is_accepted(lib):
    """
    Function name: test_owner_only_encrypted_pdf_is_accepted
    Purpose: Check that a PDF encrypted with only an owner password (opens without one) is
        read like any other PDF.
    Parameters:
        lib (tuple): Library fixture.
    Returns:
        None: The test passes or fails through assertions.
    """
    settings, _, _ = lib
    data = encrypt(make_pdf(["Readable text on page one."]), user_password="")
    assert save_upload(settings, "open.pdf", data, replace=False)["chunks"] == 1


@pytest.mark.parametrize(
    ("name", "data", "status", "code", "message"),
    [
        ("empty.md", b"", 400, "empty", "empty"),
        ("blank.txt", b"   \n\t ", 400, "empty", "empty"),
        ("fake.pdf", b"hello, not a pdf", 422, "unreadable", "not a valid PDF"),
        ("binary.txt", b"MZ\x00\x00\x90", 422, "invalid", "binary"),
        ("latin.txt", "caf\u00e9 menu".encode("cp1252"), 422, "unreadable", "UTF-8"),
        ("headings.md", b"# Only\n\n## Headings\n", 422, "no_text", "No readable text"),
    ],
)
def test_bad_uploads_are_refused(lib, name, data, status, code, message):
    """
    Function name: test_bad_uploads_are_refused
    Purpose: Check that empty, fake, binary, non-UTF-8 and text-free files are refused with
        the right status, code and message, and that nothing is saved.
    Parameters:
        lib (tuple): Library fixture.
        name (str): uploaded file name
        data (bytes): uploaded content
        status (int): expected HTTP status
        code (str): expected error code
        message (str): text the message must contain
    Returns:
        None: The test passes or fails through assertions.
    """
    settings, _, uploads = lib
    with pytest.raises(DocumentError) as e:
        save_upload(settings, name, data, replace=False)
    assert (e.value.status, e.value.code) == (status, code)
    assert message in e.value.message
    assert not uploads.exists() or list(uploads.iterdir()) == []


def test_scanned_pdf_and_password_pdf_are_refused(lib):
    """
    Function name: test_scanned_pdf_and_password_pdf_are_refused
    Purpose: Check that a PDF with no text (like a scan) and a password-protected PDF are
        refused with clear messages and leave no file behind.
    Parameters:
        lib (tuple): Library fixture.
    Returns:
        None: The test passes or fails through assertions.
    """
    settings, _, uploads = lib
    with pytest.raises(DocumentError, match="Scanned PDFs"):
        save_upload(settings, "scan.pdf", make_pdf([""]), replace=False)
    locked = encrypt(make_pdf(["Secret text."]), user_password="secret")
    with pytest.raises(DocumentError, match="password protected"):
        save_upload(settings, "locked.pdf", locked, replace=False)
    assert list(uploads.iterdir()) == []


def test_damaged_pdf_is_refused(lib):
    """
    Function name: test_damaged_pdf_is_refused
    Purpose: Check that a PDF cut in half is refused as unreadable.
    Parameters:
        lib (tuple): Library fixture.
    Returns:
        None: The test passes or fails through assertions.
    """
    settings, _, _ = lib
    data = make_pdf(["Some text that is long enough to matter."])
    with pytest.raises(DocumentError) as e:
        save_upload(settings, "cut.pdf", data[: len(data) // 3], replace=False)
    assert e.value.status == 422


def test_too_large_upload_is_refused(lib):
    """
    Function name: test_too_large_upload_is_refused
    Purpose: Check that a file over max_document_mb is refused with 413.
    Parameters:
        lib (tuple): Library fixture.
    Returns:
        None: The test passes or fails through assertions.
    """
    settings, _, _ = lib
    small = settings.model_copy(
        update={"api": settings.api.model_copy(update={"max_document_mb": 1})}
    )
    with pytest.raises(DocumentError) as e:
        save_upload(small, "big.txt", b"a " * (600 * 1024), replace=False)
    assert (e.value.status, e.value.code) == (413, "too_large")


def test_sample_name_is_refused_case_insensitively(lib):
    """
    Function name: test_sample_name_is_refused_case_insensitively
    Purpose: Check that an upload cannot take the name of a sample document, whatever the
        letter case, because citations use the file name.
    Parameters:
        lib (tuple): Library fixture.
    Returns:
        None: The test passes or fails through assertions.
    """
    settings, _, _ = lib
    with pytest.raises(DocumentError) as e:
        save_upload(settings, "FAQ.md", TRAVEL.encode(), replace=True)
    assert (e.value.status, e.value.code) == (409, "sample_name")


def test_existing_upload_needs_replace_and_replace_works(lib):
    """
    Function name: test_existing_upload_needs_replace_and_replace_works
    Purpose: Check that uploading a name already uploaded is refused with "exists" unless
        replace is set, and that a replace with a different letter case leaves one file.
    Parameters:
        lib (tuple): Library fixture.
    Returns:
        None: The test passes or fails through assertions.
    """
    settings, _, uploads = lib
    save_upload(settings, "Travel.md", TRAVEL.encode(), replace=False)
    with pytest.raises(DocumentError) as e:
        save_upload(settings, "travel.md", TRAVEL.encode(), replace=False)
    assert (e.value.status, e.value.code) == (409, "exists")
    r = save_upload(settings, "travel.md", (TRAVEL + "\nMore text.\n").encode(), replace=True)
    assert r["replaced"] is True
    assert [p.name for p in uploads.iterdir()] == ["travel.md"]
    assert "More text." in (uploads / "travel.md").read_text(encoding="utf-8")


def test_failed_replace_keeps_the_old_file(lib):
    """
    Function name: test_failed_replace_keeps_the_old_file
    Purpose: Check that a replacement that fails its checks leaves the uploaded file as it
        was.
    Parameters:
        lib (tuple): Library fixture.
    Returns:
        None: The test passes or fails through assertions.
    """
    settings, _, uploads = lib
    save_upload(settings, "travel.md", TRAVEL.encode(), replace=False)
    with pytest.raises(DocumentError):
        save_upload(settings, "travel.md", b"# Only a heading\n", replace=True)
    assert (uploads / "travel.md").read_text(encoding="utf-8") == TRAVEL


def test_upload_limit(lib):
    """
    Function name: test_upload_limit
    Purpose: Check that new uploads stop at max_uploaded_documents, while replacing an
        existing file is still allowed.
    Parameters:
        lib (tuple): Library fixture.
    Returns:
        None: The test passes or fails through assertions.
    """
    settings, _, _ = lib
    one = settings.model_copy(
        update={"api": settings.api.model_copy(update={"max_uploaded_documents": 1})}
    )
    save_upload(one, "a.md", TRAVEL.encode(), replace=False)
    with pytest.raises(DocumentError) as e:
        save_upload(one, "b.md", TRAVEL.encode(), replace=False)
    assert e.value.code == "limit"
    assert save_upload(one, "a.md", TRAVEL.encode(), replace=True)["replaced"]


def test_utf8_bom_text_is_accepted_without_the_mark(lib):
    """
    Function name: test_utf8_bom_text_is_accepted_without_the_mark
    Purpose: Check that a text file saved with a UTF-8 byte order mark (Windows Notepad) is
        accepted and the mark does not reach the chunk text.
    Parameters:
        lib (tuple): Library fixture.
    Returns:
        None: The test passes or fails through assertions.
    """
    settings, _, uploads = lib
    save_upload(settings, "bom.md", b"\xef\xbb\xbf" + TRAVEL.encode(), replace=False)
    docs = load_file(uploads / "bom.md")
    assert not docs[0].text.startswith("\ufeff")


# ---------------------------------------------------------------- delete_upload


def test_delete_upload(lib):
    """
    Function name: test_delete_upload
    Purpose: Check that an uploaded file is deleted and that the second delete gives 404.
    Parameters:
        lib (tuple): Library fixture.
    Returns:
        None: The test passes or fails through assertions.
    """
    settings, _, uploads = lib
    save_upload(settings, "travel.md", TRAVEL.encode(), replace=False)
    delete_upload(settings, "travel.md")
    assert not (uploads / "travel.md").exists()
    with pytest.raises(DocumentError) as e:
        delete_upload(settings, "travel.md")
    assert e.value.status == 404


@pytest.mark.parametrize(
    ("name", "status"),
    [("faq.md", 403), ("../docs/faq.md", 400), ("..", 400), ("a\\b.md", 400), ("", 400)],
)
def test_delete_refuses_samples_and_paths(lib, name, status):
    """
    Function name: test_delete_refuses_samples_and_paths
    Purpose: Check that sample documents cannot be deleted and that names with folder parts
        are refused, so no file outside the uploads folder can be removed.
    Parameters:
        lib (tuple): Library fixture.
        name (str): name sent to delete
        status (int): expected HTTP status
    Returns:
        None: The test passes or fails through assertions.
    """
    settings, samples, _ = lib
    with pytest.raises(DocumentError) as e:
        delete_upload(settings, name)
    assert e.value.status == status
    assert (samples / "faq.md").exists()


def test_delete_ignores_files_in_sub_folders(lib):
    """
    Function name: test_delete_ignores_files_in_sub_folders
    Purpose: Check that a file copied into a sub-folder of uploads is indexed and listed but
        not deletable from the page.
    Parameters:
        lib (tuple): Library fixture.
    Returns:
        None: The test passes or fails through assertions.
    """
    settings, _, uploads = lib
    (uploads / "team").mkdir(parents=True)
    (uploads / "team" / "deep.md").write_text(TRAVEL, encoding="utf-8")
    row = next(d for d in list_documents(settings)["documents"] if d["name"] == "deep.md")
    assert row["deletable"] is False
    with pytest.raises(DocumentError) as e:
        delete_upload(settings, "deep.md")
    assert e.value.status == 404


# ---------------------------------------------------------------- list_documents


def test_list_statuses_through_the_life_of_a_document(lib, encoder):
    """
    Function name: test_list_statuses_through_the_life_of_a_document
    Purpose: Follow one upload: new before the build, indexed after it with its chunk count,
        changed when the file is edited, removed after delete, and gone after a rebuild.
    Parameters:
        lib (tuple): Library fixture.
        encoder (FakeEncoder): Fake encoder fixture.
    Returns:
        None: The test passes or fails through assertions.
    """
    settings, _, uploads = lib
    listing = list_documents(settings)
    assert listing["index"] is None and listing["needs_rebuild"] is True
    save_upload(settings, "travel.md", TRAVEL.encode(), replace=False)
    assert statuses(settings) == {"faq.md": "new", "travel.md": "new"}

    build_index(settings, encoder)
    listing = list_documents(settings)
    assert statuses(settings) == {"faq.md": "indexed", "travel.md": "indexed"}
    assert listing["needs_rebuild"] is False
    assert listing["index"]["files"] == 2
    travel = next(d for d in listing["documents"] if d["name"] == "travel.md")
    assert travel["chunks"] == 2 and travel["kind"] == "uploaded" and travel["deletable"]
    assert travel["type"] == "Markdown"

    (uploads / "travel.md").write_text(TRAVEL + "\nNew line.\n", encoding="utf-8")
    assert statuses(settings)["travel.md"] == "changed"

    delete_upload(settings, "travel.md")
    listing = list_documents(settings)
    assert statuses(settings)["travel.md"] == "removed" and listing["needs_rebuild"]

    build_index(settings, encoder)
    assert statuses(settings) == {"faq.md": "indexed"}


def test_list_reads_an_index_built_before_per_file_details(lib, encoder):
    """
    Function name: test_list_reads_an_index_built_before_per_file_details
    Purpose: Check that an older manifest without "files" still lists indexed sources as
        indexed and other files as new.
    Parameters:
        lib (tuple): Library fixture.
        encoder (FakeEncoder): Fake encoder fixture.
    Returns:
        None: The test passes or fails through assertions.
    """
    settings, _, _ = lib
    build_index(settings, encoder)
    path = settings.paths.resolve(settings.paths.index_dir) / MANIFEST_FILE
    old = json.loads(path.read_text(encoding="utf-8"))
    for key in ("files", "skipped", "built_at"):
        old.pop(key)
    path.write_text(json.dumps(old), encoding="utf-8")
    save_upload(settings, "travel.md", TRAVEL.encode(), replace=False)
    assert statuses(settings) == {"faq.md": "indexed", "travel.md": "new"}
    assert list_documents(settings)["index"]["files"] == 1


def test_damaged_manifest_counts_as_no_index(lib):
    """
    Function name: test_damaged_manifest_counts_as_no_index
    Purpose: Check that an unreadable manifest is treated as no index instead of failing.
    Parameters:
        lib (tuple): Library fixture.
    Returns:
        None: The test passes or fails through assertions.
    """
    settings, _, _ = lib
    index_dir = settings.paths.resolve(settings.paths.index_dir)
    index_dir.mkdir(parents=True)
    (index_dir / MANIFEST_FILE).write_text("{not json", encoding="utf-8")
    assert read_manifest(settings) is None
    assert statuses(settings) == {"faq.md": "new"}


def test_duplicate_and_unreadable_files_are_skipped_and_listed(lib, encoder):
    """
    Function name: test_duplicate_and_unreadable_files_are_skipped_and_listed
    Purpose: Check that a file copied into uploads with a sample's name, and a damaged file
        copied in by hand, are skipped by the build with reasons, listed as skipped, and do
        not stop the other documents from being indexed.
    Parameters:
        lib (tuple): Library fixture.
        encoder (FakeEncoder): Fake encoder fixture.
    Returns:
        None: The test passes or fails through assertions.
    """
    settings, _, uploads = lib
    uploads.mkdir(parents=True)
    (uploads / "FAQ.md").write_text(TRAVEL, encoding="utf-8")
    (uploads / "broken.pdf").write_bytes(b"%PDF-1.4 truncated")
    (uploads / "latin.txt").write_bytes("caf\u00e9".encode("cp1252"))
    m = build_index(settings, encoder)
    reasons = {s["source"]: s["reason"] for s in m["skipped"]}
    assert set(reasons) == {"FAQ.md", "broken.pdf", "latin.txt"}
    assert "already named faq.md" in reasons["FAQ.md"]
    assert "UTF-8" in reasons["latin.txt"]
    assert m["sources"] == ["faq.md"]
    got = statuses(settings)
    assert got["faq.md"] == "indexed"
    assert got["broken.pdf"] == got["latin.txt"] == "skipped"
    dup = [d for d in list_documents(settings)["documents"] if d["name"] == "FAQ.md"]
    assert dup and dup[0]["status"] == "skipped" and "already named" in dup[0]["note"]


# ---------------------------------------------------------------- build and publish


def test_build_indexes_uploads_with_samples(lib, encoder):
    """
    Function name: test_build_indexes_uploads_with_samples
    Purpose: Check that uploaded files are indexed next to the samples, with per-file kind,
        hash and chunk counts, and that no staging or backup folder is left behind.
    Parameters:
        lib (tuple): Library fixture.
        encoder (FakeEncoder): Fake encoder fixture.
    Returns:
        None: The test passes or fails through assertions.
    """
    settings, _, uploads = lib
    uploads.mkdir(parents=True)
    (uploads / "travel.md").write_text(TRAVEL, encoding="utf-8")
    m = build_index(settings, encoder)
    assert m["sources"] == ["faq.md", "travel.md"]
    assert m["files"]["travel.md"]["kind"] == "uploaded"
    assert len(m["files"]["travel.md"]["sha256"]) == 64
    index_dir = settings.paths.resolve(settings.paths.index_dir)
    assert {c.source for c in read_chunks(index_dir)} == {"faq.md", "travel.md"}
    leftovers = [p.name for p in index_dir.parent.iterdir() if p.name.startswith(".")]
    assert leftovers == []


def test_source_files_order_and_hidden_files(lib):
    """
    Function name: test_source_files_order_and_hidden_files
    Purpose: Check that samples come before uploads, and that hidden files (such as an
        upload's temporary file) and unsupported files are ignored.
    Parameters:
        lib (tuple): Library fixture.
    Returns:
        None: The test passes or fails through assertions.
    """
    settings, _, uploads = lib
    uploads.mkdir(parents=True)
    (uploads / "a.md").write_text(TRAVEL, encoding="utf-8")
    (uploads / ".upload-123.md").write_text(TRAVEL, encoding="utf-8")
    (uploads / "image.png").write_bytes(b"png")
    (uploads / ".hidden").mkdir()
    (uploads / ".hidden" / "b.md").write_text(TRAVEL, encoding="utf-8")
    files, skipped = source_files(settings)
    assert [(p.name, kind) for p, kind in files] == [("faq.md", "sample"), ("a.md", "uploaded")]
    assert skipped == []
    assert list_source_files(uploads / "missing") == []


def test_failed_build_keeps_the_old_index(lib, encoder):
    """
    Function name: test_failed_build_keeps_the_old_index
    Purpose: Check that when every document is gone the build raises and the previous index
        files are left exactly as they were.
    Parameters:
        lib (tuple): Library fixture.
        encoder (FakeEncoder): Fake encoder fixture.
    Returns:
        None: The test passes or fails through assertions.
    """
    settings, samples, _ = lib
    build_index(settings, encoder)
    index_dir = settings.paths.resolve(settings.paths.index_dir)
    before = {p.name: p.read_bytes() for p in index_dir.iterdir()}
    (samples / "faq.md").unlink()
    with pytest.raises(FileNotFoundError, match="no .pdf/.md/.txt files"):
        build_index(settings, encoder)
    assert {p.name: p.read_bytes() for p in index_dir.iterdir()} == before


def test_build_with_only_heading_documents_raises(lib, encoder):
    """
    Function name: test_build_with_only_heading_documents_raises
    Purpose: Check that documents with headings but no body text raise a clear error
        instead of writing an empty index.
    Parameters:
        lib (tuple): Library fixture.
        encoder (FakeEncoder): Fake encoder fixture.
    Returns:
        None: The test passes or fails through assertions.
    """
    settings, samples, _ = lib
    (samples / "faq.md").write_text("# Only\n\n## Headings\n", encoding="utf-8")
    with pytest.raises(FileNotFoundError, match="no text to index"):
        build_index(settings, encoder)


def test_publish_restores_old_files_when_a_move_fails(lib, encoder, monkeypatch):
    """
    Function name: test_publish_restores_old_files_when_a_move_fails
    Purpose: Simulate a file move failing half way (for example a file locked by another
        program on Windows) and check that the old index files are restored, so the index is
        never a mix of old and new files, and that the error is raised.
    Parameters:
        lib (tuple): Library fixture.
        encoder (FakeEncoder): Fake encoder fixture.
        monkeypatch (MonkeyPatch): pytest patching helper.
    Returns:
        None: The test passes or fails through assertions.
    """
    settings, _, uploads = lib
    build_index(settings, encoder)
    index_dir = settings.paths.resolve(settings.paths.index_dir)
    before = {p.name: p.read_bytes() for p in index_dir.iterdir()}
    uploads.mkdir(parents=True)
    (uploads / "travel.md").write_text(TRAVEL, encoding="utf-8")
    real_replace = os.replace
    calls = []

    def flaky_replace(src, dst):
        """
        Function name: flaky_replace
        Purpose: Move the first file normally, then fail like a locked file.
        Parameters:
            src (Path): source path
            dst (Path): target path
        Returns:
            None
        """
        calls.append(dst)
        if len(calls) == 2:
            raise PermissionError("file is in use")
        real_replace(src, dst)

    monkeypatch.setattr(build_mod.os, "replace", flaky_replace)
    with pytest.raises(PermissionError):
        build_index(settings, encoder)
    monkeypatch.setattr(build_mod.os, "replace", real_replace)
    assert {p.name: p.read_bytes() for p in index_dir.iterdir()} == before
    assert [p.name for p in index_dir.parent.iterdir() if p.name.startswith(".")] == []


def test_publish_lock_is_held_while_files_move(lib, encoder):
    """
    Function name: test_publish_lock_is_held_while_files_move
    Purpose: Check that build_index enters the given lock once, only after the new index is
        complete.
    Parameters:
        lib (tuple): Library fixture.
        encoder (FakeEncoder): Fake encoder fixture.
    Returns:
        None: The test passes or fails through assertions.
    """
    settings, _, _ = lib
    seen = []

    class Lock:
        """
        Class name: Lock
        Purpose: Records whether the staging folder is complete when the lock is entered.
        """

        def __enter__(self):
            """
            Function name: Lock.__enter__
            Purpose: Record the staging folder contents.
            Parameters:
                None
            Returns:
                None
            """
            staging = settings.paths.resolve(settings.paths.index_dir).parent / ".index-staging"
            seen.append(sorted(p.name for p in staging.iterdir()))

        def __exit__(self, *exc):
            """
            Function name: Lock.__exit__
            Purpose: Do nothing.
            Parameters:
                exc (tuple): exception details
            Returns:
                bool: False, so errors are raised
            """
            return False

    build_index(settings, encoder, lock=Lock())
    assert seen == [
        sorted(["chunks.jsonl", "manifest.json", FaissStore.INDEX_FILE, FaissStore.IDS_FILE])
    ]


# ---------------------------------------------------------------- loader and vector store


def test_load_documents_skip_list_and_raise(tmp_path):
    """
    Function name: test_load_documents_skip_list_and_raise
    Purpose: Check that load_documents skips an unreadable file into the given list, and
        raises when no list is given (the old behaviour).
    Parameters:
        tmp_path (Path): pytest temporary folder.
    Returns:
        None: The test passes or fails through assertions.
    """
    (tmp_path / "good.md").write_text(TRAVEL, encoding="utf-8")
    (tmp_path / "bad.txt").write_bytes(b"\xff\xfe\xfa")
    skipped: list[dict] = []
    docs = load_documents(tmp_path, skipped)
    assert [d.metadata["source"] for d in docs] == ["good.md"]
    assert skipped[0]["source"] == "bad.txt" and "UTF-8" in skipped[0]["reason"]
    with pytest.raises(ValueError):
        load_documents(tmp_path)


def test_pinecone_delete_batches_and_build_deletes_stale_ids(lib, encoder, monkeypatch):
    """
    Function name: test_pinecone_delete_batches_and_build_deletes_stale_ids
    Purpose: Check that PineconeStore.delete sends ids in batches of DELETE_BATCH, and that a
        rebuild after a document is removed asks the store to delete exactly the chunk ids
        that no longer exist.
    Parameters:
        lib (tuple): Library fixture.
        encoder (FakeEncoder): Fake encoder fixture.
        monkeypatch (MonkeyPatch): pytest patching helper.
    Returns:
        None: The test passes or fails through assertions.
    """
    client = MagicMock()
    store = PineconeStore(dim=4, index_name="idx", namespace="ns", client=client)
    store.delete([f"id{i}" for i in range(PineconeStore.DELETE_BATCH + 5)])
    sizes = [len(c.kwargs["ids"]) for c in client.Index.return_value.delete.call_args_list]
    assert sizes == [PineconeStore.DELETE_BATCH, 5]
    FaissStore(4).delete(["anything"])  # a no-op that must not fail

    settings, _, uploads = lib
    uploads.mkdir(parents=True)
    (uploads / "travel.md").write_text(TRAVEL, encoding="utf-8")
    build_index(settings, encoder)
    deleted: list[list[str]] = []

    class SpyStore(FaissStore):
        """
        Class name: SpyStore
        Purpose: A FAISS store that records the ids it is asked to delete.
        """

        def delete(self, ids):
            """
            Function name: SpyStore.delete
            Purpose: Record the ids.
            Parameters:
                ids (list[str]): ids to delete
            Returns:
                None
            """
            deleted.append(list(ids))

    import retrieval.vectorstore as vs

    monkeypatch.setattr(vs, "build_vector_store", lambda s, dim, client=None: SpyStore(dim))
    (uploads / "travel.md").unlink()
    build_index(settings, encoder)
    assert deleted == [["travel.md:0:0", "travel.md:0:1"]]


# ---------------------------------------------------------------- review fixes


def test_restore_failure_keeps_the_backup(lib, encoder, monkeypatch):
    """
    Function name: test_restore_failure_keeps_the_backup
    Purpose: When a publish move fails and putting the old files back also fails, the backup
        folder must be kept with the old files so the index can still be recovered.
    Parameters:
        lib (tuple): Library fixture.
        encoder (FakeEncoder): Fake encoder fixture.
        monkeypatch (MonkeyPatch): pytest patching helper.
    Returns:
        None: The test passes or fails through assertions.
    """
    settings, _, uploads = lib
    build_index(settings, encoder)
    index_dir = settings.paths.resolve(settings.paths.index_dir)
    before = {p.name: p.read_bytes() for p in index_dir.iterdir()}
    uploads.mkdir(parents=True)
    (uploads / "travel.md").write_text(TRAVEL, encoding="utf-8")
    real_replace, real_copy = os.replace, build_mod.shutil.copy2
    calls = []

    def flaky_replace(src, dst):
        """
        Function name: flaky_replace
        Purpose: Move the first file, then fail like a locked file.
        Parameters:
            src (Path): source path
            dst (Path): target path
        Returns:
            None
        """
        calls.append(dst)
        if len(calls) >= 2:
            raise PermissionError("file is in use")
        real_replace(src, dst)

    def no_restore(src, dst, *a, **k):
        """
        Function name: no_restore
        Purpose: Allow the backup copy, but fail every copy back from the backup.
        Parameters:
            src (Path): source path
            dst (Path): target path
            a (tuple): ignored
            k (dict): ignored
        Returns:
            Path: the target path
        """
        if ".index-backup" in str(src):
            raise PermissionError("still locked")
        return real_copy(src, dst, *a, **k)

    monkeypatch.setattr(build_mod.os, "replace", flaky_replace)
    monkeypatch.setattr(build_mod.shutil, "copy2", no_restore)
    with pytest.raises(PermissionError):
        build_index(settings, encoder)
    backup = index_dir.parent / ".index-backup"
    assert backup.is_dir()
    assert {p.name: p.read_bytes() for p in backup.iterdir()} == before


def test_stale_ids_are_deleted_only_after_publish(lib, encoder, monkeypatch):
    """
    Function name: test_stale_ids_are_deleted_only_after_publish
    Purpose: Stale vector ids (Pinecone) must be deleted after the new index is published,
        never before, and not at all when the publish fails.
    Parameters:
        lib (tuple): Library fixture.
        encoder (FakeEncoder): Fake encoder fixture.
        monkeypatch (MonkeyPatch): pytest patching helper.
    Returns:
        None: The test passes or fails through assertions.
    """
    import retrieval.vectorstore as vs

    settings, _, uploads = lib
    uploads.mkdir(parents=True)
    (uploads / "travel.md").write_text(TRAVEL, encoding="utf-8")
    build_index(settings, encoder)
    events: list[str] = []

    class SpyStore(FaissStore):
        """
        Class name: SpyStore
        Purpose: Records delete calls in the event list.
        """

        def delete(self, ids):
            """
            Function name: SpyStore.delete
            Purpose: Record the delete.
            Parameters:
                ids (list[str]): ids to delete
            Returns:
                None
            """
            events.append("delete")

    class Lock:
        """
        Class name: Lock
        Purpose: Records lock and unlock in the event list.
        """

        def __enter__(self):
            """
            Function name: Lock.__enter__
            Purpose: Record the lock.
            Parameters:
                None
            Returns:
                None
            """
            events.append("lock")

        def __exit__(self, *exc):
            """
            Function name: Lock.__exit__
            Purpose: Record the unlock.
            Parameters:
                exc (tuple): exception details
            Returns:
                bool: False
            """
            events.append("unlock")
            return False

    monkeypatch.setattr(vs, "build_vector_store", lambda s, dim, client=None: SpyStore(dim))
    (uploads / "travel.md").unlink()
    build_index(settings, encoder, lock=Lock())
    assert events == ["lock", "unlock", "delete"]

    (uploads / "other.md").write_text(TRAVEL, encoding="utf-8")
    build_index(settings, encoder)
    events.clear()
    (uploads / "other.md").unlink()

    def failing_publish(staging, index_dir):
        """
        Function name: failing_publish
        Purpose: Fail like a locked index file.
        Parameters:
            staging (Path): ignored
            index_dir (Path): ignored
        Returns:
            None
        """
        raise OSError("locked")

    monkeypatch.setattr(build_mod, "_publish", failing_publish)
    with pytest.raises(OSError):
        build_index(settings, encoder)
    assert "delete" not in events


def test_zero_chunk_file_is_skipped_not_indexed(lib, encoder):
    """
    Function name: test_zero_chunk_file_is_skipped_not_indexed
    Purpose: A file copied in by hand that loads but has no body text is reported as skipped
        with a reason, not listed as indexed with 0 chunks.
    Parameters:
        lib (tuple): Library fixture.
        encoder (FakeEncoder): Fake encoder fixture.
    Returns:
        None: The test passes or fails through assertions.
    """
    settings, samples, _ = lib
    (samples / "head.md").write_text("# Only a heading\n", encoding="utf-8")
    m = build_index(settings, encoder)
    assert "head.md" not in m["files"]
    entry = next(s for s in m["skipped"] if s["source"] == "head.md")
    assert entry["reason"] == "no readable text"
    assert statuses(settings)["head.md"] == "skipped"


def test_fixed_skipped_file_shows_changed_and_needs_rebuild(lib, encoder):
    """
    Function name: test_fixed_skipped_file_shows_changed_and_needs_rebuild
    Purpose: A file skipped by the last build that is then fixed on disk is shown as changed
        and the list asks for a rebuild; after the rebuild it is indexed.
    Parameters:
        lib (tuple): Library fixture.
        encoder (FakeEncoder): Fake encoder fixture.
    Returns:
        None: The test passes or fails through assertions.
    """
    settings, samples, _ = lib
    (samples / "bad.txt").write_bytes("café menu".encode("cp1252"))
    build_index(settings, encoder)
    assert statuses(settings)["bad.txt"] == "skipped"
    assert list_documents(settings)["needs_rebuild"] is False
    (samples / "bad.txt").write_text("Cafe menu. Coffee costs 3 dollars.\n", encoding="utf-8")
    assert statuses(settings)["bad.txt"] == "changed"
    assert list_documents(settings)["needs_rebuild"] is True
    build_index(settings, encoder)
    assert statuses(settings)["bad.txt"] == "indexed"


def test_list_survives_files_changing_while_it_runs(lib, encoder, monkeypatch):
    """
    Function name: test_list_survives_files_changing_while_it_runs
    Purpose: A file deleted between the folder snapshot and reading it (another tab deleting
        it) is left out of the list instead of failing the request.
    Parameters:
        lib (tuple): Library fixture.
        encoder (FakeEncoder): Fake encoder fixture.
        monkeypatch (MonkeyPatch): pytest patching helper.
    Returns:
        None: The test passes or fails through assertions.
    """
    import ingest.documents as docs_mod

    settings, _, uploads = lib
    uploads.mkdir(parents=True)
    (uploads / "gone.md").write_text(TRAVEL, encoding="utf-8")
    build_index(settings, encoder)
    real_list = docs_mod.list_source_files

    def snapshot_then_delete(folder):
        """
        Function name: snapshot_then_delete
        Purpose: Return the folder listing, then delete gone.md as another tab would.
        Parameters:
            folder (Path): folder to list
        Returns:
            list[Path]: the listing taken before the delete
        """
        listed = real_list(folder)
        (uploads / "gone.md").unlink(missing_ok=True)
        return listed

    monkeypatch.setattr(docs_mod, "list_source_files", snapshot_then_delete)
    got = {d["name"]: d["status"] for d in list_documents(settings)["documents"]}
    assert got == {"faq.md": "indexed", "gone.md": "removed"}


def test_skip_reason_has_no_server_path(lib, encoder, monkeypatch):
    """
    Function name: test_skip_reason_has_no_server_path
    Purpose: An operating-system error while loading a file is reported by its description
        only; the server path never reaches the page.
    Parameters:
        lib (tuple): Library fixture.
        encoder (FakeEncoder): Fake encoder fixture.
        monkeypatch (MonkeyPatch): pytest patching helper.
    Returns:
        None: The test passes or fails through assertions.
    """
    settings, samples, _ = lib
    (samples / "locked.md").write_text(TRAVEL, encoding="utf-8")
    real_load = build_mod.load_file

    def locked(path):
        """
        Function name: locked
        Purpose: Fail for locked.md like a file held open by another program.
        Parameters:
            path (Path): file to load
        Returns:
            list[Document]: the documents of other files
        """
        if path.name == "locked.md":
            raise PermissionError(13, "Permission denied", str(path))
        return real_load(path)

    monkeypatch.setattr(build_mod, "load_file", locked)
    m = build_index(settings, encoder)
    reason = next(s["reason"] for s in m["skipped"] if s["source"] == "locked.md")
    assert reason == "Permission denied" and str(samples) not in reason


# ---------------------------------------------------------------- live and starting index


def test_starting_index_is_read_until_the_first_rebuild(lib, encoder):
    """
    Function name: test_starting_index_is_read_until_the_first_rebuild
    Purpose: Before any rebuild the committed starting index (seed_index_dir) is read; a
        rebuild writes only the live index, which is read from then on; the starting index
        is never changed, so an upload can never reach the committed files.
    Parameters:
        lib (tuple): Library fixture.
        encoder (FakeEncoder): Fake encoder fixture.
    Returns:
        None: The test passes or fails through assertions.
    """
    settings, _, uploads = lib
    seed_settings = settings.model_copy(
        update={
            "paths": settings.paths.model_copy(
                update={
                    "index_dir": settings.paths.resolve(settings.paths.index_dir).parent / "seed"
                }
            )
        }
    )
    build_index(seed_settings, encoder)
    seed = seed_settings.paths.resolve(seed_settings.paths.index_dir)
    seed_bytes = {p.name: p.read_bytes() for p in seed.iterdir()}
    paths = settings.paths.model_copy(update={"seed_index_dir": seed})
    settings = settings.model_copy(update={"paths": paths})
    live = settings.paths.resolve(settings.paths.index_dir)

    assert settings.paths.active_index_dir() == seed
    assert statuses(settings) == {"faq.md": "indexed"}

    uploads.mkdir(parents=True)
    (uploads / "travel.md").write_text(TRAVEL, encoding="utf-8")
    build_index(settings, encoder)
    assert settings.paths.active_index_dir() == live
    assert {c.source for c in read_chunks(live)} == {"faq.md", "travel.md"}
    assert {p.name: p.read_bytes() for p in seed.iterdir()} == seed_bytes


def test_no_index_at_all_points_at_the_live_folder(settings):
    """
    Function name: test_no_index_at_all_points_at_the_live_folder
    Purpose: With no live index and no starting index the live folder is returned, so the
        reader reports "no index; run ingest".
    Parameters:
        settings (Settings): Test settings fixture.
    Returns:
        None: The test passes or fails through assertions.
    """
    assert settings.paths.active_index_dir() == settings.paths.resolve(settings.paths.index_dir)
    with pytest.raises(FileNotFoundError):
        read_chunks(settings.paths.active_index_dir())
