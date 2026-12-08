"""
File: ingest/documents.py

Description:
    The document library behind the web page's Knowledge base panel: checks and saves
    uploaded files, deletes them, and lists every document with its index status.

    Sample documents (data/docs) ship with the project and are read-only here. Documents
    added from the page go to data/uploads, which is not in git. An upload is written to a
    hidden temporary file, read with the same loader and chunker the index uses, and only
    kept when that succeeds, so a file that would break or silently add nothing to the
    index is refused with a clear reason before it is saved.

    Index status of a file, from the manifest of the live index:
        indexed  - in the index and unchanged since (same SHA-256)
        new      - on disk but not in the index yet
        changed  - in the index, but the file on disk is different now
        skipped  - the last build could not use it (reason in "note"); shown as changed
                   once the file is edited
        removed  - deleted from disk but still in the index until the next rebuild

Flow:
    api.services.Services.upload_documents() -> save_upload(settings, name, data, replace)
        -> safe_filename() -> size and type checks -> temp file
        -> ingest.loader.load_file() -> ingest.chunking.chunk_documents() -> os.replace()
    api.services.Services.delete_document() -> delete_upload(settings, name)
    api.services.Services.documents()       -> list_documents(settings, rebuild_running)
        -> one snapshot of both folders + manifest.json -> status per file

Libraries used:
    json - standard library; reads the index manifest
    logging - standard library; logs saved and deleted documents
    os - standard library; os.replace moves a checked upload into place
    re - standard library; file name cleaning
    unicodedata - standard library; normalises file names
    uuid - standard library; unique temporary file names
    datetime - standard library; file modification times
    pathlib - standard library; Path for folders and files
    typing - standard library; TYPE_CHECKING guard for type-only imports
    configs - project; Settings type (type checking only)
    ingest.build - project; file_sha256 and the folder kinds
    ingest.chunking - project; chunk_documents, to check an upload gives chunks
    ingest.loader - project; SUPPORTED extensions, list_source_files and load_file
    retrieval.retriever - project; the manifest file name

Created by: Srikar Gupta
Created date: 2026-12-08
Updated by: Srikar Gupta
Updated date: 2026-12-08

Change log:
    2026-12-08  Srikar Gupta  First version.
    2026-12-08  Srikar Gupta  Review fixes: the list uses one snapshot of the folders and
                              skips files deleted while it runs; a skipped file that was
                              fixed shows as changed.
    2026-12-08  Srikar Gupta  The manifest is read from the active index (live, else the
                              committed starting index).
"""

from __future__ import annotations

import json
import logging
import os
import re
import unicodedata
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING

from ingest.build import SAMPLE, UPLOADED, file_sha256
from ingest.chunking import chunk_documents
from ingest.loader import SUPPORTED, list_source_files, load_file
from retrieval.retriever import MANIFEST_FILE

if TYPE_CHECKING:
    from configs import Settings

log = logging.getLogger(__name__)

MAX_NAME_CHARS = 120
TEMP_PREFIX = ".upload-"
# Device names Windows reserves; a file with one of these stems cannot be opened there.
_RESERVED = {"con", "prn", "aux", "nul"} | {f"{d}{i}" for d in ("com", "lpt") for i in range(1, 10)}
_KEEP_PUNCT = set("._()- ")
TYPE_NAMES = {".pdf": "PDF", ".md": "Markdown", ".markdown": "Markdown", ".txt": "Text"}


class DocumentError(Exception):
    """
    Class name: DocumentError
    Purpose: A document request that cannot be done, with the HTTP status to answer with,
             a short machine-readable code and a message the web page shows as it is.
    """

    def __init__(self, status: int, message: str, code: str = "invalid"):
        """
        Function name: DocumentError.__init__
        Purpose: Store the HTTP status, the message and the code.
        Parameters:
            status (int): HTTP status code, for example 400, 404 or 409
            message (str): plain-language reason for the user
            code (str): short code, for example "exists", "busy" or "too_large"
        Returns:
            None
        """
        super().__init__(message)
        self.status = status
        self.message = message
        self.code = code


def safe_filename(raw: str | None) -> str:
    """
    Function name: safe_filename
    Purpose: Turn an uploaded file name into a safe name inside the uploads folder: drop
             any folder part (so "../x" cannot escape the folder), normalise Unicode,
             replace unusual characters with "_", trim dots and spaces, shorten long names
             and refuse empty names, Windows device names and unsupported extensions.
    Parameters:
        raw (str | None): the file name sent by the browser
    Returns:
        str: the cleaned file name, with a lower-case extension
    """
    name = unicodedata.normalize("NFKC", raw or "")
    name = re.split(r"[\\/]", name)[-1]
    # Letters, combining marks and digits of any script are kept, so a Hindi name such as
    # "niyam" written in Devanagari stays readable; anything else becomes "_".
    name = "".join(
        ch if ch in _KEEP_PUNCT or unicodedata.category(ch)[0] in "LMN" else "_" for ch in name
    )
    name = re.sub(r"_+", "_", name).strip(" .")
    stem, dot, ext = name.rpartition(".")
    if not dot or not stem.strip(" ._"):
        raise DocumentError(400, "The file needs a name and an extension (.pdf, .md or .txt).")
    ext = "." + ext.lower()
    if ext not in SUPPORTED:
        raise DocumentError(
            400,
            f"{ext} files are not supported. Upload a PDF, Markdown (.md) or text (.txt) file.",
            "type",
        )
    stem = stem.strip(" .")[: MAX_NAME_CHARS - len(ext)].rstrip(" .")
    if stem.split(".")[0].lower() in _RESERVED:
        stem = f"{stem}_file"
    return stem + ext


def _folders(settings: Settings) -> tuple[Path, Path]:
    """
    Function name: _folders
    Purpose: Return the absolute sample and uploads folders.
    Parameters:
        settings (Settings): application settings (paths section)
    Returns:
        tuple[Path, Path]: (sample folder, uploads folder)
    """
    p = settings.paths
    return p.resolve(p.docs_dir), p.resolve(p.uploads_dir)


def _top_level_uploads(uploads: Path) -> list[Path]:
    """
    Function name: _top_level_uploads
    Purpose: List the supported files directly in the uploads folder (the ones the page
             manages).
    Parameters:
        uploads (Path): uploads folder
    Returns:
        list[Path]: the files, sorted by name
    """
    return [p for p in list_source_files(uploads) if p.parent == uploads]


def _check_content(name: str, data: bytes) -> None:
    """
    Function name: _check_content
    Purpose: Cheap checks before the file is parsed: a PDF must have a PDF header, and a
             text file must be UTF-8 without NUL bytes (a binary file renamed to .txt).
    Parameters:
        name (str): cleaned file name
        data (bytes): file content
    Returns:
        None
    """
    if name.endswith(".pdf"):
        if b"%PDF-" not in data[:1024]:
            raise DocumentError(422, "This file is not a valid PDF.", "unreadable")
        return
    if b"\x00" in data:
        raise DocumentError(
            422, "This file looks like a binary file, not text. Upload a .txt or .md file."
        )
    try:
        data.decode("utf-8-sig")
    except UnicodeDecodeError as e:
        raise DocumentError(
            422,
            "The file is not UTF-8 text. Save it as UTF-8 and upload it again.",
            "unreadable",
        ) from e


def save_upload(settings: Settings, filename: str | None, data: bytes, replace: bool) -> dict:
    """
    Function name: save_upload
    Purpose: Check one uploaded file and save it in the uploads folder. The file is parsed
             and chunked exactly as the index will do it, from a hidden temporary file, and
             only moved into place when it gives at least one chunk.
    Parameters:
        settings (Settings): application settings (paths, chunking and api sections)
        filename (str | None): the file name sent by the browser
        data (bytes): the file content (read with a size cap by the route)
        replace (bool): True replaces an uploaded file with the same name
    Returns:
        dict: {"name", "bytes", "pages", "chunks", "replaced"} for the saved file
    """
    api = settings.api
    name = safe_filename(filename)
    if not data or not data.strip():
        raise DocumentError(400, "The file is empty.", "empty")
    if len(data) > api.max_document_mb * 1024 * 1024:
        raise DocumentError(413, f"The file is larger than {api.max_document_mb} MB.", "too_large")
    samples, uploads = _folders(settings)
    key = name.lower()
    if any(p.name.lower() == key for p in list_source_files(samples)):
        raise DocumentError(
            409,
            f"A sample document is already named {name}. Rename your file and upload it again.",
            "sample_name",
        )
    existing = [p for p in _top_level_uploads(uploads) if p.name.lower() == key]
    if existing and not replace:
        raise DocumentError(409, f"{name} is already uploaded. Replace it?", "exists")
    if not existing and len(_top_level_uploads(uploads)) >= api.max_uploaded_documents:
        raise DocumentError(
            409,
            f"The limit of {api.max_uploaded_documents} uploaded documents is reached. "
            "Delete some documents first.",
            "limit",
        )
    _check_content(name, data)

    uploads.mkdir(parents=True, exist_ok=True)
    tmp = uploads / f"{TEMP_PREFIX}{uuid.uuid4().hex}{Path(name).suffix}"
    try:
        tmp.write_bytes(data)
        try:
            documents = load_file(tmp)
        except ValueError as e:
            raise DocumentError(422, f"The file could not be read: {e}.", "unreadable") from e
        for d in documents:
            d.metadata["source"] = name
        chunks = chunk_documents(
            documents, settings.chunking.chunk_tokens, settings.chunking.overlap_tokens
        )
        if not chunks:
            hint = (
                " Scanned PDFs (pictures of pages) are not supported."
                if name.endswith(".pdf")
                else ""
            )
            raise DocumentError(422, f"No readable text was found in the file.{hint}", "no_text")
        for old in existing:
            if old.name != name:  # same name with different letter case
                old.unlink(missing_ok=True)
        try:
            os.replace(tmp, uploads / name)
        except PermissionError as e:
            raise DocumentError(
                409, f"{name} is open in another program. Close it and try again.", "in_use"
            ) from e
    finally:
        tmp.unlink(missing_ok=True)
    pages = len(documents) if name.endswith(".pdf") else None
    log.info("document saved name=%s bytes=%d chunks=%d", name, len(data), len(chunks))
    return {
        "name": name,
        "bytes": len(data),
        "pages": pages,
        "chunks": len(chunks),
        "replaced": bool(existing),
    }


def delete_upload(settings: Settings, name: str) -> None:
    """
    Function name: delete_upload
    Purpose: Delete one uploaded document. Sample documents and files in sub-folders are
             not deleted here, and a name with a folder part is refused.
    Parameters:
        settings (Settings): application settings (paths section)
        name (str): file name as the document list shows it
    Returns:
        None
    """
    if not name or name != Path(name).name or "\\" in name or name in (".", ".."):
        raise DocumentError(400, "Give the file name only.")
    samples, uploads = _folders(settings)
    target = next((p for p in _top_level_uploads(uploads) if p.name == name), None)
    if target is None:
        if any(p.name == name for p in list_source_files(samples)):
            raise DocumentError(
                403, "Sample documents are part of the project and cannot be deleted here."
            )
        raise DocumentError(404, f"No uploaded document is named {name}.", "not_found")
    try:
        target.unlink()
    except FileNotFoundError as e:
        raise DocumentError(404, f"No uploaded document is named {name}.", "not_found") from e
    except PermissionError as e:
        raise DocumentError(
            409, f"{name} is open in another program. Close it and try again.", "in_use"
        ) from e
    log.info("document deleted name=%s", name)


def read_manifest(settings: Settings) -> dict | None:
    """
    Function name: read_manifest
    Purpose: Read the manifest of the live index.
    Parameters:
        settings (Settings): application settings (paths section)
    Returns:
        dict | None: the manifest, or None when there is no readable index
    """
    path = settings.paths.active_index_dir() / MANIFEST_FILE
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _iso(ts: float) -> str:
    """
    Function name: _iso
    Purpose: Format a file time stamp as an ISO-8601 UTC string.
    Parameters:
        ts (float): seconds since the epoch
    Returns:
        str: for example "2026-12-08T10:15:00+00:00"
    """
    return datetime.fromtimestamp(ts, UTC).isoformat(timespec="seconds")


def list_documents(settings: Settings, rebuild_running: bool = False) -> dict:
    """
    Function name: list_documents
    Purpose: List every document on disk with its kind, type, size and index status, plus
             the documents deleted since the last build, a summary of the live index and
             the upload limits.
    Parameters:
        settings (Settings): application settings (paths and api sections)
        rebuild_running (bool): True while an index rebuild is running
    Returns:
        dict: {"documents", "index", "rebuild_running", "needs_rebuild", "limits"}
    """
    manifest = read_manifest(settings)
    files_info = (manifest or {}).get("files")
    sources = set((manifest or {}).get("sources", []))
    skipped_info = {s["source"]: s for s in (manifest or {}).get("skipped", [])}
    samples, uploads = _folders(settings)
    # One snapshot of both folders, used for every row: an upload or delete running at the
    # same time can then only make a row disappear (skipped below), never fail the list.
    snapshot = [(p, SAMPLE) for p in list_source_files(samples)] + [
        (p, UPLOADED) for p in list_source_files(uploads)
    ]
    first: dict[str, str] = {}
    rows: list[dict] = []

    def row(path: Path, kind: str, status: str, chunks: int | None, note: str) -> dict:
        """
        Function name: row
        Purpose: Build one document entry from a file on disk.
        Parameters:
            path (Path): the file
            kind (str): "sample" or "uploaded"
            status (str): index status
            chunks (int | None): chunks in the live index, when known
            note (str): extra explanation for the page
        Returns:
            dict: the document entry
        """
        stat = path.stat()
        return {
            "name": path.name,
            "kind": kind,
            "type": TYPE_NAMES.get(path.suffix.lower(), path.suffix),
            "bytes": stat.st_size,
            "modified": _iso(stat.st_mtime),
            "status": status,
            "chunks": chunks,
            "note": note,
            "deletable": kind == UPLOADED and path.parent == uploads,
        }

    changed_note = "The file changed after the last build."
    for path, kind in snapshot:
        name = path.name
        chunks, note = None, ""
        try:
            if name.lower() in first:  # a second file with a name already in use
                note = f"Not indexed: another document is already named {first[name.lower()]}."
                rows.append(row(path, kind, "skipped", None, note))
                continue
            if manifest is None:
                status = "new"
            elif files_info is None:  # index built before per-file details existed
                status = "indexed" if name in sources else "new"
            elif name in files_info:
                info = files_info[name]
                if info.get("sha256") == file_sha256(path):
                    status, chunks = "indexed", info.get("chunks")
                else:
                    status, note = "changed", changed_note
            elif name in skipped_info:
                was = skipped_info[name].get("sha256")
                if was and was != file_sha256(path):  # fixed since the build
                    status, note = "changed", changed_note
                else:
                    status, note = "skipped", skipped_info[name]["reason"]
            else:
                status = "new"
            rows.append(row(path, kind, status, chunks, note))
            first[name.lower()] = name  # only a listed file takes its name
        except OSError:  # deleted or locked while the list was being built
            continue

    on_disk = {r["name"] for r in rows}
    indexed_names = set(files_info) if files_info is not None else sources
    for name in sorted(indexed_names - on_disk):
        info = (files_info or {}).get(name, {})
        rows.append(
            {
                "name": name,
                "kind": info.get("kind", UPLOADED),
                "type": TYPE_NAMES.get(Path(name).suffix.lower(), ""),
                "bytes": info.get("bytes"),
                "modified": None,
                "status": "removed",
                "chunks": info.get("chunks"),
                "note": "Deleted. Rebuild the index to remove it from answers.",
                "deletable": False,
            }
        )

    rows.sort(key=lambda r: (r["kind"] != SAMPLE, r["name"].lower()))
    index = None
    if manifest is not None:
        index = {
            k: manifest.get(k)
            for k in ("built_at", "chunks", "embedding_model", "vector_store", "seconds")
        }
        index["files"] = len(files_info) if files_info is not None else len(sources)
    api = settings.api
    return {
        "documents": rows,
        "index": index,
        "rebuild_running": rebuild_running,
        "needs_rebuild": any(r["status"] in ("new", "changed", "removed") for r in rows),
        "limits": {
            "max_document_mb": api.max_document_mb,
            "max_files_per_upload": api.max_files_per_upload,
            "max_uploaded_documents": api.max_uploaded_documents,
            "extensions": sorted(SUPPORTED),
        },
    }
