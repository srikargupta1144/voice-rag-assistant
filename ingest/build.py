"""
File: ingest/build.py

Description:
    Build the search indexes from the documents folders: the sample documents (data/docs)
    and the documents added from the web page (data/uploads).

    BM25 is not written to disk: it is rebuilt from chunks.jsonl when the retriever loads,
    which takes well under a second for this corpus and keeps one source of truth.
    Re-running replaces the local index (FAISS is rebuilt from scratch; Pinecone upserts by
    chunk id and then deletes the ids that no longer exist).

    The new index is written to a staging folder first and moved over the live files only
    when it is complete, under the caller's lock. A failed build leaves the old index in
    place, and a question asked during a rebuild is answered from the old index.

Flow:
    ingest.cli ingest  /  api POST /ingest (Services.ingest, with the pipeline lock)
        -> build_index(settings, encoder=None, lock=None)
            -> source_files(settings)                    # docs + uploads, duplicates skipped
            -> ingest.loader.load_file(path)             # unreadable files skipped
            -> ingest.chunking.chunk_documents(docs, chunk_tokens, overlap_tokens)
            -> retrieval.embeddings.get_encoder().embed_documents(chunk texts)
            -> retrieval.vectorstore.build_vector_store() -> add() -> save(staging)
            -> retrieval.retriever.write_chunks(staging, chunks, manifest)
            -> with lock: _publish(staging, index_dir)   # move over, restore on failure
            -> store.delete(old ids - new ids)           # only Pinecone keeps old vectors;
                                                         # only after a successful publish

Libraries used:
    contextlib - standard library; nullcontext when no lock is given
    datetime - standard library; build time in the manifest
    hashlib - standard library; SHA-256 of each source file, to spot changed files
    logging - standard library; logs the ingestion summary
    os - standard library; os.replace moves the finished files into place
    shutil - standard library; copies and removes the staging and backup folders
    time - standard library; measures how long ingestion takes
    pathlib - standard library; Path for folders and files
    typing - standard library; TYPE_CHECKING guard for type-only imports
    configs - project; Settings type (type checking only)
    ingest.chunking - project; chunk_documents and count_tokens
    ingest.loader - project; list_source_files and load_file
    retrieval.embeddings - project; get_encoder and the Encoder type
    retrieval.retriever - project; read_chunks, write_chunks and the chunks file name
    retrieval.vectorstore - project; build_vector_store

Created by: Srikar Gupta
Created date: 2026-11-18
Updated by: Srikar Gupta
Updated date: 2026-12-08

Change log:
    2026-11-18  Srikar Gupta  First version.
    2026-11-26  Srikar Gupta  File header and function comments in the standard format.
    2026-12-08  Srikar Gupta  Uploads folder indexed with the samples; duplicate names and
                              unreadable files are skipped with a reason; per-file details
                              (hash, size, chunk count) and build time in the manifest;
                              staging folder and locked publish so a rebuild never leaves a
                              half-written index; stale Pinecone vectors deleted.
    2026-12-08  Srikar Gupta  Review fixes: files with no chunks are skipped, skipped files
                              keep their hash (so a fixed file shows as changed), stale
                              Pinecone ids are deleted only after a successful publish, a
                              failed restore keeps the backup, and skip reasons never carry
                              a server path.
    2026-12-08  Srikar Gupta  Builds write data/live_index; stale Pinecone ids are read from
                              the active index.
"""

from __future__ import annotations

import contextlib
import hashlib
import logging
import os
import shutil
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING

from ingest.chunking import chunk_documents, count_tokens
from ingest.loader import list_source_files, load_file
from retrieval.retriever import CHUNKS_FILE, read_chunks, write_chunks

if TYPE_CHECKING:
    from contextlib import AbstractContextManager

    from configs import Settings
    from retrieval.embeddings import Encoder

log = logging.getLogger(__name__)

SAMPLE, UPLOADED = "sample", "uploaded"
MANIFEST_NAME = "manifest.json"


def file_sha256(path: Path) -> str:
    """
    Function name: file_sha256
    Purpose: Return the SHA-256 of a file, read in 1 MB blocks.
    Parameters:
        path (Path): file to hash
    Returns:
        str: the hex digest
    """
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _safe_sha256(path: Path) -> str | None:
    """
    Function name: _safe_sha256
    Purpose: Return the SHA-256 of a file, or None when it cannot be read.
    Parameters:
        path (Path): file to hash
    Returns:
        str | None: the hex digest, or None
    """
    try:
        return file_sha256(path)
    except OSError:
        return None


def _reason(e: Exception) -> str:
    """
    Function name: _reason
    Purpose: Turn a load error into a short reason for the page. Operating-system errors
             give only their description, never the server path inside their message.
    Parameters:
        e (Exception): the error
    Returns:
        str: the reason
    """
    if isinstance(e, OSError):
        return e.strerror or type(e).__name__
    return str(e) or type(e).__name__


def source_files(settings: Settings) -> tuple[list[tuple[Path, str]], list[dict]]:
    """
    Function name: source_files
    Purpose: List the files to index: the sample folder first, then the uploads folder.
             Chunk ids and citations use the file name, so when two files share a name
             (case ignored) only the first is kept and the other is reported as skipped.
    Parameters:
        settings (Settings): application settings (paths section)
    Returns:
        tuple[list[tuple[Path, str]], list[dict]]: (path, kind) pairs where kind is "sample"
            or "uploaded", and the skipped files as {"source", "reason"}
    """
    paths = settings.paths
    folders = [
        (paths.resolve(paths.docs_dir), SAMPLE),
        (paths.resolve(paths.uploads_dir), UPLOADED),
    ]
    files: list[tuple[Path, str]] = []
    skipped: list[dict] = []
    seen: dict[str, Path] = {}
    for folder, kind in folders:
        for path in list_source_files(folder):
            key = path.name.lower()
            if key in seen:
                skipped.append(
                    {
                        "source": path.name,
                        "reason": f"another document is already named {seen[key].name}",
                        "sha256": _safe_sha256(path),
                    }
                )
                continue
            seen[key] = path
            files.append((path, kind))
    return files, skipped


def build_index(
    settings: Settings,
    encoder: Encoder | None = None,
    lock: AbstractContextManager | None = None,
) -> dict:
    """
    Function name: build_index
    Purpose: Load, chunk, embed and index every document in the sample and uploads folders,
             then publish the vector index, the chunk records and the ingestion manifest to
             the index folder. Raises FileNotFoundError when there is nothing to index; the
             old index is then left unchanged.
    Parameters:
        settings (Settings): application settings (paths, chunking, embedding, vector store)
        encoder (Encoder | None): encoder to use; when None the configured encoder is loaded
        lock (AbstractContextManager | None): held while the finished files are moved into
                                              place, so no reader loads a half-new index
    Returns:
        dict: the ingestion manifest (document and chunk counts, sources, per-file details,
              skipped files, largest chunk size, embedding model, vector dimension, vector
              store name, build time and elapsed seconds)
    """
    from retrieval.embeddings import get_encoder
    from retrieval.vectorstore import build_vector_store

    t0 = time.perf_counter()
    index_dir = settings.paths.resolve(settings.paths.index_dir)
    files, skipped = source_files(settings)
    documents = []
    file_info: dict[str, dict] = {}
    for path, kind in files:
        try:
            loaded = load_file(path)
            digest, size = file_sha256(path), path.stat().st_size
        except Exception as e:  # one bad file is reported, not fatal
            reason = _reason(e)
            log.warning("skipped source=%s reason=%s", path.name, reason)
            skipped.append({"source": path.name, "reason": reason, "sha256": _safe_sha256(path)})
            continue
        file_info[path.name] = {"kind": kind, "sha256": digest, "bytes": size, "chunks": 0}
        log.info("loaded source=%s documents=%d", path.name, len(loaded))
        documents.extend(loaded)
    chunks = chunk_documents(
        documents, settings.chunking.chunk_tokens, settings.chunking.overlap_tokens
    )
    for c in chunks:
        file_info[c.source]["chunks"] += 1
    # A file that loads but gives no chunk (only headings, or a scanned PDF) is not in the
    # index, so it is reported as skipped rather than listed as indexed.
    for name in [n for n, info in file_info.items() if info["chunks"] == 0]:
        info = file_info.pop(name)
        skipped.append({"source": name, "reason": "no readable text", "sha256": info["sha256"]})
    if not documents or not chunks:
        detail = "; ".join(f"{s['source']}: {s['reason']}" for s in skipped)
        what = "no .pdf/.md/.txt files to index" if not documents else "no text to index"
        raise FileNotFoundError(what + (f" ({detail})" if detail else ""))

    encoder = encoder or get_encoder(settings)
    vectors = encoder.embed_documents([c.text for c in chunks])
    staging = index_dir.parent / f".{index_dir.name}-staging"
    shutil.rmtree(staging, ignore_errors=True)
    try:
        store = build_vector_store(settings, encoder.dim)
        store.add(chunks, vectors)
        store.save(staging)
        old_ids = _previous_ids(store, settings.paths.active_index_dir())
        manifest = {
            "documents": len(documents),
            "sources": sorted({c.source for c in chunks}),
            "files": file_info,
            "skipped": skipped,
            "chunks": len(chunks),
            "max_chunk_tokens": max(count_tokens(c.text) for c in chunks),
            "embedding_model": settings.embedding.model,
            "dim": encoder.dim,
            "vector_store": store.name,
            "built_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "seconds": round(time.perf_counter() - t0, 2),
        }
        write_chunks(staging, chunks, manifest)
        with lock if lock is not None else contextlib.nullcontext():
            _publish(staging, index_dir)
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    stale = sorted(old_ids - {c.chunk_id for c in chunks})
    if stale:
        store.delete(stale)
    log.info(
        "ingest done %s",
        " ".join(f"{k}={v}" for k, v in manifest.items() if k not in ("files", "skipped")),
    )
    return manifest


def _previous_ids(store, index_dir: Path) -> set[str]:
    """
    Function name: _previous_ids
    Purpose: Read the chunk ids of the live index before it is replaced, so that a store
             which keeps vectors between builds (Pinecone) can delete the ones the new
             index no longer has, after the new index is published. Stores without a
             delete method, a missing index and an unreadable index give an empty set.
    Parameters:
        store (VectorStore): the store that was just filled
        index_dir (Path): the live index folder holding the previous chunks.jsonl
    Returns:
        set[str]: chunk ids of the previous index
    """
    if not callable(getattr(store, "delete", None)) or not (index_dir / CHUNKS_FILE).exists():
        return set()
    try:
        return {c.chunk_id for c in read_chunks(index_dir)}
    except Exception as e:  # a damaged old index must not block the new one
        log.warning("could not read the previous chunks to delete stale vectors: %s", e)
        return set()


def _publish(staging: Path, index_dir: Path) -> None:
    """
    Function name: _publish
    Purpose: Move every file of the finished staging folder over the live index folder.
             The live files are copied to a backup first; if any move fails, the backup is
             put back so the index is never a mix of old and new files, and the error is
             raised again. If putting a file back also fails, the backup folder is kept
             (and its path logged) so the old index can still be recovered by hand.
    Parameters:
        staging (Path): folder with the new index files
        index_dir (Path): live index folder, created when missing
    Returns:
        None
    """
    index_dir.mkdir(parents=True, exist_ok=True)
    backup = index_dir.parent / f".{index_dir.name}-backup"
    shutil.rmtree(backup, ignore_errors=True)
    backup.mkdir(parents=True)
    # The manifest goes last: the page reads it to know which build is live.
    names = sorted(
        (p.name for p in staging.iterdir() if p.is_file()), key=lambda n: (n == MANIFEST_NAME, n)
    )
    saved = [n for n in names if (index_dir / n).exists()]
    for n in saved:
        shutil.copy2(index_dir / n, backup / n)
    moved: list[str] = []
    restore_failed = False
    try:
        for n in names:
            os.replace(staging / n, index_dir / n)
            moved.append(n)
    except OSError:
        log.error("publishing the new index failed; restoring the previous files")
        for n in moved:
            try:
                if n in saved:
                    shutil.copy2(backup / n, index_dir / n)
                else:
                    (index_dir / n).unlink(missing_ok=True)
            except OSError as e:  # keep going: restore every file that can be restored
                restore_failed = True
                log.error("could not restore %s: %s", n, e)
        if restore_failed:
            log.error("the previous index files are kept in %s", backup)
        raise
    finally:
        if not restore_failed:
            shutil.rmtree(backup, ignore_errors=True)
