"""
File: api/services.py

Description:
    Lazily built, process-wide components that the routes depend on.

    Tests pass a Services subclass (or set the private fields) with fakes, so no model, LLM
    or audio library is touched.

Flow:
    api.main.create_app(services=None)
        -> Services(settings)               # nothing heavy is loaded yet
        -> lifespan: Services.warm_up()     # optional: load models before the first request
    api.routes (every handler)
        -> services.pipeline()  -> rag.pipeline.build_pipeline()   (retriever + LLM)
        -> services.stt()       -> voice.stt.get_stt()
        -> services.tts()       -> voice.tts.get_tts()
        -> services.ingest()             POST /ingest: rebuild, then swap the index in
                                          under the pipeline lock and drop the pipeline
        -> services.documents()          GET /documents
        -> services.upload_documents()   POST /documents
        -> services.delete_document()    DELETE /documents/{name}

    One "library" lock guards every change to the documents and the index: a rebuild,
    an upload and a delete never run at the same time. A rebuild that finds the lock
    taken is refused at once (busy); an upload or delete waits a few seconds first.

Libraries used:
    logging - standard library; module logger for warm-up failures
    threading - standard library; lock that guards building and resetting the pipeline
    typing - standard library; TYPE_CHECKING and Any for type hints
    configs - project; Settings type (type checking only)
    rag.pipeline - project; build_pipeline creates the answer pipeline (imported on first use)
    contextlib - standard library; contextmanager for the library lock and the index swap
    collections.abc - standard library; Iterator type hint
    ingest.build - project; build_index rebuilds the search index (imported on first use)
    ingest.documents - project; document list, upload checks, delete and DocumentError
    voice.stt - project; get_stt creates the speech-to-text model (imported on first use)
    voice.tts - project; get_tts creates the text-to-speech voice (imported on first use)

Created by: Srikar Gupta
Created date: 2026-11-18
Updated by: Srikar Gupta
Updated date: 2026-12-08

Change log:
    2026-11-18  Srikar Gupta  First version.
    2026-11-26  Srikar Gupta  File header and function comments in the standard format.
    2026-12-08  Srikar Gupta  Document list, upload and delete for the Knowledge base panel;
                              one library lock so only one change runs at a time; the new
                              index is swapped in under the pipeline lock.
"""

from __future__ import annotations

import contextlib
import logging
import threading
from collections.abc import Iterator
from typing import TYPE_CHECKING, Any

from ingest.documents import DocumentError

if TYPE_CHECKING:
    from configs import Settings
    from rag.pipeline import AnswerPipeline
    from voice.stt import SpeechToText
    from voice.tts import TextToSpeech

log = logging.getLogger(__name__)

LIBRARY_WAIT_S = 5.0  # how long an upload or delete waits for a running change to finish


class Services:
    """
    Class name: Services
    Purpose: Holds the answer pipeline, STT and TTS; each is created on first use.
    """

    def __init__(self, settings: Settings):
        """
        Function name: Services.__init__
        Purpose: Store the settings and prepare empty slots for the lazily built components.
        Parameters:
            settings (Settings): Application settings used to build each component.
        Returns:
            None
        """
        self.settings = settings
        self._pipeline: AnswerPipeline | None = None
        self._stt: SpeechToText | None = None
        self._tts: TextToSpeech | None = None
        self._lock = threading.Lock()
        self._library_lock = threading.Lock()  # documents and index changes, one at a time

    def pipeline(self) -> AnswerPipeline:
        """
        Function name: Services.pipeline
        Purpose: Return the answer pipeline (retriever and LLM), building it under a lock on
                 first use or after the index was reloaded.
        Parameters:
            None
        Returns:
            AnswerPipeline: The shared answer pipeline.
        """
        with self._lock:
            if self._pipeline is None:
                from rag.pipeline import build_pipeline

                self._pipeline = build_pipeline(self.settings)
            return self._pipeline

    def stt(self) -> SpeechToText:
        """
        Function name: Services.stt
        Purpose: Return the speech-to-text component, creating it with get_stt on first use.
        Parameters:
            None
        Returns:
            SpeechToText: The shared speech-to-text component.
        """
        if self._stt is None:
            from voice.stt import get_stt

            self._stt = get_stt(self.settings)
        return self._stt

    def tts(self) -> TextToSpeech:
        """
        Function name: Services.tts
        Purpose: Return the text-to-speech component, creating it with get_tts on first use.
        Parameters:
            None
        Returns:
            TextToSpeech: The shared text-to-speech component.
        """
        if self._tts is None:
            from voice.tts import get_tts

            self._tts = get_tts(self.settings)
        return self._tts

    @property
    def rebuild_running(self) -> bool:
        """
        Function name: Services.rebuild_running
        Purpose: Report whether a rebuild, upload or delete is running right now.
        Parameters:
            None
        Returns:
            bool: True while the library lock is held.
        """
        return self._library_lock.locked()

    @contextlib.contextmanager
    def _library(self, wait_s: float) -> Iterator[None]:
        """
        Function name: Services._library
        Purpose: Hold the library lock for one change. Raises DocumentError (409, "busy")
                 when another change still holds it after wait_s seconds.
        Parameters:
            wait_s (float): seconds to wait for the lock; 0 means do not wait
        Returns:
            Iterator[None]: a context manager
        """
        if wait_s > 0:
            got = self._library_lock.acquire(timeout=wait_s)
        else:
            got = self._library_lock.acquire(blocking=False)
        if not got:
            raise DocumentError(
                409,
                "The index is being rebuilt. Wait until it finishes, then try again.",
                "busy",
            )
        try:
            yield
        finally:
            self._library_lock.release()

    @contextlib.contextmanager
    def _swap_index(self) -> Iterator[None]:
        """
        Function name: Services._swap_index
        Purpose: Hold the pipeline lock while build_index moves the new index files into
                 place, then drop the pipeline so the next question loads the new index.
                 No question can load the index while the files are being moved. If the
                 move fails, the old pipeline is kept.
        Parameters:
            None
        Returns:
            Iterator[None]: a context manager
        """
        with self._lock:
            yield
            self._pipeline = None

    def ingest(self) -> dict[str, Any]:
        """
        Function name: Services.ingest
        Purpose: Rebuild the index from the sample and uploads folders and swap it in. A
                 second rebuild while one is running is refused with DocumentError (busy).
                 Questions asked during the rebuild are answered from the old index.
        Parameters:
            None
        Returns:
            dict[str, Any]: The manifest returned by ingest.build.build_index.
        """
        from ingest.build import build_index

        with self._library(0):
            return build_index(self.settings, lock=self._swap_index())

    def documents(self) -> dict[str, Any]:
        """
        Function name: Services.documents
        Purpose: List the documents with their index status, for GET /documents.
        Parameters:
            None
        Returns:
            dict[str, Any]: The result of ingest.documents.list_documents.
        """
        from ingest.documents import list_documents

        return list_documents(self.settings, self.rebuild_running)

    def upload_documents(self, files: list[tuple[str, bytes]], replace: bool) -> list[dict]:
        """
        Function name: Services.upload_documents
        Purpose: Check and save each uploaded file. Each file gets its own result, so one
                 bad file does not stop the others. The index is not rebuilt here.
        Parameters:
            files (list[tuple[str, bytes]]): (file name, content) pairs
            replace (bool): True replaces uploaded files that have the same name
        Returns:
            list[dict]: one result per file: {"name", "ok", "code", "message", ...}
        """
        from ingest.documents import save_upload

        results = []
        with self._library(LIBRARY_WAIT_S):
            for filename, data in files:
                try:
                    saved = save_upload(self.settings, filename, data, replace)
                    results.append({"ok": True, "code": "saved", "message": "", **saved})
                except DocumentError as e:
                    results.append(
                        {"name": filename or "", "ok": False, "code": e.code, "message": e.message}
                    )
        return results

    def delete_document(self, name: str) -> None:
        """
        Function name: Services.delete_document
        Purpose: Delete one uploaded document. The index is not rebuilt here.
        Parameters:
            name (str): file name as the document list shows it
        Returns:
            None
        """
        from ingest.documents import delete_upload

        with self._library(LIBRARY_WAIT_S):
            delete_upload(self.settings, name)

    def reload_index(self) -> None:
        """
        Function name: Services.reload_index
        Purpose: Discard the current pipeline under the lock so the next call to pipeline()
                 loads the new index.
        Parameters:
            None
        Returns:
            None
        """
        with self._lock:
            self._pipeline = None

    def status(self) -> dict[str, Any]:
        """
        Function name: Services.status
        Purpose: Report component readiness for GET /health without loading anything heavy.
                 When the pipeline is loaded it also reports the chunk count, the LLM model
                 and whether the LLM is reachable.
        Parameters:
            None
        Returns:
            dict[str, Any]: Readiness flags and component details.
        """
        out: dict[str, Any] = {
            "llm_provider": self.settings.llm.provider,
            "vector_store": self.settings.vector_store.effective_backend(),
            "pipeline_loaded": self._pipeline is not None,
            "rebuild_running": self.rebuild_running,
            "stt_loaded": self._stt is not None,
            "tts_loaded": self._tts is not None,
        }
        if self._pipeline is not None:
            out["chunks"] = len(self._pipeline.retriever.chunks)
            llm = self._pipeline.llm
            out["llm_model"] = llm.model
            health = getattr(llm, "health", None)
            out["llm_reachable"] = bool(health()) if callable(health) else None
        return out

    def warm_up(self) -> None:
        """
        Function name: Services.warm_up
        Purpose: Load every component and run one small retrieval and one short synthesis
                 so the first real call is not slow. Failures are logged as warnings and do
                 not stop startup, so a missing voice model does not block text answers.
        Parameters:
            None
        Returns:
            None
        """
        for name, fn in (("pipeline", self.pipeline), ("stt", self.stt), ("tts", self.tts)):
            try:
                fn()
            except Exception as e:  # a missing voice model must not stop text answers
                log.warning("warm_up component=%s failed: %s", name, e)
        try:
            self.pipeline().retriever.retrieve("warm up", mode="full", top_k=1)
            self.tts().synthesize("Ready.")
        except Exception as e:
            log.warning("warm_up inference failed: %s", e)
