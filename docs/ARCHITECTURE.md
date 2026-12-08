# Architecture

Purpose: how the Voice RAG Assistant is built, how a question flows through it, what each stage is for, and what the parsed documents (the committed starting index and the live index) contain. The diagrams are Mermaid, which GitHub renders as pictures.

Created by: Srikar Gupta
Created date: 2026-11-26
Updated by: Srikar Gupta
Updated date: 2026-12-08

Change log:

- 2026-11-26, Srikar Gupta: First version: system overview, ingestion, query flow, streaming, not-found decision, parsed documents, design choices.
- 2026-12-08, Srikar Gupta: Knowledge base added: upload, delete and rebuild flow, safe index swap, security checks, second golden set; overview, ingestion, module map and design choices updated.
- 2026-12-08, Srikar Gupta: Chunks start with the document title; the live index moved to data/live_index (git-ignored) with the committed data/index as a read-only starting index; with no admin token, document changes are accepted only from this computer. Ingestion, parsed documents, Knowledge base, module map and design choices updated.

## 1. System overview

```mermaid
flowchart LR
    subgraph Browser["Browser: web/index.html"]
        MIC["Microphone<br/>tap, Stop and send"]
        TXT["Typed or sample question"]
        PLAY["Plays each sentence<br/>shows sources and scores"]
        KB["Knowledge base panel<br/>drop files, status, delete, rebuild"]
    end

    subgraph API["FastAPI server: api/"]
        WS["WS /ws/voice<br/>streamed reply"]
        AUD["POST /ask/audio<br/>single reply"]
        ASK["POST /ask<br/>text only"]
        LOG["POST /client-log<br/>page events to the log"]
        DOC["GET, POST, DELETE /documents<br/>POST /ingest<br/>Knowledge base"]
    end

    subgraph Pipeline["Answer pipeline"]
        STT["Speech to text<br/>faster-whisper small, int8, VAD"]
        RW["Query clean-up<br/>filler strip, LLM only if conversational"]
        RET["Hybrid retrieval<br/>FAISS + BM25, RRF, cross-encoder"]
        GATE{"Best re-rank<br/>score at least 1.5?"}
        LLM["Grounded answer<br/>Llama 3.2 3B via Ollama<br/>or any OpenAI-compatible API"]
        CIT["Citations<br/>[n] to source and page"]
        TTS["Text to speech<br/>Piper, per sentence"]
    end

    subgraph Index["data/live_index (written by rebuilds, not in git)<br/>or data/index (committed starting index)"]
        CH["chunks.jsonl<br/>36 parsed chunks"]
        FX["faiss.index<br/>384-dim bge-small vectors"]
    end

    KB --> DOC
    DOC --> UP["data/uploads<br/>(not in git)"]
    UP --> CH
    MIC --> WS
    MIC --> AUD
    TXT --> WS
    WS --> STT
    AUD --> STT
    ASK --> RW
    STT --> RW --> RET
    CH --> RET
    FX --> RET
    RET --> GATE
    GATE -- "no" --> NF["I could not find that in the documents."]
    GATE -- "yes" --> LLM --> CIT --> TTS --> PLAY
    NF --> TTS
```

## 2. Ingestion: from documents to the index

Run with `vra ingest` (or `POST /ingest`, which the Knowledge base panel calls; the Docker build runs `vra ingest` too). It rebuilds the whole index from the sample documents in `data/docs` and the documents added from the web page in `data/uploads`, and writes it to `data/live_index`. A file that cannot be read is skipped with a reason and the rest are still built. If two files have the same name (case ignored), the sample is kept and the other is skipped.

```mermaid
flowchart TD
    D["data/docs<br/>2 PDFs, 2 Markdown, 1 text file<br/>+ data/uploads (added from the page)"] --> L["ingest/loader.py<br/>PDF: one document per page (pypdf)<br/>Markdown as is; PDF and text get<br/>heading-like lines promoted to headings"]
    L --> C["ingest/chunking.py<br/>LlamaIndex MarkdownNodeParser: one chunk per heading<br/>sections over about 500 tokens split with 50 overlap<br/>document title and heading repeated in every piece"]
    C --> M["Each chunk keeps<br/>chunk_id, source, page, section, text"]
    M --> E["retrieval/embeddings.py<br/>bge-small-en-v1.5, normalised vectors"]
    E --> F["retrieval/vectorstore.py<br/>FAISS IndexFlatIP (exact cosine)<br/>or Pinecone when a key is set"]
    M --> J["data/live_index/chunks.jsonl"]
    F --> X["data/live_index/faiss.index + faiss_ids.json"]
    J --> B["BM25 is rebuilt from chunks.jsonl<br/>when the server loads (under 1 s)"]
    M --> MF["data/live_index/manifest.json<br/>counts, model, dimension, build time,<br/>per-file SHA-256, skipped files"]
```

## 3. One voice question, step by step (streamed reply)

```mermaid
sequenceDiagram
    autonumber
    participant U as User
    participant P as Web page
    participant S as FastAPI /ws/voice
    participant W as Whisper
    participant R as Retriever
    participant G as LLM
    participant T as Piper

    U->>P: Tap microphone, speak, Stop and send
    P->>P: Check length and loudness, resample to 16 kHz WAV
    P->>S: Binary WAV message
    S->>W: Transcribe (VAD removes silence)
    W-->>S: Transcript
    S-->>P: transcript
    S->>R: Clean query, then FAISS + BM25, RRF, re-rank top 20
    R-->>S: Top 5 passages with scores
    alt Best re-rank score below 1.5
        S-->>P: Not-found sentence (LLM skipped)
    else Evidence is strong
        S->>G: System rules + few-shot + top 3 passages + question
        loop Each finished sentence while the model streams
            G-->>S: Tokens
            S->>T: Sentence without citations
            T-->>S: WAV
            S-->>P: sentence text, then WAV frame (playback starts)
        end
    end
    S-->>P: result: answer, citations, passages, timings
    P-->>U: Spoken answer, sources, scores, time per stage
```

"Single reply" mode sends the same WAV to `POST /ask/audio`, which runs the same pipeline and returns one JSON response with the whole reply as one WAV.

## 4. How "not found" is decided

Search always runs. "Not found" means the best evidence was too weak, not that search was skipped.

```mermaid
flowchart TD
    Q["Question"] --> S["Search runs every time<br/>FAISS + BM25, RRF, cross-encoder"]
    S --> G1{"Best re-rank score<br/>at least 1.5?"}
    G1 -- "no" --> NF1["Not found, LLM skipped<br/>(fast, about 1.5 s)"]
    G1 -- "yes" --> LLM["LLM answers from the top 3 passages only"]
    LLM --> G2{"Did the model reply<br/>with the not-found sentence?"}
    G2 -- "yes" --> NF2["Not found"]
    G2 -- "no" --> A["Answer with citations"]
```

On the 35-question golden set the first gate classifies 0.886 of the questions correctly (31 of 35). It lets three of the five unanswerable questions through (u01, u03, u04); those are left to the model, which declined all five unanswerable questions in the last answer evaluation (run before the title-line change). Its one real miss is "How can I get coverage for sewer backup?": search ranks the right page first, but the page is mostly a list of exclusions, so the re-ranker scores it low.

## 5. The parsed documents (`data/index` and `data/live_index`)

Two folders hold the same set of files. `data/index` is committed: a read-only starting index of the sample documents only (setting `paths.seed_index_dir`). `data/live_index` (setting `paths.index_dir`) is written by every rebuild, whether from `vra ingest`, the web page or the Docker build, and is git-ignored because after an upload it holds the text of uploaded documents. The server reads `data/index` until the first rebuild creates a live index, then reads `data/live_index` (`PathSettings.active_index_dir()` picks which one).

| File | What it holds |
| --- | --- |
| `chunks.jsonl` | One JSON object per chunk: `chunk_id` (`source:page:n`), `text` (first line "Title > Section", then the body), `source`, `page` (PDFs only), `section`. This is exactly the text that search and the model see. |
| `faiss.index` | The chunk vectors (36 in the committed index) (384 dimensions, normalised) in an exact inner-product index. |
| `faiss_ids.json` | Maps FAISS row numbers back to `chunk_id`. |
| `manifest.json` | Documents read, sources, chunk count, largest chunk, embedding model, dimension, vector store and build time. |

The source documents in `data/docs` describe two fictional companies written for this project (see [DATA_SOURCES.md](DATA_SOURCES.md)). Chunk text starts with the document title: the first Markdown heading of the file's first page, otherwise the file name without extension and underscores. The first line is `Title > Section`; it is just the title when the section is the title's own, and just the section when there is no title. The line counts toward `chunk_tokens`. Rebuild the index after changing the documents with `vra ingest`.

To refresh the committed starting index after changing the samples or the chunking, run `vra ingest` with `VRA_PATHS__INDEX_DIR=data/index` and `VRA_PATHS__UPLOADS_DIR` pointing at an empty folder, so no uploads go in.

## 6. Knowledge base: add, delete and rebuild

The Knowledge base panel in `web/index.html` lets a user add and remove documents. The code is in `ingest/documents.py` (checks, save, delete, status), `ingest/build.py` (rebuild), `api/services.py` (locks) and `api/middleware.py` (security).

```mermaid
flowchart TD
    P["Knowledge base panel<br/>drop or choose files"] --> G["DocumentGuardMiddleware<br/>before the body is read:<br/>other site 403, other machine without token 403, token 401,<br/>no Content-Length 411, too large 413"]
    G --> U["POST /documents<br/>each file checked on its own"]
    U --> K["ingest/documents.py<br/>safe name, type, size, real PDF,<br/>UTF-8 text, parse and chunk<br/>from a hidden temporary file"]
    K -- "refused" --> R["Result for that file:<br/>code and reason"]
    K -- "at least one chunk" --> S["data/uploads/name"]
    S --> I["POST /ingest<br/>called by the page when a file was saved"]
    I --> B{"Library lock free?"}
    B -- "no" --> BUSY["409 busy"]
    B -- "yes" --> ST["Build in a staging folder<br/>samples + uploads, embed, FAISS, chunks, manifest"]
    ST --> SW["Swap into data/live_index under the pipeline lock<br/>backup first, restore if the swap fails"]
    SW --> RL["Pipeline dropped;<br/>the next question loads the new index"]
    SW --> PC["Pinecone only: delete stale ids<br/>after the swap"]
```

- **Saving is separate from indexing.** `POST /documents` and `DELETE /documents/{name}` change files only. `POST /ingest` rebuilds the index. The page calls it right after a successful upload or delete.
- **Checks before saving.** The name is cleaned (folder part dropped, unusual characters replaced, Windows device names and unsupported extensions refused). The file must not be empty or over `api.max_document_mb`, a PDF must have a PDF header, and text must be UTF-8. The file is then parsed and chunked exactly as the index will do it; a file that gives no chunk (for example a scanned PDF) is refused with `no_text`.
- **One change at a time.** A single library lock covers a rebuild, an upload and a delete. A rebuild that finds the lock taken gets 409 `busy` at once; an upload or delete waits up to 5 seconds first.
- **Questions keep working during a rebuild.** The new index is built in a staging folder, so questions are answered from the old index until the swap. The staging and backup folders are `data/.live_index-staging` and `data/.live_index-backup`. The swap holds the pipeline lock, copies the live files to a backup first and puts them back if any move fails. After the swap the pipeline is dropped and reloads on the next question. With Pinecone, ids that no longer exist are deleted only after the swap succeeded.
- **Status of each document.** `GET /documents` compares each file on disk with `manifest.json` (SHA-256 per file): `indexed`, `new`, `changed`, `skipped` (reason shown), `removed` (deleted from disk, still in the index until the next rebuild).
- **Sample documents are read-only here.** They cannot be deleted (403), and an upload with a sample's name is refused (409 `sample_name`).

Security. With no admin token, `POST /documents`, `DELETE /documents/{name}` and `POST /ingest` are accepted only when the request comes directly from the server's own computer: a loopback address with no `Forwarded`, `X-Forwarded-For` or `X-Real-IP` header. Any other machine, or any request through a proxy, gets 403 with a message telling the admin to set `VRA_API__ADMIN_TOKEN`. Reading the list and asking questions are not affected. In Docker, requests from the host reach the container from a bridge address, not loopback, so uploads in Docker need the token. When `VRA_API__ADMIN_TOKEN` is set, any machine can change documents by sending the header `X-Admin-Token`; the page then asks for the token and keeps it in `sessionStorage` (one browser tab). `DocumentGuardMiddleware` runs before the request body is read, so a refused upload is never received: it refuses a change sent from another website's page (an `Origin` that is not this host or listed in `api.cors_origins`) with 403, refuses a tokenless change from another machine with 403, checks the token (401), and for uploads requires `Content-Length` (411) within the limit (413). Set a token whenever documents must be changed from another machine.

Evaluation of added documents. A second golden set, `eval/questions_added_docs.jsonl` (16 answerable and 3 not answerable questions), is written against two synthetic test documents in `eval/added_docs/`: a travel cover Markdown file and a 6-page bicycle insurance PDF. The functional test `tests/functional/test_added_documents_real.py` runs the whole cycle on a temporary copy: it checks that the base golden set meets its baseline and finds no added content, adds both documents and rebuilds, checks that the base set is unchanged and the new questions are found, then deletes both documents, rebuilds and checks that no chunk of them remains and the base results equal the first run. Details and numbers are in [TECHNICAL_REFERENCE.md](TECHNICAL_REFERENCE.md#evaluation).

## 7. Module map

| Stage | Module | Main class or function |
| --- | --- | --- |
| Settings | `configs/settings.py`, `configs/default.yaml` | `Settings`; override with `VRA_<GROUP>__<FIELD>` |
| Loading | `ingest/loader.py` | `load_documents()` |
| Chunking | `ingest/chunking.py` | `chunk_documents()` |
| Index build | `ingest/build.py` | `build_index()` (samples and uploads, staging folder, locked swap) |
| Knowledge base files | `ingest/documents.py` | `save_upload()`, `delete_upload()`, `list_documents()`, `DocumentError` |
| Embeddings | `retrieval/embeddings.py` | `SentenceTransformerEncoder` |
| Vector store | `retrieval/vectorstore.py` | `FaissStore`, `PineconeStore` |
| Keyword search | `retrieval/bm25.py` | `BM25Index` |
| Fusion | `retrieval/fusion.py` | `reciprocal_rank_fusion()` |
| Re-ranking | `retrieval/rerank.py` | `CrossEncoderReranker` |
| Retrieval | `retrieval/retriever.py` | `HybridRetriever.retrieve()` |
| Query clean-up | `rag/rewrite.py` | `prepare_query()` |
| Prompts | `rag/prompts.py` | `build_answer_messages()` |
| LLM clients | `rag/llm.py` | `OllamaClient`, `OpenAICompatClient` |
| Citations and not-found | `rag/citations.py` | `evidence_is_weak()`, `resolve_citations()` |
| Sentence streaming | `rag/sentences.py` | `SentenceSplitterStream` |
| Pipeline | `rag/pipeline.py` | `AnswerPipeline.stream_answer()` |
| Speech | `voice/stt.py`, `voice/tts.py` | `WhisperSTT`, `PiperTTS` |
| API | `api/main.py`, `api/routes.py` | `create_app()`, `/ask`, `/ask/audio`, `/ws/voice`, `/client-log`, `/documents`, `/ingest` |
| Library lock and index swap | `api/services.py` | `Services.ingest()`, `upload_documents()`, `delete_document()` |
| Change guard | `api/middleware.py` | `DocumentGuardMiddleware` |
| Web page | `web/index.html` | Recorder, playback, results, Knowledge base panel |
| Evaluation | `eval/` | `retrieval_eval`, `answer_eval`, `gate`, `report` |

## 8. Why each design choice

| Choice | Reason |
| --- | --- |
| Heading-based chunks, about 500 tokens, 50 overlap, title line first | One topic per chunk; overlap keeps boundary facts whole; "Title > Section" repeated so each chunk stands alone and names its document |
| Live index in a git-ignored folder, committed starting index | Uploaded text never reaches git; a fresh clone still answers from the sample index until the first rebuild |
| bge-small-en-v1.5 | Small (384 dimensions), strong retrieval quality, fast on a CPU; query instruction prefix on queries only |
| Normalised vectors and FAISS flat index | Inner product equals cosine; exact search is under a millisecond at this size |
| BM25 next to dense search | Catches exact words such as fee names, amounts and form numbers that embeddings blur |
| Reciprocal rank fusion, k = 60 | Uses ranks only, so dense and BM25 scores never need calibrating |
| Cross-encoder re-ranker on the top 20 | Reads question and passage together; lifted Recall@5 to 1.000 and MRR to 0.975 |
| Evidence gate on the re-rank score | Weak evidence never reaches the model: no invented answers, no wasted model call |
| Numbered citations | Small models copy [1] reliably but mangle file names; code maps numbers to source and page |
| Few-shot with fictional examples | Teaches the citation format and the exact not-found reply without leaking facts |
| Sentence-by-sentence speech over a WebSocket | The user hears the first sentence while the model is still writing |
| Check an upload by parsing it before saving | A file that would break the build or add nothing is refused at once with a reason, not found later as a silent gap |
| Build in a staging folder, swap under a lock | A failed or slow rebuild never leaves a half-written index, and questions are answered from the old index meanwhile |
| One lock for upload, delete and rebuild | The files and the index never change under each other; a second change is told it is busy |
| Guard middleware before the body is read | A forbidden or oversized upload is refused without being received; without a token, changes are accepted only from this computer; an optional admin token opens them to other machines |
| Local models with a hosted switch | Runs free on a CPU laptop; one setting moves the LLM to a hosted API for the cloud |
