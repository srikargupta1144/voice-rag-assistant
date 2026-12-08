"""
File: ingest/chunking.py

Description:
    Heading-aware chunking: one chunk per Markdown section; long sections are split with
    overlap. Every chunk starts with its document title and section heading
    ("Title > Section"), so a passage that never names its document can still be found by
    a question that does (for example "the Acme bicycle premium").

    Token counts use count_tokens(), a word-and-punctuation approximation of subword tokens.
    It avoids downloading a tokenizer at ingest time and is within about 20 percent of the
    bge WordPiece count on English prose, which is close enough for a ~500 token budget.

Flow:
    ingest.build.build_index()
        -> chunk_documents(documents, chunk_tokens, overlap_tokens)
            -> _document_titles(documents)                     # first heading, else file name
            -> MarkdownNodeParser.get_nodes_from_documents()   # split at every heading
            -> _section_title(node)                            # nearest heading text
            -> SentenceSplitter.split_text()                   # only sections > chunk_tokens
        -> list[common.types.Chunk] with {source, page, section}

Libraries used:
    re - standard library; token and heading regular expressions
    collections.abc - standard library; Sequence type hint
    llama_index.core - third party; Document, MarkdownNodeParser and SentenceSplitter
    pathlib - standard library; file name stem when a document has no heading
    common.types - project; Chunk record

Created by: Srikar Gupta
Created date: 2026-11-18
Updated by: Srikar Gupta
Updated date: 2026-12-08

Change log:
    2026-11-18  Srikar Gupta  First version.
    2026-11-26  Srikar Gupta  File header and function comments in the standard format.
    2026-12-08  Srikar Gupta  Chunks start with the document title ("Title > Section"); this
                              lifted added-document Recall@5 from 0.875 to 1.000.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from pathlib import Path

from llama_index.core import Document
from llama_index.core.node_parser import MarkdownNodeParser, SentenceSplitter

from common.types import Chunk

_TOKEN = re.compile(r"\w+|[^\w\s]")
_HEADING = re.compile(r"^\s*#{1,6}\s+(.*)$")
_FIRST_HEADING = re.compile(r"^\s*#{1,6}\s+(.+?)\s*$", re.M)


def tokenize(text: str) -> list[str]:
    """
    Function name: tokenize
    Purpose: Split text into word and punctuation tokens, which are the unit used for
             chunk_tokens and overlap_tokens.
    Parameters:
        text (str): text to split
    Returns:
        list[str]: the word and punctuation tokens in order
    """
    return _TOKEN.findall(text)


def count_tokens(text: str) -> int:
    """
    Function name: count_tokens
    Purpose: Return the approximate token count of text.
    Parameters:
        text (str): text to count
    Returns:
        int: number of word and punctuation tokens
    """
    return len(tokenize(text))


def chunk_documents(
    documents: Sequence[Document], chunk_tokens: int = 500, overlap_tokens: int = 50
) -> list[Chunk]:
    """
    Function name: chunk_documents
    Purpose: Split documents into heading-scoped chunks no longer than about chunk_tokens.
             Every chunk starts with "Title > Section" (or just one of them when they are
             the same or one is missing), and chunk ids have the form "source:page:n".
    Parameters:
        documents (Sequence[Document]): Markdown documents with source and page metadata
        chunk_tokens (int): largest section size kept whole; longer sections are split
        overlap_tokens (int): tokens shared between neighbouring pieces of a long section;
                              must be smaller than chunk_tokens
    Returns:
        list[Chunk]: chunks in document order; sections with no body text are skipped
    """
    if overlap_tokens >= chunk_tokens:
        raise ValueError("overlap_tokens must be smaller than chunk_tokens")
    md_parser = MarkdownNodeParser(include_metadata=True, include_prev_next_rel=False)
    splitters: dict[int, SentenceSplitter] = {}
    titles = _document_titles(documents)
    chunks: list[Chunk] = []
    counters: dict[tuple[str, int | None], int] = {}
    for node in md_parser.get_nodes_from_documents(list(documents)):
        source = node.metadata.get("source", "unknown")
        page = node.metadata.get("page")
        section = _section_title(node.get_content(), node.metadata.get("header_path", ""))
        body = _strip_heading_line(node.get_content()).strip()
        if not body:
            continue  # heading with no text under it
        # Title and heading are repeated in every piece so each chunk stands on its own;
        # they count toward chunk_tokens, so the body gets what is left.
        label = _label(titles.get(source, ""), section)
        budget = max(chunk_tokens - count_tokens(label), overlap_tokens + 1)
        if count_tokens(body) <= budget:
            pieces = [body]
        else:
            if budget not in splitters:
                splitters[budget] = SentenceSplitter(
                    chunk_size=budget, chunk_overlap=overlap_tokens, tokenizer=tokenize
                )
            pieces = splitters[budget].split_text(body)
        for piece in pieces:
            key = (source, page)
            n = counters.get(key, 0)
            counters[key] = n + 1
            text = f"{label}\n{piece.strip()}" if label else piece.strip()
            chunks.append(
                Chunk(
                    chunk_id=f"{source}:{page or 0}:{n}",
                    text=text,
                    source=source,
                    page=page,
                    section=section,
                )
            )
    return chunks


def _document_titles(documents: Sequence[Document]) -> dict[str, str]:
    """
    Function name: _document_titles
    Purpose: Find one title per source file: the first Markdown heading of its first
             document (page), otherwise the file name without extension and underscores.
    Parameters:
        documents (Sequence[Document]): documents with "source" metadata, in file order
    Returns:
        dict[str, str]: title per source file name
    """
    titles: dict[str, str] = {}
    for doc in documents:
        source = doc.metadata.get("source", "unknown")
        if source in titles:
            continue
        m = _FIRST_HEADING.search(doc.text or "")
        titles[source] = m.group(1) if m else Path(source).stem.replace("_", " ").strip()
    return titles


def _label(title: str, section: str) -> str:
    """
    Function name: _label
    Purpose: Build the first line of a chunk from the document title and section heading.
    Parameters:
        title (str): document title, may be empty
        section (str): section heading, may be empty
    Returns:
        str: "Title > Section"; only one of them when they are equal or one is empty
    """
    if title and section and section != title:
        return f"{title} > {section}"
    return section or title


def _section_title(content: str, header_path: str) -> str:
    """
    Function name: _section_title
    Purpose: Find the heading of a node: its own first-line heading, otherwise the last
             entry of header_path.
    Parameters:
        content (str): node text
        header_path (str): slash-separated parent headings from the Markdown parser
    Returns:
        str: the heading text, or an empty string when there is none
    """
    first = content.lstrip().splitlines()[0] if content.strip() else ""
    m = _HEADING.match(first)
    if m:
        return m.group(1).strip()
    parts = [p for p in header_path.split("/") if p]
    return parts[-1] if parts else ""


def _strip_heading_line(content: str) -> str:
    """
    Function name: _strip_heading_line
    Purpose: Drop the leading Markdown heading line, because it is added back as plain text.
    Parameters:
        content (str): node text
    Returns:
        str: the text without its first line when that line is a heading
    """
    lines = content.lstrip().splitlines()
    if lines and _HEADING.match(lines[0]):
        lines = lines[1:]
    return "\n".join(lines)
