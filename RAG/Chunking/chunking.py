"""Chunk LangChain documents for semantic retrieval."""

from __future__ import annotations

from langchain_text_splitters import RecursiveCharacterTextSplitter


def create_chunks(documents):
    """Split non-empty documents into 500-character chunks with 50 overlap.

    Metadata such as ``source``, ``source_filename``, and ``page_number`` is
    copied to every chunk. ``start_index`` is added when supported. Chunk size
    and overlap are useful starting values, not universal requirements.
    """
    if documents is None:
        raise ValueError("documents must be an iterable of LangChain documents, not None")

    non_empty_documents = [
        document
        for document in documents
        if getattr(document, "page_content", "") and document.page_content.strip()
    ]
    if not non_empty_documents:
        return []

    splitter = RecursiveCharacterTextSplitter(
        separators=["\n\n", "\n", ".", "?", "!", ",", " ", ""],
        chunk_size=500,
        chunk_overlap=50,
        add_start_index=True,
    )
    return [
        chunk
        for chunk in splitter.split_documents(non_empty_documents)
        if chunk.page_content and chunk.page_content.strip()
    ]
