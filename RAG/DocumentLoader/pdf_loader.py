"""Utilities for loading text-based PDF files into LangChain documents."""

from __future__ import annotations

from pathlib import Path
import warnings

from langchain_community.document_loaders import PyPDFLoader


def load_pdf(file_path: str | Path):
    """Load a text-based PDF while retaining its page-level metadata.

    Scanned PDFs without a text layer return an empty list and emit a warning;
    OCR is intentionally outside the scope of this project.
    """
    path = Path(file_path).expanduser()
    if not path.exists():
        raise FileNotFoundError(f"PDF file was not found: {path}")
    if not path.is_file():
        raise ValueError(f"PDF path must point to a file: {path}")
    if path.suffix.lower() != ".pdf":
        raise ValueError(f"Expected a .pdf file, received: {path.name}")
    if path.stat().st_size == 0:
        raise ValueError(f"PDF file is empty: {path}")

    # This gives a useful message for a renamed file without printing binary data.
    with path.open("rb") as pdf_file:
        header = pdf_file.read(5)
    if header != b"%PDF-":
        raise ValueError(f"File does not appear to be a valid PDF: {path}")

    try:
        loaded_documents = PyPDFLoader(str(path)).load()
    except Exception as error:  # pypdf exposes several version-specific errors.
        message = str(error).lower()
        if "encrypt" in message or "password" in message or "decrypt" in message:
            detail = "The PDF is encrypted or password protected. Remove protection first."
        elif "pdf" in message or "xref" in message or "stream" in message:
            detail = "The PDF is corrupted or cannot be read by pypdf."
        else:
            detail = "The PDF could not be opened or its text could not be extracted."
        raise ValueError(f"{detail} File: {path}") from error

    documents = []
    for document in loaded_documents:
        # Empty pages should not move to chunking/indexing. Pages with useful
        # text retain the loader metadata and receive convenient display fields.
        if not document.page_content or not document.page_content.strip():
            continue
        page = document.metadata.get("page")
        document.metadata.setdefault("source", str(path))
        document.metadata["source_filename"] = path.name
        document.metadata["page_number"] = page + 1 if isinstance(page, int) else None
        documents.append(document)

    if not documents:
        warnings.warn(
            "The PDF contains no extractable text. It may be scanned; OCR may be required.",
            UserWarning,
            stacklevel=2,
        )
    return documents
