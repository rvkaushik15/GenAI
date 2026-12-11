"""Fast tests that do not download an embedding model or require FAISS."""

from pathlib import Path
import sys

import pytest
from langchain_core.documents import Document


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from Chunking.chunking import create_chunks
from DocumentLoader.pdf_loader import load_pdf
from Embeddings.embeddings import create_vector_db
from Text_Normalization.instance import TextCleaning


@pytest.mark.parametrize(
    "relative_pdf", ["DocumentLoader/jd.pdf", "Retrieval/ML-Intro.pdf"]
)
def test_included_pdfs_load_with_page_metadata(relative_pdf):
    documents = load_pdf(PROJECT_ROOT / relative_pdf)

    assert documents
    assert all(document.page_content.strip() for document in documents)
    assert all(document.metadata["source_filename"] == Path(relative_pdf).name for document in documents)
    assert all(document.metadata["page_number"] >= 1 for document in documents)


def test_missing_pdf_has_clear_error():
    with pytest.raises(FileNotFoundError, match="not found"):
        load_pdf(PROJECT_ROOT / "does-not-exist.pdf")


def test_invalid_pdf_has_clear_error():
    invalid_pdf = PROJECT_ROOT / "tests" / "fixtures" / "not_a_pdf.pdf"
    with pytest.raises(ValueError, match="valid PDF"):
        load_pdf(invalid_pdf)


def test_minimal_normalization_preserves_paragraphs_and_technical_text():
    text = "C++  and C#/.NET support AI/ML.\n\nVisit https://example.com/a?x=1 — keep Unicode."
    cleaned = TextCleaning(text).normalize_for_retrieval()

    assert "\n\n" in cleaned
    assert "C++" in cleaned
    assert "C#/.NET" in cleaned
    assert "AI/ML" in cleaned
    assert "https://example.com/a?x=1" in cleaned
    assert "Unicode" in cleaned


def test_duplicate_sentence_removal_is_ordered_and_does_not_split_commas():
    cleaned = TextCleaning("First sentence, with a comma. First sentence, with a comma. Last one!")
    assert cleaned.remove_duplicate_sentences() == "First sentence, with a comma. Last one!"


def test_chunking_preserves_metadata_and_removes_empty_documents():
    document = Document(
        page_content="Useful text. " * 100,
        metadata={"source_filename": "example.pdf", "page_number": 2},
    )
    chunks = create_chunks([Document(page_content="   "), document])

    assert chunks
    assert all(chunk.page_content.strip() for chunk in chunks)
    assert all(chunk.metadata["source_filename"] == "example.pdf" for chunk in chunks)
    assert all(chunk.metadata["page_number"] == 2 for chunk in chunks)
    assert all("start_index" in chunk.metadata for chunk in chunks)


def test_empty_documents_do_not_produce_chunks_or_an_index():
    assert create_chunks([]) == []
    with pytest.raises(ValueError, match="empty chunk list"):
        create_vector_db([], embeddings=None)
