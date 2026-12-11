"""Model-dependent integration tests, intentionally separate from unit tests."""

from importlib.util import find_spec
from pathlib import Path
import sys

import pytest


if find_spec("faiss") is None:
    pytest.skip("faiss-cpu is not installed in this Python environment", allow_module_level=True)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from Chunking.chunking import create_chunks
from DocumentLoader.pdf_loader import load_pdf
from Embeddings.embeddings import (
    EMBEDDING_DIMENSION,
    create_embeddings,
    create_vector_db,
    load_vector_db,
    save_vector_db,
)


@pytest.fixture(scope="module")
def embeddings():
    return create_embeddings()


@pytest.mark.integration
@pytest.mark.parametrize(
    ("relative_pdf", "query"),
    [
        ("DocumentLoader/jd.pdf", "What technical skills are required?"),
        ("Retrieval/ML-Intro.pdf", "What is machine learning?"),
    ],
)
def test_pdf_can_be_indexed_and_searched(relative_pdf, query, embeddings):
    chunks = create_chunks(load_pdf(PROJECT_ROOT / relative_pdf))
    vector_db = create_vector_db(chunks, embeddings)

    assert len(embeddings.embed_query(query)) == EMBEDDING_DIMENSION
    assert vector_db.index.d == EMBEDDING_DIMENSION
    assert vector_db.index.ntotal == len(chunks)

    first_results = vector_db.similarity_search_with_score(query, k=min(3, len(chunks)))
    second_results = vector_db.similarity_search_with_score("Give the main topic", k=1)
    assert first_results
    assert second_results
    assert all(result.page_content.strip() for result, _ in first_results)
    assert all("source_filename" in result.metadata for result, _ in first_results)


@pytest.mark.integration
def test_local_faiss_save_and_trusted_load(tmp_path, embeddings):
    chunks = create_chunks(load_pdf(PROJECT_ROOT / "DocumentLoader/jd.pdf"))
    vector_db = create_vector_db(chunks, embeddings)
    index_path = tmp_path / "faiss_index"

    save_vector_db(vector_db, index_path)
    loaded_vector_db = load_vector_db(index_path, embeddings, trusted=True)

    assert loaded_vector_db.index.ntotal == vector_db.index.ntotal
    assert loaded_vector_db.similarity_search("technical skills", k=1)


@pytest.mark.integration
def test_untrusted_faiss_load_is_refused(tmp_path, embeddings):
    with pytest.raises(ValueError, match="untrusted"):
        load_vector_db(tmp_path / "unknown-index", embeddings, trusted=False)
