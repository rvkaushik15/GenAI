"""Local Hugging Face embeddings and FAISS vector-store helpers."""

from __future__ import annotations

from pathlib import Path


MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
EMBEDDING_DIMENSION = 384


def create_embeddings():
    """Create normalized local embeddings from the 384-dimension MiniLM model.

    Normalization makes FAISS's default squared-L2 ranking cosine-equivalent:
    smaller distances correspond to more similar passages. The first use may
    download the public model files from Hugging Face.
    """
    try:
        from langchain_huggingface import HuggingFaceEmbeddings

        embeddings = HuggingFaceEmbeddings(
            model_name=MODEL_NAME,
            encode_kwargs={"normalize_embeddings": True},
        )
        dimension = embeddings.client.get_sentence_embedding_dimension()
    except Exception as error:
        raise RuntimeError(
            "Could not initialize the local embedding model. Install the project "
            "requirements and ensure the model can be downloaded or is cached."
        ) from error

    if dimension != EMBEDDING_DIMENSION:
        raise RuntimeError(
            f"Expected {EMBEDDING_DIMENSION}-dimension embeddings, received {dimension}."
        )
    return embeddings


def create_vector_db(chunks, embeddings):
    """Index chunks once with FAISS; FAISS embeds documents exactly once here."""
    if not chunks:
        raise ValueError("Cannot create a vector database from an empty chunk list.")
    if any(not getattr(chunk, "page_content", "").strip() for chunk in chunks):
        raise ValueError("Chunks must contain non-empty page_content.")
    if embeddings is None:
        raise ValueError("An embedding model is required to create the vector database.")

    try:
        from langchain_community.vectorstores import FAISS

        vector_db = FAISS.from_documents(documents=chunks, embedding=embeddings)
    except ImportError as error:
        raise RuntimeError(
            "FAISS is unavailable. Install a compatible faiss-cpu package from requirements.txt."
        ) from error

    if vector_db.index.ntotal != len(chunks):
        raise RuntimeError("FAISS vector count does not match the number of chunks.")
    return vector_db


def save_vector_db(vector_db, folder_path: str | Path) -> None:
    """Save a locally created FAISS index and its metadata to ``folder_path``."""
    if vector_db is None:
        raise ValueError("vector_db is required.")
    vector_db.save_local(str(Path(folder_path)))


def load_vector_db(folder_path: str | Path, embeddings, *, trusted: bool = False):
    """Load a trusted locally generated FAISS index.

    FAISS metadata uses pickle internally. Never set ``trusted=True`` for an
    index received from someone else or downloaded from the internet.
    """
    if not trusted:
        raise ValueError(
            "Refusing to deserialize an untrusted FAISS index. Pass trusted=True "
            "only for an index you generated locally."
        )
    try:
        from langchain_community.vectorstores import FAISS

        return FAISS.load_local(
            str(Path(folder_path)), embeddings, allow_dangerous_deserialization=True
        )
    except ImportError as error:
        raise RuntimeError(
            "FAISS is unavailable. Install a compatible faiss-cpu package from requirements.txt."
        ) from error
