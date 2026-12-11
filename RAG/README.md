# Local PDF Retrieval RAG

This project is a beginner-friendly implementation of the retrieval half of a
Retrieval-Augmented Generation (RAG) system. It loads a local PDF, applies
minimal text normalization, splits it into chunks, creates local Hugging Face
embeddings, indexes them with FAISS, and retrieves the most relevant chunks for
multiple user queries.

It does **not** generate an answer with an LLM yet. Retrieved passages are the
output and can later become context for an answer-generation component.

## Retrieval architecture

```text
PDF Loader -> Text Normalization -> Chunking -> Embeddings -> FAISS Index
                                                             |
User Query -> Query Embedding -> Similarity Search ---------+
```

Indexing happens once for a selected PDF. Entering another query reuses the
existing FAISS index rather than embedding the document again.

## Project layout

```text
RAG/
├── DocumentLoader/          # PyPDFLoader wrapper and jd.pdf
├── Text_Normalization/      # TextCleaning examples and NLP learning notebooks
│   └── NLP/
│       ├── stemming/
│       └── Lemmatization/
├── Chunking/                # Recursive chunking helper and examples
├── Embeddings/              # MiniLM embeddings, FAISS, and ML vectorization lab
├── Retrieval/ML-Intro.pdf   # second sample PDF
├── tests/                   # unit and model-dependent integration tests
├── retrieval.ipynb          # authoritative retrieval notebook
├── requirements.txt
└── .gitignore
```

## Modules

- `DocumentLoader.pdf_loader.load_pdf(path)` validates and loads a text-based
  PDF with source filename, zero-based page, and human-readable page metadata.
  A scanned PDF with no text returns an empty list and advises that OCR may be
  needed.
- `Text_Normalization.instance.TextCleaning` contains individual learning
  operations. `normalize_for_retrieval()` only normalizes whitespace so it
  keeps code-like and technical text intact.
- `Chunking.chunking.create_chunks(documents)` uses
  `RecursiveCharacterTextSplitter` with a 500-character chunk size, a
  50-character overlap, and source-aware metadata.
- `Embeddings.embeddings.create_embeddings()` initializes
  `sentence-transformers/all-MiniLM-L6-v2`, a local 384-dimension model.
- `Embeddings.embeddings.create_vector_db(chunks, embeddings)` builds the
  local FAISS index. Normalized vectors make its squared-L2 ranking
  cosine-equivalent; a lower returned distance is more similar, not a percent.

## Setup

Use a fresh virtual environment with Python 3.11 or 3.12. These versions are
recommended for reliable `faiss-cpu` wheels on Windows. The workspace used to
prepare this project runs Python 3.15, for which FAISS was unavailable, so the
model-dependent checks could not run there.

```powershell
cd RAG
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m ipykernel install --user --name rag-local --display-name "Python (rag-local)"
```

Open `retrieval.ipynb` with the `Python (rag-local)` kernel and run its
non-interactive cells top to bottom. The first embedding-model initialization
may download the public model once; later runs use its local cache.

## Running retrieval

1. In **Stage 1**, select either `DocumentLoader/jd.pdf` or
   `Retrieval/ML-Intro.pdf`.
2. Run stages 1–5. Confirm that indexed vector count equals chunk count and
   that the vector dimension is 384.
3. Run the last cell to enter questions. Type `exit` to stop.

Example queries:

```text
What are the technical skills required?
What is machine learning?
Explain the main topic of the document.
```

Each result displays its source file, human-readable page, text, and squared-L2
distance. A smaller distance is a closer semantic match; no fabricated
similarity percentage is shown. Fewer than the requested number of chunks are
returned when the index is smaller.

## Embeddings and FAISS

An embedding maps text to a dense numeric vector where related meanings tend to
be near one another. MiniLM produces 384 values per chunk. FAISS stores those
vectors efficiently and finds nearby query vectors. The project normalizes both
document and query vectors, so FAISS's default squared-L2 ordering matches
cosine-similarity ordering.

`save_vector_db()` can save an index locally. `load_vector_db()` requires
`trusted=True` because FAISS metadata deserialization uses pickle. Never load
an index from an untrusted source.

## Tests

Run lightweight tests from `RAG`:

```powershell
pytest -m "not integration"
```

After installing FAISS and allowing the MiniLM model download, run the complete
suite:

```powershell
pytest
```

The integration tests exercise both included PDFs, vector dimension/count,
query search, consecutive searches, and local FAISS save/load. They are marked
`integration` so basic file, normalization, and chunking checks remain fast and
offline-friendly.

## Limitations and next steps

- Image-only/scanned PDFs need OCR, which is intentionally not included.
- Retrieval quality depends on document text, chunking choices, and embedding
  model suitability; the 500/50 settings are starting points.
- The project has no LLM answer generation, citations formatter, reranker, or
  web/database connector.
- A future step can send retrieved chunks to an LLM while preserving the source
  metadata shown here.
