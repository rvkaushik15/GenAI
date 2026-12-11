from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS


def create_embeddings():
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    return embeddings


def create_vector_db(chunks, embeddings):
    vectordatabase = FAISS.from_documents(
        documents=chunks,
        embedding=embeddings
    )

    return vectordatabase