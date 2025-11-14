from langchain_rag.core.data import get_data
from langchain_rag.vector_stores.chroma import ChromaStore
from langchain_rag.vector_stores.faiss import FaissStore
from langchain_rag.vector_stores.pinecone import PineconeStore


def _run_prompt(store, question, k=2, metadata_filter=None, store_name=""):
    obj = get_data()
    store.setup(docs=obj["docs"], embedding=obj["ai_embeddings"])
    response = store.search(query=question, k=k, metadata_filter=metadata_filter)

    print(f"Pergunta: {question}")
    print(f"Documentos mais relevantes ({store_name}):")
    for doc in response:
        print(f"\n\t-> {doc.page_content}")
        print(f"\n\t\t-> {doc.metadata}")


def run_chroma_prompt():
    _run_prompt(ChromaStore(), "como peço minhas férias?", store_name="Chroma")


def run_chroma_filter_prompt():
    _run_prompt(
        ChromaStore(),
        "quais as regras da empresa?",
        metadata_filter={"tipo": "política"},
        store_name="Chroma Metadata",
    )


def run_faiss_prompt():
    _run_prompt(FaissStore(), "como peço minhas férias?", store_name="FAISS")


def run_pinecone_prompt():
    _run_prompt(PineconeStore(), "como configuro a vpn?", store_name="Pinecone")


def run_pinecone_filter_prompt():
    _run_prompt(
        PineconeStore(),
        "informação sobre regras",
        metadata_filter={"tipo": "política"},
        store_name="Pinecone Metadata",
    )
