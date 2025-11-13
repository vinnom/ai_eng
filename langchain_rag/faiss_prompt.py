import faiss
from langchain_community.vectorstores import FAISS

from langchain_rag.objects import get_object


def faiss_prompt():
    obj = get_object()
    faiss.IndexHNSWFlat(obj["dimension"], 32)
    faiss_db = FAISS.from_documents(documents=obj["docs"], embedding=obj["ai_embeddings"])

    question = "como peço minhas férias?"
    response = faiss_db.similarity_search(question, k=2)
    print(f"Pergunta: {question}")
    print(f"Documentos mais relevantes (FAISS):")
    for doc in response:
        print(f"\n\t-> {doc.page_content}")
        print(f"\n\t\t-> {doc.metadata}")