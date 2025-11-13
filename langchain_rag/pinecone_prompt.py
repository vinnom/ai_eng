import os

from langchain_pinecone import Pinecone
from pinecone import Pinecone as PineconeClient, ServerlessSpec

from langchain_rag.objects import get_object


def setup_pinecone_db():
    obj = get_object()
    index_name = "lagchain-rag001"
    pinecone_client = PineconeClient(api_key=os.getenv("PINECONE_API_KEY"))
    spec = ServerlessSpec(cloud="aws", region="us-east-1")

    if not pinecone_client.has_index(index_name):
        pinecone_client.create_index(
            name=index_name, dimension=obj["dimension"], metric="cosine", spec=spec
        )
        print(f"índice '{index_name}' criado no pinecone!")

        pinecone_db = Pinecone.from_documents(
            documents=obj["docs"], embedding=obj["ai_embeddings"], index_name=index_name
        )
    else:
        pinecone_db = Pinecone.from_existing_index(
            index_name=index_name, embedding=obj["ai_embeddings"]
        )

    return pinecone_db


def get_pinecone_response(
    pinecone_db: Pinecone,
    question: str,
    k: int = 2,
    metadata_filter: dict[str, str] | None = None,
):
    return pinecone_db.similarity_search(question, k=k, filter=metadata_filter)


def pinecone_prompt():
    pinecone_db = setup_pinecone_db()

    if pinecone_db:
        question = "como configuro a vpn?"
        response = get_pinecone_response(pinecone_db, question)

        print(f"Pergunta: {question}")
        print(f"Documentos mais relevantes (Pinecone):")
        for doc in response:
            print(f"\n\t-> {doc.page_content}")
            print(f"\n\t\t-> {doc.metadata}")


def pinecone_prompt_filter():
    pinecone_db = setup_pinecone_db()

    if pinecone_db:
        question = "informação sobre regras"
        metadata_filter = {"tipo": "política"}
        response = get_pinecone_response(
            pinecone_db, question, metadata_filter=metadata_filter
        )

        print(f"Pergunta: {question} com filtro {metadata_filter["tipo"]}")
        print(f"Documentos mais relevantes (Pinecone Metadata):")
        for doc in response:
            print(f"\n\t-> {doc.page_content}")
            print(f"\n\t\t-> tipo: {doc.metadata["tipo"]}")
