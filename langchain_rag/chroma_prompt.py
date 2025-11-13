from langchain_community.vectorstores import Chroma

from langchain_rag.objects import get_object


def setup_chroma_db():
    obj = get_object()
    return Chroma.from_documents(documents=obj["docs"], embedding=obj["ai_embeddings"])


def get_chroma_response(
    chroma_db: Chroma,
    question: str,
    k: int = 2,
    metadata_filter: dict[str, str] | None = None,
):
    return chroma_db.similarity_search(query=question, k=k, filter=metadata_filter)


def chroma_prompt():
    chroma_db = setup_chroma_db()

    question = "como peço minhas férias?"
    response = get_chroma_response(chroma_db, question)

    print(f"Pergunta: {question}")
    print(f"Documentos mais relevantes (Chroma):")
    for doc in response:
        print(f"\n\t-> {doc.page_content}")
        print(f"\n\t\t-> {doc.metadata}")


def chroma_prompt_filter():
    chroma_db = setup_chroma_db()

    question = "quais as regras da empresa?"
    response = get_chroma_response(
        chroma_db, question, metadata_filter={"tipo": "política"}
    )

    print(f"\n-> Pergunta: {question}")
    print(f"\n-> Documentos mais relevantes (Chroma Metadata):")
    for doc in response:
        print(f"\n\t-> {doc.page_content}")
        print(
            f"\n\t\t-> departamentos: {doc.metadata['departamento']}, tipo: {doc.metadata['tipo']}"
        )
