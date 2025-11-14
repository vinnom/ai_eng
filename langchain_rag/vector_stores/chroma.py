from langchain_community.vectorstores import Chroma

from .base import VectorStore


class ChromaStore(VectorStore):
    def __init__(self):
        self.db = None

    def setup(self, docs, embedding):
        self.db = Chroma.from_documents(documents=docs, embedding=embedding)

    def search(
        self, query: str, k: int = 2, metadata_filter: dict | None = None
    ) -> list:
        if not self.db:
            raise ValueError("ChromaDB not set up. Call setup() first.")
        return self.db.similarity_search(query=query, k=k, filter=metadata_filter)
