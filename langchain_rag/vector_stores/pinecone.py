import os

from langchain_pinecone import Pinecone
from pinecone import Pinecone as PineconeClient, ServerlessSpec

from .base import VectorStore
from ..core.data import get_data


class PineconeStore(VectorStore):
    def __init__(self, index_name="lagchain-rag001"):
        self.db = None
        self.index_name = index_name
        self.pinecone_client = PineconeClient(api_key=os.getenv("PINECONE_API_KEY"))

    def setup(self, docs, embedding):
        spec = ServerlessSpec(cloud="aws", region="us-east-1")
        dimension = get_data()["dimension"]

        if not self.pinecone_client.has_index(self.index_name):
            self.pinecone_client.create_index(
                name=self.index_name, dimension=dimension, metric="cosine", spec=spec
            )
            self.db = Pinecone.from_documents(
                documents=docs, embedding=embedding, index_name=self.index_name
            )
        else:
            self.db = Pinecone.from_existing_index(
                index_name=self.index_name, embedding=embedding
            )

    def search(
        self, query: str, k: int = 2, metadata_filter: dict | None = None
    ) -> list:
        if not self.db:
            raise ValueError("Pinecone not set up. Call setup() first.")
        return self.db.similarity_search(query=query, k=k, filter=metadata_filter)
