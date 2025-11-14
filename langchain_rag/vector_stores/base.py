from abc import ABC, abstractmethod
from typing import Any


class VectorStore(ABC):
    @abstractmethod
    def setup(self, docs: list, embedding: Any):
        pass

    @abstractmethod
    def search(self, query: str, k: int, metadata_filter: dict | None = None) -> list:
        pass
