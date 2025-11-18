import time
from pathlib import Path

from langchain_classic.embeddings import CacheBackedEmbeddings
from langchain_classic.storage import LocalFileStore
from langchain_community.utils.math import cosine_similarity
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_huggingface import HuggingFaceEmbeddings


def durantion(start, end):
    return f"{end - start:.3f}"


def run_benchmark():
    project_path = Path(__file__).resolve().parent.parent
    test_text = [
        "Qual é a política de férias da nossa empresa?",
        "Preciso de um relatório de despesas de viagem.",
        "Como configuro o acesso à rede privada virtual (VPN)?",
        "Onde encontro o código de conduta da organização?",
        "Quero entender o processo de avaliação de performance.",
    ]

    gemini_embedder = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")
    print()
    print("--- Step: Gemini Embedding ---")
    start_time = time.time()
    gemini_emb_docs = gemini_embedder.embed_documents(test_text)
    end_time = time.time()
    print(
        f"Geminini[tempo de processamento={durantion(start_time, end_time)}s, dimensão do vetor={len(gemini_emb_docs[0])}]"
    )
    print("--- END Gemini Embedding ---")

    minilm_embedder = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    print()
    print("--- Step: MiniLM Embedding ---")
    start_time = time.time()
    minilm_emb_docs = minilm_embedder.embed_documents(test_text)
    end_time = time.time()
    print(
        f"MiniLM[tempo de processamento={durantion(start_time, end_time)}s, dimensão do vetor={len(minilm_emb_docs[0])}]"
    )
    print("--- END MiniLM Embedding ---")

    bge_embedder = HuggingFaceEmbeddings(model_name="BAAI/bge-large-en-v1.5")
    print()
    print("--- Step: BGE Embedding ---")
    start_time = time.time()
    bge_emb_docs = bge_embedder.embed_documents(test_text)
    end_time = time.time()
    print(
        f"BGE[tempo de processamento={durantion(start_time, end_time)}s, dimensão do vetor={len(bge_emb_docs[0])}]"
    )
    print("--- END BGE Embedding ---")

    query = "quero tirar uns dias de folga do trabalho"
    gemini_emb_query = gemini_embedder.embed_query(query)
    minilm_emb_query = minilm_embedder.embed_query(query)
    bge_emb_query = bge_embedder.embed_query(query)

    models = {
        "Gemini": (gemini_emb_query, gemini_emb_docs),
        "MiniLM": (minilm_emb_query, minilm_emb_docs),
        "BGE": (bge_emb_query, bge_emb_docs),
    }

    print()
    print("--- Step: Similarity Ranking ---")
    for name, (emb_query, emb_docs) in models.items():
        similarities = cosine_similarity([emb_query], emb_docs)[0]
        doc_similarities = sorted(
            zip(test_text, similarities), key=lambda x: x[1], reverse=True
        )
        print(f"--- Ranking para o modelo {name} ---")

        for i, (doc, sim) in enumerate(doc_similarities[:3], 1):
            print(f"{i}. (Score: {sim:.3f}) {doc}")
        print()
    print("--- END Similarity Ranking ---")

    local_file_store = LocalFileStore(project_path / ".cache/")

    cached_embedder = CacheBackedEmbeddings.from_bytes_store(
        gemini_embedder, local_file_store, namespace="gemini_cache"
    )
    print()
    print("--- Step: Cached Embedding ---")
    start_time = time.time()
    gemini_emb_docs = cached_embedder.embed_documents(test_text)
    end_time = time.time()
    print(
        f"Geminini[tempo de processamento={durantion(start_time, end_time)}s, dimensão do vetor={len(gemini_emb_docs[0])}]"
    )
    print("--- END Cached Embedding ---")

    large_docs = [f"esse é um documento de teste #{i}" for i in range(1000)]
    bge_embedder = HuggingFaceEmbeddings(
        model_name="BAAI/bge-large-en-v1.5",
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )

    print()
    print("--- Step: Batch Size Benchmarking ---")
    batch_sizes = [1, 32, 64, 128]
    for batch_size in batch_sizes:
        num_batch = len(large_docs) // batch_size
        eta = num_batch * (0.1 * batch_size) + (len(large_docs) % batch_size) * 0.1
        start_time = time.time()
        bge_embedder._client.encode(large_docs, batch_size=batch_size)
        end_time = time.time()
        print(
            f"--- batch size={batch_size:<4} -> eta={eta}, tempo_real={durantion(start_time, end_time)}s"
        )
    print("--- END Batch Size Benchmarking ---")
