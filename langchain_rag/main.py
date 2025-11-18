import argparse
import getpass
import os
from pathlib import Path

from dotenv import load_dotenv

from langchain_rag.benchmark import run_benchmark
from langchain_rag.prompts.traditional import traditional_prompt
from langchain_rag.prompts.vector_store_prompts import (
    run_chroma_prompt,
    run_chroma_filter_prompt,
    run_faiss_prompt,
    run_pinecone_prompt,
    run_pinecone_filter_prompt,
)


def main():
    project_path = Path(__file__).resolve().parent.parent
    env_path = project_path / ".env"
    load_dotenv(dotenv_path=env_path)

    if not os.getenv("GOOGLE_API_KEY"):
        os.environ["GOOGLE_API_KEY"] = getpass.getpass("insira a chave da Google API: ")

    parser = argparse.ArgumentParser(description="Run RAG prompts.")
    parser.add_argument(
        "prompt",
        choices=[
            "traditional",
            "faiss",
            "chroma",
            "chroma_filter",
            "pinecone",
            "pinecone_filter",
            "benchmark",
        ],
        help="The prompt to run.",
    )
    args = parser.parse_args()

    if args.prompt == "traditional":
        traditional_prompt()
    elif args.prompt == "faiss":
        run_faiss_prompt()
    elif args.prompt == "chroma":
        run_chroma_prompt()
    elif args.prompt == "chroma_filter":
        run_chroma_filter_prompt()
    elif args.prompt == "pinecone":
        run_pinecone_prompt()
    elif args.prompt == "pinecone_filter":
        run_pinecone_filter_prompt()
    elif args.prompt == "benchmark":
        run_benchmark()


if __name__ == "__main__":
    main()
