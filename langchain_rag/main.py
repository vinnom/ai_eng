import getpass
import os
from pathlib import Path

from dotenv import load_dotenv

from langchain_rag.faiss_prompt import faiss_prompt
from langchain_rag.traditional_prompt import traditional_prompt


def main():
    project_path = Path("..")
    env_path = project_path / ".env"
    load_dotenv(dotenv_path=env_path)

    if not os.getenv("GOOGLE_API_KEY"):
        os.environ["GOOGLE_API_KEY"] = getpass.getpass("insira a chave da Google API: ")

    which_to_run = "faiss"


    if which_to_run == "traditional":
        traditional_prompt()
    elif which_to_run == "faiss":
        faiss_prompt()


if __name__ == "__main__":
    main()
