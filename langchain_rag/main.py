from pathlib import Path

from dotenv import load_dotenv

from langchain_rag.traditional_prompt import traditional_prompt


def main():
    project_path = Path("..")
    env_path = project_path / ".env"
    load_dotenv(dotenv_path=env_path)

    traditional_prompt()


if __name__ == "__main__":
    main()
