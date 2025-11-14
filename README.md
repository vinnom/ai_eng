# AI Engineering Studies

This project is a collection of studies and practical examples related to AI engineering. The initial focus is on
implementing and comparing different approaches for Retrieval-Augmented Generation (RAG) agents.

## Features

This project currently includes the following examples:

- **Traditional LLM Prompt:** A baseline example of querying a Large Language Model (LLM) without any retrieval
  augmentation.
- **RAG with FAISS:** A RAG implementation using the FAISS vector store for in-memory similarity search.
- **RAG with ChromaDB:** A RAG implementation using ChromaDB as the vector store.
- **RAG with Pinecone:** A RAG implementation using the managed Pinecone vector store.

## Setup

Follow these steps to set up the project environment.

### 1. Install Dependencies

This project uses [Poetry](https://python-poetry.org/) for dependency management. To install the required packages, run:

```bash
poetry install
```

### 2. Configure Environment Variables

You will need to provide API keys for the services used in this project. Create a `.env` file in the root of the
project:

```bash
touch .env
```

Then, add the following environment variables to the `.env` file. You can use the example below as a template.

**.env.example**

```
GOOGLE_API_KEY="your_google_api_key"
PINECONE_API_KEY="your_pinecone_api_key"
```

- `GOOGLE_API_KEY`: Your API key for Google AI services (used for embeddings and the LLM).
- `PINECONE_API_KEY`: Your API key for Pinecone (if you are running the Pinecone examples).

If the `GOOGLE_API_KEY` is not set in the `.env` file, the script will prompt you to enter it securely in the command
line.

## Usage

The main entry point for this project is `langchain_rag/main.py`. You can run the different examples by providing a
command-line argument.

It is recommended to either activate the Poetry virtual environment or use `poetry run` to execute the scripts.

The available prompts are:

- `traditional`
- `faiss`
- `chroma`
- `chroma_filter`
- `pinecone`
- `pinecone_filter`

### Examples

To run a specific prompt, use the following command structure:

```bash
poetry run python langchain_rag/main.py <prompt_name>
```

**Run the traditional LLM prompt:**

```bash
poetry run python langchain_rag/main.py traditional
```

**Run the FAISS RAG prompt:**

```bash
poetry run python langchain_rag/main.py faiss
```

**Run the ChromaDB RAG prompt with a metadata filter:**

```bash
poetry run python langchain_rag/main.py chroma_filter
```

**Run the Pinecone RAG prompt:**

```bash
poetry run python langchain_rag/main.py pinecone
```

## Project Structure

The project is organized into the following directories:

```
langchain_rag/
├── core/               # Core components like data objects
├── prompts/            # Logic for the different prompt examples
├── vector_stores/      # Abstractions for vector store interactions
└── main.py             # Main entry point
```

- **`langchain_rag/core`**: Contains the core logic, such as the `data.py` module which provides the documents and
  embedding models for the examples.
- **`langchain_rag/prompts`**: Holds the different prompt execution scripts.
- **`langchain_rag/vector_stores`**: Contains the implementation for each vector store, built upon a common base class.
- **`langchain_rag/main.py`**: The main script that parses command-line arguments and runs the selected prompt.
