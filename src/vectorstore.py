from pathlib import Path
from hashlib import sha256
from collections import defaultdict

from langchain_chroma import Chroma
from langchain_core.documents import Document

CHROMA_PATH = "data/chroma_db"
COLLECTION_NAME = "docmind_knowledge"

def generate_chunk_ids(chunks: list[Document]) -> list[str]:

    counters = defaultdict(int)
    ids = []

    for chunk in chunks:
        source = chunk.metadata.get("source", "unknown")
        page = chunk.metadata.get("page", "no-page")

        key = (source, str(page))

        chunk_number = counters[key]
        counters[key] += 1

        unique_text = (
            f"{source}|{page}|{chunk_number}"
            f"{chunk.page_content}"
        )

        chunk_id = sha256(
            unique_text.encode("utf-8")
        ).hexdigest()

        ids.append(chunk_id)

    return ids

def create_vector_store(
        chunks: list[Document],
        embedding_model
)   -> Chroma:
    if not chunks:
        raise ValueError("No chunks provided")

    Path(CHROMA_PATH).mkdir(
        parents=True,
        exist_ok=True
    )

    vector_store = Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embedding_model,
        persist_directory=CHROMA_PATH
    )

    ids = generate_chunk_ids(chunks)

    vector_store.add_documents(
        documents=chunks,
        ids=ids
    )

    print("\n--- VECTOR DATABASE RESULTS ---")
    print(f"Chunks processed: {len(chunks)}")
    print(f"Collection: {COLLECTION_NAME}")
    print(f"Storage location: {CHROMA_PATH}")

    return vector_store


def load_vector_store(embedding_model) -> Chroma:
    vector_store = Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embedding_model,
        persist_directory=CHROMA_PATH
    )
    print("Connected to existing ChromaDB colllection.")

    return vector_store

