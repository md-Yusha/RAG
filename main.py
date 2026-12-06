from src.loader import load_documents
from src.chunker import split_document

def main():
    documents = load_documents("data/documents")

    chunks = split_document(
        documents,
        chunk_size=500,
        chunk_overlap=100
    )

    print("\n---FINAL SUMMARY ---")
    print(f"Documents loaded: {len(documents)}")
    print(f"Chunks generated: {len(chunks)}")

if __name__ == "__main__":
    main()
