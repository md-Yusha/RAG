from src.loader import load_documents
from src.chunker import split_document
from src.embeddings import get_embedding_model
from src.vectorstore import create_vector_store

def main():
    documents = load_documents("data/documents")

    chunks = split_document(
        documents,
        chunk_size=500,
        chunk_overlap=100
    )
    embedding_model = get_embedding_model()

    vector_store = create_vector_store(
        chunks,
        embedding_model
    )

    query = "What is environmental sustainability?"

    results = vector_store.similarity_search(
        query,
        k=3
    )

    print("\n--- RETRIEVED DOCUMENTS ---")
    print(f"Query: {query}")

    for index,document in enumerate(results):
        print(f"\nResult {index + 1}")

        print("Content:\n",document.page_content[:300])

        print("Metadata:\n",document.metadata)

        print("-"*50)

if __name__ == "__main__":
    main()
