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

    query = "Explain machine learning."

    results = vector_store.similarity_search_with_score(
        query,
        k=3
    )

    print("\n--- COSINE SIMILARITY (DERIVED) ---")

    for index, (document, distance) in enumerate(results, start=1):
        cosine_similarity = 1 - (distance / 2)

        print(f"\nResult {index}")
        print(f"Squared L2 distance: {distance:.4f}")
        print(f"Cosine similarity: {cosine_similarity:.4f}")
        print(f"Content: {document.page_content[:250]}")

if __name__ == "__main__":
    main()
