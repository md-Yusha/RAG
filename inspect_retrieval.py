from src.embeddings import get_embedding_model
from src.vectorstore import load_vector_store

def main():
    embedding_model = get_embedding_model()
    vector_store = load_vector_store(embedding_model)

    question = "What are the different types of environmental waste?"

    results = vector_store.similarity_search_with_score(
        question,
        k=10
    )
    print("\nQUERY:", question)
    print("=" * 70)

    for rank, (document, distance) in enumerate(results, start=1):
        print(f"\nRANK: {rank}")
        print(f"DISTANCE: {distance:.4f}")
        print(f"SOURCE: {document.metadata.get('source')}")
        print(f"PAGE: {document.metadata.get('page')}")
        print("\nCONTENT:")
        print(document.page_content)
        print("-" * 70)

if __name__ == "__main__":
    main()