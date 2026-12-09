from src.embeddings import get_embedding_model
from src.vectorstore import load_vector_store

def main():
    embedding_model = get_embedding_model()
    vector_store = load_vector_store(embedding_model)

    queries = [
        "What are biotic and abiotic components?",
        "How does pollution affect the environment?",
        "What is the relationship between air, water and soil?",
        "What are the effects of industrialization?",
        "What is sustainable development?"
    ]

    for query in queries:
        print("\n"+"="*70)
        print("QUERY: ",query)
        print("="*70)

        results = vector_store.similarity_search_with_score(
            query,
            k=5
        )

        for index, (document, distance) in enumerate(results, start=1):
            print(f"\nResult {index}")
            print(f"Distance: {distance:.4f}")
            print(f"Source: {document.metadata.get("source")}")
            print(f"Page: {document.metadata.get("page")}")
            print("Content:")
            print(document.page_content[:350])
            print("-"*50)

if __name__ == "__main__":
    main()