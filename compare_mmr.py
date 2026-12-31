from src.embeddings import get_embedding_model
from src.vectorstore import load_vector_store

def display_results(title, results):
    print(f"\n{'=' * 65}")
    print(title)
    print("=" * 65)

    for rank, document in enumerate(results, start=1):
        print(f"\nRANK: {rank}")
        print(f"PAGE: {document.metadata.get('page')}")
        print(f"SOURCE: {document.metadata.get('source')}")
        print("\nCONTENT:")
        print(document.page_content[:500])
        print("-" * 65)

def main():
    embedding_model = get_embedding_model()
    vector_store = load_vector_store(embedding_model)

    question = "What are the different types of environmental waste?"

    similarity_results = vector_store.similarity_search(
        question,
        k=3
    )
    mmr_results = vector_store.max_marginal_relevance_search(
        question,
        k=3,
        fetch_k=10,
        lambda_mult=0.5
    )

    display_results("NORMAL SIMILARITY SEARCH", similarity_results)
    display_results("MMR SEARCH", mmr_results)

if __name__ == "__main__":
    main()
