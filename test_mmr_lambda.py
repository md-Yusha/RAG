
from src.embeddings import get_embedding_model
from src.vectorstore import load_vector_store

def main():
    embedding_model = get_embedding_model()
    vector_store = load_vector_store(embedding_model)

    question = "How can pollution be prevented?"

    lambda_values = [1.0, 0.5, 0.0]

    for value in lambda_values:
        print("\n" + "=" * 65)
        print(f"MMR RESULTS - LAMBDA: {value}")
        print("=" * 65)

        results = vector_store.max_marginal_relevance_search(
            question,
            k=3,
            fetch_k=10,
            lambda_mult=value
        )

        for rank, document in enumerate(results, start=1):
            print(f"\nRank: {rank}")
            print(f"Page: {document.metadata.get('page')}")
            print(document.page_content)
            print("-" * 65)


if __name__ == "__main__":
    main()
