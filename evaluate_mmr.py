from src.embeddings import get_embedding_model
from src.vectorstore import load_vector_store
from evaluation_dataset import EVALUATION_DATASET

K = 3
FETCH_K = 10
LAMBDA = 0.5

def calculate_metrics(documents, relevant_pages):
    retrieved_pages = [
        doc.metadata.get("page")
        for doc in documents
    ]

    relevant_hits = [
        page for page in retrieved_pages
        if page in relevant_pages
    ]

    precision  = len(relevant_hits) / K

    unique_hits = set(relevant_hits)
    recall = len(unique_hits) / len(relevant_pages)

    reciprocal_rank = 0

    for rank, page in enumerate(retrieved_pages, start=1):
        if page in relevant_pages:
            reciprocal_rank = 1 / rank
            break


    return precision, recall, reciprocal_rank

def main():
    embedding_model = get_embedding_model()
    vector_store = load_vector_store(embedding_model)

    normal_totals = [0, 0, 0]
    mmr_totals = [0,0,0]


    for index, item in enumerate(EVALUATION_DATASET, start=1):
        question = item["question"]
        relevant_pages = item["relevant_pages"]

        normal_results = vector_store.similarity_search(
            question,
            k = K
        )

        mmr_results = vector_store.max_marginal_relevance_search(
            question,
            k=K,
            fetch_k=FETCH_K,
            lambda_mult=LAMBDA
        )

        normal_metrics = calculate_metrics(
            normal_results, relevant_pages
        )

        mmr_metrics = calculate_metrics(
            mmr_results, relevant_pages
        )
        if index == 8:
            print("\n\nDETAILED RETRIEVAL INSPECTION")

            for method, results in [
                ("NORMAL SEARCH", normal_results),
                ("MMR SEARCH", mmr_results)
            ]:
                print(f"\n{'=' * 60}")
            print(method)
            print("=" * 60)

            for rank, document in enumerate(results, start=1):
                print(f"\nRank: {rank}")
                print(f"Page: {document.metadata.get('page')}")
                print(document.page_content)
                print("-" * 60)

        for i in range(3):
            normal_totals[i] += normal_metrics[i]
            mmr_totals[i] += mmr_metrics[i]

        print(f"Question {index}: {question}")
        print(f"Expected pages: {relevant_pages}")

        print(
            "Normal pages: ",
            [doc.metadata.get("page") for doc in normal_results]
        )
        print(
            "MMR pages: ",
            [doc.metadata.get("page") for doc in mmr_results]
        )
        print(
            f"Normal P/R/RR: "
            f"{normal_metrics[0]:.3f}"
            f"{normal_metrics[1]:.3f}"
            f"{normal_metrics[2]:.3f}"
        )

        print(
            f"MMR P/R/RR: "
            f"{mmr_metrics[0]:.3f}"
            f"{mmr_metrics[1]:.3f}"
            f"{mmr_metrics[2]:.3f}"
        )
        print("-"*60)

    count = len(EVALUATION_DATASET)

    print("\n========== FINAL COMPARISON ==========")

    metric_names = [
        "Precision@3",
        "Recall@3",
        "MRR"
    ]

    for i, name in enumerate(metric_names):
        normal_avg = normal_totals[i] / count
        mmr_avg = mmr_totals[i] / count

        print(f"\n{name}")
        print(f"Normal Search: {normal_avg:.3f}")
        print(f"MMR Search:    {mmr_avg:.3f}")
        print(f"Difference:    {mmr_avg - normal_avg:+.3f}")


if __name__ == "__main__":
    main()