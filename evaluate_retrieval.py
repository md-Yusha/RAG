from src.embeddings import get_embedding_model
from src.vectorstore import load_vector_store
from evaluation_dataset import EVALUATION_DATASET

K = 3

def calculate_metrics(results, relevant_pages, k):
    retrieved_pages = [
        document.metadata.get("page")
        for document, distance in results[:k]
    ]

    relevant_hits = [
        page for page in retrieved_pages
        if page in relevant_pages
    ]

    precision  = len(relevant_hits) / k

    unique_retrieved_pages = set(relevant_hits)
    recall = len(unique_retrieved_pages) / len(relevant_pages)

    reciprocal_rank = 0

    for rank, page in enumerate(retrieved_pages, start=1):
        if page in relevant_pages:
            reciprocal_rank = 1 / rank
            break


    return precision, recall, reciprocal_rank

def main():
    print("Initiating DocMind retireval evaluation...")

    embedding_model = get_embedding_model()
    vector_store = load_vector_store(embedding_model)

    total_precision = 0
    total_recall = 0
    total_mrr = 0

    print("\nStarting evaluation...\n")

    for index, item in enumerate(EVALUATION_DATASET, start=1):
        question = item["question"]
        relevant_pages = item["relevant_pages"]

        results = vector_store.similarity_search_with_score(
            question,
            k = K
        )

        precision, recall, rr = calculate_metrics(
            results,
            relevant_pages,
            K
        )

        total_precision += precision
        total_recall += recall
        total_mrr += rr

        retrieved_pages = [ 
            document.metadata.get("page")
            for document, distance in results
        ]

        print(f"Question {index}: {question}")
        print(f"Expected pages: {relevant_pages}")
        print(f"Retrieved pages: {retrieved_pages}")
        print(f"Precision: {precision:.3f}")
        print(f"Recall: {recall:.3f}")
        print(f"Reciprocal rank: {rr:.3f}")
        print("-"* 60)

    total_questions = len(EVALUATION_DATASET)

    print("\n======= FINAL EVALUATION =======")
    print(f"Mean PRecision@{K}: {total_precision / total_questions:.3f}")
    print(f"Mean Recall@{K}:    {total_recall / total_questions:.3f}")
    print(f"Mean Reciprocal Rank: {total_mrr / total_questions:.3f}")


if __name__ == "__main__":
    main()

