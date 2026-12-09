from langchain_chroma import Chroma

from src.embeddings import get_embedding_model
from src.vectorstore import load_vector_store
from src.chunker import split_document
from src.loader import load_documents

def main():
    embedding_model = get_embedding_model()
    old_store = load_vector_store(embedding_model)

    documents = load_documents("data/documents/")
    new_chunks = split_document(documents)

    new_store = Chroma.from_documents(
        documents=new_chunks,
        embedding=embedding_model,
        collection_name="docmind_experiment_1000"
    )
    queries = [
        "Define biotic components.",
        "What is the significance of abiotic components?",
        "Explain the relationship between air, water and soil.",
        "What is sustainability?",
        "What are the effects of industrialization?"
    ]
    for query in queries:

        print("\n" + "=" * 75)
        print("QUERY:", query)
        print("=" * 75)

        print("\n--- ORIGINAL: 500 / 100 ---")

        old_results = old_store.similarity_search_with_score(
            query, k=3
        )

        for doc, score in old_results:
            print(f"\nDistance: {score:.4f}")
            print(f"Page: {doc.metadata.get('page')}")
            print(doc.page_content[:300])

        print("\n--- EXPERIMENT B: 1000 / 150 ---")

        new_results = new_store.similarity_search_with_score(
            query, k=3
        )

        for doc, score in new_results:
            print(f"\nDistance: {score:.4f}")
            print(f"Page: {doc.metadata.get('page')}")
            print(doc.page_content[:300])


if __name__ == "__main__":
    main()