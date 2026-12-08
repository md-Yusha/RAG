from src.embeddings import get_embedding_model
from src.vectorstore import load_vector_store
from src.llm import get_llm
from src.rag import answer_question

def main():
    embedding_model = get_embedding_model()
    vector_store = load_vector_store(embedding_model)
    llm = get_llm()

    question = "What are the major causes of environmental pollution?"

    answer, sources = answer_question(
        vector_store,
        llm,
        question
    )

    print("\n" +  "="* 60)
    print("DOCMIND ANSWER")
    print("="*60)

    print(answer)

    print("\n--- SOURCES ---")

    for source in sources:
        print(
            f"File: {source['source']} | "
            f"Page: {source['page']}"
        )

if __name__ == "__main__":
    main()
