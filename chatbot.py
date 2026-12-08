from src.embeddings import get_embedding_model
from src.vectorstore import load_vector_store
from src.llm import get_llm
from src.rag import answer_question


def initialize_docmind():
    print("\nInitializing DocMind.... \n")

    embedding_model = get_embedding_model()
    vector_store = load_vector_store(embedding_model)
    llm = get_llm()

    print("\nDocmind is ready!")

    return vector_store,llm

def chat_loop(vector_store, llm):
    print("\n"+"="*50)
    print("--- DOCMIND ---")
    print("    Your Personal Document Assistant!")
    print("="*50)

    while True:
        try:
            question = input("\nYou: ").strip()

            if not question:
                print("\nDocmind: Please enter a question.")
                continue

            if question.lower() in ["exit","quit"]:
                print("\nDocMind: Goodbye! See you again.")
                break

            print("\nDocmind is thinking...\n")

            answer, sources = answer_question(
                vector_store,
                llm,
                question
            )

            print("-"*60)
            print("Docmind:")
            print("-"*60)

            print(answer)

            if sources:
                print("\n--- RETRIEVED SOURCES ---")

                for source in sources:
                    filename = source.get("source","unknown")
                    page = source.get("page","unknown")

                    print(f"- {filename} | Page {page}")
            print("-"*60)

        except KeyboardInterrupt:
            print("\n\nDocMind: Chst interrupted. Goodbye!")
            break
        except Exception as error:
            print(f"\nDocMind encountered an error: {error}")
            print("You can try asking another question.")

def main():
    try:
        vector_store, llm = initialize_docmind()
        chat_loop(vector_store,llm)
    except KeyboardInterrupt: 
        print("\n\nDocMind: Chat interrupted. Goodbye!")
    except Exception as error:
        print(f"\nFailed to initialise DocMind: {error}")


if __name__ == "__main__":
    main()



