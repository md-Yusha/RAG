from src.llm import get_llm

def main():
    llm = get_llm()

    response = llm.invoke(
        "Explain what Artificial Intelligence is in 3 sentences."
    )

    print("\n--- GROQ RESPONSE ---")

    print(response.content)

    print("\n--- TOKEN USAGE ---")
    print(response.usage_metadata)

if __name__ == "__main__":
    main()