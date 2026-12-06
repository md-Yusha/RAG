from src.loader import load_documents

def main():
    documents = load_documents("data/documents")
    print("\n---- DOCUMENT DETAILS ----")

    for index, doc in enumerate(documents):

        print(f"\nDocument {index +1}")

        print("Content:")
        print(doc.page_content[:200])

        print("\nMetadata:")
        print(doc.metadata)

        print("-" * 50)

if __name__ == "__main__":
    main()
