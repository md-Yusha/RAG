from src.loader import load_documents

def main():
    documents = load_documents("data/documents/")

    for index, document in enumerate(documents):
        if document.metadata.get("file_type") == "pdf":
            print("\n" + "="*70)
            print(f"PAGE: {document.metadata.get('page')}")
            print("="*70)
            print(document.page_content)

if __name__ == "__main__":
    main()