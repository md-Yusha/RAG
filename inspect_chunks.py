from src.loader import load_documents
from src.chunker import split_document

def main():
    documents = load_documents("data/documents/")
    chunks = split_document(documents)

    print(f"\nTotal chunks: {len(chunks)}")

    for index, chunk in enumerate(chunks):
        if chunk.metadata.get("page") in [1,2]:
            print("\n"+ "="*70)
            print(f"CHUNK: {index}")
            print(f"PAGE: {chunk.metadata.get('page')}")
            print(f"CHARACTERS: {len(chunk.page_content)}")
            print("="*70)
            print(chunk.page_content)

if __name__ == "__main__":
    main()