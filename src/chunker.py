from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

def split_document(
        documents: list[Document],
        chunk_size: int = 500,
        chunk_overlap: int = 100,
) -> list[Document]:

    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive!")

    if chunk_overlap < 0:
        raise ValueError("chunk_overlap cannot be negative!")

    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size")

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size = chunk_size,
        chunk_overlap = chunk_overlap,
        length_function=len,
        separators=["\n\n","\n"," ",""]
    )

    chunks = text_splitter.split_documents(documents)

    print("\n--- CHUNKING RESULTS ---")
    print(f"Original documents: {len(documents)}")
    print(f"Generated chunks: {len(chunks)}")

    for index, chunk in enumerate(chunks):
        print(f"\nChunk {index + 1}")
        print(f"Length: {len(chunk.page_content)} characters")
        print(f"Metadata: {chunk.metadata}")
        print(f"Content: {chunk.page_content[:150]}")

    return chunks
