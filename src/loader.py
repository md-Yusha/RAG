from pathlib import Path
from pypdf import PdfReader
from langchain_core.documents import Document

SUPPORTED_EXTENSIONS = {".pdf",".txt",".md"}


def load_pdf(file_path: Path) -> list[Document]:
    reader = PdfReader(str(file_path)) 

    documents = []

    for page_no, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""

        if not text.strip():
            continue

        document = Document(
            page_content=text,
            metadata={
                "source": file_path.name,
                "page": page_no,
                "file_type": "pdf"
            }
        )

        documents.append(document)


    return documents

def load_text(file_path: Path) -> list[Document]:

    text = file_path.read_text(
        encoding="utf-8",
        errors="replace"
    )

    if not text.strip():
        return []

    document = Document(
        page_content=text,
        metadata={
            "source":file_path.name,
            "file_type":file_path.suffix.lower().replace(".", "")

        }
    )
    return [document]

def load_documents(directory: str) -> list[Document]:
    root = Path(directory)

    if not root.exists() or not root.is_dir():
        raise FileNotFoundError(
            f"Document directory not found: {directory}"
        )

    documents = []

    files = sorted(
        file for file in root.rglob("*")
        if file.is_file()
        and file.suffix.lower() in SUPPORTED_EXTENSIONS
    )

    for file_path in files:
        print(f"Loading: {file_path.name}")

        if file_path.suffix.lower() == ".pdf":
            loaded = load_pdf(file_path)
        else:
            loaded = load_text(file_path)

        documents.extend(loaded)

    if not documents:
        raise ValueError(
            "No readable documents found in the directory."
        )
    print(f"\nSuccessfully loaded {len(documents)} documents.")

    return documents