from langchain_huggingface import HuggingFaceEmbeddings

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


def get_embedding_model():

    print(f"Loading embedding model: {MODEL_NAME}")

    embeddings = HuggingFaceEmbeddings(
        model_name = MODEL_NAME,
        model_kwargs={
            "device":"cpu"
        },
        encode_kwargs={
            "normalize_embeddings": True
        }
    )

    print("Embedding model loaded successfully!")

    return embeddings