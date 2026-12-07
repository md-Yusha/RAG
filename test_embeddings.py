from src.embeddings import get_embedding_model

def main():
    embeddings = get_embedding_model()

    text = "Machine Learning is a subset of AI."

    vector = embeddings.embed_query(text)

    print("\n--- EMBEDDING RESULT ---")
    print("ORiginal text: ",text)
    print("Vector dimensions: ", len(vector))
    print("First 10 values: ",vector[:10])
    print("Vector magnitude: ", sum(value **2 for value in vector) **0.5)


if __name__ =="__main__":
    main()