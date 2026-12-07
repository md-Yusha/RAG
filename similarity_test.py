from src.embeddings import get_embedding_model
import numpy as np

def cosine_similarity(a, b):

    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))


def main():
    embeddings = get_embedding_model()

    sentences = [
        "Machine learning is a subset of artificial intelligence.",
        "AI includes machine learning techniques.",
        "The environment contains air, water and land.",
        "I enjoy eating pizza."
    ]

    vectors = embeddings.embed_documents(sentences)

    print("\n--- SEMANTIC SIMILARITY ---")

    for i in range(len(sentences)):
        for j in range(i +1, len(sentences)):

            score = cosine_similarity(vectors[i], vectors[j])

            print(f"\nSentence A: {sentences[i]}")
            print(f"Sentence B: {sentences[j]}")
            print(f"Similarity: {score:.4f}")

if __name__ == "__main__":
    main()