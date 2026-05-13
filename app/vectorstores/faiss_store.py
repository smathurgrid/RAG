import json

from langchain_community.vectorstores import FAISS
from langchain_google_vertexai import VertexAIEmbeddings


class FAISSStore:

    def __init__(self):

        self.embedding_model = VertexAIEmbeddings(
            model_name="text-embedding-005"
        )

        self.vector_store = None

    def load_data(self):

        with open("data/processed/text_chunks/chunks.json", "r") as f:
            chunked_docs = json.load(f)

        with open("data/processed/embeddings/embeddings.json", "r") as f:
            embeddings = json.load(f)

        texts = [doc["text"] for doc in chunked_docs]

        metadatas = [doc["metadata"] for doc in chunked_docs]

        return texts, metadatas, embeddings

    def create_vector_store(self, texts, metadatas, embeddings):

        # Pair text woth embeddings 
        text_embedding_pairs = list(zip(texts, embeddings))
        # Create FAISS index
        self.vector_store = FAISS.from_embeddings(
            text_embeddings=text_embedding_pairs,
            embedding=self.embedding_model,
            metadatas=metadatas
        )

        return self.vector_store

    def save_vector_store(self):

        self.vector_store.save_local(
            "data/processed/faiss_index"
        )

        print("\nFAISS index saved successfully.")


if __name__ == "__main__":

    faiss_store = FAISSStore()

    texts, metadatas, embeddings = faiss_store.load_data()

    print(f"\nTotal Documents Loaded: {len(texts)}")

    vector_store = faiss_store.create_vector_store(
        texts,
        metadatas,
        embeddings
    )

    faiss_store.save_vector_store()

    print("\nFAISS Vector Store Created Successfully.")