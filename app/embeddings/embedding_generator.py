# import json

# from langchain_google_vertexai import VertexAIEmbeddings


# class EmbeddingGenerator:
#     def __init__(self):
#         self.embedding_model = VertexAIEmbeddings(
#             model_name="text-embedding-005"
#         )

#     def generate_embeddings(self, texts, batch_size=50):
        
#         all_embeddings = []

#         for i in range(0, len(texts), batch_size):

#             batch = texts[i:i + batch_size]

#             print(f"\nProcessing batch {i // batch_size + 1}...")

#             batch_embeddings = self.embedding_model.embed_documents(batch)

#             all_embeddings.extend(batch_embeddings)

#         return all_embeddings


# if __name__ == "__main__":

#     with open("data/processed/text_chunks/chunks.json", "r") as f:
#         chunked_docs = json.load(f)

#     texts = [doc["text"] for doc in chunked_docs]

#     embedding_generator = EmbeddingGenerator()

#     embeddings = embedding_generator.generate_embeddings(texts)

#     print(f"\nTotal Embeddings Generated: {len(embeddings)}")

#     print(f"\nEmbedding Dimension: {len(embeddings[0])}")

#     print("\nFirst 10 Values of First Embedding:\n")

#     print(embeddings[0][:10])

#     # SAVE EMBEDDINGS 
#     with open("data/processed/embeddings/embeddings.json","w") as f :
#         json.dump(embeddings, f)
#     print("\n Embeddings saved succesfully.")
    
import json

from langchain_google_vertexai import VertexAIEmbeddings


class EmbeddingGenerator:

    def __init__(self):

        self.embedding_model = VertexAIEmbeddings(
            model_name="text-embedding-005"
        )

    def generate_embeddings(self, texts, batch_size=50):

        all_embeddings = []

        for i in range(0, len(texts), batch_size):

            batch = texts[i:i + batch_size]

            print(f"\nProcessing batch {i // batch_size + 1}...")

            batch_embeddings = self.embedding_model.embed_documents(batch)

            all_embeddings.extend(batch_embeddings)

        return all_embeddings


if __name__ == "__main__":

    # LOAD CHUNKED DOCUMENTS
    with open(
        "data/processed/text_chunks/chunks.json",
        "r"
    ) as f:

        chunked_docs = json.load(f)

    # EXTRACT TEXTS
    texts = [
        doc["text"] for doc in chunked_docs
    ]

    # GENERATE EMBEDDINGS
    embedding_generator = EmbeddingGenerator()

    embeddings = embedding_generator.generate_embeddings(texts)

    print(f"\nTotal Embeddings Generated: {len(embeddings)}")

    print(f"\nEmbedding Dimension: {len(embeddings[0])}")

    print("\nFirst 10 Values of First Embedding:\n")

    print(embeddings[0][:10])

    # CREATE FINAL EMBEDDED DOCUMENTS
    embedded_documents = []

    for doc, embedding in zip(chunked_docs, embeddings):

        embedded_documents.append({

            "text": doc["text"],

            "embedding": embedding,

            "metadata": doc["metadata"]
        })

    # SAVE FINAL STRUCTURE
    with open(
        "data/processed/embeddings/embedded_chunks.json",
        "w"
    ) as f:

        json.dump(embedded_documents, f)

    print("\nEmbedded documents saved successfully.")