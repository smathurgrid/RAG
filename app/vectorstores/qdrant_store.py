from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct

import json
import uuid


class QdrantVectorStore:

    def __init__(self):

        # CONNECT TO LOCAL QDRANT
        self.client = QdrantClient(
            host="localhost",
            port=6333
        )

        self.collection_name = "ifc_rag_collection"


    # def create_collection(self):

    #     collections = self.client.get_collections().collections

    #     collection_names = [
    #         collection.name for collection in collections
    #     ]

    #     # CREATE ONLY IF NOT EXISTS
    #     if self.collection_name not in collection_names:

    #         self.client.create_collection(
    #             collection_name=self.collection_name,

    #             vectors_config=VectorParams(
    #                 size=768,
    #                 distance=Distance.COSINE
    #             )
    #         )

    #         print(f"\nCollection Created: {self.collection_name}")

    #     else:
    #         print(f"\nCollection Already Exists")
    def create_collection(self):

        collections = self.client.get_collections().collections
        collection_names = [
            collection.name for collection in collections
    ]

    # DELETE OLD COLLECTION IF IT EXISTS
        if self.collection_name in collection_names:

            self.client.delete_collection(
                collection_name=self.collection_name
            )

            print(f"\nOld Collection Deleted")
        self.client.create_collection(
            collection_name=self.collection_name,
            vectors_config=VectorParams(
                size=768,
                distance=Distance.COSINE
            )
        )

        print(f"\nNew Collection Created")

    def upload_embeddings(self, documents):

        points = []

        for doc in documents:

            point = PointStruct(

                id=str(uuid.uuid4()),

                vector=doc["embedding"],

                payload={

                    "text": doc["text"],

                    "metadata": doc["metadata"]
                }
            )

            points.append(point)

        self.client.upsert(
            collection_name=self.collection_name,

            points=points
        )

        print(f"\nTotal Points Uploaded: {len(points)}")

    def load_embedding_data(self):

        with open(
            "data/processed/embeddings/embedded_chunks.json",
            "r"
        ) as f:

            documents = json.load(f)

        return documents


if __name__ == "__main__":

    qdrant_store = QdrantVectorStore()

    # CREATE COLLECTION
    qdrant_store.create_collection()

    # LOAD EMBEDDINGS
    documents = qdrant_store.load_embedding_data()

    print(f"\nDocuments Loaded: {len(documents)}")

    # UPLOAD TO QDRANT
    qdrant_store.upload_embeddings(documents)