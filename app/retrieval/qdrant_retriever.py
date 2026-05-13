from qdrant_client import QdrantClient

from langchain_google_vertexai import VertexAIEmbeddings

from langchain_core.documents import Document


class QdrantRetriever:

    def __init__(self):

        # CONNECT TO QDRANT
        self.client = QdrantClient(
            host="localhost",
            port=6333
        )

        # EMBEDDING MODEL
        self.embedding_model = VertexAIEmbeddings(
            model_name="text-embedding-005"
        )

        self.collection_name = "ifc_rag_collection"

    def retrieve(self, query, top_k=5):

        # CONVERT QUERY TO VECTOR
        query_embedding = self.embedding_model.embed_query(query)

        # SEARCH QDRANT
        results = self.client.query_points(
            collection_name=self.collection_name,

            query=query_embedding,

            limit=top_k
        )

        retrieved_docs = []

        # CONVERT RESULTS TO LANGCHAIN DOCUMENTS
        for result in results.points:

            doc = Document(

                page_content=result.payload["text"],

                metadata={
                    **result.payload["metadata"],
                    "score": result.score
                }
            )

            retrieved_docs.append(doc)

        return retrieved_docs


if __name__ == "__main__":

    retriever = QdrantRetriever()

    query = "What was IFC's total disbursement in FY24?"

    docs = retriever.retrieve(query)

    print("\n=========== RETRIEVED DOCUMENTS ===========\n")

    for i, doc in enumerate(docs):

        print(f"\nDOCUMENT {i+1}\n")

        print(doc.page_content)

        print("\nMETADATA:\n")

        print(doc.metadata)

        print("\n-----------------------------------")