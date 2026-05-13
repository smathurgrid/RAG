from langchain_community.vectorstores import FAISS
from langchain_google_vertexai import VertexAIEmbeddings


class Retriever:

    def __init__(self):

        self.embedding_model = VertexAIEmbeddings(
            model_name="text-embedding-005"
        )

        self.vector_store = FAISS.load_local(
            "data/processed/faiss_index",
            self.embedding_model,
            allow_dangerous_deserialization=True
        )

    def retrieve(self, query, k=5):

        results = self.vector_store.similarity_search(
            query,
            k=k
        )

        return results


if __name__ == "__main__":

    retriever = Retriever()

    query = "What was IFC's total disbursement in FY24?"

    results = retriever.retrieve(query)

    print(f"\nTop {len(results)} Retrieved Chunks:\n")

    for i, result in enumerate(results):

        print(f"\n========== RESULT {i+1} ==========\n")

        print(result.page_content[:1000])

        print("\nMETADATA:\n")

        print(result.metadata)