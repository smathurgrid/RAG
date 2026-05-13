# from google import genai

# from app.retrieval.retriever import Retriever
# from app.observability.langfuse_tracer import langfuse


# class GeminiGenerator:

#     def __init__(self):

#         self.client = genai.Client(
#             vertexai=True
#         )

#         self.retriever = Retriever()

#     def generate_response(self, query):

#         # START LANGFUSE TRACE
#         trace = langfuse.trace(
#             name="ifc_rag_query"
#             )
#         trace.update(
#             input={
#                 "query": query
#                 }
#                 )
#         trace = langfuse.trace(
#             name="ifc_rag_query",

#             input={
#                 "query": query
#             }
#         )

#         # RETRIEVE RELEVANT CHUNKS
#         retrieved_docs = self.retriever.retrieve(query)

#         # LOG RETRIEVAL EVENT
#         trace.event(
#             name="retrieved_chunks",

#             metadata={
#                 "num_chunks": len(retrieved_docs),

#                 "sources": [
#                     doc.metadata for doc in retrieved_docs
#                 ]
#             }
#         )

#         # BUILD CONTEXT
#         context = "\n\n".join(
#             [doc.page_content for doc in retrieved_docs]
#         )

#         # CREATE PROMPT
#         prompt = f"""
# You are a financial assistant.

# Answer the user's question ONLY using the provided context.

# If the answer is not available in the context, say:
# "I could not find the answer in the provided document."

# ================ CONTEXT ================

# {context}

# ================ QUESTION ================

# {query}

# ================ ANSWER ================
# """

#         # GEMINI GENERATION
#         response = self.client.models.generate_content(
#             model="gemini-2.0-flash",

#             contents=prompt
#         )

#         answer = response.text

#         # LOG FINAL OUTPUT
#         trace.update(
#             output={
#                 "answer": answer
#             }
#         )

#         # FORCE SEND TO LANGFUSE
#         langfuse.flush()

#         return answer, retrieved_docs


# if __name__ == "__main__":

#     generator = GeminiGenerator()

#     query = "What was IFC's total disbursement in FY24?"

#     answer, retrieved_docs = generator.generate_response(query)

#     print("\n=========== FINAL ANSWER ===========\n")

#     print(answer)

#     print("\n=========== SOURCES USED ===========\n")

#     for i, doc in enumerate(retrieved_docs):

#         print(f"\nSOURCE {i+1}")

#         print(doc.metadata)

from google import genai
from app.observability.langfuse_tracer import langfuse
from app.retrieval.retriever import Retriever

from app.retrieval.qdrant_retriever import QdrantRetriever


class GeminiGenerator:

    def __init__(self, vector_db="qdrant"):

        # GEMINI CLIENT
        self.client = genai.Client(
            vertexai=True
        )

        # SELECT RETRIVER DYNAMICALLY 
        if vector_db == "faiss":
            self.retriever= Retriever()
        elif vector_db == "qdrant":
            self.retriever = QdrantRetriever()
        else:
            raise ValueError(
                "Invalid Database Selection"
            )

    def generate_response(self, query):

        trace = langfuse.trace(
            name="ifc_rag_query"
        )

        trace.update(
            input={
                "query": query
            }
        )

        try:

            # RETRIEVE DOCUMENTS
            retrieved_docs = self.retriever.retrieve(query)

            # BUILD CONTEXT
            context = "\n\n".join(
                [
                    doc.page_content
                    for doc in retrieved_docs
                ]
            )

            # PROMPT
            prompt = f"""
You are a financial assistant.

Answer the user's question ONLY using the provided context.

If the answer is not available in the context, say:
"I could not find the answer in the provided document."

================ CONTEXT ================

{context}

================ QUESTION ================

{query}

================ ANSWER ================
"""

            # GENERATION
            response = self.client.models.generate_content(
                model="gemini-2.0-flash",
                contents=prompt
            )

            answer = response.text.strip()

            trace.update(
                output={
                    "answer": answer
                }
            )

            langfuse.flush()

            return answer, retrieved_docs

        except Exception as e:

            trace.update(
                output={
                    "error": str(e)
                }
            )

            langfuse.flush()

            return (
                f"Error: {str(e)}",
                []
            )


if __name__ == "__main__":

    # USER CAN SELECT VECTOR DB HERE
    generator = GeminiGenerator(
        vector_db="qdrant"
    )

    query = "What was IFC's total disbursement in FY24?"

    answer, retrieved_docs = generator.generate_response(query)

    print("\n=========== FINAL ANSWER ===========\n")

    print(answer)