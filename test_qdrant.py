# from qdrant_client import QdrantClient

# from langchain_google_vertexai import VertexAIEmbeddings


# # CONNECT TO QDRANT
# client = QdrantClient(
#     host="localhost",
#     port=6333
# )

# # EMBEDDING MODEL
# embedding_model = VertexAIEmbeddings(
#     model_name="text-embedding-005"
# )

# # TEST QUERY
# query = "What was IFC's total disbursement in FY24?"

# # CONVERT QUERY TO VECTOR
# query_embedding = embedding_model.embed_query(query)

# # SEARCH QDRANT
# results = client.query_points(
#     collection_name="ifc_rag_collection",

#     query=query_embedding,

#     limit=3
# )
# # print(results)
# print("\n=========== QDRANT SEARCH RESULTS ===========\n")

# for i,(_,result) in enumerate(results):

#     print(f"\nRESULT {i+1}\n")

#     print("SIMILARITY SCORE:")

#     print(result.score)

#     print("\nTEXT:\n")

#     print(result.payload["text"])

#     print("\nMETADATA:\n")

#     print(result.payload["metadata"])

#     print("\n-----------------------------------")
from qdrant_client import QdrantClient

from langchain_google_vertexai import VertexAIEmbeddings


# CONNECT TO QDRANT
client = QdrantClient(
    host="localhost",
    port=6333
)

# EMBEDDING MODEL
embedding_model = VertexAIEmbeddings(
    model_name="text-embedding-005"
)

# TEST QUERY
query = "What was IFC's total disbursement in FY24?"

# CONVERT QUERY TO VECTOR
query_embedding = embedding_model.embed_query(query)

# SEARCH QDRANT
results = client.query_points(
    collection_name="ifc_rag_collection",

    query=query_embedding,

    limit=3
)

print("\n=========== QDRANT SEARCH RESULTS ===========\n")

# ITERATE THROUGH RETURNED POINTS
for i, result in enumerate(results.points):

    print(f"\nRESULT {i+1}\n")

    print("SIMILARITY SCORE:\n")

    print(result.score)

    print("\nTEXT:\n")

    print(result.payload["text"])

    print("\nMETADATA:\n")

    print(result.payload["metadata"])

    print("\n-----------------------------------")