# import sys
# import os

# sys.path.append(
#     os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
# )

# import streamlit as st

# from app.generation.gemini_generator import GeminiGenerator


# # PAGE CONFIG
# st.set_page_config(
#     page_title="IFC Financial RAG",
#     page_icon="📊",
#     layout="wide"
# )

# # TITLE
# st.title("📊 IFC Annual Report RAG System")

# st.markdown("""
# Ask questions about the IFC 2024 Annual Report Financials.
# """)

# # INITIALIZE GENERATOR
# generator = GeminiGenerator()

# # USER INPUT
# query = st.text_input(
#     "Enter your question:",
#     placeholder="What was IFC's total disbursement in FY24?"
# )

# # ASK BUTTON
# if st.button("Ask Question"):

#     if query.strip():

#         with st.spinner("Generating answer..."):

#             answer, retrieved_docs = generator.generate_response(query)

#         # DISPLAY ANSWER
#         st.subheader("📌 Answer")

#         st.write(answer)

#         # DISPLAY SOURCES
#         st.subheader("📚 Sources")

#         for i, doc in enumerate(retrieved_docs):

#             with st.expander(f"Source {i+1}"):

#                 st.write("### Metadata")

#                 st.json(doc.metadata)

#                 st.write("### Retrieved Text")

#                 st.write(doc.page_content)

#     else:

#         st.warning("Please enter a question.")



import sys
import os

sys.path.append(
    os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
)

import streamlit as st

from app.generation.gemini_generator import GeminiGenerator


# ==========================================
# PAGE CONFIG
# ==========================================

st.set_page_config(
    page_title="IFC Financial RAG",
    page_icon="📊",
    layout="wide"
)

# ==========================================
# TITLE
# ==========================================

st.title("📊 IFC Annual Report RAG System")

st.markdown("""
Ask questions about the IFC 2024 Annual Report Financials.
""")

# ==========================================
# SIDEBAR SETTINGS
# ==========================================

st.sidebar.title("⚙️ Settings")

# VECTOR DATABASE SELECTION
selected_db = st.sidebar.selectbox(
    "Choose Vector Database",
    [
        "qdrant",
        "faiss"
    ]
)

# TOP K SELECTION
top_k = st.sidebar.slider(
    "Number of Retrieved Chunks",
    min_value=1,
    max_value=10,
    value=5
)

# ==========================================
# INITIALIZE GENERATOR
# ==========================================

generator = GeminiGenerator(
    vector_db=selected_db
)

# ==========================================
# USER INPUT
# ==========================================

query = st.text_input(
    "Enter your question:",
    placeholder="What was IFC's total disbursement in FY24?"
)

# ==========================================
# ASK BUTTON
# ==========================================

if st.button("Ask Question"):

    if query.strip():

        with st.spinner("Generating answer..."):

            answer, retrieved_docs = generator.generate_response(
                query=query
            )

        # ==========================================
        # DISPLAY ANSWER
        # ==========================================

        st.subheader("📌 Answer")

        st.write(answer)

        # ==========================================
        # DISPLAY RETRIEVAL INFO
        # ==========================================

        st.subheader("🔍 Retrieval Information")

        col1, col2 = st.columns(2)

        with col1:
            st.metric(
                label="Vector Database",
                value=selected_db.upper()
            )

        with col2:
            st.metric(
                label="Retrieved Chunks",
                value=len(retrieved_docs)
            )

        # ==========================================
        # DISPLAY SOURCES
        # ==========================================

        st.subheader("📚 Sources")

        # for i, doc in enumerate(retrieved_docs):

        #     with st.expander(f"Source {i+1}"):

        #         st.write("### Metadata")

        #         st.json(doc.metadata)

        #         st.write("### Retrieved Text")

        #         st.write(doc.page_content)
        for i, doc in enumerate(retrieved_docs):
            with st.expander(f"Source {i+1}"):
            
                st.write(
                    f"Similarity Score: "
                    f"{doc.metadata.get('score', 'N/A')}"
                    )

                st.write(
                    f"Page: "
                    f"{doc.metadata.get('page', 'N/A')}"
                )

                st.write(
                    f"Source File: "
                    f"{doc.metadata.get('title', 'N/A')}"
                )

                st.write(doc.page_content)

                st.divider()

    else:

        st.warning("Please enter a question.")