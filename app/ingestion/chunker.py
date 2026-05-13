from langchain_text_splitters import RecursiveCharacterTextSplitter


class TextChunker:
    def __init__(self, chunk_size=1000, chunk_overlap=200):
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )

    def chunk_documents(self, documents):
        chunked_documents = []

        for doc in documents:
            chunks = self.text_splitter.split_text(doc["text"])

            for chunk_index, chunk in enumerate(chunks):
                if len(chunk.strip()) < 100:
                    continue 
                chunked_documents.append(
                    {
                        "chunk_id": f"page_{doc['page']}_chunk_{chunk_index}",
                        "text": chunk,
                        "metadata": {
                            **doc["metadata"],
                            "chunk_index": chunk_index,
                        },
                    }
                )

        return chunked_documents