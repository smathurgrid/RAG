import fitz  # PyMuPDF Opens PDF document 
from pathlib import Path
from app.ingestion.text_cleaner import TextCleaner
from app.ingestion.chunker import TextChunker
import json 


class PDFLoader:
    def __init__(self, pdf_path):
        self.pdf_path = pdf_path

    def extract_text(self):
        documents = []

        pdf_document = fitz.open(self.pdf_path)

        metadata = pdf_document.metadata

        for page_number in range(len(pdf_document)):
            page = pdf_document[page_number]

            # Extracts text page wise 
            raw_text = page.get_text()
            text = TextCleaner.clean_text(raw_text)


            documents.append(
                {
                    "page": page_number + 1,
                    "text": text,
                    "metadata": {
                        "source": str(self.pdf_path),
                        "page": page_number + 1,
                        "title": metadata.get("title"),
                        "author": metadata.get("author"),
                    },
                }
            )

        pdf_document.close()

        return documents


# if __name__ == "__main__":
#     pdf_path = "data/raw/ifc-annual-report-2024-financials.pdf"

#     loader = PDFLoader(pdf_path)

#     docs = loader.extract_text()

#     print(f"Total Pages Extracted: {len(docs)}")

#     print("\nFirst Page Sample:\n")

#     print(docs[0]["text"][:2000])

if __name__ == "__main__":
    pdf_path = "data/raw/ifc-annual-report-2024-financials.pdf"

    loader = PDFLoader(pdf_path)

    docs = loader.extract_text()

    chunker = TextChunker()

    chunked_docs = chunker.chunk_documents(docs)
    with open("data/processed/text_chunks/chunks.json", "w") as f:
        json.dump(chunked_docs, f, indent=4)

    print(f"\Chunks saved successfully")

    print(f"\nTotal Pages Extracted: {len(docs)}")

    print(f"\nTotal Chunks Created: {len(chunked_docs)}")

    print("\nFIRST CHUNK:\n")

    print(chunked_docs[0]["text"])

    print("\nFIRST CHUNK METADATA:\n")

    print(chunked_docs[0]["metadata"])
    
    print(f"Total Pages Extracted: {len(docs)}")
    
    print(f"Total Chunks Created: {len(chunked_docs)}")

