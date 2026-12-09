import os
import fitz
from langchain_core.documents import Document
from utils.error_handler import handle_errors


@handle_errors(fallback=[])
def extract_pdf(pdf_path):
    doc = fitz.open(pdf_path)
    documents = []
    try:
        for page_num, page in enumerate(doc):
            text = page.get_text()
            if text.strip():
                documents.append(
                    Document(
                        page_content=text,
                        metadata={
                            "page_number": page_num + 1,
                            "source": os.path.basename(pdf_path),
                            "doc_type": "pdf",
                        },
                    )
                )
    finally:
        doc.close()
    return documents
