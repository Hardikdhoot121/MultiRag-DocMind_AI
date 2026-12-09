import os
from concurrent.futures import ThreadPoolExecutor  # parallel threads for file reading/vision I/O
from utils.image_loader import describe_image
from utils.pdf_loader import extract_pdf
from utils.error_handler import handle_errors, logger


def _process_single_file(item):
    if isinstance(item, tuple):
        file_path, file_hash = item
    else:
        file_path, file_hash = item, None

    _, ext = os.path.splitext(file_path)
    ext = ext.lower()

    if ext == ".pdf":
        docs = extract_pdf(file_path)
    elif ext in [".jpg", ".jpeg", ".png"]:
        docs = describe_image(file_path)
    else:
        logger.warning(f"Unsupported file type skipped: {ext}")
        return []

    if file_hash and docs:
        for doc in docs:
            doc.metadata["file_hash"] = file_hash

    return docs


@handle_errors(fallback=[])
def file_router(file_items):
    if not file_items:
        return []

    all_documents = []
    with ThreadPoolExecutor(max_workers=min(2, len(file_items))) as executor:
        results = executor.map(_process_single_file, file_items)
        for docs in results:
            if docs:
                all_documents.extend(docs)
    return all_documents
