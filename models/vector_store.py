import hashlib
import random
import time
from pinecone import Pinecone
from config import (
    EMBED_BATCH_SIZE,
    EMBEDDING_DIM,
    PINECONE_API_KEY,
    PINECONE_INDEX_NAME,
    PINECONE_NAMESPACE,
    UPSERT_BATCH_SIZE,
)
from utils.error_handler import (
    EmbeddingError,
    VectorStoreError,
    handle_errors,
    logger,
)


def _embed_with_retry(texts, embedding_model, batch_size=EMBED_BATCH_SIZE, max_retries=4):
    """Embed texts in batches with exponential backoff + jitter; raise on exhaustion."""
    all_embeddings = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        for attempt in range(max_retries):
            try:
                embs = embedding_model.embed_documents(batch)
                if len(embs) != len(batch):
                    raise EmbeddingError(
                        f"Expected {len(batch)} embeddings, got {len(embs)}."
                    )
                all_embeddings.extend(embs)
                break
            except Exception as e:
                if attempt == max_retries - 1:
                    logger.error(
                        f"Embedding batch {i // batch_size + 1} permanently failed after {max_retries} attempts: {e}"
                    )
                    raise EmbeddingError(
                        f"Embedding failed after {max_retries} attempts: {e}"
                    ) from e
                wait_time = (2**attempt) * 5 + random.uniform(0, 1.5)
                logger.warning(
                    f"[RETRY {attempt + 1}/{max_retries}] Embedding failed: {e}. Waiting {wait_time:.1f}s..."
                )
                time.sleep(wait_time)
    return all_embeddings


def _upsert_with_retry(index, batch, namespace, max_retries=3):
    """Upsert vectors with exponential backoff + jitter; raise on exhaustion."""
    for attempt in range(max_retries):
        try:
            index.upsert(vectors=batch, namespace=namespace)
            return
        except Exception as e:
            if attempt == max_retries - 1:
                logger.error(
                    f"Pinecone upsert permanently failed after {max_retries} attempts: {e}"
                )
                raise VectorStoreError(
                    f"Pinecone upsert failed after {max_retries} attempts: {e}"
                ) from e
            wait_time = (2**attempt) * 2 + random.uniform(0, 1.0)
            logger.warning(
                f"[RETRY {attempt + 1}/{max_retries}] Upsert failed: {e}. Waiting {wait_time:.1f}s..."
            )
            time.sleep(wait_time)


@handle_errors(reraise=True)
def file_exists_in_pinecone(index, file_hash: str, namespace: str = PINECONE_NAMESPACE) -> bool:
    """Check whether vectors for a file_hash already exist in the shared Pinecone namespace."""
    stats = index.describe_index_stats()
    namespaces = stats.get("namespaces", {}) if isinstance(stats, dict) else getattr(stats, "namespaces", {}) or {}
    if namespace not in namespaces:
        return False

    probe_vector = [1.0] + [0.0] * (EMBEDDING_DIM - 1)
    response = index.query(
        vector=probe_vector,
        top_k=1,
        namespace=namespace,
        filter={"file_hash": {"$eq": file_hash}},
        include_metadata=False,
    )
    matches = response.get("matches", []) if isinstance(response, dict) else getattr(response, "matches", [])
    return len(matches) > 0


@handle_errors(reraise=True)
def upload_to_pinecone(chunks, embedding_model, namespace: str = PINECONE_NAMESPACE, index=None):
    """Embed chunks first and upsert deterministically into Pinecone without wiping existing shared data."""
    if not chunks:
        return index

    if index is None:
        pc = Pinecone(api_key=PINECONE_API_KEY)
        index = pc.Index(PINECONE_INDEX_NAME)

    texts = [doc.page_content for doc in chunks]
    embeddings = _embed_with_retry(texts, embedding_model)

    vectors = []
    for i, (text, emb, doc) in enumerate(zip(texts, embeddings, chunks)):
        file_hash = str(doc.metadata.get("file_hash", ""))[:12]
        text_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]
        vec_id = f"{file_hash}_{i}_{text_hash}" if file_hash else f"chunk_{text_hash}"

        clean_metadata = {k: v for k, v in doc.metadata.items() if v is not None}
        clean_metadata["text"] = text
        clean_metadata.setdefault("doc_type", "pdf")
        clean_metadata.setdefault("content_type", "text")

        vectors.append(
            {
                "id": vec_id,
                "values": emb,
                "metadata": clean_metadata,
            }
        )

    for i in range(0, len(vectors), UPSERT_BATCH_SIZE):
        batch = vectors[i : i + UPSERT_BATCH_SIZE]
        _upsert_with_retry(index, batch, namespace)

    logger.info(f"Upserted {len(vectors)} vector(s) into namespace '{namespace}'.")
    return index
