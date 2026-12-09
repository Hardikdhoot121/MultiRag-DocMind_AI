import math
import streamlit as st
from langchain_core.output_parsers import StrOutputParser
from langchain_google_genai import ChatGoogleGenerativeAI

from config import (
    EMBED_BATCH_SIZE,
    GOOGLE_API_KEY,
    LLM_TEMPERATURE,
    MAX_FILE_SIZE_BYTES,
    MAX_FILE_SIZE_MB,
    MAX_UPLOAD_FILES,
    PINECONE_NAMESPACE,
    SCORE_THRESHOLD,
    TOP_K,
)
from models.vector_store import file_exists_in_pinecone, upload_to_pinecone
from routes.file_router import file_router
from utils.chunking import createChunks
from utils.embeddings import getEmbeddings
from utils.error_handler import DocMindError, logger
from utils.file_handler import (
    cleanup_temp_files,
    compute_file_hash,
    save_uploaded_file,
)
from utils.prompt import get_rag_prompt
from utils.retrieval import get_retriever

st.set_page_config(page_title="DocMind AI")
st.title("📚 DocMind AI")


@st.cache_resource
def get_cached_pinecone_index():
    return get_retriever()


@st.cache_resource
def get_cached_embedding_model():
    return getEmbeddings()


@st.cache_resource
def get_cached_llm():
    return ChatGoogleGenerativeAI(
        model="gemini-flash-latest",
        google_api_key=GOOGLE_API_KEY,
        temperature=LLM_TEMPERATURE,
        max_retries=4,
    )


def _display_query_error(exc: Exception):
    logger.exception(f"RAG query pipeline failed: {type(exc).__name__}: {exc}")
    err_msg = str(exc).lower()
    err_mod = type(exc).__module__.lower()

    if "429" in err_msg or "quota" in err_msg or "resourceexhausted" in err_msg:
        st.error("API rate limit or quota reached. Please wait a moment and try again.")
    elif "503" in err_msg or "unavailable" in err_msg or "overloaded" in err_msg:
        st.error(
            "Google Gemini API is currently experiencing high demand (503 Service Unavailable). Please try again shortly."
        )
    elif "pinecone" in err_mod or "pinecone" in err_msg or "dimension" in err_msg:
        st.error("Vector database query failed. Please verify your Pinecone index configuration.")
    else:
        st.error("An unexpected error occurred while generating the answer. Check docmind.log for details.")


uploaded_files = st.file_uploader(
    f"Upload PDF or Image (MAX {MAX_UPLOAD_FILES} files, {MAX_FILE_SIZE_MB} MB each)",
    type=["pdf", "png", "jpg", "jpeg"],
    accept_multiple_files=True,
)

if uploaded_files:
    if len(uploaded_files) > MAX_UPLOAD_FILES:
        st.error(f"You can only upload a maximum of {MAX_UPLOAD_FILES} files.")
        st.stop()

    oversized_files = [
        f"{f.name} ({f.size / (1024 * 1024):.1f} MB)"
        for f in uploaded_files
        if f.size > MAX_FILE_SIZE_BYTES
    ]
    if oversized_files:
        st.error(
            f"Each file must be <= {MAX_FILE_SIZE_MB} MB. Oversized: {', '.join(oversized_files)}"
        )
        st.stop()

    if "indexed_hashes" not in st.session_state:
        st.session_state.indexed_hashes = set()

    try:
        index = get_cached_pinecone_index()
        embedding_model = get_cached_embedding_model()
        llm = get_cached_llm()
    except Exception as e:
        logger.exception(f"Client initialization failed: {e}")
        st.error("Failed to initialize Gemini or Pinecone clients. Verify API keys and index config.")
        st.stop()

    current_files = [(f, compute_file_hash(f)) for f in uploaded_files]

    # Identify only truly new/unindexed files (checks session cache first, then shared Pinecone KB)
    new_files_map = {}
    for uploaded_file, f_hash in current_files:
        if f_hash in st.session_state.indexed_hashes or f_hash in new_files_map:
            continue
        try:
            if file_exists_in_pinecone(index, f_hash, namespace=PINECONE_NAMESPACE):
                st.session_state.indexed_hashes.add(f_hash)
            else:
                new_files_map[f_hash] = uploaded_file
        except DocMindError as e:
            st.error(f"Vector store lookup failed: {e}")
            st.stop()

    if new_files_map:
        temp_paths = []
        try:
            file_items = []
            for f_hash, uploaded_file in new_files_map.items():
                temp_path, _ = save_uploaded_file(uploaded_file, content_hash=f_hash)
                temp_paths.append(temp_path)
                file_items.append((temp_path, f_hash))

            with st.spinner(f"Extracting content from {len(file_items)} new file(s)..."):
                docs = file_router(file_items)

            if not docs:
                st.warning(
                    "No extractable text or visual content found in the new file(s). "
                    "(Note: scanned image-only PDFs without a text layer are not supported yet.)"
                )
            else:
                chunks = createChunks(docs)
                total_batches = math.ceil(len(chunks) / EMBED_BATCH_SIZE)
                st.info(
                    f"⏳ Indexing {len(file_items)} new file(s): {len(chunks)} chunks across {total_batches} batch(es)..."
                )
                with st.spinner("Generating embeddings and uploading to Pinecone..."):
                    upload_to_pinecone(
                        chunks,
                        embedding_model,
                        namespace=PINECONE_NAMESPACE,
                        index=index,
                    )
                st.session_state.indexed_hashes.update(new_files_map.keys())
                st.success(f"Indexed {len(file_items)} new file(s) successfully!")
        except DocMindError as e:
            st.error(f"Indexing failed: {e}")
            st.stop()
        finally:
            cleanup_temp_files(temp_paths)
    else:
        st.success("All uploaded documents are ready (loaded from shared index cache).")

    name_to_hashes = {}
    hash_to_name = {}
    for uploaded_file, f_hash in current_files:
        name_to_hashes.setdefault(uploaded_file.name, set()).add(f_hash)
        hash_to_name[f_hash] = uploaded_file.name

    active_hashes = list({f_hash for _, f_hash in current_files})

    selected_doc = st.selectbox(
        "🎯 Filter by Document (Optional):",
        options=["All Documents"] + list(name_to_hashes.keys()),
        index=0,
    )

    def retrieve_and_format_context(inputs: dict) -> dict:
        question = inputs["question"]
        doc_filter = inputs.get("doc_filter", "All Documents")

        if doc_filter == "All Documents":
            target_hashes = active_hashes
        else:
            target_hashes = list(name_to_hashes.get(doc_filter, []))

        if not target_hashes:
            return {"context": "", "sources": []}

        if len(target_hashes) == 1:
            pinecone_filter = {"file_hash": {"$eq": target_hashes[0]}}
        else:
            pinecone_filter = {"file_hash": {"$in": target_hashes}}

        query_vector = embedding_model.embed_query(question)
        response = index.query(
            vector=query_vector,
            top_k=TOP_K,
            include_metadata=True,
            namespace=PINECONE_NAMESPACE,
            filter=pinecone_filter,
        )

        filtered_matches = [
            m
            for m in response.get("matches", [])
            if m.get("score", 0) >= SCORE_THRESHOLD
        ]

        if not filtered_matches:
            return {"context": "", "sources": []}

        context_blocks = []
        sources = []
        for i, match in enumerate(filtered_matches, 1):
            meta = match["metadata"]
            source_file = hash_to_name.get(
                meta.get("file_hash"),
                meta.get("source", "Uploaded Document"),
            )
            doc_type = meta.get("doc_type", "pdf")
            content_type = meta.get("content_type", "text")

            if doc_type == "image":
                tag = f"[Source {i} (Image: {source_file} | Type: {content_type.upper()})]"
                citation = (
                    f"🖼️ **{source_file}** ({content_type.upper()}) "
                    f"(Relevance: {match.get('score', 0):.2f})"
                )
            else:
                page_num = meta.get("page_number", meta.get("page", None))
                page_info = f", Page {page_num}" if page_num is not None else ""
                tag = f"[Source {i} (Document: {source_file}{page_info})]"
                citation = (
                    f"📄 **{source_file}**{page_info} "
                    f"(Relevance: {match.get('score', 0):.2f})"
                )

            context_blocks.append(f"{tag}\n{meta.get('text', '')}")
            sources.append(citation)

        return {
            "context": "\n\n".join(context_blocks),
            "sources": sources,
        }

    prompt = get_rag_prompt()
    output_parser = StrOutputParser()

    def run_rag_pipeline(question: str, doc_filter: str):
        retrieved = retrieve_and_format_context(
            {"question": question, "doc_filter": doc_filter}
        )
        if not retrieved["context"]:
            return (
                "⚠️ No relevant information found in the uploaded documents for this query.",
                [],
            )

        chain = prompt | llm | output_parser
        answer = chain.invoke(
            {
                "context": retrieved["context"],
                "question": question,
            }
        )
        return answer, retrieved["sources"]

    query = st.text_input("Ask a question about the documents:")
    if query:
        with st.spinner("Searching documents & generating answer..."):
            try:
                answer, sources = run_rag_pipeline(query, selected_doc)
                st.write("### Answer:")
                if answer.startswith("⚠️"):
                    st.warning(answer)
                else:
                    st.info(answer)
                    if sources:
                        with st.expander("📍 View Retrieved Sources & Citation Scores"):
                            for src in sources:
                                st.write(src)
            except Exception as e:
                _display_query_error(e)
