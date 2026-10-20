import os
import logging
from app.rag.loader import extract_pages_from_file
from app.rag.chunker import chunk_text
from app.rag.embeddings import get_embeddings_batch, get_embedding
from app.rag.vector_store import add_chunks_to_db
from app.rag.retriever import retrieve_top_k
from app.llm.generator import generate_answer
from app.rules.manager import check_guardrails_and_faq, get_business_rules

logger = logging.getLogger(__name__)

def ingest_document(file_path: str) -> int:
    """
    Ingests any supported document (PDF, Image, CSV, Excel, Word, TXT).
    """
    logger.info(f"===== Starting ingestion for: {file_path} =====")
    
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"File not found: {file_path}")
    
    pages = extract_pages_from_file(file_path)
    logger.info(f"Step 1 — Sections/Pages extracted: {len(pages)}")
    if not pages:
        raise ValueError(
            f"No text could be extracted from {os.path.basename(file_path)}. "
            "Please ensure the file contains readable text or clear images."
        )
    
    chunks = chunk_text(pages)
    logger.info(f"Step 2 — Chunks generated: {len(chunks)}")
    if not chunks:
        raise ValueError(f"No text chunks were produced from {os.path.basename(file_path)}.")
    
    texts = [chunk['text'] for chunk in chunks]
    batch_size = int(os.getenv("EMBEDDING_BATCH_SIZE", 32))
    
    logger.info(f"Step 3 — Generating {len(texts)} embeddings (batch_size={batch_size})...")
    embeddings = get_embeddings_batch(texts, batch_size=batch_size)
            
    if len(embeddings) != len(chunks):
        logger.warning("Mismatch in batch embeddings. Re-trying one-by-one as fallback.")
        embeddings = [get_embedding(t) for t in texts]
    
    logger.info("Step 4 — Adding to ChromaDB...")
    add_chunks_to_db(chunks, embeddings)
    
    logger.info(f"===== Ingestion complete. {len(chunks)} chunks stored. =====")
    return len(chunks)

def ingest_raw_text(title: str, text: str) -> int:
    """
    Ingests manual text entered by admin/user directly into vector store.
    """
    clean_title = title.strip() or "manual_snippet"
    if not clean_title.endswith(".txt"):
        clean_title = f"{clean_title}.txt"
        
    pages = [{
        "page_num": 1,
        "text": text.strip(),
        "filename": clean_title,
        "source": "manual_entry"
    }]
    
    chunks = chunk_text(pages)
    if not chunks:
        raise ValueError("Provided text is too short to chunk.")
        
    texts = [chunk['text'] for chunk in chunks]
    embeddings = get_embeddings_batch(texts)
    if len(embeddings) != len(chunks):
        embeddings = [get_embedding(t) for t in texts]
        
    add_chunks_to_db(chunks, embeddings)
    logger.info(f"Ingested manual text '{clean_title}' ({len(chunks)} chunks).")
    return len(chunks)

def query_pipeline(
    query: str,
    filename: str = None,
    user_document_text: str = None,
    user_document_name: str = None,
    rag_mode: str = None
) -> dict:
    """
    RAG pipeline router supporting Dual-Engine Architecture:
    1. 'native' (Default) - Lightweight, in-process, single-step execution optimized for local LLMs.
    2. 'langgraph' - Multi-step Agentic RAG workflow with state graph, self-grading, and query rewriting.
    """
    rules = get_business_rules()
    active_mode = (rag_mode or rules.get("rag_mode", "native")).lower().strip()
    
    logger.info(f"Processing query: '{query}' [Engine: {active_mode}] (filter filename={filename}, user_doc={user_document_name})")
    
    # -------------------------------------------------------------
    # ENGINE 1: LANGGRAPH AGENTIC RAG WORKFLOW
    # -------------------------------------------------------------
    if active_mode == "langgraph":
        try:
            from app.rag.graph_pipeline import run_langgraph_pipeline
            return run_langgraph_pipeline(
                query=query,
                filename=filename,
                user_document_text=user_document_text,
                user_document_name=user_document_name
            )
        except Exception as e:
            logger.error(f"LangGraph execution encountered an error: {e}. Falling back to Native RAG engine.", exc_info=True)
            # Fallback to native pipeline below
            
    # -------------------------------------------------------------
    # ENGINE 2: NATIVE HIGH-PERFORMANCE RAG PIPELINE
    # -------------------------------------------------------------
    # 1. Check Business Guardrails & Direct FAQ
    guardrail_res = check_guardrails_and_faq(query)
    if guardrail_res is not None:
        logger.info("Query answered directly by Business Guardrail / FAQ Rule.")
        return {
            "answer": guardrail_res.get("answer", ""),
            "sources": guardrail_res.get("sources", []),
            "steps": ["[Native Guardrail/FAQ] Khớp trực tiếp không qua LLM"],
            "rag_mode": "native"
        }
        
    # 2. Retrieve relevant chunks from Vector DB (System Knowledge)
    from app.rag.translator import MultilingualTranslator
    search_query = MultilingualTranslator.translate_to_english(query)
    retrieved_chunks = retrieve_top_k(query, filename=filename)
    if search_query and search_query.lower() != query.lower():
        try:
            en_chunks = retrieve_top_k(search_query, filename=filename)
            all_chunks = {}
            for c in retrieved_chunks + en_chunks:
                key = (c.get("metadata", {}).get("filename"), c.get("metadata", {}).get("page", 1), c.get("text", "")[:60])
                if key not in all_chunks or (c.get("distance", 999) < all_chunks[key].get("distance", 999)):
                    all_chunks[key] = c
            retrieved_chunks = sorted(all_chunks.values(), key=lambda x: x.get("distance", 999))[:5]
        except Exception:
            pass

    logger.info(f"Retrieved {len(retrieved_chunks)} relevant system knowledge chunks.")
    
    strict_mode = rules.get("strict_mode", True)
    no_answer_msg = rules.get("no_answer_response", "Xin lỗi, thông tin bạn hỏi không có trong các tài liệu nội bộ được cung cấp. Tôi chỉ được phép trả lời dựa trên tài liệu của hệ thống.")
    
    # Filter out chunks that exceed relevance distance threshold (cosine distance > 1.35 is unrelated noise)
    valid_chunks = [c for c in retrieved_chunks if c.get("distance") is None or c.get("distance") <= 1.35]
    
    # If in strict mode and neither user document nor system knowledge has content
    if strict_mode and not valid_chunks and not user_document_text:
        return {
            "answer": no_answer_msg,
            "sources": [],
            "steps": ["[Native RAG] Không tìm thấy tài liệu phù hợp (Khoảng cách vector vượt ngưỡng) -> Strict Mode kích hoạt"],
            "rag_mode": "native"
        }
        
    retrieved_chunks = valid_chunks
    
    # 3. Generate answer using LLM guided by Business Rules and Multi-Language constraints
    answer = generate_answer(
        query,
        retrieved_chunks,
        user_document_text=user_document_text,
        user_document_name=user_document_name
    )
    
    sources = []
    
    # Add User Document as source if used
    if user_document_name and user_document_text:
        sources.append({
            "filename": f"[User File] {user_document_name}",
            "page": 1
        })
        
    # Add System Knowledge sources
    for chunk in retrieved_chunks:
        sources.append({
            "filename": chunk["metadata"]["filename"],
            "page": chunk["metadata"]["page"]
        })
    
    seen = set()
    unique_sources = []
    for s in sources:
        identifier = f"{s['filename']}_{s['page']}"
        if identifier not in seen:
            seen.add(identifier)
            unique_sources.append(s)
            
    is_refusal = (
        no_answer_msg in answer 
        or "không có trong tài liệu" in answer.lower()
        or "không tìm thấy thông tin" in answer.lower()
        or "không có thông tin" in answer.lower()
    )
    if is_refusal:
        unique_sources = []
            
    return {
        "answer": answer,
        "sources": unique_sources,
        "steps": [
            f"[Native RAG] Tra cứu trực tiếp ({len(retrieved_chunks)} chunks)",
            f"[Native LLM] Sinh câu trả lời với {len(unique_sources)} nguồn trích dẫn"
        ],
        "rag_mode": "native"
    }
