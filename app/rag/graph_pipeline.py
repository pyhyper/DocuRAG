import logging
import re
from typing import TypedDict, List, Dict, Any, Optional
from langgraph.graph import StateGraph, END
from app.rag.retriever import retrieve_top_k
from app.llm.generator import generate_answer, llm_translate_keywords
from app.rules.manager import check_guardrails_and_faq, get_business_rules, get_agentic_nodes_config
from app.rag.translator import MultilingualTranslator

logger = logging.getLogger(__name__)

# =====================================================================
# 1. GRAPH STATE DEFINITION
# =====================================================================
class RAGGraphState(TypedDict):
    query: str
    original_query: str
    filename: Optional[str]
    user_document_text: Optional[str]
    user_document_name: Optional[str]
    documents: List[Dict[str, Any]]
    answer: str
    sources: List[Dict[str, Any]]
    steps: List[str]
    status: str
    rewrite_count: int
    is_relevant: bool


# =====================================================================
# 2. GRAPH NODES IMPLEMENTATION
# =====================================================================

def guardrail_and_faq_node(state: RAGGraphState) -> Dict[str, Any]:
    """
    Node 1: Evaluates business policies, forbidden keywords, and instant FAQ matches.
    Can be bypassed dynamically if Admin disables enable_guardrail_faq.
    """
    steps = list(state.get("steps", []))
    config = get_agentic_nodes_config()
    
    if not config.get("enable_guardrail_faq", True):
        steps.append("[Node: Guardrail & FAQ] Bỏ qua kiểm tra an toàn & FAQ (Admin đã tắt)")
        return {
            "status": "need_retrieval",
            "steps": steps
        }

    query = state["query"]
    guardrail_res = check_guardrails_and_faq(query)
    
    if guardrail_res is not None:
        steps.append("[Node: Guardrail & FAQ] Kích hoạt trực tiếp từ Quy định nghiệp vụ / FAQ định sẵn (không cần LLM)")
        return {
            "answer": guardrail_res.get("answer", ""),
            "sources": guardrail_res.get("sources", []),
            "status": "direct_response",
            "steps": steps
        }
        
    steps.append("[Node: Guardrail & FAQ] Kiểm tra an toàn đạt chuẩn -> Tiếp tục luồng tra cứu tài liệu")
    return {
        "status": "need_retrieval",
        "steps": steps
    }


def retrieve_node(state: RAGGraphState) -> Dict[str, Any]:
    """
    Node 2: Semantic vector search on ChromaDB for relevant knowledge chunks.
    Dynamically converts query to English if enable_ai_translation is enabled by Admin.
    """
    query = state["query"]
    filename = state.get("filename")
    steps = list(state.get("steps", []))
    config = get_agentic_nodes_config()
    enable_translation = config.get("enable_ai_translation", True)
    
    if enable_translation:
        search_query = MultilingualTranslator.translate_to_english(query)
        if not search_query:
            search_query = query
    else:
        search_query = query
        
    try:
        chunks = retrieve_top_k(query, filename=filename)
        if enable_translation and search_query.lower() != query.lower():
            en_chunks = retrieve_top_k(search_query, filename=filename)
            all_chunks = {}
            for c in chunks + en_chunks:
                key = (c.get("metadata", {}).get("filename"), c.get("metadata", {}).get("page", 1), c.get("text", "")[:60])
                if key not in all_chunks or (c.get("distance", 999) < all_chunks[key].get("distance", 999)):
                    all_chunks[key] = c
            chunks = sorted(all_chunks.values(), key=lambda x: x.get("distance", 999))[:5]
    except Exception as e:
        logger.error(f"[LangGraph:retrieve_node] Retrieval failed: {e}")
        chunks = []
        
    if enable_translation and search_query.lower() != query.lower():
        steps.append(f"[Node: Retriever] Tra cứu đa ngữ kết hợp: '{query}' + '{search_query}' (Thu được {len(chunks)} chunks)")
    elif not enable_translation:
        steps.append(f"[Node: Retriever] Tra cứu trực tiếp ChromaDB (Dịch AI đã tắt) cho '{query}' -> Thu được {len(chunks)} đoạn văn bản (chunks)")
    else:
        steps.append(f"[Node: Retriever] Tra cứu ChromaDB cho truy vấn '{query}' -> Thu được {len(chunks)} đoạn văn bản (chunks)")
        
    return {
        "documents": chunks,
        "status": "retrieved",
        "steps": steps
    }


def grade_documents_node(state: RAGGraphState) -> Dict[str, Any]:
    """
    Node 3: Evaluates whether the retrieved documents or user-attached file contain relevant context.
    Can be bypassed dynamically if Admin disables enable_document_grader.
    """
    steps = list(state.get("steps", []))
    config = get_agentic_nodes_config()
    
    # Check if Document Grader is enabled by Admin
    if not config.get("enable_document_grader", True):
        steps.append("[Node: Document Grader] Bỏ qua đánh giá chất lượng tài liệu (Admin đã tắt) -> Đánh giá: HỢP LỆ")
        return {
            "is_relevant": True,
            "steps": steps
        }

    chunks = state.get("documents", [])
    user_doc_text = state.get("user_document_text")
    rewrite_count = state.get("rewrite_count", 0)
    
    threshold = float(config.get("relevance_distance_threshold", 1.25))
    enable_rewriter = config.get("enable_query_rewriter", True)
    max_retries = int(config.get("max_rewrite_retries", 1)) if enable_rewriter else 0
    
    # If the user supplied an active session document, we always have base context
    if user_doc_text and user_doc_text.strip():
        steps.append(f"[Node: Document Grader] Phát hiện tài liệu đính kèm của phiên làm việc ({state.get('user_document_name', 'Tài liệu')}) -> Đánh giá: HỢP LỆ")
        return {
            "is_relevant": True,
            "steps": steps
        }
        
    # Dynamic Semantic Relevance Check
    if chunks and len(chunks) > 0:
        distances = [c.get("distance") for c in chunks if c.get("distance") is not None]
        best_distance = min(distances) if distances else 1.0

        if best_distance <= threshold:
            relevant_chunks = [c for c in chunks if c.get("distance", 1.0) <= threshold + 0.15]
            steps.append(f"[Node: Document Grader] Đánh giá {len(chunks)} đoạn trích xuất từ kho hệ thống -> Đánh giá: HỢP LỆ (Khoảng cách dist={best_distance:.2f} <= {threshold})")
            return {
                "is_relevant": True,
                "documents": relevant_chunks or chunks,
                "steps": steps
            }
        else:
            if rewrite_count < max_retries:
                steps.append(f"[Node: Document Grader] Khoảng cách ngữ nghĩa chưa tối ưu (dist={best_distance:.2f} > {threshold}) -> Kích hoạt viết lại câu hỏi (Self-Correction)")
                return {
                    "is_relevant": False,
                    "steps": steps
                }
            else:
                steps.append(f"[Node: Document Grader] Tài liệu không liên quan đến câu hỏi (dist={best_distance:.2f} > {threshold}) sau {rewrite_count} lần thử -> Đánh giá: KHÔNG LIÊN QUAN")
                return {
                    "is_relevant": False,
                    "steps": steps
                }
        
    # No relevant chunks found
    if rewrite_count < max_retries:
        steps.append("[Node: Document Grader] Chưa tìm thấy đoạn văn bản phù hợp -> Kích hoạt viết lại truy vấn (Self-Correction Loop)")
        return {
            "is_relevant": False,
            "steps": steps
        }
    else:
        steps.append(f"[Node: Document Grader] Đã hoàn tất các vòng thử tìm kiếm (max={max_retries}) -> Đánh giá: KHÔNG LIÊN QUAN")
        return {
            "is_relevant": False,
            "steps": steps
        }


def rewrite_query_node(state: RAGGraphState) -> Dict[str, Any]:
    """
    Node 4: Self-RAG Query Rewriter node to optimize user's query for better vector recall.
    Uses local LLM to dynamically translate ANY language query into pure English search keywords if enabled.
    """
    query = state["query"]
    rewrite_count = state.get("rewrite_count", 0)
    steps = list(state.get("steps", []))
    config = get_agentic_nodes_config()
    enable_translation = config.get("enable_ai_translation", True)
    
    if enable_translation:
        clean_q = MultilingualTranslator.translate_to_english(query)
    else:
        clean_q = MultilingualTranslator.clean_query(query)
        
    if not clean_q or clean_q.lower() == query.lower():
        clean_q = MultilingualTranslator.clean_query(query)
        
    steps.append(f"[Node: Query Rewriter] Tối ưu hóa truy vấn: '{query}' -> '{clean_q}' (Thử lại lần {rewrite_count + 1})")
    return {
        "query": clean_q,
        "rewrite_count": rewrite_count + 1,
        "steps": steps
    }


def generate_node(state: RAGGraphState) -> Dict[str, Any]:
    """
    Node 5: Final generation node using LLM with Business Rules & Multi-language compliance.
    Strict Mode: Refuses instantly when documents are irrelevant.
    """
    query = state.get("original_query", state["query"])
    retrieved_chunks = state.get("documents", [])
    user_document_text = state.get("user_document_text")
    user_document_name = state.get("user_document_name")
    is_relevant = state.get("is_relevant", True)
    steps = list(state.get("steps", []))
    
    rules = get_business_rules()
    strict_mode = rules.get("strict_mode", True)
    no_answer_msg = rules.get("no_answer_response", "Xin lỗi, thông tin bạn hỏi không có trong các tài liệu nội bộ được cung cấp. Tôi chỉ được phép trả lời dựa trên tài liệu của hệ thống.")
    
    # Strict mode enforcement:
    # If the documents are judged NOT relevant and the user did not attach an active session file, refuse immediately!
    if strict_mode and not is_relevant and not user_document_text:
        steps.append("[Node: Generator] Kích hoạt Strict Mode: Từ chối trả lời vì tài liệu không chứa thông tin phù hợp với câu hỏi")
        return {
            "answer": no_answer_msg,
            "sources": [],
            "status": "completed",
            "steps": steps
        }
        
    # Generate via LLM
    answer = generate_answer(
        query,
        retrieved_chunks,
        user_document_text=user_document_text,
        user_document_name=user_document_name
    )
    
    # Build unique sources
    sources = []
    if user_document_name and user_document_text:
        sources.append({
            "filename": f"[User File] {user_document_name}",
            "page": 1
        })
        
    for chunk in retrieved_chunks:
        if "metadata" in chunk and "filename" in chunk["metadata"]:
            sources.append({
                "filename": chunk["metadata"]["filename"],
                "page": chunk["metadata"].get("page", 1)
            })
            
    seen = set()
    unique_sources = []
    for s in sources:
        identifier = f"{s['filename']}_{s['page']}"
        if identifier not in seen:
            seen.add(identifier)
            unique_sources.append(s)
            
    # If the answer is a refusal / fallback, clear sources
    is_refusal = (
        no_answer_msg in answer 
        or "không có trong tài liệu" in answer.lower()
        or "không tìm thấy thông tin" in answer.lower()
        or "không có thông tin" in answer.lower()
    )
    if is_refusal:
        unique_sources = []
        steps.append("[Node: Generator] Nội dung câu hỏi nằm ngoài tài liệu -> Xóa nguồn trích dẫn")
    else:
        steps.append(f"[Node: Generator] Hoàn tất sinh câu trả lời với {len(unique_sources)} nguồn trích dẫn")
        
    return {
        "answer": answer,
        "sources": unique_sources,
        "status": "completed",
        "steps": steps
    }


# =====================================================================
# 3. CONDITIONAL ROUTING FUNCTIONS
# =====================================================================

def route_after_guardrail(state: RAGGraphState) -> str:
    """
    Decides whether to terminate early (guardrail/faq) or proceed to retrieval.
    """
    if state.get("status") == "direct_response":
        return END
    return "retrieve_node"


def route_after_grading(state: RAGGraphState) -> str:
    """
    Decides whether to re-write query (loop) or proceed to answer generation.
    Respects Admin dynamic config for enable_query_rewriter and max_rewrite_retries.
    """
    is_relevant = state.get("is_relevant", True)
    rewrite_count = state.get("rewrite_count", 0)
    config = get_agentic_nodes_config()
    
    enable_rewriter = config.get("enable_query_rewriter", True)
    max_retries = int(config.get("max_rewrite_retries", 1))
    
    if not is_relevant and enable_rewriter and rewrite_count < max_retries:
        return "rewrite_query_node"
    return "generate_node"


# =====================================================================
# 4. GRAPH COMPILATION & BUILDER
# =====================================================================

def build_rag_graph():
    """
    Constructs and compiles the LangGraph Agentic RAG workflow.
    """
    workflow = StateGraph(RAGGraphState)
    
    # Add Nodes
    workflow.add_node("guardrail_node", guardrail_and_faq_node)
    workflow.add_node("retrieve_node", retrieve_node)
    workflow.add_node("grade_node", grade_documents_node)
    workflow.add_node("rewrite_query_node", rewrite_query_node)
    workflow.add_node("generate_node", generate_node)
    
    # Define Entry Point
    workflow.set_entry_point("guardrail_node")
    
    # Define Edges
    workflow.add_conditional_edges(
        "guardrail_node",
        route_after_guardrail,
        {
            END: END,
            "retrieve_node": "retrieve_node"
        }
    )
    
    workflow.add_edge("retrieve_node", "grade_node")
    
    workflow.add_conditional_edges(
        "grade_node",
        route_after_grading,
        {
            "rewrite_query_node": "rewrite_query_node",
            "generate_node": "generate_node"
        }
    )
    
    # Feedback loop: Rewriter goes back to Retriever
    workflow.add_edge("rewrite_query_node", "retrieve_node")
    
    workflow.add_edge("generate_node", END)
    
    return workflow.compile()


# Lazy-loaded compiled graph instance
_compiled_graph = None

def get_rag_graph():
    global _compiled_graph
    if _compiled_graph is None:
        logger.info("Compiling LangGraph Agentic RAG StateGraph...")
        _compiled_graph = build_rag_graph()
        logger.info("LangGraph Agentic RAG StateGraph compiled successfully.")
    return _compiled_graph


# =====================================================================
# 5. EXECUTION ENTRYPOINT FOR PIPELINE
# =====================================================================

def run_langgraph_pipeline(
    query: str,
    filename: Optional[str] = None,
    user_document_text: Optional[str] = None,
    user_document_name: Optional[str] = None
) -> Dict[str, Any]:
    """
    Executes the LangGraph Agentic RAG workflow and returns answer, sources, and execution steps trace.
    """
    graph = get_rag_graph()
    
    initial_state: RAGGraphState = {
        "query": query,
        "original_query": query,
        "filename": filename,
        "user_document_text": user_document_text,
        "user_document_name": user_document_name,
        "documents": [],
        "answer": "",
        "sources": [],
        "steps": ["Khởi chạy luồng LangGraph Agentic RAG"],
        "status": "start",
        "rewrite_count": 0,
        "is_relevant": False
    }
    
    final_state = graph.invoke(initial_state)
    
    return {
        "answer": final_state.get("answer", ""),
        "sources": final_state.get("sources", []),
        "steps": final_state.get("steps", []),
        "rag_mode": "langgraph"
    }
