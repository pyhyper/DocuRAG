from app.rag.pipeline import query_pipeline
from app.rag.graph_pipeline import get_rag_graph

def test_langgraph_graph_compilation():
    graph = get_rag_graph()
    assert graph is not None

def test_guardrail_faq_in_both_engines():
    # Native engine
    res_native = query_pipeline("hotline liên hệ là gì?", rag_mode="native")
    assert "1900 6868" in res_native["answer"]
    assert res_native["rag_mode"] == "native"
    assert len(res_native["steps"]) > 0

    # LangGraph engine
    res_graph = query_pipeline("hotline liên hệ là gì?", rag_mode="langgraph")
    assert "1900 6868" in res_graph["answer"]
    assert res_graph["rag_mode"] == "langgraph"
    assert len(res_graph["steps"]) >= 2
    assert any("Guardrail" in s for s in res_graph["steps"])
