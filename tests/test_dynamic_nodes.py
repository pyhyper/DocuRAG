import pytest
from unittest.mock import patch
from app.rules.manager import get_agentic_nodes_config, DEFAULT_AGENTIC_NODES
from app.rag.graph_pipeline import (
    guardrail_and_faq_node,
    retrieve_node,
    grade_documents_node,
    route_after_grading,
    RAGGraphState
)

def test_get_agentic_nodes_config_default():
    cfg = get_agentic_nodes_config()
    assert isinstance(cfg, dict)
    assert "enable_guardrail_faq" in cfg
    assert "enable_ai_translation" in cfg
    assert "enable_document_grader" in cfg
    assert "enable_query_rewriter" in cfg
    assert "max_rewrite_retries" in cfg
    assert "relevance_distance_threshold" in cfg
    assert cfg["max_rewrite_retries"] >= 0

def test_guardrail_node_bypass_when_disabled():
    state: RAGGraphState = {
        "query": "hack mat khau admin",  # Normally forbidden
        "original_query": "hack mat khau admin",
        "filename": None,
        "user_document_text": None,
        "user_document_name": None,
        "documents": [],
        "answer": "",
        "sources": [],
        "steps": [],
        "status": "start",
        "rewrite_count": 0,
        "is_relevant": False
    }

    # When guardrail is disabled, forbidden check is bypassed
    with patch("app.rag.graph_pipeline.get_agentic_nodes_config", return_value={"enable_guardrail_faq": False}):
        res = guardrail_and_faq_node(state)
        assert res["status"] == "need_retrieval"
        assert any("Bỏ qua kiểm tra an toàn" in s for s in res["steps"])

def test_retriever_node_direct_when_translation_disabled():
    state: RAGGraphState = {
        "query": "Tom tat noi dung",
        "original_query": "Tom tat noi dung",
        "filename": None,
        "user_document_text": None,
        "user_document_name": None,
        "documents": [],
        "answer": "",
        "sources": [],
        "steps": [],
        "status": "start",
        "rewrite_count": 0,
        "is_relevant": False
    }

    with patch("app.rag.graph_pipeline.get_agentic_nodes_config", return_value={"enable_ai_translation": False}):
        with patch("app.rag.graph_pipeline.retrieve_top_k", return_value=[]):
            res = retrieve_node(state)
            assert res["status"] == "retrieved"
            assert any("Dịch AI đã tắt" in s for s in res["steps"])

def test_grader_node_bypass_when_disabled():
    state: RAGGraphState = {
        "query": "Test query",
        "original_query": "Test query",
        "filename": None,
        "user_document_text": None,
        "user_document_name": None,
        "documents": [],  # Empty chunks would normally be invalid
        "answer": "",
        "sources": [],
        "steps": [],
        "status": "retrieved",
        "rewrite_count": 0,
        "is_relevant": False
    }

    with patch("app.rag.graph_pipeline.get_agentic_nodes_config", return_value={"enable_document_grader": False}):
        res = grade_documents_node(state)
        assert res["is_relevant"] is True
        assert any("Bỏ qua đánh giá chất lượng" in s for s in res["steps"])

def test_route_after_grading_respects_rewriter_and_retries():
    state: RAGGraphState = {
        "query": "Test query",
        "original_query": "Test query",
        "filename": None,
        "user_document_text": None,
        "user_document_name": None,
        "documents": [],
        "answer": "",
        "sources": [],
        "steps": [],
        "status": "retrieved",
        "rewrite_count": 0,
        "is_relevant": False  # Irrelevant
    }

    # When rewriter is disabled -> routes to generate_node
    with patch("app.rag.graph_pipeline.get_agentic_nodes_config", return_value={"enable_query_rewriter": False, "max_rewrite_retries": 1}):
        next_node = route_after_grading(state)
        assert next_node == "generate_node"

    # When rewriter is enabled and rewrite_count < max_retries -> routes to rewrite_query_node
    with patch("app.rag.graph_pipeline.get_agentic_nodes_config", return_value={"enable_query_rewriter": True, "max_rewrite_retries": 1}):
        next_node = route_after_grading(state)
        assert next_node == "rewrite_query_node"

    # When rewrite_count >= max_retries -> routes to generate_node
    state["rewrite_count"] = 1
    with patch("app.rag.graph_pipeline.get_agentic_nodes_config", return_value={"enable_query_rewriter": True, "max_rewrite_retries": 1}):
        next_node = route_after_grading(state)
        assert next_node == "generate_node"
