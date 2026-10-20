import pytest
from app.rag.translator import MultilingualTranslator, clean_query

def test_clean_query():
    assert clean_query("Hãy cho tôi hỏi kỹ năng của ứng viên?") == "kỹ năng của ứng viên"
    assert clean_query("Please tell me about the financial report!") == "the financial report"
    assert clean_query("Vui lòng cho mình biết thông tin?") == "thông tin"

def test_multilingual_translator_clean_query():
    assert MultilingualTranslator.clean_query("Làm ơn cho tôi hỏi kinh nghiệm làm việc?") == "kinh nghiệm làm việc"

def test_dynamic_translation_caching(monkeypatch):
    # Mock LLM keyword translation to test dynamic pipeline without requiring GPU/weights
    called = []
    def fake_llm_translate(query: str) -> str:
        called.append(query)
        return "candidate skills work experience"
        
    monkeypatch.setattr("app.llm.generator.llm_translate_keywords", fake_llm_translate)
    
    # First call: calls mock
    kw1 = MultilingualTranslator.translate_to_english("Kỹ năng của ứng viên")
    assert "candidate skills" in kw1
    assert len(called) == 1
    
    # Second call with same query: hit LRU cache (0 calls)
    kw2 = MultilingualTranslator.translate_to_english("Kỹ năng của ứng viên")
    assert kw2 == kw1
    assert len(called) == 1  # Cache hit, no second LLM call!
