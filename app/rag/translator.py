"""
Dynamic Multilingual Translation & Cross-Lingual Query Optimizer for TDnook RAG.

Design Philosophy:
- Zero static/hardcoded keyword mappings.
- 100% Dynamic: Any language (Vietnamese, French, Japanese, Spanish, etc.)
  is dynamically converted into clean English search keywords using local LLM.
- High-Performance: Cached with LRU memory cache (0ms for repeated/similar queries).
"""

import re
import logging
from functools import lru_cache

logger = logging.getLogger(__name__)


def clean_query(query: str) -> str:
    """
    Strips conversational prefixes in any language.
    """
    clean = re.sub(
        r"^(hãy|vui lòng|làm ơn|cho tôi hỏi|cho mình biết|bạn có biết|please|can you tell me|what is|tell me about|\s+)+",
        "",
        query,
        flags=re.IGNORECASE
    ).strip()
    return re.sub(r"[?!.,;]+$", "", clean).strip()


@lru_cache(maxsize=1024)
def _cached_dynamic_translate(clean_q: str) -> str:
    """
    Calls local LLM to dynamically translate and extract English vector search keywords.
    LRU Cache ensures instant 0ms responses without redundant LLM calls.
    """
    from app.llm.generator import llm_translate_keywords
    try:
        keywords = llm_translate_keywords(clean_q)
        return keywords.strip()
    except Exception as e:
        logger.warning(f"[DynamicTranslator] Error translating query '{clean_q}': {e}")
        return ""


class MultilingualTranslator:
    """
    Pure Dynamic AI Translation Engine for cross-lingual vector search.
    """

    @classmethod
    def clean_query(cls, query: str) -> str:
        return clean_query(query)

    @classmethod
    def translate_to_english(cls, query: str) -> str:
        """
        Dynamically extracts English search keywords using local LLM.
        """
        return cls.translate_to_english_keywords(query)

    @classmethod
    def translate_to_english_keywords(cls, query: str) -> str:
        """
        Dynamically extracts English search keywords using local LLM.
        """
        cleaned = cls.clean_query(query)
        if not cleaned:
            return ""
        return _cached_dynamic_translate(cleaned)

    @classmethod
    def build_dynamic_search_query(cls, query: str) -> str:
        """
        Produces an enriched search query with dynamic English keywords.
        """
        cleaned = cls.clean_query(query)
        english_keywords = cls.translate_to_english_keywords(cleaned)
        if english_keywords and english_keywords.lower() != cleaned.lower():
            return f"{cleaned} {english_keywords}"
        return cleaned

    @classmethod
    def optimize_bilingual_query(cls, query: str, rules: dict = None) -> str:
        """
        Backward-compatible helper that delegates strictly to dynamic translation.
        """
        return cls.build_dynamic_search_query(query)
