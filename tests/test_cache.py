from football_rag import cache
from football_rag.cache import normalize_question, get_cached_answer, store_answer
from football_rag.agent_graph import NOT_FOUND

def test_normalize_question():
    assert normalize_question(' Who Won Euro 2024?') == 'who won euro 2024?'