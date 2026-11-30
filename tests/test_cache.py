"""Tests for the answer cache."""

from football_rag import cache
from football_rag.cache import normalize_question, get_cached_answer, store_answer
from football_rag.agent_graph import NOT_FOUND

def test_normalize_question():
    """Trailing spaces and capital letters are removed."""
    assert normalize_question(' Who Won Euro 2024?') == 'who won euro 2024?'


def test_stored_answer_is_found(monkeypatch):
    """A stored answer is found again under a differently written copy of the question."""
    monkeypatch.setattr(cache, 'answer_cache', {})
    store_answer('Who won Euro 2024?', 'Spain')
    assert get_cached_answer(' who won EURO 2024?') == 'Spain'


def test_not_found_is_not_stored(monkeypatch):
    """NOT_FOUND is never cached, so the question is asked again next time."""
    monkeypatch.setattr(cache, 'answer_cache', {})
    store_answer('Who scored the winner?', NOT_FOUND)
    assert get_cached_answer('Who scored the winner?') is None
