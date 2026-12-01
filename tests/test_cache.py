"""Tests for the answer cache."""

from langchain_core.messages import HumanMessage, AIMessage

from football_rag import cache
from football_rag.cache import normalize_question, get_cached_turn, store_turn
from football_rag.agent_graph import NOT_FOUND

def test_normalize_question():
    """Trailing spaces and capital letters are removed."""
    assert normalize_question(' Who Won Euro 2024?') == 'who won euro 2024?'


def test_stored_turn_is_found(monkeypatch):
    """A stored turn is found again under a differently written copy of the question."""
    monkeypatch.setattr(cache, 'answer_cache', {})
    turn = [HumanMessage(content='Who won Euro 2024?'), AIMessage(content='Spain')]
    store_turn('Who won Euro 2024?', turn)
    assert get_cached_turn(' who won EURO 2024?') == turn


def test_not_found_is_not_stored(monkeypatch):
    """A turn ending in NOT_FOUND is never cached, so the question is asked again next time."""
    monkeypatch.setattr(cache, 'answer_cache', {})
    turn = [HumanMessage(content='Who scored the winner?'), AIMessage(content=NOT_FOUND)]
    store_turn('Who scored the winner?', turn)
    assert get_cached_turn('Who scored the winner?') is None
