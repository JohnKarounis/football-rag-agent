"""In-memory cache of first-question turns, keyed by the normalized question."""

from football_rag.agent_graph import NOT_FOUND

answer_cache = {}

def normalize_question(question):
    """Lowercase the question and trim spaces, so trivially different copies match."""
    question = question.strip().lower()
    return question


def get_cached_turn(question):
    """Return the stored turn's messages for this question, or None if it isn't cached."""
    key = normalize_question(question)
    return answer_cache.get(key)


def store_turn(question, messages):
    """Store the turn's messages under the normalized question; turns ending in NOT_FOUND are never stored."""
    if messages[-1].content == NOT_FOUND:
        return 
    key = normalize_question(question)
    answer_cache[key] = messages