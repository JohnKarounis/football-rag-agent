"""In-memory cache of answers to first questions, keyed by the normalized question"""

from football_rag.agent_graph import NOT_FOUND

answer_cache = {}

def normalize_question(question):
    """Lowercase the question and trim spaces, so trivially different copies match."""
    question = question.strip().lower()
    return question


def get_cached_answer(question):
    """Return the stored answer for this question, or None if it isn't cached."""
    key = normalize_question(question)
    return answer_cache.get(key)


def store_answer(question, answer):
    """Store the answer under the normalized question; NOT_FOUND is never stored."""
    if answer == NOT_FOUND:
        return 
    key = normalize_question(question)
    answer_cache[key] = answer