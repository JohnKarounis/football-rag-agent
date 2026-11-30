"""In-memory cache of answers to first questions, keyed by the normalized question"""

answer_cache = {}

def normalize_question(question):
    """Lowercase the question and trim spaces, so trivially different copies match."""
    question = question.strip().lower()
    return question