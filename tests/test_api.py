"""Tests for the API endpoints."""

from fastapi.testclient import TestClient
from langchain_core.messages import HumanMessage, AIMessage

from football_rag import cache
from football_rag.api import main
from football_rag.api.schemas import MAX_QUESTION_CHARS
from football_rag.agent_graph import NOT_FOUND

client = TestClient(main.app)
FAKE_ANSWER = "Spain won Euro 2024" 
FAKE_INPUT_TOKENS = 100
FAKE_OUTPUT_TOKENS = 20

def fake_agent(question, thread_id=None):
    """Stand-in for run_graph_with_usage: ignores the question and returns a fixed answer and token counts."""
    return FAKE_ANSWER, FAKE_INPUT_TOKENS, FAKE_OUTPUT_TOKENS


def fake_turn_messages(thread_id):
    """Stand-in for get_turn_messages: the fake agent never writes the thread, so return a fixed question and answer."""
    return [HumanMessage(content='Who won Euro 2024?'), AIMessage(content=FAKE_ANSWER)]


def test_health():
    """/health returns 200 with status ok."""
    response = client.get('/health')
    assert response.status_code == 200
    assert response.json() == {'status': 'ok'}


def test_ask_returns_answer(monkeypatch):
    """/v1/ask returns the answer, latency and token usage."""
    monkeypatch.setattr(main, 'run_graph_with_usage', fake_agent)
    monkeypatch.setattr(main, 'get_turn_messages', fake_turn_messages)
    monkeypatch.setattr(cache, 'answer_cache', {})
    response = client.post('/v1/ask', json={'question': 'Who won Euro 2024?'})
    body = response.json()
    assert response.status_code == 200
    assert body['answer'] == FAKE_ANSWER
    assert 'latency_ms' in body
    assert 'conversation_id' in body
    assert body['input_tokens'] == FAKE_INPUT_TOKENS
    assert body['output_tokens'] == FAKE_OUTPUT_TOKENS


def test_ask_rejects_empty_question():
    """An empty question is rejected with 422."""
    response = client.post('/v1/ask', json={'question': ''})
    assert response.status_code == 422


def test_ask_rejects_long_question():
    """A long question is rejected with 422."""
    long_question = 'a' * (MAX_QUESTION_CHARS + 1)
    response = client.post('/v1/ask', json={'question': long_question})
    assert response.status_code == 422


def test_ask_keeps_conversation_id(monkeypatch):
    """A conversation id sent by the client is returned unchanged."""
    monkeypatch.setattr(main, 'run_graph_with_usage', fake_agent)
    response = client.post('/v1/ask', json={'question': 'Who won Euro 2024?', 'conversation_id': 'abc'})
    body = response.json()
    assert response.status_code == 200
    assert body['conversation_id'] == 'abc'


def test_repeated_question_is_cached(monkeypatch):
    """The same first question twice: the second answer comes from the cache."""
    monkeypatch.setattr(main, 'run_graph_with_usage', fake_agent)
    monkeypatch.setattr(main, 'get_turn_messages', fake_turn_messages)
    monkeypatch.setattr(cache, 'answer_cache', {})
    first_response = client.post('/v1/ask', json={'question': 'Who won Euro 2024?'})
    first_body = first_response.json()
    second_response = client.post('/v1/ask', json={'question': 'Who won Euro 2024?'})
    second_body = second_response.json()
    assert first_body['cached'] is False
    assert second_body['cached'] is True
    assert second_body['answer'] == FAKE_ANSWER


def test_follow_up_is_not_cached(monkeypatch):
    """Questions in an existing conversation are never cached."""
    monkeypatch.setattr(main, 'run_graph_with_usage', fake_agent)
    monkeypatch.setattr(cache, 'answer_cache', {})
    first_response = client.post('/v1/ask', json={'question': 'Who won Euro 2024?', 'conversation_id': 'abc'})
    first_body = first_response.json()
    second_response = client.post('/v1/ask', json={'question': 'Who won Euro 2024?', 'conversation_id': 'abc'})
    second_body = second_response.json()
    assert second_body['cached'] is False


def fake_agent_not_found(question, thread_id=None):
    """Stand-in for run_graph_with_usage when the agent gives up (e.g. at the step limit)."""
    return NOT_FOUND, 0, 0


def fake_unfinished_turn(thread_id):
    """Stand-in for get_turn_messages after a step-limit failure: the thread stops mid-search, without NOT_FOUND."""
    return [HumanMessage(content='loop?'), AIMessage(content='')]


def test_step_limit_answer_is_not_cached(monkeypatch):
    """A step-limit failure is never cached, so the same question runs the agent again."""
    monkeypatch.setattr(main, 'run_graph_with_usage', fake_agent_not_found)
    monkeypatch.setattr(main, 'get_turn_messages', fake_unfinished_turn)
    monkeypatch.setattr(cache, 'answer_cache', {})
    first_response = client.post('/v1/ask', json={'question': 'loop?'})
    first_body = first_response.json()
    second_response = client.post('/v1/ask', json={'question': 'loop?'})
    second_body = second_response.json()
    assert second_body['cached'] is False
