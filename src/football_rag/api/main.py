"""FastAPI serves the LangGraph agent over HTTP."""

import logging
import time
import uuid

from fastapi import FastAPI

from football_rag.api.schemas import AskRequest, AskResponse
from football_rag.agent_graph import run_graph_with_usage, save_turn, get_turn_messages, NOT_FOUND
from football_rag.cache import get_cached_turn, store_turn

logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(name)s: %(message)s')
logger = logging.getLogger(__name__)

app = FastAPI(title='Football RAG Agent API', version='0.1.0')


@app.get('/health')
def health():
    """Liveness check: returns ok if the server is up."""
    return {'status': 'ok'}


@app.post('/v1/ask', response_model=AskResponse)
def ask(request: AskRequest) -> AskResponse:
    """Ask the agent a question (first questions may be answered from the cache) and reply with the answer, latency, token usage and whether it was cached."""
    question = request.question
    conversation_id = request.conversation_id
    is_new_conversation = conversation_id is None

    if is_new_conversation:
        conversation_id = str(uuid.uuid4())
    start_time = time.perf_counter()
    cached_turn = None

    if is_new_conversation:
        cached_turn = get_cached_turn(question)

    if cached_turn is not None:
        save_turn(conversation_id, cached_turn)
        answer = cached_turn[-1].content
        input_tokens = 0
        output_tokens = 0
        cached = True
    else:
        answer, input_tokens, output_tokens = run_graph_with_usage(question, conversation_id)
        cached = False
        if is_new_conversation and answer != NOT_FOUND:
            turn_messages = get_turn_messages(conversation_id)
            store_turn(question, turn_messages)

    latency_ms = (time.perf_counter() - start_time) * 1000
    logger.info(f'Answered question chars={len(question)} in {latency_ms:.0f}ms, tokens in={input_tokens} out={output_tokens} cached={cached}')
    return AskResponse(answer=answer, latency_ms=latency_ms, input_tokens=input_tokens, output_tokens=output_tokens, conversation_id=conversation_id, cached=cached)
