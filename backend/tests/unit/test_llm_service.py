
import pytest

from unittest.mock import MagicMock, AsyncMock

from app.services import llm_service
from app.services.llm_service import llm_retrieval
from app.exceptions.myExceptions import LLMGenerationException
from langchain_core.messages import SystemMessage, HumanMessage


@pytest.fixture
def mock_llm(monkeypatch):
    mock_model = MagicMock()
    mock_model.ainvoke = AsyncMock()

    monkeypatch.setattr(
        llm_service,
        "model",
        mock_model
    )

    return mock_model


@pytest.fixture
def sample_context():
    return "Python is a programming language."


@pytest.fixture
def sample_query():
    return "What is Python?"


@pytest.fixture
def sample_response():
    response = MagicMock()
    response.content = "Python is a programming language."
    return response


# 1. Successful LLM response generation
@pytest.mark.asyncio
async def test_llm_retrieval_success(
    mock_llm,
    sample_context,
    sample_query,
    sample_response
):
    mock_llm.ainvoke.return_value = sample_response

    result = await llm_retrieval(sample_context, sample_query)

    assert result == sample_response.content


# 2. Verify LLM is invoked exactly once
@pytest.mark.asyncio
async def test_llm_invoked_once(
    mock_llm,
    sample_context,
    sample_query,
    sample_response
):
    mock_llm.ainvoke.return_value = sample_response

    await llm_retrieval(sample_context, sample_query)

    mock_llm.ainvoke.assert_awaited_once()


# 3. Verify system message is passed
@pytest.mark.asyncio
async def test_system_message_is_passed(
    mock_llm,
    sample_context,
    sample_query,
    sample_response
):
    mock_llm.ainvoke.return_value = sample_response

    await llm_retrieval(sample_context, sample_query)

    messages = mock_llm.ainvoke.call_args.args[0]

    assert isinstance(messages[0], SystemMessage)
    assert messages[0].content == llm_service.SYSTEM_PROMPT


# 4. Verify human message is passed
@pytest.mark.asyncio
async def test_human_message_is_passed(
    mock_llm,
    sample_context,
    sample_query,
    sample_response
):
    mock_llm.ainvoke.return_value = sample_response

    await llm_retrieval(sample_context, sample_query)

    messages = mock_llm.ainvoke.call_args.args[0]

    assert isinstance(messages[1], HumanMessage)


# 5. Verify retrieved context is included
@pytest.mark.asyncio
async def test_context_is_included_in_human_message(
    mock_llm,
    sample_context,
    sample_query,
    sample_response
):
    mock_llm.ainvoke.return_value = sample_response

    await llm_retrieval(sample_context, sample_query)

    messages = mock_llm.ainvoke.call_args.args[0]

    assert sample_context in messages[1].content


# 6. Verify user query is included
@pytest.mark.asyncio
async def test_query_is_included_in_human_message(
    mock_llm,
    sample_context,
    sample_query,
    sample_response
):
    mock_llm.ainvoke.return_value = sample_response

    await llm_retrieval(sample_context, sample_query)

    messages = mock_llm.ainvoke.call_args.args[0]

    assert sample_query in messages[1].content


# 7. Verify both messages are passed in correct order
@pytest.mark.asyncio
async def test_message_order(
    mock_llm,
    sample_context,
    sample_query,
    sample_response
):
    mock_llm.ainvoke.return_value = sample_response

    await llm_retrieval(sample_context, sample_query)

    messages = mock_llm.ainvoke.call_args.args[0]

    assert len(messages) == 2
    assert isinstance(messages[0], SystemMessage)
    assert isinstance(messages[1], HumanMessage)


# 8. Verify only response content is returned
@pytest.mark.asyncio
async def test_returns_response_content(
    mock_llm,
    sample_context,
    sample_query
):
    mock_response = MagicMock()
    mock_response.content = "Generated answer"

    mock_llm.ainvoke.return_value = mock_response

    result = await llm_retrieval(sample_context, sample_query)

    assert result == "Generated answer"
    assert isinstance(result, str)


# 9. Verify empty context is accepted
@pytest.mark.asyncio
async def test_empty_context(
    mock_llm,
    sample_query,
    sample_response
):
    mock_llm.ainvoke.return_value = sample_response

    result = await llm_retrieval("", sample_query)

    messages = mock_llm.ainvoke.call_args.args[0]

    assert result == sample_response.content
    assert "Retrieved context:" in messages[1].content


# 10. Verify empty query is accepted
@pytest.mark.asyncio
async def test_empty_query(
    mock_llm,
    sample_context,
    sample_response
):
    mock_llm.ainvoke.return_value = sample_response

    result = await llm_retrieval(sample_context, "")

    messages = mock_llm.ainvoke.call_args.args[0]

    assert result == sample_response.content
    assert "User question:" in messages[1].content


# 11. LLM invocation failure
@pytest.mark.asyncio
async def test_llm_generation_failure(
    mock_llm,
    sample_context,
    sample_query
):
    mock_llm.ainvoke.side_effect = Exception("LLM unavailable")

    with pytest.raises(LLMGenerationException) as exc_info:
        await llm_retrieval(sample_context, sample_query)

    assert isinstance(exc_info.value.__cause__, Exception)
    mock_llm.ainvoke.assert_awaited_once()


# 12. Verify original exception is preserved
@pytest.mark.asyncio
async def test_llm_exception_chaining(
    mock_llm,
    sample_context,
    sample_query
):
    original_exception = RuntimeError("Connection timeout")
    mock_llm.ainvoke.side_effect = original_exception

    with pytest.raises(LLMGenerationException) as exc_info:
        await llm_retrieval(sample_context, sample_query)

    assert exc_info.value.__cause__ is original_exception
