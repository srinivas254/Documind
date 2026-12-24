from app.models.llm_model import model
from langchain_core.messages import SystemMessage, HumanMessage
from app.exceptions.myExceptions import LLMGenerationException
from pathlib import Path
import logging

logger = logging.getLogger(__name__)

PROMPT_PATH = Path(__file__).resolve().parent.parent / "utils" / "system_prompt.txt"
SYSTEM_PROMPT = PROMPT_PATH.read_text(encoding="utf-8")

async def llm_retrieval(context: str, query: str) -> str:

    system_message = SystemMessage(
        content=SYSTEM_PROMPT
    )

    human_message = HumanMessage(
        content=f"""
        Retrieved context:
        {context}

        User question:
        {query}
        """
    )

    messages = [system_message, human_message]

    try:
        response = await model.ainvoke(messages)

        logger.info("LLM response generated successfully")

        return response.content

    except Exception as exc:
        logger.exception("LLM response generation failed")

        raise LLMGenerationException(
            500, "LLM was unable to generate answer"
        ) from exc