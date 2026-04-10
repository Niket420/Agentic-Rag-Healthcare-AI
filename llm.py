import ollama
from logging_config import get_logger


logger = get_logger(__name__)

def call_llm(prompt):
    try:
        logger.info("Sending prompt to LLM (chars=%d)", len(prompt))
        response = ollama.chat(
            model="phi3",
            messages=[{"role": "user", "content": prompt}]
        )
        logger.info("Received LLM response")
        return response["message"]["content"]
    except Exception:
        logger.exception("LLM request failed")
        raise