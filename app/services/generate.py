from __future__ import annotations

import logging

from openai import OpenAI

from app.core.config import get_settings

logger = logging.getLogger("eka")

SYSTEM_PROMPT = (
    "You are an internal knowledge assistant. Answer ONLY using the provided context. "
    "If the context does not contain the answer, say you don't have that information. "
    "Be concise and do not invent details."
)


def confidence_from_score(top_score: float) -> str:
    if top_score >= 0.45:
        return "high"
    if top_score >= 0.30:
        return "medium"
    return "low"


def generate_answer(question: str, contexts: list[str], top_score: float) -> tuple[str, str]:
    """Return (answer, confidence). Falls back to extractive snippet if generation fails."""
    settings = get_settings()
    context_block = "\n\n---\n\n".join(contexts)
    client = OpenAI(
        api_key=settings.api_key,
        base_url=settings.resolved_base_url,
        timeout=settings.request_timeout,
    )
    try:
        response = client.chat.completions.create(
            model=settings.chat_model,
            temperature=0,
            max_tokens=settings.max_tokens,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": f"Context:\n{context_block}\n\nQuestion: {question}"},
            ],
        )
        answer = (response.choices[0].message.content or "").strip()
        return answer, confidence_from_score(top_score)
    except Exception:
        logger.exception("generation failed; using extractive fallback")
        if contexts:
            snippet = contexts[0][:600]
        else:
            snippet = "I don't have that information in the available documents."
        return snippet, "low"
