from functools import lru_cache
from cohere import ClientV2
from app.config import COHERE_API_KEY, COHERE_CHAT_MODEL


@lru_cache
def _get_client():
    """Initialize and reuse the Cohere client."""

    if not COHERE_API_KEY:
        raise ValueError("COHERE_API_KEY is missing.")

    return ClientV2(api_key=COHERE_API_KEY)


def generate_answer(system_prompt, user_prompt):
    """
    Generate an answer using Cohere Chat API.

    Args:
        system_prompt: Instructions controlling LLM behaviour.
        user_prompt: User question combined with retrieved context.

    Returns:
        Generated answer as a string.
    """

    if not system_prompt or not system_prompt.strip():
        raise ValueError("System prompt cannot be empty.")

    if not user_prompt or not user_prompt.strip():
        raise ValueError("User prompt cannot be empty.")

    client = _get_client()

    response = client.chat(
        model=COHERE_CHAT_MODEL,
        messages=[
            {
                "role": "system",
                "content": system_prompt
            },
            {
                "role": "user",
                "content": user_prompt
            }
        ]
    )

    # Extract text content from the assistant response.
    answer_parts = [
        item.text
        for item in response.message.content
        if item.type == "text" and item.text
    ]

    answer = "\n".join(answer_parts).strip()

    if not answer:
        raise ValueError("Cohere returned an empty response.")

    return answer
