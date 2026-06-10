import requests
from chatbot.prompt_builder import SYSTEM_PROMPT, build_context, build_messages
from config import LLM_BASE_URL, LLM_API_KEY, LLM_MODEL, LLM_SITE_URL, LLM_SITE_NAME, MAX_TOKENS_ANSWER


def generate_answer(user_query: str, search_results: list, chat_history: list) -> str:
    context = build_context(search_results)
    messages = build_messages(user_query, context, chat_history)

    headers = {
        "Authorization": f"Bearer {LLM_API_KEY}",
        "HTTP-Referer": LLM_SITE_URL,
        "X-Title": LLM_SITE_NAME,
    }

    payload = {
        "model": LLM_MODEL,
        "messages": [{"role": "system", "content": SYSTEM_PROMPT}] + messages,
        "max_tokens": MAX_TOKENS_ANSWER,
        "temperature": 0.3,
    }

    response = requests.post(
        f"{LLM_BASE_URL}/chat/completions",
        headers=headers,
        json=payload,
        timeout=60,
    )
    response.raise_for_status()
    return response.json()["choices"][0]["message"]["content"]
