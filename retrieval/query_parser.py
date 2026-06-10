import json
import requests
from config import LLM_BASE_URL, LLM_API_KEY, LLM_MODEL, LLM_SITE_URL, LLM_SITE_NAME

POSITION_TYPES = ["POSTDOC", "PROFESSOR", "LECTURER", "PHD", "MASTER",
                  "RESEARCH", "ADMIN", "STAFF", "UNDER", "OTHER"]
RESEARCH_AREAS = ["COMPUTER", "ENGINEER", "MEDIC", "LAW", "ECONOMIC",
                  "BIOLO", "PHYSIC", "MATH", "EDUCATION", "SOCIAL",
                  "PSYCH", "HISTORY", "ARTS", "AGRI", "CHEMIST",
                  "GEOSCIENCE", "LINGUISTIC", "LITERATURE", "PHILOSO",
                  "POLITIC", "SPACE", "THEOLOGY", "ANTHRO", "ARCHITEC"]

CONTRACT_TYPES = ["Other", "Fixed-term", "Open-ended", "Permanent", "Contract", "Temporary"]
WORKING_TIMES = ["Full time", "Part time", "Full Time/Part Time", "Negotigation"]
CONTINENTS = ["AF", "AS", "EU", "NA", "OC", "SA"]

SYSTEM = f"""Extract structured filters from an academic job search query.
Return ONLY valid JSON, no explanation.

Available position_types: {POSITION_TYPES}
Available research_areas: {RESEARCH_AREAS}
Available contract_types: {CONTRACT_TYPES}
Available working_time: {WORKING_TIMES}
Available continents: {CONTINENTS} (AF=Africa, AN=Antarctica, AS=Asia, EU=Europe, NA=North America, OC=Oceania, SA=South America)

JSON schema:
{{
  "search_text": "cleaned English query for semantic search",
  "continents": [],
  "position_types": [],
  "research_areas": [],
  "year_min": null,
  "year_max": null,
  "contract_types": [],
  "working_time": null
}}

Examples:
- "postdoc machine learning in Europe 2024" -> {{"search_text":"postdoc machine learning position","continents":["EU"],"position_types":["POSTDOC"],"research_areas":["COMPUTER","ENGINEER"],"year_min":2024,"year_max":2024}}
- "professor law full time permanent" -> {{"search_text":"professor law full time","position_types":["PROFESSOR"],"research_areas":["LAW"],"contract_types":["Permanent"],"working_time":"Full time"}}
- "phd scholarship part time Asia" -> {{"search_text":"phd scholarship","continents":["AS"],"position_types":["PHD","MASTER"],"working_time":"Part time"}}
"""


def parse_query(user_message: str) -> dict:
    headers = {
        "Authorization": f"Bearer {LLM_API_KEY}",
        "HTTP-Referer": LLM_SITE_URL,
        "X-Title": LLM_SITE_NAME,
    }

    payload = {
        "model": LLM_MODEL,
        "messages": [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": user_message}
        ],
        "max_tokens": 300,
        "temperature": 0,
    }

    try:
        response = requests.post(
            f"{LLM_BASE_URL}/chat/completions",
            headers=headers,
            json=payload,
            timeout=60,
        )
        response.raise_for_status()
        result = json.loads(response.json()["choices"][0]["message"]["content"])
        result.setdefault("search_text", user_message)
        return result
    except Exception as e:
        print(f"Query parser error: {e}")
        return {"search_text": user_message}
