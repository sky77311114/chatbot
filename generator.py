from config import GROQ_API_KEY, GROQ_MODEL
from typing import List, Dict
import requests
import os

def extractive_answer(contexts: List[Dict], query: str) -> str:
    header = "Here’s what I found in your scripts:\n"
    bullets = []
    for r in contexts:
        src = r["meta"]["source"]
        bullets.append(f"- ({src}) {r['text'].strip()}")
    body = "\n\n".join(bullets) if bullets else "No relevant passages found."
    return f"{header}\n{body}"

def generate_answer(contexts: List[Dict], query: str) -> str:
    if not GROQ_API_KEY:
        return extractive_answer(contexts, query)

    # Build prompt
    context_block = "\n\n".join(f"[{c['meta']['source']}]\n{c['text']}" for c in contexts)
    prompt = (
        "You are a chatbot that answers questions using only the information contained in script1.txt and script2.txt.  "
        "When answering:"
        "- Remove all speaker labels such as 'INTERVIEWER', 'INTERVIEWEE', 'R', 'M'."
        "- Provide only the single most relevant and concise answer from the transcripts."
        "- Do not include explanations, context, or multiple possible answers—give only the one best answer found."
        "- If the transcripts do not contain the answer, reply exactly: 'Not mentioned in the transcripts."
        "- Keep the wording exactly as it appears in the transcripts, except for removing the labels and filler words."
    )

    try:
        resp = requests.post(
            "https://groqapi.ai/v1/completions",
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {GROQ_API_KEY}"
            },
            json={
                "model": GROQ_MODEL,
                "prompt": prompt,
                "max_tokens": 256,
                "temperature": 0.2,
            },
            timeout=10
        )
        resp.raise_for_status()
        data = resp.json()

        # Adjust according to actual GROQ response structure:
        # assume `data["choices"][0]["text"]`
        text = data["choices"][0].get("text", "").strip()
        return text or extractive_answer(contexts, query)

    except Exception as e:
        return (
            extractive_answer(contexts, query)
            + f"\n\n(Note: GROQ fallback used due to error: {e})"
        )
