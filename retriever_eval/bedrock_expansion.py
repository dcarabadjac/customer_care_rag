"""Text generation for BM25 expansion through the Bedrock OpenAI-compatible API."""
from hashlib import sha256
import os

DEFAULT_MODEL = "global.openai.gpt-6-luna"


def expansion_model():
    return os.getenv("BEDROCK_QUERY_MODEL") or DEFAULT_MODEL


def expansion_version(prompt, model=None):
    region = os.getenv("BEDROCK_REGION") or "eu-north-1"
    return f"bedrock:{region}:{model or expansion_model()}:{sha256(prompt.encode()).hexdigest()}"


def expand_text(prompt, question, model=None):
    from openai import OpenAI

    key = os.getenv("BEDROCK_KEY", "").strip()
    if not key:
        raise ValueError("Укажите BEDROCK_KEY.")
    region = os.getenv("BEDROCK_REGION") or "eu-north-1"
    model = model or expansion_model()
    options = {"reasoning_effort": "none"} if model.endswith("gpt-6-luna") else {"temperature": 0}
    with OpenAI(api_key=key, base_url=f"https://bedrock-runtime.{region}.amazonaws.com/openai/v1",
                timeout=30, max_retries=1) as client:
        response = client.chat.completions.create(model=model, **options, messages=[
            {"role": "system", "content": prompt}, {"role": "user", "content": question}])
    return response.choices[0].message.content
