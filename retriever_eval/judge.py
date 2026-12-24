"""RAGAS judge configuration for Bedrock Runtime and explicit OpenAI models."""
import os

DEFAULT_JUDGE = "global.openai.gpt-6-luna"


def judge_model():
    return os.getenv("RAGAS_JUDGE_MODEL") or DEFAULT_JUDGE


def judge_key(model):
    if ".openai." in model:
        return os.getenv("BEDROCK_KEY") or os.getenv("AWS_BEARER_TOKEN_BEDROCK")
    return os.getenv("OPENAI_API_KEY")


def judge_client(model):
    from openai import AsyncOpenAI
    if ".openai." in model:
        key = judge_key(model)
        if not key:
            raise ValueError("Укажите BEDROCK_KEY или AWS_BEARER_TOKEN_BEDROCK.")
        region = os.getenv("BEDROCK_REGION") or "eu-north-1"
        return AsyncOpenAI(api_key=key, base_url=f"https://bedrock-runtime.{region}.amazonaws.com/openai/v1",
                           timeout=120, max_retries=1)
    return AsyncOpenAI(timeout=60, max_retries=1)


def judge_llm(model, client):
    from ragas.llms import llm_factory

    limit = int(os.getenv("RAGAS_JUDGE_MAX_TOKENS") or "8192")
    if limit < 1:
        raise ValueError("RAGAS_JUDGE_MAX_TOKENS должен быть положительным.")
    options = {"max_tokens": limit}
    if ".openai." in model and "gpt-6-luna" in model:
        options["reasoning_effort"] = "none"
    return llm_factory(model, client=client, **options)
