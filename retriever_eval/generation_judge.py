"""Structured RAGAS judging with Claude on Bedrock Runtime."""
import asyncio
from contextlib import asynccontextmanager
import json
import os

from ragas.llms.base import InstructorBaseRagasLLM

from .judge import judge_client, judge_llm

DEFAULT_GENERATION_JUDGE = "eu.anthropic.claude-sonnet-4-6"


def generation_judge_model():
    return os.getenv("RAGAS_GENERATION_JUDGE_MODEL") or DEFAULT_GENERATION_JUDGE


def is_claude(model):
    return model.startswith(("anthropic.", "eu.anthropic.", "us.anthropic.", "global.anthropic."))


class BedrockClaudeJudge(InstructorBaseRagasLLM):
    def __init__(self, model):
        import boto3
        from botocore.config import Config

        self.model = model
        self.limit = int(os.getenv("RAGAS_JUDGE_MAX_TOKENS") or "8192")
        if self.limit < 1:
            raise ValueError("RAGAS_JUDGE_MAX_TOKENS должен быть положительным.")
        self.client = boto3.Session().client(
            "bedrock-runtime", region_name=os.getenv("BEDROCK_REGION") or "eu-north-1",
            config=Config(connect_timeout=5, read_timeout=120, retries={"mode": "standard", "total_max_attempts": 3}))

    def generate(self, prompt, response_model):
        from embedding.providers import invoke_bedrock

        schema = json.dumps(response_model.model_json_schema(), ensure_ascii=False)
        payload = {"anthropic_version": "bedrock-2023-05-31", "max_tokens": self.limit,
                   "system": "Return only valid JSON matching this schema. Do not use Markdown.\n" + schema,
                   "messages": [{"role": "user", "content": prompt}]}
        for attempt in range(2):
            response = invoke_bedrock(self.client, self.model, payload)
            if response.get("stop_reason") == "max_tokens":
                raise ValueError("Ответ судьи обрезан. Увеличьте RAGAS_JUDGE_MAX_TOKENS.")
            content = "".join(part.get("text", "") for part in response.get("content", []) if part.get("type") == "text")
            try:
                return response_model.model_validate_json(content)
            except ValueError:
                if attempt:
                    raise
                payload["messages"].extend([
                    {"role": "assistant", "content": content or "{}"},
                    {"role": "user", "content": "Return corrected JSON matching the schema exactly."}])

    async def agenerate(self, prompt, response_model):
        return await asyncio.to_thread(self.generate, prompt, response_model)


@asynccontextmanager
async def generation_judge_llm(model):
    if is_claude(model):
        judge = BedrockClaudeJudge(model)
        try:
            yield judge
        finally:
            judge.client.close()
    else:
        async with judge_client(model) as client:
            yield judge_llm(model, client)
