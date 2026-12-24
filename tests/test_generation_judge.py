import asyncio
import os
from unittest import TestCase
from unittest.mock import patch

from pydantic import BaseModel
from retriever_eval.generation_judge import BedrockClaudeJudge, generation_judge_model


class Verdict(BaseModel):
    supported: bool


class GenerationJudgeTest(TestCase):
    @patch.dict(os.environ, {}, clear=True)
    def test_default(self):
        self.assertEqual(generation_judge_model(), "eu.anthropic.claude-sonnet-4-6")

    @patch("boto3.Session")
    @patch("embedding.providers.invoke_bedrock")
    def test_structured_verdict_and_retry(self, invoke, session):
        invoke.side_effect = [
            {"content": [{"type": "text", "text": "invalid"}]},
            {"content": [{"type": "text", "text": '{"supported":true}'}]},
        ]
        judge = BedrockClaudeJudge("eu.anthropic.claude-sonnet-4-6")
        result = asyncio.run(judge.agenerate("Check claim", Verdict))
        self.assertTrue(result.supported)
        self.assertEqual(invoke.call_count, 2)
        self.assertEqual(invoke.call_args.args[1], "eu.anthropic.claude-sonnet-4-6")
