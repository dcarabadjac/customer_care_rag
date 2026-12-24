import os
from unittest import TestCase
from unittest.mock import patch

from retriever_eval.judge import DEFAULT_JUDGE, judge_client, judge_key, judge_model, judge_llm


class JudgeTest(TestCase):
    @patch.dict(os.environ, {"RAGAS_JUDGE_MAX_TOKENS": "12000"})
    @patch("ragas.llms.llm_factory")
    def test_judge_output_budget(self, factory):
        client = object()
        judge_llm(DEFAULT_JUDGE, client)
        factory.assert_called_once_with(DEFAULT_JUDGE, client=client, max_tokens=12000, reasoning_effort="none")

    @patch.dict(os.environ, {"BEDROCK_KEY": "offline", "BEDROCK_REGION": "eu-north-1"}, clear=True)
    def test_default_uses_bedrock(self):
        self.assertEqual(judge_model(), DEFAULT_JUDGE)
        self.assertEqual(judge_key(DEFAULT_JUDGE), "offline")
        client = judge_client(DEFAULT_JUDGE)
        self.assertEqual(str(client.base_url), "https://bedrock-runtime.eu-north-1.amazonaws.com/openai/v1/")

    @patch.dict(os.environ, {"OPENAI_API_KEY": "offline", "RAGAS_JUDGE_MODEL": "gpt-4.1-mini"}, clear=True)
    def test_explicit_openai_model(self):
        self.assertEqual(judge_model(), "gpt-4.1-mini")
        self.assertEqual(judge_key(judge_model()), "offline")
