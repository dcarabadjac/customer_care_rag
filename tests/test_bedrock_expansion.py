import os
from unittest import TestCase
from unittest.mock import patch

from retriever_eval.bedrock_expansion import expand_text, expansion_version


class BedrockExpansionTest(TestCase):
    @patch.dict(os.environ, {"BEDROCK_KEY": "test", "BEDROCK_REGION": "eu-north-1"}, clear=True)
    @patch("openai.OpenAI")
    def test_uses_bedrock_endpoint(self, client):
        create = client.return_value.__enter__.return_value.chat.completions.create
        create.return_value.choices[0].message.content = "card, reemitere"
        self.assertEqual(expand_text("Prompt", "Question"), "card, reemitere")
        self.assertIn("bedrock-runtime.eu-north-1.amazonaws.com", client.call_args.kwargs["base_url"])
        self.assertEqual(create.call_args.kwargs["model"], "global.openai.gpt-6-luna")
        self.assertEqual(create.call_args.kwargs["reasoning_effort"], "none")

    @patch.dict(os.environ, {}, clear=True)
    def test_missing_key_never_falls_back(self):
        with self.assertRaisesRegex(ValueError, "BEDROCK_KEY"):
            expand_text("Prompt", "Question")

    def test_prompt_changes_cache_version(self):
        self.assertNotEqual(expansion_version("one"), expansion_version("two"))
