import os
from unittest import TestCase
from unittest.mock import patch

import requests
from embedding.providers import BedrockRuntime, invoke_bedrock


class BedrockRequestsTests(TestCase):
    @patch.dict(os.environ, {"BEDROCK_KEY": "preferred", "AWS_BEARER_TOKEN_BEDROCK": "other"}, clear=True)
    @patch("requests.post")
    def test_uses_only_bedrock_key(self, post):
        post.return_value.json.return_value = {"embedding": [1]}
        result = invoke_bedrock(BedrockRuntime("eu-north-1", 30), "model:0", {"inputText": "x"})
        self.assertEqual(result, {"embedding": [1]})
        self.assertEqual(post.call_args.kwargs["headers"]["Authorization"], "Bearer preferred")
        self.assertIn("/model/model%3A0/invoke", post.call_args.args[0])
        self.assertEqual(post.call_args.kwargs["timeout"], (5, 30))

    @patch.dict(os.environ, {"AWS_BEARER_TOKEN_BEDROCK": "other"}, clear=True)
    @patch("requests.post")
    def test_missing_key_does_not_fall_back(self, post):
        with self.assertRaisesRegex(ValueError, "BEDROCK_KEY"):
            invoke_bedrock(BedrockRuntime("eu-north-1"), "model", {})
        post.assert_not_called()

    @patch.dict(os.environ, {"BEDROCK_KEY": "key"}, clear=True)
    @patch("requests.post")
    def test_http_error_propagates(self, post):
        post.return_value.raise_for_status.side_effect = requests.HTTPError("denied")
        with self.assertRaises(requests.HTTPError):
            invoke_bedrock(BedrockRuntime("eu-north-1"), "model", {})
