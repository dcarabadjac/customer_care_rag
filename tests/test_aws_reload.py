import os
from unittest import TestCase
from unittest.mock import patch

from embedding.providers import COHERE_MODEL, TITAN_MODEL, DEFAULT_MODEL
from retriever_eval.__main__ import Search, reload_aws


class ReloadTests(TestCase):
    @patch.dict(os.environ, AWS_BEARER_TOKEN_BEDROCK="old")
    @patch("dotenv.dotenv_values")
    @patch("retriever_eval.__main__.create_embeddings")
    def test_reload(self, create, values):
        create.side_effect = lambda *args, **kwargs: object()
        searches = {m: {1: Search("", {}, m)} for m in (COHERE_MODEL, TITAN_MODEL, DEFAULT_MODEL)}
        before = {m: group[1]._embedding_client() for m, group in searches.items()}
        values.return_value = {}
        with self.assertRaises(ValueError):
            reload_aws(searches)
        self.assertEqual(os.environ["AWS_BEARER_TOKEN_BEDROCK"], "old")
        self.assertIs(before[COHERE_MODEL], searches[COHERE_MODEL][1]._embedding_client())
        values.return_value = {"AWS_BEARER_TOKEN_BEDROCK": "new"}
        reload_aws(searches)
        self.assertEqual(os.environ["AWS_BEARER_TOKEN_BEDROCK"], "new")
        for model in (COHERE_MODEL, TITAN_MODEL):
            self.assertIsNot(before[model], searches[model][1]._embedding_client())
        self.assertIs(before[DEFAULT_MODEL], searches[DEFAULT_MODEL][1]._embedding_client())
