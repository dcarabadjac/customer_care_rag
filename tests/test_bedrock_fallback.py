import os
from unittest import TestCase
from unittest.mock import Mock, patch

from botocore.exceptions import ClientError, NoCredentialsError
from embedding.providers import invoke_bedrock


class BedrockFallbackTests(TestCase):
    def setUp(self):
        self.client = Mock()
        self.client.meta.region_name = 'eu-north-1'

    @patch.dict(os.environ, {'AWS_BEARER_TOKEN_BEDROCK': 'expired', 'BEDROCK_KEY': 'backup'})
    @patch('requests.post')
    def test_expired_token_retries_with_backup(self, post):
        self.client.invoke_model.side_effect = ClientError(
            {'Error': {'Code': 'AccessDeniedException', 'Message': 'Bearer Token has expired'}}, 'InvokeModel')
        post.return_value.json.return_value = {'embedding': [1]}
        self.assertEqual(invoke_bedrock(self.client, 'model:0', {'inputText': 'x'}), {'embedding': [1]})
        self.assertEqual(post.call_args.kwargs['headers']['Authorization'], 'Bearer backup')
        self.assertIn('eu-north-1.amazonaws.com/model/model%3A0/invoke', post.call_args.args[0])

    @patch.dict(os.environ, {'AWS_BEARER_TOKEN_BEDROCK': 'valid', 'BEDROCK_KEY': 'backup'})
    @patch('requests.post')
    def test_access_denied_does_not_switch_key(self, post):
        self.client.invoke_model.side_effect = ClientError(
            {'Error': {'Code': 'AccessDeniedException', 'Message': 'Model access denied'}}, 'InvokeModel')
        with self.assertRaises(ClientError):
            invoke_bedrock(self.client, 'model', {})
        post.assert_not_called()

    @patch.dict(os.environ, {'BEDROCK_KEY': 'backup'}, clear=True)
    @patch('requests.post')
    def test_no_credentials_uses_backup(self, post):
        self.client.invoke_model.side_effect = NoCredentialsError()
        post.return_value.json.return_value = {'ok': True}
        self.assertEqual(invoke_bedrock(self.client, 'model', {}), {'ok': True})
