import io
import json
from unittest import TestCase
from unittest.mock import Mock, patch

from embedding.providers import COHERE_MODEL
from retriever_eval.__main__ import create_handler, dataset_path


class RagasDatasetTests(TestCase):
    def test_dataset_root_preserves_query_and_nested_paths(self):
        for prefix in ('/multi', '/multi_ro'):
            self.assertEqual(dataset_path(prefix, prefix), '/')
            self.assertEqual(dataset_path(prefix + '?view=statistics', prefix), '/?view=statistics')
            self.assertEqual(dataset_path(prefix + '/api/cases?x=1', prefix), '/api/cases?x=1')

    @patch('retriever_eval.__main__.LocalReranker')
    @patch('retriever_eval.__main__.Search')
    @patch('retriever_eval.__main__.QuestionDB')
    def test_romanian_dataset_endpoint_uses_separate_source(self, db_class, search_class, ranker_class):
        ru = {'pilot-001': {'question': 'Русский?', 'reference': 'Ответ'}}
        ro = {'pilot-001': {'question': 'Română?', 'reference': 'Răspuns'}}
        ru_db, ro_db = Mock(), Mock()
        ru_db.load.return_value, ro_db.load.return_value = ru, ro
        db_class.side_effect = [ru_db, ro_db]
        search_class.return_value.qdrant_url = 'local'
        search_class.return_value.collections = {'paragraph': 'chunks'}
        search_class.return_value.aws_region = 'eu-north-1'
        search = Mock(qdrant_url='local', aws_region='eu-north-1')
        collections = {COHERE_MODEL: {1536: {'paragraph': 'chunks'}}}
        handler_class = create_handler({}, collections, {COHERE_MODEL: {1536: search}},
                                       COHERE_MODEL, has_employee=True)
        handler = object.__new__(handler_class)
        handler.path = '/api/ragas-retriever?dataset=multi_ro'
        handler.respond = Mock()
        handler.do_GET()
        self.assertEqual(handler.respond.call_args.args[0][0]['question'], 'Română?')
        self.assertEqual(ro_db.load.call_args.args[0].name, 'pilot_ro.jsonl')
        handler.path = '/api/ragas-context?dataset=multi_ro&id=pilot-001'
        with patch('retriever_eval.ragas_quality.saved_contexts', return_value={}) as context:
            handler.do_GET()
        self.assertEqual(context.call_args.kwargs['preprocessing'], 'experimental')

    @patch('retriever_eval.__main__.LocalReranker')
    @patch('retriever_eval.__main__.Search')
    @patch('retriever_eval.__main__.QuestionDB')
    def test_generation_uses_selected_dataset_with_overlapping_ids(self, db_class, search_class, ranker_class):
        ru = {'pilot-001': {'question': 'Русский?'}}
        ro = {'pilot-001': {'question': 'Română?'}}
        ru_db, ro_db = Mock(), Mock()
        ru_db.load.return_value, ro_db.load.return_value = ru, ro
        db_class.side_effect = [ru_db, ro_db]
        search = Mock(qdrant_url='local', aws_region='eu-north-1')
        search_class.return_value = Mock(qdrant_url='local', collections={'paragraph': 'chunks'}, aws_region='eu-north-1')
        collections = {COHERE_MODEL: {1536: {'paragraph': 'chunks'}}}
        base = {'id': 'pilot-001', 'question': 'Base?', 'language': 'ru', 'kind': 'text', 'evidence': ['x']}
        with patch('retriever_eval.__main__.StatisticsCache'):
            handler_class = create_handler({'pilot-001': base}, collections,
                                           {COHERE_MODEL: {1536: search}}, COHERE_MODEL, Mock(), has_employee=True)
        handler = object.__new__(handler_class)
        handler.path = '/api/generation'
        handler.headers = Mock()
        handler.headers.get_content_type.return_value = 'application/json'
        handler.respond = Mock()
        with patch('retriever_eval.generation_eval.evaluate_generation', return_value={}) as evaluate:
            for dataset, question in [('multi', 'Русский?'), ('multi_ro', 'Română?'), ('base', 'Base?')]:
                body = json.dumps({'id': 'pilot-001', 'source': 'v2', 'dataset': dataset}).encode()
                handler.headers.get.return_value = str(len(body))
                handler.rfile = io.BytesIO(body)
                handler.do_POST()
                self.assertEqual(evaluate.call_args.args[0]['question'], question)
