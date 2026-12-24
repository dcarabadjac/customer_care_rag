import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock, patch
from urllib.parse import urlencode

from embedding.providers import COHERE_MODEL
from retriever_eval.__main__ import create_handler
from retriever_eval.database import QuestionDB


class StatisticsPipelineTests(TestCase):
    def test_decomposed_search_grades_and_caches_separately(self):
        with TemporaryDirectory() as tmp:
            db = QuestionDB(Path(tmp) / 'questions.db')
            case = {'id': 'q', 'question': 'Q?', 'language': 'ro', 'kind': 'text',
                    'expected_document': 'doc', 'expected_pages': [1], 'evidence': ['A', 'B'],
                    'expected_chunks': {'paragraph': [{'id': 'a', 'evidence_ids': [1]},
                                                      {'id': 'b', 'evidence_ids': [2]}]}}
            search = Mock(qdrant_url='local', collections={'paragraph': 'chunks'},
                          embedding_model=COHERE_MODEL, dimensions=1536)
            collections = {COHERE_MODEL: {1536: {'paragraph': 'chunks'}}}
            handler_type = create_handler({'q': case}, collections, {COHERE_MODEL: {1536: search}}, COHERE_MODEL, db)
            handler = object.__new__(handler_type)
            handler.path = '/api/search'
            handler.headers = Mock()
            handler.headers.get_content_type.return_value = 'application/json'
            request = {'id': 'q', 'strategy': 'paragraph', 'method': 'hybrid_stanza_llm',
                       'embedding_model': COHERE_MODEL, 'dimensions': 1536, 'rrf_k': 37,
                       'rerank_candidates': 20, 'reranker': 'bge', 'pipeline': 'decomposed', 'metrics_only': True}
            body = json.dumps(request).encode()
            handler.headers.get.return_value = str(len(body))
            handler.rfile = io.BytesIO(body)
            handler.respond = Mock()
            parts = [{'question': 'one', 'route': 'tariff'}, {'question': 'two', 'route': 'tariff'}]
            hits = [[{'chunk': {'id': key, 'metadata': {'source': 'doc', 'kind': 'text', 'pages': [1]},
                               'embedding_text': key}}] for key in ('a', 'b')]
            def rank_with_trace(*args, **kwargs):
                for part, ranking in zip(parts, hits):
                    kwargs['traces'].append({'question': part['question'], 'route': part['route'],
                                             'semantic': ranking, 'bm25': [], 'rrf': ranking,
                                             'reranker_applied': False, 'final': ranking})
                return hits
            with patch('retriever_eval.decomposition.plan_batch', return_value={'q': {'subqueries': parts}}), \
                 patch('retriever_eval.decomposition.rank_parts', side_effect=rank_with_trace) as rank, \
                 patch('retrieval.reranker.LocalReranker.rank') as final_rank:
                handler.do_POST()
            final_rank.assert_not_called()
            result = handler.respond.call_args.args[0]
            self.assertTrue(result['metrics']['complete'])
            self.assertEqual(rank.call_args.kwargs['strategy'], 'paragraph')
            self.assertEqual(rank.call_args.kwargs['rrf_k'], 37)
            with db.connect() as conn:
                key = conn.execute('SELECT settings FROM search_statistics').fetchone()[0]
                trace = json.loads(conn.execute('SELECT payload FROM search_statistics_traces').fetchone()[0])
            self.assertEqual(json.loads(key)['pipeline'], 'decomposed')
            self.assertEqual(json.loads(key)['rrf_k'], 37)
            self.assertEqual(trace['question'], 'Q?')
            self.assertEqual(trace['branches'][0]['semantic'][0]['chunk']['id'], 'a')
            self.assertFalse(trace['branches'][0]['reranker_applied'])
            self.assertEqual(trace['merge'], {'method': 'rrf', 'rrf_k': 37})
            self.assertNotIn('final_reranker_applied', trace)
            self.assertEqual([hit['chunk']['id'] for hit in trace['final']], ['a', 'b'])
            handler.path = '/api/statistics-traces?id=q'
            handler.respond.reset_mock()
            handler.do_GET()
            self.assertEqual(handler.respond.call_args.args[0]['traces'][0]['settings']['rrf_k'], 37)
            handler.path = '/api/statistics-traces?' + urlencode({'id': 'q', 'settings': key})
            handler.respond.reset_mock()
            handler.do_GET()
            self.assertEqual(len(handler.respond.call_args.args[0]['traces']), 1)
            handler.path = '/api/statistics-traces?' + urlencode({'id': 'q', 'settings': 'different'})
            handler.respond.reset_mock()
            handler.do_GET()
            self.assertEqual(handler.respond.call_args.args[0]['traces'], [])
