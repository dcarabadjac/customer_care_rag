import json
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from retriever_eval.database import QuestionDB
from retriever_eval.ragas_quality import _grade_retrieval, _trace_hits, evaluate_multi, grouped_trace_contexts, list_questions, ranking_details, saved_contexts, snapshot_fingerprint


class TraceTest(unittest.TestCase):
    def test_retrieval_metrics_use_all_evidence_in_first_ten(self):
        case = {'expected_document': 'doc', 'expected_pages': [1], 'kind': 'text', 'evidence': ['A', 'B'],
                'expected_chunks': {'paragraph': [{'id': 'a', 'evidence_ids': [1]}, {'id': 'b', 'evidence_ids': [2]}]}}
        def hit(key):
            return {'chunk': {'id': key, 'embedding_text': key, 'metadata': {'source': 'doc', 'kind': 'text', 'pages': [1]}}}
        hits = [hit('a')] + [hit(str(i)) for i in range(9)] + [hit('b')]
        self.assertEqual(_grade_retrieval(case, 'paragraph', hits), {'complete_at_5': False, 'hit_at_10': True, 'complete_at_10': False})
        hits[9], hits[10] = hits[10], hits[9]
        self.assertEqual(_grade_retrieval(case, 'paragraph', hits), {'complete_at_5': False, 'hit_at_10': True, 'complete_at_10': True})
        hits[4], hits[9] = hits[9], hits[4]
        self.assertTrue(_grade_retrieval(case, 'paragraph', hits)['complete_at_5'])
        self.assertIsNone(_grade_retrieval(case, 'paragraph', None))

    def test_trace_hits_reconstruct_rrf_and_reject_mismatched_snapshot(self):
        def hit(key):
            return {'chunk': {'id': key, 'embedding_text': key}}
        trace = {'pipeline': 'decomposed', 'branches': [{'final': [hit('a'), hit('shared')]},
                                                        {'final': [hit('shared'), hit('b')]}]}
        hits = _trace_hits(trace, ['shared', 'a', 'b'])
        self.assertEqual([hit['chunk']['id'] for hit in hits], ['shared', 'a', 'b'])
        self.assertIsNone(_trace_hits(trace, ['a', 'shared', 'b']))

    def test_multi_questions_follow_question_id_not_database_insertion_order(self):
        cases = {key: {'question': key, 'reference': 'answer'} for key in ['pilot-017', 'pilot-001', 'pilot-007']}
        self.assertEqual([q['id'] for q in list_questions('multi', cases)], ['pilot-001', 'pilot-007', 'pilot-017'])

    def test_decomposed_pipeline_keeps_unique_context_and_separate_cache(self):
        with tempfile.TemporaryDirectory() as directory:
            db = QuestionDB(Path(directory) / 'questions.sqlite3')
            case = {'question': 'Question?', 'reference': 'Answer', 'kind': 'text',
                    'expected_document': 'doc', 'expected_pages': [1], 'evidence': ['a', 'b'],
                    'expected_chunks': {'paragraph': [{'id': 'a', 'evidence_ids': [1]}, {'id': 'b', 'evidence_ids': [2]}],
                                        'section_with_parent': [{'id': 'a', 'evidence_ids': [1]}, {'id': 'b', 'evidence_ids': [2]}]}}
            cases = {'q': case}

            class Search:
                database = db
                collections = {'paragraph': 'chunks', 'section_with_parent': 'chunks_parent'}
                embedding_model = 'model'
                dimensions = 10
                qdrant_url = 'local'

            def hit(key):
                return {'chunk': {'id': key, 'embedding_text': key,
                                  'metadata': {'source': 'doc', 'kind': 'text', 'pages': [1]}}}
            plan = {'question': 'Întrebare?', 'subqueries': [
                {'question': 'Prima?', 'route': 'tariff'}, {'question': 'A doua?', 'route': 'general'}]}
            groups = [[hit('a'), hit('shared')], [hit('shared'), hit('b')]]
            async def score(name, sample, model):
                self.assertEqual(sample['retrieved_contexts'], ['shared', 'a', 'b'])
                return 1.0
            def ranks(parts, search, key, reranker, limit, **kwargs):
                self.assertEqual(limit, 10)
                self.assertEqual(kwargs['bm25_preprocessing'], 'experimental')
                kwargs['traces'].extend([{'question': part['question'], 'route': part['route'],
                                           'final': group} for part, group in zip(parts, groups)])
                return groups
            search = Search()
            with patch('retriever_eval.decomposition.plan_batch', return_value={'q': plan}) as planner, \
                 patch('retriever_eval.decomposition.rank_parts', side_effect=ranks), \
                 patch('retriever_eval.ragas_quality.score', score):
                result = evaluate_multi('q', 5, ['context_recall'], True, cases, search, None,
                                        'experimental', 'bge', 'decomposed')
                self.assertEqual(result['scores']['context_recall'], 1.0)
                self.assertEqual(result['retrieval_metrics'], {'complete_at_5': True, 'hit_at_10': True, 'complete_at_10': True})
                evaluate_multi('q', 5, ['context_recall'], False, cases, search, None,
                               'experimental', 'bge', 'decomposed')
                dynamic = evaluate_multi('q', 'dynamic', ['context_recall'], False, cases, search, None,
                                         'experimental', 'bge', 'decomposed')
                self.assertEqual((dynamic['k_limit'], dynamic['context_count']), (6, 3))
                double = evaluate_multi('q', 'double', ['context_recall'], False, cases, search, None,
                                        'experimental', 'bge', 'decomposed')
                self.assertEqual((double['k_limit'], double['context_count']), (12, 3))
                planner.assert_called_once()
                missing = evaluate_multi('q', 5, ['context_recall'], False, cases, search, None,
                                         'experimental', 'bge', 'decomposed', 'section_with_parent')
                self.assertTrue(missing['snapshot_missing'])
                evaluate_multi('q', 5, ['context_recall'], True, cases, search, None,
                               'experimental', 'bge', 'decomposed', 'section_with_parent')
                self.assertEqual(planner.call_count, 2)
            saved = saved_contexts('q', 'multi', cases, search, pipeline='decomposed')
            self.assertEqual(saved['contexts'], ['shared', 'a', 'b'])
            self.assertEqual(saved['k_limit'], 6)
            self.assertEqual(saved['two_k_limit'], 12)
            self.assertEqual(saved_contexts('q', 'multi', cases, search, pipeline='decomposed',
                                            strategy='section_with_parent')['contexts'], ['shared', 'a', 'b'])
            self.assertEqual(len(saved['branches']), 2)
            self.assertEqual(saved_contexts('q', 'multi', cases, search, preprocessing='experimental')['contexts'], [])

    def test_dynamic_limits_take_per_branch_before_deduplication(self):
        def hit(key):
            return {'chunk': {'id': key, 'embedding_text': key,
                              'metadata': {'source': 'doc', 'pages': [1]}}}
        plan = {'subqueries': [{'question': 'a'}, {'question': 'b'}]}
        branches = [{'final': list(map(hit, ['a', 'shared', 'b', 'c']))},
                    {'final': list(map(hit, ['shared', 'd', 'e', 'f']))}]
        self.assertEqual(grouped_trace_contexts(plan, branches, 3), ['shared', 'a', 'd', 'b', 'e'])
        self.assertEqual(grouped_trace_contexts(plan, branches, 6), ['shared', 'a', 'd', 'b', 'e', 'c', 'f'])

    def test_global_merge_balances_branch_ranks_and_removes_duplicates(self):
        from retriever_eval.decomposition import balanced_merge
        def hit(key):
            return {'chunk': {'id': key}}
        first = list(map(hit, ['a', 'shared', 'c', 'd']))
        second = list(map(hit, ['b', 'shared', 'e']))
        merged = balanced_merge([first, second], limit=20)
        self.assertEqual([item['chunk']['id'] for item in merged], ['a', 'b', 'shared', 'e', 'c', 'd'])

    def test_ranking_joins_stages_and_keeps_dropped_candidates(self):
        def hit(key, score=0):
            return {'chunk': {'id': key, 'embedding_text': key}, 'score': score}
        trace = {'semantic': [hit('a'), hit('b')], 'bm25': [hit('b'), hit('c')],
                 'rrf': [hit('b'), hit('a')], 'final': [hit('a'), hit('b')]}
        rows = {row['id']: row for row in ranking_details(trace)}
        self.assertEqual((rows['a']['semantic_rank'], rows['a']['rrf_rank'], rows['a']['final_rank']), (1, 2, 1))
        self.assertNotIn('bm25_rank', rows['a'])
        self.assertEqual((rows['b']['semantic_rank'], rows['b']['bm25_rank'], rows['b']['final_rank']), (2, 1, 2))
        self.assertEqual(rows['c']['bm25_rank'], 2)
        self.assertNotIn('rrf_rank', rows['c'])

    def test_selected_reranker_has_separate_snapshots_and_contexts(self):
        with tempfile.TemporaryDirectory() as directory:
            db = QuestionDB(Path(directory) / 'questions.sqlite3')
            cases = {'q': {'question': 'Question?', 'reference': 'Answer'}}

            class Search:
                database = db
                collections = {'paragraph': 'chunks'}
                embedding_model = 'model'
                dimensions = 10
                qdrant_url = 'local'

                def __call__(self, *args, **kwargs):
                    return [{'chunk': {'embedding_text': 'original'}}]

            class Ranker:
                def rank(self, question, hits, limit):
                    return [{'chunk': {'embedding_text': 'cohere'}}]

            async def score(*args):
                return 1.0

            search = Search()
            with patch('retriever_eval.router.route_batch', return_value={'routes': {'q': 'general'}}), \
                 patch('retriever_eval.ragas_quality.score', score):
                evaluate_multi('q', 5, ['context_recall'], True, cases, search, Ranker(), reranker_name='cohere')
            self.assertEqual(saved_contexts('q', 'multi', cases, search, reranker_name='cohere')['contexts'], ['cohere'])
            self.assertEqual(saved_contexts('q', 'multi', cases, search, reranker_name='bge')['contexts'], [])
            with db.connect() as conn:
                trace = json.loads(conn.execute('SELECT payload FROM ragas_retrieval_traces').fetchone()[0])
            self.assertEqual(trace['config']['reranker'], 'cohere')
            self.assertIsNone(trace['bge'])
            self.assertEqual(trace['reranked'][0]['chunk']['embedding_text'], 'cohere')

    def test_old_snapshot_is_rebuilt_once_and_trace_survives_restart(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'questions.sqlite3'
            db = QuestionDB(path)
            case = {'question': 'Question?', 'reference': 'Answer'}
            cases = {'q': case}

            class Search:
                database = db
                collections = {'paragraph': 'chunks'}
                embedding_model = 'model'
                dimensions = 10
                qdrant_url = 'local'
                calls = 0

                def __call__(self, question, strategy, method, **kwargs):
                    self.calls += 1
                    trace = kwargs['trace']
                    trace.update(query_processing={'expanded': 'query', 'normalized': 'query'},
                                 semantic=[], bm25=[], rrf=[])
                    return [{'chunk': {'embedding_text': 'new context'}, 'score': 0.5}]

            search = Search()
            config = ['chunks', 'model', 10, 'local', 'hybrid_stanza_llm', 1, 'router-bge20', 1]
            fingerprint = snapshot_fingerprint(case['question'], config, 'current')
            with db.connect() as conn:
                conn.execute('CREATE TABLE ragas_retrieval_snapshots (question_id TEXT, fingerprint TEXT, payload TEXT, PRIMARY KEY(question_id,fingerprint))')
                conn.execute('INSERT INTO ragas_retrieval_snapshots VALUES (?,?,?)', ('q', fingerprint, json.dumps(['old context'])))

            # Cache-only reads the old snapshot without running search.
            evaluate_multi('q', 5, ['context_recall'], False, cases, search, None)
            self.assertEqual(search.calls, 0)
            async def score(*args):
                return 1.0
            with patch('retriever_eval.router.route_batch', return_value={'routes': {'q': 'tariff'}}), \
                 patch('retriever_eval.ragas_quality.score', score):
                result = evaluate_multi('q', 5, ['context_recall'], True, cases, search, None)
                self.assertEqual(result['scores']['context_recall'], 1.0)
                evaluate_multi('q', 5, ['context_recall'], True, cases, search, None)
            self.assertEqual(search.calls, 1)
            with sqlite3.connect(path) as conn:
                rows = conn.execute('SELECT payload FROM ragas_retrieval_traces').fetchall()
                snapshot = conn.execute('SELECT payload FROM ragas_retrieval_snapshots').fetchone()
            self.assertEqual(len(rows), 1)
            trace = json.loads(rows[0][0])
            self.assertEqual(trace['route'], 'tariff')
            self.assertIsNone(trace['bge'])
            self.assertEqual(trace['final'][0]['chunk']['embedding_text'], 'new context')
            self.assertEqual(json.loads(snapshot[0]), ['new context'])


if __name__ == '__main__':
    unittest.main()
