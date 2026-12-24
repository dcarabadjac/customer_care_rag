from retriever_eval.agentic import run


def hit(key):
    return {"chunk": {"id": key, "embedding_text": key}}


def test_retries_only_missing_after_combined_coverage():
    parts = [{"question": "first", "route": "general"},
             {"question": "second", "route": "tariff"}]
    searches, checks = [], []

    def search(items):
        searches.append(items)
        return [[hit("a")], [hit("b")]] if len(searches) == 1 else [[hit("c")]]

    def verifier(items, hits, *, original_question):
        checks.append([h["chunk"]["id"] for h in hits])
        assert original_question == "Whole question"
        if len(checks) == 1:
            return {"covered": False, "missing": [{"branch_index": 1, "query": "second retry"}]}
        return {"covered": True, "missing": []}

    result = run(parts, search, verifier=verifier, original_question="Whole question")
    assert searches[1] == [{"question": "second retry", "route": "tariff"}]
    assert checks[0] == ["a", "b"]
    assert result["retried_branches"] == [1]
    assert result["coverage"]["covered"]
    assert len(result["context_status"]) == 2


def test_no_retry_when_combined_context_covers_question():
    calls = []
    def search(parts):
        calls.append(parts)
        return [[hit("a")], [hit("b")]]
    def verify(parts, hits, *, original_question):
        assert {h["chunk"]["id"] for h in hits} == {"a", "b"}
        return {"covered": True, "missing": []}
    result = run([{"question": "first", "route": "general"},
                  {"question": "second", "route": "general"}], search, verifier=verify)
    assert len(calls) == 1
    assert result["retried_branches"] == []


def test_verifier_receives_all_combined_passages():
    import json
    from unittest.mock import patch
    from retriever_eval.agentic import verify_context
    hits = [hit(str(i)) for i in range(12)]
    def response(data, model, prompt, schema):
        payload = json.loads(data["assessment"])
        assert payload["question"] == "Whole question"
        assert len(payload["passages"]) == 12
        return {"assessment": {"covered": True, "missing": []}}
    with patch("retriever_eval.agentic.structured_response", side_effect=response):
        assert verify_context([], hits, original_question="Whole question")["covered"]


def test_ragas_agentic_snapshot_and_context():
    import tempfile
    from pathlib import Path
    from unittest.mock import patch
    from retriever_eval.database import QuestionDB
    from retriever_eval.ragas_quality import evaluate_multi, saved_contexts

    with tempfile.TemporaryDirectory() as directory:
        db = QuestionDB(Path(directory) / 'questions.sqlite3')
        case = {'question': 'Question?', 'reference': 'Answer', 'kind': 'text',
                'expected_document': 'doc', 'expected_pages': [1], 'evidence': ['a', 'b'],
                'expected_chunks': {'paragraph': [{'id': 'a', 'evidence_ids': [1]},
                                                  {'id': 'b', 'evidence_ids': [2]}]}}
        class Search:
            database = db
            collections = {'paragraph': 'chunks'}
            embedding_model = 'model'
            dimensions = 10
            qdrant_url = 'local'
        def chunk(key):
            return {'chunk': {'id': key, 'embedding_text': key,
                              'metadata': {'source': 'doc', 'kind': 'text', 'pages': [1]}}}
        plan = {'question': 'Question?', 'subqueries': [{'question': 'First?', 'route': 'tariff'},
                                                         {'question': 'Second?', 'route': 'tariff'}]}
        groups = [[chunk('a')], [chunk('b')]]
        def ranks(parts, search, key, reranker, limit, **kwargs):
            kwargs['traces'].extend({'question': part['question'], 'route': part['route'], 'final': group}
                                    for part, group in zip(parts, groups))
            return groups
        def verify(parts, hits, *, original_question):
            return {'covered': True, 'missing': []}
        async def score(name, sample, model):
            assert sample['retrieved_contexts'] == ['a', 'b']
            return 1.0
        from retriever_eval import agentic
        real_run = agentic.run
        with patch('retriever_eval.agentic.plan_batch', return_value={'q': plan}), \
             patch('retriever_eval.decomposition.rank_parts', side_effect=ranks), \
             patch('retriever_eval.agentic.run', side_effect=lambda p, s, **kw: real_run(p, s, verifier=verify, **kw)), \
             patch('retriever_eval.ragas_quality.score', score):
            result = evaluate_multi('q', 5, ['context_recall'], True, {'q': case}, Search(), None,
                                    'experimental', 'bge', 'agentic')
        assert result['scores']['context_recall'] == 1.0
        assert result['retrieval_metrics']['complete_at_5']
        saved = saved_contexts('q', 'multi', {'q': case}, Search(), preprocessing='experimental', pipeline='agentic')
        assert saved['contexts'] == ['a', 'b']
        assert len(saved['agent']['context_status']) == 2
        assert not saved['agent']['retried_branches']
