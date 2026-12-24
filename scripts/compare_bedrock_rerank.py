"""Compare cached RRF/BGE candidates with paid Cohere Rerank 3.5 calls."""
import argparse
import copy
import hashlib
import json
import os
import sqlite3
from pathlib import Path
from urllib.parse import quote

import requests
from dotenv import load_dotenv

from retriever_eval.__main__ import grade

DB = Path('data/multi_evidence_pilot.sqlite3')
CASES = Path('eval/multi_evidence/pilot.jsonl')
OUTPUT = Path('data/cohere_rerank_comparison.json')
MODEL = 'cohere.rerank-v3-5:0'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--region', default='eu-central-1')
    parser.add_argument('--online', action='store_true', help='Allow paid Bedrock requests')
    args = parser.parse_args()
    load_dotenv()
    cases = {x['id']: x for x in map(json.loads, CASES.read_text().splitlines())}
    traces = {}
    with sqlite3.connect(f'file:{DB}?mode=ro', uri=True) as conn:
        for question_id, payload in conn.execute('SELECT question_id,payload FROM ragas_retrieval_traces ORDER BY id'):
            trace = json.loads(payload)
            if question_id in cases and trace.get('preprocessing') == 'experimental' and trace.get('route') == 'general':
                traces[question_id] = trace
    if len(traces) != 43:
        raise SystemExit(f'Expected 43 general traces, found {len(traces)}; refusing a partial comparison.')
    results = json.loads(OUTPUT.read_text()) if OUTPUT.exists() else {}
    api_key = os.environ['BEDROCK_KEY'] if args.online else None
    missing = 0
    for question_id, trace in sorted(traces.items()):
        hits = trace['rrf']
        signature = hashlib.sha256(json.dumps([MODEL, args.region, trace['question'], hits], sort_keys=True, ensure_ascii=False).encode()).hexdigest()
        if signature not in results:
            if not api_key:
                missing += 1
                continue
            response = requests.post(
                f'https://bedrock-runtime.{args.region}.amazonaws.com/model/{quote(MODEL, safe="")}/invoke',
                headers={'Authorization': f'Bearer {api_key}', 'Accept': 'application/json'},
                json={'api_version': 2, 'query': trace['question'],
                      'documents': [h['chunk']['embedding_text'] for h in hits], 'top_n': len(hits)},
                timeout=30,
            )
            response.raise_for_status()
            ranking = response.json()['results']
            order = [r['index'] for r in ranking]
            if sorted(order) != list(range(len(hits))):
                raise ValueError(f'Incomplete rerank response for {question_id}')
            results[signature] = {'question_id': question_id, 'region': args.region,
                                  'ranking': [{'index': r['index'], 'score': r['relevance_score']} for r in ranking]}
            OUTPUT.parent.mkdir(exist_ok=True, parents=True)
            tmp = OUTPUT.with_suffix('.tmp')
            tmp.write_text(json.dumps(results, ensure_ascii=False, indent=2))
            tmp.replace(OUTPUT)
            print(f'{question_id}: сохранено', flush=True)
    if missing:
        print(f'В кеше нет результатов для {missing} из 43 вопросов. Для расчёта нужен --online.')
        return
    counts = {'rrf': [], 'bge': [], 'cohere': []}
    for question_id, trace in sorted(traces.items()):
        hits = trace['rrf']
        signature = hashlib.sha256(json.dumps([MODEL, args.region, trace['question'], hits], sort_keys=True, ensure_ascii=False).encode()).hexdigest()
        ranked = [hits[r['index']] for r in results[signature]['ranking']]
        for name, ranked_hits in [('rrf', hits), ('bge', trace['bge']), ('cohere', ranked)]:
            sample = copy.deepcopy(ranked_hits)
            metrics = grade(cases[question_id], 'paragraph', sample)
            covered = set().union(*(set(hit['evidence_ids']) for hit in sample[:5]))
            counts[name].append((question_id, len(covered) / len(cases[question_id]['evidence']), metrics['complete']))
    for name, values in counts.items():
        print(f'{name}: evidence recall@5={sum(v[1] for v in values)/len(values):.4f}, Complete@5={sum(v[2] for v in values)}/{len(values)}')
    for i, (qid, _, _) in enumerate(counts['bge']):
        old, new = counts['bge'][i][1], counts['cohere'][i][1]
        if old != new:
            print(f'{qid}: BGE={old:.3f}, Cohere={new:.3f}')


if __name__ == '__main__':
    main()
