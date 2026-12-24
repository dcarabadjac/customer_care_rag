"""Build a Stanza lemma BM25 index for existing Qdrant collections."""

import argparse
import os

from dotenv import load_dotenv
from qdrant_client import QdrantClient
from vector_store.qdrant import QdrantVectorStore


def main():
    load_dotenv()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--qdrant-url', default=os.getenv('QDRANT_URL', 'http://127.0.0.1:6333'))
    targets = parser.add_mutually_exclusive_group(required=True)
    targets.add_argument('--collection', action='append')
    targets.add_argument('--all', action='store_true', help='Process all collections in Qdrant')
    parser.add_argument('--dry-run', action='store_true', help='List collections without modifying them')
    parser.add_argument('--refresh', action='store_true', help='Recompute existing Stanza text payloads')
    args = parser.parse_args()
    client = QdrantClient(url=args.qdrant_url, timeout=60)
    try:
        names = (sorted(item.name for item in client.get_collections().collections)
                 if args.all else list(dict.fromkeys(args.collection)))
        failures = []
        print(f'Collections: {len(names)}', flush=True)
        for index, name in enumerate(names, 1):
            print(f'[{index}/{len(names)}] {name}', flush=True)
            if args.dry_run:
                continue
            try:
                updated = QdrantVectorStore(client, name).backfill_stanza_index(refresh=args.refresh)
            except Exception as exc:
                if not args.all:
                    raise
                failures.append(name)
                print(f'{name}: {exc}', flush=True)
            else:
                print(f'{name}: updated {updated} points', flush=True)
        if failures:
            raise SystemExit('Failed collections: ' + ', '.join(failures))
    finally:
        client.close()


if __name__ == '__main__':
    main()
