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
    parser.add_argument('--collection', action='append', required=True)
    args = parser.parse_args()
    client = QdrantClient(url=args.qdrant_url, timeout=60)
    try:
        for name in dict.fromkeys(args.collection):
            print(f'{name}: updated {QdrantVectorStore(client, name).backfill_stanza_index()} points', flush=True)
    finally:
        client.close()


if __name__ == '__main__':
    main()
