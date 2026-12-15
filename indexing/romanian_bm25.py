"""Build the Romanian BM25 index for existing Qdrant collections."""

import argparse
import os

from dotenv import load_dotenv
from qdrant_client import QdrantClient

from vector_store.qdrant import QdrantVectorStore


def main():
    load_dotenv()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--qdrant-url', default=os.getenv('QDRANT_URL', 'http://127.0.0.1:6333'))
    parser.add_argument('--collection', required=True, action='append')
    args = parser.parse_args()
    client = QdrantClient(url=args.qdrant_url, timeout=60)
    try:
        for name in dict.fromkeys(args.collection):
            count = QdrantVectorStore(client, name).backfill_romanian_index()
            print(f'{name}: updated {count} points', flush=True)
    finally:
        client.close()


if __name__ == '__main__':
    main()
