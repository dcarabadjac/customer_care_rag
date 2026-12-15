"""Build a persistent Qdrant index from a chunk export."""

import argparse
from pathlib import Path

from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings
from qdrant_client import QdrantClient

from embedding import EmbeddingConfig
from vector_store.qdrant import QdrantVectorStore

from .build import build_index


MODEL_DIMENSIONS = {
    "text-embedding-3-small": 1536,
    "text-embedding-3-large": 3072,
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("parsed/chunks.jsonl"))
    parser.add_argument("--qdrant-url", default="http://localhost:8000")
    parser.add_argument("--collection", required=True)
    parser.add_argument(
        "--embedding-model",
        choices=MODEL_DIMENSIONS,
        default="text-embedding-3-small",
    )
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()

    if args.batch_size <= 0:
        parser.error("--batch-size must be positive")

    load_dotenv(Path.cwd() / ".env")
    model = EmbeddingConfig(
        embeddings=OpenAIEmbeddings(model=args.embedding_model),
        dimensions=MODEL_DIMENSIONS[args.embedding_model],
    )
    client = QdrantClient(url=args.qdrant_url)
    try:
        store = QdrantVectorStore(client, args.collection)
        indexed_count = build_index(args.input, store, model, batch_size=args.batch_size)
    finally:
        client.close()

    print(f"Indexed {indexed_count} chunks into {args.collection!r}.")


if __name__ == "__main__":
    main()
