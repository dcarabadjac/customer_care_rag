"""Build a persistent Qdrant index from a chunk export."""

import argparse
from pathlib import Path

from dotenv import load_dotenv
from qdrant_client import QdrantClient

from embedding import EmbeddingConfig
from embedding.providers import DEFAULT_MODEL, MODELS, LOCAL_E5_MODEL, Model, create_embeddings
from vector_store.qdrant import QdrantVectorStore

from .build import build_index


INDEX_MODELS = {**MODELS, LOCAL_E5_MODEL: Model("Local E5", 384, "local_e5_small", "e5")}
MODEL_DIMENSIONS = {model_id: model.dimensions for model_id, model in INDEX_MODELS.items()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("parsed/chunks.jsonl"))
    parser.add_argument("--qdrant-url", default="http://localhost:8000")
    parser.add_argument("--collection", required=True)
    parser.add_argument(
        "--embedding-model",
        choices=MODEL_DIMENSIONS,
        default=DEFAULT_MODEL,
    )
    parser.add_argument("--dimensions", type=int, help="Embedding dimensions (model default if omitted)")
    parser.add_argument("--aws-region", help="AWS region for Amazon Bedrock")
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()

    if args.batch_size <= 0:
        parser.error("--batch-size must be positive")

    settings = INDEX_MODELS[args.embedding_model]
    dimensions = settings.dimensions if args.dimensions is None else args.dimensions
    if dimensions not in settings.supported_dimensions:
        parser.error(f"{args.embedding_model} supports dimensions {settings.supported_dimensions}")

    load_dotenv(Path.cwd() / ".env")
    model = EmbeddingConfig(
        embeddings=create_embeddings(args.embedding_model, dimensions=dimensions, aws_region=args.aws_region),
        dimensions=dimensions,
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
