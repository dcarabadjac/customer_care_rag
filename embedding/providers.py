"""Embedding providers shared by indexing and retrieval."""

from dataclasses import dataclass
import json


DEFAULT_MODEL = "text-embedding-3-small"
TITAN_MODEL = "amazon.titan-embed-text-v2:0"
COHERE_MODEL = "eu.cohere.embed-v4:0"
COHERE_BATCH_LIMIT = 96
DEFAULT_AWS_REGION = "eu-north-1"


@dataclass(frozen=True)
class Model:
    provider: str
    dimensions: int
    collection_suffix: str
    option_suffix: str
    alternate_dimensions: tuple[int, ...] = ()

    @property
    def supported_dimensions(self) -> tuple[int, ...]:
        return tuple(sorted((self.dimensions, *self.alternate_dimensions)))


MODELS = {
    DEFAULT_MODEL: Model("OpenAI", 1536, "openai_3_small", "small"),
    "text-embedding-3-large": Model("OpenAI", 3072, "openai_3_large", "large"),
    TITAN_MODEL: Model("Amazon Bedrock", 1024, "bedrock_titan_v2", "titan"),
    COHERE_MODEL: Model("Amazon Bedrock", 1536, "bedrock_cohere_v4", "cohere", (256, 512, 1024)),
}


def invoke_bedrock(client, model_id, payload):
    response = client.invoke_model(
        modelId=model_id,
        contentType="application/json",
        accept="application/json",
        body=json.dumps(payload),
    )
    body = response["body"]
    try:
        return json.load(body)
    finally:
        body.close()


class BedrockCohereEmbeddings:
    def __init__(self, client, model_id, dimensions):
        self.client = client
        self.model_id = model_id
        self.dimensions = dimensions

    def _embed(self, texts: list[str], input_type: str) -> list[list[float]]:
        response = invoke_bedrock(self.client, self.model_id, {
            "texts": texts,
            "input_type": input_type,
            "embedding_types": ["float"],
            "output_dimension": self.dimensions,
        })
        vectors = response["embeddings"]
        if isinstance(vectors, dict):
            vectors = vectors.get("float")
        if vectors is None or len(vectors) != len(texts):
            raise ValueError("Cohere did not return one float vector per input")
        if any(len(vector) != self.dimensions for vector in vectors):
            raise ValueError(f"Cohere returned a vector with dimensions other than {self.dimensions}")
        return vectors

    def embed_query(self, text: str) -> list[float]:
        return self._embed([text], "search_query")[0]

    def embed_queries(self, texts: list[str]) -> list[list[float]]:
        vectors = []
        for start in range(0, len(texts), COHERE_BATCH_LIMIT):
            vectors.extend(self._embed(texts[start:start + COHERE_BATCH_LIMIT], "search_query"))
        return vectors

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        vectors = []
        for start in range(0, len(texts), COHERE_BATCH_LIMIT):
            batch = texts[start:start + COHERE_BATCH_LIMIT]
            vectors.extend(self._embed(batch, "search_document"))
        return vectors


class BedrockEmbeddings:
    def __init__(self, client, model_id):
        self.client = client
        self.model_id = model_id
        self.dimensions = MODELS[model_id].dimensions

    def embed_query(self, text: str) -> list[float]:
        response = invoke_bedrock(self.client, self.model_id, {
            "inputText": text, "dimensions": self.dimensions, "normalize": True,
        })
        vector = response["embedding"]
        if len(vector) != self.dimensions:
            raise ValueError(f"Bedrock returned {len(vector)} dimensions, expected {self.dimensions}")
        return vector

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self.embed_query(text) for text in texts]


def create_embeddings(model_id, *, dimensions=None, aws_region=None, openai_options=None):
    model = MODELS[model_id]
    dimensions = model.dimensions if dimensions is None else dimensions
    if dimensions not in model.supported_dimensions:
        raise ValueError(f"{model_id} supports dimensions {model.supported_dimensions}")
    if model.provider == "OpenAI":
        from langchain_openai import OpenAIEmbeddings

        return OpenAIEmbeddings(model=model_id, **(openai_options or {}))

    import boto3
    from botocore.config import Config

    client = boto3.Session().client(
        "bedrock-runtime",
        region_name=aws_region or DEFAULT_AWS_REGION,
        config=Config(connect_timeout=5, read_timeout=30, retries={"mode": "standard", "total_max_attempts": 3}),
    )
    if model_id == COHERE_MODEL:
        return BedrockCohereEmbeddings(client, model_id, dimensions)
    return BedrockEmbeddings(client, model_id)
