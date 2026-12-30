"""Validated settings exposed by the chat API."""
from dataclasses import dataclass
import os

from retriever_eval.generation_models import BEDROCK_MODELS, generator_model


def model_choices():
    return tuple(dict.fromkeys((generator_model(), *BEDROCK_MODELS,
                                os.getenv("OPENAI_CHAT_MODEL", "gpt-4.1-mini"))))


@dataclass(frozen=True)
class ChatSettings:
    pipeline: str = "decomposed"
    reranker: str = "cohere"
    rerank_mode: str = "on"
    candidate_depth: int = 20
    top_k: int = 5
    per_subquestion: int = 5
    model: str = ""
    prompt: str = "standard"

    def __post_init__(self):
        if not self.model:
            object.__setattr__(self, "model", generator_model())
        if (self.pipeline not in ("decomposed", "standard")
                or self.reranker not in ("cohere", "bge")
                or self.rerank_mode not in ("on", "off", "llm")
                or type(self.candidate_depth) is not int or self.candidate_depth not in (10, 20, 30, 50)
                or type(self.top_k) is not int or self.top_k not in (5, 10)
                or type(self.per_subquestion) is not int or self.per_subquestion not in (5, 10)
                or self.model not in model_choices()
                or self.prompt not in ("standard", "strict")):
            raise ValueError("Некорректные настройки чата.")
        if self.prompt == "strict" and not ("claude" in self.model or "luna" in self.model):
            raise ValueError("Строгий промпт доступен для Claude и GPT-6 Luna.")
