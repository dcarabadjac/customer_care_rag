"""Models selectable for Generation RAGAS."""
import os

from .generation_judge import generation_judge_model
from .judge import judge_model

BEDROCK_MODELS = ("global.openai.gpt-6-luna", "eu.anthropic.claude-sonnet-4-6",
                  "eu.anthropic.claude-opus-4-6-v1", "global.openai.gpt-6.3-astra",
                  "global.anthropic.claude-opus-5-6")


def generator_model(selected=None):
    default = os.getenv("GENERATION_BEDROCK_MODEL") or os.getenv("GENERATION_OPENAI_MODEL") or BEDROCK_MODELS[0]
    if selected and selected not in (*BEDROCK_MODELS, default):
        raise ValueError("Неизвестная модель генератора.")
    return selected or default


def selected_judge(selected=None):
    default = generation_judge_model()
    if selected and selected not in (*BEDROCK_MODELS, default):
        raise ValueError("Неизвестная модель судьи.")
    return selected or default


def alternative_judges(current):
    return [model for model in dict.fromkeys((generation_judge_model(), judge_model(), *BEDROCK_MODELS))
            if model != current]
