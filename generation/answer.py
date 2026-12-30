"""Generate grounded answers with a LangChain chat model."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import TYPE_CHECKING

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate


if TYPE_CHECKING:
    from langchain_core.language_models.chat_models import BaseChatModel

    from retrieval.context import BuiltContext, ContextSource


@dataclass(frozen=True)
class GeneratedAnswer:
    text: str
    sources: tuple[ContextSource, ...]
    invalid_citations: tuple[str, ...] = ()


def generate_answer(
    question: str, context: BuiltContext, model: BaseChatModel, *, system_instructions: str = ""
) -> GeneratedAnswer:
    """Answer from the context and return the sources cited in the answer."""
    if not context.text.strip():
        return GeneratedAnswer(text='Answer not available', sources=())

    prompt = ChatPromptTemplate.from_messages([
            (
                "system",
                "Answer using only the supplied context. Cite supporting passages "
                "using their labels, such as [1]. If the context does not contain "
                "the answer, say that there is insufficient information. Answer in "
                "the language of the user's question." + (
                    "\n\n" + system_instructions if system_instructions else ""
                ),
            ),
            (
                "human",
                "Context:\n{context}\n\nQuestion:\n{question}",
            ),
        ])

    chain = prompt | model | StrOutputParser()
    answer = chain.invoke({"question": question, "context": context.text})

    sources_by_label = {source.label: source for source in context.sources}
    labels = dict.fromkeys(re.findall(r"\[[0-9]+\]", answer))
    cited_sources = []
    invalid_citations = []
    for label in labels:
        if label not in sources_by_label:
            invalid_citations.append(label)
            continue
        cited_sources.append(sources_by_label[label])

    return GeneratedAnswer(text=answer, sources=tuple(cited_sources), invalid_citations=tuple(invalid_citations))
