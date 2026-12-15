"""Build context and source citations from ranked chunks."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from vector_store import SearchHit


@dataclass(frozen=True)
class ContextSource:
    label: str
    chunk_id: str
    source: str
    pages: tuple[int, ...]


@dataclass(frozen=True)
class BuiltContext:
    text: str
    sources: tuple[ContextSource, ...]


def build_context(hits: Sequence[SearchHit], *, max_chars: int) -> BuiltContext:
    """Build labeled context from whole chunks in retrieval order."""
    if max_chars < 0:
        raise ValueError(f"max_chars must be non-negative, got {max_chars}")
    all_text = []
    context_source_list = []
    available_chars = max_chars
    for hit in hits:
        label = f'[{len(all_text)+1}]'
        context_text = f'{label} {hit.chunk.embedding_text}'
        needed_chars = len(context_text) + (2 if all_text else 0)
        if available_chars >= needed_chars:
            all_text.append(context_text)
            available_chars -= needed_chars
            context_source_list.append(ContextSource(label=label, chunk_id=hit.chunk.id,
                                        source=hit.chunk.metadata['source'], pages=tuple(hit.chunk.metadata['pages'])))

    return BuiltContext(text='\n\n'.join(all_text), sources=tuple(context_source_list))


