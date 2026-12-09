"""Write chunk records as JSON Lines."""

import json
from collections.abc import Iterable
from dataclasses import asdict
from pathlib import Path
from tempfile import NamedTemporaryFile

from .chunking import Chunk


def write_chunks_jsonl(chunks: Iterable[Chunk], output: str | Path) -> int:
    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    pending = None
    try:
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as stream:
            pending = Path(stream.name)
            for chunk in chunks:
                stream.write(json.dumps(asdict(chunk), ensure_ascii=False) + "\n")
                written += 1
        pending.replace(path)
    finally:
        if pending is not None:
            pending.unlink(missing_ok=True)
    return written
