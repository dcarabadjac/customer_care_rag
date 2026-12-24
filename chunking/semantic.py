"""Local semantic chunking for prose. Tables and tariffs remain unchanged."""
from functools import lru_cache
import re
import textwrap

MODEL = "intfloat/multilingual-e5-small"
REVISION = "614241f622f53c4eeff9890bdc4f31cfecc418b3"
DIRECTORY = "parsed/multilingual-e5-small"
DEFAULT_THRESHOLD = 0.78
TOP_LEVEL_HEADING = re.compile(r"^\s*(\d+)\.\s+\D")


def sentences(text, max_chars=1200):
    """Split prose into sentences, preserving short numeric and abbreviation forms."""
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return []
    parts = re.split(r'(?<=[.!?])(?<!\d\.)\s+(?=[A-ZĂÂÎȘȚŞŢА-ЯЁ0-9«„“"])', text)
    merged = []
    abbreviations = re.compile(r"(?:\b(?:nr|art|alin|pct|dr|dl|dna|str|etc|ex|pag|г|ул|ст|п|им)|\b[A-Z])\.$", re.I)
    for part in parts:
        if merged and abbreviations.search(merged[-1]):
            merged[-1] += " " + part
        else:
            merged.append(part)
    return [piece for part in merged for piece in
            textwrap.wrap(part, width=max_chars, break_long_words=True, break_on_hyphens=False)]


@lru_cache(maxsize=1)
def _encoder():
    import torch
    from transformers import AutoModel, AutoTokenizer
    try:
        tokenizer = AutoTokenizer.from_pretrained(DIRECTORY, local_files_only=True)
        model = AutoModel.from_pretrained(DIRECTORY, local_files_only=True, use_safetensors=True)
    except OSError as exc:
        raise ValueError("Скачайте модель командой ./scripts/download_semantic_model.sh") from exc
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    return tokenizer, model.to(device).eval(), device


def embed_texts(items, *, query=False):
    """Encode locally with the E5 query/passage prefixes."""
    if not items:
        return []
    import torch
    tokenizer, model, device = _encoder()
    vectors = []
    with torch.inference_mode():
        for start in range(0, len(items), 16):
            prefix = "query: " if query else "passage: "
            batch = [prefix + t for t in items[start:start + 16]]
            inputs = tokenizer(batch, padding=True, truncation=True, max_length=512,
                               return_tensors="pt").to(device)
            hidden = model(**inputs).last_hidden_state.float()
            mask = inputs["attention_mask"].unsqueeze(-1)
            pooled = (hidden * mask).sum(1) / mask.sum(1).clamp(min=1)
            vectors.append(torch.nn.functional.normalize(pooled, p=2, dim=1).cpu())
        return torch.cat(vectors).tolist()


def similarities(items):
    if len(items) < 2:
        return []
    import torch
    matrix = torch.tensor(embed_texts(items))
    return (matrix[:-1] * matrix[1:]).sum(1).tolist()


def split_scored(items, scores, max_chars=1200, threshold=DEFAULT_THRESHOLD):
    """Return chunks and boundary records. Boundary index denotes the next sentence."""
    if max_chars < 1 or not -1 <= threshold <= 1 or len(scores) != max(0, len(items) - 1):
        raise ValueError("Некорректные параметры семантического чанкинга.")
    chunks, boundaries = [], []
    current = []
    size = 0
    min_chars = max(1, max_chars // 4)
    for i, sentence in enumerate(items):
        if len(sentence) > max_chars:
            raise ValueError("Предложение превышает max_chars.")
        if current:
            similarity = scores[i - 1]
            reason = ("size" if size + 1 + len(sentence) > max_chars else
                      "semantic" if size >= min_chars and similarity < threshold else None)
            if reason:
                chunks.append(" ".join(current))
                boundaries.append({"index": i, "similarity": similarity, "reason": reason})
                current, size = [], 0
        current.append(sentence)
        size += len(sentence) + (1 if size else 0)
    if current:
        chunks.append(" ".join(current))
    return chunks, boundaries


def semantic_parts(text, max_chars=1200, threshold=DEFAULT_THRESHOLD):
    items = sentences(text, max_chars)
    chunks, _ = split_scored(items, similarities(items), max_chars, threshold)
    return chunks


def semantic_page_parts(text, max_chars=1200, threshold=DEFAULT_THRESHOLD, parent_heading=None):
    """Chunk a page within top-level sections and repeat their heading as context."""
    groups = []
    current, heading = [], parent_heading

    def flush():
        if current:
            groups.append(("\n".join(current), heading))
            current.clear()

    for line in text.splitlines():
        match = TOP_LEVEL_HEADING.match(line)
        is_toc = bool(re.search(r"\.{3,}|…", line))
        if match and not is_toc and len(line) <= 180:
            flush()
            heading = line.strip()
        current.append(line)
    flush()

    chunks = []
    for body, context in groups:
        budget = max(1, max_chars - len(context or "") - bool(context))
        for chunk in semantic_parts(body, budget, threshold):
            if context and context not in chunk:
                chunk = f"{context}\n{chunk}"
            chunks.append(chunk)
    return chunks, heading
