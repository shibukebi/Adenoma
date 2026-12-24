"""Small NumPy/stdlib embedding adapters used by the retrieval MVP.

The descriptor functions are deterministic and replaceable.  They intentionally
do not pretend to be a pathology model; a future CONCH/CLIP/FAISS implementation
can keep the same ``embed_*`` and cosine interfaces.
"""

import hashlib
import math
import re
from typing import Any, Iterable, List, Mapping, Optional, Sequence, Tuple

from .image_retrieval import image_descriptor
from .text_embedding import text_descriptor


TEXT_EMBEDDING_VERSION = "hashed_text_v1"
IMAGE_EMBEDDING_VERSION = "rgb_gray_hist_v1"
EMBEDDING_VERSION = TEXT_EMBEDDING_VERSION + "+" + IMAGE_EMBEDDING_VERSION


def embed_text(value: Any, dimensions: int = 256) -> List[float]:
    return text_descriptor(str(value or ""), dimensions=dimensions)


def embed_image(path: Any) -> List[float]:
    vector, _ = image_descriptor(path)
    return vector


def cosine_similarity(left: Sequence[float], right: Sequence[float]) -> float:
    if not left or len(left) != len(right):
        return 0.0
    return float(sum(float(a) * float(b) for a, b in zip(left, right)))


def normalize_scores(values: Iterable[float]) -> List[float]:
    rows = [float(value) for value in values]
    if not rows:
        return []
    low, high = min(rows), max(rows)
    if high <= low:
        return [1.0 if high > 0 else 0.0 for _ in rows]
    return [(value - low) / (high - low) for value in rows]


def descriptor_for_record(record: Mapping[str, Any]) -> List[float]:
    """Build a text descriptor from a card/asset without leaking labels."""
    text = " ".join(str(record.get(key) or "") for key in ("caption_text", "nearby_text", "morphology_summary", "discriminator_question", "feature_ids", "normalized_entities"))
    return embed_text(text)


# Short aliases used by small evaluation scripts.
cosine = cosine_similarity
text_embedding = embed_text
image_embedding = embed_image


__all__ = ["TEXT_EMBEDDING_VERSION", "IMAGE_EMBEDDING_VERSION", "EMBEDDING_VERSION", "embed_text", "embed_image", "text_embedding", "image_embedding", "cosine_similarity", "cosine", "normalize_scores", "descriptor_for_record"]
