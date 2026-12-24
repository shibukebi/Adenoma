"""Compatibility entry: both normalizers now use linear exact de-duplication."""
from .normalization import EvidenceNormalizer


class IndexedEvidenceNormalizer(EvidenceNormalizer):
    pass
