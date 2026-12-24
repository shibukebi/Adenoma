import tempfile
from pathlib import Path

from adenoma_agent.morphology_library.extract import write_jsonl
from adenoma_agent.morphology_library.index import build_index
from adenoma_agent.morphology_library.text_embedding import search_text_embedding, text_descriptor


def test_hashed_text_descriptor_is_deterministic_and_indexed():
    assert text_descriptor("basal crypt dilation") == text_descriptor("basal crypt dilation")
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        manifest, pages, assets, cards, db = [root / name for name in ("manifest.jsonl", "pages.jsonl", "assets.jsonl", "cards.jsonl", "library.sqlite")]
        write_jsonl(manifest, [{"document_id": "D", "page_count": 1}])
        write_jsonl(pages, [{"document_id": "D", "pdf_page": 1, "candidate": True, "organ_scope": "colorectal", "site_scope": "colon", "text_excerpt": "basal crypt dilation"}])
        write_jsonl(assets, [{"asset_id": "A", "document_id": "D", "pdf_page": 1, "printed_page": 1, "organ_scope": "colorectal", "site_scope": "colon", "task_axis": "morphology", "dysplasia_axis": "none", "image_path": "", "image_sha256": "", "caption_text": "basal crypt dilation", "nearby_text": "basal crypt dilation", "normalized_entities": ["H_SSL"], "source_terms": [], "source_bbox": None, "metadata": {}}])
        write_jsonl(cards, [])
        build_index(db, manifest, pages, assets, cards)
        assert search_text_embedding(db, "basal crypt dilation", limit=1)[0]["record_id"] == "A"
