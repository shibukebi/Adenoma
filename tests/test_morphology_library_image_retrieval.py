import tempfile
from pathlib import Path

from PIL import Image

from adenoma_agent.morphology_library.image_retrieval import image_descriptor, search_hybrid, search_image
from adenoma_agent.morphology_library.index import build_index
from adenoma_agent.morphology_library.extract import write_jsonl


def test_descriptor_and_image_search_are_deterministic():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        image_a = root / "a.png"
        image_b = root / "b.png"
        Image.new("RGB", (32, 32), (220, 120, 120)).save(str(image_a))
        Image.new("RGB", (32, 32), (30, 40, 200)).save(str(image_b))
        vector, dimensions = image_descriptor(image_a)
        assert len(vector) == 304
        assert dimensions == (32, 32)
        manifest = root / "manifest.jsonl"
        pages = root / "pages.jsonl"
        assets = root / "assets.jsonl"
        cards = root / "cards.jsonl"
        db = root / "library.sqlite"
        write_jsonl(manifest, [{"document_id": "D1", "page_count": 1}])
        write_jsonl(pages, [{"document_id": "D1", "pdf_page": 1, "printed_page": 1, "candidate": True, "organ_scope": "colorectal", "site_scope": "colon", "text_excerpt": "serrated"}])
        write_jsonl(assets, [
            {"asset_id": "A", "document_id": "D1", "pdf_page": 1, "printed_page": 1, "organ_scope": "colorectal", "site_scope": "colon", "task_axis": "morphology", "dysplasia_axis": "none", "image_path": str(image_a), "image_sha256": "a" * 64, "caption_text": "basal crypt dilation", "nearby_text": "basal crypt dilation", "normalized_entities": ["H_SSL"], "source_terms": [], "source_bbox": None, "metadata": {}},
            {"asset_id": "B", "document_id": "D1", "pdf_page": 1, "printed_page": 1, "organ_scope": "colorectal", "site_scope": "colon", "task_axis": "morphology", "dysplasia_axis": "none", "image_path": str(image_b), "image_sha256": "b" * 64, "caption_text": "surface serration", "nearby_text": "surface serration", "normalized_entities": ["H_HP"], "source_terms": [], "source_bbox": None, "metadata": {}},
        ])
        write_jsonl(cards, [])
        build_index(db, manifest, pages, assets, cards)
        image_results = search_image(db, image_a, limit=2)
        assert image_results[0]["record_id"] == "A"
        hybrid_results = search_hybrid(db, text_query="basal crypt dilation", query_image=image_a, limit=2)
        assert hybrid_results[0]["record_id"] == "A"
