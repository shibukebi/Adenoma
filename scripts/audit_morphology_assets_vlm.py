#!/usr/bin/env python3
"""Run VLM quality review for morphology-library image/caption pairs.

The script talks to the repository's local Qwen VLM server (``POST /predict``)
and writes one auditable JSONL row per asset.  It deliberately keeps the VLM
decision separate from the extractor's machine metadata: a reviewer can reject
the image, the caption binding, or both without rewriting the source records.
"""

import argparse
import base64
import json
import os
import re
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional


SCHEMA_VERSION = "morphology_asset_vlm_review_v1"
PROMPT_VERSION = "morphology_asset_caption_binding_v1"


def _json_rows(path: Path) -> Iterable[Dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                raise ValueError("{} line {} is not an object".format(path, line_number))
            yield value


def _resolve_image(asset: Mapping[str, Any], image_root: Path) -> Optional[Path]:
    value = str(asset.get("image_path") or "").strip()
    if not value:
        return None
    candidate = Path(value)
    if not candidate.is_absolute():
        candidate = image_root / candidate
    candidate = candidate.expanduser().resolve()
    return candidate if candidate.is_file() else None


def build_review_prompt(asset: Mapping[str, Any]) -> str:
    caption = str(asset.get("caption_text") or "").strip()
    figure = str(asset.get("figure_label") or "").strip()
    panel = str(asset.get("panel_label") or "").strip()
    kind = str((asset.get("metadata") or {}).get("asset_kind") or "unknown")
    # Keep the supplied caption bounded.  Nearby page text is intentionally not
    # sent as a caption: it was the source of the previous full-page mismatch.
    caption = caption[:2400]
    return """You are a strict pathology image quality reviewer. Review the attached image and the proposed figure caption.

Determine BOTH:
1. whether the visible image is a pathology image (histology, cytology, gross pathology, endoscopy/pathology micrograph, or a clearly labeled pathology panel), rather than a page of prose, bibliography, table, logo, diagram, or unrelated image;
2. whether the proposed caption describes the visible image and is bound to this image, rather than to a neighboring panel or the page as a whole.

Do not infer a match from the caption alone. If the image is a full-page screenshot, a text-only page, or the visible content is too small to judge, use uncertain or no and explain why. A caption that names a lesion but is visibly attached to a different panel is mismatch.

Return JSON only with this exact shape:
{{
  "is_pathology_image": "yes|no|uncertain",
  "pathology_image_confidence": 0.0,
  "caption_binding": "match|mismatch|uncertain|no_caption",
  "caption_binding_confidence": 0.0,
  "image_content": "brief visible-content description",
  "caption_evidence": "brief comparison of caption and visible image",
  "reasons": ["short reason"]
}}

Asset metadata (use only as context, not as proof):
- asset kind: {kind}
- figure label: {figure}
- panel label: {panel}
- proposed caption: {caption}
""".format(kind=kind, figure=figure, panel=panel, caption=caption)


def _extract_json(text: str) -> Optional[Dict[str, Any]]:
    text = str(text or "").strip()
    candidates = [text]
    match = re.search(r"\{.*\}", text, flags=re.S)
    if match:
        candidates.append(match.group(0))
    for candidate in candidates:
        try:
            value = json.loads(candidate)
        except (TypeError, ValueError):
            continue
        if isinstance(value, dict):
            return value
    return None


def normalize_review(raw: Optional[Mapping[str, Any]]) -> Dict[str, Any]:
    value = dict(raw or {})
    image_status = str(value.get("is_pathology_image") or "uncertain").strip().lower()
    if image_status not in {"yes", "no", "uncertain"}:
        image_status = "uncertain"
    binding = str(value.get("caption_binding") or "uncertain").strip().lower()
    if binding not in {"match", "mismatch", "uncertain", "no_caption"}:
        binding = "uncertain"
    def confidence(key: str) -> float:
        try:
            number = float(value.get(key, 0.0))
        except (TypeError, ValueError):
            number = 0.0
        return round(max(0.0, min(1.0, number)), 4)
    reasons = value.get("reasons")
    if not isinstance(reasons, list):
        reasons = [str(reasons)] if reasons else []
    return {
        "is_pathology_image": image_status,
        "pathology_image_confidence": confidence("pathology_image_confidence"),
        "caption_binding": binding,
        "caption_binding_confidence": confidence("caption_binding_confidence"),
        "image_content": str(value.get("image_content") or "").strip()[:1000],
        "caption_evidence": str(value.get("caption_evidence") or "").strip()[:1400],
        "reasons": [str(item).strip()[:400] for item in reasons if str(item).strip()][:8],
    }


def call_vlm(server_url: str, image_path: Path, prompt: str, timeout: float, max_new_tokens: int) -> Dict[str, Any]:
    payload = json.dumps(
        {
            "image_path": str(image_path),
            "prompt": prompt,
            "max_new_tokens": int(max_new_tokens),
            "stage": "morphology_asset_review",
        }
    ).encode("utf-8")
    request = urllib.request.Request(
        server_url,
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        body = json.loads(response.read().decode("utf-8"))
    text = body.get("text") if isinstance(body, dict) else body
    parsed = _extract_json(str(text or ""))
    if parsed is None:
        raise ValueError("VLM response did not contain a JSON object")
    return normalize_review(parsed)


def _existing(path: Path) -> Dict[str, Dict[str, Any]]:
    if not path.exists():
        return {}
    result: Dict[str, Dict[str, Any]] = {}
    for row in _json_rows(path):
        asset_id = str(row.get("asset_id") or "").strip()
        if asset_id:
            result[asset_id] = row
    return result


def audit_assets(
    assets_path: Path,
    output_path: Path,
    image_root: Path,
    server_url: str,
    timeout: float,
    max_new_tokens: int,
    retries: int,
    limit: Optional[int] = None,
) -> Dict[str, int]:
    previous = _existing(output_path)
    rows = list(_json_rows(assets_path))
    if limit is not None:
        rows = rows[: max(0, int(limit))]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    counters = {"total": len(rows), "reviewed": 0, "skipped": 0, "errors": 0}
    with output_path.open("w", encoding="utf-8") as handle:
        for asset in rows:
            asset_id = str(asset.get("asset_id") or "").strip()
            image_path = _resolve_image(asset, image_root)
            if not asset_id or image_path is None:
                counters["skipped"] += 1
                row = {
                    "schema_version": SCHEMA_VERSION,
                    "asset_id": asset_id,
                    "status": "skipped",
                    "error": "image_path_missing_or_not_found",
                }
            elif asset_id in previous and previous[asset_id].get("status") == "ok":
                counters["reviewed"] += 1
                row = previous[asset_id]
            else:
                prompt = build_review_prompt(asset)
                review = None
                error = ""
                for attempt in range(max(1, retries + 1)):
                    try:
                        review = call_vlm(server_url, image_path, prompt, timeout, max_new_tokens)
                        break
                    except (OSError, ValueError, urllib.error.URLError, urllib.error.HTTPError) as exc:
                        error = str(exc)
                        if attempt + 1 < max(1, retries + 1):
                            time.sleep(min(10.0, 1.5 * (attempt + 1)))
                if review is None:
                    counters["errors"] += 1
                    row = {
                        "schema_version": SCHEMA_VERSION,
                        "asset_id": asset_id,
                        "status": "error",
                        "error": error[:1000],
                    }
                else:
                    counters["reviewed"] += 1
                    row = {
                        "schema_version": SCHEMA_VERSION,
                        "asset_id": asset_id,
                        "status": "ok",
                        "image_path": str(asset.get("image_path") or ""),
                        "image_sha256": asset.get("image_sha256", ""),
                        "document_id": asset.get("document_id", ""),
                        "pdf_page": asset.get("pdf_page"),
                        "figure_label": asset.get("figure_label", ""),
                        "panel_label": asset.get("panel_label"),
                        "caption_text": asset.get("caption_text", ""),
                        "extractor_caption_binding_method": asset.get("caption_binding_method", ""),
                        "extractor_caption_binding_score": asset.get("caption_binding_score", 0.0),
                        "reviewer": "morphology_asset_vlm_reviewer",
                        "prompt_version": PROMPT_VERSION,
                        "review": review,
                    }
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    return counters


def main() -> int:
    parser = argparse.ArgumentParser(description="Audit morphology-library images and caption bindings with a VLM.")
    parser.add_argument("--assets", type=Path, required=True, help="figure_assets.jsonl")
    parser.add_argument("--image-root", type=Path, required=True, help="root containing image_path files")
    parser.add_argument("--output", type=Path, required=True, help="review JSONL output")
    parser.add_argument("--server-url", default=os.environ.get("MORPHOLOGY_VLM_URL", "http://127.0.0.1:8000/predict"))
    parser.add_argument("--timeout", type=float, default=180.0)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--retries", type=int, default=2)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    summary = audit_assets(
        args.assets,
        args.output,
        args.image_root,
        args.server_url,
        args.timeout,
        args.max_new_tokens,
        args.retries,
        args.limit,
    )
    print(json.dumps(summary, ensure_ascii=False, sort_keys=True))
    return 0 if summary["errors"] == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())
