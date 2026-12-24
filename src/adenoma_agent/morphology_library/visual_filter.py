"""Lightweight visual screening for extracted PDF image objects.

This module deliberately does not use a generative model.  It is a conservative
pre-filter for obvious extraction noise (arrow-only layers, black masks, text
snippets and tiny decorative objects).  Histology, gross specimens and endoscopy
remain eligible; the result is a screening decision and must still be reviewed
against the rendered source page.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping


@dataclass(frozen=True)
class VisualScreen:
    decision: str
    score: float
    reasons: List[str]
    metrics: Dict[str, float]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "decision": self.decision,
            "score": round(float(self.score), 4),
            "reasons": list(self.reasons),
            "metrics": {key: round(float(value), 6) for key, value in self.metrics.items()},
        }


def _screen_pixels(path: Path) -> VisualScreen:
    try:
        from PIL import Image
    except ImportError:
        return VisualScreen("uncertain", 0.0, ["Pillow is unavailable"], {})

    try:
        with Image.open(str(path)) as source:
            image = source.convert("RGB")
            width, height = image.size
            if width < 32 or height < 32:
                return VisualScreen("reject", 0.0, ["image is too small"], {"width": width, "height": height})
            sample = image.copy()
            sample.thumbnail((192, 192))
            pixels = list(sample.getdata())
            sample_width, sample_height = sample.size
    except (OSError, ValueError):
        return VisualScreen("uncertain", 0.0, ["image could not be decoded"], {})

    count = float(max(1, len(pixels)))
    black = sum(1 for red, green, blue in pixels if max(red, green, blue) < 32) / count
    white = sum(1 for red, green, blue in pixels if min(red, green, blue) > 245) / count
    saturated = 0
    tissue_color = 0
    red_purple = 0
    dark = 0
    edge_like = 0
    gray_values = []
    for red, green, blue in pixels:
        high = max(red, green, blue)
        low = min(red, green, blue)
        sat = (high - low) / float(max(1, high))
        saturated += int(sat > 0.16)
        # H&E-like pink/purple or gross/endoscopic tissue colors.  This is only
        # a positive cue; it is intentionally broad to avoid rejecting stains.
        if sat > 0.12 and high > 55:
            tissue_color += 1
        if red + blue > green * 1.18 and sat > 0.10 and high > 55:
            red_purple += 1
        if high < 100:
            dark += 1
        gray = (0.299 * red) + (0.587 * green) + (0.114 * blue)
        gray_values.append(gray)
    saturated_fraction = saturated / count
    tissue_fraction = tissue_color / count
    red_purple_fraction = red_purple / count
    dark_fraction = dark / count
    # A cheap edge proxy catches dense text and arrow outlines without pulling in
    # OpenCV: adjacent luminance jumps are common in text/marker-only crops.
    if sample_width > 1 and sample_height > 1:
        for row in range(sample_height):
            for col in range(sample_width - 1):
                if abs(gray_values[row * sample_width + col] - gray_values[row * sample_width + col + 1]) > 80:
                    edge_like += 1
        edge_density = edge_like / float(sample_height * max(1, sample_width - 1))
    else:
        edge_density = 0.0

    metrics = {
        "width": float(width),
        "height": float(height),
        "black_fraction": black,
        "white_fraction": white,
        "dark_fraction": dark_fraction,
        "saturated_fraction": saturated_fraction,
        "tissue_color_fraction": tissue_fraction,
        "red_purple_fraction": red_purple_fraction,
        "edge_density": edge_density,
    }
    reasons: List[str] = []
    score = 0.5
    if saturated_fraction < 0.04 and dark_fraction < 0.08 and tissue_fraction < 0.05:
        return VisualScreen("reject", 0.0, ["nearly achromatic sparse-marking crop", "likely arrows, diagram or grayscale text layer"], metrics)
    if black > 0.62 and tissue_fraction < 0.08:
        return VisualScreen("reject", 0.0, ["mostly black image with no tissue-color signal", "likely arrow/mask layer"], metrics)
    if white > 0.78 and tissue_fraction < 0.08 and dark_fraction > 0.015:
        return VisualScreen("reject", 0.0, ["mostly white text-like crop without tissue-color signal"], metrics)
    if tissue_fraction > 0.28 or red_purple_fraction > 0.16:
        score += 0.35
        reasons.append("has tissue-like color/texture signal")
    elif saturated_fraction > 0.18:
        score += 0.12
        reasons.append("has non-text color variation")
    else:
        score -= 0.12
        reasons.append("weak tissue-color signal")
    if edge_density > 0.28 and tissue_fraction < 0.18:
        score -= 0.25
        reasons.append("edge-heavy and weakly tissue-like")
    decision = "accept" if score >= 0.62 else "uncertain"
    return VisualScreen(decision, max(0.0, min(1.0, score)), reasons, metrics)


def screen_image(path: Path) -> Dict[str, Any]:
    """Return a JSON-safe visual screening result for one image."""
    return _screen_pixels(Path(path)).to_dict()


def screen_asset(asset: Mapping[str, Any], image_root: Path) -> Dict[str, Any]:
    value = str(asset.get("image_path") or "").strip()
    path = Path(value)
    if not path.is_absolute():
        path = image_root / path
    result = screen_image(path)
    result["asset_id"] = str(asset.get("asset_id") or "")
    result["image_path"] = value
    result["exists"] = path.is_file()
    if not result["exists"]:
        result["decision"] = "uncertain"
        result["reasons"] = ["image file is missing"]
    return result
