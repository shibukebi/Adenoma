import hashlib
import json
import re
from pathlib import Path
from dataclasses import dataclass, replace
from typing import Any, Mapping, Optional, Tuple
from PIL import Image
from adenoma_agent.wsi import WSIReader

class ROICropperError(RuntimeError):
    pass


@dataclass(frozen=True)
class CropArtifact(object):
    image_ref: str
    image_sha256: str
    pixel_dimensions: tuple
    mpp: object = None
    hash_scope: str = "image_content"


class ROICropper(object):
    synthetic_stub = False

    def crop(self, roi, output_dir):
        raise NotImplementedError


class ExistingImageROICropper(ROICropper):
    """Production-safe default accepting only a materialized ROI image."""

    def crop(self, roi, output_dir):
        if roi.image_path and Path(roi.image_path).exists():
            path = Path(roi.image_path).resolve()
            digest = hashlib.sha256()
            with path.open("rb") as handle:
                for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                    digest.update(chunk)
            with Image.open(path) as image:
                dimensions = tuple(int(value) for value in image.size)
            return CropArtifact(
                image_ref=str(path),
                image_sha256=digest.hexdigest(),
                pixel_dimensions=dimensions,
                mpp=roi.mpp,
            )
        raise ROICropperError(
            "ROI {0} has no materialized image; configure a WSI cropper adapter".format(
                roi.roi_id
            )
        )


class VirtualROICropper(ROICropper):
    """Explicit synthetic cropper for deterministic control-plane tests."""

    synthetic_stub = True

    def __init__(self):
        self.crops = []

    def crop(self, roi, output_dir):
        image_ref = "roi://{0}".format(roi.roi_id)
        digest = hashlib.sha256(image_ref.encode("utf-8")).hexdigest()
        artifact = CropArtifact(
            image_ref=image_ref,
            image_sha256=digest,
            pixel_dimensions=(512, 512),
            mpp=roi.mpp,
            hash_scope="reference_only_synthetic",
        )
        self.crops.append(
            {
                "roi_id": roi.roi_id,
                "image_ref": image_ref,
                "image_sha256": digest,
                "pixel_dimensions": artifact.pixel_dimensions,
            }
        )
        return artifact


def _safe_token(value):
    token = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(value or "").strip())
    return token.strip("_") or "unnamed"


class WSIROICropperV2(ROICropper):
    """Materialize v2 Planner ROIs from one WSI without importing the v1 runtime."""

    synthetic_stub = False

    def __init__(
        self,
        slide_path,
        case_alias,
        base_magnification=None,
        mpp=None,
        output_pixels=None,
        allow_raster_fixture=True,
    ):
        self.case_alias = _safe_token(case_alias)
        self.reader = WSIReader(
            Path(slide_path),
            base_magnification=base_magnification,
            mpp=mpp,
            allow_raster_fixture=allow_raster_fixture,
        )
        self.reader.require_physical_metadata()
        self.output_pixels = output_pixels
        self.crop_events = []

    @property
    def slide_dimensions(self):
        return tuple(self.reader.dimensions)

    def crop(self, roi, output_dir):
        if output_dir is None:
            raise ValueError("WSIROICropperV2 requires an output directory for provenance")
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        crop = self.reader.crop_level0_bbox(
            roi.level0_bbox,
            requested_magnification=float(roi.scale),
            output_pixels=self.output_pixels,
        )
        stem = "{0}__{1}".format(self.case_alias, _safe_token(roi.roi_id))
        image_path = crop.save(output_dir / "{0}.png".format(stem))
        public_provenance = dict(crop.provenance)
        local_source_path = public_provenance.pop("local_source_path", None)
        local_sidecar_path = output_dir / "{0}.local.provenance.json".format(stem)
        local_sidecar_path.write_text(
            json.dumps(
                {
                    "schema_version": "agentflow_wsi_roi_local_provenance_v2",
                    "case_alias": self.case_alias,
                    "roi_id": roi.roi_id,
                    "source_path": local_source_path,
                },
                ensure_ascii=False,
                indent=2,
                sort_keys=True,
            ),
            encoding="utf-8",
        )
        sidecar_path = output_dir / "{0}.provenance.json".format(stem)
        sidecar_path.write_text(
            json.dumps(
                {
                    "schema_version": "agentflow_wsi_roi_crop_v2",
                    "case_alias": self.case_alias,
                    "roi_id": roi.roi_id,
                    "slide_id": roi.slide_id,
                    "crop": public_provenance,
                    "local_provenance_ref": local_sidecar_path.name,
                },
                ensure_ascii=False,
                indent=2,
                sort_keys=True,
            ),
            encoding="utf-8",
        )
        event = {
            "case_alias": self.case_alias,
            "roi_id": roi.roi_id,
            "image_ref": str(image_path.resolve()),
            "provenance_ref": str(sidecar_path.resolve()),
            "image_sha256": crop.image_sha256,
        }
        self.crop_events.append(event)
        output_mpp = public_provenance["output_mpp"]
        return CropArtifact(
            image_ref=str(image_path.resolve()),
            image_sha256=crop.image_sha256,
            pixel_dimensions=crop.pixel_dimensions,
            mpp=(float(output_mpp[0]) + float(output_mpp[1])) / 2.0,
            hash_scope="png_file_content",
        )

    def crop_context(self, roi, output_dir, magnification=5, pixels=256, mark_roi=True):
        """Read a fixed physical context centered on an already selected ROI."""
        import math
        from dataclasses import replace
        from PIL import ImageDraw
        reader = self.reader
        b = roi.level0_bbox
        cx, cy = (b[0]+b[2])/2, (b[1]+b[3])/2
        target_mpp = 10.0 / magnification
        w, h = round(pixels*target_mpp/reader.mpp_x), round(pixels*target_mpp/reader.mpp_y)
        x, y = round(cx-w/2), round(cy-h/2)
        x0, y0, x1, y1 = max(0,x), max(0,y), min(reader.dimensions[0],x+w), min(reader.dimensions[1],y+h)
        level, ds = reader.select_level(magnification)
        canvas = Image.new('RGB', (math.ceil(w/ds),math.ceil(h/ds)), 'white')
        if x1>x0 and y1>y0:
            region = reader.read_region((x0,y0),level,(math.ceil((x1-x0)/ds),math.ceil((y1-y0)/ds))).convert('RGBA')
            white = Image.new('RGBA',region.size,'white');white.alpha_composite(region)
            canvas.paste(white.convert('RGB'),(round((x0-x)/ds),round((y0-y)/ds)))
        canvas = canvas.resize((pixels,pixels),Image.Resampling.LANCZOS)
        directory = Path(output_dir)/'reviewers'/'contexts';directory.mkdir(parents=True,exist_ok=True)
        stem = self.case_alias+'__'+_safe_token(roi.roi_id)+('__context' if mark_roi else '__global_'+str(magnification)+'x_'+str(pixels))
        raw = directory/(stem+'_raw.png');canvas.save(raw)
        box = [(b[0]-x)*pixels/w,(b[1]-y)*pixels/h,(b[2]-x)*pixels/w,(b[3]-y)*pixels/h]
        outer = [math.floor(box[0])-2,math.floor(box[1])-2,math.ceil(box[2])+1,math.ceil(box[3])+1]
        if mark_roi:
            ImageDraw.Draw(canvas).rectangle(outer,outline=(0,255,255),width=2)
        path = directory/(stem+'.png');canvas.save(path)
        registration = dict(source_roi_id=roi.roi_id,context_level0_bbox=[x,y,x+w,y+h],
            valid_level0_bbox=[x0,y0,x1,y1],padding_level0=[x0-x,y0-y,x+w-x1,y+h-y1],
            roi_box_context_pixels=box,cyan_outer_box=outer,context_pixels=pixels,context_magnification=magnification,
            actual_context_mpp=[w*reader.mpp_x/pixels,h*reader.mpp_y/pixels],
            centre_error_level0=[x+w/2-cx,y+h/2-cy],context_raw_path=str(raw.resolve()),
            context_raw_sha256=hashlib.sha256(raw.read_bytes()).hexdigest(),level=level,downsample=ds)
        metadata = dict(roi.metadata, **registration)
        (directory/(stem+'.json')).write_text(json.dumps(registration,indent=2),encoding='utf-8')
        return replace(roi,roi_id='CTX_'+roi.roi_id,level0_bbox=(x0,y0,x1,y1),scale=float(magnification),
            roi_semantics='registered_background_context',image_path=str(path.resolve()),
            image_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),pixel_dimensions=(pixels,pixels),
            mpp=target_mpp,metadata=metadata)

    def close(self):
        self.reader.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()


def context_matches(primary, candidate, role):
    """Require explicit spatial relation and passing QC, never just slide membership."""
    if (candidate.roi_id == primary.roi_id or candidate.slide_id != primary.slide_id
            or candidate.metadata.get('roi_qc_status') != 'pass'):
        return False
    a, b = primary.level0_bbox, candidate.level0_bbox
    contains = b[0] <= a[0] and b[1] <= a[1] and b[2] >= a[2] and b[3] >= a[3]
    if role in ('parent', 'parent_architecture'):
        parent_id = primary.metadata.get('parent_roi_id') or primary.metadata.get('parent_10x_roi_id')
        return candidate.roi_id == parent_id and contains
    if role == 'overview':
        return contains and candidate.scale < primary.scale
    # An adjacent view must touch/overlap the local field, not a distant tile.
    intersects = max(a[0], b[0]) <= min(a[2], b[2]) and max(a[1], b[1]) <= min(a[3], b[3])
    if role in ('adjacent_mucosa', 'quality_context'):
        return intersects and not contains
    if role == 'peer':
        parent_id = primary.metadata.get('parent_roi_id')
        return bool(parent_id) and candidate.metadata.get('parent_roi_id') == parent_id and candidate.scale == primary.scale
    return False


class ROIPreparer:
    def __init__(self, cropper, output_dir=None):
        self.cropper = cropper
        self.output_dir = Path(output_dir) if output_dir else None
        self.cache = {}
        self.source_keys={}

    def _prepare_roi(self, roi, output_path):
        cropper=ExistingImageROICropper() if roi.metadata.get('single_image') and roi.image_path else self.cropper
        artifact = cropper.crop(
            roi,
            (output_path / "reviewers" / "crops") if output_path else None,
        )
        if isinstance(artifact, str):
            artifact = CropArtifact(
                image_ref=artifact,
                image_sha256=hashlib.sha256(artifact.encode("utf-8")).hexdigest(),
                pixel_dimensions=roi.pixel_dimensions or (512, 512),
                mpp=roi.mpp,
                hash_scope="reference_only_adapter",
            )
        metadata = dict(roi.metadata)
        metadata["image_hash_scope"] = artifact.hash_scope
        return replace(
            roi,
            image_path=artifact.image_ref,
            image_sha256=artifact.image_sha256,
            pixel_dimensions=artifact.pixel_dimensions,
            mpp=artifact.mpp,
            metadata=metadata,
        )

    def prepare(self, roi):
        from adenoma_agent.agentflow.contracts.validation import L1ValidationError
        key=(roi.slide_id,tuple(roi.level0_bbox),roi.scale,tuple(roi.source_patch_ids))
        if roi.roi_id in self.source_keys and self.source_keys[roi.roi_id]!=key:raise L1ValidationError('Cached ROI source binding changed')
        self.source_keys[roi.roi_id]=key
        if roi.roi_id not in self.cache:
            self.cache[roi.roi_id] = self._prepare_roi(roi, self.output_dir)
        return self.cache[roi.roi_id]

    @staticmethod
    def context_views(primary_roi, candidates, profile):
        policies = {policy.get("view_role"): policy for policy in profile.context_policies}
        parent_policy = policies.get("parent_architecture")
        parent_roi_id = primary_roi.metadata.get("parent_roi_id")
        if not parent_policy or not parent_roi_id:
            return tuple()
        parent = ROIPreparer.roi_by_id(candidates, parent_roi_id)
        allowed_scales = tuple(
            float(value) for value in parent_policy.get("allowed_magnifications", ())
        )
        if float(parent.scale) not in allowed_scales:
            return tuple()
        return (("parent_architecture", parent),)

    @staticmethod
    def roi_by_id(candidates, roi_id):
        for candidate in candidates:
            if candidate.roi_id == roi_id:
                return candidate
        raise RuntimeError("Planner selected ROI outside candidate pool: {0}".format(roi_id))

