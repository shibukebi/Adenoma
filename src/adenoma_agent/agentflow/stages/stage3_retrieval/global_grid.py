"""Nonoverlapping physical WSI grid for global CONCH classification."""
from dataclasses import replace
import math
import numpy as np
from ..stage4_description.conch_zero_shot_all_patches.conch import CanonicalPatchRows


def build_global_grid_rows(candidates, preparer, *, extraction=None, scope=None):
    """Tile at 5x / 256 pixels (512um stride), then apply mucosa QC to each new field.

    Existing candidates identify slide/lesion membership only, never tile centers.
    Outside-slide pixels are white; coverage uses the entire padded tile area.
    """
    candidates = tuple(candidates)
    if not candidates:
        return CanonicalPatchRows((), dict(source_patch_count=0, qc_pass_count=0, qc_excluded_count=0))
    cropper = preparer.cropper
    reader = cropper.reader
    width, height = reader.dimensions
    magnification, pixels = 5.0, 256
    field_um = pixels * (10.0 / magnification)
    tw, th = round(field_um / reader.mpp_x), round(field_um / reader.mpp_y)
    template = candidates[0]
    mask = None
    if extraction is not None:
        with np.load(extraction.mask_references['maps_npz'], allow_pickle=False) as arrays:
            mask = np.asarray(arrays['mucosa_candidate_mask'], dtype=bool)
        window = extraction.mask_coordinate_metadata['level0_window']
        ds = float(extraction.mask_coordinate_metadata['mask_downsample'])
    restricted = (scope or {}).get('kind') == 'lesion'
    rows=[];total=excluded=0
    for gy, y in enumerate(range(0, height, th)):
        for gx, x in enumerate(range(0, width, tw)):
            bbox=(x,y,x+tw,y+th)
            overlaps=[c for c in candidates if c.slide_id==template.slide_id and
                      c.level0_bbox[0]<x+tw and c.level0_bbox[2]>x and
                      c.level0_bbox[1]<y+th and c.level0_bbox[3]>y]
            if restricted and not overlaps:
                continue
            total+=1
            if mask is not None:
                mx0=max(0,math.floor((x-window[0])/ds));mx1=min(mask.shape[1],math.ceil((x+tw-window[0])/ds))
                my0=max(0,math.floor((y-window[1])/ds));my1=min(mask.shape[0],math.ceil((y+th-window[1])/ds))
                coverage=0.
                if mx1>mx0 and my1>my0:
                    xx=window[0]+np.arange(mx0,mx1)*ds; yy=window[1]+np.arange(my0,my1)*ds
                    wx=np.maximum(0,np.minimum(xx+ds,min(x+tw,width))-np.maximum(xx,x))
                    wy=np.maximum(0,np.minimum(yy+ds,min(y+th,height))-np.maximum(yy,y))
                    coverage=float(wy @ mask[my0:my1,mx0:mx1] @ wx)/(tw*th)
            else:
                # Legacy non-mucosa input: measure tissue on the new tile itself below.
                coverage=None
            if coverage is not None and coverage<.30:
                excluded+=1;continue
            pid=f'{template.slide_id}__5x__r{gy:05d}_c{gx:05d}'
            roi=replace(template,roi_id=pid,level0_bbox=bbox,scale=magnification,source_patch_ids=(pid,),
                        image_path=None,image_sha256=None,metadata={})
            try:
                prepared=cropper.crop_context(roi,preparer.output_dir,magnification=magnification,pixels=pixels,mark_roi=False)
                if coverage is None:
                    from PIL import Image
                    with Image.open(prepared.image_path) as image:
                        a=np.asarray(image.convert('RGB')).astype(float)
                    coverage=float((((a.mean(-1)<235)&((a.max(-1)-a.min(-1))>8))|(a.mean(-1)<210)).mean())
                    if coverage<.30:
                        excluded+=1;continue
                failure=None
            except Exception as exc:
                prepared=None;failure=str(exc)
            rows.append(dict(patch_id=pid,roi_id=pid,slide_id=template.slide_id,
                image_path=prepared.image_path if prepared else '',image_sha256=prepared.image_sha256 if prepared else None,
                image_hash_scope='image_content',magnification=magnification,pixel_dimensions=[pixels,pixels],
                level0_bbox=list(bbox),source_patch_ids=[pid],mucosa_coverage=coverage,
                coverage_basis='mucosa_mask' if mask is not None else 'image_tissue_proxy',
                crop_registration=dict(prepared.metadata) if prepared else {},preparation_failure=failure))
    for row in rows:
        row.update(qc_total_count=total,qc_pass_count=len(rows),qc_excluded_count=excluded)
    return CanonicalPatchRows(rows,dict(source_patch_count=total,qc_pass_count=len(rows),qc_excluded_count=excluded,
        grid_magnification=magnification,grid_pixels=pixels,grid_stride_level0=[tw,th],grid_origin_level0=[0,0],grid_overlap=False))
