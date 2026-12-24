"""Shared candidate filter for manifest and Mucosa/CONCH retrieval routes."""
import json
import logging
import math
from pathlib import Path
import numpy as np

LOG=logging.getLogger(__name__)


def filter_candidates(candidates, cache_dir, *, enabled=True, minimum=10, case_id=None):
    candidates=tuple(candidates)
    report=dict(patches_before_dedup=len(candidates),patches_after_dedup=len(candidates),status='disabled')
    if not enabled:
        return candidates,report
    try:
        cache=Path(cache_dir)
        metadata=json.loads((cache/'serial_section_dedup.json').read_text())
        if case_id is not None and str(metadata['case_id'])!=str(case_id):
            raise ValueError('serial-section case identity mismatch')
        coordinate=metadata['coordinate']
        window=coordinate['level0_window']; downsample=float(coordinate['mask_downsample'])
        if not math.isfinite(downsample) or downsample<=0:
            raise ValueError('invalid mask downsample')
        mask=np.load(cache/'kept_tissue_mask.npy',allow_pickle=False)
        if mask.ndim!=2:
            raise ValueError('invalid kept mask shape')
        kept=[]
        for candidate in candidates:
            x1,y1,x2,y2=candidate.level0_bbox
            x=math.floor(((x1+x2)/2-window[0])/downsample)
            y=math.floor(((y1+y2)/2-window[1])/downsample)
            if 0<=x<mask.shape[1] and 0<=y<mask.shape[0] and mask[y,x]:
                kept.append(candidate)
        report['patches_matching_kept_mask']=len(kept)
        if len(kept)<minimum:
            raise ValueError('fewer than %d candidates after dedup (%d)'%(minimum,len(kept)))
        report.update(patches_after_dedup=len(kept),status='filtered',cache_dir=str(cache))
        return tuple(kept),report
    except (OSError,ValueError,KeyError,TypeError,EOFError,IndexError,OverflowError) as exc:
        LOG.warning('Serial-section dedup fallback: %s',exc)
        report.update(status='fallback_full_pool',warning=str(exc))
        return candidates,report
