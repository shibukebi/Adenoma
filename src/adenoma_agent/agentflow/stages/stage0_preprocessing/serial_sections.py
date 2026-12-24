"""Conservative serial-section selection in the real tissue-mask coordinate frame."""
import hashlib
import json
import logging
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

LOG = logging.getLogger(__name__)

PROMPT = Path(__file__).resolve().parents[5] / 'projects/agentflow/prompts/serial_section_dedup_v1.md'


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def save_json(path, data):
    path = Path(path)
    tmp = path.with_suffix('.json.tmp')
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False))
    tmp.replace(path)


def _draw(image, islands, shape, keep=None, discard=()):
    image = image.convert('RGB').copy()
    image.thumbnail((1600, 1600))
    sx, sy = image.width / shape[1], image.height / shape[0]
    draw = ImageDraw.Draw(image)
    size = max(18, min(42, image.width // 35))
    try:
        font = ImageFont.truetype('DejaVuSans.ttf', size)
    except OSError:
        font = ImageFont.load_default()
    for island in islands:
        x, y, w, h = island['bbox']
        box = tuple(round(v) for v in (x*sx, y*sy, (x+w)*sx, (y+h)*sy))
        chosen = keep is None or island['display_id'] in keep
        discarded = island['display_id'] in discard
        color = 'black' if keep is None else ('#b8860b' if discarded else ('green' if chosen else 'red'))
        if chosen:
            draw.rectangle(box, outline=color, width=3)
        else:
            x1,y1,x2,y2=box
            for start in range(x1,x2,14):
                draw.line((start,y1,min(start+7,x2),y1),fill=color,width=3)
                draw.line((start,y2,min(start+7,x2),y2),fill=color,width=3)
            for start in range(y1,y2,14):
                draw.line((x1,start,x1,min(start+7,y2)),fill=color,width=3)
                draw.line((x2,start,x2,min(start+7,y2)),fill=color,width=3)
        text=str(island['display_id']) + (' discard' if discarded else '')
        label=draw.textbbox((box[0]+3,box[1]+3),text,font=font)
        draw.rectangle((label[0]-2,label[1]-2,label[2]+3,label[3]+2),fill='white')
        draw.text((box[0]+3,box[1]+3),text,font=font,fill='black')
    return image


def _validate(payload, count):
    if not isinstance(payload, dict):
        raise ValueError('response must be an object')
    has_serial=payload.get('has_serial_sections')
    if has_serial is not None and type(has_serial) is not bool:
        raise ValueError('has_serial_sections must be boolean')
    if 'has_serial_sections' in payload and has_serial is None:
        raise ValueError('has_serial_sections must be boolean')
    valid=set(range(1,count+1))
    keep=payload.get('keep_ids')
    groups=payload.get('groups')
    discard=payload.get('discard_ids', [])
    if (not isinstance(discard,list) or any(type(i) is not int or i not in valid for i in discard)
            or len(discard)!=len(set(discard))):
        raise ValueError('invalid discard_ids')
    if not isinstance(keep,list) or not isinstance(groups,list):
        raise ValueError('missing groups/keep_ids')
    keep=[i for i in keep if type(i) is int and i in valid]
    if set(keep) & set(discard):
        raise ValueError('discard_ids cannot appear in keep_ids')
    flat=[]
    for group in groups:
        if not isinstance(group,list) or not group or any(type(i) is not int or i not in valid for i in group):
            raise ValueError('invalid group')
        flat.extend(group)
        if has_serial is not False and sum(i in keep for i in group)!=1:
            raise ValueError('each group must keep exactly one')
    if (set(flat) & set(discard) or set(flat) | set(discard) != valid
            or len(flat)+len(discard)!=count or len(keep)!=len(set(keep))):
        raise ValueError('groups must partition all displayed IDs')
    if has_serial is False:
        keep=sorted(valid-set(discard))
        groups=[[i] for i in keep]
    if not keep:
        raise ValueError('keep_ids is empty; retain all valid tissue islands')
    return groups, keep, discard, str(payload.get('reason',''))


def _merge_fragments(labels, stats, max_area_ratio, max_distance):
    """Attach small islands to a larger fixed parent using exact pixel distance.

    Parent candidates exceed the fragment cutoff, so fragments cannot form a
    chain that joins two real serial sections. Only a fragment-sized local
    window is transformed; bounding-box distance is never the final decision.
    """
    maximum=int(stats[1:, cv2.CC_STAT_AREA].max()) if len(stats)>1 else 0
    cutoff=maximum*max_area_ratio
    parents=[i for i in range(1,len(stats)) if stats[i,4]>cutoff]
    merged=[]
    if not parents or max_distance<=0:
        return merged
    padding=int(np.ceil(max_distance))
    for fragment in range(1,len(stats)):
        if stats[fragment,4]>=cutoff:
            continue
        x,y,w,h=stats[fragment,:4]
        x1=max(0,x-padding); y1=max(0,y-padding)
        x2=min(labels.shape[1],x+w+padding); y2=min(labels.shape[0],y+h+padding)
        local=labels[y1:y2,x1:x2]
        fragment_pixels=local==fragment
        nearby=set(np.unique(local)) & set(parents)
        best=None
        for parent in sorted(nearby):
            distances=cv2.distanceTransform((local!=parent).astype(np.uint8),cv2.DIST_L2,cv2.DIST_MASK_PRECISE)
            distance=float(distances[fragment_pixels].min())
            if distance<max_distance and (best is None or (distance,parent)<best[:2]):
                best=(distance,int(parent))
        if best is not None:
            distance,parent=best
            merged.append(dict(fragment_original_label_id=fragment,parent_original_label_id=parent,
                               area=int(stats[fragment,4]),distance_mask_pixels=distance))
    for row in merged:
        fragment=row['fragment_original_label_id'];parent=row['parent_original_label_id']
        x,y,w,h=stats[fragment,:4]
        local=labels[y:y+h,x:x+w]
        local[local==fragment]=parent
    return merged


def _component_geometry(original_stats, original_centers, merged):
    """Update original-label geometry algebraically after fragment attachment."""
    removed={row['fragment_original_label_id'] for row in merged}
    stats={i:original_stats[i].tolist() for i in range(1,len(original_stats)) if i not in removed}
    centroids={i:tuple(original_centers[i]) for i in stats}
    for row in merged:
        child=row['fragment_original_label_id'];parent=row['parent_original_label_id']
        x,y,w,h,area=stats[parent];cx,cy,cw,ch,ca=original_stats[child]
        px,py=centroids[parent];fx,fy=original_centers[child]
        centroids[parent]=((px*area+fx*ca)/(area+ca),(py*area+fy*ca)/(area+ca))
        left=min(x,cx);top=min(y,cy)
        stats[parent]=[int(left),int(top),int(max(x+w,cx+cw)-left),
                       int(max(y+h,cy+ch)-top),int(area+ca)]
    return stats,centroids


def _protect_group_areas(groups, keep, areas, min_group_area_ratio):
    """An inconsistent group has no reliable representative: retain every member."""
    protected=[];warnings=[];selected=set(keep)
    for group in groups:
        ratio=min(areas[i] for i in group)/max(areas[i] for i in group)
        if len(group)>1 and ratio<min_group_area_ratio:
            warning=dict(code='group_area_ratio_below_minimum',group=list(group),
                         areas={str(i):areas[i] for i in group},area_ratio=ratio,
                         min_group_area_ratio=min_group_area_ratio,restored_ids=sorted(set(group)-selected))
            warnings.append(warning)
            LOG.warning('Serial-section group %s area ratio %.4f < %.4f; split and retain all members',
                        group,ratio,min_group_area_ratio)
            protected.extend([[i] for i in group]);selected.update(group)
        else:
            protected.append(group)
    return protected, sorted(selected), warnings


def deduplicate(*, case_id, tissue_mask, thumbnail, cache_dir, coordinate, vlm=None,
                min_area_ratio=0.05, morph_open_kernel=0, source_identity=None, model_identity=None,
                merge_fragment_max_area_ratio=0.12, merge_fragment_max_distance=0.0, min_group_area_ratio=0.5):
    mask=np.asarray(tissue_mask,dtype=bool)
    if mask.ndim!=2:
        raise ValueError('tissue_mask must be 2D')
    if (not 0 <= min_area_ratio <= 1 or morph_open_kernel < 0
            or not 0 <= merge_fragment_max_area_ratio <= 1
            or not np.isfinite(merge_fragment_max_distance) or merge_fragment_max_distance < 0
            or not 0.5 <= min_group_area_ratio <= 1):
        raise ValueError('invalid connected component configuration')
    cache=Path(cache_dir);cache.mkdir(parents=True,exist_ok=True)
    prompt=PROMPT.read_text()
    key=fingerprint(dict(version=3,case_id=case_id,coordinate=coordinate,source=source_identity,
        shape=mask.shape,mask_sha256=hashlib.sha256(mask.tobytes()).hexdigest(),
        min_area_ratio=min_area_ratio,morph_open_kernel=morph_open_kernel,
        merge_fragment_max_area_ratio=merge_fragment_max_area_ratio,
        merge_fragment_max_distance=merge_fragment_max_distance, min_group_area_ratio=min_group_area_ratio,
        prompt=prompt,model=model_identity))
    meta=cache/'serial_section_dedup.json'
    if meta.exists() and (cache/'kept_tissue_mask.npy').exists() and (cache/'serial_section_qa.png').exists():
        try:
            data=json.loads(meta.read_text())
            kept=np.load(cache/'kept_tissue_mask.npy',allow_pickle=False)
            if data['cache_key']==key and kept.shape==mask.shape:
                return kept.astype(bool),data
        except (ValueError,KeyError,OSError):
            pass
    working=mask.astype('uint8')
    if morph_open_kernel:
        working=cv2.morphologyEx(working,cv2.MORPH_OPEN,np.ones((morph_open_kernel,morph_open_kernel),np.uint8))
    count,labels,stats,centroids=cv2.connectedComponentsWithStats(working,8)
    maximum=int(stats[1:,cv2.CC_STAT_AREA].max()) if count>1 else 0
    merged=_merge_fragments(labels,stats,merge_fragment_max_area_ratio,merge_fragment_max_distance)
    geometry, centers=_component_geometry(stats,centroids,merged)
    original=[i for i in geometry if geometry[i][4]>=maximum*min_area_ratio]
    filtered_labels=[i for i in geometry if i not in set(original)]
    original.sort(key=lambda i:(centers[i][0],centers[i][1]))
    islands=[dict(display_id=n,original_label_id=i,bbox=geometry[i][:4],area=int(geometry[i][4])) for n,i in enumerate(original,1)]
    groups=[[i] for i in range(1,len(original)+1)];keep=list(range(1,len(original)+1));discard=[];reason=''
    has_serial=False;warnings=[];vlm_groups=None;vlm_keep=None
    if len(original)<=1:
        kept=np.isin(labels,original);status='single_tissue_skipped'
    else:
        som=cache/'serial_section_som.png';_draw(thumbnail,islands,mask.shape).save(som)
        try:
            if vlm is None:
                raise RuntimeError('serial-section VLM unavailable')
            area_note=json.dumps({str(i['display_id']):i['area'] for i in islands},sort_keys=True)
            input_prompt=prompt+'\n各编号真实组织mask前景像素面积（不是外接框面积）：'+area_note+'。请用这些面积核对2倍红线。'
            response=vlm(som,input_prompt,cache)
            if isinstance(response,str):
                (cache/'vlm_response.txt').write_text(response)
                response=json.loads(response)
            groups,keep,discard,reason=_validate(response,len(original))
            vlm_groups=response.get('groups');vlm_keep=response.get('keep_ids')
            has_serial=response.get('has_serial_sections',any(len(g)>1 for g in groups))
            areas={i['display_id']:i['area'] for i in islands}
            groups,keep,warnings=_protect_group_areas(groups,keep,areas,min_group_area_ratio)
            status='completed'
        except Exception as exc:
            reason='Conservative fallback: '+str(exc);status='vlm_fallback_keep_all'
        kept=np.isin(labels,[original[i-1] for i in keep])
    data=dict(case_id=case_id,cache_key=key,coordinate=coordinate,total_islands=count-1,
        valid_islands=len(original),display_to_original={str(i['display_id']):i['original_label_id'] for i in islands},
        groups=groups,keep_ids=keep,discard_ids=discard,reason=reason,status=status,
        has_serial_sections=has_serial,effective_has_serial_sections=any(len(g)>1 for g in groups),
        warnings=warnings,vlm_groups=vlm_groups,vlm_keep_ids=vlm_keep,
        display_areas={str(i['display_id']):i['area'] for i in islands},
        merged_fragments=merged,filtered_original_label_ids=filtered_labels,
        preprocessing_config=dict(min_area_ratio=min_area_ratio,
            merge_fragment_max_area_ratio=merge_fragment_max_area_ratio,
            merge_fragment_max_distance=merge_fragment_max_distance,morph_open_kernel=morph_open_kernel,
            min_group_area_ratio=min_group_area_ratio),
        kept_area_ratio=float(kept.sum()/mask.sum()) if mask.any() else 1.0,
        source_identity=source_identity,model_identity=model_identity)
    tmp=cache/'kept_tissue_mask.tmp.npy';np.save(tmp,kept);tmp.replace(cache/'kept_tissue_mask.npy')
    _draw(thumbnail,islands,mask.shape,keep,discard).save(cache/'serial_section_qa.png')
    save_json(meta,data)
    return kept,data
