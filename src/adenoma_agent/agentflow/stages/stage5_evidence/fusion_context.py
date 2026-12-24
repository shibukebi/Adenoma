"""Attach trusted planning polarity to supplied observations, never invent selections."""
from copy import deepcopy
from ..stage1_hypothesis.dsmil import DSMIL_CLASS_LABELS
from .planning_context import absence_significance

CANONICAL_11_CLASSES = list(DSMIL_CLASS_LABELS)
DYSPLASTIC_VARIANTS = ['SSLD', 'TSAD', 'TAD', 'TVAD']
NON_DYSPLASTIC_BASE_CLASSES = ['SSL', 'TSA', 'Tubular adenoma', 'Tubulovillous adenoma']


def prepare_target_for_final_fusion(target_entry, clue_meta, spec_meta):
    target = deepcopy(target_entry)
    clue, spec = clue_meta or {}, spec_meta or {}
    ratio = spec.get('assessment_type') == 'COMPOSITIONAL_RATIO'
    significance = absence_significance(clue, spec)
    target['absence_significance'] = significance or ('defining' if ratio else 'focal_ancillary')
    target['evaluation_scope'] = clue.get('evaluation_scope') or ('global' if ratio else 'partial')
    for key in ('supports_if_present', 'opposes_if_present'):
        target[key] = deepcopy(clue.get(key) or [])
    if clue.get('hypotheses_mapping'):
        target['hypotheses_mapping'] = deepcopy(clue['hypotheses_mapping'])
    options = {o['option_id']: o for o in (clue.get('visual_options') or [])}
    for key in ('patch_relations', 'patch_results'):
        for row in target.get(key, []):
            row.pop('selected_option_detail', None)
            row.pop('candidate_option_details', None)
            if 'candidate_option_ids' in row:
                row['candidate_option_details'] = [deepcopy(options[k]) for k in (row.get('candidate_option_ids') or []) if k in options]
            option_id = row.get('selected_option_id')
            if option_id in options:
                option = options[option_id]
                row['selected_option_detail'] = {k: deepcopy(option.get(k, [] if k in ('supports', 'opposes') else None))
                    for k in ('option_id', 'category', 'visual_text', 'supports', 'opposes')}
    return target
