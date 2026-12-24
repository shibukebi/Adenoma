"""Resolve Stage 5 controls with legacy read compatibility."""
def stage5_configuration(config):
    root = config.get('stage5', {}) or {}
    review = root.get('review_policy') or config.get('review_policy') or config.get('evidence_review') or {'mode': 'automated'}
    mode = review.get('mode', 'automated')
    if mode == 'model_only_research':
        mode = 'automated'
    if mode not in ('human_review', 'automated'):
        raise ValueError('Unsupported Stage 5 review policy')
    if mode == 'automated' and review.get('require_human_review') is True:
        raise ValueError('Automated review cannot require human review')
    for key in ('accept_contract_valid_observation', 'reject_invalid_output', 'allow_unmapped_descriptive_evidence'):
        if mode == 'automated' and review.get(key) is False:
            raise ValueError('Automated review requires ' + key)
    if root.get('evidence_update', {}).get('recompute_from_active_ledger') is False:
        raise ValueError('Stage 5 must recompute from active Ledger')
    chief = dict(config.get('stage5_chief', config.get('stage5_deepseek', {})) or {})
    chief.update(root.get('chief') or {})
    if chief.get('mode', 'explanation') not in ('explanation', 'probability_fusion', 'score_fusion'):
        raise ValueError('Unsupported Chief mode')
    chief.setdefault('enabled', bool(chief.get('evidence_assessment_enabled') or chief.get('explanation_enabled')))
    if chief.get('explanation_only_after_code_decision') is False:
        raise ValueError('Explanation must follow code decision')
    return mode, chief
