"""Evidence purpose is independent of the image or Reviewer identity."""

SUBTYPE_EVIDENCE = 'subtype_evidence'
DYSPLASIA_EVIDENCE = 'dysplasia_evidence'
EVIDENCE_GROUP_POLICY = 'subtype_dysplasia_separation_v1'

# These are explicit assessment outputs, not a keyword filter over cytology.
# Reactive change and atypia can also have a separate subtype-discrimination use.
DYSPLASIA_ONLY_FEATURES = frozenset((
    'dysplastic_epithelial_morphology', 'low_grade_dysplastic_morphology',
    'dysplasia_presence',
    'high_grade_focus', 'high_grade_or_definite_dysplasia',
    'dysplasia_not_evaluable_due_to_reactive_change',
))


def evidence_group(metadata, feature=None):
    explicit = metadata.get('evidence_group')
    if explicit is not None and explicit not in (SUBTYPE_EVIDENCE, DYSPLASIA_EVIDENCE):
        raise ValueError('Unknown evidence group')
    pipeline = metadata.get('pipeline_id')
    if pipeline == 'DYSPLASIA':
        if explicit == SUBTYPE_EVIDENCE:
            raise ValueError('Dysplasia pipeline cannot be routed to subtype evidence')
        return DYSPLASIA_EVIDENCE
    mandatory = (metadata.get('task_profile') in (
                    'mandatory_dysplasia_screening', 'high_grade_dysplasia_assessment', 'dysplasia_presence_screening')
                 or metadata.get('source') == 'system_mandatory_screening')
    if mandatory:
        if explicit == SUBTYPE_EVIDENCE:
            raise ValueError('Dysplasia assessment cannot be routed to subtype evidence')
        return DYSPLASIA_EVIDENCE
    if explicit == SUBTYPE_EVIDENCE:
        return SUBTYPE_EVIDENCE
    return explicit or SUBTYPE_EVIDENCE
