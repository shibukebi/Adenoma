"""Versioned decision data; no model or runtime imports."""
from dataclasses import dataclass, field
from typing import Mapping
import math
from .domain import DictMixin

TWO_CONDITION_VERSION = 'two_condition_v1'
LEGACY_DECISION_VERSION = 'assessment_readiness_v1'


@dataclass(frozen=True)
class EvidenceQueueSnapshot(DictMixin):
    case_id: str
    evidence_snapshot_id: str
    leading_hypothesis_id: str
    ranking_fingerprint: str
    planning_invocation_id: str
    roi_index_sha256: str
    capability_sha256: str
    value_policy_id: str
    assessment_context_sha256: str
    tasks: tuple = ()
    critical_questions: tuple = ()
    evaluated_clue_ids: tuple = ()
    planning_evaluated: bool = False
    roi_novelty_evaluated: bool = False
    capabilities_evaluated: bool = False
    complete: bool = False
    provenance: Mapping = field(default_factory=dict)
    schema_version: str = 'evidence_queue_v1'

    def __post_init__(self):
        if self.schema_version != 'evidence_queue_v1' or not self.case_id or not self.evidence_snapshot_id:
            raise ValueError('Invalid evidence queue identity')
        for name in ('planning_evaluated', 'roi_novelty_evaluated', 'capabilities_evaluated', 'complete'):
            if type(getattr(self, name)) is not bool:
                raise ValueError('Evidence queue coverage flags must be booleans')
        for name in ('tasks', 'critical_questions'):
            rows = tuple(dict(row) for row in getattr(self, name))
            object.__setattr__(self, name, rows)
        object.__setattr__(self, 'evaluated_clue_ids', tuple(self.evaluated_clue_ids))
        object.__setattr__(self, 'provenance', dict(self.provenance))
        task_ids = set()
        statuses = {'completed', 'accepted', 'superseded', 'not_required', 'pending', 'retrieved', 'observed', 'pending_review', 'blocked', 'failed'}
        for task in self.tasks:
            if not task.get('task_id') or task['task_id'] in task_ids or task.get('status') not in statuses:
                raise ValueError('Invalid evidence queue task identity/status')
            task_ids.add(task['task_id'])
            if task.get('origin', 'llm_plan') not in ('llm_plan', 'system_mandatory'):
                raise ValueError('Unknown evidence acquisition task origin')
            if type(task.get('actionable')) is not bool or type(task.get('critical', False)) is not bool:
                raise ValueError('Evidence task actionability/criticality must be boolean')
            value = task.get('expected_value')
            if value is not None and (type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value <= 1):
                raise ValueError('Invalid evidence task value')

    @classmethod
    def from_dict(cls, value):
        return cls(**dict(value))
