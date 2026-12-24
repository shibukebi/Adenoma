import hashlib
import json
from pathlib import Path
from dataclasses import replace
from datetime import datetime, timezone
from adenoma_agent.agentflow.contracts.tasks import MandatoryAssessmentTask, payload_hash

class DysplasiaAssessmentStore(object):
    """Append-only snapshots are authoritative; latest.json is a projection."""

    def __init__(self, case_id, output_dir=None, initial_task=None):
        case_id = str(case_id).strip()
        if not case_id:
            raise ValueError("case_id is required")
        self.root = Path(output_dir) / "assessments" / "dysplasia" if output_dir else None
        self.events = []
        self.task = initial_task or MandatoryAssessmentTask(
            "DYS_" + hashlib.sha256(case_id.encode("utf-8")).hexdigest()[:20], case_id,
        )
        journal = self.root / "transitions.jsonl" if self.root else None
        if journal and journal.exists():
            for line in journal.read_text(encoding="utf-8").splitlines():
                event = json.loads(line)
                task = MandatoryAssessmentTask.from_dict(event["task"])
                if task.case_id != case_id or task.task_id != self.task.task_id or event["sequence"] != len(self.events):
                    raise ValueError("Invalid mandatory assessment replay identity/sequence")
                self.events.append(event)
                self.task = task
        if not self.events:
            self.save(self.task, "registered_by_orchestrator")

    def save(self, task, reason):
        if task.case_id != self.task.case_id or task.task_id != self.task.task_id:
            raise ValueError("Mandatory task identity cannot change")
        if task.assessment_profile != self.task.assessment_profile:
            raise ValueError("Dysplasia protocol changed; use a new output directory")
        event = {
            "sequence": len(self.events), "reason": reason, "task": task.to_dict(),
            "created_at": datetime.now(timezone.utc).isoformat(),
        }
        if self.root:
            self.root.mkdir(parents=True, exist_ok=True)
            with (self.root / "transitions.jsonl").open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(event, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n")
                handle.flush()
            latest = self.root / "latest.json"
            temporary = self.root / "latest.json.tmp"
            temporary.write_text(json.dumps(task.to_dict(), ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
            temporary.replace(latest)
        self.events.append(event)
        self.task = task
        return task

    def review(self, observation_id, decision, reviewed_by, expected_sha256):
        """Compatibility convenience entry; clinical interpretation belongs to Stage 5."""
        from adenoma_agent.agentflow.stages.stage5_evidence.service import review_assessment
        return review_assessment(self, observation_id, decision, reviewed_by, expected_sha256)

    def add_supplemental_observation_suggestions(self, suggestions, reason="stage2_task_intent"):
        """Attach Stage 2 proposals to this task without creating another task."""
        existing = {row["suggestion_id"]: row for row in self.task.supplemental_observation_suggestions}
        added = False
        for suggestion in suggestions:
            row = dict(suggestion)
            suggestion_id = str(row.get("suggestion_id") or "")
            if not suggestion_id:
                raise ValueError("Supplemental suggestion requires suggestion_id")
            prior = existing.get(suggestion_id)
            if prior is not None and prior != row:
                raise ValueError("Supplemental suggestion identity already has different content")
            if prior is None:
                existing[suggestion_id] = row
                added = True
        if not added:
            return self.task
        return self.save(
            replace(self.task, supplemental_observation_suggestions=tuple(existing.values())),
            reason,
        )

    def record_review(self, observation_id, decision, reviewed_by, expected_sha256):
        """Explicit review API; callers cannot accidentally approve other text."""
        if decision not in ("accepted", "rejected") or not str(reviewed_by).strip():
            raise ValueError("Review requires accepted/rejected decision and reviewer identity")
        rows, found = [], False
        for row in self.task.observations:
            row = dict(row)
            if row["observation"]["observation_id"] == observation_id:
                if row["sha256"] != expected_sha256 or payload_hash(row["observation"]) != expected_sha256:
                    raise ValueError("Observation review hash mismatch")
                if row['review_status'] in ('accepted', 'rejected') and row['review_status'] != decision:
                    raise ValueError('A finalized review requires a new adjudication observation')
                row.update(review_status=decision, reviewed_by=str(reviewed_by),
                           reviewed_at=datetime.now(timezone.utc).isoformat())
                found = True
            rows.append(row)
        if not found:
            raise ValueError("Review references an unknown observation")
        return self.save(replace(self.task, observations=tuple(rows)), "observation_review_recorded")

    def accepted_evidence(self):
        from adenoma_agent.agentflow.stages.stage5_evidence.service import accepted_assessment_evidence
        return accepted_assessment_evidence(self.task)


class AssessmentResultStore:
    """Immutable derived Stage 5 records; raw observations remain in their source journals."""

    def __init__(self, output_dir):
        self.root = Path(output_dir) / 'assessments' / 'evidence_groups'

    def save(self, state):
        root = self.root / ('state_{0:06d}'.format(state.state_version))
        root.mkdir(parents=True, exist_ok=True)
        artifacts = {
            'evidence_groups.json': {hypothesis.hypothesis_id: {
                'subtype_evidence': hypothesis.subtype_evidence,
                'dysplasia_evidence': hypothesis.dysplasia_evidence,
            } for hypothesis in state.hypotheses},
            'normalization.json': state.diagnostic_readiness.get('normalization', {}),
            'assessment_results.json': [item.to_dict() for item in state.assessment_results],
            'contributions.json': [item.to_dict() for item in state.evidence_effects],
            'readiness.json': state.diagnostic_readiness,
        }
        if state.decision_policy_version == 'two_condition_v1':
            artifacts['confidence.json'] = state.diagnostic_confidence
            artifacts['evidence_queue.json'] = state.evidence_queue
        for name, payload in artifacts.items():
            value = {'case_id': state.case_id, 'state_id': state.state_id,
                     'snapshot_id': state.ledger_snapshot_id, 'evidence_processing_version': state.evidence_processing_version,
                     'payload': payload}
            encoded = json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False).encode('utf-8')
            path = root / name
            try:
                with path.open('xb') as handle:
                    handle.write(encoded)
            except FileExistsError:
                if path.read_bytes() != encoded:
                    raise ValueError('Refusing to overwrite a different Stage 5 assessment artifact')
        return root
