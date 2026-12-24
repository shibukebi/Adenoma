from dataclasses import replace

from adenoma_agent.agentflow.contracts.domain import ChiefDecision, ConflictObject
from adenoma_agent.agentflow.knowledge import default_knowledge_base
from adenoma_agent.agentflow.stages.stage5_evidence.reducer import EvidenceReducer
from typing import Mapping
from adenoma_agent.agentflow.contracts.tasks import REQUIREMENTS
from adenoma_agent.agentflow.contracts.evidence_groups import SUBTYPE_EVIDENCE

class DysplasiaLabelProjection(object):
    """Only explicitly verified dataset definitions may project new results."""

    def __init__(self, definition=None, allowed_labels=()):
        self.version = None
        self.rules = {}
        if definition is None:
            return
        if (
            not isinstance(definition, Mapping)
            or definition.get("schema_version") != "dysplasia_label_projection_v1"
            or definition.get("review_status") != "verified"
            or not str(definition.get("version", "")).strip()
            or not str(definition.get("reviewed_by", "")).strip()
        ):
            raise ValueError("Dysplasia label projection requires a versioned, verified definition")
        self.version = str(definition["version"])
        for rule in definition.get("rules", ()):
            key = (rule["hypothesis_id"], rule["neoplastic_dysplasia"], rule["grade"])
            if key[0] not in REQUIREMENTS or key in self.rules or rule["final_label"] not in allowed_labels:
                raise ValueError("Invalid, ambiguous, or unknown dysplasia label projection rule")
            if key[1] not in ("identified", "not_identified_in_reviewed_tissue") or key[2] not in ("low_grade", "high_grade", "not_applicable"):
                raise ValueError("Label projection cannot encode an unresolved assessment")
            self.rules[key] = rule["final_label"]

    def project(self, interpretation):
        if interpretation is None:
            return None
        return self.rules.get((
            interpretation.hypothesis_id, interpretation.neoplastic_dysplasia, interpretation.grade,
        ))



def _split_pipeline_decisions(decision, state):
    """Expose independent morphology and Dysplasia outcomes for evaluation."""
    task = getattr(state, "dysplasia_assessment", None)
    morphology = dict(decision.morphology_result or {})
    morphology_status = morphology.get("status")
    if morphology_status is None:
        morphology_status = "final" if decision.status == "final" else "uncertain"
    morphology.update({
        "status": morphology_status,
        "pipeline_id": "MORPHOLOGY",
        "hypothesis_id": morphology.get("hypothesis_id") or decision.morphology_hypothesis_id,
        "confidence": morphology.get("diagnostic_confidence", decision.diagnostic_confidence),
    })
    if task is None:
        dysplasia = {
            "status": "disabled",
            "pipeline_id": "DYSPLASIA",
            "assessment_id": None,
            "grade": None,
        }
    else:
        interpretation = task.interpretation(decision.morphology_hypothesis_id) if decision.morphology_hypothesis_id else None
        dysplasia = {
            "status": task.assessment_status,
            "pipeline_id": "DYSPLASIA",
            "assessment_id": task.task_id,
            "workflow_status": task.workflow_status,
            "grade": interpretation.grade if interpretation else None,
            "dysplasia_presence": interpretation.neoplastic_dysplasia if interpretation else "unassessed",
            "assessment_profile": task.assessment_profile,
            "scope": task.scope, "reviewed_roi_ids": list(task.reviewed_roi_ids),
            "grade_status": task.grade_status, "extent_status": task.extent_status,
            "review_required": True,
        }
    overall = "complete" if decision.status == "final" and dysplasia["status"] in ("resolved", "disabled") else "incomplete"
    return replace(
        decision,
        morphology_decision=morphology,
        dysplasia_decision=dysplasia,
        overall_case_status=overall,
    )


def enforce_mandatory_assessment(decision, state, projection=None, decision_policy=None):
    """Final-output barrier also used when an injected Chief ignores the task."""
    two_conditions = getattr(state, 'decision_policy_version', None) == 'two_condition_v1'
    if two_conditions:
        from .stages.stage5_evidence.confidence import DiagnosticConfidencePolicy
        from .stages.stage5_evidence.decision import evaluate_two_conditions
        report = evaluate_two_conditions(state, state.hypotheses, state.diagnostic_confidence,
                                         state.evidence_queue, decision_policy or DiagnosticConfidencePolicy())
        split_budget = 'morphology_max_actions' in getattr(state, 'budget', {})
        morphology_valid = (
            report['condition1']['satisfied']
            and (report['diagnostic_ready'] or split_budget)
            and decision.morphology_hypothesis_id == report['leading_hypothesis_id']
        )
        morphology = dict(decision.morphology_result or {}, hypothesis_id=report['leading_hypothesis_id'],
                          target='morphology_7class', stopping_rule=report,
                          diagnostic_confidence=report['condition1']['confidence'],
                          status='final' if morphology_valid else 'uncertain')
        if not morphology_valid:
            morphology['status'] = 'uncertain'
            decision = replace(decision, status='uncertain', final_label=None, final_diagnosis=None,
                               unresolved_questions=tuple(dict.fromkeys(decision.unresolved_questions + tuple(report['unresolved_questions']))))
        decision = replace(decision, diagnostic_confidence=report['condition1']['confidence'], morphology_result=morphology)
    task = getattr(state, "dysplasia_assessment", None)
    if task is None:
        if two_conditions and decision.status == 'final':
            return _split_pipeline_decisions(replace(decision, status='uncertain', final_label=None, final_diagnosis=None,
                               label_projection_status='unavailable',
                               unresolved_questions=decision.unresolved_questions + ('Independent grade/legacy-label projection is unavailable',)), state)
        return _split_pipeline_decisions(decision, state)  # Explicitly disabled or historical task.
    interpretation = task.interpretation(decision.morphology_hypothesis_id)
    projected_label = projection.project(interpretation) if projection and task.assessment_profile != "standard_colorectal_dysplasia_presence_v1" else None
    projection_status = "compatible" if projected_label else "unavailable"
    reason = None
    if not task.ready_for(decision.morphology_hypothesis_id):
        reason = "Mandatory dysplasia assessment is incomplete, unreviewed, or inconsistent with subtype."
    elif not projected_label:
        reason = "Subtype-specific dysplasia has no verified legacy-label projection."
    elif decision.status == "final" and decision.final_label != projected_label:
        reason = "Chief label does not match the verified dysplasia projection."
    updates = {
        "dysplasia_assessment": task.to_dict(),
        "subtype_interpretation": interpretation.to_dict() if interpretation else None,
        "label_projection_status": projection_status,
        "label_projection_version": projection.version if projection else None,
        "dysplasia_state": task.assessment_status,
        "morphology_result": dict(decision.morphology_result or {}, hypothesis_id=decision.morphology_hypothesis_id),
    }
    if reason:
        updates.update({
            **({} if 'morphology_max_actions' in getattr(state, 'budget', {}) else {
                'status': 'uncertain', 'final_label': None, 'final_diagnosis': None,
            }),
            'diagnostic_confidence': (decision.diagnostic_confidence if two_conditions else min(0.49, decision.diagnostic_confidence)),
            'unresolved_questions': tuple(sorted(set(decision.unresolved_questions + (reason,)))),
        })
    return _split_pipeline_decisions(replace(decision, **updates), state)


class StructuredGuidelineRetriever(object):
    """Retrieves only versioned local entries; it never free-generates advice."""

    def __init__(self, knowledge_base):
        self.knowledge_base = knowledge_base

    def retrieve(self, final_label):
        entry = self.knowledge_base.guideline_for_label(final_label)
        if entry is None:
            return {
                "status": "not_configured",
                "source": None,
                "source_version": None,
                "recommendation": None,
                "knowledge_version": self.knowledge_base.version,
                "non_clinical": True,
            }
        payload = dict(entry)
        payload.setdefault("status", "retrieved")
        payload.setdefault("knowledge_version", self.knowledge_base.version)
        payload.setdefault("non_clinical", True)
        return payload


class RuleBasedChiefAgent(object):
    """Contract-first Chief used until a validated Chief model is integrated."""

    def __init__(
        self,
        knowledge_base=None,
        max_conflict_rounds=2,
        enable_management_recommendation=True,
        require_reviewer_evidence=False,
        dysplasia_label_projection=None,
        decision_policy=None,
    ):
        self.decision_policy = decision_policy
        self.knowledge_base = knowledge_base or default_knowledge_base()
        self.reducer = EvidenceReducer()
        self.guideline_retriever = StructuredGuidelineRetriever(self.knowledge_base)
        self.max_conflict_rounds = int(max_conflict_rounds)
        self.enable_management_recommendation = bool(enable_management_recommendation)
        self.require_reviewer_evidence = bool(require_reviewer_evidence)
        self.dysplasia_label_projection = DysplasiaLabelProjection(
            dysplasia_label_projection, self.knowledge_base.label_names,
        )

    def decide(self, final_plan, snapshot, round_index=0, agent_state=None):
        return enforce_mandatory_assessment(
            self._decide(final_plan, snapshot, round_index, agent_state), agent_state,
            self.dysplasia_label_projection, self.decision_policy,
        )

    def _decide(self, final_plan, snapshot, round_index=0, agent_state=None):
        if agent_state is not None and agent_state.decision_policy_version == 'two_condition_v1':
            return self._decide_two_conditions(final_plan, snapshot, agent_state)
        view = self.reducer.reduce(
            snapshot,
            active_evidence_ids=(agent_state.active_evidence_ids if agent_state is not None else None),
            evidence_group_filter=(SUBTYPE_EVIDENCE if agent_state is not None
                                   and agent_state.evidence_processing_version == 'assessment_v1' else None),
        )
        ranked = final_plan.ranked_hypotheses
        top = ranked[0] if ranked else None
        conflicts = self._conflicts(top, ranked, view, round_index, agent_state=agent_state)
        conflict_ids = []
        for conflict in conflicts:
            conflict_ids.extend(conflict.conflicting_evidence_ids)
        if top is None:
            return self._uncertain(
                top,
                final_plan,
                conflicts,
                conflict_ids,
                reason="No morphology hypothesis could be ranked.",
            )
        if agent_state is not None and agent_state.diagnostic_scope_status != "adequate":
            return self._uncertain(
                top,
                final_plan,
                conflicts,
                conflict_ids,
                reason="Diagnostic scope is incomplete or outside the seven-hypothesis morphology scope.",
            )
        if final_plan.termination_status != "sufficient_evidence_stop" or conflicts:
            return self._uncertain(
                top,
                final_plan,
                conflicts,
                conflict_ids,
                reason="Evidence is incomplete, conflicting, or the review budget stopped before diagnostic readiness.",
            )
        if not top.decision_ready or not top.observed_supporting_evidence:
            return self._uncertain(
                top,
                final_plan,
                conflicts,
                conflict_ids,
                reason="A hypothesis seed cannot replace required morphology evidence.",
            )
        if self.require_reviewer_evidence:
            reviewer_evidence_ids = {
                record.evidence_id
                for record in snapshot.records
                if record.evidence_type == "reviewer_evidence"
            }
            grouped_support = bool(
                agent_state is not None
                and getattr(agent_state, 'evidence_processing_version', 'legacy_feature_v1') == 'assessment_v1'
                and agent_state.dysplasia_assessment is not None
                and agent_state.dysplasia_assessment.ready_for(top.hypothesis_id)
                and any(effect.hypothesis_id == top.hypothesis_id and effect.direction == 'support'
                        and effect.contribution > 0 and effect.metadata.get('diagnostic_valid')
                        for effect in agent_state.evidence_effects)
            )
            if not reviewer_evidence_ids.intersection(set(top.observed_supporting_evidence)) and not grouped_support:
                return self._uncertain(
                    top,
                    final_plan,
                    conflicts,
                    conflict_ids,
                    reason="Final morphology requires traceable Reviewer evidence.",
                )
        template = self.knowledge_base.hypothesis(top.hypothesis_id)
        dysplasia_state = top.dysplasia_state
        task = getattr(agent_state, "dysplasia_assessment", None)
        if task is not None:
            final_label = self.dysplasia_label_projection.project(task.interpretation(top.hypothesis_id))
            if not task.ready_for(top.hypothesis_id) or final_label is None:
                return self._uncertain(
                    top, final_plan, conflicts, conflict_ids,
                    reason="Mandatory assessment or verified subtype-specific label projection is unresolved.",
                )
            dysplasia_state = task.assessment_status
        elif dysplasia_state not in ("supported", "not_supported"):
            return self._uncertain(
                top,
                final_plan,
                conflicts,
                conflict_ids,
                reason="Dysplasia state is unresolved.",
            )
        else:
            final_label = template.final_label_mapping.get(dysplasia_state)
        if final_label is None:
            return self._uncertain(
                top,
                final_plan,
                conflicts,
                conflict_ids,
                reason="The morphology/dysplasia state has no legal 11-class projection.",
            )
        supporting = list(top.observed_supporting_evidence)
        if task is not None:
            supporting.extend(task.interpretation(top.hypothesis_id).evidence_ids)
        dysplasia_feature = view.features.get("high_grade_or_definite_dysplasia")
        if dysplasia_feature is not None:
            if dysplasia_state == "supported":
                supporting.extend(dysplasia_feature.present_evidence_ids)
            elif dysplasia_state == "not_supported":
                supporting.extend(dysplasia_feature.absent_evidence_ids)
        return ChiefDecision(
            status="final",
            final_label=final_label,
            final_diagnosis=self.knowledge_base.diagnosis_name(final_label),
            diagnostic_confidence=min(
                0.99,
                max(0.0, top.required_evidence_coverage * (1.0 - top.conflict_score)),
            ),
            morphology_hypothesis_id=top.hypothesis_id,
            dysplasia_state=dysplasia_state,
            supporting_evidence_ids=tuple(sorted(set(supporting))),
            conflicting_evidence_ids=tuple(sorted(set(conflict_ids))),
            unresolved_questions=tuple(),
            conflicts=tuple(conflicts),
            management_recommendation=(
                self.guideline_retriever.retrieve(final_label)
                if self.enable_management_recommendation
                else None
            ),
            knowledge_version=self.knowledge_base.version,
            non_clinical=True,
        )

    def _decide_two_conditions(self, plan, snapshot, state):
        from .stages.stage5_evidence.confidence import DiagnosticConfidencePolicy
        from .stages.stage5_evidence.decision import evaluate_two_conditions
        # Missing injected deployment policy cannot certify a saved confidence.
        policy = self.decision_policy or DiagnosticConfidencePolicy()
        report = evaluate_two_conditions(state, state.hypotheses, state.diagnostic_confidence, state.evidence_queue, policy)
        leading = report['leading_hypothesis_id']
        valid_snapshot = snapshot.case_id == state.case_id and snapshot.snapshot_id == state.ledger_snapshot_id
        ready = report['diagnostic_ready'] and valid_snapshot and plan.termination_status == 'sufficient_evidence_stop'
        task = state.dysplasia_assessment
        interpretation = task.interpretation(leading) if task and leading else None
        label = self.dysplasia_label_projection.project(interpretation)
        projected = bool(ready and label and task and task.ready_for(leading))
        questions = list(report['unresolved_questions'])
        if not valid_snapshot:
            questions.append('Chief state and evidence snapshot mismatch')
        if ready and not projected:
            questions.append('Seven-class morphology is finalized; independent grade/legacy-label projection is unavailable')
        top = state.hypothesis(leading) if leading else None
        return ChiefDecision(
            status='final' if projected else 'uncertain', final_label=label if projected else None,
            final_diagnosis=self.knowledge_base.diagnosis_name(label) if projected else None,
            diagnostic_confidence=report['condition1']['confidence'], morphology_hypothesis_id=leading,
            dysplasia_state=task.assessment_status if task else 'unassessed',
            supporting_evidence_ids=tuple(top.supporting_evidence_ids) if top else (),
            conflicting_evidence_ids=tuple(top.contradicting_evidence_ids) if top else (),
            unresolved_questions=tuple(questions), conflicts=(), management_recommendation=None,
            knowledge_version=self.knowledge_base.version,
            morphology_result={'hypothesis_id': leading, 'diagnosis': top.subtype if top else None,
                               'status': 'final' if ready else 'uncertain', 'target': 'morphology_7class',
                               'diagnostic_confidence': report['condition1']['confidence'],
                               'confidence_status': report['condition1']['status'],
                               'calibration': state.diagnostic_confidence, 'stopping_rule': report},
        )

    def _uncertain(self, top, final_plan, conflicts, conflict_ids, reason):
        unresolved = list(final_plan.unresolved_questions)
        unresolved.append(reason)
        supporting = tuple(top.observed_supporting_evidence) if top else tuple()
        return ChiefDecision(
            status="uncertain",
            final_label=None,
            final_diagnosis=None,
            diagnostic_confidence=(min(0.49, top.plausibility_score) if top else 0.0),
            morphology_hypothesis_id=(top.hypothesis_id if top else None),
            dysplasia_state=(top.dysplasia_state if top else "unassessed"),
            supporting_evidence_ids=tuple(sorted(set(supporting))),
            conflicting_evidence_ids=tuple(sorted(set(conflict_ids))),
            unresolved_questions=tuple(sorted(set(unresolved))),
            conflicts=tuple(conflicts),
            management_recommendation=None,
            knowledge_version=self.knowledge_base.version,
            non_clinical=True,
        )

    def _conflicts(self, top, ranked, view, round_index, agent_state=None):
        output = []
        state_conflicts = tuple(
            relation
            for relation in getattr(agent_state, "evidence_relations", ())
            if relation.relation_type in ("true_contradiction", "quality_disagreement")
        )
        if state_conflicts:
            for relation in state_conflicts:
                output.append(
                    ConflictObject(
                        conflict_id=relation.relation_id,
                        conflict_type=relation.relation_type,
                        competing_hypothesis_ids=tuple(
                            item.hypothesis_id for item in ranked[:2]
                        ),
                        conflicting_evidence_ids=tuple(relation.evidence_ids),
                        missing_discriminative_evidence=(relation.feature_id,),
                        recommended_actions=tuple(),
                        round_index=int(round_index),
                        max_rounds=self.max_conflict_rounds,
                    )
                )
        elif view.conflicts and getattr(agent_state, 'evidence_processing_version', 'legacy_feature_v1') != 'assessment_v1':
            evidence_ids = []
            for feature_name in view.conflicts:
                feature = view.features[feature_name]
                evidence_ids.extend(feature.present_evidence_ids)
                evidence_ids.extend(feature.absent_evidence_ids)
            output.append(
                ConflictObject(
                    conflict_id="CONFLICT_EVIDENCE_{0:03d}".format(int(round_index)),
                    conflict_type="evidence_disagreement",
                    competing_hypothesis_ids=tuple(item.hypothesis_id for item in ranked[:2]),
                    conflicting_evidence_ids=tuple(sorted(set(evidence_ids))),
                    missing_discriminative_evidence=tuple(view.conflicts),
                    recommended_actions=tuple(),
                    round_index=int(round_index),
                    max_rounds=self.max_conflict_rounds,
                )
            )
        if top is not None and top.dysplasia_applicability != "class_defining" and top.dysplasia_state == "supported":
            feature = view.features.get("high_grade_or_definite_dysplasia")
            output.append(
                ConflictObject(
                    conflict_id="CONFLICT_MORPH_DYS_{0:03d}".format(int(round_index)),
                    conflict_type="morphology_dysplasia_conflict",
                    competing_hypothesis_ids=(top.hypothesis_id,),
                    conflicting_evidence_ids=(tuple(feature.present_evidence_ids) if feature else tuple()),
                    missing_discriminative_evidence=tuple(top.missing_required_evidence),
                    recommended_actions=tuple(),
                    round_index=int(round_index),
                    max_rounds=self.max_conflict_rounds,
                )
            )
        return tuple(output)
