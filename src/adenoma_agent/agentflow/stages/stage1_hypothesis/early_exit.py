"""Code-only research output at the validated Stage 1 boundary."""
import math
from decimal import Decimal
from pathlib import Path
from dataclasses import replace

from .dsmil import DSMIL_CLASS_LABELS, CLASS_TO_HYPOTHESIS
from ...contracts.domain import ChiefDecision
from ...contracts.state import TerminationState
from ...contracts.stages import AgentFlowV2Result

NOTICE = 'DSMIL 直接输出，达到提前结束门槛，未执行鉴别诊断。'
SOURCE = 'stage1_mil_early_exit'


def validate_config(config):
    result = dict(enabled=False, probability_space='raw_11class',
                  metric='top1_minus_top2', operator='>', threshold=0.80)
    if config is not None:
        if not isinstance(config, dict) or set(config) - set(result):
            raise ValueError('Invalid stage1_early_exit configuration')
        result.update(config)
    if (type(result['enabled']) is not bool
            or result['probability_space'] != 'raw_11class'
            or result['metric'] != 'top1_minus_top2' or result['operator'] != '>'
            or isinstance(result['threshold'], bool)
            or not isinstance(result['threshold'], (float, int))
            or not math.isfinite(result['threshold']) or not 0 <= result['threshold'] <= 1):
        raise ValueError('Invalid stage1_early_exit rule')
    return result


def evaluate(config, payload, adapter, workflow_mode):
    if not config['enabled'] or workflow_mode != 'direct_11class' or payload['status'] != 'available':
        return None
    # Revalidate even injected results; never infer model identity from probability values.
    from .service import HypothesisGenerationStage
    HypothesisGenerationStage()._validate_dsmil_result(payload, payload['case_id'])
    model = getattr(adapter, 'config', {})
    checkpoint = payload['checkpoint']
    expected_version = model.get('model_version')
    if not expected_version or checkpoint.get('model_version') != expected_version:
        raise ValueError('Early exit DSMIL model version mismatch')
    if any(row.get('model_version') != expected_version or row.get('source_model') != model.get('source_model')
           for row in payload['top3_morphology_hypotheses']):
        raise ValueError('Early exit DSMIL seed model identity mismatch')
    expected_path = model.get('checkpoint_path')
    if not expected_path or Path(str(checkpoint.get('id', ''))).resolve() != Path(expected_path).resolve():
        raise ValueError('Early exit DSMIL checkpoint identity mismatch')
    probabilities = payload['dsmil_prediction']
    if set(probabilities) != set(DSMIL_CLASS_LABELS) or any(
            not math.isfinite(float(p)) or not 0 <= float(p) <= 1 for p in probabilities.values()):
        raise ValueError('Invalid raw eleven-class probabilities')
    rows = sorted(probabilities.items(), key=lambda row: (-row[1], row[0]))
    # Decimal comparison preserves the requested strict boundary for serialized probabilities.
    margin = Decimal(str(rows[0][1])) - Decimal(str(rows[1][1]))
    if margin <= Decimal(str(config['threshold'])):
        return None
    return dict(source=SOURCE, status='available', final_label=rows[0][0],
                hypothesis_id=CLASS_TO_HYPOTHESIS[rows[0][0]],
                dataset_prediction=dict(label=rows[0][0], probabilities=dict(probabilities)),
                raw_11class_probabilities=dict(probabilities),
                probabilities={CLASS_TO_HYPOTHESIS[k]: v for k, v in probabilities.items()}, top1=dict(label=rows[0][0], probability=rows[0][1]),
                top2=dict(label=rows[1][0], probability=rows[1][1]), margin=float(margin),
                rule=dict(config), checkpoint=dict(checkpoint), provenance=dict(payload['provenance']),
                calibration_status=payload['calibration_status'], notice=NOTICE,
                stage_execution={**{'stage'+str(i): 'not_run' for i in range(2, 6)}, 'chief': 'not_run'},
                non_clinical=True)


def finish(runtime, prediction, state, state_store, trace_store, ledger, payload,
           roi_candidates, output, ledger_path, stage4_contract, stage4_fingerprint):
    already_completed = state.termination_state.reason == 'stage1_margin_exceeded'
    previous = state
    if not already_completed:
        state = replace(state, state_id=state.state_id+'_EARLY_EXIT',
                        state_version=state.state_version+1, previous_state_id=state.state_id,
                        termination_state=TerminationState(decision='single_pass_completed',
                            reason='stage1_margin_exceeded', criteria=prediction))
        state_store.append(state)
        trace = runtime._state_trace_event(case_id=state.case_id,
            event_id='EVENT_STAGE1_EARLY_EXIT_'+str(state.state_version), round_id=state.round_id, actor='Runtime',
            input_state=previous, output_state=state, action=SOURCE)
        trace.update(prediction)
        trace_store.append(trace)
    gate = dict(status='not_validated', reason='differential_diagnosis_not_run', final_label=None)
    decision = ChiefDecision(status='research_prediction', final_label=prediction['final_label'],
        final_diagnosis=prediction['final_label'], diagnostic_confidence=None,
        morphology_hypothesis_id=prediction['hypothesis_id'], dysplasia_state='not_assessed',
        supporting_evidence_ids=(), conflicting_evidence_ids=(), unresolved_questions=(),
        conflicts=(), management_recommendation=None, knowledge_version=runtime.planner.knowledge_base.version,
        output_policy=SOURCE, final_label_status='research_prediction', research_prediction=prediction,
        validated_decision=gate, morphology_result=dict(research_prediction=prediction, validated_decision=gate),
        dysplasia_decision=dict(status='not_run'), chief_explanation=dict(status='not_run'),
        overall_case_status='research_prediction', limitations=(NOTICE,))
    snapshot = ledger.snapshot()
    result = AgentFlowV2Result(state.case_id, snapshot.snapshot_id, (), decision, payload,
        tuple(roi_candidates), str(ledger_path) if ledger_path else None, state.state_id,
        str(state_store.jsonl_path) if state_store.jsonl_path else None,
        str(trace_store.jsonl_path) if trace_store.jsonl_path else None,
        neutral_workflow=dict(prediction['stage_execution']))
    if output:
        runtime._write_json(output/'chief/final_decision.json', decision.to_dict())
        if not already_completed:
            runtime._write_json(output/'chief/decision_trace.json', trace)
        runtime._write_json(output/'run_manifest.json', dict(schema_version='agentflow_run_v2',
            case_id=state.case_id, workflow_mode=runtime.workflow_mode,
            stage4_observation_contract=stage4_contract, stage4_policy_fingerprint=stage4_fingerprint,
            stage5_policy_hash=runtime.stage5_policy_fingerprint,
            stage5_policy_sha256=runtime.stage5_policy_fingerprint,
            research_prediction=prediction, output_policy=runtime.output_policy if runtime.stage5_mode == 'direct' else 'legacy_validated_v1',
            source=SOURCE, stage5_mode=runtime.stage5_mode, validation_mode=runtime.validation_mode,
            decision_policy_version=state.decision_policy_version, final_label=decision.final_label,
            final_label_status='research_prediction', final_status=decision.status,
            workflow_execution_status='completed', termination_reason='stage1_margin_exceeded',
            final_state_id=state.state_id, final_snapshot_id=snapshot.snapshot_id,
            stage_execution=prediction['stage_execution'], plan_count=0, evidence_count=0,
            explanation_status='not_run', validated_decision_status='not_validated', non_clinical=True))
    return result
