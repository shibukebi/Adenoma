"""Supplement the first3 failed VLM observations without changing sealed results."""
import argparse
from dataclasses import replace
import json
import os
from pathlib import Path
import shutil
import sys
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    source, out = args.source.resolve(), args.output.resolve()
    execution = source / 'execution'
    sys.path[:0] = [str(execution / 'scripts'), str(execution / 'src')]
    os.environ.update(AGENTFLOW_FAST_RUN=str(source), AGENTFLOW_PATHREASONER_URL='http://127.0.0.1:18211')
    os.chdir(execution)
    import run_agentflow_fixed_test as controller
    from adenoma_agent.agentflow.runtime.factory import build_runtime, read_runtime_config
    from adenoma_agent.agentflow.contracts.domain import ROICandidate, ReviewerAction
    from adenoma_agent.agentflow.contracts.state import AgentState, TerminationState
    from adenoma_agent.agentflow.contracts.stages import ObservationTask, DescriptionBatch, DescriptionResult
    from adenoma_agent.agentflow.contracts.independent import MODE, IndependentPatchDescriptions
    from adenoma_agent.agentflow.storage.ledger import EvidenceLedger
    from adenoma_agent.agentflow.stages.stage4_description.roi_retrieval_vlm.independent import describe_task
    from adenoma_agent.agentflow.stages.stage5_evidence.normalization_indexed import IndexedEvidenceNormalizer
    from PIL import Image

    if out.exists() and not args.resume:
        raise ValueError('Output exists; preserve this attempt and do not silently repeat model calls')
    out.mkdir(exist_ok=args.resume)
    write, read = controller.write, controller.read
    ids = (source / 'selected_test.csv').read_text().splitlines()[:3]
    authorization = read(source / 'batch_authorization.json')
    if not (out / 'cost_ledger.json').exists():
        shutil.copyfile(source / 'cost_ledger.json', out / 'cost_ledger.json')
    budget = controller.TextBudget(out / 'cost_ledger.json', authorization)
    initial_cost = read(out / 'boundary.json')['inherited_cost'] if (out / 'boundary.json').exists() else budget.accounted
    boundary = dict(source=str(source), case_ids=ids,
          authorization='用户要求补齐前三例VLM加载失败的观察，重新调用VLM',
          original_predictions_untouched=True, original_image_sets_and_B_context=True,
          no_new_planning_or_retrieval=True, no_truth_read=True,
          downstream='isolated Stage5 replay from saved MIL and regenerated descriptions; not replacement of the10-case evaluation',
          retries='one supplement pass; no automatic until-success reruns',
          inherited_cost=initial_cost, integrity_validation=False)
    if not (out / 'boundary.json').exists():
        write(out / 'boundary.json', boundary)
    elif read(out / 'boundary.json') != boundary:
        raise ValueError('Resume boundary differs')
    summaries = []
    try:
        with controller.budget_guard(budget):
            for case in ids:
                started = time.time()
                original = source / 'cases' / case / 'attempt_0001'
                destination = out / 'cases' / case
                if (destination / 'summary.json').exists():
                    summaries.append(read(destination / 'summary.json'))
                    continue
                destination.mkdir(parents=True, exist_ok=args.resume)
                write(out / 'status.json', dict(phase='running', case_id=case, completed_cases=len(summaries)))
                availability = read(source / 'mucosa_preparation/availability' / (case + '.json'))
                config = read_runtime_config(source / 'runtime.frozen.yaml')
                runtime, cropper = build_runtime(config, case_id=case, wsi_path=availability['wsi_path'])
                runtime.stage4.output_dir = destination
                runtime.stage5.output_dir = destination
                previous = runtime.stage5.engine.normalizer
                runtime.stage5.engine.normalizer = IndexedEvidenceNormalizer(previous.overlap_correlation_iou, previous.minimum_correlated_independence)
                try:
                    with (original / 'state/snapshots.jsonl').open() as stream:
                        state = AgentState.from_dict(json.loads(next(stream))['state'])
                    ledger = EvidenceLedger(case, destination / 'evidence/ledger.jsonl')
                    state = replace(state, active_evidence_ids=(), ledger_snapshot_id=ledger.snapshot().snapshot_id,
                                    evidence_history=(), evidence_effects=(), assessment_results=(), review_history=(),
                                    chief_target_assessments=(), termination_state=TerminationState())
                    plans = [json.loads(line) for line in (original / 'planning/plan_decisions.jsonl').open()]
                    actions = {row['action_id']: ReviewerAction(**row) for plan in plans for row in plan['selected_actions']}
                    traces = {row['action_id']: row for plan in plans for row in plan['priority_trace'].get('selected_action_traces', [])}
                    candidates = {row['roi_id']: ROICandidate(**row) for row in map(json.loads, (original / 'roi/roi_candidates.jsonl').open())}
                    groups = read(destination / 'progress.json') if (destination / 'progress.json').exists() else []
                    if (destination / 'state.json').exists():
                        state = AgentState.from_dict(read(destination / 'state.json'))
                    for file in sorted((original / 'independent_observations').glob('*/*/patch_set.json')):
                        patch_set = read(file)
                        aid = file.parent.parent.name
                        if any(group['task_id'] == aid for group in groups):
                            continue
                        images = []
                        for row in patch_set['images']:
                            with Image.open(row['image_path']) as image:
                                dimensions = image.size
                            roi = candidates[row['patch_id']]
                            images.append(replace(roi, image_path=row['image_path'], image_sha256=row['image_sha256'], pixel_dimensions=dimensions))
                        action = replace(actions[aid], roi_id=images[0].roi_id, scale=images[0].scale)
                        trace = dict(traces[aid], observation_mode=MODE,
                                     retrieval_patch_count=patch_set['requested_count'], group_overlaps=patch_set['overlaps'])
                        task = ObservationTask(aid, case, 0, 'llm_plan', 'VLM_RECOVERY_' + aid,
                                 ledger.snapshot().snapshot_id, action, images[0], selected_patches=tuple(images),
                                 provenance=trace, assessment_spec=trace.get('assessment_spec'))
                        print(json.dumps(dict(event='observing', case_id=case, task_id=aid, images=len(images))), flush=True)
                        saved = list((destination / 'independent_observations' / aid).glob('*/descriptions.json'))
                        if saved:
                            if len(saved) != 1:
                                raise ValueError('Ambiguous prior supplemental descriptions')
                            bundle = read(saved[0])
                            if bundle['patch_set'] != patch_set:
                                raise ValueError('Saved supplemental inputs differ')
                            result = DescriptionResult(task, neutral_description=IndependentPatchDescriptions(bundle),
                                     artifacts=dict(artifact_dir=str(saved[0].parent), model_calls=bundle['counts']['image_observation_calls'],
                                                    **bundle['counts'], resumed_supplement_bundle=True))
                        else:
                            result = describe_task(runtime.stage4, task, patch_set=patch_set)
                        update = runtime.stage5.run(DescriptionBatch((result,)), state=state, ledger=ledger)
                        state = update.state
                        bundle = result.neutral_description.to_dict() if hasattr(result.neutral_description, 'to_dict') else result.neutral_description
                        row = dict(task_id=aid, source_patch_set=str(file), artifacts=result.artifacts,
                                   failure=result.failure, coverage=bundle.get('description_coverage') if bundle else None)
                        groups.append(row)
                        write(destination / 'progress.json', groups)
                        write(destination / 'state.json', state.to_dict())
                        print(json.dumps(dict(event='task_completed', case_id=case, **row), default=str), flush=True)
                    prior = read(original / 'result.json')['dsmil_hypothesis_seed']['dsmil_prediction']
                    final = runtime.stage5_diagnosis.diagnose(case_id=case, plan=None, state=state,
                                  snapshot=ledger.snapshot(), output_dir=destination, mil_probabilities=prior)
                    write(destination / 'final_research_result.json', dict(fusion=final, validated_decision=dict(status='unavailable')))
                    summary = runtime._neutral_summary(state, final)
                    summary.update(case_id=case, groups=groups, final=final, elapsed_seconds=time.time()-started)
                    write(destination / 'summary.json', summary)
                    summaries.append(summary)
                    write(out / 'summary.json', dict(cases=summaries, additional_text_cost=budget.accounted-initial_cost))
                finally:
                    cropper.close()
        write(out / 'status.json', dict(phase='completed_supplement', completed_cases=3, original_seals_unchanged=True))
    except BaseException as exc:
        write(out / 'status.json', dict(phase='stopped_with_preserved_artifacts', error=str(exc), completed_cases=len(summaries)))
        raise


if __name__ == '__main__':
    main()
