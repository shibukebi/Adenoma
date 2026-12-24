from adenoma_agent.agentflow.contracts.independent import MODE as INDEPENDENT_MODE, primary_magnification
"""Compile action identities only; the Stage 3 service owns focal retrieval."""
from adenoma_agent.agentflow.contracts.domain import PlanDecision, ReviewerAction
from .assessment_planner import ClueAssessmentPlanner
from adenoma_agent.agentflow.contracts.magnification import single_primary_magnification


class CompiledTaskSelector:
    def select(self, result, **ctx):
        state, snapshot = ctx['agent_state'], ctx['snapshot']
        specs = {s.clue_id: s for s in ClueAssessmentPlanner(validation_mode=getattr(self,'validation_mode','strict')).plan(result.parsed_plan)}
        actions, ids, failures = [], [], []
        for clue in result.parsed_plan.get('morphology_clues', ()):
            if len(actions) >= max(0, ctx['max_actions'] - ctx['round_index']):
                break
            cid = clue['clue_id']
            ratio = specs[cid].assessment_type == 'COMPOSITIONAL_RATIO'
            scales = (5.,) if ratio else (primary_magnification(clue['observation_requirements']),)
            # Placeholder binding is never a retrieval winner. No quality ranking.
            eligible = sorted((r for r in ctx['roi_candidates'] if r.scale in scales
                and (not r.allowed_reviewers or 'MorphologyReviewer' in r.allowed_reviewers)), key=lambda r:r.roi_id)
            if not eligible:
                failures.append(dict(clue_id=cid, reason='no_authorized_scale_candidate')); continue
            roi = eligible[0]
            aid = 'A_' + result.invocation_id + '_' + cid
            actions.append(ReviewerAction(aid, 'Q_' + cid, 'MorphologyReviewer', 'free_morphology_observation',
                roi.roi_id, roi.scale, ('clue:' + cid,), 'Observe requested morphology', 0., {}))
            ids.append(cid)
        return PlanDecision('PLAN_' + result.invocation_id, snapshot.snapshot_id,
            'invoke_reviewer' if actions else 'stop', (), None, actions[0] if actions else None,
            not bool(actions), None if actions else 'no_useful_action', input_state_id=state.state_id,
            selected_actions=tuple(actions), priority_trace={'stage2_clue_ids': ids, 'retrieval_failures': failures},
            termination_status='continue' if actions else 'unresolved_stop')
