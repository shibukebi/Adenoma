from adenoma_agent.agentflow.contracts.validation import L1ValidationError
"""Independent Chief text-evidence assessment; no MIL, image or numeric weights."""
import json
from pathlib import Path
from adenoma_agent.agentflow.contracts.neutral import ASSESSMENT_VERSION,POLICY,ChiefTargetAssessment
from ..stage4_description.roi_retrieval_vlm.neutral import fingerprint,write,validate_description
from ..stage4_description.roi_retrieval_vlm.narrative import strict_json,PROMPT_DIR
from .generation import save_request,save_completion

STATUSES=['supported','explicitly_not_observed','insufficient_description','conflicting']


def obj(properties):
    return dict(type='object',properties=properties,required=list(properties),additionalProperties=False)


def array(item):return dict(type='array',items=item)


def assessment_schema():
    text=dict(type='string',minLength=1)
    statuses=['supported','explicitly_not_observed','insufficient_description','conflicting']
    patch=dict(type='object',properties=dict(label=text,status=dict(enum=statuses)),required=['label','status'],additionalProperties=True)
    target=dict(type='object',properties=dict(target_id=text,status=dict(enum=statuses),patch_results=dict(type='array',items=patch)),required=['target_id','status'],additionalProperties=True)
    return dict(type='object',properties=dict(schema_version=dict(const=ASSESSMENT_VERSION),targets=dict(type='array',items=target)),required=['targets'],additionalProperties=True)


def target_spec(task):
    return dict(case_id=task.case_id,task_id=task.task_id,targets=[dict(target_id=t,
        morphological_definition=task.provenance.get('stage2_morphological_definition') or task.provenance.get('stage2_feature_name') or t,
        necessary_conditions=task.provenance.get('observation_requirements',{})) for t in task.action.target_features],
        context_requirements=list(task.provenance.get('context_requirements',())))


def build_payload(task,group,description):
    validate_description(description,group)
    return dict(schema_version=ASSESSMENT_VERSION,task=target_spec(task),group=group,description=description,
        interpretation_boundary='Text evidence only; image correctness unavailable; sources are correlated')


def validate_citation(cite,group,description):
    """Compatibility API: optional citations are not an admission gate."""
    return cite


def validate_output(value,payload):
    from adenoma_agent.agentflow.contracts.validation import L1ValidationError
    if not isinstance(value,dict) or not isinstance(value.get('targets'),list):raise ValueError('targets must be an array')
    group=payload['group'];description=payload['description'];labels={r['label'] for r in group['images']}
    if value.get('case_id',payload['task']['case_id'])!=payload['task']['case_id']:raise L1ValidationError('Target case mismatch')
    for row in value['targets']:
        expected={t['target_id'] for t in payload['task']['targets']}
        if row.get('target_id') not in expected or row.get('status') not in ('supported','explicitly_not_observed','insufficient_description','conflicting','support','conflict','not_observed'):raise ValueError('Valid target and stance required')
        if row.get('case_id',payload['task']['case_id'])!=payload['task']['case_id']:raise L1ValidationError('Target case binding mismatch')
        for patch in row.get('patch_results',[]):
            if patch.get('label') not in labels:raise L1ValidationError('Unknown per-image result')
            expected_patch=next(r['patch_id'] for r in group['images'] if r['label']==patch['label'])
            if patch.get('patch_id',expected_patch)!=expected_patch:raise L1ValidationError('Per-image patch binding mismatch')
    return value


def bind_assessment(value,payload,provenance):
    validate_output(value,payload)
    bound=dict(schema_version=ASSESSMENT_VERSION,validation_policy='trusted_assessment_v2',case_id=payload['task']['case_id'],task=payload['task'],
        group=payload['group'],description=payload['description'],assessment=value,warnings=value.get('warnings',[]),requires_review=False,
        provenance=provenance,source_chain_id=payload['description']['description_id'],numeric_scoring_eligible=False,confidence=None,
        fusion_eligible=bool(value['targets']))
    bound['assessment_id']='CTA_'+fingerprint(bound)
    return ChiefTargetAssessment(bound)


def validate_bound(bound):
    from adenoma_agent.agentflow.contracts.validation import L1ValidationError
    if bound['case_id']!=bound['task']['case_id'] or bound['case_id']!=bound['group']['case_id']:raise L1ValidationError('Target case binding mismatch')
    if bound['source_chain_id']!=bound['description']['description_id']:raise L1ValidationError('Target observation binding mismatch')
    validate_output(bound['assessment'],dict(task=bound['task'],group=bound['group'],description=bound['description']))
    return bound


class ChiefTargetAssessor:
    def __init__(self,backend,max_new_tokens=8000,max_attempts=2):
        self.backend=backend;self.max_new_tokens=int(max_new_tokens);self.max_attempts=1

    def assess(self,task,group,description,directory):
        directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
        payload=build_payload(task,group,description)
        # Image paths and retrieval ranking are provenance, not assessment evidence.
        visible=json.loads(json.dumps(payload));visible['group'].pop('retrieval',None)
        # Raw output is an audit asset, never semantic model input: it can
        # contain reasoning and filtered diagnostic/action sentences.
        visible['description'].pop('raw_text',None)
        for row in visible['group']['images']+visible['description']['images']:row.pop('image_path',None)
        prompt=(PROMPT_DIR/'chief_target_assessment_v1.md').read_text()
        messages=[dict(role='system',content=prompt+'\nJSON SCHEMA:\n'+json.dumps(assessment_schema())),dict(role='user',content=json.dumps(visible,ensure_ascii=False))]
        write(directory/'input.json',visible);errors=[]
        for attempt in range(1,self.max_attempts+1):
            path=directory/('attempt_%02d'%attempt);path.mkdir(exist_ok=False)
            save_request(path,messages,dict(max_new_tokens=self.max_new_tokens,prompt_sha256=fingerprint(prompt)))
            try:
                if self.backend is None:raise RuntimeError('Chief target backend unavailable')
                completion=self.backend.generate(messages,'target_'+task.task_id,path,dict(max_new_tokens=self.max_new_tokens))
                save_completion(path,completion);raw=completion.answer();(path/'model_output.txt').write_text(raw)
                value=strict_json(raw);write(path/'parsed.json',value)
                bound=bind_assessment(value,payload,dict(prompt_sha256=fingerprint(prompt),backend_model=getattr(self.backend,'model','unavailable')))
                write(directory/'assessment.json',bound.to_dict());write(path/'validation.json',dict(status='structure_and_source_passed'))
                return bound
            except OSError:raise
            except L1ValidationError:raise
            except Exception as exc:
                errors.append(dict(attempt=attempt,error=str(exc)));write(path/'validation.json',errors[-1])

        write(directory/'failure.json',dict(stage='chief_target_assessment',errors=errors))
        raise ValueError('Chief target assessment failed: '+str(errors))


def fusion_inputs(state):
    """Typed research inputs; never convert a text assessment to EvidenceEffect."""
    eligible=[];limitations=[];seen=set()
    for bound in getattr(state,'chief_target_assessments',()):
        from adenoma_agent.agentflow.contracts.independent import ASSESSMENT_VERSION as INDEPENDENT_VERSION
        if bound.get('schema_version')==INDEPENDENT_VERSION:
            from adenoma_agent.agentflow.contracts.validation import L1ValidationError
            if bound['case_id']!=state.case_id:raise L1ValidationError('Independent assessment belongs to another case')
            if bound['assessment_id'] in seen:continue
            from .independent_assessment import fusion_inputs as independent_inputs
            good,bad=independent_inputs(bound);eligible.extend(good);limitations.extend(bad);seen.add(bound['assessment_id'])
            continue
        if bound.get('schema_version','').startswith('independent_'):
            raise ValueError('Historical independent Chief contract requires explicit versioned replay; no automatic relation migration')
        validate_bound(bound)
        if bound['case_id']!=state.case_id:raise ValueError('Fusion target assessment case mismatch')
        if bound['assessment_id'] in seen:continue
        seen.add(bound['assessment_id'])
        summary=dict(assessment_id=bound['assessment_id'],source_chain_id=bound['source_chain_id'],group_id=bound['group']['group_id'],
            source_label_to_patch={r['label']:r['patch_id'] for r in bound['group']['images']},
            source_patch_ids=[r['patch_id'] for r in bound['group']['images']],image_sha256=[r['image_sha256'] for r in bound['group']['images']],
            scope='local_selected_views',targets=bound['assessment']['targets'],warnings=bound['warnings'],requires_review=bound['requires_review'],
            numeric_confidence=None,interpretation='Chief assessment of text evidence; image correctness unavailable')
        eligible.append(summary)
    seen_rows=set();unique=[]
    for summary in reversed(eligible):
        targets=[]
        for target in reversed(summary['targets']):
            rows=[];original=target.get('patch_results',[])
            for row in reversed(original):
                source=row.get('patch_id') or summary.get('source_label_to_patch',{}).get(row.get('label')) or (tuple(summary.get('source_patch_ids',[])),row.get('label'))
                key=(source,target['target_id'])
                if key in seen_rows:continue
                seen_rows.add(key);rows.append(row)
            if original and not rows:continue
            if not original:
                key=(tuple(summary.get('source_patch_ids',[])),target['target_id'])
                if key in seen_rows:continue
                seen_rows.add(key)
            targets.append(dict(target,patch_results=list(reversed(rows))))
        if targets:unique.append(dict(summary,targets=list(reversed(targets))))
    return list(reversed(unique)),limitations
