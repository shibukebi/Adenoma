"""Consume source-bound model assessments without rechecking their wording."""
import hashlib
from pathlib import Path
from adenoma_agent.agentflow.contracts.validation import L1ValidationError
from adenoma_agent.agentflow.contracts.independent import ASSESSMENT_VERSION
from ..stage1_hypothesis.dsmil import DSMIL_CLASS_LABELS, MORPHOLOGY_HYPOTHESES
from ..stage4_description.roi_retrieval_vlm.neutral import fingerprint,write
from ..stage4_description.roi_retrieval_vlm.independent import validate_description,validate_set
from ..stage4_description.roi_retrieval_vlm.fragment_classification import obj,json_call,validate_classification

RELATIONS=['support','conflict','not_observed']
PROMPT_NAME='independent_target_relations_v2.md'


def schema():
    text=dict(type='string',minLength=1)
    patch=dict(type='object',properties=dict(patch_id=text,relation=dict(enum=RELATIONS)),required=['patch_id','relation'],additionalProperties=True)
    target=dict(type='object',properties=dict(target_id=text,relation=dict(enum=RELATIONS),patch_results=dict(type='array',items=patch)),required=['target_id','relation','patch_results'],additionalProperties=True)
    return obj(dict(schema_version=dict(const=ASSESSMENT_VERSION),targets=dict(type='array',items=target)))


def task_spec(task,patch_set):
    requirements=dict(task.provenance.get('observation_requirements') or {})
    missing=list(dict.fromkeys(list(requirements.get('missing_conditions',()))+patch_set['missing_conditions']))
    if requirements.get('local_roi_assessability')=='not_assessable' and not missing:missing=['Target cannot be assessed with the supplied independent local views']
    from .planning_context import absence_significance
    significance = absence_significance(task.provenance, getattr(task, 'assessment_spec', None))
    return dict(case_id=task.case_id,task_id=task.task_id,targets=[dict(target_id=t,
        **({'absence_significance': significance} if significance is not None else {}),
        morphological_definition=task.provenance.get('stage2_morphological_definition') or task.provenance.get('stage2_feature_name') or t,
        required_anatomical_context=requirements.get('required_anatomical_context'),requires_intact_architecture=requirements.get('requires_intact_architecture'),
        missing_conditions=missing) for t in task.action.target_features],primary_magnification=patch_set['primary_magnification'],
        input_origin=patch_set['input_origin'],
        fusion_context={key: task.provenance[key] for key in ('absence_significance', 'evaluation_scope',
            'supports_if_present', 'opposes_if_present', 'visual_options', 'hypotheses_mapping') if key in task.provenance},
        assessment_spec=dict(getattr(task, 'assessment_spec', None) or {}))

def chief_payload(task,patch_set,patches):
    visible=[]
    for row in patches:
        image=row['image'];p=dict(patch_id=image['patch_id'],magnification=image['magnification'],image_sha256=image['image_sha256'],
            bbox=image['bbox'],availability=row['availability'],fragments=[])
        if row['availability']=='classified':
            p['description_id']=row['description']['description_id']
            if row['description']['provenance'].get('observation_context') is not None:
                p['supplied_metadata']=row['description']['provenance']['observation_context']
                p['metadata_is_visual_evidence']=False
            p['fragments']=[dict(f,description_id=p['description_id'],patch_id=p['patch_id']) for f in row['classification']['fragments']]
        if row.get('mcq_observation'):
            observation=row['mcq_observation']
            p['observation_id']=observation['observation_id']
            p['mcq_observation']={key:observation.get(key) for key in ('answer','selected_visual_text','candidate_visual_texts')}
            p['context_image']={key:observation['context'].get(key) for key in ('patch_id','image_sha256','magnification','bbox')}
            p['context_image']['registration']={key:observation['registration'].get(key) for key in ('context_level0_bbox','roi_box_context_pixels','padding_level0','centre_error_level0')}
        visible.append(p)
    visible_task = task_spec(task,patch_set)
    visible_task.pop('fusion_context', None)
    visible_task.pop('assessment_spec', None)
    return dict(schema_version=ASSESSMENT_VERSION,task=visible_task,patches=visible,
        source_relation=dict(overlaps=patch_set['overlaps'],policy='Shared/overlapping sources are correlated, not independent likelihoods'),
        boundary='Text evidence only; supplied site/task metadata is not visual evidence and cannot imply a polyp or target; no images, diagnosis interpretations, actions or MIL')


def check_citation(cite,source,categories=None):
    """Compatibility API: citations are opaque explanation metadata."""
    return cite


def validate_relation_fields(result,source):
    if result.get('patch_id')!=source['image']['patch_id']:raise L1ValidationError('Assessment patch binding mismatch')
    if result.get('relation') not in RELATIONS:raise ValueError('Invalid assessment relation')
    for key in ('citations','evaluability_basis'):
        if isinstance(result.get(key),list):
            for cite in result[key]:check_citation(cite,source)
    return result


def validate_mapping(value,spec,patches):
    if not isinstance(value,dict) or not isinstance(value.get('targets'),list):raise ValueError('targets must be an array')
    if value.get('case_id',spec['case_id'])!=spec['case_id']:raise L1ValidationError('Assessment case binding mismatch')
    sources={p['image']['patch_id']:p for p in patches}
    for target in value['targets']:
        if not isinstance(target,dict) or not isinstance(target.get('patch_results'),list):continue
        for row in target['patch_results']:
            if not isinstance(row,dict) or not row.get('patch_id'):continue
            if row['patch_id'] not in sources:raise L1ValidationError('Unknown assessment patch')
            if row.get('case_id',spec['case_id'])!=spec['case_id']:raise L1ValidationError('Patch result case binding mismatch')
            observation=sources[row['patch_id']].get('description',{}).get('description_id') or sources[row['patch_id']].get('mcq_observation',{}).get('observation_id')
            for key in ('observation_id','description_id'):
                if key in row and observation is not None and row[key]!=observation:raise L1ValidationError('Assessment observation binding mismatch')
    return value


def patch_consumption(result,source,verify_files=False):
    validate_relation_fields(result,source)
    observation=source.get('mcq_observation')
    if source.get('mcq_source') and not observation:
        result=dict(result,selected_option_id=None,candidate_option_ids=[])
    if observation:
        result=dict(result,selected_option_id=observation.get('selected_option_id'),
            candidate_option_ids=observation.get('candidate_option_ids',[]),
            mcq_answer=observation['answer'],observation_id=observation['observation_id'],
            context_image={k:observation['context'].get(k) for k in ('patch_id','slide_id','image_sha256','magnification','bbox')})
    if observation:
        result['context_image']['registration']={key:observation['registration'].get(key) for key in ('context_level0_bbox','roi_box_context_pixels','padding_level0','centre_error_level0')}
    if verify_files:
        images=observation['images'] if observation else [source['image']]
        for image in images:
            if hashlib.sha256(Path(image['image_path']).read_bytes()).hexdigest()!=image['image_sha256']:raise L1ValidationError('Patch image bytes changed')
    return dict(result,eligible=True,evidence_use=result['relation'],scope=result.get('scope','local_patch'),
        reason=result.get('reason'),citations=result.get('citations',[]),evaluability_basis=result.get('evaluability_basis',[]),
        matched_aspects=result.get('matched_aspects',[]),opposed_aspects=result.get('opposed_aspects',[]),
        missing_conditions=result.get('missing_conditions',[]),warnings=result.get('warnings',[]),
        source_availability=source['availability'],complete_target_confirmation=False)


def consumption(value,spec,patches,verify_files=False):
    validate_mapping(value,spec,patches)
    sources={p['image']['patch_id']:p for p in patches};latest={}
    allowed={t['target_id'] for t in spec['targets']}|set(DSMIL_CLASS_LABELS)|set(MORPHOLOGY_HYPOTHESES)
    for target in value['targets']:
        if not isinstance(target,dict) or not isinstance(target.get('target_id'),str) or target['target_id'] not in allowed or not isinstance(target.get('patch_results'),list):continue
        rows={}
        for row in target['patch_results']:
            if not isinstance(row,dict) or row.get('patch_id') not in sources or row.get('relation') not in RELATIONS:continue
            rows[row['patch_id']]=patch_consumption(row,sources[row['patch_id']],verify_files)
        records=list(rows.values())
        if not records:continue
        latest[target['target_id']]=dict(target,relation=target.get('relation') if target.get('relation') in RELATIONS else records[0]['relation'],eligible=True,reason=target.get('reason'),reasons=[],patch_results=records,
            supporting_patch_ids=[r['patch_id'] for r in records if r['relation']=='support'],
            opposing_patch_ids=[r['patch_id'] for r in records if r['relation']=='conflict'],
            cross_patch_disagreement=any(r['relation']=='support' for r in records) and any(r['relation']=='conflict' for r in records),
            matched_aspects=target.get('matched_aspects',[]),opposed_aspects=target.get('opposed_aspects',[]),
            missing_conditions=list(dict.fromkeys(next((t.get('missing_conditions',[]) for t in spec['targets'] if t['target_id']==target['target_id']),[])+target.get('missing_conditions',[]))),warnings=target.get('warnings',[]),
            explanation=target.get('explanation',''),limitations=target.get('limitations',[]),complete_target_confirmation=False)
    return list(latest.values())


def bind(value,spec,patch_set,patches,provenance):
    validate_set(patch_set,verify_files=False)
    if spec['case_id']!=patch_set['case_id']:raise L1ValidationError('Assessment case binding mismatch')
    images={r['patch_id']:r for r in patch_set['images']}
    for patch in patches:
        image=patch['image']
        if image['patch_id'] not in images or image!=images[image['patch_id']]:raise L1ValidationError('Assessment image binding mismatch')
        if patch.get('description'):
            validate_description(patch['description'],image)
            if patch.get('classification'):validate_classification(patch['classification'],patch['description'])
    decisions=consumption(value,spec,patches)
    bound=dict(schema_version=ASSESSMENT_VERSION,validation_policy='trusted_assessment_v2',consumption_policy='source_bound_relations_v2',
        execution_status='completed',case_id=spec['case_id'],task=spec,patch_set=patch_set,patches=patches,assessment=value,
        consumption=decisions,provenance=provenance,confidence=None,numeric_scoring_eligible=False,
        validation_warnings=[dict(code='invalid_assessment_fields',target_id=t.get('target_id'),record=r) for t in value['targets'] if isinstance(t,dict) for r in (t.get('patch_results') if isinstance(t.get('patch_results'),list) else []) if not isinstance(r,dict) or r.get('relation') not in RELATIONS or not r.get('patch_id')],
        fusion_eligible=any(t['eligible'] for t in decisions),source_chain_ids=sorted({p['description']['description_id'] if p.get('description') else p['mcq_observation']['observation_id'] for p in patches if p.get('description') or p.get('mcq_observation')}))
    bound['assessment_id']='IPTA_'+fingerprint(bound);return bound


def validate_bound(bound):
    if bound['case_id']!=bound['task']['case_id']:raise L1ValidationError('Bound assessment case mismatch')
    bind(bound['assessment'],bound['task'],bound['patch_set'],bound['patches'],bound.get('provenance',{}))
    return bound


class IndependentTargetAssessor:
    def __init__(self,backend,max_new_tokens=8000,validation_mode='strict'):
        self.backend=backend;self.max_new_tokens=int(max_new_tokens);self.validation_mode=validation_mode
    def assess(self,task,patch_set,patches,directory):
        payload=chief_payload(task,patch_set,patches);spec=task_spec(task,patch_set)
        value,provenance=json_call(self.backend,payload,PROMPT_NAME,schema(),directory,self.max_new_tokens,
            validate=lambda v:validate_mapping(v,spec,patches),validation_mode=self.validation_mode)
        result=bind(value,spec,patch_set,patches,provenance)
        write(Path(directory)/'assessment.json',result);return result


def fusion_inputs(bound):
    validate_bound(bound)
    decisions=consumption(bound['assessment'],bound['task'],bound['patches'],verify_files=True)
    from .fusion_context import prepare_target_for_final_fusion
    definitions = {t['target_id']: t for t in bound['task']['targets']}
    context = bound['task'].get('fusion_context', {})
    spec = bound['task'].get('assessment_spec', {})
    decisions = [prepare_target_for_final_fusion(t, dict(context, **definitions.get(t['target_id'], {})), spec)
                 for t in decisions]
    if not decisions:return [],[]
    return [dict(assessment_id=bound['assessment_id'],source_chain_ids=bound['source_chain_ids'],scope='local_selected_views',
        source_patch_ids=[p['image']['patch_id'] for p in bound['patches']],image_sha256=[p['image']['image_sha256'] for p in bound['patches']],
        targets=decisions,numeric_confidence=None,interpretation='Source-bound upstream model assessments; wording not revalidated')],[]
