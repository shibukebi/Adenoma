#!/usr/bin/env python3
"""A/B/C source/rendering/isolation audit and readable raw-text comparison; no image accuracy verdict."""
import argparse
from collections import Counter
import hashlib
import html
import json
import os
from pathlib import Path



def render_classified_text(patch):
    """Display saved source fragments using the same eligibility predicate as Chief."""
    esc=html.escape
    if patch is None:
        return '<div class="unavailable">没有保存的分类记录；不以原文代替清洗文本。</div>'
    status=patch['availability']
    if status!='classified':
        message=('正式描述存在，但LLM分类/覆盖校验未通过；没有可消费清洗文本。' if status=='classification_failed'
                 else '未进行LLM分类：观察或思考/正式回答边界失败；原文仅供审计。')
        return '<div class="unavailable" data-clean-status="'+esc(status)+'">'+message+'<pre>'+esc(patch.get('error',''))+'</pre></div>'
    classification=patch['classification']
    allowed=[];isolated=[]
    for fragment in classification['fragments']:
        eligible=fragment['category'] in ('morphology_observation','quality_or_limitation') and fragment.get('consumption_eligible',True)
        (allowed if eligible else isolated).append(fragment)
    def fragments_html(rows,kind):
        labels={'morphology_observation':'形态观察','quality_or_limitation':'质量 / 局限',
                'diagnostic_interpretation':'诊断解释','recommendation':'行动建议','supplied_background':'背景复述',
                'unverifiable_or_ambiguous':'不可核实 / 歧义','unclassified':'未分类'}
        return ''.join('<div class="fragment" data-consumption="'+kind+'" data-fragment-id="'+esc(f['fragment_id'])+'">'
            '<div class="fragment-label">'+esc(labels.get(f['category'],f['category']))+' · '+esc(f.get('evidence_origin','legacy'))+
            ' · ['+str(f['start'])+', '+str(f['end'])+')</div><pre>'+esc(f['quote'])+'</pre></div>' for f in rows)
    visible=fragments_html(allowed,'allowed') if allowed else '<p>没有符合当前消费策略的形态/质量片段。</p>'
    visible='<div class="clean" data-clean-status="classified"><p>保留 '+str(len(allowed))+' 段；隔离 '+str(len(isolated))+' 段。按原文逐片段展示，未改写或纠正观察。</p>'+visible+'</div>'
    if isolated:visible+='<details class="quarantined"><summary>被隔离的诊断、建议、背景或歧义片段（'+str(len(isolated))+'）</summary>'+fragments_html(isolated,'isolated')+'</details>'
    visible+='<details><summary>全部分类 / 精确引用位置 / 理由</summary><pre>'+esc(json.dumps(classification['fragments'],ensure_ascii=False,indent=2))+'</pre></details>'
    return visible


def render_comparison(root,output,raws,request):
    esc=html.escape;sections=[];patches={};descriptions={};chiefs={}
    for variant in ('A','B','C'):
        state=json.loads((root/variant/'state.json').read_text())
        chiefs[variant]=state['chief_target_assessments'] or json.loads((root/'progress.json').read_text())[variant]['tasks']
        for saved in (root/variant).glob('stage5/independent_assessments/*/*/patches.json'):
            for patch in json.loads(saved.read_text()):patches[(variant,patch['image']['patch_id'])]=patch
        bundle=json.loads((root/variant/'descriptions.json').read_text())
        for sample in bundle['samples']:descriptions[(variant,sample['image']['image_sha256'])]=sample
        for assessment in state['chief_target_assessments']:
            for patch in assessment['patches']:
                patches[(variant,patch['image']['patch_id'])]=patch
    for index in range(1,6):
        label='P'+str(index);columns=[]
        image=next(r for r in request['samples'] if r['image_sha256']==raws[('A',label)]['audit']['image_sha256'])['image_path']
        for variant in ('A','B','C'):
            row=raws[(variant,label)];a=row['audit']
            patch=next((p for (v,_),p in patches.items() if v==variant and p['image']['image_sha256']==a['image_sha256']),None)
            description=descriptions[(variant,a['image_sha256'])]
            formal=description.get('description',{}).get('formal_text','UNAVAILABLE: '+description.get('error','no formal answer'))
            columns.append('<article><h3>'+variant+'</h3><h4>LLM分类后：允许进入Chief评估的原文片段</h4>'+render_classified_text(patch)+
                '<h4>正式回答</h4><pre>'+esc(formal)+'</pre><details><summary>Chief结果（含逐图引用与限制）</summary><pre>'+esc(json.dumps(chiefs[variant],ensure_ascii=False,indent=2))+'</pre></details><details><summary>技术状态与耗时</summary><pre>'+esc(json.dumps({k:a.get(k) for k in ['status','finish_reason','error','input_tokens','completion_tokens','latency_ms','dtype','device','generation_config']},ensure_ascii=False,indent=2))+'</pre></details><details open><summary>VLM完整原文（含思考段）</summary><pre>'+esc(row['raw'])+'</pre></details>'+
                '<details><summary>Actual system/user and metadata</summary><pre>'+esc(json.dumps({k:a[k] for k in ['system_prompt','user_text','rendered_prompt','observation_context','generation_kwargs','seed']},ensure_ascii=False,indent=2))+'</pre></details></article>')
        sections.append('<section><h2>'+label+' · 10×</h2><img width="256" src="'+esc(os.path.relpath(image,output.resolve()))+'"><div class="columns">'+''.join(columns)+'</div></section>')
    page='<!doctype html><meta charset="utf-8"><title>Observation context A/B/C</title><style>body{font-family:sans-serif;margin:24px}.columns{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:16px}article{border:1px solid #bbb;padding:12px}pre{white-space:pre-wrap;overflow-wrap:anywhere}section{margin:30px 0}.clean{background:#f0f8f4;padding:10px}.unavailable{background:#fff1e8;padding:10px}.fragment{border-top:1px solid #ddd;padding-top:8px}.fragment-label{color:#555;font-size:.85em}.quarantined{background:#fff7e9;padding:8px}summary{cursor:pointer;font-weight:600}h4{margin-bottom:8px}</style><h1>Same five images: A generic / B site only / C site + task + framework</h1><p>15 new independent one-image calls. Source/rendering validation is not image or medical accuracy validation.</p><p>清洗文本来自已保存的DeepSeek逐片段分类，保留形态/质量且来源允许消费的精确原文；不是重新生成的纠正描述。允许进入Chief评估不等于支持目标或已进入最终融合。失败项明确标记，不用完整原文补造清洗结果。</p>'+''.join(sections)
    (output/'comparison.html').write_text(page,encoding='utf-8')


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('run',type=Path);p.add_argument('output',type=Path);p.add_argument('--render-only',action='store_true');args=p.parse_args()
    args.output.mkdir(parents=True,exist_ok=args.render_only);root=args.run.resolve()
    summary=json.loads((root/'summary.json').read_text());request=json.loads((root/'generation_request.json').read_text());order=json.loads((root/'order.json').read_text())
    assert len(summary['samples'])==len(request['samples'])==15
    if args.render_only:
        raws={}
        for record in summary['samples']:
            raws[(record['variant'],record['patch_label'])]=dict(raw=Path(record['raw_path']).read_text(),audit=json.loads(Path(record['audit_path']).read_text()))
        render_comparison(root,args.output,raws,request)
        print('Refreshed comparison.html from saved outputs; no model calls or audit-result changes')
        return
    from adenoma_agent.agentflow.contracts.observation_context import user_text
    from adenoma_agent.agentflow.stages.stage4_description.roi_retrieval_vlm.independent import validate_bundle
    from adenoma_agent.agentflow.stages.stage4_description.roi_retrieval_vlm.fragment_classification import validate_classification
    from adenoma_agent.agentflow.stages.stage5_evidence.independent_assessment import validate_bound
    from adenoma_agent.agentflow.stages.stage4_description.roi_retrieval_vlm.neutral import fingerprint,write
    invariants=[];counts={};raws={};records=[]
    for sequence,record in enumerate(summary['samples']):
        audit=json.loads(Path(record['audit_path']).read_text());sample=request['samples'][sequence]
        assert audit['sample_index']==sequence and audit['experimental_variant']==record['variant']
        assert audit['observation_context']==sample['observation_context']
        assert audit['system_prompt']==sample['system_prompt'] and audit['user_text']==user_text(10,sample['observation_context'])
        assert audit['seed']==20261209 and audit['seed_control']=='python_numpy_torch_cuda_per_sample'
        assert audit['sample_image_count']==audit['vision_image_count']==audit['placeholder_count']==len(audit['image_grid_thw'])==1
        assert audit['image_token_count']==audit['expected_image_tokens'] and audit['context_reuse'] is False
        assert sample['image_path'] not in audit['rendered_prompt'] and Path(sample['image_path']).name not in audit['rendered_prompt']
        invariants.append(dict(model=audit['model_id'],processor=audit['processor'],kwargs=audit['generation_kwargs'],runner=audit['runner_sha256']))
        raw=Path(record['raw_path']).read_text();raws[(record['variant'],record['patch_label'])]=dict(raw=raw,audit=audit,source=record['raw_path'])
        records.append(dict(sequence=sequence+1,variant=record['variant'],patch=record['patch_label'],status=record['status'],raw_path=record['raw_path'],audit_path=record['audit_path']))
    assert len({fingerprint(r) for r in invariants})==1
    variants={}
    for variant in ('A','B','C'):
        bundle=json.loads((root/variant/'descriptions.json').read_text());validate_bundle(bundle)
        state=json.loads((root/variant/'state.json').read_text());categories=Counter();origins=Counter();citations=0
        for a in state['chief_target_assessments']:
            validate_bound(a)
            for patch in a['patches']:
                if patch['availability']=='classified':
                    validate_classification(patch['classification'],patch['description'])
                    categories.update(f['category'] for f in patch['classification']['fragments'])
                    origins.update(f.get('evidence_origin','legacy') for f in patch['classification']['fragments'])
            citations+=sum(len(p['citations']) for t in a['assessment']['targets'] for p in t['patch_results'])
        if not state['chief_target_assessments']:
            for saved in (root/variant).glob('stage5/independent_assessments/*/*/patches.json'):
                for patch in json.loads(saved.read_text()):
                    if patch['availability']=='classified':
                        validate_classification(patch['classification'],patch['description'])
                        categories.update(f['category'] for f in patch['classification']['fragments'])
                        origins.update(f.get('evidence_origin','legacy') for f in patch['classification']['fragments'])
        for path in (root/variant).glob('stage5/independent_assessments/*/*/classification/*/input.json'):
            value=json.loads(path.read_text());assert value['metadata_is_visual_evidence'] is False and value['supplied_metadata']['specimen_site']=='colorectal'
            assert 'target' not in value and 'mil_probabilities' not in value
        for path in (root/variant).glob('stage5/independent_assessments/*/*/target_assessment/input.json'):
            value=json.loads(path.read_text());assert 'mil_probabilities' not in value
            for patch in value['patches']:
                assert 'raw_text' not in patch and 'formal_text' not in patch
                assert all(f['category'] in ('morphology_observation','quality_or_limitation') for f in patch['fragments'])
        variants[variant]=dict(new_image_samples=5,described=bundle['description_coverage']['described'],classified=summary['variants'][variant]['classified_patch_count'],
            classification_fragment_counts=dict(categories),evidence_origin_counts=dict(origins),chief_citation_count=citations,
            target_relations=summary['variants'][variant]['tasks'][0].get('target_relations',[]),historical_target_statuses=summary['variants'][variant]['tasks'][0].get('target_statuses',[]),
            sample_processing_seconds=sum(raws[(variant,'P'+str(i))]['audit']['latency_ms'] for i in range(1,6))/1000)
    assert all(hashlib.sha256(Path(path).read_bytes()).hexdigest()==h for path,h in summary['source_hashes'].items())
    results=dict(status='input_source_rendering_passed_with_output_failures' if any(v['described']<5 or v['classified']<5 for v in variants.values()) else 'passed_input_source_rendering_classification_citation_structure',validation_scope='Classification/citation checks apply only to produced consumable records; output failures remain explicit',variants=variants,new_independent_calls=15,
        same_image_hashes=True,same_model_processor_kwargs=True,seed=20261209,order=order,records=records,
        source_unchanged=True,model_unchanged=summary['model_unchanged'],medical_accuracy='not_evaluated',text_quality='requires separate text review; counts alone are not quality')
    write(args.output/'audit.json',results)
    render_comparison(root,args.output,raws,request)
    print(json.dumps({k:v for k,v in results.items() if k not in ('records','order')},ensure_ascii=False,indent=2))


if __name__=='__main__':main()
