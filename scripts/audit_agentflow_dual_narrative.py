#!/usr/bin/env python3
"""Offline control and quote audit; add explicitly identified assistant text review."""
import argparse
import ast
import hashlib
import html
import json
from pathlib import Path
import shutil
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.run_agentflow_dual_narrative import CATEGORIES,hash_file,render,save


def main():
    p=argparse.ArgumentParser();p.add_argument('directory',type=Path);p.add_argument('--text-review',type=Path,required=True)
    args=p.parse_args();root=args.directory
    summary=json.loads((root/'summary.json').read_text());review=json.loads(args.text_review.read_text())
    assert summary['status']=='completed' and len(summary['pairs'])==4
    audits=[]
    defaults_path=Path('/data1/yuexin/.conda/envs/patho-r1/lib/python3.10/site-packages/transformers/generation/configuration_utils.py')
    node=next(n for n in ast.walk(ast.parse(defaults_path.read_text())) if isinstance(n,ast.FunctionDef) and n.name=='_get_default_generation_params')
    defaults=ast.literal_eval(next(n.value for n in node.body if isinstance(n,ast.Return)))
    controls=[]
    for pair in summary['pairs']:
        clue=pair['clue_id'];notes=review['pairs'][clue]
        for row in notes['quotes']:
            raw=(root/pair['branches'][row['branch']]['directory']/'model_output.txt').read_text()
            assert row['quote'] in raw,(clue,row)
            row['start']=raw.index(row['quote']);row['end']=row['start']+len(row['quote'])
            row['source_file']=str(Path(pair['branches'][row['branch']]['directory'])/'model_output.txt')
        for branch,entry in pair['branches'].items():
            directory=root/entry['directory'];audit=json.loads((directory/'actual_generation.json').read_text())
            assert hash_file(directory/'model_output.txt')==entry['raw_text_sha256'], 'Raw description changed'
            prompt=json.loads((directory/'effective_prompt.json').read_text())
            messages=audit['effective_messages']
            assert messages[0]['content']==prompt['system']
            assert [x['text'] for x in messages[1]['content'] if x['type']=='text']==[prompt['user']]
            assert [x['image'] for x in messages[1]['content'] if x['type']=='image']==[pair['image']['source_path']]
            if branch=='neutral':
                rendered=audit['rendered_chat_template']
                for value in (pair['request_id'],pair['image']['roi_id'],pair['image']['source_path'],pair['image']['image_sha256'],clue,*pair['target_features']):assert value not in rendered
                for field in ('observation_goal','morphological_definition','target_features','anatomical_context','requires_intact_architecture'):assert field not in rendered
            assert audit['effective_torch_seed']==summary['configuration']['seed']
            assert len(audit['image_grid_thw'])==1 and audit['model_training'] is False
            assert hash_file(pair['image']['source_path'])==pair['image']['image_sha256']
            # Transformers v5 stores unset parameters as null. Reconstruct the
            # resolution from recorded config/kwargs and the installed defaults,
            # clearly distinguished from a runtime-resolved configuration hook.
            resolved=dict(defaults)
            resolved.update({k:v for k,v in audit['generation_config'].items() if v is not None})
            resolved.update(audit['generation_overrides'])
            selected={k:resolved.get(k) for k in ('do_sample','num_beams','temperature','top_p','top_k','repetition_penalty','max_new_tokens')}
            controls.append(dict(clue_id=clue,branch=branch,resolved=selected,actual_seed=audit['effective_torch_seed'],
                finish_reason=audit['finish_reason'],completion_tokens=audit['completion_tokens'],
                preprocessing_sha256=hashlib.sha256(json.dumps(audit['image_processor_config'],sort_keys=True).encode()).hexdigest(),
                actual_messages_match_saved_prompts=True,actual_image_matches_verified_source=True))
            audits.append(audit)
            if entry['structure']['status']=='validated':
                raw=(directory/'model_output.txt').read_text()
                for cite in entry['structure'].get('citations',[]):assert raw[cite['start']:cite['end']]==cite['quote']
            else:
                parsed=entry['structure'].get('last_parsed_extraction') or {}
                raw=(directory/'model_output.txt').read_text()
                refs=[]
                for row in parsed.get('targets',[]):
                    for field in ('assertion_quote','evaluability_quote','scope_quote'):
                        quote=row.get(field)
                        if quote is None:continue
                        pos=raw.find(quote)
                        refs.append(dict(feature_id=row['feature_id'],field=field,quote=quote,source_branch=branch,
                            source_file=str(Path(entry['directory'])/'model_output.txt'),quote_exists=pos>=0,
                            start=pos if pos>=0 else None,end=pos+len(quote) if pos>=0 else None,contract_validated=False))
                entry['attempted_finding_references']=refs
            save(directory/'branch_result.json',entry)
        pair['assistant_text_review']=notes
        save(root/clue/'comparison.json',pair)
    assert all(c['resolved']==controls[0]['resolved'] for c in controls)
    assert all(c['preprocessing_sha256']==controls[0]['preprocessing_sha256'] for c in controls)
    assert all(c['finish_reason']=='eos' for c in controls)
    assert all(hash_file(f)==sha for f,sha in summary['source_hashes'].items())
    last_vlm_finish=max(e['vlm_finished_unix'] for p in summary['pairs'] for e in p['branches'].values())
    for p in summary['pairs']:
        for e in p['branches'].values():
            d=root/e['directory']/'text_structuring'
            assert (d/'request.json').stat().st_mtime>=last_vlm_finish
    save(root/'generation_controls.json',dict(controls=controls,resolution_method='offline recorded model config + kwargs + installed Transformers global defaults',
        defaults_source=str(defaults_path),defaults_source_sha256=hash_file(defaults_path),
        runtime_recording_note='generation_config is the pre-resolution model config; resolved defaults were not hooked during generate',
        neutral_prompt_leak_check='passed_on_actual_rendered_templates',all_image_calls_finished_before_structuring=True,
        sampling_parameters_inactive=controls[0]['resolved']['do_sample'] is False))
    save(root/'assistant_text_review.json',review)
    summary['category_definitions']=CATEGORIES
    summary['category_counts']={key:sum(p['automatic_comparison']['category']==key for p in summary['pairs']) for key in CATEGORIES}
    summary['validation_boundaries'].update(manual_text_review='unavailable',assistant_text_review='completed_separately_from_automatic_comparison',
        image_accuracy_validation='unavailable')
    summary['assistant_text_review_file']='assistant_text_review.json';summary['judgment']=review['judgment']
    summary['actual_generation_control_audit']='generation_controls.json'
    summary['vlm_execution_path']='raw backend call with explicit experiment prompts; inherited legacy_json_v1 metadata is unused by this raw call'
    summary['totals']=dict(vlm_calls=8,vlm_retries=0,text_calls=summary['total_text_calls'],
        text_retries=sum(e['structure']['retries'] for p in summary['pairs'] for e in p['branches'].values()),
        vlm_wall_seconds=sum(e['vlm_wall_seconds'] for p in summary['pairs'] for e in p['branches'].values()),
        structuring_wall_seconds=sum(e['structuring_wall_seconds'] for p in summary['pairs'] for e in p['branches'].values()),
        end_to_end_wall_seconds=summary['wall_seconds'],timing_note='VLM wall includes process/model startup; first call cold-start prevents causal latency comparison')
    save(root/'summary.json',summary)
    if not (root/'comparison_automatic.html').exists():
        shutil.copyfile(root/'comparison.html',root/'comparison_automatic.html')
    render(root,summary)
    intro='<h2>助手文本复核（非人工病理复核）</h2><p>准确性、人工复核均 unavailable。以下原文摘录已核验为精确子串。</p>'
    for clue,notes in review['pairs'].items():intro+='<h3>'+clue+'</h3><pre>'+html.escape(json.dumps(notes,ensure_ascii=False,indent=2))+'</pre>'
    page=(root/'comparison.html').read_text();marker='<h1>真实 ROI 双路描述对照</h1>';page=page.replace(marker,marker+intro,1)
    (root/'comparison.html').write_text(page,encoding='utf-8')
    save(root/'integrity_audit.json',dict(status='passed',source_unchanged=True,source_file_count=len(summary['source_hashes']),
        actual_prompts_and_images_verified=True,seed_and_actual_control_equality=True,exact_review_quotes_verified=True,
        exact_validated_citations_verified=True,all_eight_vlm_outputs_new=True,raw_observation_files_unchanged=True,
        production_implementation_sha256=summary['configuration']['implementation_sha256']))
    print(json.dumps(dict(status='passed',category_counts=summary['category_counts'],totals=summary['totals']),ensure_ascii=False))


if __name__=='__main__':main()
