"""Build an offline interactive result viewer from sealed inference and later truth scoring."""
import argparse
import base64
import mimetypes
import re
import shutil
import json
import os
from html import escape,unescape
from pathlib import Path
from urllib.parse import quote


def text_flow_view(attempt,action_id,clue_id,link,kind=None):
    e=lambda value:escape(str(value if value is not None else ''))
    pretty=lambda value:e(json.dumps(value,ensure_ascii=False,indent=2))
    fusion_path=attempt/'stage5_probability_fusion/input.json'
    if not fusion_path.exists():
        return '<section class="text-flow"><p>本例没有可供融合的证据，未发起融合模型请求；没有最终融合 input.json。</p></section>'
    fusion=json.loads(fusion_path.read_text())
    final_rows={}
    for assessment in fusion.get('target_assessments',[]):
        for target in assessment.get('targets',[]):
            for row in target.get('patch_results',[]):
                final_rows[(assessment['assessment_id'],target['target_id'],row['patch_id'])]=row
    refs={(key[0],key[2],cite.get('fragment_id')) for key,row in final_rows.items() for field in ('citations','evaluability_basis') for cite in (row.get(field) if isinstance(row.get(field),list) else []) if isinstance(cite,dict)}
    result=['<section class="text-flow"><h3>VLM → LLM提取 → Stage5 → 实际融合输入</h3><p class="muted">“有效”分为 Stage5 可消费标志和最终 input.json 中确实存在。它们不等于病理事实已验证，也不证明某片段单独造成概率变化。not_observed 是未观察到支持/反对的记录，不自动等同全片阴性。</p>']
    assessments=sorted(attempt.glob('stage5/independent_assessments/'+str(action_id)+'/*/target_assessment/assessment.json'))
    if not assessments:
        result.append('<p>组成测量支路不经过VLM文本清理/独立目标Chief；实际进入融合的数值测量见下方。</p>' if kind=='COMPOSITIONAL_RATIO' else '<p>该任务未保存目标评估对象；不补造清理文本或有效信息判定。</p>')
    for path in assessments:
        bound=json.loads(path.read_text());assessment_id=bound['assessment_id']
        chief_input_path=path.parent/'input.json'
        chief_input=json.loads(chief_input_path.read_text()) if chief_input_path.exists() else {}
        sent_fragments={(row['patch_id'],f.get('fragment_id')) for row in chief_input.get('patches',[]) for f in row.get('fragments',[])}
        for patch in bound.get('patches',[]):
            description=patch.get('description',{});classification=patch.get('classification',{});fragments=classification.get('fragments',[])
            result.append('<div class="box"><h4>① VLM 生成原文</h4><div class="patch">patch_id='+e(patch['image']['patch_id'])+'<br>description_id='+e(description.get('description_id'))+'</div><p class="text">'+e(description.get('raw_text','未保存'))+'</p>')
            if description.get('raw_text')!=description.get('formal_text'):result.append('<details><summary>VLM 正式答案段（与生成原文分开保留）</summary><p class="text">'+e(description.get('formal_text'))+'</p></details>')
            result.append('<h4>② LLM 清理 / 信息提取后的片段</h4><p class="muted">本实验保存的是分类片段，不是另一份单段“清理描述”；以下逐片段原样显示。类别、来源、理由均为已保存的 LLM 输出。</p><div class="probabilities"><table><thead><tr><th>#</th><th>片段文本</th><th>类别 / 来源</th><th>提取理由</th><th>实际送入目标Chief</th><th>本目标最终输入的显式片段引用</th></tr></thead><tbody>')
            for index,f in enumerate(fragments,1):
                sent=(patch['image']['patch_id'],f.get('fragment_id')) in sent_fragments
                result.append('<tr><td>'+str(index)+'</td><td class="long-text">'+e(f.get('quote'))+'</td><td>'+e(f.get('category'))+'<br>'+e(f.get('evidence_origin'))+'</td><td class="long-text">'+e(f.get('reason'))+'</td><td>'+('是' if sent else '未在保存输入中找到')+'</td><td>'+('有显式引用' if (assessment_id,patch['image']['patch_id'],f.get('fragment_id')) in refs else '无已保存的显式引用；不等于无效')+'</td></tr>')
            result.append('</tbody></table></div>')
            if not fragments:result.append('<p>未保存合法片段。</p>')
            result.append('<details><summary>LLM 提取原始 JSON（包含模型未展示字段）</summary><pre>'+pretty(classification.get('output'))+'</pre></details></div>')
        result.append('<h4>③ Stage5 目标判断与实际准入</h4><div class="patch">assessment_id='+e(assessment_id)+'</div>')
        raw_targets={t['target_id']:t for t in bound.get('assessment',{}).get('targets',[])}
        for target in bound.get('consumption',[]):
            result.append('<div class="box"><strong>目标：'+e(target['target_id'])+'</strong><p>目标立场 '+e(target.get('relation'))+'；Stage5 target eligible='+e(target.get('eligible'))+'</p><p class="text">'+e(raw_targets.get(target['target_id'],{}).get('explanation','未保存额外解释'))+'</p>')
            for row in target.get('patch_results',[]):
                key=(assessment_id,target['target_id'],row['patch_id']);delivered=final_rows.get(key)
                raw_row=next((r for r in raw_targets.get(target['target_id'],{}).get('patch_results',[]) if r.get('patch_id')==row['patch_id']),{})
                result.append('<div class="warning"><div class="patch">'+e(row['patch_id'])+'</div><p><strong>'+e(row.get('relation'))+'</strong> · eligible='+e(row.get('eligible'))+' · <strong>'+('已进入最终融合输入' if delivered is not None else '最终融合输入中没有此记录')+'</strong></p><p class="text">'+e(raw_row.get('explanation','未保存额外解释'))+'</p><details><summary>命名信息、缺失条件与引用（原样保留）</summary><pre>'+pretty({k:raw_row.get(k) for k in ['matched_aspects','opposed_aspects','missing_conditions','reason','warnings','citations','evaluability_basis']})+'</pre></details>')
                if delivered is not None:result.append('<details><summary>④ 最终融合实际收到的这条记录</summary><pre>'+pretty(delivered)+'</pre></details>')
                result.append('</div>')
            result.append('</div>')
        result.append('<div class="links"><a href="'+link(path)+'">Stage5 完整判定</a>'+('<a href="'+link(chief_input_path)+'">目标Chief实际输入</a>' if chief_input_path.exists() else '')+'<a href="'+link(fusion_path)+'">最终融合实际输入</a></div>')
    # Composition facts use saved evidence IDs and recorded clue provenance only.
    linked=[]
    ids=set()
    for aggregate in fusion.get('aggregates',[]):
        if clue_id in aggregate.get('provenance',{}).get('source_clue_ids',[]):ids.update(aggregate.get('evidence_ids',[]))
    for evidence in fusion.get('evidence',[]):
        if evidence.get('evidence_id') in ids or evidence.get('measurement',{}).get('clue_id')==clue_id:linked.append(evidence)
    if linked:result.append('<h4>组成 / 测量信息的 Stage5 融合准入</h4><p>以下对象来自最终融合 input.json，并按保存的 clue_id 或 source_clue_ids 关联；不是根据解释关键词推测。</p><pre>'+pretty(linked)+'</pre><a href="'+link(fusion_path)+'">核对最终融合输入</a>')
    if not assessments and not linked:result.append('<p>未找到可与此 clue 精确关联的最终输入条目。可在完整 input.json 核对未关联对象；本页不推断其原因。</p><a href="'+link(fusion_path)+'">完整最终输入</a>')
    result.append('</section>')
    return ''.join(result)


def pipeline_view(attempt,record,link,number):
    """Join by saved clue/action IDs, not inferred keywords or image filenames."""
    e=lambda value:escape(str(value if value is not None else ''))
    dump=lambda value:e(json.dumps(value,ensure_ascii=False,indent=2))
    results=sorted(attempt.glob('planning/round_*/*/result.json'))
    if not results:return '<p>未保存 Stage2 规划结果。</p>',dict(clues=0,focal=0,composition=0,images=0)
    runtime=json.loads((attempt/'result.json').read_text());traces={};ranks={};failures=[]
    for plan in runtime.get('plans',[]):
        trace=plan.get('priority_trace',{})
        traces.update({x['stage2_clue_id']:x for x in trace.get('selected_action_traces',[])})
        ranks.update(trace.get('conch_focal_retrieval',{}));failures.extend(trace.get('retrieval_failures',[]))
    task_states={x.get('task_id'):x for x in record['workflow'].get('tasks',[])}
    actual_input=json.loads((attempt/'stage5_probability_fusion/input.json').read_text())
    actual_rows=[r for a in actual_input.get('target_assessments',[]) for t in a.get('targets',[]) for r in t.get('patch_results',[])]
    counts={k:sum(r.get('relation')==k for r in actual_rows) for k in ('support','conflict','not_observed')}
    parts=['<div class="note"><strong>Stage5 实际融合准入汇总：</strong>目标/patch记录 '+str(len(actual_rows))+' 条；support='+str(counts['support'])+'，conflict='+str(counts['conflict'])+'，not_observed='+str(counts['not_observed'])+'；数值证据对象 '+str(len(actual_input.get('evidence',[])))+' 个。可消费不等于支持诊断；本汇总直接统计最终输入，不推断概率因果贡献。<a href="'+link(attempt/'stage5_probability_fusion/input.json')+'">查看实际输入</a></div>'];stats=dict(clues=0,focal=0,composition=0,images=0)
    for result_path in results:
        plan_result=json.loads(result_path.read_text());plan=plan_result.get('parsed_plan') or {}
        requests=sorted(result_path.parent.glob('attempt_*/request.json'))
        request=json.loads(requests[0].read_text()) if requests else {}
        inputs=request.get('input') or {};hypotheses=inputs.get('hypotheses',[])
        prior=json.loads((attempt/'dsmil_saved_prior.json').read_text())
        mapping=plan_result.get('hypothesis_mapping',{})
        hs=[]
        for h in hypotheses:
            ref=h.get('id','');stable=mapping.get(ref,{}).get('stable_hypothesis_id')
            value=prior.get('morphology_probabilities',{}).get(stable)
            hs.append(f'<tr><td>{e(ref)}</td><td>{e(h.get("diagnosis"))}</td><td>{f"{value*100:.2f}%" if value is not None else "未保存对应先验"}</td></tr>')
        parts.append('<details open class="pipeline"><summary>Stage2 → Stage3 · 规划与实际分流</summary><p class="muted">Top-3 是送入规划器的输入，不是 Planner 重新作出的诊断；百分比来自 Stage1 七类合并先验，非临床校准置信度。partial 作为覆盖状态单独显示。</p><table><thead><tr><th>候选引用</th><th>Stage2 输入诊断</th><th>Stage1 先验</th></tr></thead><tbody>'+''.join(hs)+'</tbody></table><p class="text">'+e(plan.get('planning_summary',{}).get('main_differential_challenge'))+'</p><div class="links"><a href="'+link(result_path)+'">后处理后完整规划</a>'+('<a href="'+link(requests[0])+'">Stage2 实际请求</a>' if requests else '')+'</div>')
        summaries=[];details=[]
        for clue in plan.get('morphology_clues',[]):
            stats['clues']+=1;cid=clue['clue_id'];t=traces.get(cid,{});aid=t.get('action_id');rank=ranks.get(aid,{})
            kind=t.get('assessment_type');route=t.get('assessment_route');state=task_states.get(aid,{})
            if kind=='FOCAL_PRESENCE':stats['focal']+=1;branch='FOCAL_PRESENCE · 局部检索'
            elif kind=='COMPOSITIONAL_RATIO':stats['composition']+=1;branch='COMPOSITIONAL_RATIO · 组成测量'
            else:branch='未选中 / 无执行 trace'
            selected=rank.get('selected_patches',[]);stats['images']+=len(selected)
            anchor=f'clue-{number}-{cid}'
            status=rank.get('status') or state.get('status') or ('见测量记录' if kind=='COMPOSITIONAL_RATIO' else '未记录执行')
            summaries.append(f'<tr><td><a href="#{e(anchor)}">{e(cid)}</a></td><td>{e(clue.get("feature_name"))}</td><td>{e(branch)}</td><td>{e(t.get("planned_scales"))} → {e(t.get("requested_scales"))}</td><td>{e(status)}</td><td>{len(selected) if kind=="FOCAL_PRESENCE" else "—"}</td></tr>')
            body=[f'<details class="clue-detail" id="{e(anchor)}"><summary>{e(cid)} · {e(clue.get("feature_name"))} · {e(branch)}</summary>',f'<p><strong>实际路由：</strong>{e(route)} · <span class="patch">{e(aid)}</span></p>',f'<p class="text"><strong>形态定义：</strong>{e(clue.get("morphological_definition"))}</p>',f'<p class="text"><strong>规划依据：</strong>{e(clue.get("planning_rationale"))}</p>',f'<p><strong>支持：</strong>{e(clue.get("supports_if_present"))}　<strong>反对：</strong>{e(clue.get("opposes_if_present"))}　<strong>鉴别对：</strong>{e(clue.get("discriminates"))}</p>',f'<p class="text"><strong>检索描述：</strong>{e(clue.get("retrieval_description"))}</p>']
            if kind=='FOCAL_PRESENCE':
                body.append(f'<p>候选 {e(rank.get("candidate_count"))}；实际请求 {e(rank.get("requested_patch_count"))} 张，返回选中 {len(selected)} 张；shortfall={e(rank.get("patch_count_shortfall"))}。状态 {e(rank.get("status"))}，使用倍率 {e(rank.get("primary_magnification"))}x。</p>')
                shared=rank.get('shared_source_action_ids',[])
                body.append('<p>共用来源任务：'+e(shared or '无已记录共用')+'。同图跨 clue 复用仍在各 clue 下显示。</p>')
                descriptions={}
                for path in attempt.glob('independent_observations/'+str(aid)+'/*/descriptions.json'):
                    for sample in json.loads(path.read_text()).get('samples',[]):descriptions[sample['image']['patch_id']]=sample
                body.append('<div class="gallery">')
                for image in selected:
                    sample=descriptions.get(image['patch_id'],{});name=image.get('image_path');exists=name and Path(name).is_file()
                    body.append('<div class="observation">'+(f'<a href="{link(name)}"><img loading="lazy" src="{link(name)}" alt="{e(cid)} 实际检索图片"></a>' if exists else '<p>图像文件未保存或不可用，不能展示。</p>')+f'<div class="patch">{e(image["patch_id"])}</div><p>Rank {e(image.get("retrieval_rank"))} · CONCH cosine {e(image.get("conch_similarity"))} · {e(image.get("magnification"))}x<br>bbox={e(image.get("bbox"))}</p><p>VLM 状态：{e(sample.get("status","未保存描述"))}；复用={e(sample.get("reused"))}</p><p class="text">{e(sample.get("description",{}).get("formal_text",""))}</p></div>')
                body.append('</div>')
                ranked=rank.get('ranked_candidates',[])
                body.append('<details><summary>完整排名与排除记录（原始值）</summary><pre>'+dump(dict(ranked_candidates=ranked,excluded=rank.get('excluded',[])))+'</pre></details>')
            elif kind=='COMPOSITIONAL_RATIO':
                ratio=attempt/'retrieval/conch_ratio'/f'{aid}.json'
                if ratio.exists():
                    measurement=json.loads(ratio.read_text())
                    body.append('<p>该分支是候选 patch 的组成测量，不等于 FOCAL 的局部检索返回。不得将全部分类 patch 数解释为 VLM 新观察数。</p><pre>'+dump({k:measurement.get(k) for k in ['measurement_status','target_components','counts','proportions_all_classified','conventional_internal_proportions','coverage','failures']})+'</pre><a href="'+link(ratio)+'">完整组成测量（含逐 patch 预测）</a>')
                else:body.append('<p>没有保存该 action 的测量文件；不推断已测量。</p>')
            body.append(text_flow_view(attempt,aid,cid,link,kind))
            body.append('<details><summary>观察要求、执行规格与后续目标评估</summary><pre>'+dump(dict(requirements=clue.get('observation_requirements'),execution=t,stage5_task=state))+'</pre></details></details>')
            details.append(''.join(body))
        parts.append('<div class="probabilities"><table><thead><tr><th>Clue</th><th>名称</th><th>实际分支</th><th>规划 → 执行倍率</th><th>状态</th><th>选图数</th></tr></thead><tbody>'+''.join(summaries)+'</tbody></table></div>'+''.join(details))
        if failures:parts.append('<pre>'+dump(dict(retrieval_failures=failures))+'</pre>')
        parts.append('</details>')
    return ''.join(parts),stats


def render(out,parent):
    out=out.resolve();parent=parent.resolve()
    truth=json.loads((out/'truth_comparison_20261212/results.json').read_text())
    comparison=json.loads((out/'real_smoke_comparison.json').read_text())
    summary=json.loads((out/'experiment_summary.json').read_text())
    byid={c['case_id']:c for c in comparison['cases']};cases=[];assets=[]
    overrides=json.loads((out/'display_overrides.json').read_text()) if (out/'display_overrides.json').exists() else {}
    def link(path):
        path=Path(path);assert path.is_file(),path
        href=quote(os.path.relpath(path,out),safe='/');assets.append(str(path));return href
    for n,t in enumerate(truth['cases'],1):
        cid=t['case_id'];record=out/'records'/f'{cid}.json';r=json.loads(record.read_text());old=json.loads((parent/'records'/f'{cid}.json').read_text());attempt=Path(r['attempt_dir'])
        fusion=json.loads((attempt/'stage5_probability_fusion/result.json').read_text());gallery=[];seen=set()
        for path in sorted(attempt.glob('independent_observations/*/*/descriptions.json')):
            for sample in json.loads(path.read_text())['samples']:
                if sample.get('status')!='described':continue
                d=sample['description'];image=sample['image'];key=d['description_id']
                if key in seen:continue
                seen.add(key)
                gallery.append(dict(image=link(image['image_path']),patch_id=image['patch_id'],magnification=image['magnification'],text=d['formal_text'],raw=link(sample['raw_path'])))
        pipeline_html,pipeline_stats=pipeline_view(attempt,r,link,n)
        fusion_link=attempt/'stage5_probability_fusion/result.json'
        if cid in overrides:
            recovery=overrides[cid]
            original_error=json.dumps(fusion.get('attempt_errors',[]),ensure_ascii=False,indent=2)
            fusion_link=Path(recovery['result_path']);fusion=json.loads(fusion_link.read_text())
            r.update(eleven_probabilities=fusion['probabilities'],seven_probabilities=recovery['seven_probabilities'],
                     prediction_source=fusion['source'],mil_fallback=False)
            pipeline_html=('<div class="note"><strong>DeepSeek最终融合补跑成功 · 当前展示补跑概率。</strong>'
                '<p>原轮次HTTP400及封存保持原样；复用相同证据，仅外置重复逐patch数组后重新请求。补跑耗时 '+str(round(recovery['elapsed_seconds'],2))+' 秒。</p>'
                '<a href="'+link(fusion_link)+'">补跑融合结果</a> · <a href="'+link(fusion_link.parent/'input.json')+'">补跑实际输入</a> · <a href="'+link(recovery['compaction_path'])+'">输入压缩审计</a>'
                '<details><summary>原始失败记录</summary><pre>'+escape(original_error)+'</pre></details></div>')+pipeline_html
        if r.get('mil_fallback'):
            reason=json.dumps(dict(source=r.get('prediction_source'),fallback_reason=r.get('fallback_reason'),
                                   fusion_status=fusion.get('status'),attempt_errors=fusion.get('attempt_errors',[])),ensure_ascii=False,indent=2)
            pipeline_html='<div class="note"><strong>本例最终结果为MIL回退，并非融合成功。</strong><pre>'+escape(reason)+'</pre></div>'+pipeline_html
        old_page=parent/'audit/cases'/f'{cid}.html'
        if old_page.exists():
            match=re.search(r'<img[^>]*src="([^"]+)"[^>]*alt="原始WSI全片缩略图 '+re.escape(cid)+r'"',old_page.read_text())
            if match:
                source=(old_page.parent/unescape(match.group(1))).resolve()
                target=out/'viewer_assets'/f'reference_{cid}.png';target.parent.mkdir(exist_ok=True)
                shutil.copyfile(source,target)
                reference=link(target)
                pipeline_html='<div class="observation reference-image"><h3>原始WSI缩略图 · 仅供参考</h3><p>这是旧审计已保存的全片缩略图，不是本轮VLM接收的patch；不能用它替换下面的原始推理输入。</p><a href="'+reference+'"><img src="'+reference+'" loading="lazy" alt="原始WSI参考缩略图"></a></div>'+pipeline_html
        cases.append(dict(t,pipeline_html=pipeline_html,pipeline_stats=pipeline_stats,number=n,seconds=byid[cid]['elapsed_seconds'],source=r['prediction_source'],valid=byid[cid]['probabilities_valid'],sum=byid[cid]['probability_sum'],mil11=old['eleven_probabilities'],af11=r['eleven_probabilities'],mil7=old['seven_probabilities'],af7=r['seven_probabilities'],warnings=byid[cid]['validation_warnings'],rationale=fusion.get('rationale'),claims=fusion.get('claims'),limitations=fusion.get('limitations'),raw_scores=fusion.get('raw_class_scores'),gallery=gallery,links=dict(record=link(record),fusion=link(fusion_link),chief=link(attempt/'chief/final_decision.json'))))
    image_map={}
    for name in set(assets):
        path=Path(name)
        if path.suffix.lower() in ('.png','.jpg','.jpeg','.webp','.gif'):
            mime=mimetypes.guess_type(str(path))[0] or 'image/png'
            image_map[quote(os.path.relpath(path,out),safe='/')]='data:'+mime+';base64,'+base64.b64encode(path.read_bytes()).decode('ascii')
    data=dict(image_map=image_map,cases=cases,summary=summary,order11=truth['eleven']['class_order'],order7=truth['seven']['class_order'],metrics={k:{m:truth[k][m]['accuracy'] for m in ['mil','agentflow']} for k in ['eleven','seven']})
    payload=json.dumps(data,ensure_ascii=False).replace('<','\\u003c').replace('>','\\u003e')
    html=PAGE.replace('__PAYLOAD__',payload).replace('__RUN_NOTICE__',escape(summary.get('run_note','当前封存结果的逐例对照。'))).replace('__GPU_STATUS__',escape(summary.get('gpu_status','GPU服务状态以实际服务为准')))
    # Real static content remains visible when an IDE/webview suppresses scripts.
    e=lambda value:escape(str(value if value is not None else ''))
    overview=[];cards=[]
    for c in cases:
        truth=c['truth_eleven'];mil=c['mil_eleven'];af=c['agentflow_eleven']
        overview.append(f'<tr><td><a href="#case-{c["number"]}">{c["number"]:02d} · {e(c["case_id"][:8])}</a></td><td>{e(truth)}</td><td>{e(mil)} {"✓" if c["mil_eleven_correct"] else "✗"}</td><td>{e(af)} {"✓" if c["agentflow_eleven_correct"] else "✗"}</td><td>{"正确" if c["agentflow_eleven_correct"] else "错误"}</td><td>{c["seconds"]/60:.2f} 分钟</td></tr>')
        table=''.join(f'<tr class="{ "gt" if k==truth else ""}"><td>{e(k)} {"· GT" if k==truth else ""}</td><td>{c["mil11"][k]*100:.4f}%</td><td>{c["af11"][k]*100:.4f}%</td><td>{(c["af11"][k]-c["mil11"][k])*100:+.4f}</td></tr>' for k in data['order11'])
        gallery=''.join(f'<div class="observation"><a href="{e(g["image"])}"><img src="{e(g["image"])}" loading="lazy" alt="实际观察图"></a><div class="patch">{e(g["patch_id"])} · {g["magnification"]}x</div><p class="text">{e(g["text"])}</p><a href="{e(g["raw"])}">原始描述文件</a></div>' for g in c['gallery'])
        warnings=''.join('<div class="warning"><strong>'+e(w['code'])+'</strong><div>'+'<br>'.join(f'<a href="{e(path)}">{e(path)}</a>' for path in w['artifact_paths'])+'</div></div>' for w in c['warnings'])
        cards.append(f'<article class="case" id="case-{c["number"]}" data-case-id="{e(c["case_id"])}"><div class="case-head"><h2>{c["number"]:02d} / {e(c["case_id"])}</h2><span class="badge">{e(c["source"])}</span><span class="badge">{c["seconds"]:.2f} 秒</span><span class="badge good">11类概率合法</span></div><div class="case-body">{c["pipeline_html"]}<div class="prediction"><div class="box">真实标签<strong>{e(truth)}</strong></div><div class="box">原 MIL<strong>{e(mil)}</strong>{"正确" if c["mil_eleven_correct"] else "错误"}</div><div class="box">AgentFlow<strong>{e(af)}</strong>{"正确" if c["agentflow_eleven_correct"] else "错误"}</div></div><div class="probabilities"><table><thead><tr><th>类别</th><th>MIL概率</th><th>AgentFlow概率</th><th>百分点变化</th></tr></thead><tbody>{table}</tbody></table></div><details><summary>融合解释与主张</summary><p class="text">{e(c["rationale"])}</p><pre>{e(json.dumps(dict(claims=c["claims"],limitations=c["limitations"],raw_scores=c["raw_scores"]),ensure_ascii=False,indent=2))}</pre></details><details><summary>实际观察图与 VLM 描述 · {len(c["gallery"])}</summary><div class="gallery">{gallery}</div></details><details><summary>告警与自动补齐</summary>{warnings}</details><div class="links">'+''.join(f'<a href="{e(v)}">{e(k)} JSON</a>' for k,v in c['links'].items())+'</div></div></article>')
    html=html.replace('<tbody id="overview"></tbody>','<tbody id="overview">'+''.join(overview)+'</tbody>')
    html=html.replace('<div id="cases"></div>','<div id="cases">'+''.join(cards)+'</div>')
    html=html.replace('<main>','<main><div class="note image-audit-note">'+e(summary.get('image_audit_note',''))+'</div><p id="preview-note" class="note">若预览器禁用脚本，仍可阅读全部静态11类结果；交互请使用HTTP预览。</p>',1)
    html=html.replace('function draw(){',"function draw(){document.getElementById('preview-note').hidden=true;")
    html=html.replace('<div class="metrics" id="metrics"></div>',f'<div class="metrics" id="metrics"><div class="metric">11类准确率<strong>{data["metrics"]["eleven"]["agentflow"]:.0%}</strong>MIL {data["metrics"]["eleven"]["mil"]:.0%}</div><div class="metric">7类准确率<strong>{data["metrics"]["seven"]["agentflow"]:.0%}</strong>MIL {data["metrics"]["seven"]["mil"]:.0%}</div><div class="metric">融合成功<strong>{summary["score_fusion"]} / {len(cases)}</strong>{summary["mil_fallback"]}例MIL回退</div><div class="metric">中位耗时<strong>{summary["median_case_seconds"]/60:.2f} min</strong></div></div>')
    def embedded(match):
        img=match.group(2)
        src=re.search(r'src="([^"]+)"',img)
        href=re.search(r'href="([^"]+)"',match.group(1))
        if not src:return match.group(0)
        original=unescape(src.group(1));data_uri=image_map.get(original)
        if not data_uri:return match.group(0)
        preview=img.replace(src.group(0),'src="'+data_uri+'"')
        full='<img class="full-image" src="'+data_uri+'" alt="保存的原始观察图片">'
        download=href.group(1) if href else original
        return '<details class="image-viewer"><summary>'+preview+'<span>图片已内嵌 · 点击展开原图 / 再次点击收起</span></summary>'+full+'<a href="'+download+'" download>下载原始图片文件</a></details>'
    html=re.sub(r'<a\b([^>]*)>\s*(<img\b[^>]*>)\s*</a>',embedded,html)
    (out/'comparison.html').write_text(html,encoding='utf-8')
    (out/'html_manifest.json').write_text(json.dumps(dict(page='comparison.html',cases=len(cases),pipeline_stats=[dict(case_id=c["case_id"],**c["pipeline_stats"]) for c in cases],embedded_unique_images=len(image_map),unique_descriptions=sum(len(c['gallery']) for c in cases),assets=sorted(set(assets)),source='sealed records + explicit recovery overlays + post-inference truth comparison',model_calls=0),ensure_ascii=False,indent=2)+'\n')
    print(out/'comparison.html')


PAGE=r'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>AgentFlow · 十例真实结果</title>
<style>
:root{--bg:#f4f6fa;--ink:#16253d;--muted:#68758a;--line:#e0e6ef;--blue:#2463cb;--green:#087b56;--red:#b94042}*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:14px/1.6 system-ui,-apple-system,"Segoe UI",sans-serif}header{background:#14243d;color:white;padding:38px max(24px,calc((100vw - 1360px)/2)) 28px}h1{margin:8px 0;font-size:32px;letter-spacing:-1px}header p{color:#bed0e8;max-width:1000px}header .badge{background:#29415f;color:#e6f0ff}.eyebrow{color:#8fb8f5;font-size:12px;letter-spacing:2px}main{max-width:1408px;padding:24px;margin:auto}.metrics{display:grid;grid-template-columns:repeat(4,1fr);gap:14px}.metric{background:white;border:1px solid var(--line);padding:20px;border-radius:12px}.metric strong{font-size:30px;display:block}.muted,small{color:var(--muted)}.negative{color:var(--red)}.positive{color:var(--green)}.note{border-left:3px solid #dda648;background:#fff8e9;padding:14px 18px;margin:18px 0;border-radius:0 8px 8px 0}.tools{display:flex;flex-wrap:wrap;gap:10px;align-items:center;position:sticky;top:0;background:#f4f6faf5;z-index:5;padding:14px 0}button,input,select{font:inherit;border:1px solid var(--line);border-radius:8px;padding:9px 13px;background:white;color:var(--ink)}button{cursor:pointer}button.active{background:var(--blue);color:white;border-color:var(--blue)}input{flex:1;min-width:200px}.overview{overflow-x:auto;border-radius:12px;border:1px solid var(--line);background:white}table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}th,td{padding:11px 14px;text-align:left;border-bottom:1px solid var(--line);white-space:nowrap}th{font-size:12px;color:var(--muted);background:#f8fafc}a{color:var(--blue);text-decoration:none}a:hover{text-decoration:underline}.case{scroll-margin-top:90px;background:white;border:1px solid var(--line);border-radius:14px;margin:22px 0;overflow:hidden}.case-head{padding:20px 24px;background:#fbfcff;border-bottom:1px solid var(--line)}.case h2{margin:0 0 8px;font-size:18px;overflow-wrap:anywhere}.badge{display:inline-block;padding:3px 9px;border-radius:5px;margin:2px 5px 2px 0;font-size:12px;background:#eaf0fa}.badge.good{color:var(--green);background:#e6f5ef}.badge.bad{color:var(--red);background:#fceeee}.long-text{white-space:pre-wrap;min-width:240px;max-width:530px;overflow-wrap:anywhere}.text-flow{padding:14px 0}.text-flow .box{margin:12px 0}.clue-detail{scroll-margin-top:90px}.pipeline summary{color:#245b9e}.case-body{padding:22px 24px}.prediction{display:grid;grid-template-columns:repeat(3,1fr);gap:12px;margin-bottom:20px}.box{padding:14px 16px;border:1px solid var(--line);border-radius:8px}.box strong{display:block;margin:4px 0}.probabilities{overflow-x:auto}.probabilities td:first-child{min-width:180px}.track{display:inline-block;position:relative;width:115px;height:6px;background:#eef1f5;border-radius:3px;margin:0 9px 2px 0}.fill{height:100%;display:block;border-radius:3px;background:#a1adbd}.fill.af{background:var(--blue)}.gt{background:#f0faf5}.gt td:first-child{color:var(--green);font-weight:600}details{border-top:1px solid var(--line);padding:13px 0}summary{cursor:pointer;font-weight:600}pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#f7f9fc;padding:16px;border-radius:8px;max-height:450px;overflow:auto;font-size:12px}p.text{white-space:pre-wrap;overflow-wrap:anywhere}.links{display:flex;gap:16px;flex-wrap:wrap;margin:14px 0}.gallery{display:grid;grid-template-columns:repeat(2,1fr);gap:16px;margin-top:16px}.observation{border:1px solid var(--line);border-radius:9px;padding:15px}.image-viewer{padding:0;border:2px solid #d6dce6;border-radius:8px;background:repeating-conic-gradient(#f0f1f3 0% 25%,#ffffff 0% 50%) 50%/18px 18px}.image-viewer img{border:1px solid #ccd2dd}.reference-image{margin-bottom:16px}.image-viewer summary{list-style:none;cursor:zoom-in;text-align:center}.image-viewer summary span{display:block;color:#2463cb;font-size:12px}.image-viewer[open] summary{cursor:zoom-out}.observation .image-viewer .full-image{width:100%;height:auto;max-height:none;object-fit:contain}.observation img{width:100%;height:240px;object-fit:contain;background:#f5f5f5}.patch{font:11px monospace;overflow-wrap:anywhere}.warning{border-left:2px solid #d5a045;padding:8px 12px;margin:9px 0;overflow-wrap:anywhere}footer{color:var(--muted);padding:20px 0}.empty{text-align:center;padding:50px} @media(max-width:800px){.metrics{grid-template-columns:repeat(2,1fr)}.prediction{grid-template-columns:1fr}.gallery{grid-template-columns:1fr}main{padding:12px}.case-body,.case-head{padding:16px}h1{font-size:26px}.track{width:65px}}@media print{.tools{position:static}button,input,select{display:none}details{display:block}.case{break-inside:avoid}header{background:white;color:black}}
</style>
<header><div class="eyebrow">AGENTFLOW / REAL CASE REVIEW</div><h1>十例真实病例 · 逐例结果对照</h1><p>独立目录重新推理 · research 模式 · 真值在推理完成后开放。先看分类结果，再展开概率、解释、实际取证图像与审计记录。</p><span class="badge">已完成 10 / 10</span><span class="badge">stage5_score_fusion_v2</span><span class="badge">__GPU_STATUS__</span></header>
<main><div class="metrics" id="metrics"></div><div class="note">__RUN_NOTICE__</div>
<div class="tools"><button data-mode="eleven" class="active">11 类细分</button><button data-mode="seven">7 类形态</button><input id="search" placeholder="搜索病例 ID、真值或预测类别" aria-label="搜索病例"><select id="filter" aria-label="结果筛选"><option value="all">全部病例</option><option value="wrong">AgentFlow 错分</option><option value="changed">预测有变化</option><option value="worse">由对变错</option></select><span id="count" class="muted"></span></div>
<div class="overview"><table><thead><tr><th>病例 / 点击定位</th><th>真实标签</th><th>MIL</th><th>AgentFlow</th><th>对比</th><th>耗时</th></tr></thead><tbody id="overview"></tbody></table></div><div id="cases"></div>
<footer>概率为未校准的研究概率。7 类先合并 11 类概率再取 argmax，并非直接折叠 11 类 Top-1；因此两种口径可能给出不同结果。耗时不含复用输入的历史 MIL / Mucosa 生成时间。原始预测、封存及模型均未因本页面修改。<div class="links"><a href="truth_comparison_20261212/results.json">完整真值评分 JSON</a><a href="real_smoke_comparison.json">逐例审计摘要</a><a href="experiment_summary.json">实验汇总与 GPU 释放记录</a></div></footer></main>
<script id="data" type="application/json">__PAYLOAD__</script><script>
const DATA=JSON.parse(document.getElementById('data').textContent);let mode='eleven';
const E=x=>String(x??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const display=x=>String(x).startsWith('H_')?({H_SSL:'SSL',H_HP:'HP',H_TSA:'TSA',H_USA:'Unclassified serrated adenoma',H_TA:'Tubular adenoma',H_TVA:'Tubulovillous adenoma',H_INFLAMMATORY:'Inflammatory'}[x]||x):x;
const raw=x=>typeof x==='string'?x:JSON.stringify(x,null,2);const pct=x=>x>0&&x<0.0001?'&lt;0.01%':(100*x).toFixed(2)+'%';const time=x=>x>=3600?(x/3600).toFixed(2)+' 小时':(x/60).toFixed(2)+' 分钟';
function result(c){const a=c['agentflow_'+mode+'_correct'],b=c['mil_'+mode+'_correct'];return a&&b?'均正确':!a&&!b?'均错误':a?'由错变对':'由对变错'}
function draw(){const m=DATA.metrics[mode];document.getElementById('metrics').innerHTML=`<div class="metric"><small>AgentFlow · ${mode==='eleven'?'11':'7'} 类准确率</small><strong>${Math.round(m.agentflow*100)}%</strong><span class="muted">${Math.round(m.agentflow*10)} / 10 正确；MIL ${Math.round(m.mil*100)}%</span></div><div class="metric"><small>相对 MIL</small><strong class="${m.agentflow<m.mil?'negative':''}">${Math.round((m.agentflow-m.mil)*100)} pp</strong><span class="muted">同一批病例的配对比较</span></div><div class="metric"><small>融合成功 / 概率合法</small><strong>${DATA.summary.score_fusion} / ${DATA.cases.length}</strong><span class="positive">${DATA.summary.mil_fallback} 例 MIL 回退 · 11 类向量全合法</span></div><div class="metric"><small>单例耗时中位数</small><strong>${(DATA.summary.median_case_seconds/60).toFixed(2)} min</strong><span class="muted">合计 ${(DATA.summary.sum_case_wall_seconds/3600).toFixed(2)} h · 最长 ${(DATA.summary.max_case_seconds/60).toFixed(2)} min</span></div>`;
const q=document.getElementById('search').value.toLowerCase(),f=document.getElementById('filter').value;
const rows=DATA.cases.filter(c=>[c.case_id,c['truth_'+mode],c['mil_'+mode],c['agentflow_'+mode],display(c['truth_'+mode])].join(' ').toLowerCase().includes(q)).filter(c=>f==='all'||f==='wrong'&&!c['agentflow_'+mode+'_correct']||f==='changed'&&c['mil_'+mode]!==c['agentflow_'+mode]||f==='worse'&&c['mil_'+mode+'_correct']&&!c['agentflow_'+mode+'_correct']);
document.getElementById('count').textContent=rows.length+' / 10 例';
document.getElementById('overview').innerHTML=rows.map(c=>`<tr><td><a href="#case-${c.number}">${String(c.number).padStart(2,'0')} · ${E(c.case_id.slice(0,8))}</a></td><td>${E(display(c['truth_'+mode]))}</td><td>${E(display(c['mil_'+mode]))} ${c['mil_'+mode+'_correct']?'✓':'✗'}</td><td>${E(display(c['agentflow_'+mode]))} ${c['agentflow_'+mode+'_correct']?'✓':'✗'}</td><td>${result(c)}</td><td>${time(c.seconds)}</td></tr>`).join('');
document.getElementById('cases').innerHTML=rows.length?rows.map(c=>{const order=mode==='eleven'?DATA.order11:DATA.order7,mp=mode==='eleven'?c.mil11:c.mil7,ap=mode==='eleven'?c.af11:c.af7;return `<article class="case" id="case-${c.number}" data-case-id="${E(c.case_id)}"><div class="case-head"><h2>${String(c.number).padStart(2,'0')} / ${E(c.case_id)}</h2><span class="badge ${c['agentflow_'+mode+'_correct']?'good':'bad'}">${result(c)}</span><span class="badge">${E(c.source)}</span><span class="badge">${time(c.seconds)} · ${c.seconds.toFixed(2)} 秒</span><span class="badge good">11 类合法 · Σ=${c.sum.toPrecision(8)}</span></div><div class="case-body">${c.pipeline_html}<div class="prediction"><div class="box"><small>真实标签</small><strong>${E(display(c['truth_'+mode]))}</strong><small>固定划分官方映射</small></div><div class="box"><small>原 MIL</small><strong>${E(display(c['mil_'+mode]))}</strong><span class="${c['mil_'+mode+'_correct']?'positive':'negative'}">${c['mil_'+mode+'_correct']?'正确':'错误'} · ${pct(mp[c['mil_'+mode]])}</span></div><div class="box"><small>重构后 AgentFlow</small><strong>${E(display(c['agentflow_'+mode]))}</strong><span class="${c['agentflow_'+mode+'_correct']?'positive':'negative'}">${c['agentflow_'+mode+'_correct']?'正确':'错误'} · ${pct(ap[c['agentflow_'+mode]])}</span></div></div><div class="probabilities"><table><thead><tr><th>类别 · 绿色为真值</th><th>MIL 概率</th><th>AgentFlow 概率</th><th>变化（百分点）</th></tr></thead><tbody>${order.map(k=>`<tr class="${k===c['truth_'+mode]?'gt':''}"><td>${E(display(k))}${k===c['truth_'+mode]?' · GT':''}</td><td><span class="track"><span class="fill" style="width:${mp[k]*100}%"></span></span>${pct(mp[k])}</td><td><span class="track"><span class="fill af" style="width:${ap[k]*100}%"></span></span>${pct(ap[k])}</td><td>${ap[k]-mp[k]>=0?'+':''}${((ap[k]-mp[k])*100).toFixed(2)}</td></tr>`).join('')}</tbody></table></div><details><summary>融合解释与原始主张</summary><p class="text">${E(raw(c.rationale))}</p><h4>Claims（原样保留）</h4><pre>${E(raw(c.claims))}</pre><h4>Limitations（原样保留）</h4><pre>${E(raw(c.limitations))}</pre><h4>归一化前分数</h4><pre>${E(raw(c.raw_scores))}</pre></details><details><summary>实际图像与 VLM 描述 · ${c.gallery.length} 条唯一描述</summary><p class="muted">按 description_id 去重；同图在多个任务中复用不重复展示。这些是实际保存的观察图，不是示意图。</p><div class="gallery">${c.gallery.map(g=>`<div class="observation"><a href="${E(g.image)}" target="_blank" rel="noopener"><img src="${E(g.image)}" loading="lazy" alt="病例 ${E(c.case_id)} 的实际观察图"></a><div class="patch">${E(g.patch_id)} · ${g.magnification}x</div><p class="text">${E(g.text)}</p><a href="${E(g.raw)}">查看原始描述文件</a></div>`).join('')}</div></details><details><summary>告警与自动补齐 · ${c.warnings.length} 类</summary>${c.warnings.map(w=>`<div class="warning"><strong>${E(w.code)}</strong><div>${w.artifact_paths.map(p=>`<a href="${E(p)}">${E(p)}</a>`).join('<br>')}</div></div>`).join('')||'无已记录告警'}</details><div class="links"><a href="${c.links.record}">封存结果 JSON</a><a href="${c.links.fusion}">原始融合结果</a><a href="${c.links.chief}">原始阶段决策与完整审计</a><a href="#">返回顶部</a></div></div></article>`}).join(''):'<div class="empty">没有符合筛选条件的病例</div>';
}
function enableImageViewers(){
 document.querySelectorAll('#cases a').forEach(a=>{
  const img=a.firstElementChild;if(!img||img.tagName!=='IMG'||a.children.length!==1)return;
  const src=img.getAttribute('src'),embedded=DATA.image_map[src];if(!embedded)return;
  const details=document.createElement('details');details.className='image-viewer';
  const summary=document.createElement('summary');img.src=embedded;summary.append(img);
  const caption=document.createElement('span');caption.textContent='图片已内嵌 · 点击展开原图 / 再次点击收起';summary.append(caption);
  const full=document.createElement('img');full.src=embedded;full.alt=img.alt;full.className='full-image';full.loading='lazy';
  const download=document.createElement('a');download.href=embedded;download.download=src.split('/').pop();download.textContent='下载原始图片文件';
  details.append(summary,full,download);a.replaceWith(details);
 });
}
document.querySelectorAll('[data-mode]').forEach(b=>b.onclick=()=>{mode=b.dataset.mode;document.querySelectorAll('[data-mode]').forEach(x=>x.classList.toggle('active',x===b));draw()});const renderCases=draw;draw=function(){renderCases();enableImageViewers()};document.getElementById('search').oninput=draw;document.getElementById('filter').onchange=draw;draw();
</script></html>'''

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('output',type=Path);parser.add_argument('--parent',type=Path,default=Path('run/agentflow_fixed_test_first10_20261210_v3_fast'));args=parser.parse_args();render(args.output,args.parent)
