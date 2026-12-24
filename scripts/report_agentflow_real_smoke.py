"""Read-only numerical/warning comparison for the isolated real first10 rerun."""
import argparse
import csv
import json
import math
from pathlib import Path

LABELS=('SSL','SSLD','HP','TSA','TSAD','Unclassified serrated adenoma','Tubular adenoma','TAD','Tubulovillous adenoma','TVAD','Inflammatory')

def read(path):return json.loads(path.read_text())

def report(output,parent):
    ids=(output/'selected_test.csv').read_text().splitlines();rows=[]
    for case in ids:
        path=output/'records'/(case+'.json')
        if not path.exists():continue
        data=read(path);old=read(parent/'records'/(case+'.json'))
        prediction=data.get('dataset_prediction') or {};values=prediction.get('probabilities') or {}
        valid=set(values)==set(LABELS) and all(type(v) in (float,int) and math.isfinite(v) and 0<=v<=1 for v in values.values()) and abs(math.fsum(values.values())-1)<=1e-6
        attempt=Path(data['attempt_dir']);warnings={}
        def collect(value,source):
            if isinstance(value,dict):
                for key,item in value.items():
                    if key in ('warnings','validation_warnings','upstream_warnings') and isinstance(item,list):
                        for warning in item:
                            code=warning.get('code',json.dumps(warning,ensure_ascii=False)) if isinstance(warning,dict) else str(warning)
                            warnings.setdefault(code if isinstance(code,str) else json.dumps(code,ensure_ascii=False),set()).add(source)
                    elif key not in ('original','raw_model_output'):collect(item,source)
            elif isinstance(value,list):
                for item in value:collect(item,source)
        for name in ('chief/final_decision.json','stage5_probability_fusion/result.json'):
            p=attempt/name
            if p.exists():collect(read(p),str(p.relative_to(output)))
        for p in attempt.glob('planning/**/validation.json'):collect(read(p),str(p.relative_to(output)))
        availability=output/'mucosa_preparation/availability'/(case+'.json')
        collect(read(availability),str(availability.relative_to(output)))
        rows.append(dict(case_id=case,prediction_source=data.get('prediction_source'),elapsed_seconds=data.get('elapsed_wall_seconds'),probabilities_valid=valid,
            probability_sum=math.fsum(values.values()) if values else None,mil_top1=old.get('eleven_label'),agentflow_top1=prediction.get('label'),
            validation_warnings=[dict(code=k,artifact_paths=sorted(v)) for k,v in sorted(warnings.items())],failures=data.get('failures',[])))
    result=dict(status='completed' if len(rows)==len(ids) else 'running',completed=len(rows),requested=len(ids),mil_fallback_count=sum(r['prediction_source']=='mil_only_fallback' or r['prediction_source']=='mil_only_no_evidence' for r in rows),all_completed_probabilities_valid=all(r['probabilities_valid'] for r in rows) if rows else None,all_probabilities_valid=all(r['probabilities_valid'] for r in rows) if len(rows)==len(ids) else None,cases=rows,scope='No truth labels or accuracy scoring; elapsed excludes reused historical MIL/Mucosa generation.')
    (output/'real_smoke_comparison.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    lines=['# AgentFlow 真实十例重测','',f"状态：{result['status']}；完成 {len(rows)}/{len(ids)}；MIL 回退 {result['mil_fallback_count']}。",'', '| Case | prediction_source | 耗时(s) | 11类概率合法 | 原MIL Top-1 | AgentFlow Top-1 |','|---|---|---:|---|---|---|']
    for row in rows:lines.append('| '+ ' | '.join([row['case_id'],str(row['prediction_source']),f"{row['elapsed_seconds']:.2f}",str(row['probabilities_valid']),str(row['mil_top1']),str(row['agentflow_top1'])])+' |')
    lines.extend(['','耗时为本次新推理流程墙钟时间；原始 MIL 与 Mucosa 预处理作为已保存输入复用。未读取真值或计算准确率。',''])
    for row in rows:
        lines.append(row['case_id']+'：'+('；'.join(w['code'] for w in row['validation_warnings']) or '无已记录的 validation_warnings'))
    (output/'comparison_report.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k!='cases'},ensure_ascii=False))
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('output',type=Path);p.add_argument('parent',type=Path);a=p.parse_args();report(a.output.resolve(),a.parent.resolve())
