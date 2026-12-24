"""Replay saved extraction attempts without models or source mutation."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
from adenoma_agent.agentflow.stages.stage4_description.roi_retrieval_vlm.narrative import validate_extraction, extraction_warnings, strict_json, VALIDATION_POLICY


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--old-validator',type=Path,required=True)
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    old_bytes=args.old_validator.read_bytes()
    (args.output/'old_validator.py').write_bytes(old_bytes)
    spec=importlib.util.spec_from_file_location('old_narrative',args.old_validator)
    old=importlib.util.module_from_spec(spec)
    from adenoma_agent.agentflow.stages.stage4_description.roi_retrieval_vlm import narrative
    old.__file__=narrative.__file__
    exec(compile(old_bytes,str(args.old_validator),'exec'),old.__dict__)
    results=[];hashes={}
    for path in sorted(args.source.glob('reviewers/raw/*/*/attempt_01/text_structuring/input.json')):
        if not any(c in str(path) for c in ('_C02/','_C03/','_C04/','_C05/')):continue
        payload=json.loads(path.read_text())
        for parsed in sorted(path.parent.glob('attempt_*/parsed.json')):
            for source in (path,parsed,path.parent.parent/'model_output.txt'):hashes[str(source)]=hashlib.sha256(source.read_bytes()).hexdigest()
            value=strict_json(parsed.read_text());row=dict(source=str(parsed))
            for label,validator in [('old',old.validate_extraction),('new',validate_extraction)]:
                try:validator(value,payload);row[label]=dict(status='passed')
                except Exception as exc:row[label]=dict(status='rejected',error=str(exc))
            row['warnings']=extraction_warnings(value,payload['description'])
            row['requires_review']=bool(row['warnings'])
            results.append(row)
    unchanged=all(hashlib.sha256(Path(p).read_bytes()).hexdigest()==h for p,h in hashes.items())
    summary=dict(validation_policy=VALIDATION_POLICY,results=results,source_hashes=hashes,source_unchanged=unchanged,
                 real_model_calls=False,meaning='offline structure and quote provenance only; not image or semantic validation')
    (args.output/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2))
    print(json.dumps(results,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
