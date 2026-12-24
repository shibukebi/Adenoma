#!/usr/bin/env python3
"""Start the maintained AgentFlow ROI/context-compatible resident VLM service."""
import argparse
import os
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',default=str(ROOT/'configs/agentflow/runtime_v2.yaml'))
    parser.add_argument('--port',type=int,default=18211)
    parser.add_argument('--output-root',default=str(ROOT/'run'))
    args=parser.parse_args()
    from adenoma_agent.agentflow.runtime.factory import read_runtime_config,repository_path
    from adenoma_agent.agentflow.contracts.observation_context import configured_context
    from adenoma_agent.agentflow.stages.stage4_description.roi_retrieval_vlm.pathreasoner import validate_assets
    cfg=read_runtime_config(args.config);model=cfg['reviewers']['pathoreasoner_r1'];observation=cfg.get('stage4_observation') or {}
    os.environ.setdefault('CUDA_VISIBLE_DEVICES',str(model.get('cuda_visible_devices','4')))
    adapter=str(repository_path(model['adapter_path']).resolve())
    payload=dict(backend='pathoreasoner_r1',model_id=str(repository_path(model['model_id'])),adapter_path=adapter,
        model_identity=validate_assets(repository_path(model['model_id']),adapter),model_version=model.get('model_version','pathreasoner-r1-qwen2.5-vl-7b-lora-v1'),
        samples=[],system_prompt=repository_path(observation['prompt']).read_text(),max_new_tokens=observation.get('description_max_new_tokens',1200),
        observation_context=configured_context(observation.get('observation_context')),allow_shared_gpu=True)
    from agentflow_pathreasoner_server import create_app
    import uvicorn
    uvicorn.run(create_app(payload,args.output_root),host='127.0.0.1',port=args.port,workers=1)
if __name__=='__main__':main()
