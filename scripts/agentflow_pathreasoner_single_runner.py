#!/usr/bin/env python3
"""Resident PathReasoner-R1 LoRA, sequential independent ROI samples with optional registered context, fresh messages/KV each time."""
import argparse
import hashlib
import json
from pathlib import Path
import time
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))

VERSION='pathreasoner_independent_roi_context_runner_v2'


def build_messages(image,prompt,system_prompt):
    paths=image if isinstance(image,list) else [image]
    return [dict(role='system',content=system_prompt),dict(role='user',content=[*[dict(type='image',image=p) for p in paths],dict(type='text',text=prompt)])]


def check_memory(free,total,shared=False,min_free_gib=10):
    if min_free_gib<10:raise ValueError('Minimum free memory cannot be below 10 GiB')
    if free<min_free_gib*1024**3 or (not shared and total-free>1024**3):
        raise RuntimeError('Selected GPU lacks permitted free memory; no other task was changed')


def load_engine(payload):
    from adenoma_agent.qwen_inference import QwenInference
    import torch,transformers
    from transformers import AutoProcessor,Qwen2_5_VLForConditionalGeneration
    from qwen_vl_utils import process_vision_info
    if not torch.cuda.is_available() or torch.cuda.device_count()!=1:raise RuntimeError('One visible CUDA GPU is required')
    free,total=torch.cuda.mem_get_info()
    check_memory(free,total,payload.get('allow_shared_gpu',False),payload.get('min_free_gib',10))
    loading_started=time.monotonic()
    from adenoma_agent.agentflow.stages.stage4_description.roi_retrieval_vlm.pathreasoner import validate_assets
    from adenoma_agent.qwen_adapter import verify_loaded_lora
    identity=validate_assets(payload['model_id'],payload['adapter_path'])
    if payload.get('backend')!='pathoreasoner_r1' or identity!=payload['model_identity']:raise ValueError('Model identity changed')
    backbone=QwenInference(model_id=payload['model_id'],adapter_path=payload['adapter_path'],use_hf=False,download_model=False)
    model=backbone.engine.model
    model.eval();processor=AutoProcessor.from_pretrained(payload['model_id'],local_files_only=True,trust_remote_code=True)
    return dict(backbone=backbone,model=model,processor=processor,identity=identity,free=free,total=total,loading_started=loading_started)


def run_payload(payload,root,engine):
    root=Path(root);root.mkdir(parents=True,exist_ok=True)
    from adenoma_agent.agentflow.contracts.observation_context import user_text,validate_context
    context=payload.get('observation_context')
    if context is not None:validate_context(context)
    samples=payload['samples'];results=[]
    def save(): (root/'independent_results.json').write_text(json.dumps(results,ensure_ascii=False,indent=2))
    import torch,transformers
    from qwen_vl_utils import process_vision_info
    from adenoma_agent.qwen_adapter import verify_loaded_lora
    backbone,model,processor,identity,free,total,loading_started=(engine[k] for k in ('backbone','model','processor','identity','free','total','loading_started'))
    if payload['model_id']!=engine['backbone'].model_id:raise ValueError('Request model differs from resident model')
    (root/'model_loading.json').write_text(json.dumps(dict(model_identity=identity,model_version=payload['model_version'],loading_seconds=time.monotonic()-loading_started,device=str(model.device),dtype=str(model.dtype),torch_version=torch.__version__,transformers_version=transformers.__version__,generation_config=model.generation_config.to_dict(),shared_gpu=payload.get('allow_shared_gpu',False),**backbone.describe_architecture()),indent=2))
    for index,sample in enumerate(samples):
        sample_context=sample.get('observation_context',context)
        if sample_context is not None:validate_context(sample_context)
        system_prompt=sample.get('system_prompt',payload['system_prompt'])
        images=sample.get('images') or [dict(image_path=sample['image_path'],image_sha256=sample['image_sha256'])]
        count=len(images)
        directory=root/sample.get('job_id','sample_%03d'%index);directory.mkdir(exist_ok=False)
        audit=dict(sample_image_count=count,image_sha256=([im['image_sha256'] for im in images] if 'images' in sample else sample['image_sha256']),generate_calls=0,runner_version=VERSION,
            runner_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),status='started',sample_index=index,
            resource_preflight=dict(free_bytes=free,total_bytes=total),context_reuse=False,model_resident=True)
        audit.update(model_identity=identity,model_version=payload['model_version'],adapter_preparation=backbone.adapter_preparation,adapter_validation=backbone.adapter_validation)
        started=time.monotonic()
        try:
            for im in images:
                if hashlib.sha256(Path(im['image_path']).read_bytes()).hexdigest()!=im['image_sha256']:raise ValueError('Image hash changed')
            prompt=sample['user_text'] if 'user_text' in sample else user_text(sample['magnification'],sample_context)
            if payload.get('seed') is not None:
                import random,numpy as np
                random.seed(payload['seed']);np.random.seed(payload['seed']);torch.manual_seed(payload['seed']);torch.cuda.manual_seed_all(payload['seed'])
            audit.update(observation_context=sample_context,prompt_version=sample.get('prompt_version',payload.get('prompt_version','independent_patch_observer_v1.md')),
                experimental_variant=sample.get('experimental_variant'),system_prompt=system_prompt,user_text=prompt,seed=payload.get('seed'),
                deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),
                seed_control='python_numpy_torch_cuda_per_sample' if payload.get('seed') is not None else 'not_explicitly_set')
            messages=build_messages([im['image_path'] for im in images],prompt,system_prompt)
            text=processor.apply_chat_template(messages,tokenize=False,add_generation_prompt=True)
            if any(im['image_path'] in text or Path(im['image_path']).name in text for im in images):raise ValueError('Filename leaked into language input')
            vision,videos=process_vision_info(messages)
            if len(vision)!=count or text.count('<|image_pad|>')!=count:raise ValueError('Single sample received multiple or missing images')
            inputs=processor(text=[text],images=vision,videos=videos,padding=True,return_tensors='pt')
            if len(inputs['image_grid_thw'])!=count or len(inputs['input_ids'])!=1:raise ValueError('Sample/batch cardinality is not one')
            tokens=int((inputs['input_ids']==model.config.image_token_id).sum())
            expected=sum(int(g.prod())//processor.image_processor.merge_size**2 for g in inputs['image_grid_thw'])
            if tokens!=expected:raise ValueError('Image token/grid mismatch')
            audit.update(rendered_prompt=text,vision_image_count=count,placeholder_count=count,image_grid_thw=inputs['image_grid_thw'].tolist(),
                image_token_count=tokens,expected_image_tokens=expected,input_ids_sha256=hashlib.sha256(inputs['input_ids'].numpy().tobytes()).hexdigest(),
                processor=processor.to_dict(),transformers_version=transformers.__version__,model_id=payload['model_id'],
                input_tokens=int(inputs['input_ids'].shape[1]),device=str(model.device),dtype=str(model.dtype),generation_config=model.generation_config.to_dict(),
                model_config=model.config.to_dict(),model_training=model.training,generation_kwargs=dict(do_sample=False,max_new_tokens=payload['max_new_tokens']))
            inputs=inputs.to(model.device)
            # No past_key_values, prior messages or other sample outputs enter generate.
            with torch.inference_mode():
                audit['generate_calls']=1
                output=model.generate(**inputs,do_sample=False,max_new_tokens=payload['max_new_tokens'])
            completion=output[:,inputs['input_ids'].shape[1]:]
            raw=processor.batch_decode(completion,skip_special_tokens=True,clean_up_tokenization_spaces=False)[0]
            (directory/'model_output.txt').write_text(raw,encoding='utf-8')
            audit.update(completion_tokens=int(completion.shape[1]),completion_token_ids=completion[0].tolist(),input_tokens=int(inputs['input_ids'].shape[1]))
            eos=model.generation_config.eos_token_id;eos=eos if isinstance(eos,list) else [eos]
            if not completion.shape[1] or int(completion[0,-1]) not in eos:raise ValueError('Incomplete visual generation')
            audit.update(status='verified',finish_reason='eos',completion_tokens=int(completion.shape[1]))
        except Exception as exc:audit.update(status='failed',error=str(exc),error_type=type(exc).__name__)
        audit['latency_ms']=int((time.monotonic()-started)*1000)
        (directory/'multimodal_audit.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2))
        results.append(dict(audit_path=str(directory/'multimodal_audit.json'),raw_path=str(directory/'model_output.txt')));save()


def main():
    import os
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--input',required=True);parser.add_argument('--output',required=True)
    args=parser.parse_args();payload=json.loads(Path(args.input).read_text())
    endpoint=os.environ.get('AGENTFLOW_PATHREASONER_URL')
    if endpoint:
        from urllib.request import Request,urlopen
        request=Request(endpoint.rstrip('/')+'/generate',data=json.dumps(dict(payload=payload,output_dir=str(Path(args.output).resolve()))).encode(),headers={'Content-Type':'application/json'})
        with urlopen(request,timeout=1800) as response:result=json.load(response)
        if result.get('status')!='completed':raise RuntimeError(str(result))
        return
    run_payload(payload,args.output,load_engine(payload))


if __name__=='__main__':main()
