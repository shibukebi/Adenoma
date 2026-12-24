#!/usr/bin/env python3
"""Resident Patho-R1, sequential independent ONE-image samples, fresh messages/KV each time."""
import argparse
import hashlib
import json
from pathlib import Path
import time
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))

VERSION='patho_independent_single_runner_v2_context'


def build_messages(image,prompt,system_prompt):
    return [dict(role='system',content=system_prompt),dict(role='user',content=[dict(type='image',image=image),dict(type='text',text=prompt)])]


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--input',required=True);parser.add_argument('--output',required=True)
    args=parser.parse_args();payload=json.loads(Path(args.input).read_text());root=Path(args.output);root.mkdir(parents=True,exist_ok=True)
    from adenoma_agent.agentflow.contracts.observation_context import user_text,validate_context
    context=payload.get('observation_context')
    if context is not None:validate_context(context)
    samples=payload['samples'];results=[]
    def save(): (root/'independent_results.json').write_text(json.dumps(results,ensure_ascii=False,indent=2))
    import torch,transformers
    from transformers import AutoProcessor,Qwen2_5_VLForConditionalGeneration
    from qwen_vl_utils import process_vision_info
    if not torch.cuda.is_available() or torch.cuda.device_count()!=1:raise RuntimeError('One visible CUDA GPU is required')
    free,total=torch.cuda.mem_get_info()
    if free<10*1024**3 or total-free>1024**3:raise RuntimeError('Selected GPU is occupied or lacks memory; no other task was changed')
    model=Qwen2_5_VLForConditionalGeneration.from_pretrained(payload['model_id'],torch_dtype='auto',device_map='auto',trust_remote_code=True)
    model.eval();processor=AutoProcessor.from_pretrained(payload['model_id'],trust_remote_code=True)
    for index,sample in enumerate(samples):
        sample_context=sample.get('observation_context',context)
        if sample_context is not None:validate_context(sample_context)
        system_prompt=sample.get('system_prompt',payload['system_prompt'])
        directory=root/('sample_%03d'%index);directory.mkdir(exist_ok=False)
        audit=dict(sample_image_count=1,image_sha256=sample['image_sha256'],generate_calls=0,runner_version=VERSION,
            runner_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),status='started',sample_index=index,
            resource_preflight=dict(free_bytes=free,total_bytes=total),context_reuse=False,model_resident=True)
        started=time.monotonic()
        try:
            if hashlib.sha256(Path(sample['image_path']).read_bytes()).hexdigest()!=sample['image_sha256']:raise ValueError('Image hash changed')
            prompt=user_text(sample['magnification'],sample_context)
            if payload.get('seed') is not None:
                import random,numpy as np
                random.seed(payload['seed']);np.random.seed(payload['seed']);torch.manual_seed(payload['seed']);torch.cuda.manual_seed_all(payload['seed'])
            audit.update(observation_context=sample_context,prompt_version=sample.get('prompt_version',payload.get('prompt_version','independent_patch_observer_v1.md')),
                experimental_variant=sample.get('experimental_variant'),system_prompt=system_prompt,user_text=prompt,seed=payload.get('seed'),
                deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),
                seed_control='python_numpy_torch_cuda_per_sample' if payload.get('seed') is not None else 'not_explicitly_set')
            messages=build_messages(sample['image_path'],prompt,system_prompt)
            text=processor.apply_chat_template(messages,tokenize=False,add_generation_prompt=True)
            if sample['image_path'] in text or Path(sample['image_path']).name in text:raise ValueError('Filename leaked into language input')
            vision,videos=process_vision_info(messages)
            if len(vision)!=1 or text.count('<|image_pad|>')!=1:raise ValueError('Single sample received multiple or missing images')
            inputs=processor(text=[text],images=vision,videos=videos,padding=True,return_tensors='pt')
            if len(inputs['image_grid_thw'])!=1 or len(inputs['input_ids'])!=1:raise ValueError('Sample/batch cardinality is not one')
            tokens=int((inputs['input_ids']==model.config.image_token_id).sum())
            expected=int(inputs['image_grid_thw'][0].prod())//processor.image_processor.merge_size**2
            if tokens!=expected:raise ValueError('Image token/grid mismatch')
            audit.update(rendered_prompt=text,vision_image_count=1,placeholder_count=1,image_grid_thw=inputs['image_grid_thw'].tolist(),
                image_token_count=tokens,expected_image_tokens=expected,input_ids_sha256=hashlib.sha256(inputs['input_ids'].numpy().tobytes()).hexdigest(),
                processor=processor.to_dict(),transformers_version=transformers.__version__,model_id=payload['model_id'],
                model_config=model.config.to_dict(),model_training=model.training,generation_kwargs=dict(do_sample=False,max_new_tokens=payload['max_new_tokens']))
            inputs=inputs.to(model.device)
            # No past_key_values, prior messages or other sample outputs enter generate.
            with torch.inference_mode():
                audit['generate_calls']=1
                output=model.generate(**inputs,do_sample=False,max_new_tokens=payload['max_new_tokens'])
            completion=output[:,inputs['input_ids'].shape[1]:]
            raw=processor.batch_decode(completion,skip_special_tokens=True,clean_up_tokenization_spaces=False)[0]
            (directory/'model_output.txt').write_text(raw,encoding='utf-8')
            eos=model.generation_config.eos_token_id;eos=eos if isinstance(eos,list) else [eos]
            if not completion.shape[1] or int(completion[0,-1]) not in eos:raise ValueError('Incomplete visual generation')
            audit.update(status='verified',finish_reason='eos',completion_tokens=int(completion.shape[1]))
        except Exception as exc:audit.update(status='failed',error=str(exc),error_type=type(exc).__name__)
        audit['latency_ms']=int((time.monotonic()-started)*1000)
        (directory/'multimodal_audit.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2))
        results.append(dict(audit_path=str(directory/'multimodal_audit.json'),raw_path=str(directory/'model_output.txt')));save()


if __name__=='__main__':main()
