#!/usr/bin/env python3
"""Repository-owned native multi-image Patho-R1 runner; one generate, no montage."""
import argparse
import hashlib
import json
from pathlib import Path
import time

VERSION='patho_native_group_runner_v1'


def build_messages(images,prompt,system_prompt):
    # Paths are used only by vision loading. The rendered template is checked
    # below to ensure file names never become language input.
    content=[]
    for row in images:
        content.extend([dict(type='text',text=row['label']+':'),dict(type='image',image=row['image_path'])])
    content.append(dict(type='text',text=prompt))
    return [dict(role='system',content=system_prompt),dict(role='user',content=content)]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input',required=True);parser.add_argument('--output',required=True)
    parser.add_argument('--preprocess-only',action='store_true',help='CPU capability audit only; never a successful model observation')
    args=parser.parse_args();directory=Path(args.output);directory.mkdir(parents=True,exist_ok=True)
    audit=dict(runner_version=VERSION,runner_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),status='started',generate_calls=0)
    def save(): (directory/'multimodal_audit.json').write_text(json.dumps(audit,indent=2))
    save()
    try:
        import torch
        from transformers import AutoProcessor,AutoConfig,Qwen2_5_VLForConditionalGeneration
        from qwen_vl_utils import process_vision_info
        payload=json.loads(Path(args.input).read_text());images=payload['images']
        if not images:raise ValueError('No images')
        for row in images:
            if hashlib.sha256(Path(row['image_path']).read_bytes()).hexdigest()!=row['image_sha256']:
                raise ValueError('Runner image hash mismatch')
        audit.update(requested_images=len(images),labels=[r['label'] for r in images],image_sha256=[r['image_sha256'] for r in images],
            cuda_available=torch.cuda.is_available(),model_id=payload['model_id'])
        save()
        config=AutoConfig.from_pretrained(payload['model_id'],trust_remote_code=True)
        processor=AutoProcessor.from_pretrained(payload['model_id'],trust_remote_code=True)
        messages=build_messages(images,payload['prompt'],payload['system_prompt'])
        text=processor.apply_chat_template(messages,tokenize=False,add_generation_prompt=True)
        if any(r['image_path'] in text or Path(r['image_path']).name in text for r in images):raise ValueError('Image filename leaked into language input')
        placeholders=text.count('<|image_pad|>')
        image_inputs,videos=process_vision_info(messages)
        if placeholders!=len(images) or len(image_inputs)!=len(images):raise ValueError('Image placeholder/vision count mismatch')
        inputs=processor(text=[text],images=image_inputs,videos=videos,padding=True,return_tensors='pt')
        grids=inputs['image_grid_thw']
        if len(grids)!=len(images):raise ValueError('Processed image grid count mismatch')
        token_id=config.image_token_id
        tokens=int((inputs['input_ids']==token_id).sum())
        expected=sum(int(g.prod())//processor.image_processor.merge_size**2 for g in grids)
        if tokens!=expected:raise ValueError('Expanded image tokens do not match all image grids')
        audit.update(rendered_prompt=text,placeholder_count=placeholders,vision_image_count=len(image_inputs),
            image_grid_thw=grids.tolist(),image_token_count=tokens,expected_image_tokens=expected,
            input_ids_sha256=hashlib.sha256(inputs['input_ids'].numpy().tobytes()).hexdigest(),
            pixel_values_sha256=hashlib.sha256(inputs['pixel_values'].numpy().tobytes()).hexdigest(),
            pixel_values_shape=list(inputs['pixel_values'].shape),processor=processor.to_dict(),
            model_config=config.to_dict(),
            generation_kwargs=dict(do_sample=False,max_new_tokens=payload['max_new_tokens']))
        save()
        if args.preprocess_only:
            audit.update(status='preprocessing_verified',model_generation_verified=False);save();return
        if not torch.cuda.is_available():raise RuntimeError('CUDA unavailable for native multi-image model verification')
        free,total=torch.cuda.mem_get_info()
        audit['resource_preflight']=dict(free_bytes=free,total_bytes=total,policy='single_visible_gpu_at_least_10GiB_free_and_no_existing_1GiB_workload')
        save()
        if torch.cuda.device_count()!=1 or free<10*1024**3 or total-free>1024**3:
            raise RuntimeError('Selected GPU is occupied or lacks the joint-image memory budget')
        model=Qwen2_5_VLForConditionalGeneration.from_pretrained(payload['model_id'],torch_dtype='auto',device_map='auto',trust_remote_code=True)
        model.eval();audit['model_training']=model.training
        inputs=inputs.to(model.device);save();started=time.time()
        with torch.inference_mode():
            audit['generate_calls']=1
            output=model.generate(**inputs,do_sample=False,max_new_tokens=payload['max_new_tokens'])
        completion=output[:,inputs['input_ids'].shape[1]:]
        raw=processor.batch_decode(completion,skip_special_tokens=True,clean_up_tokenization_spaces=False)[0]
        (directory/'model_output.txt').write_text(raw,encoding='utf-8')
        eos=model.generation_config.eos_token_id;eos=eos if isinstance(eos,list) else [eos]
        finish='eos' if completion.shape[1] and int(completion[0,-1]) in eos else 'length'
        audit.update(status='verified',finish_reason=finish,completion_tokens=completion.shape[1],elapsed_seconds=time.time()-started)
        save()
        if finish!='eos':raise ValueError('Incomplete joint description')
    except BaseException as exc:
        audit.update(status='failed',error=str(exc),error_type=type(exc).__name__);save();raise


if __name__=='__main__':main()
