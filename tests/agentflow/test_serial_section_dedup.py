import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from adenoma_agent.agentflow.stages.stage0_preprocessing.serial_sections import deduplicate
from adenoma_agent.agentflow.stages.stage3_retrieval.serial_filter import filter_candidates


@pytest.fixture
def mask():
    mask=np.zeros((60,150),bool)
    for x in (5,55,105):
        mask[10:50,x:x+30]=True
    mask[0,0]=True
    return mask


def run(tmp_path,mask,response,**kw):
    def vlm(*args):
        if isinstance(response,Exception):
            raise response
        return response
    return deduplicate(case_id='case',tissue_mask=mask,thumbnail=Image.new('RGB',(300,120),'white'),
        cache_dir=tmp_path,coordinate=dict(level0_window=[100,200,1600,800],mask_downsample=10),
        vlm=vlm,**kw)


def test_single_short_circuit(tmp_path):
    mask=np.zeros((40,40),bool);mask[20:30,20:30]=True;mask[0,0]=True
    def forbidden(*args):
        pytest.fail('single island invoked VLM')
    kept,data=deduplicate(case_id='one',tissue_mask=mask,thumbnail=Image.new('RGB',(20,20)),
        cache_dir=tmp_path,coordinate={},vlm=forbidden)
    assert kept.sum()==100 and not kept[0,0]
    assert data['status']=='single_tissue_skipped'


def test_merge_and_cache(tmp_path,mask):
    kept,data=run(tmp_path,mask,dict(groups=[[1,2,3]],keep_ids=[2],reason='middle'))
    assert kept.sum()==1200
    assert data['keep_ids']==[2] and data['valid_islands']==3
    assert kept[30,60] and not kept[30,10]
    cached,again=run(tmp_path,mask,RuntimeError('should not call'))
    assert np.array_equal(cached,kept) and again==data
    changed,record=run(tmp_path,mask,dict(groups=[[1],[2],[3]],keep_ids=[1,2,3]),min_area_ratio=.04)
    assert changed.sum()==3600 and record['cache_key']!=data['cache_key']


def test_distinct_tissues(tmp_path,mask):
    kept,data=run(tmp_path,mask,dict(groups=[[1],[2],[3]],keep_ids=[1,2,3],reason='distinct'))
    assert kept.sum()==3600 and data['status']=='completed'


@pytest.mark.parametrize('response',[
    RuntimeError('offline'),'{not json}',dict(groups=[[1,2,3]],keep_ids=[]),
    dict(groups=[[1,2,3]],keep_ids=[999,True]),dict(groups=[[1,2]],keep_ids=[1]),
    dict(groups=[[1,2],[2,3]],keep_ids=[1,3]),dict(groups=[[1,2,3]],keep_ids=[1,2]),
])
def test_fallback(tmp_path,mask,response):
    kept,data=run(tmp_path,mask,response)
    assert kept.sum()==3600 and data['status']=='vlm_fallback_keep_all'
    assert data['keep_ids']==[1,2,3]


def test_invalid_keep_id_filtered(tmp_path,mask):
    kept,data=run(tmp_path,mask,dict(groups=[[1,2,3]],keep_ids=[2,999,'2',True]))
    assert kept.sum()==1200 and data['keep_ids']==[2]


def test_mapping_origin_and_fallback(tmp_path,mask):
    run(tmp_path,mask,dict(groups=[[1,2,3]],keep_ids=[2]))
    # 100,200 origin; centers at (700,500) and (200,500).
    a=SimpleNamespace(level0_bbox=(650,450,750,550))
    b=SimpleNamespace(level0_bbox=(150,450,250,550))
    outside=SimpleNamespace(level0_bbox=(0,0,10,10))
    candidates=[a]*12+[b]*12+[outside]
    kept,report=filter_candidates(candidates,tmp_path,case_id='case')
    assert kept==(a,)*12 and report['patches_before_dedup']==25 and report['patches_after_dedup']==12
    all_rows,report=filter_candidates(candidates,tmp_path,minimum=13)
    assert len(all_rows)==25 and report['status']=='fallback_full_pool'
    assert len(filter_candidates(candidates,tmp_path/'missing')[0])==25
    assert len(filter_candidates(candidates,tmp_path,case_id='foreign')[0])==25
    assert len(filter_candidates(candidates,tmp_path,enabled=False)[0])==25


def test_pipeline_cli_compatibility():
    from adenoma_agent.agentflow.stages.stage0_preprocessing import pipeline
    assert callable(pipeline.prepare_case) and callable(pipeline.inspect_mucosa)


def test_prepare_case_orders_and_caches_overview(tmp_path,monkeypatch):
    from adenoma_agent.agentflow.stages.stage0_preprocessing import pipeline
    calls=[]
    tissue=np.zeros((20,20),bool);tissue[4:16,4:16]=True
    def overview(*args,**kw):
        calls.append('overview')
        return Image.new('RGB',(20,20)),tissue,dict(level0_window=[0,0,20,20],mask_downsample=1),{}
    def inspect(*args):
        calls.append('mucosa')
        return dict(status='available',mucosa_dir=str(tmp_path/'mucosa'))
    monkeypatch.setattr(pipeline,'prepare_overview',overview)
    monkeypatch.setattr(pipeline,'inspect_mucosa',inspect)
    result=pipeline.prepare_case(case='case',preflight={'wsi_candidates':['fake']},dest=tmp_path,
        plan={'preprocessing_input':'raw_wsi'},inventory=[{'root':'existing'}])
    assert calls==['overview','mucosa']
    assert result['serial_section_dedup']['status']=='single_tissue_skipped'
    assert (tmp_path/'mucosa/stage0/kept_tissue_mask.npy').exists()


def test_manifest_entry_filters(tmp_path,monkeypatch):
    from adenoma_agent.agentflow.stages.stage3_retrieval.candidates import ManifestROICandidateBuilder
    builder=ManifestROICandidateBuilder()
    manifest=tmp_path/'five_x_patch_manifest.jsonl';manifest.write_text('')
    called=[]
    from adenoma_agent.agentflow.stages.stage3_retrieval import serial_filter
    def filtering(candidates,cache,**kw):
        called.append((cache,kw));return (),{'patches_before_dedup':0,'patches_after_dedup':0}
    monkeypatch.setattr(serial_filter,'filter_candidates',filtering)
    assert builder.build(manifest,case_id='case')==()
    assert called[0][0]==tmp_path/'stage0' and called[0][1]['case_id']=='case'


def test_responses_image_transport_and_audit(tmp_path,monkeypatch):
    import io
    from adenoma_agent.agentflow.stages.stage0_preprocessing.transport import ResponsesSerialSectionVLM
    from urllib import request
    monkeypatch.setenv('OPENAI_API_KEY','unit-test-secret')
    observed=[]
    def post(url,**kwargs):
        payload=kwargs["json"]
        observed.append(payload)
        return SimpleNamespace(status_code=200, json=lambda:dict(model='gpt-6.1-sol',status='completed',
            output=[dict(type='message',content=[dict(type='output_text',text='{"groups":[[1]],"keep_ids":[1],"reason":"one"}')])],
            usage=dict(input_tokens=50,output_tokens=20)))
    monkeypatch.setattr('requests.post',post)
    image=tmp_path/'som.png';Image.new('RGB',(20,20)).save(image)
    client=ResponsesSerialSectionVLM(endpoint='https://example.invalid/v1')
    raw=client(image,'task prompt',tmp_path)
    assert json.loads(raw)['keep_ids']==[1]
    payload=observed[0]
    assert payload['model']=='gpt-6.1-sol' and payload['store'] is False
    assert payload['input'][0]['content'][1]['image_url'].startswith('data:image/png;base64,')
    assert payload['text']['format']['strict'] is True
    assert 'discard_ids' in payload['text']['format']['schema']['required']
    assert 'has_serial_sections' in payload['text']['format']['schema']['required']
    for audit in tmp_path.rglob('*.json'):
        assert 'unit-test-secret' not in audit.read_text()


def test_responses_model_mismatch_falls_back(tmp_path,mask,monkeypatch):
    import io
    from adenoma_agent.agentflow.stages.stage0_preprocessing.transport import ResponsesSerialSectionVLM
    monkeypatch.setenv('OPENAI_API_KEY','unit-test-secret')
    monkeypatch.setattr('requests.post',
        lambda *args,**kw:SimpleNamespace(status_code=200,json=lambda:dict(model='another-model',status='completed',output=[])))
    client=ResponsesSerialSectionVLM(endpoint='https://example.invalid/v1')
    kept,data=deduplicate(case_id='case',tissue_mask=mask,thumbnail=Image.new('RGB',(300,120)),
        cache_dir=tmp_path,coordinate={},vlm=client,model_identity=client.identity)
    assert data['status']=='vlm_fallback_keep_all' and kept.sum()==3600
    assert 'model identity mismatch' in data['reason']


def test_responses_setup_failure_does_not_block_stage0(tmp_path,mask,monkeypatch):
    from adenoma_agent.agentflow.stages.stage0_preprocessing.transport import build_serial_section_vlm
    monkeypatch.delenv('OPENAI_API_KEY',raising=False)
    client=build_serial_section_vlm(dict(backend='responses',endpoint='https://example.invalid/v1'))
    kept,data=deduplicate(case_id='case',tissue_mask=mask,thumbnail=Image.new('RGB',(300,120)),
        cache_dir=tmp_path,coordinate={},vlm=client,model_identity=client.identity)
    assert kept.sum()==3600 and data['status']=='vlm_fallback_keep_all'
    assert 'credential' in data['reason']


def test_fragment_prefilter_and_attachment(tmp_path):
    tissue=np.zeros((100,160),bool)
    tissue[20:60,20:60]=True # 1600
    tissue[20:60,100:140]=True
    tissue[25:29,62:70]=True # 32, less than 5%, distance 3 to first parent
    tissue[85:90,75:80]=True # isolated 25
    kept,data=run(tmp_path,tissue,dict(groups=[[1],[2]],keep_ids=[1,2]),merge_fragment_max_distance=8)
    assert data['valid_islands']==2 and len(data['merged_fragments'])==1
    assert kept[26,65] and not kept[87,77]
    assert kept.sum()==3232
    assert data['merged_fragments'][0]['distance_mask_pixels']==3


def test_discard_non_tissue(tmp_path,mask):
    kept,data=run(tmp_path,mask,dict(groups=[[1,2]],keep_ids=[2],discard_ids=[3],reason='ink'))
    assert data['status']=='completed' and data['discard_ids']==[3]
    assert kept[30,60] and not kept[30,110] and kept.sum()==1200


@pytest.mark.parametrize('response',[
    dict(groups=[[1,2],[3]],keep_ids=[1,3],discard_ids=[3]),
    dict(groups=[[1,2]],keep_ids=[1,3],discard_ids=[3]),
    dict(groups=[],keep_ids=[],discard_ids=[1,2,3]),
    dict(groups=[[1,2]],keep_ids=[1],discard_ids=[3,3]),
    dict(groups=[[1,2]],keep_ids=[1],discard_ids=[999]),
    dict(groups=[[1,2]],keep_ids=[1],discard_ids=[True,3]),
    dict(groups=[[1,2]],keep_ids=[1],discard_ids=None),
])
def test_discard_invalid_falls_back(tmp_path,mask,response):
    kept,data=run(tmp_path,mask,response)
    assert data['status']=='vlm_fallback_keep_all' and kept.sum()==3600
    assert data['discard_ids']==[] and data['keep_ids']==[1,2,3]


def test_array_cross_position_grouping_and_fragment(tmp_path):
    tissue=np.zeros((180,250),bool)
    for x in (20,100,180):
        for y in (20,100):
            tissue[y:y+40,x:x+40]=True
    tissue[22:28,62:70]=True
    def vlm(image,prompt,cache):
        assert '2×3' in prompt and '不限于相邻编号' in prompt
        return dict(groups=[[1,3,5],[2,4,6]],keep_ids=[3,4],discard_ids=[],reason='two tissues, three cuts')
    kept,data=deduplicate(case_id='array',tissue_mask=tissue,thumbnail=Image.new('RGB',(250,180)),
        cache_dir=tmp_path,coordinate={},vlm=vlm,merge_fragment_max_distance=8)
    assert data['valid_islands']==6 and data['groups']==[[1,3,5],[2,4,6]]
    assert len(data['merged_fragments'])==1 and kept.sum()==3200


def test_fragment_parameters_and_prompt_invalidate_cache(tmp_path,mask,monkeypatch):
    from adenoma_agent.agentflow.stages.stage0_preprocessing import serial_sections as module
    calls=[]
    def vlm(*args):
        calls.append(1)
        return dict(groups=[[1],[2],[3]],keep_ids=[1,2,3])
    prompt=tmp_path/'prompt.md';prompt.write_text('first prompt')
    monkeypatch.setattr(module,'PROMPT',prompt)
    kw=dict(case_id='case',tissue_mask=mask,thumbnail=Image.new('RGB',(150,60)),cache_dir=tmp_path,coordinate={},vlm=vlm)
    _,first=deduplicate(**kw)
    deduplicate(**kw)
    prompt.write_text('updated array prompt')
    _,second=deduplicate(**kw)
    _,third=deduplicate(**kw,merge_fragment_max_distance=9)
    _,fourth=deduplicate(**kw,merge_fragment_max_area_ratio=.13)
    assert len(calls)==4
    assert len({r['cache_key'] for r in (first,second,third,fourth)})==4


def test_fragment_merge_does_not_follow_a_chain(tmp_path):
    tissue=np.zeros((100,180),bool)
    tissue[20:60,20:60]=True
    tissue[20:60,120:160]=True
    tissue[30:34,62:66]=True  # near parent
    tissue[30:34,69:73]=True  # near first fragment, distance 10 from parent
    kept,data=run(tmp_path,tissue,dict(groups=[[1],[2]],keep_ids=[1,2]),merge_fragment_max_distance=8)
    assert len(data['merged_fragments'])==1
    assert kept[31,63] and not kept[31,70]


def test_fragment_distance_is_not_bbox_distance(tmp_path):
    tissue=np.zeros((120,180),bool)
    tissue[10:80,10:20]=True;tissue[70:80,10:80]=True # L shape
    tissue[10:80,120:135]=True
    tissue[20:24,60:64]=True # inside bbox, far from actual pixels
    kept,data=run(tmp_path,tissue,dict(groups=[[1],[2]],keep_ids=[1,2]),merge_fragment_max_distance=8)
    assert not data['merged_fragments'] and not kept[21,61]


def test_area_redline_splits_group_and_restores_every_member(tmp_path,caplog):
    tissue=np.zeros((100,210),bool)
    tissue[10:60,10:60]=True # 2500
    tissue[10:30,90:110]=True # 400
    tissue[60:80,160:180]=True # 400
    kept,data=run(tmp_path,tissue,dict(has_serial_sections=True,groups=[[1,2,3]],keep_ids=[1],discard_ids=[]))
    assert data['status']=='completed' and data['keep_ids']==[1,2,3]
    assert data['groups']==[[1],[2],[3]] and kept.sum()==tissue.sum()
    assert data['warnings'][0]['code']=='group_area_ratio_below_minimum'
    assert data['warnings'][0]['restored_ids']==[2,3]
    assert 'split and retain all members' in caplog.text
    assert not data['effective_has_serial_sections']


def test_false_type_keeps_all_real_tissues_and_discards_ink(tmp_path,mask):
    kept,data=run(tmp_path,mask,dict(has_serial_sections=False,groups=[[1,2]],keep_ids=[1],discard_ids=[3]))
    assert data['status']=='completed' and data['groups']==[[1],[2]]
    assert data['keep_ids']==[1,2] and data['discard_ids']==[3]
    assert not data['has_serial_sections'] and kept.sum()==2400
    assert not kept[30,110]


def test_default_preprocessing_cannot_swallow_independent_small_biopsy(tmp_path):
    tissue=np.zeros((100,160),bool)
    tissue[20:60,20:60]=True;tissue[20:60,100:140]=True
    tissue[25:35,62:76]=True # 8.75% of max, close to large tissue but independently numbered
    kept,data=run(tmp_path,tissue,dict(has_serial_sections=False,groups=[[1],[2],[3]],keep_ids=[1,2,3]))
    assert not data['merged_fragments'] and data['valid_islands']==3
    assert kept.sum()==tissue.sum() and data['keep_ids']==[1,2,3]


def test_twofold_area_boundary_is_allowed(tmp_path):
    tissue=np.zeros((70,130),bool);tissue[10:50,10:50]=True;tissue[10:30,80:120]=True
    kept,data=run(tmp_path,tissue,dict(has_serial_sections=True,groups=[[1,2]],keep_ids=[1]))
    assert data['keep_ids']==[1] and not data['warnings'] and kept.sum()==1600


def test_area_guard_configuration_invalidates_cache(tmp_path,mask):
    _,first=run(tmp_path,mask,dict(groups=[[1,2,3]],keep_ids=[2]))
    _,second=run(tmp_path,mask,dict(groups=[[1,2,3]],keep_ids=[2]),min_group_area_ratio=.75)
    assert first['cache_key']!=second['cache_key']


@pytest.mark.parametrize('flag',['false',None,0,[]])
def test_invalid_slide_type_flag_falls_back(tmp_path,mask,flag):
    kept,data=run(tmp_path,mask,dict(has_serial_sections=flag,groups=[[1,2,3]],keep_ids=[1]))
    assert data['status']=='vlm_fallback_keep_all' and kept.sum()==3600
