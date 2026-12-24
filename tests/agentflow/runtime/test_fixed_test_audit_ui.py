"""Rendering is read-only, data driven, escaped, and complete over saved evidence."""
import hashlib
from html.parser import HTMLParser
import importlib.util
from pathlib import Path
import sys
import pytest

ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/'scripts'))
spec=importlib.util.spec_from_file_location('audit_view',ROOT/'scripts/render_agentflow_fixed_test_audit.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)


class DOM(HTMLParser):
    def __init__(self):super().__init__();self.ids=[];self.images=[];self.scripts=0
    def handle_starttag(self,tag,attributes):
        attrs=dict(attributes)
        if 'id' in attrs:self.ids.append(attrs['id'])
        if tag=='img':self.images.append(attrs['src'])
        if tag=='script':self.scripts+=1


def test_model_text_is_escaped_and_never_becomes_active_markup(tmp_path):
    page=m.Page(tmp_path/'comparison.html')
    page.finish('unit',m.pretty(dict(raw='<script>window.stolen=true</script>')))
    text=page.path.read_text();dom=DOM();dom.feed(text)
    assert '&lt;script&gt;' in text and dom.scripts==1
    assert '<script>window.stolen=true</script>' not in text


def test_real_saved_val_renders_every_patch_and_preserves_raw_sources(tmp_path):
    source=ROOT/'run/agentflow_fixed_test_20261210_v1/validation'
    if not (source/'result.json').exists():pytest.skip('saved val unavailable')
    checked=[source/'result.json',source/'dsmil_saved_prior.json']+list(source.rglob('descriptions.json'))+list(source.rglob('classification.json'))+list(source.rglob('assessment.json'))
    before={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in checked}
    m.render_case(tmp_path,'141681_668128003',0,reference_dir=source)
    text=(tmp_path/'audit/cases/141681_668128003.html').read_text();dom=DOM();dom.feed(text)
    assert text.count('class="patch"')==20
    assert text.count('class="task-panel"')==4
    assert all(s in dom.ids for s in ['stage1','stage2','stage3','stage4','stage5','execution'])
    assert len(dom.ids)==len(set(dom.ids))
    assert len(dom.images)==65
    assert text.count('class="composition retrieval-card"')==20
    assert before=={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in checked}
    assert 'MIL 回退，不是新形态证据改善' in text
    assert '引文匹配' in text and '完整 provider 响应' in text


def test_only_original_first10_can_be_indexed(tmp_path):
    (tmp_path/'test.csv').write_text('\n'.join('unit_%d'%i for i in range(811)))
    (tmp_path/'selected_test.csv').write_text('\n'.join('unit_%d'%i for i in range(1,11)))
    with pytest.raises(ValueError):m.render_run(tmp_path)


def test_unsealed_phase_artifacts_are_visible_without_final_prediction(tmp_path):
    import json
    case='unit_case'
    source=tmp_path/'cases'/case/'attempt_0001'
    plan=source/'planning/round_000/invocation/attempt_01';plan.mkdir(parents=True)
    (plan/'parsed_plan.json').write_text(json.dumps(dict(morphology_clues=[dict(clue_id='C01',feature_name='saved stage2 target',retrieval_description='query',observation_requirements=dict(magnification=10))])))
    (plan/'validation.json').write_text(json.dumps(dict(valid=True)))
    # A durable-looking but unsealed final projection must not become an adopted result in the page.
    (source/'chief').mkdir();(source/'chief/final_decision.json').write_text(json.dumps(dict(research_prediction=dict(final_label='UNSEALED_DO_NOT_ADOPT',probabilities={}))))
    m.render_case(tmp_path,case,1)
    text=(tmp_path/'audit/cases'/ (case+'.html')).read_text()
    assert 'saved stage2 target' in text and '阶段产物已保存（未封存）' in text
    assert 'UNSEALED_DO_NOT_ADOPT' not in text
    assert '整例尚未封存，不计入完成数或评分' in text
