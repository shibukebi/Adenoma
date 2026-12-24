"""Dedicated test configuration must reproduce the historically validated B inputs."""
import json
from pathlib import Path
from types import SimpleNamespace
import pytest
import yaml
from adenoma_agent.agentflow.contracts.observation_context import configure_backend, configured_context, user_text
ROOT=Path(__file__).resolve().parents[3]

def test_B_exact_system_and_user():
    config=yaml.safe_load((ROOT/'configs/agentflow/runtime_fixed_test_fold0_B_v1.yaml').read_text())
    old=json.loads((ROOT/'run/observation_context_c05_20261209_v1/generation_request.json').read_text())
    reference=next(x for x in old['samples'] if x['experimental_variant']=='B')
    backend=configure_backend(SimpleNamespace(),config['stage4_observation'],ROOT)
    assert backend.system_prompt==(ROOT/'projects/agentflow/prompts/roi_context_mcq_v1.md').read_text()
    assert config['workflow_mode']=='direct_11class'
    for mag in (5,10,20,40):
        rendered=user_text(mag,backend.observation_context)
        assert rendered==user_text(mag,reference['observation_context'])
        assert 'downstream_task' not in rendered and 'subtype' not in rendered
    assert backend.observation_context['visible_fields']==['specimen_site']

def test_legacy_visibility_and_invalid_fields():
    settings=dict(specimen_site='colorectal',downstream_task='colorectal_polyp_subtype_assessment',source=dict(kind='explicit_configuration',reference='test'))
    assert configured_context(settings)['visible_fields']==['specimen_site','downstream_task']
    with pytest.raises(ValueError):configured_context(dict(settings,visible_fields=['target']))
    with pytest.raises(ValueError):configured_context(dict(settings,visible_fields=['specimen_site','specimen_site']))
