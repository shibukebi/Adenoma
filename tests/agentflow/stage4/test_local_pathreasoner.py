import json
from pathlib import Path
import pytest
from adenoma_agent.agentflow.stages.stage4_description.roi_retrieval_vlm.pathreasoner import validate_assets
from adenoma_agent.agentflow.reviewer import LocalPathReasonerReviewerBackend


def assets(tmp_path):
    base=tmp_path/'Qwen2.5-VL-7B-Instruct';base.mkdir()
    adapter=tmp_path/'PathReasoner-R1';adapter.mkdir()
    (base/'config.json').write_text(json.dumps(dict(model_type='qwen2_5_vl',hidden_size=3584)))
    (base/'model.safetensors.index.json').write_text(json.dumps(dict(weight_map={'x':'weights'})))
    (base/'weights').write_bytes(b'base')
    (adapter/'adapter_config.json').write_text(json.dumps(dict(peft_type='LORA',base_model_name_or_path=str(base))))
    (adapter/'adapter_model.safetensors').write_bytes(b'fixture-only')
    return base,adapter


def test_identity_and_cache_invalidation(tmp_path):
    base,adapter=assets(tmp_path)
    first=validate_assets(base,adapter)
    (adapter/'adapter_model.safetensors').write_bytes(b'changed')
    assert first!=validate_assets(base,adapter)


def test_missing_shard(tmp_path):
    base,adapter=assets(tmp_path);(base/'weights').unlink()
    with pytest.raises(ValueError,match='Missing base'):validate_assets(base,adapter)


def test_wrong_base(tmp_path):
    base,adapter=assets(tmp_path)
    (base/'config.json').write_text(json.dumps(dict(model_type='qwen2_5_vl',hidden_size=2048)))
    with pytest.raises(ValueError,match='requires local'):validate_assets(base,adapter)


def test_wrong_adapter_base(tmp_path):
    base,adapter=assets(tmp_path)
    (adapter/'adapter_config.json').write_text(json.dumps(dict(peft_type='LORA',base_model_name_or_path='/missing')))
    with pytest.raises(ValueError,match='mismatch'):validate_assets(base,adapter)


def test_wrong_runner_rejected(tmp_path):
    base,adapter=assets(tmp_path)
    with pytest.raises(ValueError,match='verified LoRA runner'):
        LocalPathReasonerReviewerBackend(python_executable='python',runner_script='old.py',model_id=str(base),adapter_path=str(adapter),observation_mode='independent_patch_classified_chief_v1')


def test_local_configuration():
    import yaml
    root=Path(__file__).resolve().parents[3]
    for path in (root/'configs/agentflow').glob('runtime_v2*.yaml'):
        config=yaml.safe_load(path.read_text())
        assert config['reviewers']['backend']=='pathoreasoner_r1'
        assert config['reviewers']['pathoreasoner_r1']['model_version']=='pathreasoner-r1-qwen2.5-vl-7b-lora-v1'
