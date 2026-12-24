"""Fail closed on local base/adapter identity before allocating a model."""
import hashlib
import json
from pathlib import Path


def validate_assets(base, adapter):
    base, adapter = Path(base).resolve(), Path(adapter).resolve()
    def read(path):
        return json.loads(path.read_text())
    config = read(base / 'config.json')
    ac = read(adapter / 'adapter_config.json')
    if config.get('model_type') != 'qwen2_5_vl' or config.get('text_config', config).get('hidden_size') != 3584:
        raise ValueError('PathReasoner requires local Qwen2.5-VL-7B-Instruct; old Patho-R1 identifiers are incompatible')
    if Path(ac['base_model_name_or_path']).resolve() != base or ac.get('peft_type') != 'LORA':
        raise ValueError('PathReasoner adapter base identity mismatch')
    index = read(base / 'model.safetensors.index.json')
    for name in set(index['weight_map'].values()):
        if not (base / name).is_file():
            raise ValueError('Missing base weight shard: ' + name)
    def sha(path):
        h = hashlib.sha256()
        with path.open('rb') as f:
            for chunk in iter(lambda:f.read(1024*1024), b''):h.update(chunk)
        return h.hexdigest()
    return dict(backend='pathoreasoner_r1',base_model_path=str(base),source_adapter_path=str(adapter),
                base_config_sha256=sha(base/'config.json'),base_index_sha256=sha(base/'model.safetensors.index.json'),
                adapter_config_sha256=sha(adapter/'adapter_config.json'),adapter_weights_sha256=sha(adapter/'adapter_model.safetensors'))
